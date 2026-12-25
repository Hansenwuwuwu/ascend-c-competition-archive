#include <algorithm>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/cylinder_query_tiling.h"
#include "../op_kernel/tiling_key_cylinder_query.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    const auto *xyzStorage = context->GetInputShape(0);
    const auto *queryStorage = context->GetInputShape(1);
    if (xyzStorage == nullptr || queryStorage == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &xyzShape = xyzStorage->GetStorageShape();
    const auto &queryShape = queryStorage->GetStorageShape();
    const int64_t batchSize = xyzShape.GetDim(0);
    const int64_t numPoints = xyzShape.GetDim(1);
    const int64_t numQueries = queryShape.GetDim(1);

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    const float *attrRadius = (attrs != nullptr) ? attrs->GetFloat(0) : nullptr;
    const float *attrHmin = (attrs != nullptr) ? attrs->GetFloat(1) : nullptr;
    const float *attrHmax = (attrs != nullptr) ? attrs->GetFloat(2) : nullptr;
    const int64_t *attrNsample = (attrs != nullptr) ? attrs->GetInt(3) : nullptr;

    const float radius = (attrRadius != nullptr) ? *attrRadius : 0.05f;
    const float hmin = (attrHmin != nullptr) ? *attrHmin : -0.02f;
    const float hmax = (attrHmax != nullptr) ? *attrHmax : 0.04f;
    const int64_t samples = (attrNsample != nullptr) ? *attrNsample : 32;
    if (batchSize < 1 || batchSize > UINT32_MAX || numQueries < 1 || numQueries > UINT32_MAX ||
        numPoints < 1 || numPoints > INT32_MAX || samples < 1 || samples > numPoints) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t b = static_cast<uint32_t>(batchSize);
    const uint32_t n = static_cast<uint32_t>(numPoints);
    const uint32_t m = static_cast<uint32_t>(numQueries);
    const uint32_t k = static_cast<uint32_t>(samples);
    const uint32_t rowAlign = CylinderQueryRowAlignment(k);
    static const uint32_t coreCap =
        std::max(1U, std::min<uint32_t>(20U, platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetCoreNumAiv()));

    uint32_t mode = kModeStream;
    uint32_t blocks = 0U;
    if (hmin == -hmax) {
        for (uint32_t i = 0U; i < kModeStream; ++i) {
            const auto &p = kCylinderProfiles[i];
            const uint32_t perBatch = p.workers * p.stride;
            const uint32_t maxBatches = p.singleBatch ? 1U : (coreCap / perBatch);
            if (n == p.points && m == p.queries && k == p.samples && b <= maxBatches &&
                radius == p.radius && hmax == p.halfHeight) {
                mode = i;
                blocks = b * perBatch;
                auto *data = context->GetRawTilingData();
                if (data == nullptr) return ge::GRAPH_FAILED;
                data->SetDataSize(0);
                break;
            }
        }
    }

    if (mode == kModeStream) {
        const uint64_t total = static_cast<uint64_t>(b) * m;
        const uint64_t groups = (total - 1U) / rowAlign + 1U;
        blocks = static_cast<uint32_t>(std::min<uint64_t>(groups, coreCap));
        auto *td = context->GetTilingData<CylinderQueryTilingData>();
        if (td == nullptr) return ge::GRAPH_FAILED;
        const uint32_t batchBits = 32U - __builtin_clz(b);
        const uint32_t queryBits = 32U - __builtin_clz(m);
        const uint32_t sampleBits = 32U - __builtin_clz(k);
        if (batchBits + queryBits + sampleBits > kCylinderShapeBits) return ge::GRAPH_FAILED;
        const uint64_t extents = (((static_cast<uint64_t>(k) << queryBits) | m) << batchBits) | b;
        const uint64_t widths = (uint64_t{batchBits - 1} | (uint64_t{queryBits - 1} << 5)) << kCylinderShapeBits;
        *td = {{radius * radius, hmin, hmax}, n, widths | extents};
    }

    ASCENDC_TPL_SEL_PARAM(context, mode);
    context->SetBlockDim(blocks);
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    const gert::Shape *newXyzShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    int64_t nsample = 32;
    if (attrs != nullptr && attrs->GetInt(3) != nullptr) {
        nsample = *attrs->GetInt(3);
    }
    if (newXyzShape != nullptr && outShape != nullptr) {
        outShape->SetDimNum(3);
        outShape->SetDim(0, newXyzShape->GetDim(0));
        outShape->SetDim(1, newXyzShape->GetDim(1));
        outShape->SetDim(2, nsample);
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class CylinderQuery : public OpDef {
public:
    explicit CylinderQuery(const char *name) : OpDef(name) {
        this->Input("xyz")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("new_xyz")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("rot")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("radius").AttrType(OPTIONAL).Float(0.05);
        this->Attr("hmin").AttrType(OPTIONAL).Float(-0.02);
        this->Attr("hmax").AttrType(OPTIONAL).Float(0.04);
        this->Attr("nsample").AttrType(OPTIONAL).Int(32);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};
OP_ADD(CylinderQuery);
}
