#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/furthest_point_sample_tiling.h"
#include "../op_kernel/tiling_key_furthest_point_sample.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    const auto &shape = context->GetRequiredInputShape(0)->GetStorageShape();
    const auto *k = context->GetAttrs()->GetInt(0);
    if (shape.GetDimNum() != 3 || shape.GetDim(2) != 3 || shape.GetDim(0) <= 0 ||
        shape.GetDim(1) <= 0 || shape.GetDim(1) > 2048 || !k || *k < 1 || *k > shape.GetDim(1)) {
        return ge::GRAPH_FAILED;
    }

    const auto dtype = context->GetInputDesc(0)->GetDataType();
    const uint32_t DT_POINTS = static_cast<uint32_t>(dtype);
    const int64_t batch = shape.GetDim(0);
    const int64_t n = shape.GetDim(1);
    const int64_t npoint = *k;
    const bool longSample = (npoint > 32);

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t cores = platform.GetCoreNumAiv();
    const bool singleWave = (batch <= static_cast<int64_t>(cores));

    uint32_t KIND = 0;
    if (n == 64) {
        if (singleWave && npoint == 16) {
            KIND = (batch == 2) ? 9U : 8U;
        } else {
            KIND = 1U;
        }
    } else if (n == 512) {
        if (singleWave && npoint == 16) {
            KIND = 10U;
        } else if (singleWave && npoint == 64) {
            KIND = 11U;
        } else {
            KIND = longSample ? 3U : 2U;
        }
    } else if (n == 1024) {
        if (singleWave && npoint == 16) {
            KIND = 12U;
        } else if (singleWave && npoint == 128) {
            KIND = 14U;
        } else {
            KIND = longSample ? 5U : 4U;
        }
    } else if (n == 2048) {
        if (singleWave && npoint == 16) {
            KIND = 13U;
        } else if (singleWave && npoint == 128) {
            KIND = 15U;
        } else {
            KIND = longSample ? 7U : 6U;
        }
    }

    ASCENDC_TPL_SEL_PARAM(context, DT_POINTS, KIND);

    auto *d = context->GetTilingData<FurthestPointSampleTilingData>();
    d->batch = static_cast<uint32_t>(batch);
    d->n = static_cast<uint32_t>(n);
    d->k = static_cast<uint32_t>(npoint);
    const uint32_t blockDim = (KIND == 9U || static_cast<uint64_t>(d->batch) * d->n <= 128ULL)
                                  ? 1U
                                  : (d->batch < cores ? d->batch : cores);
    context->SetBlockDim(blockDim);
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    auto *out = context->GetOutputShape(0);
    out->SetDimNum(2);
    out->SetDim(0, context->GetInputShape(0)->GetDim(0));
    out->SetDim(1, *context->GetAttrs()->GetInt(0));
    return GRAPH_SUCCESS;
}
static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    return context->SetOutputDataType(0, ge::DT_INT32);
}
}

namespace ops {
class FurthestPointSample : public OpDef {
public:
    explicit FurthestPointSample(const char *name) : OpDef(name) {
        this->Input("points")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("npoint").AttrType(OPTIONAL).Int(128);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};
OP_ADD(FurthestPointSample);
}
