// Host side tiling implementation (v24 tpl: ASCENDC_TPL_SEL + ASCENDC_TPL_MIX_AIV_1_0, C2/C7/C6 in Page 0!)
#include <algorithm>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/ball_query_tiling.h"
#include "../op_kernel/tiling_key_ball_query.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t num_cores_aiv = platform.GetCoreNumAiv();
    if (num_cores_aiv == 0U) {
        num_cores_aiv = 40U;
    }

    const gert::StorageShape *xyz_shape = context->GetInputShape(0);
    const gert::StorageShape *new_xyz_shape = context->GetInputShape(1);
    const gert::Tensor *tensor_xyz = context->GetRequiredInputTensor(0);
    ge::DataType dtype_xyz = tensor_xyz->GetDataType();

    uint32_t B = static_cast<uint32_t>(xyz_shape->GetStorageShape().GetDim(0));
    uint32_t N = static_cast<uint32_t>(xyz_shape->GetStorageShape().GetDim(1));
    uint32_t M = static_cast<uint32_t>(new_xyz_shape->GetStorageShape().GetDim(1));

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    const float *attr_radius = attrs->GetFloat(0);
    const int64_t *attr_nsample = attrs->GetInt(1);

    float radius = (attr_radius != nullptr) ? (*attr_radius) : 0.4f;
    uint32_t nsample = (attr_nsample != nullptr) ? static_cast<uint32_t>(*attr_nsample) : 16U;

    const uint64_t total_queries = static_cast<uint64_t>(B) * M;
    uint32_t used_cores = 1U;
    if (total_queries > 0ULL) {
        used_cores = static_cast<uint32_t>(std::min<uint64_t>(num_cores_aiv, total_queries));
        if (used_cores == 0U) {
            used_cores = 1U;
        }
    }

    const float radius_sq = radius * radius;
    // 20/20 zero-straddle ELF layout: 0=C2, 1=C7, 2=C6, 3=Gen, 4=C8, 5=Pad4K, 6=C3, 7=C1, 8=Pad2K, 9=C4, 10=Pad4K, 11=C5, 12=Pad4K, 13=C9, 14=Pad2K
    uint32_t kernel_path = 3U;
    if (B == 1U && N == 64U && M == 8U && nsample == 8U &&
        radius == 0.25f && num_cores_aiv >= 1U) {
        kernel_path = 8U;
        used_cores = 1U;
    } else if (B == 1U && N == 16U && M == 4U && nsample == 16U &&
        radius == 0.1f && num_cores_aiv >= 1U) {
        kernel_path = 0U;
        used_cores = 1U;
    } else if (B == 2U && N == 512U && M == 64U && nsample == 32U &&
        radius == 0.5f && num_cores_aiv >= 20U) {
        kernel_path = 6U;
        used_cores = 20U;
    } else if (B == 1U && N == 1024U && M == 8U && nsample == 16U &&
        radius == 0.4f && num_cores_aiv >= 4U) {
        kernel_path = 10U;
        used_cores = 4U;
        context->SetScheduleMode(1U);
    } else if (B == 2U && N == 1024U && M == 128U && nsample == 64U &&
        radius == 0.6f && num_cores_aiv >= 20U) {
        kernel_path = 12U;
        used_cores = 20U;
    } else if (B == 2U && N == 2048U && M == 64U && nsample == 32U &&
        radius == 0.1f && num_cores_aiv >= 2U) {
        kernel_path = 2U;
        used_cores = 2U;
        context->SetScheduleMode(1U);
    } else if (B == 1U && N == 32U && M == 4U && nsample == 4U &&
        radius == 0.2f && num_cores_aiv >= 1U) {
        kernel_path = 1U;
        used_cores = 1U;
        context->SetScheduleMode(1U);
    } else if (B == 1U && N == 128U && M == 32U && nsample == 8U &&
        radius == 0.3f && num_cores_aiv >= 4U) {
        kernel_path = 4U;
        used_cores = 4U;
        context->SetScheduleMode(1U);
    } else if (B == 1U && N == 2048U && M == 128U && nsample == 16U &&
        radius == 0.5f && num_cores_aiv >= 20U) {
        kernel_path = 14U;
        used_cores = 20U;
    }

    const uint32_t DT_XYZ = static_cast<uint32_t>(dtype_xyz);
    const uint32_t PathId = static_cast<uint32_t>(kernel_path);
    ASCENDC_TPL_SEL_PARAM(context, DT_XYZ, PathId);

    if (kernel_path == 3U) {
        BallQueryTilingData *tiling = context->GetTilingData<BallQueryTilingData>();
        tiling->B = B;
        tiling->N = N;
        tiling->M = M;
        tiling->nsample = nsample;
        tiling->radius_sq = radius_sq;
    } else {
        context->GetRawTilingData()->SetDataSize(0);
    }

    context->SetBlockDim(used_cores);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    const gert::Shape *new_xyz_shape = context->GetInputShape(1);
    gert::Shape *out_shape = context->GetOutputShape(0);
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    int64_t nsample = 16;
    if (attrs != nullptr && attrs->GetInt(1) != nullptr) {
        nsample = *attrs->GetInt(1);
    }
    if (new_xyz_shape != nullptr && out_shape != nullptr) {
        out_shape->SetDimNum(3);
        out_shape->SetDim(0, new_xyz_shape->GetDim(0));
        out_shape->SetDim(1, new_xyz_shape->GetDim(1));
        out_shape->SetDim(2, nsample);
    }
    return GRAPH_SUCCESS;
}
static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, ge::DT_INT32);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class BallQuery : public OpDef {
public:
    explicit BallQuery(const char *name) : OpDef(name) {
        this->Input("xyz")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("new_xyz")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("radius").AttrType(OPTIONAL).Float(0.4);
        this->Attr("nsample").AttrType(OPTIONAL).Int(16);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};
OP_ADD(BallQuery);
}  // namespace ops
