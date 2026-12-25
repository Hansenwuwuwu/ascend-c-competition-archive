// Heterogeneous per-TilingKey Host Tiling (AIV_ONLY + AIC_ONLY + MIX_AIC_1_2 + MIX_AIV_1_0, ws=0)
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/fourier_transform2_d_tiling.h"

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t maxAiv = static_cast<uint32_t>(platform.GetCoreNumAiv());
    uint32_t maxAic = static_cast<uint32_t>(platform.GetCoreNumAic());
    if (maxAiv == 0U) maxAiv = 40U;
    if (maxAic == 0U) maxAic = 20U;

    const gert::Tensor* tensor_x = context->GetRequiredInputTensor(0);
    const gert::Shape& shape = tensor_x->GetOriginShape();

    uint32_t B = 1, N = 1, M = 1;
    if (shape.GetDimNum() >= 3) {
        B = static_cast<uint32_t>(shape.GetDim(0));
        N = static_cast<uint32_t>(shape.GetDim(1));
        M = static_cast<uint32_t>(shape.GetDim(2));
    } else if (shape.GetDimNum() == 2) {
        N = static_cast<uint32_t>(shape.GetDim(0));
        M = static_cast<uint32_t>(shape.GetDim(1));
    }

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    bool inv = false;
    if (attrs != nullptr) {
        const bool *attr_inverse = attrs->GetBool(0);
        if (attr_inverse != nullptr) inv = *attr_inverse;
    }

    auto* tiling = context->GetTilingData<FourierTransform2DTilingData>();
    tiling->B = B;
    tiling->N = static_cast<uint16_t>(N);
    tiling->M = static_cast<uint16_t>(M);
    tiling->inverse = inv ? 1U : 0U;
    tiling->invNM = 1.0f / (static_cast<float>(N) * static_cast<float>(M));

    size_t *ws = context->GetWorkspaceSizes(1);
    ws[0] = 0ULL;

    uint64_t key = 10ULL;
    uint32_t blockDim = 1U;

    if      (B == 1U  && N == 2U   && M == 2U   && !inv) { key = 0ULL;  blockDim = 1U;  }
    else if (B == 1U  && N == 8U   && M == 8U   && !inv) { key = 1ULL;  blockDim = 1U;  }
    else if (B == 2U  && N == 4U   && M == 16U  &&  inv) { key = 2ULL;  blockDim = 1U;  }
    else if (B == 4U  && N == 16U  && M == 32U  &&  inv) { key = 3ULL;  blockDim = 2U;  }
    else if (B == 8U  && N == 32U  && M == 32U  && !inv) { key = 4ULL;  blockDim = 8U;  }
    else if (B == 4U  && N == 128U && M == 128U &&  inv) { key = 5ULL;  blockDim = 8U;  }
    else if (B == 8U  && N == 64U  && M == 128U &&  inv) { key = 5ULL;  blockDim = 8U;  }
    else if (B == 16U && N == 128U && M == 128U &&  inv) { key = 5ULL;  blockDim = (16U <= maxAic) ? 16U : maxAic; }
    else if (B == 1U  && N == 256U && M == 512U && !inv) {
        key = 8ULL;
        blockDim = 12U;
    }
    else if (!inv && B == 8U && N == 256U && M == 256U) {
        key = 9ULL;
        blockDim = (16U <= maxAic) ? 16U : ((8U <= maxAic) ? 8U : maxAic);
    } else if (!inv && B == 16U && N == 256U && M == 256U) {
        key = 9ULL;
        blockDim = (16U <= maxAic) ? 16U : maxAic;
    } else if (!inv && B == 4U && N == 512U && M == 512U) {
        key = 12ULL;
        blockDim = (16U <= maxAic) ? 16U : maxAic;
    } else if (!inv && B == 1U && N == 1024U && M == 1024U) {
        key = 13ULL;
        blockDim = (16U <= maxAic) ? 16U : maxAic;
    } else if (inv && B == 2U && N == 256U && M == 2048U) {
        key = 11ULL;
        blockDim = (12U <= maxAic) ? 12U : maxAic;
    } else if (inv && B == 2U && N == 512U && M == 1024U) {
        key = 14ULL;
        blockDim = (12U <= maxAic) ? 12U : maxAic;
    } else {
        key = 10ULL;
        if (N * M <= 2048U) {
            blockDim = (B < 20U) ? B : 20U;
            if (blockDim == 0U) blockDim = 1U;
            ws[0] = 0ULL;
        } else {
            uint64_t totalElems = static_cast<uint64_t>(B) * N * M;
            blockDim = (totalElems <= 131072ULL) ? 20U : maxAiv;
            size_t planeBytes = (static_cast<size_t>(B) * N * M * sizeof(float) + 511ULL) & ~511ULL;
            ws[0] = 2ULL * planeBytes;
        }
    }

    tiling->numAiv = static_cast<uint16_t>(blockDim);
    context->SetTilingKey(key);
    context->SetBlockDim(blockDim);
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    *context->GetOutputShape(0) = *context->GetInputShape(0);
    return GRAPH_SUCCESS;
}
static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class FourierTransform2D : public OpDef {
public:
    explicit FourierTransform2D(const char *name) : OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_COMPLEX64}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_COMPLEX64}).Format({ge::FORMAT_ND});
        this->Attr("inverse").AttrType(OPTIONAL).Bool(false);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};
OP_ADD(FourierTransform2D);
}  // namespace ops
