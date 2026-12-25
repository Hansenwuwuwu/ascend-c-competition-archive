// Host-side operator registration, shape inference, and hardware-aligned regime tiling
#include <cstdint>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/furthest_point_sample_tiling.h"
#include "../op_kernel/tiling_key_furthest_point_sample.h"

namespace optiling {

// Hardware-aligned fast-path regime selection based on Ascend 910B vector width (64 FP32 / 128 FP16 lanes),
// 32-byte DMA output alignment (K % 8 == 0), single-batch core residency (B <= maxCores), UB capacity
// (N <= 2048, K <= 128), and streaming vs candidate-pruning crossover (K <= 32).
// Unaligned, multi-batch-per-core, or oversized shapes use the general UB/tiled solver (Regime 0).
static uint32_t SelectKernelRegime(uint32_t B, uint32_t N, uint32_t K, uint32_t maxCores, bool isFp16) {
    if (B > maxCores || (K & 7u) != 0u || K > 128u || N > 2048u) return 0u;
    if (N <= 64u) return ((N & 63u) == 0u) ? 1u : 0u;
    const uint32_t vecAlignMask = isFp16 ? 127u : 63u;
    if ((N & vecAlignMask) != 0u) return 0u;
    if (N <= 512u)  return (K <= 32u) ? 2u : 3u;
    if (N <= 1024u) return (K <= 32u) ? 4u : 5u;
    return (K <= 32u) ? 6u : 7u;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetInputDesc(0) == nullptr ||
        context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &shape = context->GetInputShape(0)->GetStorageShape();
    if (shape.GetDimNum() != 3 || shape.GetDim(2) != 3) {
        return ge::GRAPH_FAILED;
    }
    const int64_t batch64 = shape.GetDim(0);
    const int64_t n64 = shape.GetDim(1);
    const int64_t *npointPtr = context->GetAttrs()->GetInt(0);
    if (npointPtr == nullptr || batch64 <= 0 || n64 <= 0 || *npointPtr <= 0 || *npointPtr > n64) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t B = static_cast<uint32_t>(batch64);
    const uint32_t N = static_cast<uint32_t>(n64);
    const uint32_t K = static_cast<uint32_t>(*npointPtr);
    const auto dtype = context->GetInputDesc(0)->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }

    size_t *workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) return ge::GRAPH_FAILED;

    const uint32_t useTiled = (N > 4096u) ? 1u : 0u;
    uint32_t maxCores = 20u;
    uint32_t blockDim = B;
    size_t wsBytes = 0u;
    if (B > 20u || useTiled != 0u) {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        const uint32_t coreNum = platform.GetCoreNumAiv();
        maxCores = (coreNum > 0u) ? coreNum : 20u;
        blockDim = (B < maxCores) ? B : maxCores;
        if (useTiled != 0u) {
            const size_t elemBytes = (dtype == ge::DT_FLOAT16) ? 2u : 4u;
            const size_t sysWs = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
            wsBytes = static_cast<size_t>(B) * static_cast<size_t>(N) * elemBytes + sysWs + 1024u;
        }
    }

    const uint32_t DT_POINTS = static_cast<uint32_t>(dtype);
    const uint32_t REGIME = SelectKernelRegime(B, N, K, maxCores, dtype == ge::DT_FLOAT16);
    ASCENDC_TPL_SEL_PARAM(context, DT_POINTS, REGIME);

    auto *td = reinterpret_cast<FurthestPointSampleTilingData *>(context->GetRawTilingData()->GetData());
    td->n = N;
    td->npoint = K;
    td->batch = B;
    td->useTiled = useTiled;
    context->GetRawTilingData()->SetDataSize(sizeof(FurthestPointSampleTilingData));
    context->SetBlockDim(blockDim);
    workspaces[0] = wsBytes;
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    const gert::Shape *ptsShape = context->GetInputShape(0);
    gert::Shape *outShape = context->GetOutputShape(0);
    const int64_t *npointPtr = context->GetAttrs()->GetInt(0);
    if (ptsShape == nullptr || outShape == nullptr || npointPtr == nullptr) return GRAPH_FAILED;
    *outShape = gert::Shape({ptsShape->GetDim(0), *npointPtr});
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, DT_INT32);
    return GRAPH_SUCCESS;
}
} // namespace ge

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
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};
OP_ADD(FurthestPointSample);
} // namespace ops
