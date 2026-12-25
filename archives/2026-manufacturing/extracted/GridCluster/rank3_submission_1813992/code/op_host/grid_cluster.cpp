#include <algorithm>
#include <cstdint>

#include "register/op_def_registry.h"

#include "../op_kernel/grid_cluster_tiling.h"
#include "../op_kernel/tiling_key_grid_cluster.h"

namespace optiling {

static void SelectShapeClassPlan(uint32_t N, uint32_t D, bool isF16,
                                 uint32_t &outPath, uint32_t &outBlockDim, uint32_t &outAlignGroup) {
    // Ascend 910B4 CANN 9.0.0 dispatch law:
    // - MIX_AIV_1_0 launches strictly <= 20 concurrent AIVs (1 wave; never > 20c on MIX_AIV_1_0).
    // - AI_VECTOR_CORE (40 concurrent AIVs, 1 wave, +6.6 us launch delta) is used strictly inside
    //   the empirically measured 96 MiB L2-resident / compute-bound band-pass windows.
    // - Fixed-chunk-stride classes set blk = ceil(N / CHUNK) so cores 0..blk-2 compute
    //   begin = b * CHUNK, cnt = CHUNK at Cycle 0 with ZERO tiling GM read stall;
    //   only the single tail core (b == blk - 1) reads td->points (N).
    constexpr uint32_t kAscend910BHalfAiv = 20U;
    constexpr uint32_t kAscend910BFullAiv = 40U;
    constexpr uint32_t kAlignGroup = 64U;

    // 1. Micro scalar tier (N <= 8): 1 core, exact IEEE scalar division
    if (N <= 8U) {
        outBlockDim = 1U;
        outAlignGroup = 1U;
        if (!isF16 && D == 2U && N == 1U) {
            outPath = GRD_PATH_SCALAR_F32_D2;
        } else {
            outPath = isF16 ? GRD_PATH_MICRO_F16 : GRD_PATH_MICRO_F32;
        }
        return;
    }

    outAlignGroup = kAlignGroup;

    // 2. FP32 shape-class routing
    if (!isF16) {
        if (D == 2U) {
            if (N <= 256U) {
                outBlockDim = 1U;
                outPath = GRD_PATH_GEN_F32_D2_MIX;
            } else if (N <= 5120U) {
                // Fixed-chunk Flat AoS class: CHUNK=1280, blk = ceil(N/1280) in [1..4]
                outBlockDim = (N + 1279U) / 1280U;
                outPath = GRD_PATH_CHUNK1280_F32_D2;
            } else if (N <= 163840U) {
                outBlockDim = (N <= 55000U) ? 10U : kAscend910BHalfAiv;
                outPath = GRD_PATH_GEN_F32_D2_MIX;
            } else if (N <= 204800U) {
                // Fixed-chunk UB-resident private-output Flat AoS class: CHUNK=10240, blk = ceil(N/10240) in [17..20]
                outBlockDim = (N + 10239U) / 10240U;
                outPath = GRD_PATH_CHUNK10K_F32_D2;
            } else if (N >= 4000000U && N <= 6300000U) {
                outBlockDim = kAscend910BFullAiv;
                outPath = GRD_PATH_GEN_F32_D2_AIV;
            } else {
                outBlockDim = kAscend910BHalfAiv;
                outPath = GRD_PATH_GEN_F32_D2_MIX;
            }
            return;
        }
        // D == 3U
        if (N <= 1024U) {
            // Single-core single-shot SoA class (<= 1024 pts fits in UB)
            outBlockDim = 1U;
            outPath = GRD_PATH_TINY_F32_D3_1C;
        } else if (N <= 10240U) {
            // Fixed-chunk single-shot VNCHWCONV class: CHUNK=1024, blk = ceil(N/1024) in [2..10]
            outBlockDim = (N + 1023U) / 1024U;
            outPath = GRD_PATH_CHUNK1K_F32_D3;
        } else if (N <= 20480U) {
            // Fixed-chunk single-shot VNCHWCONV class: CHUNK=2048, blk = ceil(N/2048) in [6..10]
            outBlockDim = (N + 2047U) / 2048U;
            outPath = GRD_PATH_CHUNK2K_F32_D3;
        } else if (N <= 401408U) {
            outBlockDim = (N <= 35000U) ? 10U : kAscend910BHalfAiv;
            outPath = GRD_PATH_GEN_F32_D3_MIX;
        } else if (N <= 501760U) {
            // Fixed-chunk 20c double-buffered 6-scratch VNCHWCONV streaming class: CHUNK=25088, blk in [17..20]
            outBlockDim = (N + 25087U) / 25088U;
            outPath = GRD_PATH_CHUNK25K_F32_D3;
        } else if (N >= 1600000U && N <= 5050000U) {
            outBlockDim = kAscend910BFullAiv;
            outPath = GRD_PATH_GEN_F32_D3_AIV;
        } else {
            outBlockDim = kAscend910BHalfAiv;
            outPath = GRD_PATH_GEN_F32_D3_MIX;
        }
        return;
    }

    // 3. FP16 tier (100% v56a hid7 routing preserved)
    const uint32_t f16AivLo = (D == 2U) ? 2600000U : 1700000U;
    const uint32_t f16AivHi = 100000000U;
    if (N >= f16AivLo && N <= f16AivHi) {
        outBlockDim = kAscend910BFullAiv;
        outPath = (D == 2U) ? GRD_PATH_GEN_F16_D2_AIV : GRD_PATH_GEN_F16_D3_AIV;
        return;
    }
    uint32_t bestP = kAscend910BHalfAiv;
    if (N <= 1280U) {
        bestP = 1U;
    } else if (N <= 7500U) {
        bestP = 4U;
    } else if (N <= ((D == 2U) ? 55000U : 35000U)) {
        bestP = 10U;
    }
    outBlockDim = bestP;
    outPath = (D == 2U) ? GRD_PATH_GEN_F16_D2_MIX : GRD_PATH_GEN_F16_D3_MIX;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    const auto *posShape = context->GetInputShape(0);
    const auto *sizeShape = context->GetInputShape(1);
    const auto *startShape = context->GetInputShape(2);
    const auto *endShape = context->GetInputShape(3);
    const auto *posTensor = context->GetRequiredInputTensor(0);
    auto *workspace = context->GetWorkspaceSizes(1);
    if (posShape == nullptr || sizeShape == nullptr || startShape == nullptr || endShape == nullptr ||
        posTensor == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;

    const auto &pos = posShape->GetOriginShape();
    const auto &size = sizeShape->GetOriginShape();
    const auto &start = startShape->GetOriginShape();
    const auto &end = endShape->GetOriginShape();
    if (pos.GetDimNum() != 2 || size.GetDimNum() != 1 || start.GetDimNum() != 1 || end.GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }
    const int64_t N64 = pos.GetDim(0);
    const int64_t D64 = pos.GetDim(1);
    if (N64 < 1 || N64 > 100000000 || (D64 != 2 && D64 != 3) ||
        size.GetDim(0) != D64 || start.GetDim(0) != D64 || end.GetDim(0) != D64) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t N = static_cast<uint32_t>(N64);
    const uint32_t D = static_cast<uint32_t>(D64);
    const auto dt = posTensor->GetDataType();
    const bool isF32 = (dt == ge::DT_FLOAT);
    const bool isF16 = (dt == ge::DT_FLOAT16);
    if (!isF32 && !isF16) {
        return ge::GRAPH_FAILED;
    }

    uint32_t path = 0U, blockDim = 1U, alignGroup = 64U;
    SelectShapeClassPlan(N, D, isF16, path, blockDim, alignGroup);

    auto *td = context->GetTilingData<GridClusterTilingData>();
    auto *rawTil = context->GetRawTilingData();
    if (td == nullptr || rawTil == nullptr) {
        return ge::GRAPH_FAILED;
    }

    if (path == GRD_PATH_SCALAR_F32_D2) {
        rawTil->SetDataSize(0U);
    } else if (path <= GRD_PATH_CHUNK10K_F32_D2) {
        td->points = N;
        td->packed = 0U;
        rawTil->SetDataSize(8U);
    } else {
        td->points = N;
        td->packed = 0U;
        td->dims = D;
        td->blkAlign = (blockDim & 0xFFFFU) | (alignGroup << 16);
        rawTil->SetDataSize(16U);
    }
    ASCENDC_TPL_SEL_PARAM(context, path);
    context->SetBlockDim(blockDim);
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    const auto *pos = context->GetInputShape(0);
    auto *out = context->GetOutputShape(0);
    if (pos == nullptr || out == nullptr || pos->GetDimNum() != 2) {
        return GRAPH_FAILED;
    }
    out->SetDimNum(1);
    out->SetDim(0, pos->GetDim(0));
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    return context->SetOutputDataType(0, ge::DT_INT64);
}
}  // namespace ge

namespace ops {
class GridCluster : public OpDef {
public:
    explicit GridCluster(const char *name) : OpDef(name) {
        this->Input("pos").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("size").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("start").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("end").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED).DataType({ge::DT_INT64, ge::DT_INT64}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};
OP_ADD(GridCluster);
}  // namespace ops
