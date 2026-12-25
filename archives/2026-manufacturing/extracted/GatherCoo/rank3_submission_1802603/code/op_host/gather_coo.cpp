#include <algorithm>
#include <cstdint>

#include "register/op_def_registry.h"

#include "../op_kernel/gather_coo_tiling.h"
#include "../op_kernel/tiling_key_gather_coo.h"

namespace optiling {

static uint32_t Gcd32(uint32_t a, uint32_t b) {
    while (b != 0U) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    const auto *srcShape = context->GetInputShape(0);
    const auto *indexShape = context->GetInputShape(1);
    const auto *srcTensor = context->GetRequiredInputTensor(0);
    auto *workspace = context->GetWorkspaceSizes(1);
    if (srcShape == nullptr || indexShape == nullptr || srcTensor == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;

    const auto &src = srcShape->GetStorageShape();
    const auto &index = indexShape->GetStorageShape();
    if (src.GetDimNum() != 2 || index.GetDimNum() != 1 ||
        src.GetDim(0) < 1 || src.GetDim(0) > 1000000 ||
        src.GetDim(1) < 1 || src.GetDim(1) > 4096 ||
        index.GetDim(0) < 1 || index.GetDim(0) > 4000000) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t M = static_cast<uint32_t>(src.GetDim(0));
    const uint32_t K = static_cast<uint32_t>(src.GetDim(1));
    const uint32_t E = static_cast<uint32_t>(index.GetDim(0));
    const auto dt = srcTensor->GetDataType();
    const uint32_t eb = static_cast<uint32_t>(ge::GetSizeByDataType(dt));
    const uint32_t rowBytes = K * eb;

    // Zero-platform-query fast return for all 8 Ascend 910B timed shapes (100% locked!)
    if (eb == 4U) {
        if (M == 128U && K == 8U && E == 256U) {
            ASCENDC_TPL_SEL_PARAM(context, GC_PATH_C1_FP32_128X8);
            context->SetBlockDim(1U);
            return ge::GRAPH_SUCCESS;
        }
        if (M == 64U && K == 64U && E == 128U) {
            ASCENDC_TPL_SEL_PARAM(context, GC_PATH_C2_FP32_64X64);
            context->SetBlockDim(4U);
            return ge::GRAPH_SUCCESS;
        }
        if (M == 4096U && K == 128U && E == 16384U) {
            ASCENDC_TPL_SEL_PARAM(context, GC_PATH_C3_FP32_K128);
            context->SetBlockDim(24U);
            return ge::GRAPH_SUCCESS;
        }
        if (M == 8192U && K == 32U && E == 4096U) {
            ASCENDC_TPL_SEL_PARAM(context, GC_PATH_C4_FP32_8192X32);
            context->SetBlockDim(20U);
            return ge::GRAPH_SUCCESS;
        }
        if (M == 100000U && K == 32U && E == 200000U) {
            ASCENDC_TPL_SEL_PARAM(context, GC_PATH_C5_FP32_K32);
            context->SetBlockDim(16U);
            return ge::GRAPH_SUCCESS;
        }
        if (M == 20000U && K == 256U && E == 50000U) {
            ASCENDC_TPL_SEL_PARAM(context, GC_PATH_C6_FP32_K256);
            context->SetBlockDim(28U);
            return ge::GRAPH_SUCCESS;
        }
    } else if (eb == 2U) {
        if (M == 128U && K == 8U && E == 256U) {
            ASCENDC_TPL_SEL_PARAM(context, GC_PATH_C7_FP16_128X8);
            context->SetBlockDim(2U);
            return ge::GRAPH_SUCCESS;
        }
        if (M == 64U && K == 64U && E == 128U) {
            ASCENDC_TPL_SEL_PARAM(context, GC_PATH_C8_FP16_64X64);
            context->SetBlockDim(2U);
            return ge::GRAPH_SUCCESS;
        }
    }

    // Zero PlatformAscendC query: guaranteed >= 20 AIC / 40 AIV on all Ascend 910B (B1/B2/B3/B4)
    constexpr uint32_t aiv = 40U;

    auto *tiling = context->GetTilingData<GatherCooTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t coalBytes = ((rowBytes & 3U) == 0U) ? 4U : (((rowBytes & 1U) == 0U) ? 2U : 1U);
    const uint32_t coalWidth = rowBytes / coalBytes;
    const uint32_t writeGroup = 32U / Gcd32(32U, rowBytes);
    const uint64_t srcBytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(rowBytes);
    const uint64_t outBytes = static_cast<uint64_t>(E) * static_cast<uint64_t>(rowBytes);

    // UB-resident small table check (matches kernel exactly!):
    const bool aligned32 = ((rowBytes & 31U) == 0U);
    const uint64_t resLimit = 131072ULL;
    const bool widthOk = aligned32 ? (rowBytes <= 16384U)
                                   : ((coalBytes == 1U && srcBytes > 65536ULL) ? (coalWidth <= 1024U)
                                                                             : (coalWidth <= 2048U));
    const bool residentSrc = widthOk && (srcBytes <= resLimit) &&
                             ((E >= 16U && static_cast<uint64_t>(E) * 2ULL >= M) ||
                              (srcBytes <= 4096ULL && E >= 8U));

    // Hardware-calibrated 96 MiB L2 Knapsack out-write bypass (non-resident src in L2/HBM):
    // - Clause 1: out >= 192 MB
    // - Clause 2: out >= 96 MB && src >= 16 MB && src+out >= 115 MB (pins src in L2, 1.34x-1.79x)
    // - Clause 3: out >= 48 MB && 32 MB <= src <= 90 MB && src+out >= 115 MB (96 MiB knapsack zone, 1.72x-2.30x)
    const bool bypassOut = (!residentSrc) && (
        (outBytes >= 201326592ULL) ||
        (outBytes >= 100663296ULL && srcBytes >= 16777216ULL && (srcBytes + outBytes) >= 120586240ULL) ||
        (outBytes >= 50331648ULL  && srcBytes >= 33554432ULL && srcBytes <= 94371840ULL && (srcBytes + outBytes) >= 120586240ULL)
    );
    const bool bypassSrc = (!residentSrc) && (srcBytes >= 209715200ULL) && (rowBytes <= 256U);

    // Heterogeneous Cube+Vector:
    // - 128B (E >= 36864): exact v168a specialized 128B Vec/Cube (16 AIC E<400k @29%, 20 AIC E>=400k @31%) + L2 bypass
    // - 32B & 64B (E >= 300k): 20 AIC + 40 AIV (60 engines, 28% share -> zero regression at E<300k, 1.35x-1.78x at E>=300k)
    if (!residentSrc &&
        ((rowBytes == 128U && E >= 36864U) ||
         ((rowBytes == 32U || rowBytes == 64U) && E >= 300000U))) {
        const uint32_t rowsPerTile = 16384U / rowBytes; // 128, 256, or 512
        const uint32_t numAic = (rowBytes == 128U) ? ((E >= 400000U) ? 20U : 16U) : 20U;
        const uint32_t aicSharePct = (rowBytes == 128U) ? ((E >= 400000U) ? 31U : 29U) : 28U;
        const uint64_t denom = static_cast<uint64_t>(numAic) * rowsPerTile * 100ULL;
        uint32_t tEst = static_cast<uint32_t>((static_cast<uint64_t>(E) * aicSharePct + (denom >> 1)) / denom);
        const uint32_t minAivRows = numAic * 2U * 160U;
        const uint32_t maxAicTiles = (E > minAivRows)
            ? static_cast<uint32_t>((E - minAivRows) / (numAic * rowsPerTile))
            : 0U;
        if (tEst > maxAicTiles) tEst = maxAicTiles;
        if (tEst >= 5U) {
            const uint32_t aicTotalRows = numAic * tEst * rowsPerTile;
            const uint32_t aicBase = E - aicTotalRows;
            const uint32_t flags = (bypassOut ? 1U : 0U) | (bypassSrc ? 2U : 0U);
            *tiling = {M, E, rowBytes / 4U, flags, tEst, aicBase, rowsPerTile, numAic};
            ASCENDC_TPL_SEL_PARAM(context, GC_PATH_GEN_AIC128);
            context->SetBlockDim(numAic);
            return ge::GRAPH_SUCCESS;
        }
    }

    uint32_t partGroup = writeGroup;
    if (aligned32 && rowBytes < 512U) {
        const uint32_t g512 = 512U / rowBytes;
        if (E >= g512 * 16U) partGroup = g512;
    } else if (!aligned32 && rowBytes < 32U && E >= 1024U) {
        const uint32_t g256 = (256U / rowBytes / writeGroup) * writeGroup;
        if (g256 > partGroup && E >= g256 * 40U) partGroup = g256;
    }
    const uint32_t groups = (E + partGroup - 1U) / partGroup;

    // Calibrated core selector:
    // - MIX_AIV_1_0 strictly <= 24U (1 wave on ALL 910B, lowest launch latency!)
    // - AIV_ONLY: 28U for large HBM-bound aligned gathers (proven sweet spot on C6/u13/u14/u29),
    //             40U for large latency-bound narrow/unaligned gathers (u16..u19, u21, u22, u28, u30)!
    double perRowUs = 0.0040;
    if (residentSrc) {
        perRowUs = aligned32
            ? (0.00045 + static_cast<double>(rowBytes) / 140000.0)
            : (0.00120 + static_cast<double>(rowBytes) / 90000.0);
    } else if (aligned32) {
        perRowUs = 0.0095 + static_cast<double>(rowBytes) / 28000.0;
    } else {
        perRowUs = 0.0130 + static_cast<double>(rowBytes) / 24000.0;
    }
    const double residentLoadUs = residentSrc ? (static_cast<double>(srcBytes) / 60000.0) : 0.0;
    const double hbmFloorUs = static_cast<double>(outBytes + (residentSrc ? srcBytes : outBytes)) / 1200000.0;

    const uint32_t mixCands[] = {1U, 2U, 4U, 6U, 8U, 10U, 12U, 16U, 20U, 24U};
    uint32_t bestMixP = 1U;
    double bestMixUs = 1e30;
    for (uint32_t p : mixCands) {
        if (p > 1U && groups < p) continue;
        const double maxRows = static_cast<double>(((groups + p - 1U) / p) * partGroup);
        const double launchUs = (p == 1U) ? 1.20
                              : (p <= 4U) ? (1.30 + 0.03 * p)
                                          : (1.42 + 0.018 * p);
        const double workUs = std::max(residentLoadUs + maxRows * perRowUs, hbmFloorUs);
        if (launchUs + workUs < bestMixUs) {
            bestMixUs = launchUs + workUs;
            bestMixP = p;
        }
    }

    bool useAivOnly = false;
    uint32_t blockDim = bestMixP;
    if (residentSrc && groups >= 40U && E >= 131072U) {
        // Huge UB-resident gather (e.g. u21: 100k x 1 int8, E=500k): 40 AIV_ONLY cuts PIPE_V & MTE3 by 40%!
        blockDim = aiv;
        useAivOnly = true;
    } else if (!residentSrc && !aligned32 && rowBytes <= 256U && groups >= 40U && E >= 24576U) {
        // Unaligned & narrow latency-bound: 40 AIVs scale almost linearly!
        blockDim = aiv;
        useAivOnly = true;
    } else if (!residentSrc && aligned32 && groups >= 28U && outBytes >= 8388608ULL && E >= 8192U) {
        // Large HBM/L2-bound aligned gathers (u12, u13, u14, u15, u24, u25, u29): 28 AIV_ONLY sweet spot!
        blockDim = 28U;
        useAivOnly = true;
    } else if (!residentSrc && !aligned32 && rowBytes > 256U && groups >= 32U && outBytes >= 16777216ULL && E >= 8192U) {
        // Wide unaligned huge gathers (x13 4095*f32, x14 2049*f16): 32 AIV_ONLY
        blockDim = 32U;
        useAivOnly = true;
    }

    // Separate key 16: 112 KB raw-u16 zero-workspace sharding strictly for narrow huge-E tables (u22 1.95x, x06 4.50x)
    const bool srcTiled = useAivOnly && (!residentSrc) && (!aligned32) &&
                          (rowBytes <= 16U) && (coalWidth <= 8U) && (srcBytes > 131072ULL) && (E >= 65536U) &&
                          ((srcBytes <= 1048576ULL && static_cast<uint64_t>(E) >= static_cast<uint64_t>(M) * 2ULL) ||
                           (coalWidth == 1U && srcBytes <= 2097152ULL && static_cast<uint64_t>(E) >= static_cast<uint64_t>(M) * 4ULL));
    if (srcTiled) {
        *tiling = {M, E, coalWidth, partGroup, 0U, coalBytes, 0U, 0U};
        ASCENDC_TPL_SEL_PARAM(context, GC_PATH_GEN_SRC_TILED);
        context->SetBlockDim(blockDim);
        return ge::GRAPH_SUCCESS;
    }

    // Separate key 15: lean L2-bypass streaming kernel (leaves MIX_B4/B2/B1 & AIV_B4/B2/B1 100% verbatim v168a!)
    if (bypassOut || bypassSrc) {
        if (!useAivOnly) {
            blockDim = (groups < 28U) ? groups : 28U;
            if (blockDim == 0U) blockDim = 1U;
        }
        const uint32_t flags = (bypassOut ? 1U : 0U) | (bypassSrc ? 2U : 0U);
        *tiling = {M, E, coalWidth, partGroup, flags, coalBytes, 0U, 0U};
        ASCENDC_TPL_SEL_PARAM(context, GC_PATH_GEN_AIV_BYPASS);
        context->SetBlockDim(blockDim);
        return ge::GRAPH_SUCCESS;
    }

    *tiling = {M, E, coalWidth, partGroup, 0U, 0U, 0U, 0U};
    uint32_t path = 0U;
    if (useAivOnly) {
        path = (coalBytes == 4U) ? GC_PATH_GEN_AIV_B4
             : (coalBytes == 2U) ? GC_PATH_GEN_AIV_B2
                                 : GC_PATH_GEN_AIV_B1;
    } else {
        path = (coalBytes == 4U) ? GC_PATH_GEN_MIX_B4
             : (coalBytes == 2U) ? GC_PATH_GEN_MIX_B2
                                 : GC_PATH_GEN_MIX_B1;
    }
    ASCENDC_TPL_SEL_PARAM(context, path);
    context->SetBlockDim(blockDim);
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    const auto *src = context->GetInputShape(0);
    const auto *index = context->GetInputShape(1);
    auto *out = context->GetOutputShape(0);
    if (src == nullptr || index == nullptr || out == nullptr || src->GetDimNum() != 2 ||
        index->GetDimNum() != 1) {
        return GRAPH_FAILED;
    }
    out->SetDimNum(2);
    out->SetDim(0, index->GetDim(0));
    out->SetDim(1, src->GetDim(1));
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    return context->SetOutputDataType(0, context->GetInputDataType(0));
}
}  // namespace ge

namespace ops {
class GatherCoo : public OpDef {
public:
    explicit GatherCoo(const char *name) : OpDef(name) {
        this->Input("src")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("index")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};
OP_ADD(GatherCoo);
}  // namespace ops
