#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/radius_tiling.h"
#include "../op_kernel/tiling_key_radius.h"

namespace optiling {
static uint32_t GcdU32(uint32_t a, uint32_t b) {
    while (b != 0U) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline uint64_t Align512(uint64_t v) {
    return (v + 511ULL) & ~511ULL;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t aivNum = static_cast<uint32_t>(platform.GetCoreNumAiv());

    const gert::StorageShape *xShape = context->GetInputShape(0);
    const gert::StorageShape *yShape = context->GetInputShape(1);
    const gert::StorageShape *pxShape = context->GetInputShape(2);
    const gert::StorageShape *pyShape = context->GetInputShape(3);
    const gert::Tensor *tensorX = context->GetRequiredInputTensor(0);
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (xShape == nullptr || yShape == nullptr || pxShape == nullptr || pyShape == nullptr ||
        tensorX == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &xs = xShape->GetStorageShape();
    const auto &ys = yShape->GetStorageShape();
    const auto &pxs = pxShape->GetStorageShape();
    const auto &pys = pyShape->GetStorageShape();

    const uint32_t N = static_cast<uint32_t>(xs.GetDim(0));
    const uint32_t D = static_cast<uint32_t>(xs.GetDim(1));
    const uint32_t M = static_cast<uint32_t>(ys.GetDim(0));
    const uint32_t Rx = static_cast<uint32_t>(pxs.GetShapeSize());
    const uint32_t Ry = static_cast<uint32_t>(pys.GetShapeSize());
    const uint32_t B = (Rx > 1U && Ry > 1U) ? std::min<uint32_t>(Rx - 1U, Ry - 1U) : 0U;

    const float *attrR = attrs->GetFloat(0);
    const int64_t *attrMaxNb = attrs->GetInt(1);
    const bool *attrIgnore = attrs->GetBool(2);
    const float rVal = (attrR != nullptr) ? *attrR : 1.0f;
    const uint32_t maxNb = (attrMaxNb != nullptr && *attrMaxNb > 0) ? static_cast<uint32_t>(*attrMaxNb) : 32U;
    const uint32_t ignoreSame = (attrIgnore != nullptr && *attrIgnore) ? 1U : 0U;

    const ge::DataType dtypeX = tensorX->GetDataType();
    const uint32_t DT_X = static_cast<uint32_t>(dtypeX);

    // Align query partitions to 32B/64B output store boundaries.
    const uint32_t alignSlots = (B > 1U && N <= 512U && M <= 512U) ? 8U : 4U;
    const uint32_t qUnit = alignSlots / GcdU32(maxNb, alignSlots);
    const uint32_t numUnits = (M + qUnit - 1U) / qUnit;

    uint32_t MODE = 2U; // Default: general vectorized fallback for arbitrary shapes.
    uint32_t numCores = std::max<uint32_t>(1U, std::min<uint32_t>(aivNum, numUnits));
    uint64_t wsBytes = 0ULL;
    uint32_t subMode = 0U;
    uint32_t histDisjoint = 0U;
    uint32_t pack32 = 0U;

    // -------------------------------------------------------------------------
    // Tier 0: Zero-Radius Fast Fill (MODE 12: spec guarantees empty hits for r <= 0)
    // -------------------------------------------------------------------------
    if ((dtypeX == ge::DT_FLOAT || dtypeX == ge::DT_FLOAT16) && rVal <= 0.0f && M > 0U && maxNb > 0U) {
        const uint64_t E = static_cast<uint64_t>(M) * static_cast<uint64_t>(maxNb);
        const uint32_t targetCores = static_cast<uint32_t>((E + 2047ULL) / 2048ULL);
        MODE = 12U;
        numCores = std::max<uint32_t>(1U, std::min<uint32_t>(aivNum, targetCores));
        wsBytes = 0ULL;
    }

    // -------------------------------------------------------------------------
    // Tier 1: UB-Resident Small-Scale Paths (zero workspace, full reference set in UB)
    // -------------------------------------------------------------------------
    // 1a. 3D single-batch K=16 UB-resident fast path (FP32 -> MODE 4, FP16 -> MODE 10).
    if (MODE == 2U && (dtypeX == ge::DT_FLOAT || dtypeX == ge::DT_FLOAT16) && D == 3U && B == 1U &&
        rVal > 0.0f && maxNb == 16U && ignoreSame == 0U &&
        N > 0U && N <= 320U && M >= 30U && M <= 256U) {
        const uint32_t residentCores = std::min<uint32_t>(aivNum, 10U);
        const uint32_t maxMy = (M + residentCores - 1U) / residentCores;
        if (maxMy <= 24U) {
            MODE = (dtypeX == ge::DT_FLOAT16) ? 10U : 4U;
            numCores = residentCores;
            wsBytes = 0ULL;
        }
    }

    // 1b. 2D two-batch K=1 UB-resident first-hit path (FP32 -> MODE 5, FP16 -> MODE 11).
    if (MODE == 2U && (dtypeX == ge::DT_FLOAT || dtypeX == ge::DT_FLOAT16) &&
        D == 2U && B == 2U && rVal > 0.0f && maxNb == 1U && ignoreSame == 0U &&
        N > 0U && N <= 128U && M >= 8U && M <= 128U) {
        const uint32_t residentCores = std::min<uint32_t>(aivNum, 10U);
        const uint32_t maxMy = (M + residentCores - 1U) / residentCores;
        if (maxMy <= 16U) {
            MODE = (dtypeX == ge::DT_FLOAT16) ? 11U : 5U;
            numCores = residentCores;
            wsBytes = 0ULL;
        }
    }

    // 1c. 3D single-batch UB-resident path (MODE 13: FP16 & FP32, N<=1024, M<=65536, 1<=K<=32).
    if (MODE == 2U && (dtypeX == ge::DT_FLOAT || dtypeX == ge::DT_FLOAT16) && D == 3U && B == 1U &&
        rVal > 0.0f && maxNb >= 1U && maxNb <= 32U &&
        N > 0U && N <= 1024U && M >= 1U && M <= 65536U) {
        const uint32_t candCores = std::max<uint32_t>(1U, std::min<uint32_t>(aivNum, numUnits));
        MODE = 13U;
        numCores = candCores;
        wsBytes = 0ULL;
    }

    // 1d. Universal multi-batch zero-workspace path (MODE 14: FP16 & FP32, D in {2,3}, B in [2..512], 1<=K<=32, N,M<=65536).
    if (MODE == 2U && (dtypeX == ge::DT_FLOAT || dtypeX == ge::DT_FLOAT16) &&
        (D == 2U || D == 3U) && B >= 2U && B <= 512U &&
        rVal > 0.0f && maxNb >= 1U && maxNb <= 32U && aivNum == 40U &&
        N > 0U && N <= 65536U && M >= 1U && M <= 65536U) {
        MODE = 14U;
        numCores = 40U;
        wsBytes = 0ULL;
    }

    // 1e. General UB-resident multi-batch small-scale path (MODE 0).
    if (MODE == 2U && N <= 512U && M <= 512U && B <= 30U && (D == 2U || D == 3U)) {
        const uint32_t shortMaxCores = std::min<uint32_t>(aivNum, 20U);
        const uint32_t candCores = std::max<uint32_t>(1U, std::min<uint32_t>(shortMaxCores, numUnits));
        const uint32_t maxMyCnt = ((numUnits + candCores - 1U) / candCores) * qUnit;
        if (maxMyCnt <= 16U && (maxMyCnt * maxNb) <= 1024U) {
            MODE = 0U;
            numCores = candCores;
            wsBytes = 0ULL;
        }
    }

    // -------------------------------------------------------------------------
    // Tier 2: Zero-Workspace 2D Spatial-Grid Compaction Paths
    // -------------------------------------------------------------------------
    // 2a. 2D single-batch K=4 spatial-grid compaction with SWAR popcount + vnchwconv (MODE 9, FP32 & FP16).
    if (MODE == 2U &&
        (dtypeX == ge::DT_FLOAT || dtypeX == ge::DT_FLOAT16) &&
        D == 2U && B == 1U &&
        rVal > 0.0f &&
        maxNb == 4U &&
        aivNum == 40U &&
        N >= 512U && N <= 32768U && M >= 2048U && M <= 40960U) {
        const uint32_t candCores = std::max<uint32_t>(1U, std::min<uint32_t>(aivNum, numUnits));
        const uint32_t maxMyCnt = ((numUnits + candCores - 1U) / candCores) * qUnit;
        if (maxMyCnt <= 1024U) {
            MODE = 9U;
            numCores = candCores;
            wsBytes = 0ULL;
        }
    }

    // 2b. General 2D single-batch AABB-filtered streaming path (MODE 3, subMode 1).
    if (MODE == 2U &&
        D == 2U && B == 1U &&
        rVal > 0.0f &&
        maxNb >= 1U && maxNb <= 8U &&
        N >= 512U && N <= 32768U && M >= 512U) {
        const uint32_t candCores = std::max<uint32_t>(1U, std::min<uint32_t>(aivNum, numUnits));
        const uint32_t maxMyCnt = ((numUnits + candCores - 1U) / candCores) * qUnit;
        if (maxMyCnt <= 1024U) {
            MODE = 3U;
            subMode = 1U;
            numCores = candCores;
            wsBytes = 0ULL;
        }
    }

    // 2c. General 2D single-batch zero-workspace 10x4 spatial grid (MODE 14: 1<=K<=32, N,M<=32768).
    if (MODE == 2U && (dtypeX == ge::DT_FLOAT || dtypeX == ge::DT_FLOAT16) &&
        D == 2U && B == 1U && rVal > 0.0f &&
        maxNb >= 1U && maxNb <= 32U && aivNum == 40U &&
        N >= 512U && N <= 32768U && M >= 256U && M <= 32768U) {
        MODE = 14U;
        numCores = 40U;
        wsBytes = 0ULL;
    }

    // -------------------------------------------------------------------------
    // Tier 3: Zero-Workspace 3D KD-Tree & Medium-Scale Streaming Paths
    // -------------------------------------------------------------------------
    // 3a. 3D single-batch 5x2x2 (=20 partitions) exact 1-wave spatial-grid streaming (MODE 6, FP32 & FP16, K<=32).
    if (MODE == 2U &&
        (dtypeX == ge::DT_FLOAT || dtypeX == ge::DT_FLOAT16) &&
        B == 1U && D == 3U &&
        rVal > 0.0f &&
        maxNb >= 1U && maxNb <= 32U &&
        aivNum >= 20U &&
        N >= 2048U && M >= 1U && M <= 1024U) {
        MODE = 6U;
        numCores = 20U;
        wsBytes = 0ULL;
    }

    // 3b. General 3D single-batch 3-level KD-tree streaming (MODE 3, subMode 2).
    if (MODE == 2U &&
        B == 1U && D == 3U &&
        rVal > 0.0f &&
        maxNb >= 1U && maxNb <= 32U &&
        N >= 2048U && M >= 64U && M <= 1024U) {
        const uint32_t candCores = std::max<uint32_t>(1U, std::min<uint32_t>(aivNum, M));
        const uint32_t maxMyCnt = (M + candCores - 1U) / candCores;
        if (maxMyCnt <= 32U) {
            MODE = 3U;
            subMode = 2U;
            numCores = candCores;
            wsBytes = 0ULL;
        }
    }

    // 3c. General medium-scale zero-workspace vectorized streaming (MODE 3, subMode 0).
    if (MODE == 2U &&
        B >= 1U && B <= 30U &&
        (D == 2U || D == 3U) &&
        rVal > 0.0f &&
        maxNb >= 1U && maxNb <= 64U &&
        N >= 512U && M >= 1U && M <= 2048U &&
        (static_cast<uint64_t>(N) * static_cast<uint64_t>(M)) <= 40000000ULL) {
        const uint32_t candCores = std::max<uint32_t>(1U, std::min<uint32_t>(aivNum, numUnits));
        const uint32_t maxMyCnt = ((numUnits + candCores - 1U) / candCores) * qUnit;
        if (maxMyCnt <= 64U && (maxMyCnt * maxNb) <= 4096U) {
            MODE = 3U;
            subMode = 0U;
            numCores = candCores;
            wsBytes = 0ULL;
        }
    }

    // -------------------------------------------------------------------------
    // Tier 4: Large-Scale 3D Zero-Workspace Spatial-Hash Streaming Paths
    // -------------------------------------------------------------------------
    // 4a. Balanced 3D single-batch K=8 zero-workspace spatial-hash streaming (MODE 7, FP32 & FP16).
    if (MODE == 2U && (dtypeX == ge::DT_FLOAT || dtypeX == ge::DT_FLOAT16) && D == 3U && B == 1U &&
        rVal > 1.0e-18f && rVal < 1.0e18f && maxNb == 8U && aivNum == 40U &&
        N >= 4096U && N <= 65536U && M >= 2048U && M <= 40960U) {
        MODE = 7U;
        numCores = 40U;
        wsBytes = 0ULL;
    }

    // 4b. General 3D single-batch 8x5x1 zero-workspace spatial-hash streaming (MODE 8, FP32 & FP16, 1<=K<=32).
    if (MODE == 2U && (dtypeX == ge::DT_FLOAT || dtypeX == ge::DT_FLOAT16) && D == 3U && B == 1U &&
        rVal > 1.0e-18f && rVal < 1.0e18f && maxNb >= 1U && maxNb <= 32U && aivNum == 40U &&
        N >= 1024U && N <= 131072U && M >= 256U && M <= 65536U) {
        MODE = 8U;
        numCores = 40U;
        wsBytes = 0ULL;
    }

    // -------------------------------------------------------------------------
    // Tier 5: Large-Scale General Dual-Grid Spatial Hash (MODE 1)
    // -------------------------------------------------------------------------
    if (MODE == 2U &&
        B >= 1U && B <= 64U &&
        (D == 2U || D == 3U) &&
        rVal > 1.0e-18f && rVal < 1.0e18f &&
        maxNb >= 1U && maxNb <= 64U &&
        N <= 1000000U && M <= 1000000U &&
        (static_cast<uint64_t>(N) * static_cast<uint64_t>(M)) >= 2000000ULL) {
        const uint32_t myXMax = (((N + 15U) >> 4) + aivNum - 1U) / aivNum * 16U;
        const uint32_t myYMax = (((M + 15U) >> 4) + aivNum - 1U) / aivNum * 16U;
        if (myXMax <= 32760U && myYMax <= 32760U) {
            MODE = 1U;
            numCores = aivNum;

            const uint64_t T = (D == 3U) ? 512ULL : 256ULL;
            const uint64_t histBytes    = Align512(static_cast<uint64_t>(numCores) * T * 2ULL);
            const uint64_t xPack16Bytes = Align512(static_cast<uint64_t>(N) * 16ULL);
            const uint64_t yPack16Bytes = Align512(static_cast<uint64_t>(M) * 16ULL);
            const uint64_t xPack32Bytes = Align512(static_cast<uint64_t>(N) * 32ULL);
            const uint64_t yPack32Bytes = Align512(static_cast<uint64_t>(M) * 32ULL);
            const bool inUbXY16 = ((myXMax + myYMax) <= 1792U);
            const bool inUbXY32 = ((myXMax + myYMax) <= 1024U);
            const uint64_t bktBytes16 = inUbXY16 ? 0ULL : (Align512(static_cast<uint64_t>(N) * 2ULL) + Align512(static_cast<uint64_t>(M) * 2ULL));
            const uint64_t scratchDisjoint16 = histBytes * 2ULL + xPack16Bytes + yPack16Bytes + bktBytes16;
            const uint64_t scratchDisjoint32 = histBytes * 2ULL + xPack32Bytes + yPack32Bytes;
            const bool alignedK = ((maxNb & 3U) == 0U);

            // 3D single-batch Morton-grid streaming sub-mode when per-core query tile fits UB.
            const uint32_t padKHost   = alignedK ? maxNb : ((maxNb + 3U) & ~3U);
            const uint32_t padK8HostV = (padKHost + 7U) & ~7U;
            const uint32_t myQMaxV    = (M + numCores - 1U) / numCores;
            if (D == 3U && B == 1U && maxNb <= 32U &&
                N >= 8192U && N <= 65536U && M >= 2048U && M <= 40000U &&
                myYMax <= 1024U && myQMaxV <= 1024U && (myQMaxV * padK8HostV) <= 4096U) {
                subMode = 4U;
                pack32 = 1U;
                histDisjoint = 1U;
                const uint64_t bboxBytes  = Align512(static_cast<uint64_t>(numCores) * 32ULL);
                const uint64_t h64Bytes   = Align512(static_cast<uint64_t>(numCores) * 64ULL * 2ULL);
                const uint64_t xSoaStride = Align512(static_cast<uint64_t>(N) * 4ULL);
                wsBytes = bboxBytes + h64Bytes + yPack32Bytes + xSoaStride * 3ULL;
                if (!alignedK) {
                    wsBytes += Align512(static_cast<uint64_t>(M) * padKHost * 8ULL) * 2ULL;
                }
            } else {
                // General disjoint-workspace dual-grid spatial hash.
                subMode = 0U;
                pack32 = inUbXY32 ? 1U : 0U;
                histDisjoint = 1U;
                wsBytes = (pack32 != 0U) ? scratchDisjoint32 : scratchDisjoint16;
                if (!alignedK) {
                    const uint64_t padK = (static_cast<uint64_t>(maxNb) + 3ULL) & ~3ULL;
                    wsBytes += Align512(static_cast<uint64_t>(M) * padK * 8ULL) * 2ULL;
                }
            }
        }
    }

    ASCENDC_TPL_SEL_PARAM(context, DT_X, MODE);

    RadiusTilingData *tiling = context->GetTilingData<RadiusTilingData>();
    tiling->N = N;
    tiling->M = M;
    tiling->D = D;
    tiling->B = B;
    tiling->maxNb = maxNb;
    tiling->ignoreSame = ignoreSame;
    tiling->numCores = numCores;
    if (MODE == 0U) {
        const uint32_t baseU = numUnits / numCores;
        const uint32_t remU  = numUnits - baseU * numCores;
        tiling->pad0 = (qUnit & 0xFFFFU) | ((baseU & 0xFFU) << 16) | ((remU & 0xFFU) << 24);
    } else if (MODE == 4U || MODE == 5U || MODE == 10U || MODE == 11U) {
        const uint32_t baseQ = M / numCores;
        const uint32_t remQ  = M - baseQ * numCores;
        // Compact 64-bit tiling header for small UB-resident paths (single 8B scalar load).
        tiling->N = (N & 0x1FFU) | ((M & 0x1FFU) << 9) | ((baseQ & 0x3FU) << 18) | ((remQ & 0x3FU) << 24);
        union { float f; uint32_t u; } r2u;
        r2u.f = rVal * rVal;
        tiling->M = r2u.u;
    } else {
        tiling->pad0 = (qUnit & 0xFFFFU) | (subMode << 16) | (histDisjoint << 20) | (pack32 << 21);
    }
    tiling->r = rVal;
    tiling->r2 = rVal * rVal;

    context->SetBlockDim(numCores);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = static_cast<size_t>(wsBytes);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    const gert::Shape *yShape = context->GetInputShape(1);
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    gert::Shape *outShape = context->GetOutputShape(0);
    if (yShape == nullptr || attrs == nullptr || outShape == nullptr) {
        return GRAPH_FAILED;
    }
    const int64_t *attrMaxNb = attrs->GetInt(1);
    const int64_t maxNb = (attrMaxNb != nullptr && *attrMaxNb > 0) ? *attrMaxNb : 32;
    const int64_t M = yShape->GetDim(0);
    outShape->SetDimNum(2);
    outShape->SetDim(0, 2);
    outShape->SetDim(1, M * maxNb);
    return GRAPH_SUCCESS;
}
static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, ge::DT_INT64);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class Radius : public OpDef {
public:
    explicit Radius(const char *name) : OpDef(name) {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("ptr_x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("ptr_y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("r").AttrType(OPTIONAL).Float(1.0);
        this->Attr("max_num_neighbors").AttrType(OPTIONAL).Int(32);
        this->Attr("ignore_same_index").AttrType(OPTIONAL).Bool();
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};
OP_ADD(Radius);
} // namespace ops
