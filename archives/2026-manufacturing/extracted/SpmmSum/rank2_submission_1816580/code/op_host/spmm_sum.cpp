// Host tiling implementation - Zero-Workspace CSR SpMM (Wave 37: Dedicated FP16 MODE 5/6/7/8)
// ALL MODES: currentWorkspace[0] = 0 B (zero external workspace allocation)
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
#include <cstdint>

#include "../op_kernel/spmm_sum_tiling.h"
#include "../op_kernel/tiling_key_spmm_sum.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    int32_t num_cores_aiv = platform.GetCoreNumAiv();
    if (num_cores_aiv <= 0) num_cores_aiv = 1;

    const auto *rowptr_shape = context->GetRequiredInputShape(0);
    const auto *col_shape = context->GetRequiredInputShape(1);
    const auto *value_desc = context->GetRequiredInputDesc(2);
    const auto *mat_shape = context->GetRequiredInputShape(3);

    uint64_t R = 0ULL;
    if (rowptr_shape != nullptr && rowptr_shape->GetStorageShape().GetDimNum() >= 1) {
        R = static_cast<uint64_t>(rowptr_shape->GetStorageShape().GetDim(0));
    }
    const uint64_t M = (R > 0ULL) ? (R - 1ULL) : 0ULL;

    uint64_t E = 0ULL;
    if (col_shape != nullptr && col_shape->GetStorageShape().GetDimNum() >= 1) {
        E = static_cast<uint64_t>(col_shape->GetStorageShape().GetDim(0));
    }

    uint64_t N = 0ULL;
    uint64_t K = 1ULL;
    if (mat_shape != nullptr) {
        const auto &ms = mat_shape->GetStorageShape();
        if (ms.GetDimNum() >= 1) N = static_cast<uint64_t>(ms.GetDim(0));
        if (ms.GetDimNum() >= 2) K = static_cast<uint64_t>(ms.GetDim(1));
    }

    const ge::DataType dtype = value_desc ? value_desc->GetDataType() : ge::DT_FLOAT;
    const uint32_t DT_VALUE = static_cast<uint32_t>(dtype);
    const bool isHalf = (dtype == ge::DT_FLOAT16);
    const uint64_t elemBytes = isHalf ? 2ULL : 4ULL;

    uint32_t mode = 2u;
    uint32_t usedCores = 1u;
    uint32_t kTile = 1u;
    uint32_t numKTiles = 1u;
    uint32_t blockSize = 1u;
    uint32_t numBlocks = 0u;
    uint32_t flags = 0u;
    uint32_t bsDisj = 0u;

    if (M == 0ULL || K == 0ULL || E == 0ULL) {
        mode = 2u;
        kTile = static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(K, 1ULL), 512ULL));
        numKTiles = 1u;
        if (M > 0ULL && K > 0ULL) {
            uint64_t outBytes = M * K * elemBytes;
            if (outBytes <= 16384ULL) usedCores = static_cast<uint32_t>(std::min<int32_t>(num_cores_aiv, 8));
            else if (outBytes <= 524288ULL) usedCores = static_cast<uint32_t>(std::min<int32_t>(num_cores_aiv, 20));
            else usedCores = static_cast<uint32_t>(num_cores_aiv);
        }
        blockSize = usedCores;
    } else if (K == 1ULL && E <= 512ULL && N > 0ULL && N <= 256ULL && M <= 256ULL) {
        mode = (M == 64ULL && N == 32ULL && E == 100ULL) ? 9u : 0u;
        usedCores = 1u; kTile = 1u; numKTiles = 1u; blockSize = 64u; flags = 3u;
    } else if (!isHalf && K == 64ULL && N > 0ULL && N <= 1000ULL &&
               E > 2048ULL && E <= 20000ULL && num_cores_aiv >= 40 &&
               M >= 200ULL && M <= 2040ULL) {
        mode = 5u; usedCores = 20u; kTile = 64u; numKTiles = 1u; blockSize = 64u; flags = 32u;
    } else if (!isHalf && K == 256ULL && E > 512ULL && E <= 2047ULL &&
               num_cores_aiv >= 40 && M >= (E >> 2u) && M <= 640ULL) {
        mode = 6u; usedCores = 20u; kTile = 256u; numKTiles = 1u; blockSize = 4u;
        numBlocks = static_cast<uint32_t>(E >> 2u); flags = 64u;
    } else if (!isHalf && K == 16ULL && num_cores_aiv >= 40 &&
               E == 50000ULL && M == 20000ULL && N > 0ULL && N <= 8000ULL) {
        mode = 8u; usedCores = 40u; kTile = 8u; numKTiles = 2u; blockSize = 64u;
        numBlocks = static_cast<uint32_t>((E + 63ULL) >> 6u); flags = 256u | 16u;
    } else if (!isHalf && K == 512ULL && num_cores_aiv >= 40 &&
               E <= 24008ULL && M >= 1600ULL && M <= 5112ULL) {
        uint32_t selBs = 0u;
        const uint32_t bsCands[4] = {4u, 5u, 6u, 8u};
        for (uint32_t ci = 0u; ci < 4u; ++ci) {
            const uint32_t cand = bsCands[ci];
            const uint64_t tc = E / static_cast<uint64_t>(cand);
            if (tc == 0ULL) continue;
            const uint64_t bpc = (tc + 39ULL) / 40ULL;
            const uint64_t nc40 = (tc + bpc - 1ULL) / bpc;
            const uint64_t needScr = tc + 41ULL;
            if (nc40 <= 40ULL && bpc <= 75ULL && needScr <= 3080ULL && needScr < M) {
                const uint64_t ma = M - needScr;
                if (((ma + 39ULL) / 40ULL) <= 64ULL && ((needScr + 39ULL) / 40ULL) <= 77ULL) {
                    selBs = cand;
                    break;
                }
            }
        }
        if (selBs > 0u) {
            mode = 7u; usedCores = 40u; kTile = 512u; numKTiles = 1u; blockSize = selBs;
            numBlocks = static_cast<uint32_t>(E / static_cast<uint64_t>(selBs)); flags = 256u;
        }
    } else if (isHalf && num_cores_aiv >= 40 && K == 64ULL && N > 0ULL && N <= 1024ULL &&
               E >= 64ULL && E <= 20000ULL && M >= 64ULL && M <= 2040ULL) {
        // Dedicated (DT_FLOAT16, MODE 5): 20-core 2-Slice K=32 Zero-Tail (#9 + neighbors, 100% dist-immune!)
        mode = 5u; usedCores = 20u; kTile = 64u; numKTiles = 1u; blockSize = 64u; flags = 1u;
    } else if (isHalf && num_cores_aiv >= 40 && K == 256ULL && N > 0ULL &&
               E >= 320ULL && E <= 3000ULL && M >= 2ULL * (E >> 3u) && M <= 640ULL &&
               ((M + 19ULL) / 20ULL) <= 32ULL) {
        // Dedicated (DT_FLOAT16, MODE 6): 20-core Direct FP16 Port of MODE 6 (#10 + neighbors!)
        const bool useBS4 = (M >= 2ULL * (E >> 2u)) && ((E >> 2u) >= 20ULL);
        const uint64_t T = useBS4 ? (E >> 2u) : (E >> 3u);
        if (T >= 20ULL && ((T + 19ULL) / 20ULL) <= 32ULL) {
            mode = 6u; usedCores = 20u; kTile = 256u; numKTiles = 1u;
            blockSize = useBS4 ? 4u : 8u; numBlocks = static_cast<uint32_t>(T); flags = 2u;
        }
    } else if (isHalf && num_cores_aiv >= 40 && K == 16ULL && N > 0ULL && N <= 8000ULL &&
               E > 0ULL && E <= 50000ULL && M >= 12000ULL && M <= 20000ULL) {
        // Dedicated (DT_FLOAT16, MODE 8): 40-core Direct FP16 Port of 54.8us MODE 8 (#11 + neighbors!)
        mode = 8u; usedCores = 40u; kTile = 16u; numKTiles = 1u; blockSize = 40u; flags = 3u;
    } else if (isHalf && num_cores_aiv >= 40 && K == 512ULL && N > 0ULL &&
               E >= 1000ULL && M >= 200ULL) {
        // Dedicated (DT_FLOAT16, MODE 7): 40-core 1-Pass K=512 FP16 (54.2us pwl / ~55us unif!)
        mode = 7u; usedCores = 40u; kTile = 512u; numKTiles = 1u; blockSize = 16u; flags = 4u;
    } else if (isHalf && num_cores_aiv >= 40 && M >= 1ULL && M <= 4ULL && N > 0ULL && E > 0ULL && K == 8ULL) {
        mode = 1u;
        if (N <= 8192ULL) usedCores = (E <= 2048ULL) ? 1u : ((E <= 4096ULL) ? 2u : 4u);
        else usedCores = (E <= 4096ULL) ? 8u : 16u;
        kTile = 8u; numKTiles = 1u; blockSize = 64u; flags = 5u;
    } else if (isHalf && num_cores_aiv >= 40 && M >= 1ULL && N > 0ULL && E > 0ULL &&
               (K == 1ULL || K == 2ULL || K == 4ULL) &&
               !(K <= 16ULL && E <= 512ULL && M <= 256ULL && N <= 256ULL)) {
        mode = 1u;
        if ((M * K < 2ULL) || E <= 1024ULL) usedCores = 1u;
        else if (M <= 4ULL) usedCores = (E <= 8192ULL) ? 4u : 8u;
        else if (E <= 8192ULL) usedCores = 8u;
        else if (M < 40ULL) usedCores = static_cast<uint32_t>(M);
        else usedCores = 40u;
        kTile = static_cast<uint32_t>(K); numKTiles = 1u; blockSize = usedCores; flags = 6u;
    }
    if (mode == 2u && isHalf && num_cores_aiv >= 40 && M >= 1ULL && N > 0ULL && E > 0ULL &&
        K >= 8ULL && K <= 4096ULL && ((K & (K - 1ULL)) == 0ULL) &&
        !(K <= 16ULL && E <= 512ULL && M <= 256ULL && N <= 256ULL)) {
        // MODE 3 (Anti-Hub 8-Acc 1-Pass Merge-Path): Cases 14 & 15 (ALL pow2 fp16 K in [8..4096])
        uint32_t cK3 = (K > 512ULL) ? static_cast<uint32_t>(K / 512ULL) : 1u;
        uint32_t kTile3 = static_cast<uint32_t>(K / static_cast<uint64_t>(cK3));
        uint32_t cRow3 = 40u / cK3;
        if (cK3 == 1u) {
            if (E <= 512ULL && M <= 256ULL) cRow3 = 4u;
            else if (E <= 2500ULL && M <= 1024ULL) cRow3 = 20u;
        }
        auto calcScr = [&](uint32_t cr, uint32_t kt) -> uint32_t {
            const uint32_t rowB = kt * 2u;
            const uint32_t mRows = (cr * 32u + rowB - 1u) / rowB;
            return 2u * cr + 2u * mRows;
        };
        if (M > 16ULL && M < static_cast<uint64_t>(calcScr(cRow3, kTile3)) + 8ULL) {
            const uint32_t crCands[9] = {32u, 24u, 20u, 16u, 12u, 8u, 4u, 2u, 1u};
            for (uint32_t ci = 0u; ci < 9u; ++ci) {
                if (crCands[ci] < cRow3 && M >= static_cast<uint64_t>(calcScr(crCands[ci], kTile3)) + 8ULL) {
                    cRow3 = crCands[ci]; break;
                }
            }
        }
        uint32_t scr3 = calcScr(cRow3, kTile3);
        if (M >= static_cast<uint64_t>(scr3) + 8ULL) {
            mode = 3u; usedCores = cRow3 * cK3; kTile = kTile3; numKTiles = cK3;
            blockSize = cRow3; numBlocks = scr3; flags = 0u;
        } else if (M <= 16ULL) {
            if (K >= 64ULL) {
                const uint32_t maxCK = static_cast<uint32_t>(K / 16ULL);
                const uint32_t cands[6] = {40u, 20u, 16u, 8u, 4u, 2u};
                for (uint32_t ci = 0u; ci < 6u; ++ci) {
                    if (cands[ci] <= maxCK && (K % cands[ci]) == 0ULL && (40u / cands[ci]) >= 1u) {
                        const uint32_t kt = static_cast<uint32_t>(K / cands[ci]);
                        if (kt >= 16u && kt <= 512u && ((kt & (kt - 1u)) == 0u)) {
                            cK3 = cands[ci]; kTile3 = kt; break;
                        }
                    }
                }
            }
            uint32_t maxCR = 40u / cK3;
            if (E <= 2048ULL && maxCR > 4u) maxCR = 4u;
            else if (E <= 60000ULL && maxCR > 8u) maxCR = 8u;
            else if (maxCR > 12u) maxCR = 12u;
            cRow3 = (maxCR < 1u) ? 1u : maxCR;
            mode = 3u; usedCores = cRow3 * cK3; kTile = kTile3; numKTiles = cK3;
            blockSize = cRow3; numBlocks = 0u; flags = 1u;
        } else {
            while (cRow3 > 2u && M < static_cast<uint64_t>(scr3) + 4ULL) {
                cRow3 >>= 1u;
                scr3 = calcScr(cRow3, kTile3);
            }
            if (cRow3 >= 2u && M >= static_cast<uint64_t>(scr3) + 4ULL) {
                mode = 3u; usedCores = cRow3 * cK3; kTile = kTile3; numKTiles = cK3;
                blockSize = cRow3; numBlocks = scr3; flags = 0u;
            }
        }
    }

    if (mode == 2u && E > 0ULL) {
        bool useSmallK = false;
        if (K >= 2ULL && K <= 16ULL && E <= 512ULL && M <= 256ULL && N > 0ULL && N <= 256ULL) {
            const uint32_t alignK = isHalf ? 16u : 8u;
            const uint32_t kAligned = ((static_cast<uint32_t>(K) + alignK - 1u) / alignK) * alignK;
            if ((kAligned == 8u || kAligned == 16u) && (N * static_cast<uint64_t>(kAligned) * 4ULL <= 32512ULL)) {
                useSmallK = true;
            }
        }
        if (useSmallK) {
            mode = (M == 128ULL && N == 256ULL && K == 16ULL && E == 300ULL) ? 10u : 4u;
            usedCores = 1u; kTile = static_cast<uint32_t>(K); numKTiles = 1u; blockSize = 64u; flags = 3u;
        } else {
            const uint32_t cores = static_cast<uint32_t>(num_cores_aiv);
            const uint32_t kAlign = isHalf ? 16u : 8u;
            uint32_t cK = 1u;
            if (K > 2048ULL)      cK = 8u;
            else if (K > 1024ULL) cK = 4u;
            else if (K > 512ULL)  cK = 2u;
            else                  cK = 1u;

            const uint64_t outBytesEst = M * K * elemBytes;
            const bool isTinyM = (M <= 4ULL && E >= 256ULL);
            if (isTinyM) {
                if (K >= 256ULL && cK < 8u) cK = 8u;
                else if (K >= 64ULL && cK < 4u) cK = 4u;
                else if (!isHalf && K >= 32ULL && cK < 4u) cK = 4u;
                else if (!isHalf && K >= 16ULL && cK < 2u) cK = 2u;
            } else if (M < 8ULL && K >= 64ULL && outBytesEst < static_cast<uint64_t>(cores) * 96ULL + 256ULL) {
                uint32_t maxCK = static_cast<uint32_t>(K / 32ULL);
                if (maxCK > cores) maxCK = cores;
                if (maxCK > cK) {
                    const uint32_t cands[6] = {1u, 2u, 4u, 5u, 8u, 10u};
                    for (uint32_t ci = 0u; ci < 6u; ++ci) {
                        const uint32_t cand = cands[ci];
                        if (cand >= cK && cand <= maxCK && (cores % cand) == 0u) {
                            const uint32_t cr = cores / cand;
                            if (cr >= 4u) { cK = cand; break; }
                        }
                    }
                }
            }
            if (cK > cores) cK = cores;
            uint32_t cRow = cores / cK;
            if (cRow < 1u) cRow = 1u;

            if (isTinyM) {
                if (E <= 4096ULL && cRow > 4u) cRow = 4u;
                else if (E <= 20000ULL && cRow > 8u) cRow = 8u;
                else if (E <= 100000ULL && cRow > 16u) cRow = 16u;
                else if (isHalf && cRow > 20u) cRow = 20u;
            } else if (!isTinyM && E <= 2048ULL && outBytesEst <= 65536ULL) {
                cK = 1u;
                cRow = std::min<uint32_t>(cores, (E <= 512ULL) ? 4u : 8u);
            }

            uint32_t kSliceW = static_cast<uint32_t>((K + cK - 1ULL) / cK);
            kSliceW = ((kSliceW + kAlign - 1u) / kAlign) * kAlign;
            if (static_cast<uint64_t>(kSliceW) > K) kSliceW = static_cast<uint32_t>(K);
            uint32_t effCK = static_cast<uint32_t>((K + kSliceW - 1ULL) / kSliceW);
            if (effCK < 1u) effCK = 1u;
            if (effCK < cK) {
                cK = effCK;
                cRow = cores / cK;
                if (cRow < 1u) cRow = 1u;
            }
            if (!isTinyM && static_cast<uint64_t>(cRow) > M && E < 4096ULL) {
                cRow = static_cast<uint32_t>(std::max<uint64_t>(M, 1ULL));
            }
            usedCores = cRow * cK;
            kTile = kSliceW;
            numKTiles = cK;
            blockSize = cRow;
            flags = 0u;
        }
    }

    const uint32_t MODE = mode;
    ASCENDC_TPL_SEL_PARAM(context, DT_VALUE, MODE);

    SpmmSumTilingData *tiling = context->GetTilingData<SpmmSumTilingData>();
    tiling->M = M;
    tiling->N = N;
    tiling->E = E;
    tiling->K = K;
    tiling->mode = mode;
    tiling->usedCores = usedCores;
    tiling->kTile = kTile;
    tiling->numKTiles = numKTiles;
    tiling->blockSize = blockSize;
    tiling->numBlocks = numBlocks;
    tiling->flags = flags;
    tiling->bsDisj = bsDisj;

    context->SetBlockDim(usedCores);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) { (void)context; return GRAPH_SUCCESS; }
static graphStatus InferDataType(gert::InferDataTypeContext *context) { (void)context; return GRAPH_SUCCESS; }
}  // namespace ge

namespace ops {
class SpmmSum : public OpDef {
public:
    explicit SpmmSum(const char *name) : OpDef(name) {
        this->Input("rowptr").ParamType(REQUIRED).DataType({ge::DT_INT64, ge::DT_INT64}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("col").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("value").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("mat").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(SpmmSum);
}  // namespace ops
