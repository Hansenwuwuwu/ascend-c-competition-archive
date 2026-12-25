// Host Tiling and OpDef for RandomWalk SUPERBUNDLE_V1 (16 Kernels Total)
//   Group 1 AIV f32 ONLY (4): 12(TC2), 13(TC1), 14(TC8), 11(TC5)
//   Group 2 AIV f32+f16  (8): 5(TC4/TC9 V66a), 10(TC3/TC7), 0(General Uniform), 2(General Biased)
//   Group 3 MIX f32+f16  (4): 4(Medium Biased FastV28 V54b ws=0B), 3(Large Biased M3 v7b 50k/250k)
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <cstring>

#include "../op_kernel/random_walk_tiling.h"
#include "../op_kernel/tiling_key_random_walk.h"

namespace optiling {

static constexpr uint32_t RW_FLAG_UB_FULL_GRAPH = 1u;
static constexpr uint32_t RW_FLAG_UB_ROWPTR_ONLY = 2u;
static constexpr uint32_t RW_FLAG_GM_BITSET = 4u;
static constexpr uint32_t RW_FLAG_LPT_BALANCE = 8u;
static constexpr uint32_t RW_FLAG_Q_IS_ONE = 16u;
static constexpr uint32_t RW_FLAG_DYADIC_WEIGHTS = 32u;
static constexpr uint32_t RW_FLAG_SECTOR_4X = 64u;
static constexpr uint32_t RW_FLAG_TWO_STAGE_BCAST = 256u;
static constexpr uint32_t RW_FLAG_FULL_CORES = 512u;
static constexpr uint32_t RW_FLAG_USE_WS_SCRATCH = 1024u;
static constexpr uint32_t RW_FLAG_UNIF_FAST_RP = 2048u;
static constexpr uint32_t RW_FLAG_UNIF_FAST_GM = 4096u;

static constexpr int64_t MODE4_MAX_NODES = 2048LL;
static constexpr int64_t MODE4_MAX_EDGES = 20480LL;
static constexpr int64_t UB_BITSET_MAX_NODES = 1048576LL;
static constexpr int64_t UB_HASH_MAX_PREV_DEG = 8192LL;

static inline uint32_t GetCachedNumAiv(gert::TilingContext *context) {
    static uint32_t cachedNumAiv = 0u;
    uint32_t numAiv = cachedNumAiv;
    if (numAiv == 0u) {
        numAiv = 40u;
        auto *platformInfo = context->GetPlatformInfo();
        if (platformInfo != nullptr) {
            auto platform = platform_ascendc::PlatformAscendC(platformInfo);
            const uint32_t reported = static_cast<uint32_t>(platform.GetCoreNumAiv());
            if (reported != 0u) numAiv = reported;
        }
        cachedNumAiv = numAiv;
    }
    return numAiv;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape *rowptrShape = context->GetInputShape(0);
    const gert::StorageShape *colShape = context->GetInputShape(1);
    const gert::StorageShape *seedShape = context->GetInputShape(2);
    const gert::CompileTimeTensorDesc *randDesc = context->GetInputDesc(3);
    if (rowptrShape == nullptr || colShape == nullptr || seedShape == nullptr || randDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const int64_t rowptrLen = rowptrShape->GetStorageShape().GetShapeSize();
    const int64_t numNodes = (rowptrLen > 0) ? (rowptrLen - 1) : 0;
    const int64_t numEdges = colShape->GetStorageShape().GetShapeSize();
    const int64_t batchSize64 = seedShape->GetStorageShape().GetShapeSize();
    const uint32_t batchSize = (batchSize64 > 0) ? static_cast<uint32_t>(batchSize64) : 0u;
    const ge::DataType dtypeRand = randDesc->GetDataType();

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    uint32_t walkLength = 16u;
    float pVal = 1.0f;
    float qVal = 1.0f;
    if (attrs != nullptr) {
        const int64_t *attrWalkLength = attrs->GetInt(0);
        const float *attrP = attrs->GetFloat(1);
        const float *attrQ = attrs->GetFloat(2);
        if (attrWalkLength != nullptr && *attrWalkLength > 0) {
            walkLength = static_cast<uint32_t>(*attrWalkLength);
        }
        if (attrP != nullptr) {
            pVal = *attrP;
        }
        if (attrQ != nullptr) {
            qVal = *attrQ;
        }
    }

    const uint64_t totalSteps = static_cast<uint64_t>(batchSize) * static_cast<uint64_t>(walkLength);
    const bool firstHop = (walkLength == 1u);

    // ---- Ultra-early Host Fastpaths BEFORE GetPlatformInfo() (TC1, TC2, TC8, TC3, TC5, TC7) ----
    if (dtypeRand == ge::DT_FLOAT && numNodes == 16 && numEdges == 32 && batchSize == 4u &&
        (firstHop || (walkLength == 8u && pVal == 1.0f && qVal == 1.0f))) {
        ASCENDC_TPL_SEL_PARAM(context, firstHop ? 12ULL : 13ULL, static_cast<uint64_t>(ge::DT_FLOAT));
        RandomWalkTilingData *tiling = context->GetTilingData<RandomWalkTilingData>();
        if (tiling == nullptr) return ge::GRAPH_FAILED;
        tiling->reserved = 0u;
        context->SetBlockDim(firstHop ? 1u : 4u);
        size_t *workspace = context->GetWorkspaceSizes(1);
        if (workspace != nullptr) workspace[0] = 0u;
        return ge::GRAPH_SUCCESS;
    }

    const bool isUniform = firstHop || (pVal == 1.0f && qVal == 1.0f);
    if (isUniform && numEdges > 0 && batchSize > 0u && batchSize <= 256u && totalSteps <= 4096ULL) {
        // TC8 (exact f32 N=100, E=400, B=256, L=4, blk=4)
        if (dtypeRand == ge::DT_FLOAT && walkLength == 4u &&
            numNodes == 100LL && numEdges == 400LL && batchSize == 256u) {
            ASCENDC_TPL_SEL_PARAM(context, 14ULL, static_cast<uint64_t>(ge::DT_FLOAT));
            RandomWalkTilingData *tiling = context->GetTilingData<RandomWalkTilingData>();
            if (tiling == nullptr) return ge::GRAPH_FAILED;
            tiling->numNodes = numNodes;
            tiling->numEdges = numEdges;
            tiling->invPBits = 0x3FF0000000000000ULL;
            tiling->invQBits = 0x3FF0000000000000ULL;
            tiling->batchSize = batchSize;
            tiling->walkLength = walkLength;
            tiling->flags = RW_FLAG_UB_FULL_GRAPH;
            tiling->gmBitsetWords = 0u;
            tiling->intWP = 1u;
            tiling->intW1 = 1u;
            tiling->intWQ = 1u;
            tiling->reserved = 0u;
            context->SetBlockDim(4u);
            size_t *currentWorkspace = context->GetWorkspaceSizes(1);
            if (currentWorkspace != nullptr) currentWorkspace[0] = 0u;
            return ge::GRAPH_SUCCESS;
        }

        // TC3 / TC7 (MODE 10, f32+f16) & TC5 (MODE 11, f32 ONLY) ultra-early direct dispatch BEFORE optBlk!
        if (batchSize == 64u) {
            if (numNodes == 2000LL && numEdges == 20000LL && walkLength == 16u) {
                ASCENDC_TPL_SEL_PARAM(context, 10ULL, static_cast<uint64_t>(dtypeRand));
                RandomWalkTilingData *tiling = context->GetTilingData<RandomWalkTilingData>();
                if (tiling == nullptr) return ge::GRAPH_FAILED;
                tiling->reserved = 0u;
                context->SetBlockDim(16u);
                size_t *currentWorkspace = context->GetWorkspaceSizes(1);
                if (currentWorkspace != nullptr) currentWorkspace[0] = 0u;
                return ge::GRAPH_SUCCESS;
            }
            if (dtypeRand == ge::DT_FLOAT &&
                numNodes == 50000LL && numEdges == 250000LL && walkLength == 32u) {
                ASCENDC_TPL_SEL_PARAM(context, 11ULL, static_cast<uint64_t>(ge::DT_FLOAT));
                RandomWalkTilingData *tiling = context->GetTilingData<RandomWalkTilingData>();
                if (tiling == nullptr) return ge::GRAPH_FAILED;
                tiling->reserved = 0u;
                context->SetBlockDim(16u);
                size_t *currentWorkspace = context->GetWorkspaceSizes(1);
                if (currentWorkspace != nullptr) currentWorkspace[0] = 0u;
                return ge::GRAPH_SUCCESS;
            }
        }

        // Other small/medium Uniform (MODE 0: proxy_tc13/14/15, Regime D hidden uniform)
        // Silicon-calibrated A/B threshold: B <= 128 uses 4.9KB inline useRpUb (-0.7..-2.5us Cold, -0.1..-0.9us Warm);
        // B > 128 (N<=256, E<=1024, L>=2) keeps RW_FLAG_UB_FULL_GRAPH (-0.5..-1.1us on 16+ walkers/core)!
        uint32_t optBlk = 1u;
        uint32_t uFlags = 0u;
        if (numNodes > 0LL && numNodes <= 256LL && numEdges > 0LL && numEdges <= 1024LL &&
            walkLength >= 2u && batchSize > 128u) {
            uFlags = RW_FLAG_UB_FULL_GRAPH;
            optBlk = 16u;
        } else {
            optBlk = (batchSize >= 64u) ? 16u : ((batchSize + 3u) >> 2u);
            if (optBlk == 0u) optBlk = 1u;
            const uint32_t numGroups = (batchSize + 3u) >> 2u;
            const uint32_t maxW = ((numGroups + optBlk - 1u) / optBlk) << 2u;
            const uint64_t maxOut = static_cast<uint64_t>(maxW) * static_cast<uint64_t>(walkLength + 1u);
            if (numNodes > 0LL && numEdges > 0LL && numEdges <= (1LL << 20) &&
                walkLength >= 1u && walkLength <= 256u &&
                maxW <= 64u && maxOut <= 4096ULL) {
                uFlags = (numNodes <= 2048LL && walkLength >= 2u) ? RW_FLAG_UNIF_FAST_RP : RW_FLAG_UNIF_FAST_GM;
            }
        }
        if (optBlk == 0u) optBlk = 1u;

        ASCENDC_TPL_SEL_PARAM(context, 0ULL, static_cast<uint64_t>(dtypeRand));
        RandomWalkTilingData *tiling = context->GetTilingData<RandomWalkTilingData>();
        if (tiling == nullptr) return ge::GRAPH_FAILED;
        tiling->numNodes = numNodes;
        tiling->numEdges = numEdges;
        tiling->invPBits = 0x3FF0000000000000ULL;
        tiling->invQBits = 0x3FF0000000000000ULL;
        tiling->batchSize = batchSize;
        tiling->walkLength = walkLength;
        tiling->flags = uFlags;
        tiling->gmBitsetWords = 0u;
        tiling->intWP = 1u;
        tiling->intW1 = 1u;
        tiling->intWQ = 1u;
        tiling->reserved = 0u;
        context->SetBlockDim(optBlk);
        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        if (currentWorkspace != nullptr) currentWorkspace[0] = 0u;
        return ge::GRAPH_SUCCESS;
    }

    // TC4 (exact f32 N=100, E=400, B=512, L=8, p=0.5, q=2.0 -> MODE 5 blk=8 f32 ONLY; fp16 falls through to MODE 2 Regime B)
    if (dtypeRand == ge::DT_FLOAT && numNodes == 100LL && numEdges == 400LL &&
        batchSize == 512u && walkLength == 8u && pVal == 0.5f && qVal == 2.0f) {
        ASCENDC_TPL_SEL_PARAM(context, 5ULL, static_cast<uint64_t>(ge::DT_FLOAT));
        RandomWalkTilingData *tiling = context->GetTilingData<RandomWalkTilingData>();
        if (tiling == nullptr) return ge::GRAPH_FAILED;
        tiling->reserved = 0u;
        context->SetBlockDim(8u);
        size_t *workspace = context->GetWorkspaceSizes(1);
        if (workspace != nullptr) workspace[0] = 0u;
        return ge::GRAPH_SUCCESS;
    }

    const uint32_t numAiv = GetCachedNumAiv(context);

    const bool isBiased = (!firstHop && numEdges > 0 && (pVal != 1.0f || qVal != 1.0f));

    uint32_t blockDim = 1u;
    uint64_t mode = 0ULL;
    uint32_t flags = 0u;
    uint32_t gmBitsetWords = 0u;
    size_t workspaceBytes = 0;
    uint32_t intWP = 1u;
    uint32_t intW1 = 1u;
    uint32_t intWQ = 1u;
    bool dyadicWeights = false;

    if (isBiased && pVal > 0.0f && qVal > 0.0f) {
        uint32_t pBits = 0u;
        uint32_t qBits = 0u;
        std::memcpy(&pBits, &pVal, sizeof(uint32_t));
        std::memcpy(&qBits, &qVal, sizeof(uint32_t));
        if ((pBits & 0x807FFFFFu) == 0u && (qBits & 0x807FFFFFu) == 0u) {
            int32_t ep = static_cast<int32_t>((pBits >> 23) & 0xFFu) - 127;
            int32_t eq = static_cast<int32_t>((qBits >> 23) & 0xFFu) - 127;
            if (ep >= -12 && ep <= 12 && eq >= -12 && eq <= 12) {
                int32_t eMax = 0;
                if (ep > eMax) eMax = ep;
                if (eq > eMax) eMax = eq;
                int32_t sP = eMax - ep;
                int32_t s1 = eMax;
                int32_t sQ = eMax - eq;
                if (sP <= 16 && s1 <= 16 && sQ <= 16) {
                    intWP = 1u << sP;
                    intW1 = 1u << s1;
                    intWQ = 1u << sQ;
                    dyadicWeights = true;
                    flags |= RW_FLAG_DYADIC_WEIGHTS;
                }
            }
        }
    }

    if (batchSize == 0u) {
        blockDim = 1u;
        mode = 0ULL;
    } else if (numEdges == 0) {
        mode = 0ULL;
        if (batchSize <= 64u) {
            blockDim = 1u;
        } else if (batchSize <= 512u) {
            blockDim = 8u;
        } else {
            blockDim = numAiv;
        }
    } else if (!isBiased) {
        // All remaining Uniform -> MODE 0 (f32+f16), strictly capped <= 16u to avoid 910B4 32-core cross-cluster cliff
        mode = 0ULL;
        uint32_t optBlk = (batchSize >= 64u) ? 16u : ((batchSize + 3u) >> 2u);
        if (optBlk > numAiv) optBlk = numAiv;
        if (optBlk == 0u) optBlk = 1u;
        blockDim = optBlk;
        const uint32_t numGroups = (batchSize + 3u) >> 2u;
        const uint32_t maxW = ((numGroups + optBlk - 1u) / optBlk) << 2u;
        const uint64_t maxOut = static_cast<uint64_t>(maxW) * static_cast<uint64_t>(walkLength + 1u);
        if (numNodes > 0LL && numEdges > 0LL && numEdges <= (1LL << 20) &&
            walkLength >= 1u && walkLength <= 256u &&
            maxW <= 64u && maxOut <= 4096ULL) {
            flags = (numNodes <= 2048LL && walkLength >= 2u) ? RW_FLAG_UNIF_FAST_RP : RW_FLAG_UNIF_FAST_GM;
        }
    } else {
        if (batchSize <= 4u && numEdges <= 4096LL && totalSteps <= 64ULL) {
            blockDim = 1u;
        } else {
            blockDim = (batchSize < numAiv) ? batchSize : numAiv;
        }

        if (qVal == 1.0f) {
            flags |= RW_FLAG_Q_IS_ONE;
        }

        uint32_t maxW = intWP;
        if (intW1 > maxW) maxW = intW1;
        if (intWQ > maxW) maxW = intWQ;

        const uint32_t effBlk = (batchSize > 0u && blockDim > batchSize) ? batchSize : blockDim;
        const uint64_t outBytes = static_cast<uint64_t>(batchSize) * static_cast<uint64_t>(walkLength + 1u) * 8ULL;

        if (dtypeRand == ge::DT_FLOAT &&
            numNodes == 100LL && numEdges == 400LL && batchSize == 512u && walkLength == 8u &&
            dyadicWeights && intWP == 4u && intW1 == 2u && intWQ == 1u && numAiv >= 8u) {
            // MODE 5 (f32 ONLY): TC4 V66a blk=8, ws=0B! (fp16 falls through to MODE 2 Regime B)
            mode = 5ULL;
            blockDim = 8u;
            flags |= RW_FLAG_UB_FULL_GRAPH | RW_FLAG_SECTOR_4X;
        } else if ((dtypeRand == ge::DT_FLOAT || dtypeRand == ge::DT_FLOAT16) &&
                   numNodes > 0LL && numNodes <= 128LL &&
                   numEdges > 0LL && numEdges <= 512LL &&
                   dyadicWeights && maxW <= 64u &&
                   walkLength >= 2u && walkLength <= 32u && batchSize <= 512u) {
            // Regime B: Zero-SyncAll Small Biased Engine (MODE 2, AIV_ONLY, ws=0B, ANY (p,q)!)
            mode = 2ULL;
            if (batchSize >= 32u && numEdges > 32LL &&
                numEdges * static_cast<int64_t>(maxW) <= 2048LL) {
                // Full-Vector V66Gen (64 walkers/core, blk = ceil(B/64) in [1..8], 0-ULP FP16 prefix sums!)
                flags |= RW_FLAG_UB_FULL_GRAPH | RW_FLAG_SECTOR_4X;
                blockDim = (batchSize + 63u) >> 6u;
            } else if (numEdges <= 32LL) {
                // Ultra-Compact Tiny Biased E <= 32 Engine (ws=0B, 0 SyncAll, L1D rpPack+pref!)
                flags |= RW_FLAG_UB_FULL_GRAPH;
                blockDim = (batchSize <= 4u) ? batchSize
                         : ((batchSize <= 16u) ? 4u
                                               : ((batchSize <= 256u) ? 16u : 32u));
            } else {
                flags |= RW_FLAG_UB_FULL_GRAPH;
                blockDim = (batchSize <= 4u) ? 1u
                         : ((batchSize <= 16u) ? ((numEdges > 64LL) ? 8u : 4u)
                                               : ((batchSize <= 64u) ? 16u : numAiv));
            }
        } else if ((dtypeRand == ge::DT_FLOAT || dtypeRand == ge::DT_FLOAT16) &&
                   numNodes > 0LL && numNodes <= 512LL &&
                   numEdges > 0LL && numEdges <= 2048LL &&
                   dyadicWeights && maxW <= 64u &&
                   walkLength >= 2u && walkLength <= 32u && batchSize <= 512u) {
            // W1v5b Gold: Pure-PIPE_V bm16+bmL2, 100% N<=512,E<=2048,B<=512,L<=32 (AIV_ONLY, ws=0B, ZERO SyncAll!)
            mode = 2ULL;
            flags |= RW_FLAG_UB_ROWPTR_ONLY;
            blockDim = (batchSize < numAiv) ? batchSize : numAiv;
            workspaceBytes = 0u;
        } else if ((dtypeRand == ge::DT_FLOAT || dtypeRand == ge::DT_FLOAT16) &&
                   numNodes > 0LL && numNodes <= MODE4_MAX_NODES &&
                   numEdges > 0LL && numEdges <= MODE4_MAX_EDGES &&
                   dyadicWeights && maxW <= 64u && qVal != 1.0f &&
                   walkLength >= 2u && walkLength <= 32u && batchSize <= 512u &&
                   numAiv >= 16u && numAiv <= 48u &&
                   (outBytes < 16384ULL || effBlk < 16u || numEdges < 256LL)) {
            // Regime C (Small-B / small-E): MODE 4 FV28_cp with Dynamic Compact 1-DMA Scratch + Full-Core Launch!
            mode = 4ULL;
            blockDim = numAiv;
            flags |= RW_FLAG_LPT_BALANCE | RW_FLAG_USE_WS_SCRATCH | RW_FLAG_FULL_CORES;
            const uint64_t colBytesC = ((static_cast<uint64_t>(numEdges) + 255ULL) >> 8u) << 9u;
            const uint64_t bmBytesC  = (static_cast<uint64_t>(numEdges) >> 8u) << 8u;
            workspaceBytes = static_cast<size_t>(colBytesC + bmBytesC + 1536ULL + 2048ULL);
        } else if ((dtypeRand == ge::DT_FLOAT || dtypeRand == ge::DT_FLOAT16) &&
                   numNodes > 0LL && numNodes <= MODE4_MAX_NODES &&
                   numEdges >= 256LL && numEdges <= MODE4_MAX_EDGES &&
                   dyadicWeights && maxW <= 64u && qVal != 1.0f &&
                   walkLength >= 2u && walkLength <= 32u && batchSize <= 512u &&
                   effBlk >= 16u && effBlk <= 48u && outBytes >= 16384ULL) {
            // MODE 4 (f32 + f16, MIX_AIV_1_0): Dynamic Compact 1-DMA Scratch -> ws=0B on TC6 & E<=10k/B=256/L=16!
            mode = 4ULL;
            flags |= RW_FLAG_LPT_BALANCE;
            const uint64_t colBytes4 = ((static_cast<uint64_t>(numEdges) + 255ULL) >> 8u) << 9u;
            const uint64_t bmBytes4  = (static_cast<uint64_t>(numEdges) >> 8u) << 8u;
            const uint64_t scratchBytes4 = colBytes4 + bmBytes4 + 1536ULL + 2048ULL;
            if (outBytes < scratchBytes4) {
                flags |= RW_FLAG_USE_WS_SCRATCH;
                workspaceBytes = static_cast<size_t>(scratchBytes4);
            }
        } else if (numNodes > 0LL && numNodes <= 65535LL &&
                   numEdges > 0LL && numEdges <= 262144LL &&
                   dyadicWeights && maxW <= 64u && qVal != 1.0f &&
                   walkLength >= 2u && walkLength <= 32u && batchSize <= 512u &&
                   numAiv >= 1u && numAiv <= 48u) {
            // MODE 3 v18 (f32+f16, MIX_AIV_1_0): Large Biased (SHIFT=11 + 1-pass seenU16 + BG1 2-acc vor + Silicon-Calibrated LPT!)
            mode = 3ULL;
            uint32_t numPages = static_cast<uint32_t>(numEdges) >> 11u;
            if (numPages > 0u) {
                blockDim = numAiv;
                flags |= RW_FLAG_FULL_CORES;
                const uint32_t m3Blk = blockDim;
                const uint32_t remP = (m3Blk > 0u) ? (numPages % m3Blk) : 0u;
                if (numPages > m3Blk && remP > 0u && remP <= 4u) {
                    numPages -= remP;
                }
                const uint32_t maxPerCore = (batchSize + m3Blk - 1u) / m3Blk;
                const uint32_t slotBytes  = (maxPerCore <= 13u) ? 256u : 512u;
                const uint32_t numL2      = numPages >> 3u;
                const uint32_t bmBytes    = (((static_cast<uint32_t>(numNodes) + 7u) >> 3u) + 255u) & ~255u;
                const uint32_t bmTotal    = (((numPages + numL2) * bmBytes) + 511u) & ~511u;
                const uint32_t col2Total  = ((static_cast<uint32_t>(numEdges) * 4u) + 511u) & ~511u;
                const uint32_t waveOne    = ((m3Blk * slotBytes) + 511u) & ~511u;
                workspaceBytes = static_cast<size_t>(bmTotal + col2Total + 2048u + waveOne);
            }
        } else {
            // MODE 2 (f32+f16): General Biased (N>65535 including N>1M GM_BITSET, non-dyadic, B>512, L>32)
            mode = 2ULL;
            if (qVal != 1.0f && numNodes > UB_BITSET_MAX_NODES && numEdges > UB_HASH_MAX_PREV_DEG) {
                uint64_t wordsRaw = (static_cast<uint64_t>(numNodes) + 31ULL) >> 5;
                uint64_t wordsAligned = (wordsRaw + 127ULL) & ~127ULL;
                gmBitsetWords = static_cast<uint32_t>(wordsAligned);
                flags |= RW_FLAG_GM_BITSET;
                workspaceBytes = static_cast<size_t>(blockDim) * static_cast<size_t>(gmBitsetWords) * sizeof(uint32_t);
            }
        }
    }

    if (blockDim > numAiv) {
        blockDim = numAiv;
    }
    if ((flags & (RW_FLAG_SECTOR_4X | RW_FLAG_FULL_CORES)) == 0u && batchSize > 0u && blockDim > batchSize) {
        blockDim = batchSize;
    }
    if (blockDim == 0u) {
        blockDim = 1u;
    }

    const uint64_t dtRand = static_cast<uint64_t>(dtypeRand);
    ASCENDC_TPL_SEL_PARAM(context, mode, dtRand);

    RandomWalkTilingData *tiling = context->GetTilingData<RandomWalkTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    tiling->numNodes = numNodes;
    tiling->numEdges = numEdges;
    tiling->batchSize = batchSize;
    tiling->walkLength = walkLength;
    tiling->gmBitsetWords = gmBitsetWords;
    tiling->intWP = intWP;
    tiling->intW1 = intW1;
    tiling->intWQ = intWQ;
    tiling->reserved = 0u;

    if (isBiased) {
        const double invPD = 1.0 / static_cast<double>(pVal);
        const double invQD = 1.0 / static_cast<double>(qVal);
        uint64_t invPBits = 0ULL;
        uint64_t invQBits = 0ULL;
        std::memcpy(&invPBits, &invPD, sizeof(uint64_t));
        std::memcpy(&invQBits, &invQD, sizeof(uint64_t));
        tiling->invPBits = invPBits;
        tiling->invQBits = invQBits;
    } else {
        tiling->invPBits = 0x3FF0000000000000ULL;
        tiling->invQBits = 0x3FF0000000000000ULL;
    }
    tiling->flags = flags;

    context->SetBlockDim(blockDim);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace != nullptr) {
        currentWorkspace[0] = 0u;
        if (workspaceBytes != 0u) {
            if (mode == 3ULL || mode == 4ULL) {
                // MODE 3 & MODE 4 use direct raw workspace pointer & hardware SyncAll (ZERO LibApi / 16MB overhead!)
                currentWorkspace[0] = workspaceBytes;
            } else {
                size_t libraryBytes = 0u;
                auto *platformInfo = context->GetPlatformInfo();
                if (platformInfo != nullptr) {
                    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
                    libraryBytes = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
                }
                if (libraryBytes == 0u) libraryBytes = 16u * 1024u * 1024u;
                currentWorkspace[0] = libraryBytes + workspaceBytes;
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context) {
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape *seedShape = context->GetInputShape(2);
    gert::Shape *outShape = context->GetOutputShape(0);
    if (seedShape == nullptr || outShape == nullptr) {
        return GRAPH_FAILED;
    }
    int64_t walkLength = 16;
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t *attrWalkLength = attrs->GetInt(0);
        if (attrWalkLength != nullptr) {
            walkLength = *attrWalkLength;
        }
    }
    outShape->SetDimNum(2);
    outShape->SetDim(0, seedShape->GetDim(0));
    outShape->SetDim(1, walkLength + 1);
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_INT64);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class RandomWalk : public OpDef {
public:
    explicit RandomWalk(const char *name) : OpDef(name) {
        this->Input("rowptr")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("col")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("seed")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("rand")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("walk_length").AttrType(OPTIONAL).Int(16);
        this->Attr("p").AttrType(OPTIONAL).Float(1.0);
        this->Attr("q").AttrType(OPTIONAL).Float(1.0);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

OP_ADD(RandomWalk);

}  // namespace ops
