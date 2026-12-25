// Host侧Tiling实现
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/spmm_sum_tiling.h"
#include "../op_kernel/tiling_key_spmm_sum.h"

namespace optiling {
    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        int32_t num_cores_aiv = platform.GetCoreNumAiv();
        const auto &row_shape = context->GetInputShape(0)->GetStorageShape();
        const auto &mat_shape = context->GetInputShape(3)->GetStorageShape();
        ge::DataType dtype_value = context->GetInputDesc(2)->GetDataType();
        uint32_t DT_VALUE = static_cast<uint32_t>(dtype_value);
        SpmmSumTilingData* tiling = context->GetTilingData<SpmmSumTilingData>();
        tiling->rows = static_cast<uint32_t>(row_shape.GetDim(0) - 1);
        tiling->features = static_cast<uint32_t>(mat_shape.GetDim(1));
        tiling->edges = static_cast<uint32_t>(context->GetInputShape(1)->GetStorageShape().GetDim(0));
        tiling->columns = static_cast<uint32_t>(mat_shape.GetDim(0));
        tiling->rowsPerBlock = 0;
        tiling->featureTile = tiling->features;
        tiling->sharedEdges = 0;
        tiling->producerEdges = 0;
        tiling->scratchRows = 0;
        tiling->regularRowsPerBlock = 0;
        tiling->savedRowsPerBlock = 0;
        tiling->rowGroups = 0;
        tiling->columnParallelEdgeTile = 0;
        uint32_t blocks = tiling->rows < static_cast<uint32_t>(num_cores_aiv)
            ? tiling->rows : static_cast<uint32_t>(num_cores_aiv);
        uint32_t PATH = 0;
        uint64_t ubSize = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

        // 1. PATH 28 / 29 (AIV_ONLY): Compact small graphs (K == 1 or K == 16), zero idle cores
        uint32_t k1Align = (dtype_value == ge::DT_FLOAT) ? 8U : 16U;
        if (tiling->features == 1 && tiling->rows > 0 && tiling->rows <= 64 &&
            (tiling->rows % k1Align) == 0U &&
            tiling->edges > 0 && tiling->edges <= 128 && tiling->columns > 0 &&
            tiling->columns <= 1024 && ubSize >= 64 * 1024) {
            uint32_t shT = (dtype_value == ge::DT_FLOAT) ? 3U : 4U;
            uint32_t mkT = (1U << shT) - 1U;
            uint32_t R = tiling->rows, E = tiling->edges, N = tiling->columns;
            uint32_t colBlk = (E + 7U) >> 3U;
            uint32_t valBlk = (E + mkT) >> shT;
            uint32_t matBlk = (N + mkT) >> shT;
            uint32_t rpBlk = (R + 4U) >> 2U;
            uint32_t outBlk = R >> shT;
            uint32_t rp0R = (R + 31U) >> 5U;
            uint32_t rp1R = (R + 32U) >> 5U;
            uint32_t nBlk8 = (E + 7U) >> 3U;
            uint32_t tailR64 = (E > 64U) ? ((E - 64U + 7U) >> 3U) : 0U;
            uint32_t matConvR = (N + 63U) >> 6U;
            uint64_t rMask = (R >= 64U) ? ~uint64_t{0} : ((uint64_t{1} << R) - 1ULL);
            uint64_t mLo = (E >= 64U) ? ~uint64_t{0} : ((uint64_t{1} << E) - 1ULL);
            uint64_t mHi = (E > 64U) ? ((E >= 128U) ? ~uint64_t{0} : ((uint64_t{1} << (E - 64U)) - 1ULL)) : 0ULL;
            tiling->rows = R | (E << 7U) | (N << 15U) | (colBlk << 26U);
            tiling->features = valBlk | (matBlk << 5U) | (rpBlk << 13U) | (outBlk << 18U) | (rp0R << 22U) | (rp1R << 24U) | (matConvR << 26U);
            blocks = 1U;
            PATH = 28;
        } else if (tiling->features == 16 && tiling->rows > 0 && tiling->rows <= 128 &&
                   tiling->edges > 0 && tiling->edges <= 384 && tiling->columns > 0 &&
                   tiling->columns <= 512 && ubSize >= 160 * 1024) {
            bool isF16 = (dtype_value == ge::DT_FLOAT16);
            uint32_t shT = isF16 ? 4U : 3U;
            uint32_t mkT = (1U << shT) - 1U;
            uint32_t R = tiling->rows, E = tiling->edges, N = tiling->columns;
            uint32_t ePad = (E + 15U) & ~15U;
            uint32_t idxPad = (ePad + 63U) & ~63U;
            uint32_t rpStride = (R + 63U) & ~63U;
            uint32_t rpBlk = (R + 4U) >> 2U;
            uint32_t colBlk = (E + 7U) >> 3U;
            uint32_t valBlk = (E + mkT) >> shT;
            uint32_t matBlk = (N * 16U) >> shT;
            uint32_t outBlk = isF16 ? R : (R << 1U);
            uint32_t rp0R = (R + 31U) >> 5U;
            uint32_t rp1R = (R + 32U) >> 5U;
            uint32_t eBatches = ePad >> 3U;
            uint32_t idxRep = idxPad >> 6U;
            uint32_t rpRep = rpStride >> 6U;
            uint32_t bothRep = rpStride >> 5U;
            uint32_t rowRep = ((R + 3U) & ~3U) >> 2U;
            uint32_t bothBat = (rpStride << 1U) >> 3U;
            uint32_t nBlk8 = isF16 ? ((E + 7U) >> 3U) : (ePad >> 3U);
            uint32_t nBlk16 = ePad >> 4U;
            uint32_t tRep = isF16 ? (((nBlk8 + 3U) & ~3U) >> 2U) : (((nBlk16 + 7U) & ~7U) >> 3U);
            uint32_t tailR = isF16 ? ((nBlk8 > 32U) ? ((nBlk8 - 32U + 3U) >> 2U) : 0U)
                                   : ((nBlk16 > 16U) ? ((nBlk16 - 16U + 7U) >> 3U) : 0U);
            uint32_t locSubRep = ((R + 7U) & ~7U) >> 3U;
            uint32_t rpBat = rpStride >> 3U;
            uint32_t eBlk = E & ~7U;
            uint32_t mTail = 0U;
            if (E < ePad) {
                uint32_t d1 = E - eBlk;
                uint32_t d2 = ePad - eBlk;
                mTail = (((~uint32_t{0}) << d1) & ((uint32_t{1} << d2) - 1U)) & 0xFFFFU;
            }
            tiling->rows = rpBlk | (colBlk << 8U) | (valBlk << 16U) | (rpStride << 24U);
            tiling->features = (matBlk & 0xFFFFU) | ((outBlk & 0xFFFFU) << 16U);
            tiling->edges = rp0R | (rp1R << 8U) | (eBatches << 16U) | (idxRep << 24U);
            tiling->columns = rpRep | (bothRep << 8U) | (rowRep << 16U) | (bothBat << 24U);
            tiling->rowsPerBlock = nBlk8 | (nBlk16 << 8U) | (tRep << 16U) | (tailR << 24U);
            tiling->featureTile = locSubRep | (rpBat << 8U) | ((R & 63U) << 16U) | ((R & ~63U) << 24U);
            tiling->sharedEdges = (eBlk & 0xFFFFU) | (mTail << 16U);
            blocks = 1U;
            PATH = 29;
        }

        // 2. PATH 33 / 25 (MIX_AIV_1_0): Wide features (K == 256 or K == 512, FP32 & FP16)
        if (PATH == 0 && (dtype_value == ge::DT_FLOAT || dtype_value == ge::DT_FLOAT16) &&
            (tiling->features == 256 || tiling->features == 512) &&
            num_cores_aiv >= 2 && ubSize >= 176 * 1024 && tiling->rows <= 5056 &&
            tiling->edges >= static_cast<uint32_t>(num_cores_aiv)) {
            uint32_t groups = static_cast<uint32_t>(num_cores_aiv);
            uint32_t rSave = ((dtype_value == ge::DT_FLOAT16) ? 2 * groups : groups) + 1;
            uint32_t shard = (tiling->edges + groups - 1) / groups;
            uint32_t rowsPerBlock = (tiling->rows + groups - 1) / groups;
            if (tiling->features == 256 && tiling->rows <= 512) {
                uint32_t targetG = 16U;
                uint32_t aGroups = (groups >= targetG) ? targetG : groups;
                uint32_t aShard = (tiling->edges + aGroups - 1) / aGroups;
                uint32_t aRowsPerBlock = (tiling->rows + aGroups - 1) / aGroups;
                if (aShard <= 128 && aRowsPerBlock <= 32) {
                    tiling->rowGroups = aGroups;
                    tiling->producerEdges = aShard;
                    tiling->rowsPerBlock = aRowsPerBlock;
                    tiling->featureTile = 1;
                    blocks = (groups >= 20U) ? 20U : aGroups;
                    PATH = 33;
                    context->SetScheduleMode(1);
                }
            } else if (tiling->features == 512 && tiling->rows > 2 * rSave && shard <= 768 &&
                       rowsPerBlock >= rSave && rowsPerBlock <= 255) {
                tiling->rowGroups = groups;
                tiling->producerEdges = shard;
                tiling->rowsPerBlock = rowsPerBlock;
                tiling->featureTile = 0;
                blocks = groups;
                PATH = 25;
                context->SetScheduleMode(1);
            }
        }

        // 3. PATH 27 (MIX_AIV_1_0): Large FP32 K == 16 with 3-Epoch + 4-slot midpoint correction
        if (PATH == 0 && dtype_value == ge::DT_FLOAT && tiling->features == 16 &&
            tiling->edges >= 16384 && tiling->rows >= static_cast<uint32_t>(num_cores_aiv) &&
            tiling->columns > 0 && ubSize >= 176 * 1024 && num_cores_aiv >= 16) {
            constexpr uint32_t kB = 125;
            uint32_t groups = static_cast<uint32_t>(num_cores_aiv);
            uint32_t rawShard = (tiling->edges + groups - 1) / groups;
            uint32_t shard = ((rawShard + kB - 1) / kB) * kB;
            uint32_t shardAlign = (shard + 7) & ~7U;
            uint32_t blocksPerShard = shard / kB;
            uint32_t totalBlocks = tiling->edges / kB;
            uint32_t rowsPerCore = (tiling->rows + groups - 1) / groups;
            uint32_t rowsAlign = (rowsPerCore + 7) & ~7U;
            uint32_t e0 = tiling->rows > groups ? (tiling->rows - groups) / shard : 0;
            if (e0 > groups) {
                e0 = groups;
            }
            uint32_t e1 = tiling->rows / shard;
            if (e1 > groups - e0) {
                e1 = groups - e0;
            }
            uint32_t e2 = groups - e0 - e1;
            uint64_t ep2Rows = uint64_t{e2} * shard + uint64_t{totalBlocks} * 3;
            uint64_t prefixBytes = (((uint64_t{shardAlign} + 1) * 64 + 255) & ~255ull);
            uint64_t myCorrBytes = ((uint64_t{blocksPerShard} * 128 + 255) & ~255ull);
            uint64_t myMidBytes = ((uint64_t{blocksPerShard} * 64 + 255) & ~255ull);
            uint64_t scratchBase = 4096ull + prefixBytes + myCorrBytes + myMidBytes;
            uint64_t s1ParDrift = scratchBase + (((uint64_t{shard} * 64) + 255) & ~255ull) +
                ((uint64_t{blocksPerShard} * 256 + 255) & ~255ull) + 1024;
            uint64_t epMetaEnd = scratchBase + (((uint64_t{rowsAlign} + 1) * 64 + 255) & ~255ull) +
                (((uint64_t{rowsAlign} + 4) * 8 + 255) & ~255ull) + 12 * 1024;
            uint64_t filterPeak = epMetaEnd + (((uint64_t{rowsAlign} * 64) + 255) & ~255ull);
            uint64_t outBufEnd = 4096ull + (((uint64_t{rowsAlign} * 64) + 255) & ~255ull);
            uint64_t allCorrBytes = ((uint64_t{totalBlocks} * 128 + 255) & ~255ull);
            uint64_t allMidBytes = ((uint64_t{totalBlocks} * 64 + 255) & ~255ull);
            uint64_t s2LoEnd = outBufEnd + 40960ull + allCorrBytes;
            uint64_t allMidOff = s2LoEnd > epMetaEnd ? s2LoEnd : epMetaEnd;
            uint64_t s2Peak = allMidOff + allMidBytes;
            if (shard <= 16 * 255 && groups <= 48 && totalBlocks < 512 &&
                e0 > 0 && ep2Rows <= tiling->rows &&
                s1ParDrift <= ubSize && filterPeak <= ubSize && s2Peak <= ubSize) {
                tiling->rowGroups = groups;
                tiling->producerEdges = shard;
                tiling->rowsPerBlock = rowsPerCore;
                blocks = groups;
                PATH = 27;
                context->SetScheduleMode(1);
            }
        }

        // 4. PATH 30 (MIX_AIV_1_0): K == 64 (FP32 40-AIV Tele40 & FP16 20-AIV Resident-mat FreeSlot)
        if (PATH == 0 && tiling->features == 64 &&
            (dtype_value == ge::DT_FLOAT || dtype_value == ge::DT_FLOAT16) &&
            ubSize >= 176 * 1024 && num_cores_aiv > 0 &&
            tiling->edges > 0 && tiling->columns > 0 && tiling->rows <= 2048) {
            if (dtype_value == ge::DT_FLOAT) {
                uint32_t g = static_cast<uint32_t>(num_cores_aiv);
                if (g > 40) {
                    g = 40;
                }
                uint32_t shard = (tiling->edges + g - 1) / g;
                uint32_t alignedShard = (shard + 7U) & ~7U;
                if (alignedShard <= 504 && tiling->rows >= g) {
                    tiling->rowGroups = g;
                    tiling->producerEdges = alignedShard;
                    tiling->rowsPerBlock = (tiling->rows + g - 1) / g;
                    tiling->featureTile = 64;
                    blocks = g;
                    PATH = 30;
                    context->SetScheduleMode(1);
                }
            } else {
                uint32_t g = static_cast<uint32_t>(num_cores_aiv);
                if (g > 20) {
                    g = 20;
                }
                uint32_t shard = (tiling->edges + g - 1) / g;
                uint32_t rSave = (2 * g + 1 + 7U) & ~7U;
                uint32_t alignedShard = (shard + 7U) & ~7U;
                if (tiling->columns <= 1000 && alignedShard <= 1008 &&
                    tiling->rows >= rSave + 8U * g && tiling->rows <= 110 * g) {
                    tiling->rowGroups = g;
                    tiling->producerEdges = alignedShard;
                    tiling->rowsPerBlock = (tiling->rows + g - 1) / g;
                    tiling->featureTile = 64;
                    blocks = g;
                    PATH = 30;
                    context->SetScheduleMode(1);
                }
            }
        }

        // 5. PATH 34 (AIV_ONLY: U6 SingleRowK8Fast), PATH 31 (AIV_ONLY zero-SyncAll: U7 ZeroSyncK1LocH Turbo, U5 ZeroSyncU5Turbo),
        //    PATH 26 (MIX_AIV_1_0: U3 SpmmU3Tele40)
        if (PATH == 0 && dtype_value == ge::DT_FLOAT16 && tiling->edges > 0 && tiling->columns > 0) {
            if (tiling->rows == 1 && tiling->features == 8 && tiling->edges <= 2048 &&
                uint64_t{tiling->columns} * 16ULL <= 65536ULL && ubSize >= 128 * 1024) {
                tiling->rowGroups = 0;
                tiling->rowsPerBlock = 1;
                blocks = 1U;
                PATH = 34;
            } else if (tiling->features == 1 && tiling->rows >= 4 &&
                       tiling->edges <= 30720 && tiling->columns <= 4096 &&
                       ubSize >= 180 * 1024) {
                const uint32_t maxC = static_cast<uint32_t>(num_cores_aiv);
                const uint32_t targetCores = (maxC >= 8U) ? 8U : maxC;
                uint32_t rpb = ((tiling->rows + targetCores - 1U) / targetCores + 15U) & ~15U;
                if (rpb == 0U) {
                    rpb = 16U;
                }
                const uint32_t rowsAl64 = (rpb + 63U) & ~63U;
                if (rowsAl64 <= 512U) {
                    tiling->rowGroups = 1;
                    tiling->rowsPerBlock = rpb;
                    tiling->featureTile = 1;
                    blocks = (tiling->rows + rpb - 1U) / rpb;
                    PATH = 31;
                }
            } else if (tiling->features == 32 && tiling->edges <= 1000 &&
                       uint64_t{tiling->columns} * 64ULL <= 64512ULL && tiling->rows >= 4 && tiling->rows <= 1024 &&
                       ubSize >= 180 * 1024) {
                const uint32_t maxC = static_cast<uint32_t>(num_cores_aiv);
                const uint32_t targetCores = (maxC >= 4U) ? 4U : maxC;
                uint32_t rpb = ((tiling->rows + targetCores - 1U) / targetCores + 15U) & ~15U;
                if (rpb == 0U) {
                    rpb = 16U;
                }
                const uint32_t rowsAl64 = (rpb + 63U) & ~63U;
                if (rowsAl64 <= 512U) {
                    const uint32_t activeB = (tiling->rows + rpb - 1U) / rpb;
                    const uint32_t minLock = (maxC >= 8U) ? 8U : maxC;
                    tiling->rowGroups = 2;
                    tiling->rowsPerBlock = rpb;
                    tiling->featureTile = 32;
                    blocks = activeB > minLock ? activeB : minLock;
                    PATH = 31;
                }
            } else if (tiling->features == 16 && ubSize >= 180 * 1024) {
                const uint32_t G = static_cast<uint32_t>(num_cores_aiv);
                const uint32_t shard = (tiling->edges + G - 1U) / G;
                const uint32_t rpb = (tiling->rows + G - 1U) / G;
                const uint32_t totReserve = 2U * G;
                const uint32_t e0 = tiling->rows > totReserve ? (tiling->rows - totReserve) / shard : 0U;
                const uint32_t e1 = tiling->rows / shard;
                const uint32_t e2 = G > (e0 + e1) ? (G - e0 - e1) : 0U;
                if (G >= 4U && G <= 40U && shard >= 1U && shard <= 1264U && rpb >= 1U && rpb <= 512U &&
                    tiling->columns <= 8000U && e0 >= 1U && e2 * shard <= tiling->rows) {
                    tiling->rowGroups = G;
                    tiling->producerEdges = shard;
                    tiling->rowsPerBlock = rpb;
                    tiling->regularRowsPerBlock = rpb;
                    tiling->featureTile = 16;
                    blocks = G;
                    PATH = 26;
                    context->SetScheduleMode(1);
                }
            }
        }

        ASCENDC_TPL_SEL_PARAM(context, DT_VALUE, PATH);
        context->SetBlockDim(blocks > 0 ? blocks : 1);
        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        currentWorkspace[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        auto *out = context->GetOutputShape(0);
        out->SetDimNum(2);
        out->SetDim(0, context->GetInputShape(0)->GetDim(0) - 1);
        out->SetDim(1, context->GetInputShape(3)->GetDim(1));
        return GRAPH_SUCCESS;
    }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        context->SetOutputDataType(0, context->GetInputDataType(3));
        return ge::GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    class SpmmSum : public OpDef {
    public:
        explicit SpmmSum(const char *name) : OpDef(name) {
            this->Input("rowptr")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT64, ge::DT_INT64})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("col")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT32, ge::DT_INT32})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("value")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("mat")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("out")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b");
        }
    };
    OP_ADD(SpmmSum);
}  // namespace ops
