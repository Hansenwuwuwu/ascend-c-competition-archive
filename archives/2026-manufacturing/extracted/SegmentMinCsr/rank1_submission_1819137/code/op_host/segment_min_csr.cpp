// Host侧Tiling实现
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/segment_min_csr_tiling.h"
#include "../op_kernel/tiling_key_segment_min_csr.h"
#define SMCSR_NARROW_LAYOUT_ONLY
#include "../op_kernel/smcsr_common.h"
#undef SMCSR_NARROW_LAYOUT_ONLY

namespace optiling {
    static uint64_t CeilDiv(uint64_t value, uint64_t divisor) {
        return (value + divisor - 1) / divisor;
    }

    static uint64_t SparseEntries(uint64_t count) {
        if (count == 0) return 0;
        const uint32_t levels = 64 - __builtin_clzll(count);
        return levels * (count + 1) - ((1ULL << levels) - 1);
    }

    static bool Narrow8Fits(uint64_t rows, uint64_t edges, uint64_t localRows, uint64_t& ubBytes, uint64_t& entries) {
        using Layout = smcsr::Narrow8Layout;
        const uint64_t coarseM = CeilDiv(edges, Layout::coarseRows);
        const uint64_t groups = CeilDiv(coarseM, Layout::localGroup);
        entries = Layout::SummaryRows(edges);
        if (coarseM < 2 || groups < 1 || groups > 120 || edges >= (1ULL << 23) ||
            localRows > 512 || entries > rows) return false;
        ubBytes = Layout::TotalUbBytes(edges, localRows);
        return ubBytes <= Layout::ubBudget;
    }

    static uint64_t Align256Host(uint64_t bytes) {
        return (bytes + 255ULL) & ~255ULL;
    }

    static uint32_t SelectFp16GroupCompactPath(SegmentMinCsrTilingData& tiling, uint32_t cores, uint64_t ubSize,
                                               uint32_t& outBlocks) {
        const uint64_t rows = tiling.rows, cols = tiling.cols, edges = tiling.edges;
        if (edges < 64ULL || edges > 65535ULL || rows < 8ULL) return 0;
        if (cols != 16ULL && cols != 32ULL && cols != 64ULL) return 0;
        const uint64_t argCapBytes = rows * cols * 8ULL;

        const uint32_t halfC = (cores >= 20U && (cores % 2U == 0U)) ? (cores / 2U) : cores;
        uint32_t candG[2];
        uint32_t nCandG = 0U;
        if (cols == 16ULL) {
            // U1 (K=16): 20 AIV cuts cold HBM mte2 in half (54.5 -> 25.0 us)!
            candG[nCandG++] = halfC;
            if (halfC != cores) candG[nCandG++] = cores;
        } else {
            // U2 (K=32) & U5 (K=64): compute/scalar-bound -> 40 AIV halves per-core work!
            candG[nCandG++] = cores;
            if (halfC != cores) candG[nCandG++] = halfC;
        }

        const uint32_t sShift = (cols == 32ULL) ? 2U : ((cols == 64ULL) ? 3U : 4U); // S=4(K=32), S=8(K=64), S=16(K=16)
        const uint64_t S = 1ULL << sShift;
        const uint64_t M = CeilDiv(edges, S);
        if (M < 2ULL) return 0;

        for (uint32_t gi = 0U; gi < nCandG; ++gi) {
            const uint32_t G = candG[gi];
            if (G < 8U || (G & 1U) != 0U || rows < G) continue;
            const uint64_t maxMyRows = CeilDiv(rows, G);
            if (maxMyRows > 256ULL) continue;
            const uint64_t F = CeilDiv(M, G);
            const uint64_t numGroups = CeilDiv(M, F);
            if (F == 0ULL || F > 255ULL || numGroups > G) continue;
            const uint64_t scratchBytes = (3ULL * M + numGroups) * cols * 4ULL + static_cast<uint64_t>(G) * 32ULL;
            if (scratchBytes > argCapBytes) continue;

            const uint64_t ptrBytes = Align256Host((((maxMyRows + 8ULL) & ~3ULL) + 4ULL) * 8ULL);
            const uint64_t ptrFBytes = Align256Host((((maxMyRows + 1ULL) + 63ULL) & ~63ULL) * 4ULL);
            const uint64_t workBase = 2560ULL + ptrBytes + ptrFBytes;
            const uint64_t blockElems = S * cols;
            const uint64_t slabSubs = (cols == 64ULL) ? 16ULL : ((blockElems == 128ULL) ? 32ULL : 16ULL);
            const uint64_t slabBytes = slabSubs * blockElems * 2ULL;
            const uint64_t grpBytes = Align256Host(F * cols * 4ULL);
            const uint64_t p1Scratch = 4ULL * slabBytes + (slabBytes >> 1) + 38912ULL;
            const uint64_t p1HsNeed = 2ULL * grpBytes + 512ULL;
            const uint64_t p1Bytes = (p1Scratch > p1HsNeed ? p1Scratch : p1HsNeed) + grpBytes;

            const uint64_t upperEntries = SparseEntries(numGroups);
            const uint64_t upperBytes = Align256Host((upperEntries + 1ULL) * cols * 4ULL);
            const uint64_t stagedElems = (((maxMyRows * cols) + 63ULL) & ~63ULL) + 64ULL;
            const uint64_t stagedBytes = Align256Host(stagedElems * 4ULL);
            const uint64_t p23Bytes = upperBytes + stagedBytes + 45056ULL;
            const uint64_t totalUb = workBase + (p1Bytes > p23Bytes ? p1Bytes : p23Bytes);
            if (totalUb > 188ULL * 1024ULL || totalUb + 8192ULL > ubSize) continue;

            tiling.summaryRows = sShift;
            outBlocks = G;
            return (cols == 16ULL) ? 5U : ((cols == 32ULL) ? 10U : 9U);
        }
        return 0;
    }

    static uint32_t SelectFp16Narrow8L2StPath(SegmentMinCsrTilingData& tiling, uint32_t cores, uint64_t ubSize) {
        const uint64_t rows = tiling.rows, cols = tiling.cols, edges = tiling.edges;
        if (cols != 8ULL || edges <= 65535ULL || edges >= (1ULL << 23) || rows < cores) return 0;
        const uint64_t coarseM = CeilDiv(edges, 256ULL);
        const uint64_t fineM = CeilDiv(edges, 32ULL);
        const uint64_t groups = CeilDiv(coarseM, 16ULL);
        if (coarseM < 2ULL || coarseM >= 65535ULL || groups < 1ULL || groups > 120ULL) return 0;
        const uint64_t paddedM = ((groups + 1ULL) & ~1ULL) * 16ULL;
        const uint64_t upperEntries = SparseEntries(groups) + 1ULL;
        const uint64_t scratchBytes = (2ULL * coarseM + fineM) * 32ULL;
        if (scratchBytes > rows * 64ULL) return 0;

        const uint64_t maxGroups = CeilDiv(CeilDiv(rows, 8ULL), cores);
        const uint64_t maxPaddedRows = maxGroups * 8ULL;
        if (maxPaddedRows > 512ULL) return 0;
        const uint64_t ptrBytes = Align256Host(((maxPaddedRows + 4ULL) / 4ULL) * 32ULL);
        const uint64_t stagedBytes = Align256Host(maxPaddedRows * 32ULL);
        const uint64_t preBytes = Align256Host((paddedM + 1ULL) * 32ULL);
        const uint64_t upperBytes = Align256Host(upperEntries * 32ULL);
        const uint64_t coarseRowBytes = Align256Host((coarseM + 1ULL) * 32ULL);
        const uint64_t p23Work = 2ULL * stagedBytes + 2048ULL + 2ULL * preBytes + upperBytes + coarseRowBytes + 28672ULL;
        const uint64_t p1Work = 102400ULL;
        const uint64_t totalUb = 6144ULL + ptrBytes + (p23Work > p1Work ? p23Work : p1Work);
        if (totalUb > 188ULL * 1024ULL || totalUb + 8192ULL > ubSize) return 0;

        tiling.summaryRows = static_cast<uint32_t>(CeilDiv(scratchBytes, 64ULL));
        return 6;
    }

    static uint32_t SelectMidC3ZeroFinePath(SegmentMinCsrTilingData& tiling, uint32_t& blocks, uint64_t ubSize,
                                            uint32_t targetCores, uint32_t pathId) {
        const uint64_t rows = tiling.rows, edges = tiling.edges;
        constexpr uint64_t cols = 16ULL, bRows = 32ULL, grpRows = 512ULL, blksPerGrp = 16ULL;
        if (edges < 2ULL || edges > 65535ULL || blocks == 0U) return 0U;
        uint32_t useBlocks = (blocks > targetCores) ? targetCores : blocks;
        if (useBlocks < 2U || (useBlocks & 1U) != 0U) return 0U;

        const uint64_t mGrp = CeilDiv(edges, grpRows);
        const uint64_t mPad = mGrp * blksPerGrp;
        if (mGrp < 2ULL || mGrp > 255ULL) return 0U;
        if (mPad * bRows > 65535ULL) return 0U;
        if (mPad * cols * 4ULL > 65536ULL) return 0U;
        if ((mGrp - 1ULL) * cols * 4ULL > 8192ULL) return 0U;

        const uint64_t tblVBytes = Align256Host(mPad * cols * 4ULL);
        const uint64_t tblIBytes = Align256Host(mPad * cols * 2ULL);
        const uint64_t grpVBytes = Align256Host(mGrp * cols * 4ULL);
        const uint64_t grpIBytes = Align256Host(mGrp * cols * 2ULL);
        const uint64_t scratchBytes = 2ULL * (tblVBytes + tblIBytes) + grpVBytes + grpIBytes;
        if (scratchBytes > rows * cols * 8ULL) return 0U;

        const uint64_t myRows = CeilDiv(rows, useBlocks);
        const uint64_t rowCap = myRows ? myRows : 1ULL;
        const uint64_t rowCap8 = (rowCap + 7ULL) & ~7ULL;
        const uint64_t rowPad64 = (rowCap + 63ULL) & ~63ULL;
        if (myRows > 65535ULL || rowPad64 > 192ULL || rowPad64 * cols > 6144ULL) return 0U;

        const uint64_t ptrBytes = Align256Host((myRows + 8ULL) * 8ULL);
        const uint64_t p1Off = 2560ULL + ptrBytes;
        const uint64_t phase1Ub = p1Off + 135168ULL;

        const uint64_t listBytes = Align256Host((rowPad64 + 32ULL) * 4ULL);
        const uint64_t stagedValBytes = Align256Host(rowCap8 * cols * 4ULL);
        const uint64_t stagedArgBytes = Align256Host(rowCap8 * cols * 2ULL);
        const uint64_t baseOff = p1Off + listBytes + stagedValBytes + stagedArgBytes;

        const uint64_t upperSlots = SparseEntries(mGrp) + 2ULL;
        const uint64_t upValBytes = Align256Host(upperSlots * cols * 4ULL);
        const uint64_t upIdxBytes = Align256Host(upperSlots * cols * 2ULL);
        const uint64_t afterUpOff = baseOff + upValBytes + upIdxBytes;

        const uint64_t p2WorkOff = afterUpOff + 2ULL * (tblVBytes + tblIBytes);
        const uint64_t metaBytes = Align256Host(6ULL * rowPad64 * 4ULL + 128ULL);
        const uint64_t phase2bUb = p2WorkOff + metaBytes + 16384ULL;

        const uint64_t resolveBytes = 128ULL * cols * 6ULL + 64ULL * cols * 4ULL +
                                      Align256Host(64ULL * cols * 2ULL) + 1792ULL;
        const uint64_t phase2ResolveUb = p2WorkOff + 2ULL * rowPad64 * 4ULL + resolveBytes;
        const uint64_t phase2dUb = baseOff + 2048ULL + stagedValBytes +
                                   Align256Host(rowCap8 * cols * 8ULL);

        uint64_t poolBytes = phase1Ub;
        if (phase2bUb > poolBytes) poolBytes = phase2bUb;
        if (phase2ResolveUb > poolBytes) poolBytes = phase2ResolveUb;
        if (phase2dUb > poolBytes) poolBytes = phase2dUb;
        if (poolBytes > 188416ULL || poolBytes + 8192ULL > ubSize) return 0U;

        tiling.summaryRows = static_cast<uint32_t>(mGrp);
        blocks = useBlocks;
        return pathId;
    }

    static uint32_t SelectMidHybridPureUbPath(SegmentMinCsrTilingData& tiling, uint32_t& blocks, uint64_t ubSize,
                                              uint64_t cols, uint32_t bShift, uint32_t fineShift, uint32_t grpRowShift,
                                              bool bothInUb, uint32_t targetCores, uint32_t pathId) {
        const uint64_t rows = tiling.rows, edges = tiling.edges;
        if (edges < 2ULL || edges > 65535ULL || blocks == 0U) return 0U;
        const uint32_t useBlocks = (blocks > targetCores) ? targetCores : blocks;
        const uint64_t fRows = 1ULL << fineShift;
        const uint64_t grpRows = 1ULL << grpRowShift;
        const uint64_t blksPerGrp = 1ULL << (grpRowShift - bShift);
        const uint64_t finesPerGrp = 1ULL << (grpRowShift - fineShift);
        const uint64_t mGrp = CeilDiv(edges, grpRows);
        const uint64_t mPad = mGrp * blksPerGrp;
        const uint64_t fPad = mGrp * finesPerGrp;
        if (mGrp < 2ULL || mGrp > 255ULL) return 0U;
        if (mPad * cols * 4ULL > 65536ULL) return 0U;
        if ((mGrp - 1ULL) * cols * 4ULL > 8192ULL) return 0U;

        const uint64_t tblVBytes = Align256Host(mPad * cols * 4ULL);
        const uint64_t tblIBytes = Align256Host(mPad * cols * 2ULL);
        const uint64_t fineVBytes = Align256Host(fPad * cols * 4ULL);
        const uint64_t fineIBytes = Align256Host(fPad * cols * 2ULL);
        const uint64_t grpVBytes = Align256Host(mGrp * cols * 4ULL);
        const uint64_t grpIBytes = Align256Host(mGrp * cols * 2ULL);
        const uint64_t scratchBytes = 2ULL * (tblVBytes + tblIBytes) + fineVBytes + fineIBytes + grpVBytes + grpIBytes;
        if (scratchBytes > rows * cols * 8ULL) return 0U;

        const uint64_t myRows = CeilDiv(rows, useBlocks);
        const uint64_t rowCap = myRows ? myRows : 1ULL;
        const uint64_t rowCap8 = (rowCap + 7ULL) & ~7ULL;
        const uint64_t rowPad64 = (rowCap + 63ULL) & ~63ULL;
        if (myRows > 65535ULL || rowPad64 > 192ULL || rowPad64 * cols > 6144ULL) return 0U;

        const uint64_t ptrBytes = Align256Host((myRows + 8ULL) * 8ULL);
        const uint64_t p1Off = 2560ULL + ptrBytes;
        const uint64_t phase1Ub = p1Off + 114688ULL;

        const uint64_t listBytes = Align256Host((rowPad64 + 32ULL) * 4ULL);
        const uint64_t stagedValBytes = Align256Host(rowCap8 * cols * 4ULL);
        const uint64_t stagedArgBytes = Align256Host(rowCap8 * cols * 2ULL);
        const uint64_t baseOff = p1Off + listBytes + stagedValBytes + stagedArgBytes;

        const uint64_t upperSlots = SparseEntries(mGrp) + 2ULL;
        const uint64_t upValBytes = Align256Host(upperSlots * cols * 4ULL);
        const uint64_t upIdxBytes = Align256Host(upperSlots * cols * 2ULL);
        const uint64_t afterUpOff = baseOff + upValBytes + upIdxBytes;

        const uint64_t tblCount = bothInUb ? 2ULL : 1ULL;
        const uint64_t p2WorkOff = afterUpOff + tblCount * (tblVBytes + tblIBytes);
        const uint64_t metaBytes = Align256Host(6ULL * rowPad64 * 4ULL + 128ULL);
        const uint64_t phase2bUb = p2WorkOff + metaBytes + 16384ULL;

        const uint64_t maxCand = (finesPerGrp + 2ULL * fRows <= 64ULL) ? 64ULL : 72ULL;
        const uint64_t minBytes = (maxCand > 64ULL) ? (64ULL * cols * 4ULL) : (32ULL * cols * 4ULL);
        const uint64_t resolveBytes = maxCand * cols * 6ULL + minBytes +
                                      Align256Host(2ULL * fRows * cols * 2ULL) + 1792ULL;
        const uint64_t phase2ResolveUb = p2WorkOff + 2ULL * rowPad64 * 4ULL + resolveBytes;

        const uint64_t phase2dUb = baseOff + 2048ULL + Align256Host(rowCap8 * cols * 4ULL) +
                                   Align256Host(rowCap8 * cols * 8ULL);

        uint64_t poolBytes = phase1Ub;
        if (phase2bUb > poolBytes) poolBytes = phase2bUb;
        if (phase2ResolveUb > poolBytes) poolBytes = phase2ResolveUb;
        if (phase2dUb > poolBytes) poolBytes = phase2dUb;
        if (poolBytes > 188416ULL || poolBytes + 8192ULL > ubSize) return 0U;

        tiling.summaryRows = static_cast<uint32_t>(mGrp);
        blocks = useBlocks;
        return pathId;
    }

    static uint32_t SelectFp32Path(SegmentMinCsrTilingData& tiling, uint32_t& blocks, uint64_t ubSize) {
        const uint64_t rows = tiling.rows, cols = tiling.cols, edges = tiling.edges;
        if (cols == 32ULL) {
            const uint32_t p = SelectMidHybridPureUbPath(tiling, blocks, ubSize, 32ULL, 4U, 2U, 8U, false, 40U, 15U);
            if (p != 0U) return p;
        } else if (cols == 16ULL) {
            const uint32_t p = SelectMidC3ZeroFinePath(tiling, blocks, ubSize, 20U, 23U);
            if (p != 0U) return p;
        }
        const uint64_t treeRows = (edges >> 5) + (edges >> 10) + (edges >> 15) + (edges >> 20);
        tiling.summaryRows = static_cast<uint32_t>(treeRows);
        if (treeRows > rows || 64 * 1024 + CeilDiv(treeRows, blocks) * cols * 12 > ubSize) return 0;
        if (64 % cols != 0) return 1;

        const uint64_t group = 64 / cols;
        const uint64_t micro = edges >> 4, macro = micro >> 4;
        const uint64_t levels = SparseEntries(macro), sparseRows = micro + levels;
        const uint64_t sparseGroups = CeilDiv(sparseRows, group);
        if (macro == 0 || sparseGroups * group > rows ||
            56 * 1024 + CeilDiv(sparseGroups, blocks) * 64 * sizeof(float) > ubSize) return 1;

        const auto fitsUb = [ubSize](uint64_t ubBytes) {
            return ubBytes <= 188416 && ubBytes + 8192 <= ubSize;
        };
        const uint64_t coreGroups = CeilDiv(CeilDiv(rows, group), blocks);
        const uint64_t stagedBytes = coreGroups * 64 * sizeof(float);
        const uint64_t pointerBytes = CeilDiv(coreGroups * group + 1, 4) * 32;
        constexpr uint64_t midBaseBytes = 4 * 4096 * sizeof(float) + 1024 * sizeof(float) +
            2 * 8 * 64 * sizeof(float) + 4096 / 8 + 4096 * sizeof(float) / 2;

        if (cols == 8 && macro >= 2) {
            const uint64_t localRows = coreGroups * 8;
            uint64_t ubBytes = 0, entries = 0;
            if (Narrow8Fits(rows, edges, localRows, ubBytes, entries) && fitsUb(ubBytes)) {
                tiling.summaryRows = static_cast<uint32_t>(entries);
                return 24;
            }
            return 1;
        }

        if (cols == 64) {
            const uint64_t numBlocks = CeilDiv(edges, 16ULL);
            const uint64_t groupBlocks = CeilDiv(numBlocks, blocks);
            const uint64_t numGroups = CeilDiv(numBlocks, groupBlocks);
            const uint64_t upperEntries = SparseEntries(numGroups);
            const uint64_t upperSlotsAlign = ((upperEntries + 1ULL) + 3ULL) & ~1ULL;
            const uint64_t mgAlign = (groupBlocks + 1ULL) & ~1ULL;
            const uint64_t mgSlot = mgAlign + 2ULL;
            const uint64_t usedArgBytes = (3ULL * numBlocks + numGroups) * 96ULL * sizeof(float);
            const uint64_t vecRowsPtr = CeilDiv(coreGroups + 1ULL, 64ULL) * 64ULL;
            const uint64_t stagedArgBytes = Align256Host(coreGroups * 64ULL * sizeof(int16_t));
            const uint64_t p1aBytes = 122880ULL + mgAlign * 256ULL + mgSlot * 128ULL;
            const uint64_t p1bEnd = 18176ULL + mgAlign * 512ULL + 256ULL + mgSlot * 256ULL + 256ULL + 24576ULL;
            const uint64_t p3Bytes = 5888ULL + upperSlotsAlign * 384ULL + stagedArgBytes +
                vecRowsPtr * sizeof(float) + 128ULL * 256ULL + 38912ULL;
            const uint64_t mainUbBytes = p1aBytes > p3Bytes ? p1aBytes : p3Bytes;
            const uint64_t totalUbBytes = Align256Host(mainUbBytes) + Align256Host(((coreGroups + 8ULL) & ~3ULL) * 8ULL);
            if (edges <= 65535ULL && numBlocks >= 2ULL && numBlocks <= 4096ULL &&
                numGroups <= 85ULL && upperEntries < 4095ULL && coreGroups <= 512ULL &&
                groupBlocks >= 1ULL && groupBlocks <= 104ULL && p1bEnd <= 122880ULL &&
                usedArgBytes <= rows * 64ULL * sizeof(int64_t) &&
                fitsUb(totalUbBytes)) {
                tiling.summaryRows = static_cast<uint32_t>(upperEntries);
                return 19;
            }
            return 1;
        }

        const uint64_t macroBytes = levels * cols * 2 * sizeof(float);
        const uint64_t directoryBytes = midBaseBytes + pointerBytes + macroBytes;
        const uint64_t ubBytes = directoryBytes + stagedBytes + 8 * 64 * (sizeof(int64_t) + 2 * sizeof(float));
        if (!fitsUb(ubBytes)) return 1;
        tiling.summaryRows = static_cast<uint32_t>(micro + macro);
        return 16;
    }

    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        const auto& srcShape = context->GetInputShape(0)->GetStorageShape();
        const auto& ptrShape = context->GetInputShape(1)->GetStorageShape();
        const uint32_t DT_SRC = static_cast<uint32_t>(context->GetInputDesc(0)->GetDataType());
        auto* tiling = context->GetTilingData<SegmentMinCsrTilingData>();
        const uint64_t edges = tiling->edges = srcShape.GetDim(0);
        const uint64_t rows = tiling->rows = ptrShape.GetDim(0) - 1;
        const uint64_t cols = tiling->cols = srcShape.GetDim(1);
        tiling->summaryRows = 0;
        context->GetWorkspaceSizes(1)[0] = 0;

        uint32_t PATH = 0;
        uint32_t blocks = 1;
        const bool tiny = rows * cols <= 256 && (edges <= 1 || (rows == 1 && edges * cols <= 64));
        const bool dictionary = edges == 1 && cols * (DT_SRC == ge::DT_FLOAT16 ? 2 : 4) == 32 && rows % 8 == 0;
        if (tiny && !dictionary) {
            PATH = rows == 1 && cols == 1 && edges > 1 ? 21 : 2;
            blocks = 1;
        } else {
            auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
            const uint32_t cores = platform.GetCoreNumAiv();
            if (dictionary && rows / 8 <= cores) {
                PATH = 20;
                blocks = static_cast<uint32_t>(rows / 8);
            } else if (tiny) {
                PATH = 2;
                blocks = 1;
            } else {
                const uint64_t chunks = rows * CeilDiv(cols, 128);
                blocks = static_cast<uint32_t>(chunks < cores ? chunks : cores);
                const bool packedHalf = DT_SRC == ge::DT_FLOAT16 && (cols == 8 || cols == 16) &&
                    edges > 1 && edges * cols <= 8192 && rows <= cores * 16ULL;
                const bool largeHalf = DT_SRC == ge::DT_FLOAT16 && !packedHalf && edges >= 2 && rows >= 1;
                const bool treeFloat = DT_SRC == ge::DT_FLOAT && cols >= 8 && cols <= 64 && cols % 8 == 0 &&
                    rows >= cores && edges >= cores * 32ULL && blocks != 0;
                if (packedHalf || largeHalf || treeFloat) {
                    uint64_t ubSize = 0;
                    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
                    if (packedHalf && ubSize >= 152 * 1024) {
                        PATH = 4;
                        const uint64_t compactCores = (cores + 3) / 4;
                        const uint64_t halfCores = (cores + 1) / 2;
                        const bool ultraCompact16 = (cols == 16ULL && rows <= 64ULL);
                        const uint64_t maxCores = ultraCompact16 ? 4ULL
                                                : (rows <= compactCores * 16ULL ? compactCores
                                                : (rows <= halfCores * 16ULL ? halfCores : cores));
                        const uint64_t rowStep = ultraCompact16 ? 4ULL : (16ULL / cols);
                        const uint64_t rowGroups = CeilDiv(rows, rowStep);
                        const uint64_t groupsPerCore = CeilDiv(rowGroups, maxCores);
                        const uint64_t rowsPerCore = groupsPerCore * rowStep;
                        blocks = static_cast<uint32_t>(CeilDiv(rows, rowsPerCore));
                        uint32_t summaryEntries = 0;
                        if (edges >= 8 && rows > blocks) {
                            const uint64_t entries = SparseEntries(edges / 8);
                            const uint64_t elements = edges * cols;
                            const uint64_t paddedAligned = CeilDiv(elements, 64) * 64 + 64;
                            const uint64_t maxN = rows < rowsPerCore ? rows : rowsPerCore;
                            const uint64_t outAligned = CeilDiv(maxN * cols, 64) * 64;
                            const uint64_t keySize = paddedAligned > outAligned ? paddedAligned : outAligned;
                            const uint64_t indexedUb = (elements / 128 * 128 + 256) * 2 +
                                (2 * keySize + paddedAligned) * 4 + (CeilDiv(entries * cols, 64) + 1) * 256 +
                                26 * outAligned + (maxN + 4) / 4 * 32;
                            if (indexedUb <= 184 * 1024 && indexedUb + 8192 <= ubSize) {
                                PATH = 17;
                                summaryEntries = static_cast<uint32_t>(entries);
                            }
                        }
                        tiling->summaryRows = summaryEntries | (static_cast<uint32_t>(rowsPerCore) << 16);
                    } else if (largeHalf && ubSize >= 80 * 1024) {
                        if (cols == 1 && edges >= 2ULL && edges <= 3500ULL && rows <= static_cast<uint64_t>(cores) * 64ULL) {
                            const uint64_t stLevels = 64ULL - __builtin_clzll(edges);
                            const uint64_t stStride = ((edges + 8ULL) + 63ULL) & ~63ULL;
                            const uint64_t stSlots = stLevels >= 8ULL ? stLevels : (stLevels + 4ULL);
                            const uint64_t ubNeed = 1024ULL +
                                Align256Host((stStride + 64ULL) * 2ULL) +
                                768ULL + 5120ULL +
                                Align256Host(stSlots * stStride * 4ULL);
                            if (ubNeed <= 184ULL * 1024ULL && ubNeed + 8192ULL <= ubSize) {
                                const uint64_t targetCores = (rows <= 320ULL) ? 5ULL : CeilDiv(rows, 64ULL);
                                uint64_t rowsPerCore = CeilDiv(CeilDiv(rows, targetCores), 16ULL) * 16ULL;
                                if (rowsPerCore > 64ULL) rowsPerCore = 64ULL;
                                PATH = 7;
                                blocks = static_cast<uint32_t>(CeilDiv(rows, rowsPerCore));
                                tiling->summaryRows = static_cast<uint32_t>(rowsPerCore);
                            }
                        } else if (cols == 64ULL && rows >= 1ULL && rows <= 16ULL &&
                                   edges >= 64ULL && edges <= 65535ULL) {
                            // AIV_ONLY zero-SyncAll 1-core-per-row with >=8 cores full-clock lock
                            PATH = 8;
                            const uint64_t minBlk = (cores >= 8U) ? 8ULL : cores;
                            blocks = static_cast<uint32_t>(rows < minBlk ? minBlk : (rows < cores ? rows : cores));
                        } else if (edges <= 65535ULL) {
                            uint32_t pBlocks = cores;
                            const uint32_t p = SelectFp16GroupCompactPath(*tiling, cores, ubSize, pBlocks);
                            if (p != 0U) {
                                PATH = p;
                                blocks = pBlocks;
                                context->SetScheduleMode(1);
                            }
                        } else {
                            const uint32_t p = SelectFp16Narrow8L2StPath(*tiling, cores, ubSize);
                            if (p != 0U) {
                                PATH = p;
                                blocks = cores;
                                context->SetScheduleMode(1);
                            }
                        }
                    } else if (treeFloat && ubSize >= 64 * 1024) {
                        PATH = SelectFp32Path(*tiling, blocks, ubSize);
                        if (PATH != 0) context->SetScheduleMode(1);
                    }
                }
            }
        }
        ASCENDC_TPL_SEL_PARAM(context, DT_SRC, PATH);
        context->SetBlockDim(blocks > 0 ? blocks : 1);
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        const auto* src = context->GetInputShape(0);
        const auto* ptr = context->GetInputShape(1);
        for (uint32_t i = 0; i < 2; ++i) {
            auto* shape = context->GetOutputShape(i);
            shape->SetDimNum(2);
            shape->SetDim(0, ptr->GetDim(0) - 1);
            shape->SetDim(1, src->GetDim(1));
        }
        return GRAPH_SUCCESS;
    }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        context->SetOutputDataType(0, context->GetInputDataType(0));
        context->SetOutputDataType(1, ge::DT_INT64);
        return ge::GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    class SegmentMinCsr : public OpDef {
    public:
        explicit SegmentMinCsr(const char *name) : OpDef(name) {
            this->Input("src")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("indptr")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT64, ge::DT_INT64})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("out")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("arg_out")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT64, ge::DT_INT64})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b");
        }
    };
    OP_ADD(SegmentMinCsr);
}  // namespace ops