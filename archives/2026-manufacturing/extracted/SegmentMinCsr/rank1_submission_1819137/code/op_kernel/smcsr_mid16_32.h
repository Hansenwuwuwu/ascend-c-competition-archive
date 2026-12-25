#pragma once

#include "smcsr_common.h"

namespace smcsr {

__aicore__ inline uint32_t MidAlign256(uint32_t bytes) {
    return (bytes + 255U) & ~255U;
}

__aicore__ inline uint32_t MidSparseEntries(uint32_t count) {
    if (count == 0U) return 0U;
    const uint32_t levels = FloorLog(count) + 1U;
    return levels * (count + 1U) - ((1U << levels) - 1U);
}

template <typename T>
__aicore__ inline void FastUbCopy(LocalTensor<T> dst, LocalTensor<T> src, uint16_t blocks32B) {
    copy_ubuf_to_ubuf((__ubuf__ void*)dst.GetPhyAddr(), (__ubuf__ void*)src.GetPhyAddr(),
                      0, 1, blocks32B, 0, 0);
}

class MidSummaryBuffers {
protected:
    static constexpr uint32_t ROW = 64, SHIFT = 4, FAN = 1U << SHIFT;
    static constexpr uint32_t TEMPLATE_CAP = ROW * FAN, CAP = 64 * ROW;
    static constexpr uint32_t OUTPUT_BATCH = 8;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> valuesBuf, indicesBuf, templateBuf, minimaBuf, mask0Buf;
    TBuf<QuePosition::VECCALC> bestBuf, bestIndexBuf, argBuf, stagedValueBuf, stagedArgBuf;
    TBuf<QuePosition::VECCALC> tileValueBuf, tileIndexBuf, tilePtrBuf;
    GlobalTensor<float> x, y, summaryValues, summaryIndices;
    GlobalTensor<int64_t> ptr, arg;
    SegmentMinCsrTilingData t;
    __ubuf__ uint32_t* cmpMaskAddrPtr = nullptr;
    uint32_t microRowsCached = 0;
    float edgeSentinel = 0.0f;

    __aicore__ inline void InitCmpMaskPtr() {
        auto cmpAddrTensor = templateBuf.Get<uint32_t>()[32];
        cmpMaskAddrPtr = reinterpret_cast<__ubuf__ uint32_t*>(cmpAddrTensor.GetPhyAddr());
        const uint32_t selAddr = static_cast<uint32_t>(
            reinterpret_cast<int64_t>(reinterpret_cast<__ubuf__ int64_t*>(mask0Buf.Get<uint8_t>().GetPhyAddr())));
        Duplicate(cmpAddrTensor, selAddr, 8);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void FastFoldOrdered16(uint32_t groups, LocalTensor<float> values, LocalTensor<float> indices) {
        const BinaryRepeatParams compare{1, 1, 1, 1, 16, 16};
        const BinaryRepeatParams compact{1, 1, 1, 8, 16, 16};
        auto take = mask0Buf.Get<uint8_t>();
        ResetMask();
        set_cmpmask(cmpMaskAddrPtr);
        PipeBarrier<PIPE_V>();
        uint32_t read = 0;
        for (uint32_t width = 8; width; width >>= 1) {
            const uint32_t write = read ^ CAP;
            const uint8_t pairs = static_cast<uint8_t>(groups * width);
            Compare<float, uint8_t, false>(take, values[read + ROW], values[read], CMPMODE::LT,
                                           MASK_PLACEHOLDER, pairs, compare);
            PipeBarrier<PIPE_V>();
            Select<float, SELMODE::VSEL_TENSOR_TENSOR_MODE>(
                values[write], values[read + ROW], values[read], pairs, compact);
            Select<float, SELMODE::VSEL_TENSOR_TENSOR_MODE>(
                indices[write], indices[read + ROW], indices[read], pairs, compact);
            PipeBarrier<PIPE_V>();
            read = write;
        }
    }

    template <bool PreserveSource = false>
    __aicore__ inline void ReduceCandidates(LocalTensor<float> values, LocalTensor<float> indices, uint32_t power) {
        smcsr::ReduceCandidates<PreserveSource>(values, indices, power, minimaBuf.Get<float>(),
                                               mask0Buf.Get<uint8_t>(), static_cast<uint32_t>(t.edges));
    }

    __aicore__ inline void LoadSummary(LocalTensor<float> values, LocalTensor<float> indices,
        uint32_t begin, uint32_t count, uint32_t cols) {
        const DataCopyParams copy{static_cast<uint16_t>(count), static_cast<uint16_t>(cols / 8), 0,
                                  static_cast<uint16_t>((ROW - cols) / 8)};
        DataCopy(values, summaryValues[begin * cols], copy);
        DataCopy(indices, summaryIndices[begin * cols], copy);
    }
};

class MidMacroDirectory : protected MidSummaryBuffers {
protected:
    static constexpr uint32_t edgeShift = SHIFT;
    TBuf<QuePosition::VECCALC> localMacroValueBuf, localMacroIndexBuf;

    __aicore__ inline void BuildLocalMacroTable(uint32_t microRows, uint32_t macroRows) {
        const uint32_t cols = static_cast<uint32_t>(t.cols);
        auto values = localMacroValueBuf.Get<float>(), indices = localMacroIndexBuf.Get<float>();
        auto mask = mask0Buf.Get<uint8_t>();
        DataCopy(values, summaryValues[microRows * cols], macroRows * cols);
        DataCopy(indices, summaryIndices[microRows * cols], macroRows * cols);
        Sync<HardEvent::MTE2_V>();
        const BinaryRepeatParams cmpParams{1, 1, 1, 1, 8, 8};
        const BinaryRepeatParams selParams{1, 1, 1, 8, 8, 8};
        ResetMask();
        set_cmpmask(cmpMaskAddrPtr);
        PipeBarrier<PIPE_V>();
        uint32_t prev = 0, next = macroRows;
        for (uint32_t width = 2; width <= macroRows; width *= 2) {
            const uint32_t n = (macroRows - width + 1) * cols;
            const uint32_t left = prev * cols, right = left + width / 2 * cols, dst = next * cols;
            for (uint32_t offset = 0; offset < n;) {
                const uint32_t remaining = n - offset < CAP ? n - offset : CAP;
                const uint32_t count = remaining < ROW ? remaining : remaining / ROW * ROW;
                const uint64_t lanes = count < ROW ? count : ROW;
                const uint8_t repeats = static_cast<uint8_t>((count + ROW - 1) / ROW);
                Compare(mask, values[right + offset], values[left + offset], CMPMODE::LT, lanes, repeats, cmpParams);
                PipeBarrier<PIPE_V>();
                if (lanes < ROW) SetVectorMask<float>(0, (uint64_t{1} << lanes) - 1);
                Select<float, SELMODE::VSEL_TENSOR_TENSOR_MODE>(
                    values[dst + offset], values[right + offset], values[left + offset], repeats, selParams);
                Select<float, SELMODE::VSEL_TENSOR_TENSOR_MODE>(
                    indices[dst + offset], indices[right + offset], indices[left + offset], repeats, selParams);
                if (lanes < ROW) ResetMask();
                PipeBarrier<PIPE_V>();
                offset += count;
            }
            prev = next;
            next += macroRows - width + 1;
        }
    }

    __aicore__ inline void PublishTwoLevels(uint32_t microRows) {
        const uint32_t cols = static_cast<uint32_t>(t.cols);
        const uint32_t parallel = ROW / cols;
        const uint32_t perBatch = 4 * parallel;
        const uint32_t macros = (microRows + FAN - 1) >> SHIFT;
        const uint32_t availableGroups = 2 * CAP / (FAN * FAN * cols);
        const uint32_t core = GetBlockIdx(), cores = GetBlockNum();
        const uint32_t perCore = (macros + cores - 1) / cores;
        const uint32_t groups = availableGroups < perCore ? availableGroups : perCore;
        auto values = valuesBuf.Get<float>();
        auto indices = indicesBuf.Get<float>();
        auto sequence = templateBuf.Get<float>();
        auto leaves = bestBuf.Get<float>();
        auto leafIndices = bestIndexBuf.Get<float>();
        const CopyRepeatParams expand{1, 1, 8, static_cast<uint16_t>(cols / 8)};
        const UnaryRepeatParams vectorStride{1, 1, 8, 8};
        for (uint32_t macro = core * groups; macro < macros; macro += cores * groups) {
            const uint32_t base = macro * FAN;
            const uint32_t validMicro = microRows - base < groups * FAN ? microRows - base : groups * FAN;
            for (uint32_t first = 0; first < validMicro; first += perBatch) {
                const uint32_t n = validMicro - first < perBatch ? validMicro - first : perBatch;
                const uint32_t start = (base + first) * FAN;
                Sync<HardEvent::V_MTE2>();
                DataCopy(indices, x[start * cols], n * FAN * cols);
                Sync<HardEvent::MTE2_V>();
                for (uint32_t j = 0; j < n; ++j) {
                    const uint32_t lane = (j / parallel) * FAN * ROW + (j % parallel) * cols;
                    Copy(values[lane], indices[j * FAN * cols], static_cast<uint64_t>(cols), FAN, expand);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t j = 0; j < n; ++j) {
                    const uint32_t lane = (j / parallel) * FAN * ROW + (j % parallel) * cols;
                    Adds(indices[lane], sequence, static_cast<float>(static_cast<int32_t>(start + j * FAN)),
                         static_cast<uint64_t>(cols), FAN, vectorStride);
                }
                PipeBarrier<PIPE_V>();
                FastFoldOrdered16((n + parallel - 1) / parallel, values, indices);
                DataCopy(leaves[first * cols], values, n * cols);
                DataCopy(leafIndices[first * cols], indices, n * cols);
                PipeBarrier<PIPE_V>();
            }
            Sync<HardEvent::V_MTE3>();
            DataCopy(summaryValues[base * cols], leaves, validMicro * cols);
            DataCopy(summaryIndices[base * cols], leafIndices, validMicro * cols);
            Sync<HardEvent::MTE3_V>();
            const uint32_t validMacro = validMicro >> SHIFT;
            if (validMacro) {
                for (uint32_t group = 0; group < validMacro; ++group) {
                    const uint32_t offset = (group / parallel) * FAN * ROW + (group % parallel) * cols;
                    Copy(values[offset], leaves[group * FAN * cols], static_cast<uint64_t>(cols), FAN, expand);
                    Copy(indices[offset], leafIndices[group * FAN * cols], static_cast<uint64_t>(cols), FAN, expand);
                }
                PipeBarrier<PIPE_V>();
                FastFoldOrdered16((validMacro + parallel - 1) / parallel, values, indices);
                Sync<HardEvent::V_MTE3>();
                DataCopy(summaryValues[(microRows + macro) * cols], values, validMacro * cols);
                DataCopy(summaryIndices[(microRows + macro) * cols], indices, validMacro * cols);
                Sync<HardEvent::MTE3_V>();
            }
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll();
    }

    struct LoadFragments {
        MidMacroDirectory& kernel;
        LocalTensor<float> values;
        LocalTensor<float> indices;
        uint32_t cols;
        uint32_t count = 0;

        __aicore__ inline void Append(uint32_t begin, uint32_t rows, bool source) {
            const uint32_t offset = count * ROW;
            const uint32_t micro = kernel.microRowsCached;
            if (!source && begin >= micro) {
                const uint32_t at = (begin - micro) * cols;
                DataCopy(values[offset], kernel.localMacroValueBuf.template Get<float>()[at], cols);
                DataCopy(indices[offset], kernel.localMacroIndexBuf.template Get<float>()[at], cols);
                ++count;
                return;
            }
            if (source) {
                DataCopy(values[offset], kernel.x[begin * cols],
                         DataCopyParams{static_cast<uint16_t>(rows), static_cast<uint16_t>(cols / 8), 0,
                                        static_cast<uint16_t>((ROW - cols) / 8)});
                const uint32_t first = rows > FAN ? FAN : rows;
                const UnaryRepeatParams stride{1, 1, 8, 8};
                auto sequence = kernel.templateBuf.template Get<float>();
                Adds(indices[offset], sequence, static_cast<float>(static_cast<int32_t>(begin)),
                     static_cast<uint64_t>(cols), static_cast<uint8_t>(first), stride);
                if (first != rows) {
                    Adds(indices[offset + first * ROW], sequence, static_cast<float>(static_cast<int32_t>(begin + first)),
                         static_cast<uint64_t>(cols), static_cast<uint8_t>(rows - first), stride);
                }
            } else {
                kernel.LoadSummary(values[offset], indices[offset], begin, rows, cols);
            }
            count += rows;
        }
    };

    template <typename Sink>
    __aicore__ inline void EnumerateSparse(uint32_t begin, uint32_t end, Sink& sink) {
        if (begin >= end) return;
        const uint32_t microBegin = (begin + FAN - 1) >> SHIFT;
        const uint32_t microEnd = end >> SHIFT;
        if (microBegin >= microEnd) {
            sink.Append(begin, end - begin, true);
            return;
        }
        const uint32_t leftEdge = microBegin << SHIFT;
        const uint32_t rightEdge = microEnd << SHIFT;
        if (begin != leftEdge) sink.Append(begin, leftEdge - begin, true);
        if (end != rightEdge) sink.Append(rightEdge, end - rightEdge, true);
        const uint32_t macroBegin = (microBegin + FAN - 1) >> SHIFT;
        const uint32_t macroEnd = microEnd >> SHIFT;
        if (macroBegin >= macroEnd) {
            sink.Append(microBegin, microEnd - microBegin, false);
            return;
        }
        const uint32_t leftMicro = macroBegin << SHIFT;
        const uint32_t rightMicro = macroEnd << SHIFT;
        if (microBegin != leftMicro) sink.Append(microBegin, leftMicro - microBegin, false);
        if (microEnd != rightMicro) sink.Append(rightMicro, microEnd - rightMicro, false);
        const uint32_t level = FloorLog(macroEnd - macroBegin);
        const uint32_t width = 1U << level;
        const uint32_t microRows = microRowsCached;
        const uint32_t macroRows = microRows >> SHIFT;
        const uint32_t offset = microRows + level * (macroRows + 1) + 1 - width;
        sink.Append(offset + macroBegin, 1, false);
        if (macroBegin + width != macroEnd) sink.Append(offset + macroEnd - width, 1, false);
    }
};

// Bare-CCE (<13 KB ELF, ZERO TPipe, ZERO soft-float, ZERO stack spill!) Pure-UB + Non-Blocking FFTS Kernel:
// - PATH 23 (Case 3: K=16, B=32, GRP=512, 20-AIV, BOTH_IN_UB=true, ZERO_FINE=true -> 124 KB gmSuf+Pre+Grp,
//            0 us Barrier #2, 100% register-only ResolvePass, 127-row chunked same_grp, double-buffered Phase 1!)
// - PATH 15 (Case 4: K=32, B=16, B_FINE=4, GRP=256, 40-AIV, BOTH_IN_UB=false, ZERO_FINE=false -> proven v338 + UB verRows!)
template <uint32_t COLS, uint32_t B_SHIFT, uint32_t FINE_SHIFT, uint32_t GRP_ROW_SHIFT, bool BOTH_IN_UB, bool ZERO_FINE>
class HybridPureUbKernel {
    static constexpr uint32_t B_ROWS = 1U << B_SHIFT;
    static constexpr uint32_t B_MASK = B_ROWS - 1U;
    static constexpr uint32_t F_ROWS = 1U << FINE_SHIFT;
    static constexpr uint32_t F_MASK = F_ROWS - 1U;
    static constexpr uint32_t FINE_TO_BLK_SHIFT = B_SHIFT - FINE_SHIFT;
    static constexpr uint32_t FINES_PER_BLK = 1U << FINE_TO_BLK_SHIFT;
    static constexpr uint32_t GRP_ROWS = 1U << GRP_ROW_SHIFT;
    static constexpr uint32_t GRP_BLK_SHIFT = GRP_ROW_SHIFT - B_SHIFT;  // 4 (16 blks/grp)
    static constexpr uint32_t BLKS_PER_GRP = 1U << GRP_BLK_SHIFT;       // 16
    static constexpr uint32_t FINES_PER_GRP = 1U << (GRP_ROW_SHIFT - FINE_SHIFT);
    static constexpr uint32_t ROW_BLKS = COLS >> 3;                     // 2 (C3) or 4 (C4)
    static constexpr uint32_t IDX_BLKS = COLS >> 4;                     // 1 (C3) or 2 (C4)
    static constexpr uint32_t ROW_BYTES = COLS * 4U;
    static constexpr uint32_t IDX_BYTES = COLS * 2U;
    static constexpr uint32_t MIN_GRP = 64U / COLS;                     // 4 (C3) or 2 (C4)
    static constexpr uint64_t ROW_MASK_BITS = (COLS == 16U) ? 0xFFFFULL : 0xFFFFFFFFULL;
    static constexpr uint32_t FIXED_BASE = 2560U;
    static constexpr uint32_t P1_BYTES = ZERO_FINE ? 135168U : 114688U;
    static constexpr uint32_t WORK_BYTES = 16384U;
    static constexpr uint32_t MAX_CAND = ZERO_FINE ? 128U : ((FINES_PER_GRP + 2U * F_ROWS <= 64U) ? 64U : 72U);
    static constexpr uint32_t TPL_ROWS = ZERO_FINE ? 64U : (2U * F_ROWS);
    static constexpr uint32_t SAME_CHUNK = 127U;
    static constexpr uint32_t MIN_BYTES = (MAX_CAND > 64U) ? (64U * COLS * 4U) : (32U * COLS * 4U);
    static constexpr uint32_t MAX_VER = 48U;
    static constexpr uint32_t FLAG_L = 1U << 31;
    static constexpr uint32_t FLAG_R = 1U << 30;
    static constexpr uint32_t ROW_MASK = 0xFFFFU;

    __ubuf__ uint32_t* cmpMaskAddrPtr = nullptr;

    __aicore__ static inline uint32_t UbOff(const __ubuf__ void* p) {
        return static_cast<uint32_t>(reinterpret_cast<uint64_t>(p));
    }
    __aicore__ static inline void Mask64()  { set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL); }
    __aicore__ static inline void Mask128() { set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL); }

    __aicore__ static inline void BareFlatMerge(__ubuf__ float* vDst, __ubuf__ int16_t* iDst,
                                                __ubuf__ float* vL, __ubuf__ int16_t* iL,
                                                __ubuf__ float* vR, __ubuf__ int16_t* iR,
                                                __ubuf__ uint8_t* mask, uint8_t fReps, uint8_t hReps) {
        Mask64();
        vcmpv_lt(mask, vR, vL, fReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(vDst, vR, vL, fReps, 1, 1, 1, 8, 8, 8, uint8_t{2});
        Mask128();
        vsel(reinterpret_cast<__ubuf__ half*>(iDst), reinterpret_cast<__ubuf__ half*>(iR),
             reinterpret_cast<__ubuf__ half*>(iL), hReps, 1, 1, 1, 8, 8, 8, uint8_t{2});
        pipe_barrier(PIPE_V);
    }

    __aicore__ static inline void FoldPairs(__ubuf__ float* dstV, __ubuf__ int16_t* dstI,
                                            __ubuf__ float* srcV, __ubuf__ int16_t* srcI,
                                            uint32_t halfRows, __ubuf__ float* evV, __ubuf__ float* odV,
                                            __ubuf__ int16_t* evI, __ubuf__ int16_t* odI, __ubuf__ uint8_t* mask) {
        const uint8_t hr = static_cast<uint8_t>(halfRows);
        set_vector_mask(0ULL, ROW_MASK_BITS);
        vadds(evV, srcV,        0.0f,       hr, 1, 1, ROW_BLKS, static_cast<uint8_t>(2U * ROW_BLKS));
        vadds(odV, srcV + COLS, 0.0f,       hr, 1, 1, ROW_BLKS, static_cast<uint8_t>(2U * ROW_BLKS));
        vadds(evI, srcI,        int16_t{0}, hr, 1, 1, IDX_BLKS, static_cast<uint8_t>(2U * IDX_BLKS));
        vadds(odI, srcI + COLS, int16_t{0}, hr, 1, 1, IDX_BLKS, static_cast<uint8_t>(2U * IDX_BLKS));
        pipe_barrier(PIPE_V);
        const uint8_t fR = static_cast<uint8_t>((halfRows * COLS) >> 6);
        const uint8_t hR = static_cast<uint8_t>((fR + 1U) >> 1);
        BareFlatMerge(dstV, dstI, evV, evI, odV, odI, mask, fR, hR);
    }

    // Bare-CCE 0-copy Min<float> + vcmpv_eq + vsel(half) + Min<int16_t>.
    __aicore__ static inline void BareFastReduce(__ubuf__ float* candV, __ubuf__ int16_t* candI, uint32_t cnt,
                                                 __ubuf__ float* minima, __ubuf__ float* dstV, __ubuf__ int16_t* dstI,
                                                 __ubuf__ uint8_t* mask, __ubuf__ int16_t* sent16, float infVal) {
        if (cnt == 1U) {
            copy_ubuf_to_ubuf(dstV, candV, 0, 1, ROW_BLKS, 0, 0);
            copy_ubuf_to_ubuf(dstI, candI, 0, 1, IDX_BLKS, 0, 0);
            pipe_barrier(PIPE_V);
            return;
        }
        const uint32_t aligned = (cnt + MIN_GRP - 1U) & ~(MIN_GRP - 1U);
        if (cnt < aligned) {
            set_vector_mask(0ULL, ROW_MASK_BITS);
            for (uint32_t r = cnt; r < aligned; ++r) {
                vector_dup(candV + r * COLS, infVal, 1, 1, 1, 8, 0);
                vector_dup(candI + r * COLS, int16_t{32767}, 1, 1, 1, 8, 0);
            }
            pipe_barrier(PIPE_V);
        }
        uint32_t halfPow = 0U, tail = 0U;
        if (aligned == MIN_GRP) {
            copy_ubuf_to_ubuf(minima, candV, 0, 1, 8, 0, 0);
            pipe_barrier(PIPE_V);
        } else {
            halfPow = 1U << FloorLog(aligned - 1U);
            tail = aligned - halfPow;
            Mask64();
            vmin(minima, candV, candV + halfPow * COLS, static_cast<uint8_t>((tail * COLS) >> 6), 1, 1, 1, 8, 8, 8);
            if (tail < halfPow) {
                copy_ubuf_to_ubuf(minima + tail * COLS, candV + tail * COLS,
                                  0, 1, static_cast<uint16_t>(((halfPow - tail) * COLS) >> 3), 0, 0);
            }
            pipe_barrier(PIPE_V);
            for (uint32_t sp = (halfPow >> 1) * COLS; sp >= 64U; sp >>= 1) {
                vmin(minima, minima, minima + sp, static_cast<uint8_t>(sp >> 6), 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
        }
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vmin(minima, minima, minima + 32U, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        if constexpr (COLS == 16U) {
            set_vector_mask(0ULL, 0xFFFFULL);
            vmin(minima, minima, minima + 16U, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(minima + 16U, minima, 0.0f, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
        }
        vadds(minima + 32U, minima, 0.0f, 1, 1, 1, 8, 8);
        copy_ubuf_to_ubuf(dstV, minima, 0, 1, ROW_BLKS, 0, 0);
        pipe_barrier(PIPE_V);

        const uint8_t fReps = static_cast<uint8_t>((aligned * COLS) >> 6);
        const uint8_t hReps = static_cast<uint8_t>((fReps + 1U) >> 1);
        Mask64();
        vcmpv_eq(mask, candV, minima, fReps, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        Mask128();
        vsel(reinterpret_cast<__ubuf__ half*>(candI), reinterpret_cast<__ubuf__ half*>(candI),
             reinterpret_cast<__ubuf__ half*>(sent16), hReps, 1, 1, 1, 8, 8, 0, uint8_t{2});
        pipe_barrier(PIPE_V);

        if (aligned > MIN_GRP) {
            const uint32_t tEl = tail * COLS;
            const uint32_t tFull = tEl >> 7;
            if (tFull) {
                Mask128();
                vmin(candI, candI, candI + halfPow * COLS, static_cast<uint8_t>(tFull), 1, 1, 1, 8, 8, 8);
            }
            if (tEl & 64U) {
                Mask64();
                vmin(candI + (tFull << 7), candI + (tFull << 7), candI + halfPow * COLS + (tFull << 7),
                     1, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);
            Mask128();
            for (uint32_t sp = (halfPow >> 1) * COLS; sp >= 128U; sp >>= 1) {
                vmin(candI, candI, candI + sp, static_cast<uint8_t>(sp >> 7), 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
            if (halfPow * COLS >= 128U) {
                Mask64();
                vmin(candI, candI, candI + 64U, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
        }
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vmin(candI, candI, candI + 32U, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        if constexpr (COLS == 16U) {
            set_vector_mask(0ULL, 0xFFFFULL);
            vmin(candI, candI, candI + 16U, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        copy_ubuf_to_ubuf(dstI, candI, 0, 1, IDX_BLKS, 0, 0);
        pipe_barrier(PIPE_V);
    }

    __aicore__ static inline void BareGatherRows(__ubuf__ float* dstV, __ubuf__ int16_t* dstI,
                                                 uint32_t srcVOff, uint32_t srcIOff,
                                                 __ubuf__ int32_t* rowIdx, __ubuf__ uint32_t* addrV,
                                                 __ubuf__ uint32_t* addrI, uint8_t reps8) {
        auto* dstV16 = reinterpret_cast<__ubuf__ uint16_t*>(dstV);
        auto* dstI16 = reinterpret_cast<__ubuf__ uint16_t*>(dstI);
        Mask64();
        if constexpr (COLS == 16U) {
            vshl(addrV, reinterpret_cast<__ubuf__ uint32_t*>(rowIdx), 6U, 1, 1, 1, 8, 8);
            vshl(addrI, reinterpret_cast<__ubuf__ uint32_t*>(rowIdx), 5U, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            Mask128();
            vgatherb(dstV16,       addrV, srcVOff,       16, 2, reps8);
            vgatherb(dstV16 + 16U, addrV, srcVOff + 32U, 16, 2, reps8);
            vgatherb(dstI16,       addrI, srcIOff,       8,  1, reps8);
        } else {
            vshl(addrV, reinterpret_cast<__ubuf__ uint32_t*>(rowIdx), 7U, 1, 1, 1, 8, 8);
            vshl(addrI, reinterpret_cast<__ubuf__ uint32_t*>(rowIdx), 6U, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            Mask128();
            for (uint32_t b = 0U; b < 4U; ++b) {
                vgatherb(dstV16 + b * 16U, addrV, srcVOff + b * 32U, 32, 4, reps8);
            }
            vgatherb(dstI16,       addrI, srcIOff,       16, 2, reps8);
            vgatherb(dstI16 + 16U, addrI, srcIOff + 32U, 16, 2, reps8);
        }
        pipe_barrier(PIPE_V);
    }

    __aicore__ static inline void BareBroadcastRows(__ubuf__ float* dst, __ubuf__ float* rowScalars, uint8_t reps8) {
        auto* dU = reinterpret_cast<__ubuf__ uint32_t*>(dst);
        auto* sU = reinterpret_cast<__ubuf__ uint32_t*>(rowScalars);
        Mask64();
        if constexpr (COLS == 16U) {
            vbrcb(dU,      sU, 2, 16, reps8);
            vbrcb(dU + 8U, sU, 2, 16, reps8);
        } else {
            for (uint32_t b = 0U; b < 4U; ++b) {
                vbrcb(dU + b * 8U, sU, 4, 32, reps8);
            }
        }
    }

    __aicore__ static inline void BareBuildRowTpl(__ubuf__ int16_t* tpl, uint32_t maxRows) {
        set_vector_mask(0ULL, ROW_MASK_BITS);
        const uint32_t initR = (maxRows < 8U) ? maxRows : 8U;
        for (uint32_t r = 0U; r < initR; ++r) {
            vector_dup(tpl + r * COLS, static_cast<int16_t>(r), 1, 1, 1, 8, 0);
        }
        pipe_barrier(PIPE_V);
        for (uint32_t span = 8U; span < maxRows; span <<= 1) {
            const uint32_t el = span * COLS;
            Mask128();
            vadds(tpl + el, tpl, static_cast<int16_t>(span), static_cast<uint8_t>(el >> 7), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ inline void PublishGroups(const __gm__ float* xGm,
                                         __gm__ float* gmFineV, __gm__ int16_t* gmFineI,
                                         __gm__ float* gmPreV,  __gm__ int16_t* gmPreI,
                                         __gm__ float* gmSufV,  __gm__ int16_t* gmSufI,
                                         __gm__ float* gmGrpV,  __gm__ int16_t* gmGrpI,
                                         uint32_t edges, uint32_t M_GRP, uint32_t gFirst, uint32_t gLast,
                                         __ubuf__ uint8_t* p1Ub, __ubuf__ uint8_t* mask,
                                         __ubuf__ int16_t* sent16, bool earlyLoad0) {
        if constexpr (ZERO_FINE) {
            if (gFirst < gLast) {
                auto* raw0      = reinterpret_cast<__ubuf__ float*>(p1Ub + 0U);
                auto* raw1      = reinterpret_cast<__ubuf__ float*>(p1Ub + 32768U);
                auto* t0        = reinterpret_cast<__ubuf__ float*>(p1Ub + 65536U);
                auto* t1        = reinterpret_cast<__ubuf__ float*>(p1Ub + 81920U);
                auto* rowIdx16  = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 90112U);
                auto* sel16     = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 106496U);
                auto* base16    = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 122880U);
                auto* leafOff16 = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 123904U);
                auto* leafV     = reinterpret_cast<__ubuf__ float*>(p1Ub + 124928U);
                auto* leafI     = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 126976U);
                auto* preOutV   = reinterpret_cast<__ubuf__ float*>(p1Ub + 128000U);
                auto* preOutI   = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 130048U);
                auto* sufOutV   = reinterpret_cast<__ubuf__ float*>(p1Ub + 131072U);
                auto* sufOutI   = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 133120U);
                auto* vA        = reinterpret_cast<__ubuf__ float*>(p1Ub + 65536U);
                auto* vB        = reinterpret_cast<__ubuf__ float*>(p1Ub + 68352U);
                auto* iA        = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 106496U);
                auto* iB        = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 108288U);

                BareBuildRowTpl(base16, B_ROWS);
                set_vector_mask(0ULL, ROW_MASK_BITS);
                vector_dup(leafOff16,        int16_t{0},                  1, 1, 1, 8, 0);
                vector_dup(leafOff16 + COLS, static_cast<int16_t>(B_ROWS), 1, 1, 1, 8, 0);
                pipe_barrier(PIPE_V);
                for (uint32_t span = 2U; span < BLKS_PER_GRP; span <<= 1) {
                    const uint32_t el = span * COLS;
                    const int16_t step = static_cast<int16_t>(span * B_ROWS);
                    if (el < 128U) {
                        set_vector_mask(0ULL, (el == 32U) ? 0xFFFFFFFFULL : 0xFFFFFFFFFFFFFFFFULL);
                        vadds(leafOff16 + el, leafOff16, step, 1, 1, 1, 8, 8);
                    } else {
                        Mask128();
                        vadds(leafOff16 + el, leafOff16, step, static_cast<uint8_t>(el >> 7), 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                }
                Mask64();
                #pragma unroll(1)
                for (uint32_t q = 0U; q < 8U; ++q) {
                    vor(rowIdx16 + q * 1024U, base16 + q * 64U, base16 + q * 64U, 16, 1, 1, 1, 4, 0, 0);
                }
                union { uint32_t bits; float value; } inf;
                inf.bits = 0x7f800000U;
                set_cmpmask(cmpMaskAddrPtr);
                pipe_barrier(PIPE_V);

                bool pendingMte3 = false;
                uint32_t idx = 0U;
                #pragma unroll(1)
                for (uint32_t g = gFirst; g < gLast; ++g, ++idx) {
                    const uint32_t pos = g << GRP_ROW_SHIFT;
                    const uint32_t valid = (edges - pos < GRP_ROWS) ? (edges - pos) : GRP_ROWS;
                    const int16_t baseBias = static_cast<int16_t>(static_cast<int32_t>(pos) - 32768);
                    auto* curRaw = (idx & 1U) ? raw1 : raw0;

                    if (idx == 0U && earlyLoad0) {
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                    } else if ((idx & 1U) != 0U) {
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                    } else {
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                    }
                    if (g + 1U < gLast) {
                        const uint32_t nxtPos = (g + 1U) << GRP_ROW_SHIFT;
                        const uint32_t nxtValid = (edges - nxtPos < GRP_ROWS) ? (edges - nxtPos) : GRP_ROWS;
                        auto* nxtRaw = (idx & 1U) ? raw0 : raw1;
                        if (idx >= 1U) {
                            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                        }
                        copy_gm_to_ubuf(nxtRaw, const_cast<__gm__ float*>(xGm + nxtPos * COLS),
                                        0, 1, static_cast<uint16_t>((nxtValid * COLS) >> 3), 0, 0);
                        if ((idx & 1U) == 0U) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                        else set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                    }
                    if (valid < GRP_ROWS) {
                        const uint32_t remEl = (GRP_ROWS - valid) * COLS;
                        const uint32_t fullR = remEl >> 6;
                        const uint32_t tailEl = remEl & 63U;
                        auto* padP = curRaw + valid * COLS;
                        Mask64();
                        if (fullR) vector_dup(padP, inf.value, static_cast<uint8_t>(fullR), 1, 1, 8, 0);
                        if (tailEl) {
                            set_vector_mask(0ULL, (uint64_t{1} << tailEl) - 1ULL);
                            vector_dup(padP + (fullR << 6), inf.value, 1, 1, 1, 8, 0);
                        }
                        pipe_barrier(PIPE_V);
                    }
                    if (pendingMte3) {
                        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
                        pendingMte3 = false;
                    }

                    Mask64();
                    vmin(t0 +   0U, curRaw +   0U, curRaw + 256U, 16, 1, 1, 1, 32, 64, 64);
                    vmin(t0 +  64U, curRaw +  64U, curRaw + 320U, 16, 1, 1, 1, 32, 64, 64);
                    vmin(t0 + 128U, curRaw + 128U, curRaw + 384U, 16, 1, 1, 1, 32, 64, 64);
                    vmin(t0 + 192U, curRaw + 192U, curRaw + 448U, 16, 1, 1, 1, 32, 64, 64);
                    pipe_barrier(PIPE_V);
                    vmin(t1 +  0U, t0 +  0U, t0 + 128U, 16, 1, 1, 1, 16, 32, 32);
                    vmin(t1 + 64U, t0 + 64U, t0 + 192U, 16, 1, 1, 1, 16, 32, 32);
                    pipe_barrier(PIPE_V);
                    vmin(t0, t1, t1 + 64U, 16, 1, 1, 1, 8, 16, 16);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, 0xFFFFFFFFULL);
                    vmin(t0, t0, t0 + 32U, 16, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, 0xFFFFULL);
                    vmin(t0, t0, t0 + 16U, 16, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadds(t0 + 16U, t0, 0.0f, 16, 1, 1, 8, 8);
                    vadds(leafV,    t0, 0.0f, 16, 1, 1, 2, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, 0xFFFFFFFFULL);
                    vadds(t0 + 32U, t0, 0.0f, 16, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    Mask64();
                    #pragma unroll(1)
                    for (uint32_t q = 0U; q < 8U; ++q) {
                        vcmpv_eq(mask + q * 128U, curRaw + q * 64U, t0, 16, 1, 1, 1, 8, 64, 8);
                    }
                    pipe_barrier(PIPE_V);
                    Mask128();
                    vsel(reinterpret_cast<__ubuf__ half*>(sel16), reinterpret_cast<__ubuf__ half*>(rowIdx16),
                         reinterpret_cast<__ubuf__ half*>(sent16), 64, 1, 1, 1, 8, 8, 0, uint8_t{2});
                    pipe_barrier(PIPE_V);
                    vmin(sel16, sel16, sel16 + 4096U, 32, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                    vmin(sel16, sel16, sel16 + 2048U, 16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                    vmin(sel16, sel16, sel16 + 1024U,  8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, 0xFFFFFFFFULL);
                    vmin(sel16, sel16, sel16 + 32U, 16, 1, 1, 1, 4, 4, 4); pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, 0xFFFFULL);
                    vmin(sel16, sel16, sel16 + 16U, 16, 1, 1, 1, 4, 4, 4); pipe_barrier(PIPE_V);
                    vadds(leafI, sel16, baseBias, 16, 1, 1, 1, 4); pipe_barrier(PIPE_V);
                    Mask128();
                    vadd(leafI, leafI, leafOff16, 2, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);

                    const uint32_t blkOff = g * BLKS_PER_GRP * COLS;
                    #pragma unroll(1)
                    for (uint32_t dir = 0U; dir < 2U; ++dir) {
                        constexpr uint32_t cnt1 = BLKS_PER_GRP - 1U;
                        constexpr uint8_t fR1 = static_cast<uint8_t>((cnt1 * COLS + 63U) >> 6);
                        constexpr uint8_t hR1 = static_cast<uint8_t>((fR1 + 1U) >> 1);
                        const uint32_t mg1 = (dir == 0U) ? 1U : 0U;
                        const uint32_t cp1 = (dir == 0U) ? 0U : cnt1;
                        BareFlatMerge(vA + mg1 * COLS, iA + mg1 * COLS, leafV, leafI, leafV + COLS, leafI + COLS, mask, fR1, hR1);
                        copy_ubuf_to_ubuf(vA + cp1 * COLS, leafV + cp1 * COLS, 0, 1, ROW_BLKS, 0, 0);
                        copy_ubuf_to_ubuf(iA + cp1 * COLS, leafI + cp1 * COLS, 0, 1, IDX_BLKS, 0, 0);
                        pipe_barrier(PIPE_V);

                        auto* vCur = vA; auto* vNxt = vB;
                        auto* iCur = iA; auto* iNxt = iB;
                        #pragma unroll(1)
                        for (uint32_t d = 2U; d < BLKS_PER_GRP; d <<= 1) {
                            const uint32_t cnt = BLKS_PER_GRP - d;
                            const uint8_t fR = static_cast<uint8_t>((cnt * COLS + 63U) >> 6);
                            const uint8_t hR = static_cast<uint8_t>((fR + 1U) >> 1);
                            const uint32_t mgDst = (dir == 0U) ? d : 0U;
                            const uint32_t cpOff = (dir == 0U) ? 0U : cnt;
                            BareFlatMerge(vNxt + mgDst * COLS, iNxt + mgDst * COLS, vCur, iCur,
                                          vCur + d * COLS, iCur + d * COLS, mask, fR, hR);
                            copy_ubuf_to_ubuf(vNxt + cpOff * COLS, vCur + cpOff * COLS, 0, 1,
                                              static_cast<uint16_t>((d * COLS) >> 3), 0, 0);
                            copy_ubuf_to_ubuf(iNxt + cpOff * COLS, iCur + cpOff * COLS, 0, 1,
                                              static_cast<uint16_t>((d * COLS) >> 4), 0, 0);
                            pipe_barrier(PIPE_V);
                            auto* tv = vCur; vCur = vNxt; vNxt = tv;
                            auto* ti = iCur; iCur = iNxt; iNxt = ti;
                        }
                        auto* dstOutV = (dir == 0U) ? preOutV : sufOutV;
                        auto* dstOutI = (dir == 0U) ? preOutI : sufOutI;
                        copy_ubuf_to_ubuf(dstOutV, vCur, 0, 1, static_cast<uint16_t>((BLKS_PER_GRP * COLS) >> 3), 0, 0);
                        copy_ubuf_to_ubuf(dstOutI, iCur, 0, 1, static_cast<uint16_t>((BLKS_PER_GRP * COLS) >> 4), 0, 0);
                        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        copy_ubuf_to_gm(((dir == 0U) ? gmPreV : gmSufV) + blkOff, dstOutV, 0, 1,
                                        static_cast<uint16_t>((BLKS_PER_GRP * COLS) >> 3), 0, 0);
                        copy_ubuf_to_gm(((dir == 0U) ? gmPreI : gmSufI) + blkOff, dstOutI, 0, 1,
                                        static_cast<uint16_t>((BLKS_PER_GRP * COLS) >> 4), 0, 0);
                        if (dir == 1U) {
                            copy_ubuf_to_gm(gmGrpV + g * COLS, dstOutV, 0, 1, ROW_BLKS, 0, 0);
                            copy_ubuf_to_gm(gmGrpI + g * COLS, dstOutI, 0, 1, IDX_BLKS, 0, 0);
                            if (g + 1U < gLast) {
                                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
                                pendingMte3 = true;
                            }
                        }
                    }
                }
                if (pendingMte3) {
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
                }
            }
        } else {
            const uint32_t core = GetBlockIdx(), cores = GetBlockNum();
            if (core < M_GRP) {
                auto* raw0      = reinterpret_cast<__ubuf__ float*>(p1Ub + 0U);
                auto* t0        = reinterpret_cast<__ubuf__ float*>(p1Ub + 32768U);
                auto* rowIdx16  = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 57344U);
                auto* sel16     = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 73728U);
                auto* fineOff16 = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 90112U);
                auto* base16    = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 94208U);
                auto* fineV     = reinterpret_cast<__ubuf__ float*>(p1Ub + 94720U);
                auto* fineI     = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 102912U);
                auto* preOutV   = reinterpret_cast<__ubuf__ float*>(p1Ub + 107008U);
                auto* preOutI   = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 109056U);
                auto* sufOutV   = reinterpret_cast<__ubuf__ float*>(p1Ub + 110336U);
                auto* sufOutI   = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 112384U);

                auto* evV = reinterpret_cast<__ubuf__ float*>(p1Ub + 32768U);
                auto* odV = reinterpret_cast<__ubuf__ float*>(p1Ub + 37120U);
                auto* cV  = reinterpret_cast<__ubuf__ float*>(p1Ub + 41472U);
                auto* vA  = reinterpret_cast<__ubuf__ float*>(p1Ub + 49152U);
                auto* vB  = reinterpret_cast<__ubuf__ float*>(p1Ub + 51968U);
                auto* evI = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 73728U);
                auto* odI = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 76032U);
                auto* cI  = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 78336U);
                auto* iA  = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 81920U);
                auto* iB  = reinterpret_cast<__ubuf__ int16_t*>(p1Ub + 83712U);

                set_vector_mask(0ULL, ROW_MASK_BITS);
                for (uint32_t r = 0U; r < F_ROWS; ++r) {
                    vector_dup(base16 + r * COLS, static_cast<int16_t>(r), 1, 1, 1, 8, 0);
                }
                vector_dup(fineOff16, int16_t{0}, 1, 1, 1, 8, 0);
                vector_dup(fineOff16 + COLS, static_cast<int16_t>(F_ROWS), 1, 1, 1, 8, 0);
                pipe_barrier(PIPE_V);
                Mask64();
                vor(rowIdx16,         base16,       base16,       64, 1, 1, 1, 4, 0, 0);
                vor(rowIdx16 + 4096U, base16 + 64U, base16 + 64U, 64, 1, 1, 1, 4, 0, 0);
                for (uint32_t span = 2U; span < FINES_PER_GRP; span <<= 1) {
                    const uint32_t el = span * COLS;
                    const int16_t step = static_cast<int16_t>(span * F_ROWS);
                    if (el < 128U) {
                        set_vector_mask(0ULL, (el == 32U) ? 0xFFFFFFFFULL : 0xFFFFFFFFFFFFFFFFULL);
                        vadds(fineOff16 + el, fineOff16, step, 1, 1, 1, 8, 8);
                    } else {
                        Mask128();
                        vadds(fineOff16 + el, fineOff16, step, static_cast<uint8_t>(el >> 7), 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                }

                union { uint32_t bits; float value; } inf;
                inf.bits = 0x7f800000U;
                set_cmpmask(cmpMaskAddrPtr);
                pipe_barrier(PIPE_V);

                bool pendingMte3 = false;
                for (uint32_t g = core; g < M_GRP; g += cores) {
                    const uint32_t pos = g << GRP_ROW_SHIFT;
                    const uint32_t valid = (edges - pos < GRP_ROWS) ? (edges - pos) : GRP_ROWS;
                    const int16_t baseBias = static_cast<int16_t>(static_cast<int32_t>(pos) - 32768);

                    if (g == core && earlyLoad0) {
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                    } else {
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                        copy_gm_to_ubuf(raw0, const_cast<__gm__ float*>(xGm + pos * COLS),
                                        0, 1, static_cast<uint16_t>((valid * COLS) >> 3), 0, 0);
                        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    }
                    if (valid < GRP_ROWS) {
                        const uint32_t remEl = (GRP_ROWS - valid) * COLS;
                        const uint32_t fullR = remEl >> 6;
                        const uint32_t tailEl = remEl & 63U;
                        auto* padP = raw0 + valid * COLS;
                        Mask64();
                        if (fullR) vector_dup(padP, inf.value, static_cast<uint8_t>(fullR), 1, 1, 8, 0);
                        if (tailEl) {
                            set_vector_mask(0ULL, (uint64_t{1} << tailEl) - 1ULL);
                            vector_dup(padP + (fullR << 6), inf.value, 1, 1, 1, 8, 0);
                        }
                        pipe_barrier(PIPE_V);
                    }
                    if (pendingMte3) {
                        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
                        pendingMte3 = false;
                    }

                    Mask64();
                    vmin(t0, raw0, raw0 + 64U, 64, 1, 1, 1, 8, 16, 16);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, 0xFFFFFFFFULL);
                    vmin(t0, t0, t0 + 32U, 64, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadds(t0 + 32U, t0, 0.0f, 64, 1, 1, 8, 8);
                    vadds(fineV,    t0, 0.0f, 64, 1, 1, 4, 8);
                    pipe_barrier(PIPE_V);
                    Mask64();
                    vcmpv_eq(mask + 0U,   raw0 + 0U,  t0, 64, 1, 1, 1, 8, 16, 8);
                    vcmpv_eq(mask + 512U, raw0 + 64U, t0, 64, 1, 1, 1, 8, 16, 8);
                    pipe_barrier(PIPE_V);
                    Mask128();
                    vsel(reinterpret_cast<__ubuf__ half*>(sel16), reinterpret_cast<__ubuf__ half*>(rowIdx16),
                         reinterpret_cast<__ubuf__ half*>(sent16), 64, 1, 1, 1, 8, 8, 0, uint8_t{2});
                    pipe_barrier(PIPE_V);
                    vmin(sel16, sel16, sel16 + 4096U, 32, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, 0xFFFFFFFFULL);
                    vmin(sel16, sel16, sel16 + 32U, 64, 1, 1, 1, 4, 4, 4);
                    pipe_barrier(PIPE_V);
                    vadds(fineI, sel16, baseBias, 64, 1, 1, 2, 4);
                    pipe_barrier(PIPE_V);
                    Mask128();
                    vadd(fineI, fineI, fineOff16, 16, 1, 1, 1, 8, 8, 8);
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    const uint32_t fineOff = g * FINES_PER_GRP * COLS;
                    copy_ubuf_to_gm(gmFineV + fineOff, fineV, 0, 1, static_cast<uint16_t>((FINES_PER_GRP * COLS) >> 3), 0, 0);
                    copy_ubuf_to_gm(gmFineI + fineOff, fineI, 0, 1, static_cast<uint16_t>((FINES_PER_GRP * COLS) >> 4), 0, 0);

                    FoldPairs(cV, cI, fineV, fineI, 32U, evV, odV, evI, odI, mask);
                    FoldPairs(cV, cI, cV,    cI,    16U, evV, odV, evI, odI, mask);

                    const uint32_t blkOff = g * BLKS_PER_GRP * COLS;
                    #pragma unroll(1)
                    for (uint32_t dir = 0U; dir < 2U; ++dir) {
                        constexpr uint32_t cnt1 = BLKS_PER_GRP - 1U;
                        constexpr uint8_t fR1 = static_cast<uint8_t>((cnt1 * COLS + 63U) >> 6);
                        constexpr uint8_t hR1 = static_cast<uint8_t>((fR1 + 1U) >> 1);
                        const uint32_t mg1 = (dir == 0U) ? 1U : 0U;
                        const uint32_t cp1 = (dir == 0U) ? 0U : cnt1;
                        BareFlatMerge(vA + mg1 * COLS, iA + mg1 * COLS, cV, cI, cV + COLS, cI + COLS, mask, fR1, hR1);
                        copy_ubuf_to_ubuf(vA + cp1 * COLS, cV + cp1 * COLS, 0, 1, ROW_BLKS, 0, 0);
                        copy_ubuf_to_ubuf(iA + cp1 * COLS, cI + cp1 * COLS, 0, 1, IDX_BLKS, 0, 0);
                        pipe_barrier(PIPE_V);

                        auto* vCur = vA; auto* vNxt = vB;
                        auto* iCur = iA; auto* iNxt = iB;
                        for (uint32_t d = 2U; d < BLKS_PER_GRP; d <<= 1) {
                            const uint32_t cnt = BLKS_PER_GRP - d;
                            const uint8_t fR = static_cast<uint8_t>((cnt * COLS + 63U) >> 6);
                            const uint8_t hR = static_cast<uint8_t>((fR + 1U) >> 1);
                            const uint32_t mgDst = (dir == 0U) ? d : 0U;
                            const uint32_t cpOff = (dir == 0U) ? 0U : cnt;
                            BareFlatMerge(vNxt + mgDst * COLS, iNxt + mgDst * COLS, vCur, iCur,
                                          vCur + d * COLS, iCur + d * COLS, mask, fR, hR);
                            copy_ubuf_to_ubuf(vNxt + cpOff * COLS, vCur + cpOff * COLS, 0, 1,
                                              static_cast<uint16_t>((d * COLS) >> 3), 0, 0);
                            copy_ubuf_to_ubuf(iNxt + cpOff * COLS, iCur + cpOff * COLS, 0, 1,
                                              static_cast<uint16_t>((d * COLS) >> 4), 0, 0);
                            pipe_barrier(PIPE_V);
                            auto* tv = vCur; vCur = vNxt; vNxt = tv;
                            auto* ti = iCur; iCur = iNxt; iNxt = ti;
                        }
                        auto* dstOutV = (dir == 0U) ? preOutV : sufOutV;
                        auto* dstOutI = (dir == 0U) ? preOutI : sufOutI;
                        copy_ubuf_to_ubuf(dstOutV, vCur, 0, 1, static_cast<uint16_t>((BLKS_PER_GRP * COLS) >> 3), 0, 0);
                        copy_ubuf_to_ubuf(dstOutI, iCur, 0, 1, static_cast<uint16_t>((BLKS_PER_GRP * COLS) >> 4), 0, 0);
                        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        copy_ubuf_to_gm(((dir == 0U) ? gmPreV : gmSufV) + blkOff, dstOutV, 0, 1,
                                        static_cast<uint16_t>((BLKS_PER_GRP * COLS) >> 3), 0, 0);
                        copy_ubuf_to_gm(((dir == 0U) ? gmPreI : gmSufI) + blkOff, dstOutI, 0, 1,
                                        static_cast<uint16_t>((BLKS_PER_GRP * COLS) >> 4), 0, 0);
                        if (dir == 1U) {
                            copy_ubuf_to_gm(gmGrpV + g * COLS, dstOutV, 0, 1, ROW_BLKS, 0, 0);
                            copy_ubuf_to_gm(gmGrpI + g * COLS, dstOutI, 0, 1, IDX_BLKS, 0, 0);
                            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
                            pendingMte3 = true;
                        }
                    }
                }
                if (pendingMte3) {
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
                }
            }
        }
        pipe_barrier(PIPE_MTE3);
        ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
    }

    // 100% Register-only exact resolver (ZERO sMeta UB stalls, ZERO stack arrays!)
    __aicore__ inline void ResolvePass(__ubuf__ uint32_t* items, uint32_t itemCnt, uint32_t sameEnd,
                                       bool allowOneSided,
                                       const __gm__ float* xGm,
                                       const __gm__ float* gmFineV, const __gm__ int16_t* gmFineI,
                                       const __gm__ float* gmSufV,  const __gm__ int16_t* gmSufI,
                                       const __ubuf__ int64_t* ptrAddr, uint32_t M_GRP,
                                       const __ubuf__ float* metaLoF, const __ubuf__ float* metaHiF,
                                       __ubuf__ float* upperStVal, __ubuf__ int16_t* upperStIdx,
                                       __ubuf__ float* ubSufV, __ubuf__ int16_t* ubSufI,
                                       __ubuf__ float* ubPreV, __ubuf__ int16_t* ubPreI,
                                       __ubuf__ uint8_t* tailUb, __ubuf__ uint8_t* mask,
                                       __ubuf__ int16_t* sent16,
                                       __ubuf__ float* stagedVal, __ubuf__ int16_t* stagedArg,
                                       float infVal, uint32_t& verCnt) {
        constexpr uint32_t candVBytes = MAX_CAND * ROW_BYTES;
        constexpr uint32_t candIBytes = MAX_CAND * IDX_BYTES;
        constexpr uint32_t rawTplBytes = ((TPL_ROWS * IDX_BYTES) + 255U) & ~255U;

        auto* candV   = reinterpret_cast<__ubuf__ float*>(tailUb);
        auto* candI   = reinterpret_cast<__ubuf__ int16_t*>(tailUb + candVBytes);
        auto* minima  = reinterpret_cast<__ubuf__ float*>(tailUb + candVBytes + candIBytes);
        auto* rawTpl  = reinterpret_cast<__ubuf__ int16_t*>(tailUb + candVBytes + candIBytes + MIN_BYTES);
        auto* verMask = tailUb + candVBytes + candIBytes + MIN_BYTES + rawTplBytes;
        auto* verRows = reinterpret_cast<__ubuf__ uint16_t*>(verMask + MAX_VER * 32U);

        if (allowOneSided) {
            BareBuildRowTpl(rawTpl, TPL_ROWS);
        }

        if constexpr (ZERO_FINE) {
            // 1. Direct 127-row chunked same_grp resolve on C3 (0 gmFine, 1 chunk for <=128 rows!)
            #pragma unroll(1)
            for (uint32_t m = 0U; m < sameEnd; ++m) {
                const uint32_t row = items[m] & ROW_MASK;
                const uint32_t beg = static_cast<uint32_t>(ptrAddr[row]);
                const uint32_t end = static_cast<uint32_t>(ptrAddr[row + 1U]);
                #pragma unroll(1)
                for (uint32_t p = beg; p < end; p += SAME_CHUNK) {
                    const uint32_t cLen = (end - p < SAME_CHUNK) ? (end - p) : SAME_CHUNK;
                    const uint32_t dstRow = (p == beg) ? 0U : 1U;
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                    copy_gm_to_ubuf(candV + dstRow * COLS, const_cast<__gm__ float*>(xGm + p * COLS),
                                    0, 1, static_cast<uint16_t>((cLen * COLS) >> 3), 0, 0);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    const int16_t bias = static_cast<int16_t>(static_cast<int32_t>(p) - 32768);
                    set_vector_mask(0ULL, ROW_MASK_BITS);
                    const uint32_t f1 = (cLen <= 64U) ? cLen : 64U;
                    vadds(candI + dstRow * COLS, rawTpl, bias, static_cast<uint8_t>(f1), 1, 1, IDX_BLKS, IDX_BLKS);
                    if (cLen > 64U) {
                        vadds(candI + (dstRow + 64U) * COLS, rawTpl, static_cast<int16_t>(bias + 64),
                              static_cast<uint8_t>(cLen - 64U), 1, 1, IDX_BLKS, IDX_BLKS);
                    }
                    if (dstRow) {
                        copy_ubuf_to_ubuf(candV, stagedVal + row * COLS, 0, 1, ROW_BLKS, 0, 0);
                        copy_ubuf_to_ubuf(candI, stagedArg + row * COLS, 0, 1, IDX_BLKS, 0, 0);
                    }
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    pipe_barrier(PIPE_V);
                    BareFastReduce(candV, candI, cLen + dstRow, minima,
                                   stagedVal + row * COLS, stagedArg + row * COLS, mask, sent16, infVal);
                }
            }
            // 2. Register-only cross-group resolve on C3 (100% UB summaries, <=1 DMA for 1-sided!)
            #pragma unroll(1)
            for (uint32_t m = sameEnd; m < itemCnt; ++m) {
                const uint32_t item = items[m];
                const uint32_t row = item & ROW_MASK;
                const bool wantL = allowOneSided && ((item & FLAG_L) != 0U);
                const bool wantR = allowOneSided && ((item & FLAG_R) != 0U);
                const uint32_t beg = static_cast<uint32_t>(ptrAddr[row]);
                const uint32_t end = static_cast<uint32_t>(ptrAddr[row + 1U]);
                const uint32_t bL = beg >> B_SHIFT;
                const uint32_t bR = (end - 1U) >> B_SHIFT;
                const uint32_t gL = beg >> GRP_ROW_SHIFT;
                const uint32_t gR = (end - 1U) >> GRP_ROW_SHIFT;
                const uint32_t rBeg = beg & B_MASK;
                const uint32_t rEnd = (end - 1U) & B_MASK;
                const uint32_t rightStart = bR << B_SHIFT;

                uint32_t leftLen = 0U, rightLen = 0U, inBL = 0U, inBR = 0U, st0 = 0U, st1 = 0U;
                bool hasSuf = false, hasPre = false, hasMid0 = false, hasMid1 = false;
                uint8_t verMode = 0U;
                const bool do1L = wantL && !wantR && (verCnt < MAX_VER);
                const bool do1R = !wantL && wantR && (verCnt < MAX_VER);

                if (do1R) {
                    inBL = bL; hasSuf = true;
                    rightLen = (rEnd == B_MASK) ? 0U : (rEnd + 1U);
                    if (rEnd == B_MASK) { inBR = bR; hasPre = true; }
                    else if ((bR & (BLKS_PER_GRP - 1U)) != 0U) { inBR = bR - 1U; hasPre = true; }
                    verMode = 2U;
                } else if (do1L) {
                    leftLen = (rBeg == 0U) ? 0U : (B_ROWS - rBeg);
                    inBL = (rBeg == 0U) ? bL : (bL + 1U);
                    hasSuf = ((inBL >> GRP_BLK_SHIFT) == gL);
                    inBR = bR; hasPre = true;
                    verMode = 1U;
                } else {
                    leftLen = (rBeg == 0U) ? 0U : (B_ROWS - rBeg);
                    inBL = (rBeg == 0U) ? bL : (bL + 1U);
                    hasSuf = ((inBL >> GRP_BLK_SHIFT) == gL);
                    rightLen = (rEnd == B_MASK) ? 0U : (rEnd + 1U);
                    if (rEnd == B_MASK) { inBR = bR; hasPre = true; }
                    else if ((bR & (BLKS_PER_GRP - 1U)) != 0U) { inBR = bR - 1U; hasPre = true; }
                }
                const uint32_t gap = gR - gL - 1U;
                if (gap > 0U) {
                    const uint32_t lv = FloorLog(gap);
                    const uint32_t w = 1U << lv;
                    const uint32_t base = lv * (M_GRP + 1U) + 1U - w;
                    st0 = base + gL + 1U; hasMid0 = true;
                    if (gap != w) { st1 = base + gR - w; hasMid1 = true; }
                }

                uint32_t cnt = 0U;
                const uint32_t posLeft  = cnt; cnt += leftLen;
                const uint32_t posSuf   = cnt; if (hasSuf) ++cnt;
                const uint32_t posM0    = cnt; if (hasMid0) ++cnt;
                const uint32_t posM1    = cnt; if (hasMid1) ++cnt;
                const uint32_t posPre   = cnt; if (hasPre) ++cnt;
                const uint32_t posRight = cnt; cnt += rightLen;

                const bool hasDma = (leftLen != 0U) || (rightLen != 0U);
                if (hasDma) {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                    if (leftLen) {
                        copy_gm_to_ubuf(candV + posLeft * COLS, const_cast<__gm__ float*>(xGm + beg * COLS),
                                        0, 1, static_cast<uint16_t>((leftLen * COLS) >> 3), 0, 0);
                    }
                    if (rightLen) {
                        copy_gm_to_ubuf(candV + posRight * COLS, const_cast<__gm__ float*>(xGm + rightStart * COLS),
                                        0, 1, static_cast<uint16_t>((rightLen * COLS) >> 3), 0, 0);
                    }
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                }
                if (leftLen) {
                    const int16_t bias = static_cast<int16_t>(static_cast<int32_t>(beg) - 32768);
                    set_vector_mask(0ULL, ROW_MASK_BITS);
                    vadds(candI + posLeft * COLS, rawTpl, bias, static_cast<uint8_t>(leftLen), 1, 1, IDX_BLKS, IDX_BLKS);
                }
                if (hasSuf) {
                    copy_ubuf_to_ubuf(candV + posSuf * COLS, ubSufV + inBL * COLS, 0, 1, ROW_BLKS, 0, 0);
                    copy_ubuf_to_ubuf(candI + posSuf * COLS, ubSufI + inBL * COLS, 0, 1, IDX_BLKS, 0, 0);
                }
                if (hasMid0) {
                    copy_ubuf_to_ubuf(candV + posM0 * COLS, upperStVal + st0 * COLS, 0, 1, ROW_BLKS, 0, 0);
                    copy_ubuf_to_ubuf(candI + posM0 * COLS, upperStIdx + st0 * COLS, 0, 1, IDX_BLKS, 0, 0);
                }
                if (hasMid1) {
                    copy_ubuf_to_ubuf(candV + posM1 * COLS, upperStVal + st1 * COLS, 0, 1, ROW_BLKS, 0, 0);
                    copy_ubuf_to_ubuf(candI + posM1 * COLS, upperStIdx + st1 * COLS, 0, 1, IDX_BLKS, 0, 0);
                }
                if (hasPre) {
                    copy_ubuf_to_ubuf(candV + posPre * COLS, ubPreV + inBR * COLS, 0, 1, ROW_BLKS, 0, 0);
                    copy_ubuf_to_ubuf(candI + posPre * COLS, ubPreI + inBR * COLS, 0, 1, IDX_BLKS, 0, 0);
                }
                if (rightLen) {
                    const int16_t bias = static_cast<int16_t>(static_cast<int32_t>(rightStart) - 32768);
                    set_vector_mask(0ULL, ROW_MASK_BITS);
                    vadds(candI + posRight * COLS, rawTpl, bias, static_cast<uint8_t>(rightLen), 1, 1, IDX_BLKS, IDX_BLKS);
                }
                if (hasDma) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                pipe_barrier(PIPE_V);

                BareFastReduce(candV, candI, cnt, minima,
                               stagedVal + row * COLS, stagedArg + row * COLS, mask, sent16, infVal);
                if (verMode != 0U) {
                    float lim = (verMode == 1U) ? metaHiF[row] : metaLoF[row];
                    set_vector_mask(0ULL, ROW_MASK_BITS);
                    vconv_s162f32(minima, stagedArg + row * COLS, 1, 1, 1, 8, 4);
                    vector_dup(minima + 64U, lim, 1, 1, 1, 8, 0);
                    pipe_barrier(PIPE_V);
                    if (verMode == 1U) {
                        vcmpv_ge(verMask + verCnt * 32U, minima, minima + 64U, 1, 1, 1, 1, 8, 8, 8);
                    } else {
                        vcmpv_lt(verMask + verCnt * 32U, minima, minima + 64U, 1, 1, 1, 1, 8, 8, 8);
                    }
                    verRows[verCnt++] = static_cast<uint16_t>(row);
                    pipe_barrier(PIPE_V);
                }
            }
        } else {
            for (uint32_t m = 0U; m < itemCnt; ++m) {
                const uint32_t item = items[m];
                const uint32_t row = item & ROW_MASK;
                const bool wantL = allowOneSided && ((item & FLAG_L) != 0U);
                const bool wantR = allowOneSided && ((item & FLAG_R) != 0U);
                const uint32_t beg = static_cast<uint32_t>(ptrAddr[row]);
                const uint32_t end = static_cast<uint32_t>(ptrAddr[row + 1U]);
                const uint32_t fL = beg >> FINE_SHIFT;
                const uint32_t fR = (end - 1U) >> FINE_SHIFT;
                const uint32_t gL = beg >> GRP_ROW_SHIFT;
                const uint32_t gR = (end - 1U) >> GRP_ROW_SHIFT;

                uint32_t leftLen = 0U, rightLen = 0U, leftFines = 0U, rightFines = 0U;
                uint32_t inFL = 0U, rightFineStart = 0U, inBL = 0U, inBR = 0U, rightStart = (end - 1U) & ~F_MASK;
                uint32_t st0 = 0U, st1 = 0U;
                bool hasSuf = false, hasPre = false, hasMid0 = false, hasMid1 = false;
                uint8_t verMode = 0U;

                const bool do1L = wantL && !wantR && (verCnt < MAX_VER);
                const bool do1R = !wantL && wantR && (verCnt < MAX_VER);

                if (fR - fL <= 1U) {
                    leftLen = end - beg;
                } else {
                    const uint32_t rBeg = beg & F_MASK;
                    const uint32_t rEnd = (end - 1U) & F_MASK;
                    if (gL == gR) {
                        leftLen = (rBeg == 0U) ? 0U : (F_ROWS - rBeg);
                        inFL = (rBeg == 0U) ? fL : (fL + 1U);
                        rightLen = (rEnd == F_MASK) ? 0U : (rEnd + 1U);
                        const uint32_t inFR = (rEnd == F_MASK) ? fR : (fR - 1U);
                        leftFines = inFR - inFL + 1U;
                    } else {
                        if (do1R) {
                            inBL = beg >> B_SHIFT;
                            hasSuf = true;
                            rightLen = (rEnd == F_MASK) ? 0U : (rEnd + 1U);
                            const uint32_t inFR = (rEnd == F_MASK) ? fR : (fR - 1U);
                            const uint32_t inBRp1 = (inFR + 1U) >> FINE_TO_BLK_SHIFT;
                            if (inBRp1 > (gR << GRP_BLK_SHIFT)) { hasPre = true; inBR = inBRp1 - 1U; }
                            rightFineStart = inBRp1 << FINE_TO_BLK_SHIFT;
                            rightFines = (inFR + 1U) - rightFineStart;
                            verMode = 2U;
                        } else if (do1L) {
                            leftLen = (rBeg == 0U) ? 0U : (F_ROWS - rBeg);
                            inFL = (rBeg == 0U) ? fL : (fL + 1U);
                            inBL = (inFL + FINES_PER_BLK - 1U) >> FINE_TO_BLK_SHIFT;
                            leftFines = (inBL << FINE_TO_BLK_SHIFT) - inFL;
                            hasSuf = ((inBL >> GRP_BLK_SHIFT) == gL);
                            inBR = (end - 1U) >> B_SHIFT;
                            hasPre = true;
                            verMode = 1U;
                        } else {
                            leftLen = (rBeg == 0U) ? 0U : (F_ROWS - rBeg);
                            inFL = (rBeg == 0U) ? fL : (fL + 1U);
                            inBL = (inFL + FINES_PER_BLK - 1U) >> FINE_TO_BLK_SHIFT;
                            leftFines = (inBL << FINE_TO_BLK_SHIFT) - inFL;
                            hasSuf = ((inBL >> GRP_BLK_SHIFT) == gL);
                            rightLen = (rEnd == F_MASK) ? 0U : (rEnd + 1U);
                            const uint32_t inFR = (rEnd == F_MASK) ? fR : (fR - 1U);
                            const uint32_t inBRp1 = (inFR + 1U) >> FINE_TO_BLK_SHIFT;
                            if (inBRp1 > (gR << GRP_BLK_SHIFT)) { hasPre = true; inBR = inBRp1 - 1U; }
                            rightFineStart = inBRp1 << FINE_TO_BLK_SHIFT;
                            rightFines = (inFR + 1U) - rightFineStart;
                        }
                        const uint32_t gap = gR - gL - 1U;
                        if (gap > 0U) {
                            const uint32_t lv = FloorLog(gap);
                            const uint32_t w = 1U << lv;
                            const uint32_t base = lv * (M_GRP + 1U) + 1U - w;
                            st0 = base + gL + 1U;
                            hasMid0 = true;
                            if (gap != w) { st1 = base + gR - w; hasMid1 = true; }
                        }
                    }
                }

                uint32_t cnt = 0U;
                const uint32_t posLeft  = cnt; cnt += leftLen;
                const uint32_t posLF    = cnt; cnt += leftFines;
                const uint32_t posSuf   = cnt; if (hasSuf) ++cnt;
                const uint32_t posM0    = cnt; if (hasMid0) ++cnt;
                const uint32_t posM1    = cnt; if (hasMid1) ++cnt;
                const uint32_t posPre   = cnt; if (hasPre) ++cnt;
                const uint32_t posRF    = cnt; cnt += rightFines;
                const uint32_t posRight = cnt; cnt += rightLen;

                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                if (leftLen) {
                    copy_gm_to_ubuf(candV + posLeft * COLS, const_cast<__gm__ float*>(xGm + beg * COLS),
                                    0, 1, static_cast<uint16_t>((leftLen * COLS) >> 3), 0, 0);
                }
                if (leftFines) {
                    copy_gm_to_ubuf(candV + posLF * COLS, const_cast<__gm__ float*>(gmFineV + inFL * COLS),
                                    0, 1, static_cast<uint16_t>((leftFines * COLS) >> 3), 0, 0);
                    copy_gm_to_ubuf(candI + posLF * COLS, const_cast<__gm__ int16_t*>(gmFineI + inFL * COLS),
                                    0, 1, static_cast<uint16_t>((leftFines * COLS) >> 4), 0, 0);
                }
                if (hasSuf) {
                    copy_gm_to_ubuf(candV + posSuf * COLS, const_cast<__gm__ float*>(gmSufV + inBL * COLS),
                                    0, 1, ROW_BLKS, 0, 0);
                    copy_gm_to_ubuf(candI + posSuf * COLS, const_cast<__gm__ int16_t*>(gmSufI + inBL * COLS),
                                    0, 1, IDX_BLKS, 0, 0);
                }
                if (rightFines) {
                    copy_gm_to_ubuf(candV + posRF * COLS, const_cast<__gm__ float*>(gmFineV + rightFineStart * COLS),
                                    0, 1, static_cast<uint16_t>((rightFines * COLS) >> 3), 0, 0);
                    copy_gm_to_ubuf(candI + posRF * COLS, const_cast<__gm__ int16_t*>(gmFineI + rightFineStart * COLS),
                                    0, 1, static_cast<uint16_t>((rightFines * COLS) >> 4), 0, 0);
                }
                if (rightLen) {
                    copy_gm_to_ubuf(candV + posRight * COLS, const_cast<__gm__ float*>(xGm + rightStart * COLS),
                                    0, 1, static_cast<uint16_t>((rightLen * COLS) >> 3), 0, 0);
                }
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

                if (leftLen) {
                    const int16_t bias = static_cast<int16_t>(static_cast<int32_t>(beg) - 32768);
                    set_vector_mask(0ULL, ROW_MASK_BITS);
                    vadds(candI + posLeft * COLS, rawTpl, bias, static_cast<uint8_t>(leftLen), 1, 1, IDX_BLKS, IDX_BLKS);
                }
                if (hasMid0) {
                    copy_ubuf_to_ubuf(candV + posM0 * COLS, upperStVal + st0 * COLS, 0, 1, ROW_BLKS, 0, 0);
                    copy_ubuf_to_ubuf(candI + posM0 * COLS, upperStIdx + st0 * COLS, 0, 1, IDX_BLKS, 0, 0);
                }
                if (hasMid1) {
                    copy_ubuf_to_ubuf(candV + posM1 * COLS, upperStVal + st1 * COLS, 0, 1, ROW_BLKS, 0, 0);
                    copy_ubuf_to_ubuf(candI + posM1 * COLS, upperStIdx + st1 * COLS, 0, 1, IDX_BLKS, 0, 0);
                }
                if (hasPre) {
                    copy_ubuf_to_ubuf(candV + posPre * COLS, ubPreV + inBR * COLS, 0, 1, ROW_BLKS, 0, 0);
                    copy_ubuf_to_ubuf(candI + posPre * COLS, ubPreI + inBR * COLS, 0, 1, IDX_BLKS, 0, 0);
                }
                if (rightLen) {
                    const int16_t bias = static_cast<int16_t>(static_cast<int32_t>(rightStart) - 32768);
                    set_vector_mask(0ULL, ROW_MASK_BITS);
                    vadds(candI + posRight * COLS, rawTpl, bias, static_cast<uint8_t>(rightLen), 1, 1, IDX_BLKS, IDX_BLKS);
                }
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                pipe_barrier(PIPE_V);

                BareFastReduce(candV, candI, cnt, minima,
                               stagedVal + row * COLS, stagedArg + row * COLS, mask, sent16, infVal);

                if (verMode != 0U) {
                    float lim = (verMode == 1U) ? metaHiF[row] : metaLoF[row];
                    set_vector_mask(0ULL, ROW_MASK_BITS);
                    vconv_s162f32(minima, stagedArg + row * COLS, 1, 1, 1, 8, 4);
                    vector_dup(minima + 64U, lim, 1, 1, 1, 8, 0);
                    pipe_barrier(PIPE_V);
                    if (verMode == 1U) {
                        vcmpv_ge(verMask + verCnt * 32U, minima, minima + 64U, 1, 1, 1, 1, 8, 8, 8);
                    } else {
                        vcmpv_lt(verMask + verCnt * 32U, minima, minima + 64U, 1, 1, 1, 1, 8, 8, 8);
                    }
                    verRows[verCnt++] = static_cast<uint16_t>(row);
                    pipe_barrier(PIPE_V);
                }
            }
        }
    }

public:
    __aicore__ inline void Run(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR argOut,
                               const SegmentMinCsrTilingData& data) {
        const uint32_t edges = static_cast<uint32_t>(data.edges);
        const uint32_t rows = static_cast<uint32_t>(data.rows);
        const uint32_t M_GRP = data.summaryRows;
        const uint32_t M_PAD = M_GRP * BLKS_PER_GRP;
        const uint32_t F_PAD = M_GRP * FINES_PER_GRP;
        const uint32_t core = GetBlockIdx(), cores = GetBlockNum();

        const auto* xGm   = reinterpret_cast<const __gm__ float*>(src);
        auto* yGm         = reinterpret_cast<__gm__ float*>(out);
        const auto* ptrGm = reinterpret_cast<const __gm__ int64_t*>(indptr);
        auto* argGm       = reinterpret_cast<__gm__ int64_t*>(argOut);

        const uint32_t tblVBytes  = MidAlign256(M_PAD * ROW_BYTES);
        const uint32_t tblIBytes  = MidAlign256(M_PAD * IDX_BYTES);
        const uint32_t fineVBytes = ZERO_FINE ? 0U : MidAlign256(F_PAD * ROW_BYTES);
        const uint32_t fineIBytes = ZERO_FINE ? 0U : MidAlign256(F_PAD * IDX_BYTES);
        const uint32_t grpVBytes  = MidAlign256(M_GRP * ROW_BYTES);
        const uint32_t grpIBytes  = MidAlign256(M_GRP * IDX_BYTES);
        auto* aByte = reinterpret_cast<__gm__ uint8_t*>(argOut);
        uint32_t gmOff = 0U;
        auto* gmSufV  = reinterpret_cast<__gm__ float*>(aByte + gmOff);   gmOff += tblVBytes;
        auto* gmSufI  = reinterpret_cast<__gm__ int16_t*>(aByte + gmOff); gmOff += tblIBytes;
        auto* gmPreV  = reinterpret_cast<__gm__ float*>(aByte + gmOff);   gmOff += tblVBytes;
        auto* gmPreI  = reinterpret_cast<__gm__ int16_t*>(aByte + gmOff); gmOff += tblIBytes;
        auto* gmFineV = reinterpret_cast<__gm__ float*>(aByte + gmOff);   gmOff += fineVBytes;
        auto* gmFineI = reinterpret_cast<__gm__ int16_t*>(aByte + gmOff); gmOff += fineIBytes;
        auto* gmGrpV  = reinterpret_cast<__gm__ float*>(aByte + gmOff);   gmOff += grpVBytes;
        auto* gmGrpI  = reinterpret_cast<__gm__ int16_t*>(aByte + gmOff); gmOff += grpIBytes;
        const uint32_t protectedArgRows = (gmOff + COLS * 8U - 1U) / (COLS * 8U);

        const uint32_t first = (rows * core) / cores;
        const uint32_t last  = (rows * (core + 1U)) / cores;
        const uint32_t myRows = last - first;
        const uint32_t rowCap = myRows ? myRows : 1U;
        const uint32_t rowCap8 = (rowCap + 7U) & ~7U;
        const uint32_t rowPad64 = (rowCap + 63U) & ~63U;

        const uint32_t gFirst = ZERO_FINE ? ((M_GRP * core) / cores) : core;
        const uint32_t gLast  = ZERO_FINE ? ((M_GRP * (core + 1U)) / cores) : M_GRP;

        const uint32_t ptrBytes = MidAlign256((myRows + 8U) * 8U);
        const uint32_t p1Off = FIXED_BASE + ptrBytes;
        const uint32_t phase1Ub = p1Off + P1_BYTES;

        const uint32_t listBytes = MidAlign256((rowPad64 + 32U) * 4U);
        const uint32_t stagedValBytes = MidAlign256(rowCap8 * ROW_BYTES);
        const uint32_t stagedArgBytes = MidAlign256(rowCap8 * IDX_BYTES);
        const uint32_t baseOff = p1Off + listBytes + stagedValBytes + stagedArgBytes;

        const uint32_t stSentinel = MidSparseEntries(M_GRP);
        const uint32_t upperSlots = stSentinel + 2U;
        const uint32_t upValBytes = MidAlign256(upperSlots * ROW_BYTES);
        const uint32_t upIdxBytes = MidAlign256(upperSlots * IDX_BYTES);
        const uint32_t afterUpOff = baseOff + upValBytes + upIdxBytes;

        constexpr uint32_t tblCount = BOTH_IN_UB ? 2U : 1U;
        const uint32_t p2WorkOff = afterUpOff + tblCount * (tblVBytes + tblIBytes);
        const uint32_t metaBytes = MidAlign256(6U * rowPad64 * 4U + 128U);
        const uint32_t phase2bUb = p2WorkOff + metaBytes + WORK_BYTES;

        constexpr uint32_t resolveBytes = MAX_CAND * COLS * 6U + MIN_BYTES +
                                          (((TPL_ROWS * IDX_BYTES) + 255U) & ~255U) + 1792U;
        const uint32_t resolveOff = p2WorkOff + 2U * rowPad64 * 4U;
        const uint32_t phase2ResolveUb = resolveOff + resolveBytes;
        const uint32_t phase2dUb = baseOff + 2048U + stagedValBytes + MidAlign256(rowCap8 * COLS * 8U);

        uint32_t poolBytes = phase1Ub;
        if (phase2bUb > poolBytes) poolBytes = phase2bUb;
        if (phase2ResolveUb > poolBytes) poolBytes = phase2ResolveUb;
        if (phase2dUb > poolBytes) poolBytes = phase2dUb;

        LocalTensor<uint8_t> ubAnchor(TPosition::VECCALC, 0, poolBytes);
        auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubAnchor.GetPhyAddr());
        auto* tilePtr = reinterpret_cast<__ubuf__ int64_t*>(ub + FIXED_BASE);

        const uint32_t first4 = first & ~3U;
        const uint32_t ptrOff = first - first4;
        const uint32_t needEnd4 = ((last + 1U) + 3U) & ~3U;
        const uint32_t safeEnd4 = (needEnd4 <= rows + 1U) ? needEnd4 : ((rows + 1U) & ~3U);
        if (myRows && safeEnd4 > first4) {
            copy_gm_to_ubuf(tilePtr, const_cast<__gm__ int64_t*>(ptrGm + first4),
                            0, 1, static_cast<uint16_t>((safeEnd4 - first4) >> 2), 0, 0);
        }
        const bool earlyLoad0 = (gFirst < gLast);
        if (earlyLoad0) {
            const uint32_t pos0 = gFirst << GRP_ROW_SHIFT;
            const uint32_t valid0 = (edges - pos0 < GRP_ROWS) ? (edges - pos0) : GRP_ROWS;
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ float*>(ub + p1Off),
                            const_cast<__gm__ float*>(xGm + pos0 * COLS),
                            0, 1, static_cast<uint16_t>((valid0 * COLS) >> 3), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }

        auto* cmpAddr      = reinterpret_cast<__ubuf__ uint32_t*>(ub + 0U);
        auto* mask         = ub + 256U;
        auto* zero256      = reinterpret_cast<__ubuf__ float*>(ub + 1280U);
        auto* emptyBias256 = reinterpret_cast<__ubuf__ int16_t*>(ub + 1536U);
        auto* sent16       = reinterpret_cast<__ubuf__ int16_t*>(ub + 1792U);
        auto* edges256     = reinterpret_cast<__ubuf__ float*>(ub + 2048U);
        auto* scalarBuf    = reinterpret_cast<__ubuf__ int32_t*>(ub + 2304U);
        auto* scalarF      = reinterpret_cast<__ubuf__ float*>(ub + 2432U);

        scalarBuf[0] = static_cast<int32_t>(edges);
        scalarBuf[1] = static_cast<int32_t>(M_GRP + 1U);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

        cmpMaskAddrPtr = cmpAddr;
        const int16_t emptyBias = static_cast<int16_t>(static_cast<int32_t>(edges) - 32768);
        set_mask_norm();
        set_vector_mask(0ULL, 0xFFULL);
        vector_dup(cmpAddr, UbOff(mask), 1, 1, 1, 8, 0);
        vconv_s322f32(scalarF, scalarBuf, 1, 1, 1, 8, 8);
        Mask64();
        vector_dup(zero256, 0.0f, 1, 1, 1, 8, 0);
        Mask128();
        vector_dup(emptyBias256, emptyBias, 1, 1, 1, 8, 0);
        vector_dup(sent16, int16_t{32767}, 1, 1, 1, 8, 0);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        float edgesF = scalarF[0];
        float mGrpP1F = scalarF[1];
        Mask64();
        vector_dup(edges256, edgesF, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);

        PublishGroups(xGm, gmFineV, gmFineI, gmPreV, gmPreI, gmSufV, gmSufI, gmGrpV, gmGrpI,
                      edges, M_GRP, gFirst, gLast, ub + p1Off, mask, sent16, earlyLoad0);

        uint32_t off = p1Off;
        auto* fixRows    = reinterpret_cast<__ubuf__ uint32_t*>(ub + off); off += listBytes;
        auto* stagedVal  = reinterpret_cast<__ubuf__ float*>(ub + off);    off += stagedValBytes;
        auto* stagedArg  = reinterpret_cast<__ubuf__ int16_t*>(ub + off);  off += stagedArgBytes;
        auto* upperStVal = reinterpret_cast<__ubuf__ float*>(ub + off);    off += upValBytes;
        auto* upperStIdx = reinterpret_cast<__ubuf__ int16_t*>(ub + off);  off += upIdxBytes;

        auto* ubSufV = reinterpret_cast<__ubuf__ float*>(ub + off);   off += tblVBytes;
        auto* ubSufI = reinterpret_cast<__ubuf__ int16_t*>(ub + off); off += tblIBytes;
        auto* ubPreV = BOTH_IN_UB ? reinterpret_cast<__ubuf__ float*>(ub + off) : ubSufV;
        auto* ubPreI = BOTH_IN_UB ? reinterpret_cast<__ubuf__ int16_t*>(ub + off + tblVBytes) : ubSufI;

        const uint32_t mStride = rowPad64 * 4U;
        uint32_t mo = p2WorkOff;
        auto* metaLoF = reinterpret_cast<__ubuf__ float*>(ub + mo);   mo += mStride;
        auto* metaHiF = reinterpret_cast<__ubuf__ float*>(ub + mo);   mo += mStride;
        auto* metaBL  = reinterpret_cast<__ubuf__ int32_t*>(ub + mo); mo += mStride;
        auto* metaBR  = reinterpret_cast<__ubuf__ int32_t*>(ub + mo); mo += mStride;
        auto* metaSt0 = reinterpret_cast<__ubuf__ int32_t*>(ub + mo); mo += mStride;
        auto* metaSt1 = reinterpret_cast<__ubuf__ int32_t*>(ub + mo); mo += mStride;
        auto* metaCrossMask = ub + mo; mo += 64U;
        auto* metaSameMask  = ub + mo;
        auto* workBuf = ub + p2WorkOff + metaBytes;

        const uint8_t vReps = static_cast<uint8_t>(rowPad64 >> 6);
        auto* seq      = reinterpret_cast<__ubuf__ int32_t*>(workBuf + 0U * mStride);
        auto* vBeg     = reinterpret_cast<__ubuf__ int32_t*>(workBuf + 1U * mStride);
        auto* vEnd     = reinterpret_cast<__ubuf__ int32_t*>(workBuf + 2U * mStride);
        auto* vEndM1   = reinterpret_cast<__ubuf__ int32_t*>(workBuf + 3U * mStride);
        auto* vGL      = reinterpret_cast<__ubuf__ int32_t*>(workBuf + 4U * mStride);
        auto* vGR      = reinterpret_cast<__ubuf__ int32_t*>(workBuf + 5U * mStride);
        auto* vGL1     = reinterpret_cast<__ubuf__ int32_t*>(workBuf + 6U * mStride);
        auto* vGap     = reinterpret_cast<__ubuf__ int32_t*>(workBuf + 7U * mStride);
        auto* vHasGap  = reinterpret_cast<__ubuf__ int32_t*>(workBuf + 8U * mStride);
        auto* vLv      = reinterpret_cast<__ubuf__ int32_t*>(workBuf + 9U * mStride);
        auto* vW       = reinterpret_cast<__ubuf__ int32_t*>(workBuf + 10U * mStride);
        auto* vBase    = reinterpret_cast<__ubuf__ int32_t*>(workBuf + 11U * mStride);
        auto* vWorkF   = reinterpret_cast<__ubuf__ float*>(workBuf + 12U * mStride);
        auto* vTmpM    = workBuf + 13U * mStride;
        auto* zeroIV   = reinterpret_cast<__ubuf__ int32_t*>(vTmpM + 256U);
        auto* oneIV    = zeroIV + 64U;
        auto* maxBlkIV = oneIV + 64U;
        auto* maxGrpIV = maxBlkIV + 64U;

        uint32_t sameCnt = 0U;
        if (myRows) {
            if (safeEnd4 > first4) {
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            }
            if (safeEnd4 <= last) {
                for (uint32_t i = safeEnd4; i <= last; ++i) tilePtr[i - first4] = ptrGm[i];
            }
            for (int32_t i = 0; i < 8; ++i) seq[i] = i;
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

            set_vector_mask(0ULL, 0xFFULL);
            vadds(seq + 8U,  seq, int32_t{8},  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFULL);
            vadds(seq + 16U, seq, int32_t{16}, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vadds(seq + 32U, seq, int32_t{32}, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            Mask64();
            for (uint32_t st = 64U; st < rowPad64; st <<= 1) {
                const uint32_t cnt = (rowPad64 - st < st) ? (rowPad64 - st) : st;
                vadds(seq + st, seq, static_cast<int32_t>(st), static_cast<uint8_t>(cnt >> 6), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
            vector_dup(zeroIV,   int32_t{0}, 1, 1, 1, 8, 0);
            vector_dup(oneIV,    int32_t{1}, 1, 1, 1, 8, 0);
            vector_dup(maxBlkIV, static_cast<int32_t>(M_PAD - 1U), 1, 1, 1, 8, 0);
            vector_dup(maxGrpIV, static_cast<int32_t>(M_GRP - 1U), 1, 1, 1, 8, 0);
            if (myRows < rowPad64) {
                vector_dup(vBeg + (rowPad64 - 64U), int32_t{0}, 1, 1, 1, 8, 0);
                vector_dup(vEnd + (rowPad64 - 64U), int32_t{0}, 1, 1, 1, 8, 0);
            }
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(vBase),
                 reinterpret_cast<__ubuf__ uint32_t*>(seq), 3U, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            const uint32_t pAddr = UbOff(tilePtr) + ptrOff * 8U;
            const uint32_t fullR = myRows >> 6;
            const uint32_t tailR = myRows & 63U;
            if (fullR) {
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(vBeg),
                        reinterpret_cast<__ubuf__ uint32_t*>(vBase), pAddr,      8U, static_cast<uint8_t>(fullR));
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(vEnd),
                        reinterpret_cast<__ubuf__ uint32_t*>(vBase), pAddr + 8U, 8U, static_cast<uint8_t>(fullR));
            }
            if (tailR) {
                set_vector_mask(0ULL, (uint64_t{1} << tailR) - 1ULL);
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(vBeg + (fullR << 6)),
                        reinterpret_cast<__ubuf__ uint32_t*>(vBase + (fullR << 6)), pAddr,      8U, 1U);
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(vEnd + (fullR << 6)),
                        reinterpret_cast<__ubuf__ uint32_t*>(vBase + (fullR << 6)), pAddr + 8U, 8U, 1U);
                Mask64();
            }
            pipe_barrier(PIPE_V);

            vadds(vGL, vBeg, int32_t{-32768}, vReps, 1, 1, 8, 8);
            vadds(vGR, vEnd, int32_t{-32768}, vReps, 1, 1, 8, 8);
            vadds(vEndM1, vEnd, int32_t{-1}, vReps, 1, 1, 8, 8);
            vshr(reinterpret_cast<__ubuf__ uint32_t*>(vWorkF),
                 reinterpret_cast<__ubuf__ uint32_t*>(vBeg), B_SHIFT, vReps, 1, 1, 8, 8, false);
            pipe_barrier(PIPE_V);

            vconv_s322f32(metaLoF, vGL, vReps, 1, 1, 8, 8);
            vconv_s322f32(metaHiF, vGR, vReps, 1, 1, 8, 8);
            vmax(vEndM1, vEndM1, zeroIV, vReps, 1, 1, 1, 8, 8, 0);
            vmin(metaBL, reinterpret_cast<__ubuf__ int32_t*>(vWorkF), maxBlkIV, vReps, 1, 1, 1, 8, 8, 0);
            vshr(reinterpret_cast<__ubuf__ uint32_t*>(vGL),
                 reinterpret_cast<__ubuf__ uint32_t*>(vBeg), GRP_ROW_SHIFT, vReps, 1, 1, 8, 8, false);
            pipe_barrier(PIPE_V);

            vshr(reinterpret_cast<__ubuf__ uint32_t*>(vWorkF),
                 reinterpret_cast<__ubuf__ uint32_t*>(vEndM1), B_SHIFT, vReps, 1, 1, 8, 8, false);
            vshr(reinterpret_cast<__ubuf__ uint32_t*>(vGR),
                 reinterpret_cast<__ubuf__ uint32_t*>(vEndM1), GRP_ROW_SHIFT, vReps, 1, 1, 8, 8, false);
            vmin(vGL, vGL, maxGrpIV, vReps, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);

            vmin(metaBR, reinterpret_cast<__ubuf__ int32_t*>(vWorkF), maxBlkIV, vReps, 1, 1, 1, 8, 8, 0);
            vmin(vGR, vGR, maxGrpIV, vReps, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);

            auto* vGLf = reinterpret_cast<__ubuf__ float*>(vBeg);
            auto* vGRf = reinterpret_cast<__ubuf__ float*>(vEnd);
            vconv_s322f32(vGLf, vGL, vReps, 1, 1, 8, 8);
            vconv_s322f32(vGRf, vGR, vReps, 1, 1, 8, 8);
            vadds(vGL1, vGL, int32_t{1}, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            vcmpv_lt(vTmpM,        metaLoF, metaHiF, vReps, 1, 1, 1, 8, 8, 8);
            vcmpv_lt(vTmpM + 64U,  vGLf,    vGRf,    vReps, 1, 1, 1, 8, 8, 8);
            vcmpv_eq(vTmpM + 128U, vGLf,    vGRf,    vReps, 1, 1, 1, 8, 8, 8);
            vmin(vGL1, vGL1, vGR, vReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            set_vector_mask(0ULL, 0xFFFFULL);
            vand(reinterpret_cast<__ubuf__ int16_t*>(metaCrossMask),
                 reinterpret_cast<__ubuf__ int16_t*>(vTmpM),
                 reinterpret_cast<__ubuf__ int16_t*>(vTmpM + 64U), 1, 1, 1, 1, 8, 8, 8);
            vand(reinterpret_cast<__ubuf__ int16_t*>(metaSameMask),
                 reinterpret_cast<__ubuf__ int16_t*>(vTmpM),
                 reinterpret_cast<__ubuf__ int16_t*>(vTmpM + 128U), 1, 1, 1, 1, 8, 8, 8);
            Mask64();
            vsub(vGap, vGR, vGL1, vReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vmin(vHasGap, vGap, oneIV, vReps, 1, 1, 1, 8, 8, 0);
            vmax(vGap,    vGap, oneIV, vReps, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);

            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(myRows));
            vreducev2(fixRows, reinterpret_cast<__ubuf__ uint32_t*>(seq),
                      reinterpret_cast<__ubuf__ uint32_t*>(metaSameMask), 1, 1, 0, 8, 0);
            sameCnt = static_cast<uint32_t>(get_rsvd_cnt());
            set_mask_norm();
            Mask64();
            pipe_barrier(PIPE_V);
        }

        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag_dev(14);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);

        copy_gm_to_ubuf(upperStVal, const_cast<__gm__ float*>(gmGrpV),   0, 1, static_cast<uint16_t>((M_GRP * COLS) >> 3), 0, 0);
        copy_gm_to_ubuf(upperStIdx, const_cast<__gm__ int16_t*>(gmGrpI), 0, 1, static_cast<uint16_t>((M_GRP * COLS) >> 4), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (myRows) {
            copy_gm_to_ubuf(ubSufV, const_cast<__gm__ float*>(gmSufV),   0, 1, static_cast<uint16_t>((M_PAD * COLS) >> 3), 0, 0);
            copy_gm_to_ubuf(ubSufI, const_cast<__gm__ int16_t*>(gmSufI), 0, 1, static_cast<uint16_t>((M_PAD * COLS) >> 4), 0, 0);
            if constexpr (BOTH_IN_UB) {
                copy_gm_to_ubuf(ubPreV, const_cast<__gm__ float*>(gmPreV),   0, 1, static_cast<uint16_t>((M_PAD * COLS) >> 3), 0, 0);
                copy_gm_to_ubuf(ubPreI, const_cast<__gm__ int16_t*>(gmPreI), 0, 1, static_cast<uint16_t>((M_PAD * COLS) >> 4), 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        if constexpr (ZERO_FINE && BOTH_IN_UB) {
            pipe_barrier(PIPE_MTE2);
            ffts_cross_core_sync(PIPE_MTE2, 0x0801);
        }

        if (myRows) {
            const int32_t sentI32 = static_cast<int32_t>(stSentinel);
            Mask64();
            vconv_s322f32(vWorkF, vGap, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vshr(reinterpret_cast<__ubuf__ uint32_t*>(vLv),
                 reinterpret_cast<__ubuf__ uint32_t*>(vWorkF), 23U, vReps, 1, 1, 8, 8, false);
            pipe_barrier(PIPE_V);
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(vWorkF),
                 reinterpret_cast<__ubuf__ uint32_t*>(vLv), 23U, vReps, 1, 1, 8, 8);
            vadds(vLv, vLv, int32_t{-127}, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vconv_f322s32f(vW, vWorkF, vReps, 1, 1, 8, 8);
            vconv_s322f32(vWorkF, vLv, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmuls(vWorkF, vWorkF, mGrpP1F, vReps, 1, 1, 8, 8);
            vsub(vHasGap, zeroIV, vHasGap, vReps, 1, 1, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            vconv_f322s32f(vBase, vWorkF, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vsub(vBase, vBase, vW, vReps, 1, 1, 1, 8, 8, 8);
            vsub(vGR,   vGR,   vW, vReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(vBase, vBase, int32_t{1}, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(metaSt0, vBase, vGL1, vReps, 1, 1, 1, 8, 8, 8);
            vadd(metaSt1, vBase, vGR,  vReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(metaSt0, metaSt0, -sentI32, vReps, 1, 1, 8, 8);
            vadds(metaSt1, metaSt1, -sentI32, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            Mask128();
            vand(reinterpret_cast<__ubuf__ int16_t*>(metaSt0), reinterpret_cast<__ubuf__ int16_t*>(metaSt0),
                 reinterpret_cast<__ubuf__ int16_t*>(vHasGap), vReps, 1, 1, 1, 8, 8, 8);
            vand(reinterpret_cast<__ubuf__ int16_t*>(metaSt1), reinterpret_cast<__ubuf__ int16_t*>(metaSt1),
                 reinterpret_cast<__ubuf__ int16_t*>(vHasGap), vReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            Mask64();
            vadds(metaSt0, metaSt0, sentI32, vReps, 1, 1, 8, 8);
            vadds(metaSt1, metaSt1, sentI32, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_cmpmask(cmpMaskAddrPtr);
        pipe_barrier(PIPE_V);

        auto* tmpVal = reinterpret_cast<__ubuf__ float*>(workBuf + 0U);
        auto* tmpIdx = reinterpret_cast<__ubuf__ int16_t*>(workBuf + 8192U);
        uint32_t prev = 0U, next = M_GRP;
        #pragma unroll(1)
        for (uint32_t w = 2U; w <= M_GRP; w <<= 1) {
            const uint32_t cnt = M_GRP - w + 1U;
            const uint32_t half = w >> 1;
            const uint8_t fReps = static_cast<uint8_t>((cnt * COLS + 63U) >> 6);
            const uint8_t hReps = static_cast<uint8_t>((fReps + 1U) >> 1);
            BareFlatMerge(tmpVal, tmpIdx,
                          upperStVal + prev * COLS, upperStIdx + prev * COLS,
                          upperStVal + (prev + half) * COLS, upperStIdx + (prev + half) * COLS,
                          mask, fReps, hReps);
            copy_ubuf_to_ubuf(upperStVal + next * COLS, tmpVal, 0, 1, static_cast<uint16_t>((cnt * COLS) >> 3), 0, 0);
            copy_ubuf_to_ubuf(upperStIdx + next * COLS, tmpIdx, 0, 1, static_cast<uint16_t>((cnt * COLS) >> 4), 0, 0);
            pipe_barrier(PIPE_V);
            prev = next;
            next += cnt;
        }
        union { uint32_t bits; float value; } inf;
        inf.bits = 0x7f800000U;
        set_vector_mask(0ULL, ROW_MASK_BITS);
        vector_dup(upperStVal + stSentinel * COLS, inf.value, 1, 1, 1, 8, 0);
        vector_dup(upperStIdx + stSentinel * COLS, int16_t{32767}, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);

        if (myRows) {
            auto* candV = reinterpret_cast<__ubuf__ float*>(workBuf + 0U);
            auto* loVec = candV;
            auto* hiVec = reinterpret_cast<__ubuf__ float*>(workBuf + 4096U);
            auto* idxF  = reinterpret_cast<__ubuf__ float*>(workBuf + 8192U);
            auto* candI = reinterpret_cast<__ubuf__ int16_t*>(workBuf + 12288U);
            auto* addrV = reinterpret_cast<__ubuf__ uint32_t*>(workBuf + 14336U);
            auto* addrI = reinterpret_cast<__ubuf__ uint32_t*>(workBuf + 14592U);
            auto* batchMissL = workBuf + 14848U;
            auto* batchMissR = workBuf + 15616U;

            const uint32_t upVOff  = UbOff(upperStVal), upIOff  = UbOff(upperStIdx);
            const uint32_t sufVOff = UbOff(ubSufV),     sufIOff = UbOff(ubSufI);
            const uint32_t preVOff = UbOff(ubPreV),     preIOff = UbOff(ubPreI);

            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

            if constexpr (BOTH_IN_UB) {
                #pragma unroll(1)
                for (uint32_t pos = 0U; pos < myRows; pos += 32U) {
                    const uint32_t n = (myRows - pos < 32U) ? (myRows - pos) : 32U;
                    const uint32_t reps8 = (n + 7U) >> 3;
                    const uint8_t r8 = static_cast<uint8_t>(reps8);
                    const uint32_t elems = reps8 * 8U * COLS;
                    const uint8_t fReps = static_cast<uint8_t>(elems >> 6);
                    const uint8_t hReps = static_cast<uint8_t>(elems >> 7);
                    auto* curV = stagedVal + pos * COLS;
                    auto* curI = stagedArg + pos * COLS;

                    BareGatherRows(curV,  curI,  sufVOff, sufIOff, metaBL  + pos, addrV, addrI, r8);
                    BareGatherRows(candV, candI, upVOff,  upIOff,  metaSt0 + pos, addrV, addrI, r8);
                    BareFlatMerge(curV, curI, curV, curI, candV, candI, mask, fReps, hReps);
                    BareGatherRows(candV, candI, upVOff,  upIOff,  metaSt1 + pos, addrV, addrI, r8);
                    BareFlatMerge(curV, curI, curV, curI, candV, candI, mask, fReps, hReps);
                    BareGatherRows(candV, candI, preVOff, preIOff, metaBR  + pos, addrV, addrI, r8);
                    BareFlatMerge(curV, curI, curV, curI, candV, candI, mask, fReps, hReps);

                    BareBroadcastRows(loVec, metaLoF + pos, r8);
                    BareBroadcastRows(hiVec, metaHiF + pos, r8);
                    vconv_s162f32(idxF, curI, fReps, 1, 1, 8, 4);
                    pipe_barrier(PIPE_V);

                    const uint32_t mOff = (pos * COLS) >> 3;
                    vcmpv_lt(mask,              loVec, hiVec, fReps, 1, 1, 1, 8, 8, 8);
                    vcmpv_lt(batchMissL + mOff, idxF,  loVec, fReps, 1, 1, 1, 8, 8, 8);
                    vcmpv_ge(batchMissR + mOff, idxF,  hiVec, fReps, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);

                    vsel(curV, curV, zero256, fReps, 1, 1, 1, 8, 8, 0, uint8_t{2});
                    Mask128();
                    vsel(reinterpret_cast<__ubuf__ half*>(curI), reinterpret_cast<__ubuf__ half*>(curI),
                         reinterpret_cast<__ubuf__ half*>(emptyBias256), hReps, 1, 1, 1, 8, 8, 0, uint8_t{2});
                    pipe_barrier(PIPE_V);
                }
            } else {
                for (uint32_t pos = 0U; pos < myRows; pos += 32U) {
                    const uint32_t n = (myRows - pos < 32U) ? (myRows - pos) : 32U;
                    const uint8_t r8 = static_cast<uint8_t>((n + 7U) >> 3);
                    BareGatherRows(stagedVal + pos * COLS, stagedArg + pos * COLS,
                                   sufVOff, sufIOff, metaBL + pos, addrV, addrI, r8);
                }
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                copy_gm_to_ubuf(ubPreV, const_cast<__gm__ float*>(gmPreV),   0, 1, static_cast<uint16_t>((M_PAD * COLS) >> 3), 0, 0);
                copy_gm_to_ubuf(ubPreI, const_cast<__gm__ int16_t*>(gmPreI), 0, 1, static_cast<uint16_t>((M_PAD * COLS) >> 4), 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

                for (uint32_t pos = 0U; pos < myRows; pos += 32U) {
                    const uint32_t n = (myRows - pos < 32U) ? (myRows - pos) : 32U;
                    const uint32_t reps8 = (n + 7U) >> 3;
                    const uint8_t r8 = static_cast<uint8_t>(reps8);
                    const uint32_t elems = reps8 * 8U * COLS;
                    const uint8_t fReps = static_cast<uint8_t>(elems >> 6);
                    const uint8_t hReps = static_cast<uint8_t>(elems >> 7);
                    auto* curV = stagedVal + pos * COLS;
                    auto* curI = stagedArg + pos * COLS;

                    BareGatherRows(candV, candI, upVOff, upIOff, metaSt0 + pos, addrV, addrI, r8);
                    BareFlatMerge(curV, curI, curV, curI, candV, candI, mask, fReps, hReps);
                    BareGatherRows(candV, candI, upVOff, upIOff, metaSt1 + pos, addrV, addrI, r8);
                    BareFlatMerge(curV, curI, curV, curI, candV, candI, mask, fReps, hReps);
                }

                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                for (uint32_t pos = 0U; pos < myRows; pos += 32U) {
                    const uint32_t n = (myRows - pos < 32U) ? (myRows - pos) : 32U;
                    const uint32_t reps8 = (n + 7U) >> 3;
                    const uint8_t r8 = static_cast<uint8_t>(reps8);
                    const uint32_t elems = reps8 * 8U * COLS;
                    const uint8_t fReps = static_cast<uint8_t>(elems >> 6);
                    const uint8_t hReps = static_cast<uint8_t>(elems >> 7);
                    auto* curV = stagedVal + pos * COLS;
                    auto* curI = stagedArg + pos * COLS;

                    BareGatherRows(candV, candI, preVOff, preIOff, metaBR + pos, addrV, addrI, r8);
                    BareFlatMerge(curV, curI, curV, curI, candV, candI, mask, fReps, hReps);

                    BareBroadcastRows(loVec, metaLoF + pos, r8);
                    BareBroadcastRows(hiVec, metaHiF + pos, r8);
                    vconv_s162f32(idxF, curI, fReps, 1, 1, 8, 4);
                    pipe_barrier(PIPE_V);

                    const uint32_t mOff = (pos * COLS) >> 3;
                    vcmpv_lt(mask,              loVec, hiVec, fReps, 1, 1, 1, 8, 8, 8);
                    vcmpv_lt(batchMissL + mOff, idxF,  loVec, fReps, 1, 1, 1, 8, 8, 8);
                    vcmpv_ge(batchMissR + mOff, idxF,  hiVec, fReps, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);

                    vsel(curV, curV, zero256, fReps, 1, 1, 1, 8, 8, 0, uint8_t{2});
                    Mask128();
                    vsel(reinterpret_cast<__ubuf__ half*>(curI), reinterpret_cast<__ubuf__ half*>(curI),
                         reinterpret_cast<__ubuf__ half*>(emptyBias256), hReps, 1, 1, 1, 8, 8, 0, uint8_t{2});
                    pipe_barrier(PIPE_V);
                }
            }

            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            const auto* ptrAddr = tilePtr + ptrOff;
            const auto* crossM64 = reinterpret_cast<const __ubuf__ uint64_t*>(metaCrossMask);
            uint32_t fixCnt = sameCnt;
            const uint32_t chunks64 = (myRows + 63U) >> 6;
            if constexpr (COLS == 16U) {
                const auto* mL16 = reinterpret_cast<const __ubuf__ uint16_t*>(batchMissL);
                const auto* mR16 = reinterpret_cast<const __ubuf__ uint16_t*>(batchMissR);
                for (uint32_t chk = 0U; chk < chunks64; ++chk) {
                    uint64_t cb = crossM64[chk];
                    while (cb) {
                        const uint32_t bit = static_cast<uint32_t>(GetSFFValue<1>(cb));
                        const uint32_t r = (chk << 6) + bit;
                        const uint32_t ml = mL16[r], mr = mR16[r];
                        if (ml | mr) fixRows[fixCnt++] = r | (ml ? FLAG_L : 0U) | (mr ? FLAG_R : 0U);
                        cb &= cb - 1ULL;
                    }
                }
            } else {
                const auto* mL32 = reinterpret_cast<const __ubuf__ uint32_t*>(batchMissL);
                const auto* mR32 = reinterpret_cast<const __ubuf__ uint32_t*>(batchMissR);
                for (uint32_t chk = 0U; chk < chunks64; ++chk) {
                    uint64_t cb = crossM64[chk];
                    while (cb) {
                        const uint32_t bit = static_cast<uint32_t>(GetSFFValue<1>(cb));
                        const uint32_t r = (chk << 6) + bit;
                        const uint32_t ml = mL32[r], mr = mR32[r];
                        if (ml | mr) fixRows[fixCnt++] = r | (ml ? FLAG_L : 0U) | (mr ? FLAG_R : 0U);
                        cb &= cb - 1ULL;
                    }
                }
            }

            if (fixCnt) {
                uint32_t curCnt = fixCnt;
                uint32_t curSame = sameCnt;
                #pragma unroll(1)
                for (uint32_t pass = 0U; pass < 2U; ++pass) {
                    uint32_t verCnt = 0U;
                    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                    ResolvePass(fixRows, curCnt, curSame, pass == 0U, xGm, gmFineV, gmFineI, gmSufV, gmSufI,
                                ptrAddr, M_GRP, metaLoF, metaHiF, upperStVal, upperStIdx,
                                ubSufV, ubSufI, ubPreV, ubPreI, ub + resolveOff, mask, sent16,
                                stagedVal, stagedArg, inf.value, verCnt);
                    if (pass != 0U || verCnt == 0U) break;
                    constexpr uint32_t rawTplBytes = ((TPL_ROWS * IDX_BYTES) + 255U) & ~255U;
                    constexpr uint32_t verOff = MAX_CAND * COLS * 6U + MIN_BYTES + rawTplBytes;
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    const auto* vmBase = ub + resolveOff + verOff;
                    const auto* verRows = reinterpret_cast<const __ubuf__ uint16_t*>(vmBase + MAX_VER * 32U);
                    curCnt = 0U;
                    curSame = 0U;
                    for (uint32_t s = 0U; s < verCnt; ++s) {
                        uint32_t hit = 0U;
                        if constexpr (COLS == 16U) {
                            hit = *reinterpret_cast<const __ubuf__ uint16_t*>(vmBase + s * 32U);
                        } else {
                            hit = *reinterpret_cast<const __ubuf__ uint32_t*>(vmBase + s * 32U);
                        }
                        if (hit) fixRows[curCnt++] = static_cast<uint32_t>(verRows[s]);
                    }
                    if (curCnt == 0U) break;
                }
            }
        }

        if constexpr (!(ZERO_FINE && BOTH_IN_UB)) {
            pipe_barrier(PIPE_MTE2);
            ffts_cross_core_sync(PIPE_MTE2, 0x0801);
        }

        const uint32_t elements = myRows * COLS;
        const uint32_t outOffset = first * COLS;
        const uint32_t protArgRows = (first < protectedArgRows)
            ? (((last < protectedArgRows) ? last : protectedArgRows) - first) : 0U;
        const uint32_t protArgElems = protArgRows * COLS;
        auto* exp64 = reinterpret_cast<__ubuf__ int64_t*>(ub + baseOff + 2048U + stagedValBytes);

        if (elements) {
            auto* zMask = ub + baseOff;
            auto* sMask = ub + baseOff + 1024U;
            auto* decF  = reinterpret_cast<__ubuf__ float*>(ub + baseOff + 2048U);
            const uint32_t rounded = (elements + 63U) & ~63U;
            const uint8_t zReps = static_cast<uint8_t>(rounded >> 6);

            Mask64();
            vconv_s162f32(decF, stagedArg, zReps, 1, 1, 8, 4);
            Mask128();
            vector_dup(reinterpret_cast<__ubuf__ int16_t*>(zMask), int16_t{0}, 4, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            Mask64();
            vadds(decF, decF, 32768.0f, zReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            vcmpv_eq(zMask, stagedVal, zero256,  zReps, 1, 1, 1, 8, 8, 0);
            vcmpv_lt(sMask, decF,      edges256, zReps, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            auto* zM16 = reinterpret_cast<__ubuf__ int16_t*>(zMask);
            auto* sM16 = reinterpret_cast<__ubuf__ int16_t*>(sMask);
            Mask128();
            vand(zM16, zM16, sM16, 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vor(sM16, zM16, zM16 + 256U, 2, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vor(sM16, sM16, sM16 + 128U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            Mask64();
            vor(sM16, sM16, sM16 + 64U,  1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vor(sM16, sM16, sM16 + 32U,  1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFULL);
            vor(sM16, sM16, sM16 + 16U,  1, 1, 1, 1, 8, 8, 8);
            Mask64();
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);

            auto decT = ubAnchor[baseOff + 2048U].ReinterpretCast<float>();
            auto expT = ubAnchor[baseOff + 2048U + stagedValBytes].ReinterpretCast<int64_t>();
            Cast(expT, decT, RoundMode::CAST_TRUNC, elements);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            const auto* s64 = reinterpret_cast<const __ubuf__ uint64_t*>(sMask);
            if (s64[0] | s64[1] | s64[2] | s64[3]) {
                const auto* m64 = reinterpret_cast<const __ubuf__ uint64_t*>(zMask);
                const uint32_t nWords = rounded >> 6;
                const auto* origPtr = reinterpret_cast<const __gm__ uint32_t*>(src);
                auto* rawV = reinterpret_cast<__ubuf__ uint32_t*>(stagedVal);
                for (uint32_t w = 0U; w < nWords; ++w) {
                    uint64_t hits = m64[w];
                    const uint32_t base = w << 6;
                    if (elements - base < 64U) hits &= (uint64_t{1} << (elements - base)) - 1ULL;
                    while (hits) {
                        const uint32_t at = base + static_cast<uint32_t>(GetSFFValue<1>(hits));
                        const uint32_t winner = static_cast<uint32_t>(static_cast<int32_t>(stagedArg[at]) + 32768);
                        rawV[at] = origPtr[winner * COLS + (at & (COLS - 1U))];
                        hits &= hits - 1ULL;
                    }
                }
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            }
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            copy_ubuf_to_gm(yGm + outOffset, stagedVal, 0, 1, static_cast<uint16_t>(elements >> 3), 0, 0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            if constexpr (!(ZERO_FINE && BOTH_IN_UB)) {
                if (elements > protArgElems) {
                    copy_ubuf_to_gm(argGm + outOffset + protArgElems, exp64 + protArgElems,
                                    0, 1, static_cast<uint16_t>((elements - protArgElems) >> 2), 0, 0);
                }
            }
        }

        wait_flag_dev(8);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        if constexpr (ZERO_FINE && BOTH_IN_UB) {
            if (elements) {
                copy_ubuf_to_gm(argGm + outOffset, exp64, 0, 1, static_cast<uint16_t>(elements >> 2), 0, 0);
            }
        } else {
            if (protArgElems) {
                copy_ubuf_to_gm(argGm + outOffset, exp64, 0, 1, static_cast<uint16_t>(protArgElems >> 2), 0, 0);
            }
        }
    }
};

class Mid32FusedEdgesKernel : public HybridPureUbKernel<32U, 4U, 2U, 8U, false, false> {};
class Mid16Kernel : public HybridPureUbKernel<16U, 5U, 4U, 9U, true, true> {};

class Mid16Or32MacroKernel : private MidMacroDirectory {

    struct QueryGroup {
        uint32_t longest = 1;
        uint32_t lanes = 0;
        uint32_t destinations[8];
    };

    __aicore__ inline void QueryTiles(uint32_t cols, uint32_t edges, uint32_t first, uint32_t last,
                                    uint32_t protectedLast) {
        const uint32_t group = ROW / cols;
        const auto rowCount = static_cast<uint32_t>(t.rows);
        auto pointers = tilePtrBuf.Get<int64_t>();
        auto tileValues = tileValueBuf.Get<float>();
        auto tileIndices = tileIndexBuf.Get<float>();
        auto outputIndices = argBuf.Get<int64_t>();
        auto staged = stagedArgBuf.Get<float>();
        auto values = valuesBuf.Get<float>();
        auto indices = indicesBuf.Get<float>();
        const float edgeValue = edgeSentinel;
        union { uint32_t bits; float value; } inf;
        inf.bits = 0x7f800000U;
        GlobalTensor<uint32_t> original;
        original.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(const_cast<__gm__ float*>(x.GetPhyAddr())));
        for (uint32_t tile = first; tile < last;) {
            const bool protectedTile = tile < protectedLast;
            const uint32_t limit = protectedTile ? protectedLast : last;
            const uint32_t count = limit - tile < OUTPUT_BATCH ? limit - tile : OUTPUT_BATCH;
            const uint32_t startRow = tile * group;
            const uint32_t valid = rowCount - startRow < count * group ? rowCount - startRow : count * group;
            pointers = tilePtrBuf.Get<int64_t>()[(tile - first) * group];
            auto tileIndex = protectedTile ? staged[(tile - first) * ROW] : tileIndices;
            uint32_t begin = static_cast<uint32_t>(pointers.GetValue(0));
            Duplicate(tileValues, 0.0f, count * ROW);
            Duplicate(tileIndex, edgeValue, count * ROW);
            PipeBarrier<PIPE_V>();
            for (uint32_t offset = 0; offset < valid;) {
                QueryGroup batches[2];
                Duplicate(values, inf.value, 2 * CAP);
                Duplicate(indices, edgeValue, 2 * CAP);
                Sync<HardEvent::V_MTE2>();
                for (uint32_t slot = 0; slot < 2 && offset < valid; ++slot) {
                    auto& batch = batches[slot];
                    for (; batch.lanes < group && offset < valid; ++offset) {
                        const uint32_t next = static_cast<uint32_t>(pointers.GetValue(offset + 1));
                        if (begin < next) {
                            const uint32_t local = slot * CAP + batch.lanes * cols;
                            LoadFragments sink{*this, values[local], indices[local], cols};
                            EnumerateSparse(begin, next, sink);
                            if (sink.count > batch.longest) batch.longest = sink.count;
                            batch.destinations[batch.lanes++] = offset * cols;
                        }
                        begin = next;
                    }
                }
                Sync<HardEvent::MTE2_V>();
                PipeBarrier<PIPE_V>();
                for (uint32_t slot = 0; slot < 2; ++slot) {
                    auto& batch = batches[slot];
                    if (batch.lanes == 0) continue;
                    auto batchValues = values[slot * CAP];
                    auto batchIndices = indices[slot * CAP];
                    const uint32_t power = batch.longest == 1 ? 1 : 2U << FloorLog(batch.longest - 1);
                    ReduceCandidates(batchValues, batchIndices, power);
                    for (uint32_t lane = 0; lane < batch.lanes; ++lane) {
                        DataCopy(tileValues[batch.destinations[lane]], batchValues[lane * cols], cols);
                        DataCopy(tileIndex[batch.destinations[lane]], batchIndices[lane * cols], cols);
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
            const uint32_t elements = valid * cols;
            auto zeroMask = mask0Buf.Get<uint8_t>();
            auto scratchMask = minimaBuf.Get<uint8_t>();
            if (cols == 8) RepairZeroChunk<8>(tileValues, tileIndex, elements, original, zeroMask, scratchMask, edges);
            else if (cols == 16) RepairZeroChunk<16>(tileValues, tileIndex, elements, original, zeroMask, scratchMask, edges);
            else RepairZeroChunk<32>(tileValues, tileIndex, elements, original, zeroMask, scratchMask, edges);
            if (!protectedTile) Cast(outputIndices, tileIndex, RoundMode::CAST_TRUNC, count * ROW);
            Sync<HardEvent::V_MTE3>();
            DataCopy(y[startRow * cols], tileValues, valid * cols);
            if (!protectedTile) DataCopy(arg[startRow * cols], outputIndices, valid * cols);
            Sync<HardEvent::MTE3_V>();
            tile += count;
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        for (uint32_t tile = first; tile < protectedLast; tile += OUTPUT_BATCH) {
            const uint32_t count = protectedLast - tile < OUTPUT_BATCH ? protectedLast - tile : OUTPUT_BATCH;
            Cast(outputIndices, staged[(tile - first) * ROW], RoundMode::CAST_TRUNC, count * ROW);
            Sync<HardEvent::V_MTE3>();
            DataCopy(arg[tile * ROW], outputIndices, count * ROW);
            Sync<HardEvent::MTE3_V>();
        }
    }

public:
    __aicore__ inline void Run(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR argOut,
                              const SegmentMinCsrTilingData& data) {
        t = data;
        const uint32_t cols = static_cast<uint32_t>(t.cols);
        const uint32_t edges = static_cast<uint32_t>(t.edges);
        const uint32_t microRows = edges >> SHIFT;
        const uint32_t macroRows = microRows >> SHIFT;
        microRowsCached = microRows;
        edgeSentinel = static_cast<float>(static_cast<int32_t>(edges));
        x.SetGlobalBuffer((__gm__ float*)src);
        y.SetGlobalBuffer((__gm__ float*)out);
        ptr.SetGlobalBuffer((__gm__ int64_t*)indptr);
        arg.SetGlobalBuffer((__gm__ int64_t*)argOut);
        auto summary = reinterpret_cast<__gm__ float*>(argOut);
        summaryValues.SetGlobalBuffer(summary, t.summaryRows * cols);
        summaryIndices.SetGlobalBuffer(summary + t.summaryRows * cols, t.summaryRows * cols);
        pipe.InitBuffer(valuesBuf, 2 * CAP * sizeof(float));
        pipe.InitBuffer(indicesBuf, 2 * CAP * sizeof(float));
        pipe.InitBuffer(templateBuf, TEMPLATE_CAP * sizeof(float));
        pipe.InitBuffer(bestBuf, 8 * ROW * sizeof(float));
        pipe.InitBuffer(bestIndexBuf, 8 * ROW * sizeof(float));
        pipe.InitBuffer(argBuf, OUTPUT_BATCH * ROW * sizeof(int64_t));
        pipe.InitBuffer(mask0Buf, CAP / 8);
        const uint32_t macro = edges / (FAN * FAN);
        uint32_t entries = 0;
        for (uint32_t width = 1; width <= macro; width *= 2) entries += macro - width + 1;
        pipe.InitBuffer(localMacroValueBuf, entries * cols * 4);
        pipe.InitBuffer(localMacroIndexBuf, entries * cols * 4);
        pipe.InitBuffer(minimaBuf, CAP * sizeof(float) / 2);
        const uint32_t group = ROW / cols;
        uint32_t protectedRows = (t.summaryRows + group - 1) / group * group;
        const uint32_t totalGroups = (t.rows + group - 1) / group;
        const uint32_t first = totalGroups * GetBlockIdx() / GetBlockNum();
        const uint32_t last = totalGroups * (GetBlockIdx() + 1) / GetBlockNum();
        const uint32_t protectedLast = last < protectedRows / group ? last : protectedRows / group;
        const uint32_t staged = (protectedLast > first ? protectedLast - first : 1) * group;
        pipe.InitBuffer(tileValueBuf, OUTPUT_BATCH * ROW * sizeof(float));
        pipe.InitBuffer(tileIndexBuf, OUTPUT_BATCH * ROW * sizeof(float));
        const uint32_t start = first * group;
        const uint32_t stop = last * group < t.rows ? last * group : static_cast<uint32_t>(t.rows);
        const uint32_t size = stop - start + 1;
        pipe.InitBuffer(tilePtrBuf, (size + 3) / 4 * 32);
        DataCopyPad(tilePtrBuf.Get<int64_t>(), ptr[start], DataCopyExtParams{1, size * 8, 0, 0, 0},
                    DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        pipe.InitBuffer(stagedArgBuf, staged * cols * sizeof(float));
        auto sequence = indicesBuf.Get<int32_t>();
        CreateVecIndex(sequence, 0, TEMPLATE_CAP);
        PipeBarrier<PIPE_V>();
        ShiftRight(sequence, sequence, 6, TEMPLATE_CAP);
        PipeBarrier<PIPE_V>();
        Cast(templateBuf.Get<float>(), sequence, RoundMode::CAST_NONE, TEMPLATE_CAP);
        PipeBarrier<PIPE_V>();
        InitCmpMaskPtr();

        PublishTwoLevels(microRows);
        BuildLocalMacroTable(microRows, macroRows);

        QueryTiles(cols, edges, first, last, protectedLast);
    }
};

}  // namespace smcsr
