#pragma once

#include "smcsr_common.h"

namespace smcsr {

template <typename T>
class DirectBlockedMin {
    static constexpr uint32_t C = 128, B = 64, CAP = B * C;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> rawBuf, valueBuf, indexBuf, sequenceBuf, templateBuf;
    TBuf<QuePosition::VECCALC> bestBuf, bestIndexBuf, outBuf, argBuf, mask0Buf, mask1Buf, mask2Buf;
    GlobalTensor<T> x, y;
    GlobalTensor<int64_t> ptr, arg;
    SegmentMinCsrTilingData t;
public:
    __aicore__ inline void Init(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR argOut,
                               const SegmentMinCsrTilingData& data) {
        t = data;
        x.SetGlobalBuffer((__gm__ T*)src);
        ptr.SetGlobalBuffer((__gm__ int64_t*)indptr);
        y.SetGlobalBuffer((__gm__ T*)out);
        arg.SetGlobalBuffer((__gm__ int64_t*)argOut);
        pipe.InitBuffer(rawBuf, CAP * sizeof(T));
        pipe.InitBuffer(valueBuf, CAP * sizeof(float));
        pipe.InitBuffer(indexBuf, CAP * sizeof(float));
        pipe.InitBuffer(sequenceBuf, CAP * sizeof(int32_t));
        pipe.InitBuffer(templateBuf, CAP * sizeof(float));
        pipe.InitBuffer(bestBuf, C * sizeof(float));
        pipe.InitBuffer(bestIndexBuf, C * sizeof(float));
        pipe.InitBuffer(outBuf, C * sizeof(T));
        pipe.InitBuffer(argBuf, C * sizeof(int64_t));
        pipe.InitBuffer(mask0Buf, CAP / 8);
        pipe.InitBuffer(mask1Buf, CAP / 8);
        pipe.InitBuffer(mask2Buf, CAP / 8);
    }
    __aicore__ inline void Process() {
        auto raw = rawBuf.Get<T>();
        auto values = valueBuf.Get<float>();
        auto indices = indexBuf.Get<float>();
        auto seq = sequenceBuf.Get<int32_t>();
        auto rowIndex = templateBuf.Get<float>();
        auto best = bestBuf.Get<float>();
        auto bestIndex = bestIndexBuf.Get<float>();
        auto output = outBuf.Get<T>();
        auto outputArg = argBuf.Get<int64_t>();
        auto m0 = mask0Buf.Get<uint8_t>();
        auto m1 = mask1Buf.Get<uint8_t>();
        auto m2 = mask2Buf.Get<uint8_t>();
        auto w0 = m0.ReinterpretCast<uint16_t>();
        auto w1 = m1.ReinterpretCast<uint16_t>();
        auto w2 = m2.ReinterpretCast<uint16_t>();
        const uint64_t colTiles = (t.cols + C - 1) / C;
        uint32_t oldStride = 0;
        union { uint32_t bits; float value; } positiveInfinity;
        positiveInfinity.bits = 0x7f800000U;
        for (uint64_t job = GetBlockIdx(); job < t.rows * colTiles; job += GetBlockNum()) {
            uint64_t row = job / colTiles;
            uint64_t col = (job % colTiles) * C;
            uint32_t cols = t.cols - col < C ? t.cols - col : C;
            // A reduction pair must not partially overlap a 64-float vector repeat.
            uint32_t stride = 64, shift = 6;
            while (stride < cols) { stride *= 2; ++shift; }
            int64_t begin = ptr.GetValue(row), end = ptr.GetValue(row + 1);
            Duplicate(best, 0.0f, stride);
            Duplicate(bestIndex, (float)(int32_t)t.edges, stride);
            PipeBarrier<PIPE_V>();
            if (begin < end) {
                if (oldStride != stride) {
                    CreateVecIndex(seq, (int32_t)0, B * stride);
                    PipeBarrier<PIPE_V>();
                    ShiftRight(seq, seq, (int32_t)shift, B * stride);
                    PipeBarrier<PIPE_V>();
                    Cast(rowIndex, seq, RoundMode::CAST_NONE, B * stride);
                    PipeBarrier<PIPE_V>();
                    oldStride = stride;
                }
                for (int64_t edge = begin; edge < end; edge += B) {
                    uint32_t rows = end - edge < B ? end - edge : B;
                    uint32_t treeRows = 1;
                    while (treeRows < rows) treeRows *= 2;
                    uint32_t count = treeRows * stride;
                    // Fill missing rows with +inf; their larger indices cannot win a tie.
                    Duplicate(values, positiveInfinity.value, count);
                    Adds(indices, rowIndex, (float)edge, count);
                    PipeBarrier<PIPE_V>();
                    uint32_t alignedCols = (cols * sizeof(T) + 31) / 32 * 32 / sizeof(T);
                    DataCopyExtParams load{(uint16_t)rows, (uint32_t)(cols * sizeof(T)),
                        (uint32_t)((t.cols - cols) * sizeof(T)),
                        (uint32_t)((stride - alignedCols) * sizeof(T) / 32), 0};
                    DataCopyPadExtParams<T> padding{false, 0, 0, (T)0};
                    DataCopyPad(raw, x[(uint64_t)edge * t.cols + col], load, padding);
                    Sync<HardEvent::MTE2_V>();
                    if constexpr (sizeof(T) == 2) {
                        Cast(values, raw, RoundMode::CAST_NONE, rows * stride);
                    } else {
                        DataCopy(values, raw, rows * stride);
                    }
                    PipeBarrier<PIPE_V>();
                    for (uint32_t halfRows = treeRows / 2; halfRows; halfRows /= 2) {
                        uint32_t span = halfRows * stride;
                        Compare(m0, values[span], values, CMPMODE::LT, span);
                        Compare(m1, values[span], values, CMPMODE::EQ, span);
                        Compare(m2, indices[span], indices, CMPMODE::LT, span);
                        PipeBarrier<PIPE_V>();
                        uint32_t words = ((span + 255) / 256) * 16;
                        And(w1, w1, w2, words);
                        PipeBarrier<PIPE_V>();
                        Or(w0, w0, w1, words);
                        PipeBarrier<PIPE_V>();
                        Select(values, m0, values[span], values, SELMODE::VSEL_TENSOR_TENSOR_MODE, span);
                        Select(indices, m0, indices[span], indices, SELMODE::VSEL_TENSOR_TENSOR_MODE, span);
                        PipeBarrier<PIPE_V>();
                    }
                    if (edge == begin) {
                        DataCopy(best, values, stride);
                        DataCopy(bestIndex, indices, stride);
                    } else {
                        Compare(m0, values, best, CMPMODE::LT, stride);
                        PipeBarrier<PIPE_V>();
                        Select(best, m0, values, best, SELMODE::VSEL_TENSOR_TENSOR_MODE, stride);
                        Select(bestIndex, m0, indices, bestIndex, SELMODE::VSEL_TENSOR_TENSOR_MODE, stride);
                    }
                    PipeBarrier<PIPE_V>();
                    Sync<HardEvent::V_MTE2>();
                }
            }
            Sync<HardEvent::V_S>();
            for (uint32_t c = 0; c < cols; ++c) outputArg.SetValue(c, (int64_t)bestIndex.GetValue(c));
            if constexpr (sizeof(T) == 2) Cast(output, best, RoundMode::CAST_NONE, stride);
            else DataCopy(output, best, stride);
            Sync<HardEvent::V_MTE3>();
            Sync<HardEvent::S_MTE3>();
            DataCopyPad(y[row * t.cols + col], output, DataCopyExtParams{1, (uint32_t)(cols * sizeof(T)), 0, 0, 0});
            DataCopyPad(arg[row * t.cols + col], outputArg, DataCopyExtParams{1, (uint32_t)(cols * sizeof(int64_t)), 0, 0, 0});
            Sync<HardEvent::MTE3_V>();
            Sync<HardEvent::MTE3_S>();
        }
    }
};

class TreeFallbackFp32 {
    static constexpr uint32_t ROW = 64, SHIFT = 5, FAN = 1U << SHIFT;
    static constexpr uint32_t TEMPLATE_CAP = 2 * ROW * FAN, CAP = TEMPLATE_CAP;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> valuesBuf, indicesBuf, templateBuf;
    TBuf<QuePosition::VECCALC> bestBuf, bestIndexBuf, argBuf, mask0Buf, mask1Buf, mask2Buf;
    TBuf<QuePosition::VECCALC> stagedValueBuf, stagedArgBuf;
    GlobalTensor<float> x, y, summaryValues, summaryIndices;
    GlobalTensor<int64_t> ptr, arg;
    SegmentMinCsrTilingData t;

    __aicore__ inline void LoadSummary(LocalTensor<float> values, LocalTensor<float> indices,
        uint32_t begin, uint32_t count, uint32_t cols) {
        if (cols == ROW) {
            DataCopy(values, summaryValues[begin * cols], count * cols);
            DataCopy(indices, summaryIndices[begin * cols], count * cols);
            return;
        }
        const DataCopyPadExtParams<float> padding{false, 0, 0, 0.0f};
        const DataCopyExtParams copy{static_cast<uint16_t>(count), cols * 4, 0, (ROW - cols) / 8, 0};
        DataCopyPad(values, summaryValues[begin * cols], copy, padding);
        DataCopyPad(indices, summaryIndices[begin * cols], copy, padding);
    }

    __aicore__ inline void ChooseRight(LocalTensor<float> value, LocalTensor<float> index,
        LocalTensor<float> rightValue, LocalTensor<float> rightIndex, uint32_t span) {
        auto less = mask0Buf.Get<uint8_t>();
        auto equal = mask1Buf.Get<uint8_t>();
        auto earlier = mask2Buf.Get<uint8_t>();
        Compare(less, rightValue, value, CMPMODE::LT, span);
        Compare(equal, rightValue, value, CMPMODE::EQ, span);
        Compare(earlier, rightIndex, index, CMPMODE::LT, span);
        PipeBarrier<PIPE_V>();
        uint32_t words = ((span + 255) / 256) * 16;
        auto lessWords = less.ReinterpretCast<uint16_t>();
        auto equalWords = equal.ReinterpretCast<uint16_t>();
        auto earlierWords = earlier.ReinterpretCast<uint16_t>();
        And(equalWords, equalWords, earlierWords, words);
        PipeBarrier<PIPE_V>();
        Or(lessWords, lessWords, equalWords, words);
        PipeBarrier<PIPE_V>();
        Select(value, less, rightValue, value, SELMODE::VSEL_TENSOR_TENSOR_MODE, span);
        Select(index, less, rightIndex, index, SELMODE::VSEL_TENSOR_TENSOR_MODE, span);
        PipeBarrier<PIPE_V>();
    }

    template <bool FromSource>
    __aicore__ inline void Reduce(uint32_t begin, uint32_t count) {
        auto values = valuesBuf.Get<float>();
        auto indices = indicesBuf.Get<float>();
        uint32_t power = 1;
        while (power < count) power <<= 1;
        const uint32_t cols = static_cast<uint32_t>(t.cols);
        const DataCopyExtParams copy{static_cast<uint16_t>(count), cols * 4, 0, (ROW - cols) / 8, 0};
        const DataCopyPadExtParams<float> padding{false, 0, 0, 0.0f};
        if (power > count) {
            union { uint32_t bits; float value; } inf;
            inf.bits = 0x7f800000U;
            Duplicate(values, inf.value, power * ROW);
            if constexpr (!FromSource) Duplicate(indices, static_cast<float>(static_cast<int32_t>(t.edges)), power * ROW);
        }
        if constexpr (FromSource) {
            Adds(indices, templateBuf.Get<float>(), static_cast<float>(static_cast<int32_t>(begin)), power * ROW);
        }
        Sync<HardEvent::V_MTE2>();
        if constexpr (FromSource) {
            DataCopyPad(values, x[begin * cols], copy, padding);
        } else {
            LoadSummary(values, indices, begin, count, cols);
        }
        Sync<HardEvent::MTE2_V>();
        for (uint32_t span = (power >> 1) * ROW; span >= ROW; span >>= 1) {
            ChooseRight(values, indices, values[span], indices[span], span);
        }
    }

    template <bool FromSource>
    __aicore__ inline void Accumulate(uint32_t begin, uint32_t end, bool& hasValue) {
        if (begin == end) return;
        Reduce<FromSource>(begin, end - begin);
        auto best = bestBuf.Get<float>();
        auto bestIndex = bestIndexBuf.Get<float>();
        auto values = valuesBuf.Get<float>();
        auto indices = indicesBuf.Get<float>();
        if (hasValue) {
            ChooseRight(best, bestIndex, values, indices, ROW);
        } else {
            DataCopy(best, values, ROW);
            DataCopy(bestIndex, indices, ROW);
            hasValue = true;
        }
    }

    __aicore__ inline void Publish(uint32_t inputOffset, uint32_t count, uint32_t outputOffset, bool source) {
        const uint32_t cols = static_cast<uint32_t>(t.cols);
        constexpr uint32_t width = 1;
        auto values = valuesBuf.Get<float>();
        auto indices = indicesBuf.Get<float>();
        for (uint32_t group = GetBlockIdx() * width; group < count; group += GetBlockNum() * width) {
            const uint32_t valid = count - group < width ? count - group : width;
            const uint32_t begin = inputOffset + (group << SHIFT);
            if (source) Reduce<true>(begin, FAN);
            else Reduce<false>(begin, FAN);
            const uint32_t offset = (outputOffset + group) * cols;
            Sync<HardEvent::V_MTE3>();
            DataCopy(summaryValues[offset], values, valid * cols);
            DataCopy(summaryIndices[offset], indices, valid * cols);
            Sync<HardEvent::MTE3_V>();
            PipeBarrier<PIPE_MTE3>();
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll();
    }

public:

    __aicore__ inline void Run(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR argOut,
                              const SegmentMinCsrTilingData& data) {
        t = data;
        const uint32_t cols = static_cast<uint32_t>(t.cols);
        const uint32_t edges = static_cast<uint32_t>(t.edges);
        x.SetGlobalBuffer((__gm__ float*)src);
        y.SetGlobalBuffer((__gm__ float*)out);
        ptr.SetGlobalBuffer((__gm__ int64_t*)indptr);
        arg.SetGlobalBuffer((__gm__ int64_t*)argOut);
        summaryValues.SetGlobalBuffer((__gm__ float*)out);
        summaryIndices.SetGlobalBuffer((__gm__ float*)argOut);
        pipe.InitBuffer(valuesBuf, CAP * sizeof(float));

        pipe.InitBuffer(indicesBuf, CAP * sizeof(float));
        pipe.InitBuffer(templateBuf, TEMPLATE_CAP * sizeof(float));
        pipe.InitBuffer(bestBuf, ROW * sizeof(float));
        pipe.InitBuffer(bestIndexBuf, ROW * sizeof(float));
        pipe.InitBuffer(argBuf, ROW * sizeof(int64_t));
        pipe.InitBuffer(mask0Buf, CAP / 8);
        pipe.InitBuffer(mask1Buf, CAP / 8);
        pipe.InitBuffer(mask2Buf, CAP / 8);
        const uint32_t staged = (t.summaryRows + GetBlockNum() - 1) / GetBlockNum();
        const uint32_t valueRows = staged;
        pipe.InitBuffer(stagedValueBuf, valueRows * cols * sizeof(float));
        pipe.InitBuffer(stagedArgBuf, staged * cols * sizeof(int64_t));
        auto sequence = indicesBuf.Get<int32_t>();
        CreateVecIndex(sequence, 0, TEMPLATE_CAP);
        PipeBarrier<PIPE_V>();
        ShiftRight(sequence, sequence, 6, TEMPLATE_CAP);
        PipeBarrier<PIPE_V>();
        Cast(templateBuf.Get<float>(), sequence, RoundMode::CAST_NONE, TEMPLATE_CAP);
        PipeBarrier<PIPE_V>();

        uint32_t previous = 0, next = 0;
        for (uint32_t count = edges >> SHIFT; count > 0; count >>= SHIFT) {
            Publish(previous, count, next, next == 0);
            previous = next;
            next += count;
        }

        auto best = bestBuf.Get<float>();
        auto bestIndex = bestIndexBuf.Get<float>();
        auto stagedValues = stagedValueBuf.Get<float>();
        auto stagedArgs = stagedArgBuf.Get<int64_t>();
        uint32_t stagedOffset = 0;
        uint32_t outputChunk = 0;
        for (uint32_t row = GetBlockIdx(); row < t.rows; row += GetBlockNum()) {
            uint32_t begin = static_cast<uint32_t>(ptr.GetValue(row));
            uint32_t end = static_cast<uint32_t>(ptr.GetValue(row + 1));
            bool hasValue = false;
            for (uint32_t offset = 0, count = edges, depth = 0; begin < end; ++depth) {
                uint32_t middleBegin = (begin + FAN - 1) >> SHIFT;
                uint32_t middleEnd = end >> SHIFT;
                const bool split = middleBegin < middleEnd;
                uint32_t leftEnd = split ? (middleBegin << SHIFT) : end;
                if (depth == 0) {
                    Accumulate<true>(begin, leftEnd, hasValue);
                    if (split) Accumulate<true>(middleEnd << SHIFT, end, hasValue);
                } else {
                    Accumulate<false>(offset + begin, offset + leftEnd, hasValue);
                    if (split) Accumulate<false>(offset + (middleEnd << SHIFT), offset + end, hasValue);
                }
                if (!split) break;
                begin = middleBegin;
                end = middleEnd;
                if (depth != 0) offset += count;
                count >>= SHIFT;
            }
            if (!hasValue) {
                Duplicate(best, 0.0f, ROW);
                Duplicate(bestIndex, static_cast<float>(static_cast<int32_t>(edges)), ROW);
            }
            const bool keepLocal = row < t.summaryRows;
            auto outputArg = keepLocal ? stagedArgs[stagedOffset] : argBuf.Get<int64_t>();
            if (keepLocal) DataCopy(stagedValues[stagedOffset], best, cols);
            Sync<HardEvent::V_S>();
            for (uint32_t col = 0; col < cols; ++col) outputArg.SetValue(col, static_cast<int64_t>(bestIndex.GetValue(col)));
            if (keepLocal) {
                stagedOffset += cols;
                ++outputChunk;
            } else {
                Sync<HardEvent::S_MTE3>();
                DataCopy(y[row * cols], best, cols);
                DataCopy(arg[row * cols], outputArg, cols);
                Sync<HardEvent::MTE3_V>();
                Sync<HardEvent::MTE3_S>();
            }
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        if (outputChunk != 0) {
            const uint32_t offset = GetBlockIdx() * cols;
            const uint32_t stride = (GetBlockNum() - 1) * cols;
            const DataCopyExtParams copyValues{static_cast<uint16_t>(outputChunk), cols * 4, 0, stride * 4, 0};
            const DataCopyExtParams copyArgs{static_cast<uint16_t>(outputChunk), cols * 8, 0, stride * 8, 0};
            DataCopyPad(y[offset], stagedValues, copyValues);
            DataCopyPad(arg[offset], stagedArgs, copyArgs);
        }
    }
};

}  // namespace smcsr
