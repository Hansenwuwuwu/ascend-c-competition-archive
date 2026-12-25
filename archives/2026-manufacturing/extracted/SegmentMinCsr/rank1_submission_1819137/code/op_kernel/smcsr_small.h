#pragma once

#include "smcsr_common.h"

namespace smcsr {

template <typename T>
class RegisterRangeMin {
    using Bits = std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>;
public:
    __aicore__ inline void Run(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR argOut, GM_ADDR tiling) {
        if (GetBlockIdx() != 0) return;
        constexpr uint16_t srcBlks = (sizeof(T) == 4) ? 8 : 4;
        LocalTensor<uint8_t> ubAnchor(TPosition::VECCALC, 0, 1024);
        auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubAnchor.GetPhyAddr());
        auto* ubSrc = reinterpret_cast<__ubuf__ T*>(ub);                // [0..256)
        auto* ubPtr = reinterpret_cast<__ubuf__ int64_t*>(ub + 256U);   // [256..288)
        auto* ubRes = reinterpret_cast<__ubuf__ T*>(ub + 512U);         // [512..544)
        auto* ubOut = reinterpret_cast<__ubuf__ Bits*>(ub + 640U);      // [640..672)
        auto* ubArg = reinterpret_cast<__ubuf__ int64_t*>(ub + 704U);   // [704..736)

        // ZERO scalar GM reads! Back-to-back normal copy_gm_to_ubuf for indptr (32B) and src (srcBlks*32B).
        copy_gm_to_ubuf(ubPtr, const_cast<__gm__ int64_t*>(reinterpret_cast<const __gm__ int64_t*>(indptr)),
                        0, 1, 1, 0, 0);
        copy_gm_to_ubuf(ubSrc, const_cast<__gm__ T*>(reinterpret_cast<const __gm__ T*>(src)),
                        0, 1, srcBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        set_mask_norm();

        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        const uint32_t begin = static_cast<uint32_t>(ubPtr[0]);
        const uint32_t end = static_cast<uint32_t>(ubPtr[1]);
        if (begin < end) {
            const uint32_t len = end - begin;
            const uint64_t loMask = (len >= 64U) ? ~uint64_t{0} : (((uint64_t{1} << len) - 1ULL) << begin);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            set_vector_mask(0ULL, loMask);
            vcmin(ubRes, ubSrc, 1, 1, 1, 8, Order_t::VALUE_INDEX);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            const uint32_t idx = static_cast<uint32_t>(reinterpret_cast<const __ubuf__ Bits*>(ubRes)[1]);
            ubOut[0] = reinterpret_cast<const __ubuf__ Bits*>(ubSrc)[idx];
            ubArg[0] = static_cast<int64_t>(idx);
        } else {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            GET_TILING_DATA_WITH_STRUCT(SegmentMinCsrTilingData, descriptor, tiling);
            ubOut[0] = Bits{0};
            ubArg[0] = static_cast<int64_t>(descriptor.edges);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        if constexpr (sizeof(T) == 4) {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(out), ubOut, 0, 1, 4U, 0, 0, 0U, 0U);
        } else {
            copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ void*>(out), ubOut, 0, 1, 2U, 0, 0, 0U, 0U);
        }
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(argOut), ubArg, 0, 1, 8U, 0, 0, 0U, 0U);
        pipe_barrier(PIPE_ALL);
    }
};

template <typename T>
class InlineRowDictionary {
public:
    __aicore__ inline void Run(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR argOut) {
        InitSocState();
        constexpr uint32_t cols = 32 / sizeof(T);
        constexpr uint32_t rows = 8;
        const uint32_t start = GetBlockIdx() * rows;
        GlobalTensor<T> x, y;
        GlobalTensor<int64_t> ptr, arg;
        x.SetGlobalBuffer((__gm__ T*)src);
        y.SetGlobalBuffer((__gm__ T*)out);
        ptr.SetGlobalBuffer((__gm__ int64_t*)indptr);
        arg.SetGlobalBuffer((__gm__ int64_t*)argOut);
        LocalTensor<T> xRow(TPosition::VECCALC, 0, cols);
        LocalTensor<int64_t> pointers(TPosition::VECCALC, 32, 12);
        LocalTensor<uint16_t> values(TPosition::VECCALC, 128, 128);
        LocalTensor<int32_t> indices(TPosition::VECCALC, 384, rows * cols * 2);
        DataCopy(xRow, x, cols);
        DataCopyPad(pointers, ptr[start], DataCopyExtParams{1, (rows + 1) * 8, 0, 0, 0},
                    DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
        Duplicate(values, uint16_t{0}, 128);
        Duplicate(indices, int32_t{0}, rows * cols * 2);
        PipeBarrier<PIPE_V>();
        uint64_t low[2] = {0x5555555555555555ULL, 0};
        Duplicate(indices, int32_t{1}, low, static_cast<uint8_t>(rows * cols * 2 / 64), 1, 8);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::MTE2_V>();
        Sync<HardEvent::MTE2_S>();
        uint32_t active = 0, begin = static_cast<uint32_t>(pointers.GetValue(0));
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t end = static_cast<uint32_t>(pointers.GetValue(row + 1));
            if (begin < end) active |= 1U << row;
            begin = end;
        }
        while (active) {
            const uint32_t row = static_cast<uint32_t>(GetSFFValue<1>(uint64_t(active)));
            DataCopy(values[row * 16].ReinterpretCast<T>(), xRow, cols);
            Duplicate(indices[row * cols * 2], int32_t{0}, cols * 2);
            active &= active - 1;
        }
        Sync<HardEvent::V_MTE3>();
        DataCopy(y[start * cols], values.ReinterpretCast<T>(), rows * cols);
        DataCopy(arg[start * cols], indices.ReinterpretCast<int64_t>(), rows * cols);
        PipeBarrier<PIPE_ALL>();
    }
};

template <typename T>
class TinyDirectMin {
    using Bits = std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>;
    static constexpr uint32_t sign = uint32_t{1} << (sizeof(T) * 8 - 1);

    __aicore__ inline uint32_t Key(uint32_t bits) {
        if ((bits & (sign - 1)) == 0) return sign;
        return (bits & sign) ? (sign * 2 - 1) ^ bits : sign | bits;
    }

public:
    __aicore__ inline void Run(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR argOut,
                              const SegmentMinCsrTilingData& data) {
        if (GetBlockIdx() != 0) return;
        InitSocState();
        const uint32_t rows = static_cast<uint32_t>(data.rows);
        const uint32_t cols = static_cast<uint32_t>(data.cols);
        const uint32_t edges = static_cast<uint32_t>(data.edges);
        const uint32_t outputs = rows * cols;
        GlobalTensor<T> x, y;
        GlobalTensor<int64_t> ptr, arg;
        x.SetGlobalBuffer((__gm__ T*)src);
        y.SetGlobalBuffer((__gm__ T*)out);
        ptr.SetGlobalBuffer((__gm__ int64_t*)indptr);
        arg.SetGlobalBuffer((__gm__ int64_t*)argOut);
        LocalTensor<T> input(TPosition::VECCALC, 0, 256);
        LocalTensor<T> result(TPosition::VECCALC, 1024, 256);
        LocalTensor<int64_t> offsets(TPosition::VECCALC, 2048, 260);
        LocalTensor<int64_t> resultArg(TPosition::VECCALC, 4352, 256);
        auto values = input.template ReinterpretCast<Bits>();
        auto output = result.template ReinterpretCast<Bits>();
        if (edges != 0) {
            const DataCopyPadExtParams<T> inputPadding{false, 0, 0, static_cast<T>(0)};
            const DataCopyPadExtParams<int64_t> ptrPadding{false, 0, 0, 0};
            DataCopyPad(input, x, DataCopyExtParams{1, static_cast<uint32_t>(edges * cols * sizeof(T)), 0, 0, 0}, inputPadding);
            DataCopyPad(offsets, ptr, DataCopyExtParams{1, (rows + 1) * 8, 0, 0, 0}, ptrPadding);
            Sync<HardEvent::MTE2_S>();
        }
        uint32_t begin = edges == 0 ? 0 : static_cast<uint32_t>(offsets.GetValue(0));
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t end = edges == 0 ? 0 : static_cast<uint32_t>(offsets.GetValue(row + 1));
            for (uint32_t col = 0; col < cols; ++col) {
                uint32_t bestIndex = edges;
                Bits best = 0;
                if (begin < end) {
                    bestIndex = begin;
                    best = values.GetValue(begin * cols + col);
                    for (uint32_t edge = begin + 1; edge < end; ++edge) {
                        const Bits next = values.GetValue(edge * cols + col);
                        if (Key(next) < Key(best)) {
                            best = next;
                            bestIndex = edge;
                        }
                    }
                }
                output.SetValue(row * cols + col, best);
                resultArg.SetValue(row * cols + col, static_cast<int64_t>(bestIndex));
            }
            begin = end;
        }
        Sync<HardEvent::S_MTE3>();
        DataCopyPad(y, result, DataCopyExtParams{1, static_cast<uint32_t>(outputs * sizeof(T)), 0, 0, 0});
        DataCopyPad(arg, resultArg, DataCopyExtParams{1, outputs * 8, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
    }
};

}  // namespace smcsr
