#pragma once

#include "smcsr_common.h"

namespace smcsr {

template <bool Indexed = false>
class PackedHalfMin {
    __aicore__ static inline void CopyRow(__ubuf__ int32_t* dst, const __ubuf__ int32_t* src, uint16_t blocks) {
        copy_ubuf_to_ubuf((__ubuf__ void*)dst, (__ubuf__ void*)const_cast<__ubuf__ int32_t*>(src),
                          0, 1, blocks, 0, 0);
    }

    __aicore__ inline void BuildSourceOffsets(LocalTensor<int32_t> dest, uint32_t aligned) {
        auto d64 = dest.ReinterpretCast<uint64_t>();
        d64.SetValue(0, 0x0000000100000000ULL);
        d64.SetValue(1, 0x0000000300000002ULL);
        d64.SetValue(2, 0x0000000500000004ULL);
        d64.SetValue(3, 0x0000000700000006ULL);
        d64.SetValue(4, 0x0000000900000008ULL);
        d64.SetValue(5, 0x0000000b0000000aULL);
        d64.SetValue(6, 0x0000000d0000000cULL);
        d64.SetValue(7, 0x0000000f0000000eULL);
        Sync<HardEvent::S_V>();
        Adds(dest[16], dest, int32_t{16}, 16);
        PipeBarrier<PIPE_V>();
        Adds(dest[32], dest, int32_t{32}, 32);
        PipeBarrier<PIPE_V>();
        const UnaryRepeatParams u88{1, 1, 8, 8};
        for (uint32_t span = 64; span < aligned; span <<= 1) {
            const uint32_t count = aligned - span < span ? aligned - span : span;
            Adds<int32_t, false>(dest[span], dest, static_cast<int32_t>(span), MASK_PLACEHOLDER,
                                 static_cast<uint8_t>(count >> 6), u88);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void IndexedQueries(LocalTensor<int64_t> pointers, LocalTensor<int32_t> keys,
                                          LocalTensor<int32_t> work, LocalTensor<int32_t> four,
                                          LocalTensor<int32_t> table, LocalTensor<int32_t> other,
                                          LocalTensor<int32_t> result, uint32_t n,
                                          uint32_t edges, uint32_t cols, uint32_t colShift, uint32_t outAligned) {
        const uint16_t rowBlks = static_cast<uint16_t>(cols >> 3);
        const uint32_t blocks = edges >> 3;
        const BinaryRepeatParams b888{1, 1, 1, 8, 8, 8};
        const uint8_t outReps = static_cast<uint8_t>(outAligned >> 6);
        // Every prefix or suffix shorter than eight rows lies in one of the two
        // endpoint windows. The aligned block index supplies the intervening rows.
        Min<int32_t, false>(work, keys, keys[cols], MASK_PLACEHOLDER,
                            static_cast<uint8_t>((((edges - 1) << colShift) + 63) >> 6), b888);
        PipeBarrier<PIPE_V>();
        Min<int32_t, false>(four, work, work[cols << 1], MASK_PLACEHOLDER,
                            static_cast<uint8_t>((((edges - 3) << colShift) + 63) >> 6), b888);
        PipeBarrier<PIPE_V>();
        Min<int32_t, false>(work, four, four[cols << 2], MASK_PLACEHOLDER,
                            static_cast<uint8_t>((((edges - 7) << colShift) + 63) >> 6), b888);
        PipeBarrier<PIPE_V>();
        Copy(table, work, static_cast<uint64_t>(cols), static_cast<uint8_t>(blocks),
             CopyRepeatParams{1, 1, rowBlks, static_cast<uint16_t>(cols)});
        ResetMask();
        PipeBarrier<PIPE_V>();
        uint32_t prev = 0, next = blocks;
        for (uint32_t width = 2; width <= blocks; width <<= 1) {
            const uint32_t rows = blocks - width + 1;
            Min<int32_t, false>(table[next << colShift], table[prev << colShift],
                                table[(prev + (width >> 1)) << colShift],
                                MASK_PLACEHOLDER, static_cast<uint8_t>(((rows << colShift) + 63) >> 6), b888);
            PipeBarrier<PIPE_V>();
            prev = next;
            next += rows;
        }
        Sync<HardEvent::MTE2_S>();
        __ubuf__ int32_t* resPtr = reinterpret_cast<__ubuf__ int32_t*>(result.GetPhyAddr());
        __ubuf__ int32_t* othPtr = reinterpret_cast<__ubuf__ int32_t*>(other.GetPhyAddr());
        const __ubuf__ int32_t* keyPtr = reinterpret_cast<const __ubuf__ int32_t*>(keys.GetPhyAddr());
        const __ubuf__ int32_t* wrkPtr = reinterpret_cast<const __ubuf__ int32_t*>(work.GetPhyAddr());
        const __ubuf__ int32_t* fourPtr = reinterpret_cast<const __ubuf__ int32_t*>(four.GetPhyAddr());
        const __ubuf__ int32_t* tblPtr = reinterpret_cast<const __ubuf__ int32_t*>(table.GetPhyAddr());
        const __ubuf__ int64_t* ptrAddr = reinterpret_cast<const __ubuf__ int64_t*>(pointers.GetPhyAddr());
        uint32_t begin = static_cast<uint32_t>(ptrAddr[0]);
        for (uint32_t row = 0; row < n; ++row) {
            const uint32_t end = static_cast<uint32_t>(ptrAddr[row + 1]);
            if (begin < end) {
                const uint32_t length = end - begin, dst = row << colShift;
                if (length < 4) {
                    CopyRow(resPtr + dst, keyPtr + (begin << colShift), rowBlks);
                    if (length >= 2) CopyRow(othPtr + dst, keyPtr + ((begin + 1) << colShift), rowBlks);
                    if (length == 3) CopyRow(othPtr + outAligned + dst, keyPtr + ((end - 1) << colShift), rowBlks);
                } else if (length < 8) {
                    CopyRow(resPtr + dst, fourPtr + (begin << colShift), rowBlks);
                    CopyRow(othPtr + dst, fourPtr + ((end - 4) << colShift), rowBlks);
                } else {
                    CopyRow(resPtr + dst, wrkPtr + (begin << colShift), rowBlks);
                    CopyRow(othPtr + dst, wrkPtr + ((end - 8) << colShift), rowBlks);
                    const uint32_t lo = (begin + 7) >> 3, hi = end >> 3;
                    if (lo < hi) {
                        const uint32_t level = 63U - static_cast<uint32_t>(CountLeadingZero(hi - lo));
                        const uint32_t width = 1U << level;
                        const uint32_t base = level * (blocks + 1) + 1 - width;
                        CopyRow(othPtr + outAligned + dst, tblPtr + ((base + lo) << colShift), rowBlks);
                        if (hi - lo != width)
                            CopyRow(othPtr + 2 * outAligned + dst, tblPtr + ((base + hi - width) << colShift), rowBlks);
                    }
                }
            }
            begin = end;
        }
        PipeBarrier<PIPE_V>();
        Min<int32_t, false>(result, result, other, MASK_PLACEHOLDER, outReps, b888);
        Min<int32_t, false>(other[outAligned], other[outAligned], other[2 * outAligned],
                            MASK_PLACEHOLDER, outReps, b888);
        PipeBarrier<PIPE_V>();
        Min<int32_t, false>(result, result, other[outAligned], MASK_PLACEHOLDER, outReps, b888);
        Duplicate<uint32_t, false>(keys.ReinterpretCast<uint32_t>(), 0x0000ffffU, MASK_PLACEHOLDER, 1, 1, 8);
        PipeBarrier<PIPE_V>();
    }

public:
    __aicore__ inline void Run(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR argOut,
                               const SegmentMinCsrTilingData& t) {
        InitSocState();
        const uint32_t cols = static_cast<uint32_t>(t.cols);
        const uint32_t colShift = cols == 8U ? 3U : 4U;
        const uint32_t edges = static_cast<uint32_t>(t.edges), elements = edges << colShift;
        const uint32_t summaryRows = t.summaryRows & 0xffffU;
        const uint32_t rowsPerCore = t.summaryRows >> 16;
        const uint32_t totalRows = static_cast<uint32_t>(t.rows);
        const uint32_t first = GetBlockIdx() * rowsPerCore;
        if (first >= totalRows) return;
        const uint32_t rem = totalRows - first;
        const uint32_t n = rem < rowsPerCore ? rem : rowsPerCore, outputs = n << colShift;
        const uint32_t aligned = (elements + 63) / 64 * 64, paddedAligned = aligned + 64;
        const uint32_t outAligned = (outputs + 63) / 64 * 64;
        const uint32_t maxTree = 2U << (63U - static_cast<uint32_t>(CountLeadingZero(elements - 1)));
        const uint32_t keySize = paddedAligned > outAligned ? paddedAligned : outAligned;
        const uint32_t workSize = Indexed ? keySize : (maxTree > keySize ? maxTree : keySize);
        const uint8_t outReps = static_cast<uint8_t>(outAligned >> 6);
        GlobalTensor<half> x, y;
        GlobalTensor<int64_t> ptr, arg;
        x.SetGlobalBuffer((__gm__ half*)src);
        y.SetGlobalBuffer((__gm__ half*)out);
        ptr.SetGlobalBuffer((__gm__ int64_t*)indptr);
        arg.SetGlobalBuffer((__gm__ int64_t*)argOut);

        const uint32_t rawLen = elements / 128 * 128 + 256;
        uint32_t ubOffset = 0;
        LocalTensor<half> raw(TPosition::VECCALC, ubOffset, rawLen);
        ubOffset += rawLen * sizeof(half);
        LocalTensor<int32_t> keys(TPosition::VECCALC, ubOffset, keySize);
        ubOffset += keySize * sizeof(int32_t);
        LocalTensor<int32_t> work(TPosition::VECCALC, ubOffset, workSize);
        ubOffset += workSize * sizeof(int32_t);
        LocalTensor<int32_t> window(TPosition::VECCALC, ubOffset, paddedAligned);
        ubOffset += paddedAligned * sizeof(int32_t);
        const uint32_t tableOffset = ubOffset;
        const uint32_t tableLen = Indexed ? ((((summaryRows << colShift) + 63) / 64 + 1) * 64) : 0;
        if constexpr (Indexed) ubOffset += tableLen * sizeof(int32_t);
        const uint32_t candidateOffset = ubOffset;
        if constexpr (Indexed) ubOffset += 3 * outAligned * sizeof(int32_t);
        const uint32_t ptrLen = (n + 4) / 4 * 4;
        LocalTensor<int64_t> pointers(TPosition::VECCALC, ubOffset, ptrLen);
        ubOffset += ptrLen * sizeof(int64_t);
        LocalTensor<int32_t> result(TPosition::VECCALC, ubOffset, outAligned);
        ubOffset += outAligned * sizeof(int32_t);
        LocalTensor<half> value(TPosition::VECCALC, ubOffset, outAligned);
        ubOffset += outAligned * sizeof(half);
        LocalTensor<int64_t> indices(TPosition::VECCALC, ubOffset, outAligned);
        LocalTensor<int32_t> table(TPosition::VECCALC, tableOffset, Indexed ? tableLen : 8);
        LocalTensor<int32_t> candidate(TPosition::VECCALC, candidateOffset, Indexed ? 3 * outAligned : 8);

        // MTE2 owns the rounded input block. Vector & scalar setup runs while DMA is in flight.
        if ((elements & 15U) == 0) DataCopy(raw, x, elements);
        else DataCopyPad(raw, x, DataCopyExtParams{1, elements * 2, 0, 0, 0},
                         DataCopyPadExtParams<half>{true, 0, 8, static_cast<half>(0)});
        DataCopyPad(pointers, ptr[first], DataCopyExtParams{1, (n + 1) * 8, 0, 0, 0},
                    DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
        Duplicate<half, false>(raw[(elements + 15) / 16 * 16], static_cast<half>(0), MASK_PLACEHOLDER, 1, 1, 8);
        Duplicate<int32_t, false>(result, static_cast<int32_t>(elements), MASK_PLACEHOLDER, outReps, 1, 8);
        if constexpr (Indexed) {
            Duplicate<int32_t, false>(candidate, int32_t{0x7fffffff}, MASK_PLACEHOLDER,
                                      static_cast<uint8_t>(3 * outReps), 1, 8);
        }
        auto const16 = indices.ReinterpretCast<int16_t>();
        Duplicate<int16_t, false>(const16, int16_t{0x7fff}, MASK_PLACEHOLDER, 1, 1, 8);
        Duplicate<int16_t, false>(const16[128], int16_t{1}, MASK_PLACEHOLDER, 1, 1, 8);
        BuildSourceOffsets(window, aligned);
        Sync<HardEvent::MTE2_V>();

        // Exact integer rank in [-31744, +31744] (both +0.0 and -0.0 map to 0), shifted to
        // bits [31:16] via IEEE-754 float32 mantissa bias 8454144.0f (0x4b010000).
        const uint8_t reps64 = static_cast<uint8_t>(aligned >> 6);
        const uint8_t reps16 = static_cast<uint8_t>((aligned + 127) >> 7);
        const BinaryRepeatParams bcast16{1, 1, 0, 8, 8, 0};
        const BinaryRepeatParams b888{1, 1, 1, 8, 8, 8};
        const UnaryRepeatParams u88{1, 1, 8, 8};
        auto raw16 = raw.ReinterpretCast<int16_t>();
        auto mag16 = keys.ReinterpretCast<int16_t>();
        auto sign16 = work.ReinterpretCast<int16_t>();
        And<int16_t, false>(mag16, raw16, const16, MASK_PLACEHOLDER, reps16, bcast16);
        ShiftRight<int16_t, false>(sign16, raw16, int16_t{15}, MASK_PLACEHOLDER, reps16, u88);
        PipeBarrier<PIPE_V>();
        Or<int16_t, false>(sign16, sign16, const16[128], MASK_PLACEHOLDER, reps16, bcast16);
        PipeBarrier<PIPE_V>();
        Mul<int16_t, false>(mag16, mag16, sign16, MASK_PLACEHOLDER, reps16, b888);
        PipeBarrier<PIPE_V>();
        Cast<float, int16_t, true>(work.ReinterpretCast<float>(), mag16, RoundMode::CAST_NONE,
                                   64, reps64, UnaryRepeatParams{1, 1, 8, 4});
        PipeBarrier<PIPE_V>();
        Adds<float, false>(work.ReinterpretCast<float>(), work.ReinterpretCast<float>(),
                           8454144.0f, MASK_PLACEHOLDER, reps64, u88);
        PipeBarrier<PIPE_V>();
        ShiftLeft<int32_t, false>(keys, work, int32_t{16}, MASK_PLACEHOLDER, reps64, u88);
        PipeBarrier<PIPE_V>();
        Add<int32_t, false>(keys, keys, window, MASK_PLACEHOLDER, reps64, b888);
        PipeBarrier<PIPE_V>();

        if constexpr (Indexed) {
            IndexedQueries(pointers, keys, work, window, table, candidate, result, n, edges, cols, colShift, outAligned);
        } else {
            Sync<HardEvent::MTE2_S>();
            const uint16_t rowBlks = static_cast<uint16_t>(cols >> 3);
            __ubuf__ int32_t* resPtr = reinterpret_cast<__ubuf__ int32_t*>(result.GetPhyAddr());
            __ubuf__ int32_t* wrkPtr = reinterpret_cast<__ubuf__ int32_t*>(work.GetPhyAddr());
            const __ubuf__ int32_t* keyPtr = reinterpret_cast<const __ubuf__ int32_t*>(keys.GetPhyAddr());
            const __ubuf__ int64_t* ptrAddr = reinterpret_cast<const __ubuf__ int64_t*>(pointers.GetPhyAddr());
            uint32_t begin = static_cast<uint32_t>(ptrAddr[0]);
            for (uint32_t row = 0; row < n; ++row) {
                const uint32_t end = static_cast<uint32_t>(ptrAddr[row + 1]);
                if (begin < end) {
                    if (end - begin == 1) {
                        CopyRow(resPtr + (row << colShift), keyPtr + (begin << colShift), rowBlks);
                    } else {
                        const uint32_t count = (end - begin) << colShift;
                        const uint32_t power = 2U << (63U - static_cast<uint32_t>(CountLeadingZero(count - 1)));
                        if (power > count) Duplicate(work[count], int32_t{0x7fffffff}, power - count);
                        CopyRow(wrkPtr, keyPtr + (begin << colShift), static_cast<uint16_t>(count >> 3));
                        PipeBarrier<PIPE_V>();
                        for (uint32_t span = power >> 1; span >= cols; span >>= 1) {
                            Min(work, work, work[span], span);
                            PipeBarrier<PIPE_V>();
                        }
                        CopyRow(resPtr + (row << colShift), wrkPtr, rowBlks);
                        PipeBarrier<PIPE_V>();
                    }
                }
                begin = end;
            }
            ResetMask();
            Duplicate<uint32_t, false>(keys.ReinterpretCast<uint32_t>(), 0x0000ffffU, MASK_PLACEHOLDER, 1, 1, 8);
            PipeBarrier<PIPE_V>();
        }
        // The low limb addresses the original bits, including the sign of a winning zero.
        And<uint16_t, false>(work.ReinterpretCast<uint16_t>(), result.ReinterpretCast<uint16_t>(),
                             keys.ReinterpretCast<uint16_t>(), MASK_PLACEHOLDER, outReps, bcast16);
        PipeBarrier<PIPE_V>();
        ShiftLeft<uint32_t, false>(keys.ReinterpretCast<uint32_t>(), work.ReinterpretCast<uint32_t>(),
                                   uint32_t{1}, MASK_PLACEHOLDER, outReps, u88);
        ShiftRight<uint32_t, false>(work.ReinterpretCast<uint32_t>(), work.ReinterpretCast<uint32_t>(),
                                    colShift, MASK_PLACEHOLDER, outReps, u88);
        PipeBarrier<PIPE_V>();
        Cast(indices, work, RoundMode::CAST_NONE, outputs);
        Gather(value, raw, keys.ReinterpretCast<uint32_t>(), 0, outputs);
        Sync<HardEvent::V_MTE3>();
        if ((outputs & 15U) == 0) {
            DataCopy(y[first << colShift], value, outputs);
        } else {
            DataCopyPad(y[first << colShift], value, DataCopyExtParams{1, static_cast<uint32_t>(outputs * 2), 0, 0, 0});
        }
        DataCopy(arg[first << colShift], indices, outputs);
        PipeBarrier<PIPE_ALL>();
    }
};

}  // namespace smcsr
