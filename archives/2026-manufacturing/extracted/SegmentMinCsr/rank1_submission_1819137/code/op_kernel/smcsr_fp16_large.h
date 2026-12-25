#pragma once

#include "smcsr_common.h"

namespace smcsr {

// Shared packed-int32 FP16 helpers:
//   key = (int32_t(signed_rank16) << 16) + uint16_t(id16)
// where signed_rank16 = (raw16 < 0) ? -(raw16 & 0x7fff) : (raw16 & 0x7fff).
// Strictly preserves IEEE-754 half ordering and first-occurrence tie-break under Min<int32_t>.
struct Fp16PackOps {
    __aicore__ static constexpr inline uint32_t Align256(uint32_t bytes) {
        return (bytes + 255U) & ~255U;
    }

    __aicore__ static constexpr inline uint32_t Align64(uint32_t elems) {
        return (elems + 63U) & ~63U;
    }

    __aicore__ static inline uint32_t ColShiftOf(uint32_t cols) {
        if (cols == 8U) return 3U;
        if (cols == 16U) return 4U;
        if (cols == 32U) return 5U;
        return 6U;
    }

    __aicore__ static inline uint32_t SparseEntries(uint32_t count) {
        if (count == 0U) return 0U;
        const uint32_t levels = FloorLog(count) + 1U;
        return levels * (count + 1U) - ((1U << levels) - 1U);
    }

    __aicore__ static inline void CopyRow32(__ubuf__ int32_t* dst, const __ubuf__ int32_t* src, uint16_t blocks) {
        copy_ubuf_to_ubuf((__ubuf__ void*)dst, (__ubuf__ void*)const_cast<__ubuf__ int32_t*>(src),
                          0, 1, blocks, 0, 0);
    }

    __aicore__ static inline void InitPackConsts(LocalTensor<int16_t> c7fff, LocalTensor<int16_t> c1,
                                                 LocalTensor<uint16_t> c8000, LocalTensor<uint32_t> cffff32) {
        SetMaskNorm();
        ResetMask();
        Duplicate<int16_t, false>(c7fff, int16_t{0x7fff}, MASK_PLACEHOLDER, 1, 1, 8);
        Duplicate<int16_t, false>(c1, int16_t{1}, MASK_PLACEHOLDER, 1, 1, 8);
        Duplicate<uint16_t, false>(c8000, uint16_t{0x8000U}, MASK_PLACEHOLDER, 1, 1, 8);
        Duplicate<uint32_t, false>(cffff32, uint32_t{0x0000ffffU}, MASK_PLACEHOLDER, 1, 1, 8);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ static inline void BuildStepSeq(LocalTensor<int32_t> dest, uint32_t aligned64,
                                               int32_t start, int32_t step) {
        for (uint32_t i = 0U; i < 16U; ++i) {
            dest.SetValue(i, start + static_cast<int32_t>(i) * step);
        }
        Sync<HardEvent::S_V>();
        SetMaskNorm();
        ResetMask();
        Adds(dest[16], dest, 16 * step, 16);
        PipeBarrier<PIPE_V>();
        Adds(dest[32], dest, 32 * step, 32);
        PipeBarrier<PIPE_V>();
        ResetMask();
        const UnaryRepeatParams u88{1, 1, 8, 8};
        for (uint32_t span = 64U; span < aligned64; span <<= 1) {
            const uint32_t count = (aligned64 - span < span) ? (aligned64 - span) : span;
            Adds<int32_t, false>(dest[span], dest, static_cast<int32_t>(span) * step,
                                 MASK_PLACEHOLDER, static_cast<uint8_t>(count >> 6), u88);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ static inline void BuildRowIndexTemplate(LocalTensor<int32_t> rowIdx, uint32_t aligned64,
                                                        uint32_t colShift) {
        BuildStepSeq(rowIdx, aligned64, 0, 1);
        const UnaryRepeatParams u88{1, 1, 8, 8};
        ShiftRight<int32_t, false>(rowIdx, rowIdx, static_cast<int32_t>(colShift),
                                   MASK_PLACEHOLDER, static_cast<uint8_t>(aligned64 >> 6), u88);
        PipeBarrier<PIPE_V>();
    }

    // Encodes n64 (multiple of 64, <= 8192) half values in raw16 into packed int32_t keys.
    __aicore__ static inline void EncodeHalfKeys(LocalTensor<int32_t> keys, LocalTensor<int32_t> work,
                                                 LocalTensor<int16_t> raw16, LocalTensor<int32_t> rowIdx,
                                                 LocalTensor<int16_t> c7fff, LocalTensor<int16_t> c1,
                                                 uint32_t n64) {
        if (n64 == 0U) return;
        const uint8_t reps64 = static_cast<uint8_t>(n64 >> 6);
        const uint8_t reps16 = static_cast<uint8_t>((n64 + 127U) >> 7);
        const BinaryRepeatParams bcast16{1, 1, 0, 8, 8, 0};
        const BinaryRepeatParams b888{1, 1, 1, 8, 8, 8};
        const UnaryRepeatParams u88{1, 1, 8, 8};
        auto mag16 = keys.ReinterpretCast<int16_t>();
        auto sign16 = work.ReinterpretCast<int16_t>();
        ResetMask();
        And<int16_t, false>(mag16, raw16, c7fff, MASK_PLACEHOLDER, reps16, bcast16);
        ShiftRight<int16_t, false>(sign16, raw16, int16_t{15}, MASK_PLACEHOLDER, reps16, u88);
        PipeBarrier<PIPE_V>();
        Or<int16_t, false>(sign16, sign16, c1, MASK_PLACEHOLDER, reps16, bcast16);
        PipeBarrier<PIPE_V>();
        Mul<int16_t, false>(mag16, mag16, sign16, MASK_PLACEHOLDER, reps16, b888);
        PipeBarrier<PIPE_V>();
        Cast<float, int16_t, true>(work.ReinterpretCast<float>(), mag16, RoundMode::CAST_NONE,
                                   64, reps64, UnaryRepeatParams{1, 1, 8, 4});
        ResetMask();
        PipeBarrier<PIPE_V>();
        Adds<float, false>(work.ReinterpretCast<float>(), work.ReinterpretCast<float>(),
                           8454144.0f, MASK_PLACEHOLDER, reps64, u88);
        PipeBarrier<PIPE_V>();
        ShiftLeft<int32_t, false>(keys, work, int32_t{16}, MASK_PLACEHOLDER, reps64, u88);
        PipeBarrier<PIPE_V>();
        Add<int32_t, false>(keys, keys, rowIdx, MASK_PLACEHOLDER, reps64, b888);
        PipeBarrier<PIPE_V>();
    }

    // Decodes n64 (multiple of 64, <= 4096) packed int32_t keys -> exact IEEE-754 half in outVal.
    __aicore__ static inline void DecodeKeysToHalf(LocalTensor<half> outVal, LocalTensor<int32_t> keys,
                                                   LocalTensor<uint32_t> oddByteOff,
                                                   LocalTensor<int16_t> scratch0, LocalTensor<uint16_t> scratch1,
                                                   LocalTensor<int16_t> c1, LocalTensor<uint16_t> c8000,
                                                   uint32_t n64) {
        if (n64 == 0U) return;
        auto rank16 = outVal.ReinterpretCast<int16_t>();
        Gather(outVal, keys.ReinterpretCast<half>(), oddByteOff, 0, n64);
        ResetMask();
        PipeBarrier<PIPE_V>();
        const uint8_t reps16 = static_cast<uint8_t>((n64 + 127U) >> 7);
        const BinaryRepeatParams bcast16{1, 1, 0, 8, 8, 0};
        const BinaryRepeatParams b888{1, 1, 1, 8, 8, 8};
        const UnaryRepeatParams u88{1, 1, 8, 8};
        And<uint16_t, false>(scratch1, rank16.ReinterpretCast<uint16_t>(), c8000, MASK_PLACEHOLDER, reps16, bcast16);
        ShiftRight<int16_t, false>(scratch0, rank16, int16_t{15}, MASK_PLACEHOLDER, reps16, u88);
        PipeBarrier<PIPE_V>();
        Or<int16_t, false>(scratch0, scratch0, c1, MASK_PLACEHOLDER, reps16, bcast16);
        PipeBarrier<PIPE_V>();
        Mul<int16_t, false>(rank16, rank16, scratch0, MASK_PLACEHOLDER, reps16, b888);
        PipeBarrier<PIPE_V>();
        Or<uint16_t, false>(rank16.ReinterpretCast<uint16_t>(), rank16.ReinterpretCast<uint16_t>(),
                            scratch1, MASK_PLACEHOLDER, reps16, b888);
        PipeBarrier<PIPE_V>();
    }

    // Decodes int16_t rank16[0..n128-1] in-place -> IEEE-754 half bits.
    __aicore__ static inline void DecodeRank16InPlace(LocalTensor<int16_t> rank16,
                                                      LocalTensor<int16_t> scratch0, LocalTensor<uint16_t> scratch1,
                                                      LocalTensor<int16_t> c1, LocalTensor<uint16_t> c8000,
                                                      uint32_t count) {
        if (count == 0U) return;
        const uint8_t reps16 = static_cast<uint8_t>((count + 127U) >> 7);
        const BinaryRepeatParams bcast16{1, 1, 0, 8, 8, 0};
        const BinaryRepeatParams b888{1, 1, 1, 8, 8, 8};
        const UnaryRepeatParams u88{1, 1, 8, 8};
        ResetMask();
        And<uint16_t, false>(scratch1, rank16.ReinterpretCast<uint16_t>(), c8000, MASK_PLACEHOLDER, reps16, bcast16);
        ShiftRight<int16_t, false>(scratch0, rank16, int16_t{15}, MASK_PLACEHOLDER, reps16, u88);
        PipeBarrier<PIPE_V>();
        Or<int16_t, false>(scratch0, scratch0, c1, MASK_PLACEHOLDER, reps16, bcast16);
        PipeBarrier<PIPE_V>();
        Mul<int16_t, false>(rank16, rank16, scratch0, MASK_PLACEHOLDER, reps16, b888);
        PipeBarrier<PIPE_V>();
        Or<uint16_t, false>(rank16.ReinterpretCast<uint16_t>(), rank16.ReinterpretCast<uint16_t>(),
                            scratch1, MASK_PLACEHOLDER, reps16, b888);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ static inline void LoadHalfRows(LocalTensor<half> dst, GlobalTensor<half>& x,
                                               uint32_t rowStart, uint32_t rowCount, uint32_t cols) {
        const uint32_t offset = rowStart * cols;
        const uint32_t elems = rowCount * cols;
        if (((offset | elems) & 15U) == 0U) {
            DataCopy(dst, x[offset], elems);
        } else {
            DataCopyPad(dst, x[offset], DataCopyExtParams{1, elems * 2U, 0, 0, 0},
                        DataCopyPadExtParams<half>{false, 0, 0, static_cast<half>(0)});
        }
    }

    __aicore__ static inline void StoreHalfRows(GlobalTensor<half>& y, LocalTensor<half> src,
                                                uint32_t rowStart, uint32_t rowCount, uint32_t cols) {
        const uint32_t offset = rowStart * cols;
        const uint32_t elems = rowCount * cols;
        if (((offset | elems) & 15U) == 0U) {
            DataCopy(y[offset], src, elems);
        } else {
            DataCopyPad(y[offset], src, DataCopyExtParams{1, elems * 2U, 0, 0, 0});
        }
    }

    __aicore__ static inline void FoldRowsInPlace(LocalTensor<int32_t> buf, uint32_t rows, uint32_t cols) {
        uint32_t rem = rows;
        while (rem > 1U) {
            const uint32_t half = rem >> 1;
            const uint32_t odd = rem & 1U;
            Min(buf, buf, buf[(half + odd) * cols], half * cols);
            PipeBarrier<PIPE_V>();
            rem = half + odd;
        }
        ResetMask();
    }

    __aicore__ static inline void FoldNegZeroChunk(LocalTensor<int16_t> acc1024, LocalTensor<int16_t> raw16,
                                                   uint32_t elems) {
        const uint32_t full = elems & ~127U;
        for (uint32_t pos = 0U; pos < full; pos += 1024U) {
            const uint32_t cnt = (full - pos < 1024U) ? (full - pos) : 1024U;
            Min(acc1024, acc1024, raw16[pos], cnt);
            PipeBarrier<PIPE_V>();
        }
        if (elems > full) {
            Min(acc1024, acc1024, raw16[full], elems - full);
            PipeBarrier<PIPE_V>();
        }
        ResetMask();
    }

    __aicore__ static inline void PublishNegZeroFlag(LocalTensor<int16_t> acc1024,
                                                     GlobalTensor<int16_t>& scratch, uint32_t core) {
        for (uint32_t span = 512U; span >= 16U; span >>= 1) {
            Min(acc1024, acc1024, acc1024[span], span);
            PipeBarrier<PIPE_V>();
        }
        Sync<HardEvent::V_MTE3>();
        DataCopy(scratch[core * 16U], acc1024, 16U);
        Sync<HardEvent::MTE3_V>();
    }

    __aicore__ static inline bool ReadNegZeroFlag(LocalTensor<int16_t> tmpBuf,
                                                  GlobalTensor<int16_t>& scratch, uint32_t cores) {
        const uint32_t words = cores * 16U;
        const uint32_t aligned = ((words < 128U ? 128U : words) + 127U) & ~127U;
        Duplicate(tmpBuf, int16_t{0}, aligned);
        Sync<HardEvent::V_MTE2>();
        DataCopy(tmpBuf, scratch, words);
        Sync<HardEvent::MTE2_V>();
        for (uint32_t off = 128U; off < aligned; off += 128U) {
            Min(tmpBuf, tmpBuf, tmpBuf[off], 128U);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t span = 64U; span >= 16U; span >>= 1) {
            Min(tmpBuf, tmpBuf, tmpBuf[span], span);
            PipeBarrier<PIPE_V>();
        }
        Sync<HardEvent::V_S>();
        bool found = false;
        for (uint32_t k = 0U; k < 16U; ++k) {
            if (tmpBuf.GetValue(k) == int16_t{-32768}) {
                found = true;
                break;
            }
        }
        Sync<HardEvent::S_V>();
        ResetMask();
        return found;
    }

    __aicore__ static inline void RepairHalfNegZero(LocalTensor<half> outVal, LocalTensor<int32_t> idx32,
                                                    uint32_t count, uint32_t cols, uint32_t edges,
                                                    GlobalTensor<uint16_t>& srcBits,
                                                    LocalTensor<uint8_t> zeroMask) {
        const uint32_t aligned128 = (count + 127U) & ~127U;
        CompareScalar(zeroMask, outVal, static_cast<half>(0), CMPMODE::EQ, aligned128);
        Sync<HardEvent::V_S>();
        auto outBits = outVal.ReinterpretCast<uint16_t>();
        auto mask64 = zeroMask.ReinterpretCast<uint64_t>();
        const uint32_t words = (count + 63U) >> 6;
        bool modified = false;
        for (uint32_t w = 0U; w < words; ++w) {
            uint64_t bits = mask64.GetValue(w);
            const uint32_t base = w << 6;
            if (count - base < 64U) bits &= (uint64_t{1} << (count - base)) - 1ULL;
            while (bits) {
                const uint32_t lane = static_cast<uint32_t>(GetSFFValue<1>(bits));
                const uint32_t pos = base + lane;
                const uint32_t winRow = static_cast<uint32_t>(idx32.GetValue(pos));
                if (winRow < edges) {
                    outBits.SetValue(pos, srcBits.GetValue(winRow * cols + (pos & (cols - 1U))));
                    modified = true;
                }
                bits &= bits - 1ULL;
            }
        }
        if (modified) {
            Sync<HardEvent::S_V>();
            Sync<HardEvent::S_MTE3>();
        }
        ResetMask();
    }

    // Folds ratio contiguous S-row micro-blocks inside keys[0 .. ratio*S*cols-1] into micro[0 .. ratio*cols-1].
    __aicore__ static inline void FoldMacroMicros(LocalTensor<int32_t> micro, LocalTensor<int32_t> keys,
                                                  LocalTensor<int32_t> tmpA, LocalTensor<int32_t> tmpB,
                                                  uint32_t ratio, uint32_t sSize, uint32_t cols, uint32_t colShift) {
        const uint8_t rowBlks = static_cast<uint8_t>(cols >> 3);
        if (sSize == 1U) {
            DataCopy(micro, keys, ratio << colShift);
            PipeBarrier<PIPE_V>();
            return;
        }
        if (sSize == 2U) {
            const uint8_t pairBlks = static_cast<uint8_t>(rowBlks << 1);
            Copy(tmpA, keys, static_cast<uint64_t>(cols), static_cast<uint8_t>(ratio),
                 CopyRepeatParams{1, 1, rowBlks, pairBlks});
            Copy(tmpB, keys[cols], static_cast<uint64_t>(cols), static_cast<uint8_t>(ratio),
                 CopyRepeatParams{1, 1, rowBlks, pairBlks});
            ResetMask();
            PipeBarrier<PIPE_V>();
            Min(micro, tmpA, tmpB, ratio << colShift);
            ResetMask();
            PipeBarrier<PIPE_V>();
            return;
        }
        const uint8_t microBlks = static_cast<uint8_t>((sSize << colShift) >> 3);
        const BinaryRepeatParams mParams{1, 1, 1, microBlks, microBlks, microBlks};
        for (uint32_t half = sSize >> 1; half >= 1U; half >>= 1) {
            const uint32_t spanElems = half << colShift;
            if (spanElems >= 64U) {
                ResetMask();
                for (uint32_t off = 0U; off < spanElems; off += 64U) {
                    Min<int32_t, false>(keys[off], keys[off], keys[off + spanElems],
                                        MASK_PLACEHOLDER, static_cast<uint8_t>(ratio), mParams);
                }
            } else {
                Min(keys, keys, keys[spanElems], static_cast<uint64_t>(spanElems),
                    static_cast<uint8_t>(ratio), mParams);
            }
            PipeBarrier<PIPE_V>();
        }
        Copy(micro, keys, static_cast<uint64_t>(cols), static_cast<uint8_t>(ratio),
             CopyRepeatParams{1, 1, rowBlks, microBlks});
        ResetMask();
        PipeBarrier<PIPE_V>();
    }

    // Hillis-Steele inclusive prefix & suffix mins over ratio rows (ratio is power of 2).
    // Returns true if final outputs are in (preB, sufB), false if in (preA, sufA).
    __aicore__ static inline bool HillisSteelePreSuf(LocalTensor<int32_t> preA, LocalTensor<int32_t> preB,
                                                     LocalTensor<int32_t> sufA, LocalTensor<int32_t> sufB,
                                                     LocalTensor<int32_t> micro, uint32_t ratio, uint32_t cols) {
        const uint32_t total = ratio * cols;
        DataCopy(preA, micro, total);
        DataCopy(sufA, micro, total);
        PipeBarrier<PIPE_V>();
        auto pSrc = preA, pDst = preB;
        auto sSrc = sufA, sDst = sufB;
        uint32_t steps = 0U;
        for (uint32_t step = 1U; step < ratio; step <<= 1) {
            const uint32_t copyElems = step * cols;
            const uint32_t mergeElems = total - copyElems;
            DataCopy(pDst, pSrc, copyElems);
            Min(pDst[copyElems], pSrc[copyElems], pSrc, mergeElems);
            Min(sDst, sSrc, sSrc[copyElems], mergeElems);
            DataCopy(sDst[mergeElems], sSrc[mergeElems], copyElems);
            PipeBarrier<PIPE_V>();
            auto pt = pSrc; pSrc = pDst; pDst = pt;
            auto st = sSrc; sSrc = sDst; sDst = st;
            ++steps;
        }
        ResetMask();
        return (steps & 1U) != 0U;
    }

    // Builds flat UB sparse table in-place starting from leaves at st[0 .. numBlocks*cols - 1].
    __aicore__ static inline void BuildFlatSparseTable(LocalTensor<int32_t> st, uint32_t numBlocks, uint32_t cols) {
        uint32_t prev = 0U, next = numBlocks;
        for (uint32_t w = 2U; w <= numBlocks; w <<= 1) {
            const uint32_t valid = numBlocks - w + 1U;
            Min(st[next * cols], st[prev * cols], st[(prev + (w >> 1)) * cols], valid * cols);
            PipeBarrier<PIPE_V>();
            prev = next;
            next += valid;
        }
        ResetMask();
    }
};

// ===================================================================================================
// PATH = 5 (COLS=16, S=16), PATH = 10 (COLS=32, S=4), PATH = 9 (COLS=64, S=16):
// 100% Bare-CCE + Zero-TPipe (<14 KB ELF each!) 1-Pass G-Group S-Subblock grpPre/grpSuf + Pure-UB upperST +
// 32-bit Packed-Int32 Keys + BATCH_OUT=8 (4+4 DRIP-AFTER-V) + 1-cycle vor (Zero copy_ubuf_to_ubuf!) +
// Native vmin<half> Phase-3b Raw Fold + DEC_ELEMS=2048 & Barrier-#2-Shadow Pre-Cast ArgOut!
// ===================================================================================================
template <uint32_t COLS, uint32_t S_SHIFT_IN>
class Fp16GroupCompactKernel {
    static constexpr uint32_t COL_SHIFT = (COLS == 16U) ? 4U : ((COLS == 32U) ? 5U : 6U);
    static constexpr uint32_t S_SHIFT = (COLS == 64U) ? 3U : S_SHIFT_IN;
    static constexpr uint32_t S = 1U << S_SHIFT;
    static constexpr uint32_t BLOCK_ELEMS = S * COLS;
    static constexpr uint32_t SLAB_SUBS = (COLS == 64U) ? 16U : ((BLOCK_ELEMS == 128U) ? 32U : 16U);
    static constexpr uint32_t SLAB_ELEMS = SLAB_SUBS * BLOCK_ELEMS;
    static constexpr uint32_t SLAB_BYTES = SLAB_ELEMS * sizeof(half);
    static constexpr uint32_t ROW_BYTES = COLS * sizeof(int32_t);
    static constexpr uint32_t ROW_BLKS_I32 = COLS >> 3;  // 32B blocks per int32 row (2, 4, 8)
    static constexpr uint32_t ROW_BLKS_H16 = COLS >> 4;  // 32B blocks per half row (1, 2, 4)
    static constexpr uint32_t BATCH_OUT = 8U;
    static constexpr uint32_t DRIP = 4U;
    static constexpr uint32_t MISS_STRIDE = (COLS == 64U) ? 64U : 32U;
    static constexpr uint32_t DEC_ELEMS = 2048U;
    static constexpr uint32_t FLAG_L = 1U << 31;
    static constexpr uint32_t FLAG_R = 1U << 30;
    static constexpr uint32_t FLAG_MERGE = 1U << 29;
    static constexpr uint32_t FLAG_RAWONLY = 1U << 28;
    static constexpr uint32_t ROW_MASK = 0xffffU;
    static constexpr uint32_t P3_WORK_BYTES = 45056U; // 44 KB

    // Persistent tail inside P3Work [40960 .. 44544) -> keeps C++ stack <= 3.1 KB (< 4 KB cliff!)
    static constexpr uint32_t OFF_W_SAMEROWS = 40960U;  // 256 * 2 B = 512 B
    static constexpr uint32_t OFF_W_FAILITEMS = 41472U; // 256 * 4 B = 1024 B
    static constexpr uint32_t OFF_W_VERMASKS = 42496U;  // 64 * 32 B = 2048 B

    // Persistent header [0 .. 2560):
    static constexpr uint32_t OFF_C7FFF = 0U;
    static constexpr uint32_t OFF_C1 = 256U;
    static constexpr uint32_t OFF_C8000 = 512U;
    static constexpr uint32_t OFF_CFFFF32 = 768U;
    static constexpr uint32_t OFF_SENT16 = 1024U;
    static constexpr uint32_t OFF_CMPADDR = 1280U;
    static constexpr uint32_t OFF_MASK0 = 1536U;   // 1024 B
    static constexpr uint32_t OFF_PTRS = 2560U;

    __ubuf__ uint32_t* cmpMaskPtr0 = nullptr;
    __ubuf__ uint32_t* cmpMaskPtr1 = nullptr;

    uint32_t numBlocks = 0U;
    uint32_t groupBlocks = 0U;
    uint32_t numGroups = 0U;
    uint64_t invMgMul64 = 0ULL;
    uint32_t upperEntries = 0U;
    uint32_t protectedArgRows = 0U;
    uint32_t workBase = 0U;
    uint32_t offPtrF = 0U;
    uint32_t offUpper = 0U;
    uint32_t offStaged = 0U;
    uint32_t offP3Work = 0U;

    __aicore__ static inline uint32_t UbOff(const __ubuf__ void* p) {
        return static_cast<uint32_t>(reinterpret_cast<uint64_t>(p));
    }

    __aicore__ static inline void Mask64() {
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    }

    __aicore__ static inline void Mask128() {
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    }

    // Sets mask for 1 int32 key row viewed as int16 (COLS*2 int16s: 32, 64, or 128)
    __aicore__ static inline void MaskKeyRow16() {
        if constexpr (COLS == 64U) Mask128();
        else if constexpr (COLS == 32U) Mask64();
        else set_vector_mask(0ULL, 0xFFFFFFFFULL);
    }

    // 1-cycle PIPE_V bit-exact key row copy (caller must have MaskKeyRow16() active!)
    __aicore__ static inline void CopyKeyRowV(__ubuf__ int32_t* dst, const __ubuf__ int32_t* src) {
        auto* d = reinterpret_cast<__ubuf__ int16_t*>(dst);
        auto* s = const_cast<__ubuf__ int16_t*>(reinterpret_cast<const __ubuf__ int16_t*>(src));
        vor(d, s, s, 1, 1, 1, 1, 8, 8, 8);
    }

    __aicore__ static inline void CopyKeyRowSafe(__ubuf__ int32_t* dst, const __ubuf__ int32_t* src) {
        MaskKeyRow16();
        CopyKeyRowV(dst, src);
    }

    __aicore__ inline uint32_t GroupOf(uint32_t blk) const {
        return (groupBlocks <= 1U) ? blk : static_cast<uint32_t>((static_cast<uint64_t>(blk) * invMgMul64) >> 32);
    }

    __aicore__ static inline void ChunkedMinI32(__ubuf__ int32_t* dst, __ubuf__ int32_t* src0,
                                                __ubuf__ int32_t* src1, uint32_t count) {
        #pragma unroll(1)
        for (uint32_t off = 0U; off < count; off += 8192U) {
            const uint32_t n = (count - off < 8192U) ? (count - off) : 8192U;
            const uint32_t full64 = n & ~63U;
            if (full64) {
                Mask64();
                vmin(dst + off, src0 + off, src1 + off, static_cast<uint8_t>(full64 >> 6), 1, 1, 1, 8, 8, 8);
            }
            if (n > full64) {
                set_vector_mask(0ULL, (uint64_t{1} << (n - full64)) - 1ULL);
                vmin(dst + off + full64, src0 + off + full64, src1 + off + full64, 1, 1, 1, 1, 8, 8, 8);
            }
        }
        Mask64();
    }

    __aicore__ static inline void ChunkedCopyI32V(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, uint32_t count) {
        const uint32_t n16 = count << 1; // int16 count
        auto* d = reinterpret_cast<__ubuf__ int16_t*>(dst);
        auto* s = reinterpret_cast<__ubuf__ int16_t*>(src);
        #pragma unroll(1)
        for (uint32_t off = 0U; off < n16; off += 16384U) {
            const uint32_t n = (n16 - off < 16384U) ? (n16 - off) : 16384U;
            const uint32_t f128 = n & ~127U;
            if (f128) {
                Mask128();
                vor(d + off, s + off, s + off, static_cast<uint8_t>(f128 >> 7), 1, 1, 1, 8, 8, 8);
            }
            if (n > f128) {
                const uint32_t t = n - f128;
                if (t <= 64U) set_vector_mask(0ULL, (t == 64U) ? ~0ULL : ((uint64_t{1} << t) - 1ULL));
                else set_vector_mask((uint64_t{1} << (t - 64U)) - 1ULL, ~0ULL);
                vor(d + off + f128, s + off + f128, s + off + f128, 1, 1, 1, 1, 8, 8, 8);
            }
        }
        Mask64();
    }

    __aicore__ static inline void EncodeHalfKeysRaw(__ubuf__ int32_t* keys, __ubuf__ int32_t* work,
                                                    __ubuf__ int16_t* raw16, __ubuf__ int32_t* rowIdx,
                                                    __ubuf__ int16_t* c7fff, __ubuf__ int16_t* c1,
                                                    uint32_t n64) {
        const uint8_t reps64 = static_cast<uint8_t>(n64 >> 6);
        const uint8_t reps16 = static_cast<uint8_t>((n64 + 127U) >> 7);
        auto* mag16 = reinterpret_cast<__ubuf__ int16_t*>(keys);
        auto* sign16 = reinterpret_cast<__ubuf__ int16_t*>(work);
        auto* workF = reinterpret_cast<__ubuf__ float*>(work);
        Mask128();
        vand(mag16, raw16, c7fff, reps16, 1, 1, 1, 8, 8, 0);
        vshr(sign16, raw16, int32_t{15}, reps16, 1, 1, 8, 8, false);
        pipe_barrier(PIPE_V);
        vor(sign16, sign16, c1, reps16, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vmul(mag16, mag16, sign16, reps16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        Mask64();
        vconv_s162f32(workF, mag16, reps64, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vadds(workF, workF, 8454144.0f, reps64, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vshl(reinterpret_cast<__ubuf__ uint32_t*>(keys), reinterpret_cast<__ubuf__ uint32_t*>(work),
             uint32_t{16}, reps64, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(keys, keys, rowIdx, reps64, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    __aicore__ static inline void DecodeKeysToHalfRaw(__ubuf__ half* outVal, __ubuf__ int32_t* keys,
                                                      __ubuf__ uint32_t* oddByteOff,
                                                      __ubuf__ int16_t* s0, __ubuf__ uint16_t* s1,
                                                      __ubuf__ int16_t* c1, __ubuf__ uint16_t* c8000,
                                                      uint32_t n64) {
        const uint8_t reps16 = static_cast<uint8_t>((n64 + 127U) >> 7);
        auto* rank16 = reinterpret_cast<__ubuf__ int16_t*>(outVal);
        auto* rankU16 = reinterpret_cast<__ubuf__ uint16_t*>(outVal);
        Mask128();
        vgather(rankU16, oddByteOff, UbOff(keys), 8, reps16);
        pipe_barrier(PIPE_V);
        vand(s1, rankU16, c8000, reps16, 1, 1, 1, 8, 8, 0);
        vshr(s0, rank16, int32_t{15}, reps16, 1, 1, 8, 8, false);
        pipe_barrier(PIPE_V);
        vor(s0, s0, c1, reps16, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vmul(rank16, rank16, s0, reps16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vor(rankU16, rankU16, s1, reps16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    __aicore__ static inline void FoldRowsInPlaceRaw(__ubuf__ int32_t* buf, uint32_t rows) {
        uint32_t rem = rows;
        #pragma unroll(1)
        while (rem > 1U) {
            const uint32_t h = rem >> 1;
            const uint32_t odd = rem & 1U;
            ChunkedMinI32(buf, buf, buf + ((h + odd) << COL_SHIFT), h << COL_SHIFT);
            pipe_barrier(PIPE_V);
            rem = h + odd;
        }
    }

    __aicore__ static inline void BuildStepSeqRaw(__ubuf__ int32_t* dst, uint32_t aligned64,
                                                  int32_t start, int32_t step) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        #pragma unroll(1)
        for (uint32_t i = 0U; i < 8U; ++i) dst[i] = start + static_cast<int32_t>(i) * step;
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        set_vector_mask(0ULL, 0xFFULL);
        vadds(dst + 8U, dst, 8 * step, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(dst + 16U, dst, 16 * step, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(dst + 32U, dst, 32 * step, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        Mask64();
        #pragma unroll(1)
        for (uint32_t span = 64U; span < aligned64; span <<= 1) {
            const uint32_t cnt = (aligned64 - span < span) ? (aligned64 - span) : span;
            vadds(dst + span, dst, static_cast<int32_t>(span) * step,
                  static_cast<uint8_t>(cnt >> 6), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ inline void PublishPhase1(__ubuf__ uint8_t* ub, const __gm__ half* xGm,
                                         __gm__ int32_t* gmPre, __gm__ int32_t* gmSuf,
                                         __gm__ int32_t* gmLeaf, __gm__ int32_t* gmTot,
                                         __gm__ int16_t* gmNegZ, uint32_t edges, uint32_t core) {
        const uint32_t gStartBlk = core * groupBlocks;
        const uint32_t gBlks = (gStartBlk < numBlocks)
            ? ((numBlocks - gStartBlk < groupBlocks) ? (numBlocks - gStartBlk) : groupBlocks) : 0U;
        auto* c7fff = reinterpret_cast<__ubuf__ int16_t*>(ub + OFF_C7FFF);
        auto* c1 = reinterpret_cast<__ubuf__ int16_t*>(ub + OFF_C1);
        auto* sent16 = reinterpret_cast<__ubuf__ int16_t*>(ub + OFF_SENT16);
        auto* mask = ub + OFF_MASK0;

        if (gBlks == 0U) {
            auto* nzZero = reinterpret_cast<__ubuf__ int16_t*>(ub + workBase);
            set_vector_mask(0ULL, 0xFFFFULL);
            vector_dup(nzZero, int16_t{0}, 1, 1, 1, 8, 0);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(gmNegZ + (core << 4), nzZero, 0, 1, 1, 0, 0);
            pipe_barrier(PIPE_MTE3);
            ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            return;
        }

        const uint32_t grpBytes = Fp16PackOps::Align256((groupBlocks << COL_SHIFT) * sizeof(int32_t));
        uint32_t u = workBase;
        auto* rowIdx16 = reinterpret_cast<__ubuf__ int16_t*>(ub + u); u += SLAB_BYTES;
        auto* srcBank0 = reinterpret_cast<__ubuf__ half*>(ub + u); u += SLAB_BYTES;
        auto* srcBank1 = reinterpret_cast<__ubuf__ half*>(ub + u); u += SLAB_BYTES;
        u += ((u & 256U) == (workBase & 256U)) ? 256U : 0U;
        auto* minTmp = reinterpret_cast<__ubuf__ half*>(ub + u); u += (SLAB_BYTES >> 1);
        // Stagger sel16 opposite rowIdx16 (%512) to eliminate UB bank conflict on 64-rep vsel!
        u += ((u & 256U) == (workBase & 256U)) ? 256U : 0U;
        auto* sel16 = reinterpret_cast<__ubuf__ int16_t*>(ub + u); u += SLAB_BYTES;
        auto* minRep = reinterpret_cast<__ubuf__ half*>(ub + u);
        u += Fp16PackOps::Align256(SLAB_SUBS * 128U * sizeof(half));
        const uint32_t maxOutElems = Fp16PackOps::Align64(SLAB_SUBS << COL_SHIFT);
        const uint32_t outStride2 = Fp16PackOps::Align256(maxOutElems * sizeof(half)) + 256U;
        const uint32_t outStride4 = Fp16PackOps::Align256(maxOutElems * sizeof(int32_t)) + 256U;
        auto* vPacked = reinterpret_cast<__ubuf__ half*>(ub + u); u += outStride2;
        auto* iPacked = reinterpret_cast<__ubuf__ int16_t*>(ub + u); u += outStride2;
        auto* rowF = reinterpret_cast<__ubuf__ float*>(ub + u); u += outStride4;
        auto* rowI32 = reinterpret_cast<__ubuf__ int32_t*>(ub + u); u += outStride4;
        auto* packKeys = reinterpret_cast<__ubuf__ int32_t*>(ub + u); u += outStride4;
        auto* packWork = reinterpret_cast<__ubuf__ int32_t*>(ub + u); u += outStride4;
        auto* negZeroAcc = reinterpret_cast<__ubuf__ int16_t*>(ub + u); u += 4096U; // 2048 int16 -> halves barriers!
        const uint32_t minLeavesOff = workBase + 2U * grpBytes + 512U;
        uint32_t leavesOff = (u > minLeavesOff) ? u : minLeavesOff;
        if ((leavesOff & 256U) == (workBase & 256U)) leavesOff += 256U;
        auto* leavesKey = reinterpret_cast<__ubuf__ int32_t*>(ub + leavesOff);

        // Launch slab 0 cold HBM load immediately!
        {
            const uint32_t g0 = (gBlks < SLAB_SUBS) ? gBlks : SLAB_SUBS;
            const uint32_t r0 = gStartBlk << S_SHIFT;
            const uint32_t v0 = (edges - r0 < (g0 << S_SHIFT)) ? (edges - r0) : (g0 << S_SHIFT);
            copy_gm_to_ubuf(srcBank0, const_cast<__gm__ half*>(xGm + (r0 << COL_SHIFT)),
                            0, 1, static_cast<uint16_t>(v0 * ROW_BLKS_H16), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }

        // Overlapped with slab 0 HBM read: init negZeroAcc (2048 int16) & build rowIdx16!
        Mask128();
        vector_dup(negZeroAcc, int16_t{0}, 16, 1, 1, 8, 0);
        if constexpr (COLS == 64U) {
            Mask64();
            vector_dup(rowIdx16, int16_t{0}, 1, 1, 1, 8, 0);
            vector_dup(rowIdx16 + 64U, int16_t{1}, 1, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            Mask128();
            #pragma unroll(1)
            for (uint32_t r = 2U; r < 128U; r <<= 1) {
                vadds(rowIdx16 + (r << 6), rowIdx16, static_cast<int16_t>(r),
                      static_cast<uint8_t>(r >> 1), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
        } else if constexpr (BLOCK_ELEMS == 128U) {
            constexpr uint32_t totalR = SLAB_ELEMS >> COL_SHIFT;
            constexpr uint32_t initR = 128U >> COL_SHIFT;
            set_vector_mask(0ULL, (uint64_t{1} << COLS) - 1ULL);
            #pragma unroll(1)
            for (uint32_t r = 0U; r < initR; ++r) {
                vector_dup(rowIdx16 + (r << COL_SHIFT), static_cast<int16_t>(r), 1, 1, 1, 8, 0);
            }
            pipe_barrier(PIPE_V);
            Mask128();
            #pragma unroll(1)
            for (uint32_t r = initR; r < totalR; r <<= 1) {
                const uint32_t cnt = r << COL_SHIFT;
                vadds(rowIdx16 + cnt, rowIdx16, static_cast<int16_t>(r),
                      static_cast<uint8_t>(cnt >> 7), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
        } else {
            constexpr uint32_t halfR = 128U >> COL_SHIFT;
            set_vector_mask(0ULL, (uint64_t{1} << COLS) - 1ULL);
            #pragma unroll(1)
            for (uint32_t r = 0U; r < halfR; ++r) {
                vector_dup(rowIdx16 + (r << COL_SHIFT), static_cast<int16_t>(r), 1, 1, 1, 8, 0);
            }
            pipe_barrier(PIPE_V);
            Mask128();
            #pragma unroll(1)
            for (uint32_t g = 1U; g < SLAB_SUBS; g <<= 1) {
                vadds(rowIdx16 + (g << 7), rowIdx16, static_cast<int16_t>(g << S_SHIFT),
                      static_cast<uint8_t>(g), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
            vadds(rowIdx16 + (SLAB_SUBS << 7), rowIdx16, static_cast<int16_t>(halfR),
                  static_cast<uint8_t>(SLAB_SUBS), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }

        bool needWaitV2Mte2[2] = {false, false};
        uint32_t curBank = 0U;
        #pragma unroll(1)
        for (uint32_t s = 0U; s < gBlks; s += SLAB_SUBS) {
            const uint32_t gCnt = (gBlks - s < SLAB_SUBS) ? (gBlks - s) : SLAB_SUBS;
            const uint32_t b = curBank;
            const event_t evt = b ? EVENT_ID2 : EVENT_ID1;
            wait_flag(PIPE_MTE2, PIPE_V, evt);

            if (s + SLAB_SUBS < gBlks) {
                const uint32_t nb = b ^ 1U;
                const event_t nEvt = nb ? EVENT_ID2 : EVENT_ID1;
                if (needWaitV2Mte2[nb]) {
                    wait_flag(PIPE_V, PIPE_MTE2, nEvt);
                    needWaitV2Mte2[nb] = false;
                }
                const uint32_t ng = (gBlks - (s + SLAB_SUBS) < SLAB_SUBS) ? (gBlks - (s + SLAB_SUBS)) : SLAB_SUBS;
                const uint32_t nr = (gStartBlk + s + SLAB_SUBS) << S_SHIFT;
                const uint32_t nv = (edges - nr < (ng << S_SHIFT)) ? (edges - nr) : (ng << S_SHIFT);
                copy_gm_to_ubuf(nb ? srcBank1 : srcBank0, const_cast<__gm__ half*>(xGm + (nr << COL_SHIFT)),
                                0, 1, static_cast<uint16_t>(nv * ROW_BLKS_H16), 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, nEvt);
            }

            auto* cur = b ? srcBank1 : srcBank0;
            const uint32_t baseRow = (gStartBlk + s) << S_SHIFT;
            const uint32_t totalRows = gCnt << S_SHIFT;
            const uint32_t validRaw = (edges - baseRow < totalRows) ? (edges - baseRow) : totalRows;

            // Fast -0.0 detector (2048-wide int16 min -> halves barriers vs 1024-wide!)
            {
                auto* cur16 = reinterpret_cast<__ubuf__ int16_t*>(cur);
                const uint32_t vEl = validRaw << COL_SHIFT;
                const uint32_t full2k = vEl & ~2047U;
                Mask128();
                #pragma unroll(1)
                for (uint32_t p = 0U; p < full2k; p += 2048U) {
                    vmin(negZeroAcc, negZeroAcc, cur16 + p, 16, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                if (vEl > full2k) {
                    const uint32_t rem = vEl - full2k;
                    const uint32_t r128 = rem >> 7;
                    const uint32_t t128 = rem & 127U;
                    if (r128) vmin(negZeroAcc, negZeroAcc, cur16 + full2k, static_cast<uint8_t>(r128), 1, 1, 1, 8, 8, 8);
                    if (t128) {
                        if (t128 <= 64U) set_vector_mask(0ULL, (uint64_t{1} << t128) - 1ULL);
                        else set_vector_mask((uint64_t{1} << (t128 - 64U)) - 1ULL, ~0ULL);
                        vmin(negZeroAcc, negZeroAcc, cur16 + full2k + (r128 << 7), 1, 1, 1, 1, 8, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                }
            }

            if (validRaw < totalRows) {
                const uint32_t padEl = (totalRows - validRaw) << COL_SHIFT;
                auto* padP = reinterpret_cast<__ubuf__ uint16_t*>(cur) + (validRaw << COL_SHIFT);
                const uint32_t full128 = padEl >> 7;
                const uint32_t tail128 = padEl & 127U;
                Mask128();
                if (full128) vector_dup(padP, uint16_t{0x7c00U}, static_cast<uint8_t>(full128), 1, 1, 8, 0);
                if (tail128) {
                    if (tail128 <= 64U) set_vector_mask(0ULL, (uint64_t{1} << tail128) - 1ULL);
                    else set_vector_mask((uint64_t{1} << (tail128 - 64U)) - 1ULL, ~0ULL);
                    vector_dup(padP + (full128 << 7), uint16_t{0x7c00U}, 1, 1, 1, 8, 0);
                }
                pipe_barrier(PIPE_V);
            }

            const auto gReps = static_cast<uint8_t>(gCnt);
            Mask128();
            if constexpr (COLS == 64U) {
                // S = 8 (4 repeats of 128 halfs per block, SLAB_SUBS = 16 -> exact 1024B mask!)
                auto* tmpH2 = reinterpret_cast<__ubuf__ half*>(sel16);
                vmin(minTmp, cur, cur + 128U, static_cast<uint8_t>(gCnt << 1), 1, 1, 1, 8, 16, 16);
                pipe_barrier(PIPE_V);
                vmin(tmpH2, minTmp, minTmp + 128U, gReps, 1, 1, 1, 8, 16, 16);
                pipe_barrier(PIPE_V);
                Mask64();
                vmin(minRep, tmpH2, tmpH2 + 64U, gReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vor(reinterpret_cast<__ubuf__ int16_t*>(minRep + 64U),
                    reinterpret_cast<__ubuf__ int16_t*>(minRep),
                    reinterpret_cast<__ubuf__ int16_t*>(minRep), gReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                Mask128();
                #pragma unroll(1)
                for (uint32_t g = 0U; g < gCnt; ++g) {
                    vcmpv_eq(mask + (g << 6), cur + (g << 9), minRep + (g << 7), 4, 1, 1, 1, 8, 8, 0);
                }
                set_flag(PIPE_V, PIPE_MTE2, evt);
                needWaitV2Mte2[b] = true;
                pipe_barrier(PIPE_V);

                vsel(reinterpret_cast<__ubuf__ half*>(sel16),
                     reinterpret_cast<__ubuf__ half*>(rowIdx16),
                     reinterpret_cast<__ubuf__ half*>(sent16),
                     static_cast<uint8_t>(gCnt << 2), 1, 1, 1, 8, 8, 0, uint8_t{2});
                pipe_barrier(PIPE_V);

                auto* minTmp16 = reinterpret_cast<__ubuf__ int16_t*>(minTmp);
                vmin(minTmp16, sel16, sel16 + 128U, static_cast<uint8_t>(gCnt << 1), 1, 1, 1, 8, 16, 16);
                pipe_barrier(PIPE_V);
                vmin(sel16, minTmp16, minTmp16 + 128U, gReps, 1, 1, 1, 8, 16, 16);
                pipe_barrier(PIPE_V);
                Mask64();
                vmin(iPacked, sel16, sel16 + 64U, gReps, 1, 1, 1, 4, 8, 8);
                vor(reinterpret_cast<__ubuf__ int16_t*>(vPacked),
                    reinterpret_cast<__ubuf__ int16_t*>(minRep),
                    reinterpret_cast<__ubuf__ int16_t*>(minRep), gReps, 1, 1, 1, 4, 8, 8);
                pipe_barrier(PIPE_V);
            } else if constexpr (BLOCK_ELEMS == 128U) {
                Mask64();
                vmin(minRep, cur, cur + 64U, gReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFULL);
                vmin(minRep, minRep, minRep + 32U, gReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                if constexpr (COLS == 16U) {
                    set_vector_mask(0ULL, 0xFFFFULL);
                    vmin(minRep, minRep, minRep + 16U, gReps, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vor(reinterpret_cast<__ubuf__ int16_t*>(minRep + 16U),
                        reinterpret_cast<__ubuf__ int16_t*>(minRep),
                        reinterpret_cast<__ubuf__ int16_t*>(minRep), gReps, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                set_vector_mask(0ULL, 0xFFFFFFFFULL);
                vor(reinterpret_cast<__ubuf__ int16_t*>(minRep + 32U),
                    reinterpret_cast<__ubuf__ int16_t*>(minRep),
                    reinterpret_cast<__ubuf__ int16_t*>(minRep), gReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                Mask64();
                vor(reinterpret_cast<__ubuf__ int16_t*>(minRep + 64U),
                    reinterpret_cast<__ubuf__ int16_t*>(minRep),
                    reinterpret_cast<__ubuf__ int16_t*>(minRep), gReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                Mask128();
                vcmpv_eq(mask, cur, minRep, gReps, 1, 1, 1, 8, 8, 8);
                set_flag(PIPE_V, PIPE_MTE2, evt);
                needWaitV2Mte2[b] = true;
                pipe_barrier(PIPE_V);

                vsel(reinterpret_cast<__ubuf__ half*>(sel16),
                     reinterpret_cast<__ubuf__ half*>(rowIdx16),
                     reinterpret_cast<__ubuf__ half*>(sent16), gReps, 1, 1, 1, 8, 8, 0, uint8_t{2});
                pipe_barrier(PIPE_V);

                Mask64();
                vmin(sel16, sel16, sel16 + 64U, gReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFULL);
                vmin(sel16, sel16, sel16 + 32U, gReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                if constexpr (COLS == 16U) {
                    set_vector_mask(0ULL, 0xFFFFULL);
                    vmin(sel16, sel16, sel16 + 16U, gReps, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                set_vector_mask(0ULL, (uint64_t{1} << COLS) - 1ULL);
                vor(reinterpret_cast<__ubuf__ int16_t*>(vPacked),
                    reinterpret_cast<__ubuf__ int16_t*>(minRep),
                    reinterpret_cast<__ubuf__ int16_t*>(minRep), gReps, 1, 1, 1, ROW_BLKS_H16, 8, 8);
                vor(iPacked, sel16, sel16, gReps, 1, 1, 1, ROW_BLKS_H16, 8, 8);
                pipe_barrier(PIPE_V);
            } else {
                // BLOCK_ELEMS == 256 (U1: COLS=16, S=16, SLAB_SUBS=16)
                vmin(minRep, cur, cur + 128U, gReps, 1, 1, 1, 8, 16, 16);
                pipe_barrier(PIPE_V);
                Mask64();
                vmin(minRep, minRep, minRep + 64U, gReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFULL);
                vmin(minRep, minRep, minRep + 32U, gReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                if constexpr (COLS == 16U) {
                    set_vector_mask(0ULL, 0xFFFFULL);
                    vmin(minRep, minRep, minRep + 16U, gReps, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vor(reinterpret_cast<__ubuf__ int16_t*>(minRep + 16U),
                        reinterpret_cast<__ubuf__ int16_t*>(minRep),
                        reinterpret_cast<__ubuf__ int16_t*>(minRep), gReps, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                set_vector_mask(0ULL, 0xFFFFFFFFULL);
                vor(reinterpret_cast<__ubuf__ int16_t*>(minRep + 32U),
                    reinterpret_cast<__ubuf__ int16_t*>(minRep),
                    reinterpret_cast<__ubuf__ int16_t*>(minRep), gReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                Mask64();
                vor(reinterpret_cast<__ubuf__ int16_t*>(minRep + 64U),
                    reinterpret_cast<__ubuf__ int16_t*>(minRep),
                    reinterpret_cast<__ubuf__ int16_t*>(minRep), gReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                Mask128();
                vcmpv_eq(mask, cur, minRep, gReps, 1, 1, 1, 8, 16, 8);
                vcmpv_eq(mask + 256U, cur + 128U, minRep, gReps, 1, 1, 1, 8, 16, 8);
                set_flag(PIPE_V, PIPE_MTE2, evt);
                needWaitV2Mte2[b] = true;
                pipe_barrier(PIPE_V);

                vsel(reinterpret_cast<__ubuf__ half*>(sel16),
                     reinterpret_cast<__ubuf__ half*>(rowIdx16),
                     reinterpret_cast<__ubuf__ half*>(sent16), gReps, 1, 1, 1, 8, 8, 0, uint8_t{2});
                set_cmpmask(cmpMaskPtr1);
                pipe_barrier(PIPE_V);
                vsel(reinterpret_cast<__ubuf__ half*>(sel16 + (SLAB_SUBS << 7)),
                     reinterpret_cast<__ubuf__ half*>(rowIdx16 + (SLAB_SUBS << 7)),
                     reinterpret_cast<__ubuf__ half*>(sent16), gReps, 1, 1, 1, 8, 8, 0, uint8_t{2});
                set_cmpmask(cmpMaskPtr0);
                pipe_barrier(PIPE_V);

                vmin(sel16, sel16, sel16 + (SLAB_SUBS << 7), gReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                Mask64();
                vmin(sel16, sel16, sel16 + 64U, gReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFULL);
                vmin(sel16, sel16, sel16 + 32U, gReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                if constexpr (COLS == 16U) {
                    set_vector_mask(0ULL, 0xFFFFULL);
                    vmin(sel16, sel16, sel16 + 16U, gReps, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                set_vector_mask(0ULL, (uint64_t{1} << COLS) - 1ULL);
                vor(reinterpret_cast<__ubuf__ int16_t*>(vPacked),
                    reinterpret_cast<__ubuf__ int16_t*>(minRep),
                    reinterpret_cast<__ubuf__ int16_t*>(minRep), gReps, 1, 1, 1, ROW_BLKS_H16, 8, 8);
                vor(iPacked, sel16, sel16, gReps, 1, 1, 1, ROW_BLKS_H16, 8, 8);
                pipe_barrier(PIPE_V);
            }

            const uint32_t outElems = gCnt << COL_SHIFT;
            const uint32_t outN64 = Fp16PackOps::Align64(outElems);
            const auto reps64 = static_cast<uint8_t>(outN64 >> 6);
            Mask64();
            vconv_s162f32(rowF, iPacked, reps64, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            vconv_f322s32f(rowI32, rowF, reps64, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(rowI32, rowI32, static_cast<int32_t>(baseRow), reps64, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            if constexpr (COLS == 64U) {
                EncodeHalfKeysRaw(leavesKey + (s << COL_SHIFT), packWork, reinterpret_cast<__ubuf__ int16_t*>(vPacked),
                                  rowI32, c7fff, c1, outN64);
            } else {
                EncodeHalfKeysRaw(packKeys, packWork, reinterpret_cast<__ubuf__ int16_t*>(vPacked),
                                  rowI32, c7fff, c1, outN64);
                ChunkedCopyI32V(leavesKey + (s << COL_SHIFT), packKeys, outElems);
                pipe_barrier(PIPE_V);
            }
            curBank ^= 1U;
        }
        if (needWaitV2Mte2[0]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        if (needWaitV2Mte2[1]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);

        // Reduce negZeroAcc (2048 -> 16 int16s) & publish gmSubLeaf + gmNegZero!
        Mask128();
        vmin(negZeroAcc, negZeroAcc, negZeroAcc + 1024U, 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmin(negZeroAcc, negZeroAcc, negZeroAcc + 512U, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmin(negZeroAcc, negZeroAcc, negZeroAcc + 256U, 2, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmin(negZeroAcc, negZeroAcc, negZeroAcc + 128U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        Mask64();
        vmin(negZeroAcc, negZeroAcc, negZeroAcc + 64U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vmin(negZeroAcc, negZeroAcc, negZeroAcc + 32U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFULL);
        vmin(negZeroAcc, negZeroAcc, negZeroAcc + 16U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        Mask64();

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(gmLeaf + (gStartBlk << COL_SHIFT), leavesKey, 0, 1,
                        static_cast<uint16_t>(gBlks * ROW_BLKS_I32), 0, 0);
        copy_ubuf_to_gm(gmNegZ + (core << 4), negZeroAcc, 0, 1, 1, 0, 0);

        // Phase 1b: Pure vmin<int32_t> + 1-cycle vor Hillis-Steele grpPre & grpSuf (overlaps gmPre MTE3 with dir=1 step 0!)
        const uint32_t hsBOff = workBase + grpBytes + (((workBase + grpBytes) & 256U) == (workBase & 256U) ? 256U : 0U);
        auto* hsA = reinterpret_cast<__ubuf__ int32_t*>(ub + workBase);
        auto* hsB = reinterpret_cast<__ubuf__ int32_t*>(ub + hsBOff);
        __ubuf__ int32_t* preDrainBuf = nullptr;
        bool pendingPreMte3 = false;

        #pragma unroll(1)
        for (uint32_t dir = 0U; dir < 2U; ++dir) {
            __ubuf__ int32_t* cur = leavesKey;
            if (gBlks > 1U) {
                __ubuf__ int32_t* dst = (dir == 1U && preDrainBuf == hsA) ? hsB : hsA;
                __ubuf__ int32_t* nxt = (dst == hsA) ? hsB : hsA;
                const uint32_t cp0 = (dir == 0U) ? 0U : (gBlks - 1U);
                const uint32_t mg0 = (dir == 0U) ? 1U : 0U;
                CopyKeyRowSafe(dst + (cp0 << COL_SHIFT), cur + (cp0 << COL_SHIFT));
                ChunkedMinI32(dst + (mg0 << COL_SHIFT), cur, cur + COLS, (gBlks - 1U) << COL_SHIFT);
                pipe_barrier(PIPE_V);
                cur = dst;
                if (pendingPreMte3) {
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    pendingPreMte3 = false;
                }
                #pragma unroll(1)
                for (uint32_t d = 2U; d < gBlks; d <<= 1) {
                    const uint32_t cp = (dir == 0U) ? 0U : (gBlks - d);
                    const uint32_t mg = (dir == 0U) ? d : 0U;
                    ChunkedCopyI32V(nxt + (cp << COL_SHIFT), cur + (cp << COL_SHIFT), d << COL_SHIFT);
                    ChunkedMinI32(nxt + (mg << COL_SHIFT), cur, cur + (d << COL_SHIFT), (gBlks - d) << COL_SHIFT);
                    pipe_barrier(PIPE_V);
                    auto* swp = cur; cur = nxt; nxt = swp;
                }
            }
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            if (dir == 0U) {
                copy_ubuf_to_gm(gmPre + (gStartBlk << COL_SHIFT), cur, 0, 1,
                                static_cast<uint16_t>(gBlks * ROW_BLKS_I32), 0, 0);
                copy_ubuf_to_gm(gmTot + (core << COL_SHIFT), cur + ((gBlks - 1U) << COL_SHIFT), 0, 1,
                                static_cast<uint16_t>(ROW_BLKS_I32), 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                preDrainBuf = cur;
                pendingPreMte3 = true;
            } else {
                copy_ubuf_to_gm(gmSuf + (gStartBlk << COL_SHIFT), cur, 0, 1,
                                static_cast<uint16_t>(gBlks * ROW_BLKS_I32), 0, 0);
            }
        }
        if (pendingPreMte3) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        // Non-blocking bare-CCE FFTS barrier #1 (flag 14)!
        pipe_barrier(PIPE_MTE3);
        ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }

    // Phase 2: Pre-init stagedKey + vector-convert ptrs->ptrF hidden inside FFTS #1!
    __aicore__ inline bool BuildUpperStAndPtrF(__ubuf__ uint8_t* ub, const __gm__ int32_t* gmTot,
                                               const __gm__ int16_t* gmNegZ, uint32_t local,
                                               uint32_t actualPtrOff, uint32_t edges, uint32_t cores) {
        auto* uKey = reinterpret_cast<__ubuf__ int32_t*>(ub + offUpper);
        auto* stagedKey = reinterpret_cast<__ubuf__ int32_t*>(ub + offStaged);
        auto* ptrs = reinterpret_cast<__ubuf__ int64_t*>(ub + OFF_PTRS) + actualPtrOff;
        auto* ptrF = reinterpret_cast<__ubuf__ float*>(ub + offPtrF);
        auto* nzTmp = reinterpret_cast<__ubuf__ int16_t*>(ub + offP3Work);

        // HIDDEN INSIDE FFTS #1: Pre-init stagedKey + build ptrF[0..local] in vector!
        Mask64();
        if (local != 0U) {
            const uint32_t stN64 = Fp16PackOps::Align64(local << COL_SHIFT) + 64U;
            #pragma unroll(1)
            for (uint32_t p = 0U; p < stN64; p += 8192U) {
                const uint32_t c = (stN64 - p < 8192U) ? (stN64 - p) : 8192U;
                vector_dup(stagedKey + p, static_cast<int32_t>(edges), static_cast<uint8_t>(c >> 6), 1, 1, 8, 0);
            }
            const uint32_t nPtr = local + 1U;
            const uint32_t pN64 = Fp16PackOps::Align64(nPtr);
            auto* seq = reinterpret_cast<__ubuf__ int32_t*>(ub + offP3Work + 2048U);
            auto* tmpI32 = seq + 512U;
            BuildStepSeqRaw(seq, pN64, 0, 8);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(tmpI32),
                    reinterpret_cast<__ubuf__ uint32_t*>(seq), UbOff(ptrs), 8, static_cast<uint8_t>(pN64 >> 6));
            pipe_barrier(PIPE_V);
            vconv_s322f32(ptrF, tmpI32, static_cast<uint8_t>(pN64 >> 6), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        const uint32_t nzWords = cores << 4;
        const uint32_t nzAligned = ((nzWords < 128U ? 128U : nzWords) + 127U) & ~127U;
        Mask128();
        vector_dup(nzTmp, int16_t{0}, static_cast<uint8_t>(nzAligned >> 7), 1, 1, 8, 0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

        wait_flag_dev(14);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        copy_gm_to_ubuf(uKey, const_cast<__gm__ int32_t*>(gmTot), 0, 1,
                        static_cast<uint16_t>(numGroups * ROW_BLKS_I32), 0, 0);
        copy_gm_to_ubuf(nzTmp, const_cast<__gm__ int16_t*>(gmNegZ), 0, 1, static_cast<uint16_t>(cores), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        Mask128();
        #pragma unroll(1)
        for (uint32_t off = 128U; off < nzAligned; off += 128U) {
            vmin(nzTmp, nzTmp, nzTmp + off, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        Mask64();
        vmin(nzTmp, nzTmp, nzTmp + 64U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vmin(nzTmp, nzTmp, nzTmp + 32U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFULL);
        vmin(nzTmp, nzTmp, nzTmp + 16U, 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);

        uint32_t prev = 0U, next = numGroups;
        #pragma unroll(1)
        for (uint32_t w = 2U; w <= numGroups; w <<= 1) {
            const uint32_t valid = numGroups - w + 1U;
            ChunkedMinI32(uKey + (next << COL_SHIFT), uKey + (prev << COL_SHIFT),
                          uKey + ((prev + (w >> 1)) << COL_SHIFT), valid << COL_SHIFT);
            pipe_barrier(PIPE_V);
            prev = next;
            next += valid;
        }
        set_vector_mask(0ULL, (COLS == 64U) ? ~0ULL : ((uint64_t{1} << COLS) - 1ULL));
        vector_dup(uKey + (upperEntries << COL_SHIFT), int32_t{0x7fffffff}, 1, 1, 1, 8, 0);
        Mask64();
        pipe_barrier(PIPE_V);

        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        bool hasNegZero = false;
        #pragma unroll(1)
        for (uint32_t k = 0U; k < 16U; ++k) {
            if (nzTmp[k] == int16_t{-32768}) { hasNegZero = true; break; }
        }
        return hasNegZero;
    }

    __aicore__ inline void IssueDrip(__ubuf__ uint8_t* ub, uint32_t bank,
                                     const __gm__ int32_t* gmSuf, const __gm__ int32_t* gmPre,
                                     const uint32_t* crossP0, uint32_t baseIdx, uint32_t qStart, uint32_t qEnd) {
        constexpr uint32_t bSlot = Fp16PackOps::Align256(BATCH_OUT * COLS * sizeof(int32_t)) + 256U;
        auto* sufB = reinterpret_cast<__ubuf__ int32_t*>(ub + offP3Work + bank * (2U * bSlot));
        auto* preB = reinterpret_cast<__ubuf__ int32_t*>(ub + offP3Work + bank * (2U * bSlot) + bSlot);
        #pragma unroll(1)
        for (uint32_t q = qStart; q < qEnd; ++q) {
            const uint32_t p0 = crossP0[baseIdx + q];
            copy_gm_to_ubuf(sufB + (q << COL_SHIFT), const_cast<__gm__ int32_t*>(gmSuf + ((p0 & 0xFFFFU) << COL_SHIFT)),
                            0, 1, static_cast<uint16_t>(ROW_BLKS_I32), 0, 0);
            copy_gm_to_ubuf(preB + (q << COL_SHIFT), const_cast<__gm__ int32_t*>(gmPre + ((p0 >> 16) << COL_SHIFT)),
                            0, 1, static_cast<uint16_t>(ROW_BLKS_I32), 0, 0);
        }
    }

    struct FailPlan {
        uint32_t row, gmCnt, ubCnt, ubIdx0, ubIdx1;
        uint32_t rawLBegin, rawLCnt, rawRBegin, rawRCnt, verifyMode;
    };

    __aicore__ inline bool IssueBlockRangeMte2(__ubuf__ uint8_t* ub, const __gm__ half* xGm,
                                               const __gm__ int32_t* gmPre, const __gm__ int32_t* gmSuf,
                                               uint32_t bank, uint32_t r, uint32_t blkL, uint32_t blkR,
                                               bool hasBlocks, uint32_t rawLBegin, uint32_t rawLCnt,
                                               uint32_t rawRBegin, uint32_t rawRCnt, uint32_t verifyMode,
                                               FailPlan& plan) {
        const uint32_t wb = offP3Work;
        auto* gmKey = reinterpret_cast<__ubuf__ int32_t*>(ub + wb + bank * 512U);
        auto* rawH = reinterpret_cast<__ubuf__ half*>(ub + wb + 1024U + bank * 4096U);

        uint32_t gmCnt = 0U, ubCnt = 0U, ub0 = 0U, ub1 = 0U;
        if (hasBlocks && blkL <= blkR) {
            const uint32_t gL = GroupOf(blkL);
            const uint32_t gR = GroupOf(blkR);
            if (gL == gR) {
                const uint32_t gStart = gL * groupBlocks;
                const uint32_t gEnd = (numBlocks - gStart < groupBlocks) ? numBlocks : (gStart + groupBlocks);
                if (blkL == gStart && blkR == gEnd - 1U) {
                    ub0 = gL; ubCnt = 1U;
                } else if (blkL == gStart) {
                    copy_gm_to_ubuf(gmKey, const_cast<__gm__ int32_t*>(gmPre + (blkR << COL_SHIFT)),
                                    0, 1, static_cast<uint16_t>(ROW_BLKS_I32), 0, 0);
                    gmCnt = 1U;
                } else if (blkR == gEnd - 1U) {
                    copy_gm_to_ubuf(gmKey, const_cast<__gm__ int32_t*>(gmSuf + (blkL << COL_SHIFT)),
                                    0, 1, static_cast<uint16_t>(ROW_BLKS_I32), 0, 0);
                    gmCnt = 1U;
                } else {
                    return false;
                }
            } else {
                copy_gm_to_ubuf(gmKey, const_cast<__gm__ int32_t*>(gmSuf + (blkL << COL_SHIFT)),
                                0, 1, static_cast<uint16_t>(ROW_BLKS_I32), 0, 0);
                copy_gm_to_ubuf(gmKey + COLS, const_cast<__gm__ int32_t*>(gmPre + (blkR << COL_SHIFT)),
                                0, 1, static_cast<uint16_t>(ROW_BLKS_I32), 0, 0);
                gmCnt = 2U;
                const uint32_t gap = gR - gL - 1U;
                if (gap != 0U) {
                    const uint32_t lv = FloorLog(gap);
                    const uint32_t w = 1U << lv;
                    const uint32_t tbl = lv * (numGroups + 1U) + 1U - w;
                    ub0 = tbl + gL + 1U; ubCnt = 1U;
                    if (gap != w) { ub1 = tbl + gR - w; ubCnt = 2U; }
                }
            }
        }
        if (rawLCnt != 0U) {
            copy_gm_to_ubuf(rawH, const_cast<__gm__ half*>(xGm + (rawLBegin << COL_SHIFT)),
                            0, 1, static_cast<uint16_t>(rawLCnt * ROW_BLKS_H16), 0, 0);
        }
        if (rawRCnt != 0U) {
            copy_gm_to_ubuf(rawH + (rawLCnt << COL_SHIFT), const_cast<__gm__ half*>(xGm + (rawRBegin << COL_SHIFT)),
                            0, 1, static_cast<uint16_t>(rawRCnt * ROW_BLKS_H16), 0, 0);
        }
        plan = FailPlan{r, gmCnt, ubCnt, ub0, ub1, rawLBegin, rawLCnt, rawRBegin, rawRCnt, verifyMode};
        return true;
    }

    __aicore__ static inline void FlushVerifyBatch(__ubuf__ uint8_t* verifyMasks, const uint16_t* verifyRows,
                                                   uint32_t& verifyCnt, __ubuf__ uint16_t* sameRows, uint32_t& sameCnt) {
        if (verifyCnt == 0U) return;
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        #pragma unroll(1)
        for (uint32_t vi = 0U; vi < verifyCnt; ++vi) {
            bool bad = false;
            const auto* mp = verifyMasks + (vi << 5);
            if constexpr (COLS == 16U) bad = (*reinterpret_cast<const __ubuf__ uint16_t*>(mp) != 0U);
            else if constexpr (COLS == 32U) bad = (*reinterpret_cast<const __ubuf__ uint32_t*>(mp) != 0U);
            else bad = (*reinterpret_cast<const __ubuf__ uint64_t*>(mp) != 0ULL);
            if (bad) sameRows[sameCnt++] = verifyRows[vi];
        }
        verifyCnt = 0U;
    }

    __aicore__ inline void ResolveFailedAndSameG(__ubuf__ uint8_t* ub, const __gm__ half* xGm,
                                                 const __gm__ int32_t* gmPre, const __gm__ int32_t* gmSuf,
                                                 const __gm__ int32_t* gmLeaf,
                                                 const __ubuf__ int64_t* ptrAddr, const float* ptrFStack,
                                                 __ubuf__ uint32_t* failItems, uint32_t failCnt,
                                                 __ubuf__ uint16_t* sameRows, uint32_t sameCnt,
                                                 __ubuf__ int32_t* stagedKey) {
        const uint32_t wb = offP3Work;
        // [0..9216): gmKey[2] (1 KB) + rawH[2] (8 KB)
        // [9216..18432): rowOffI32 (max 4 KB for S=8/K=64 or 2 KB for S=16/K=16) + scalar-row temps (never touched by leafChunk!)
        // [20480..36864): leafChunk (Pass 1 pre-loop) aliased with rowId32/rawKey/packWork during double-buffered loop!
        // [40960..44544): sameRows + failItems + verifyMasks!
        auto* rowOffI32   = reinterpret_cast<__ubuf__ int32_t*>(ub + wb + 9216U);  // up to 8 KB (< 17408)
        auto* bestKey     = reinterpret_cast<__ubuf__ int32_t*>(ub + wb + 17408U);
        auto* chkI        = reinterpret_cast<__ubuf__ int32_t*>(ub + wb + 17664U);
        auto* chkF        = reinterpret_cast<__ubuf__ float*>(ub + wb + 17920U);
        auto* limV        = reinterpret_cast<__ubuf__ float*>(ub + wb + 18176U);
        auto* rowId32     = reinterpret_cast<__ubuf__ int32_t*>(ub + wb + 20480U); // 4 KB
        auto* rawKey      = reinterpret_cast<__ubuf__ int32_t*>(ub + wb + 24832U); // 4 KB (%512!=rowId32)
        auto* packWork    = reinterpret_cast<__ubuf__ int32_t*>(ub + wb + 29184U); // 4 KB -> end 33280 << 40960
        auto* verifyMasks = ub + wb + OFF_W_VERMASKS;
        auto* uKey  = reinterpret_cast<__ubuf__ int32_t*>(ub + offUpper);
        auto* c7fff = reinterpret_cast<__ubuf__ int16_t*>(ub + OFF_C7FFF);
        auto* c1    = reinterpret_cast<__ubuf__ int16_t*>(ub + OFF_C1);
        auto* cffff = reinterpret_cast<__ubuf__ uint16_t*>(ub + OFF_CFFFF32);
        auto* mask  = ub + OFF_MASK0;
        (void)mask;
        constexpr uint64_t colMask = (COLS == 64U) ? ~0ULL : ((uint64_t{1} << COLS) - 1ULL);

        // Build rowOffI32[0 .. 2*S*COLS) ONCE via log2(2*S) vadds (~0.02 us)!
        constexpr uint32_t maxRawRows = 2U * S;
        set_vector_mask(0ULL, colMask);
        vector_dup(rowOffI32, int32_t{0}, 1, 1, 1, 8, 0);
        vector_dup(rowOffI32 + COLS, int32_t{1}, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        #pragma unroll(1)
        for (uint32_t r = 2U; r < maxRawRows; r <<= 1) {
            const uint32_t nEl = r << COL_SHIFT;
            if (nEl >= 64U) {
                Mask64();
                vadds(rowOffI32 + nEl, rowOffI32, static_cast<int32_t>(r), static_cast<uint8_t>(nEl >> 6), 1, 1, 8, 8);
            } else {
                set_vector_mask(0ULL, (uint64_t{1} << nEl) - 1ULL);
                vadds(rowOffI32 + nEl, rowOffI32, static_cast<int32_t>(r), 1, 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
        }

        // Unified 2-pass double-buffered engine: single-shot EncodeHalfKeysRaw + FoldRowsInPlaceRaw (4.4x fewer barriers!)
        #pragma unroll(1)
        for (uint32_t pass = 0U; pass < 2U; ++pass) {
            if (pass == 1U) {
                if (sameCnt == 0U) break;
                auto* leafChunk = reinterpret_cast<__ubuf__ int32_t*>(ub + wb + 20480U); // 16 KB (< 40960)
                constexpr uint32_t maxLeafSubs = 4096U >> COL_SHIFT;
                failCnt = 0U;
                #pragma unroll(1)
                for (uint32_t i = 0U; i < sameCnt; ++i) {
                    const uint32_t r = sameRows[i];
                    const uint32_t b = static_cast<uint32_t>(ptrAddr[r]);
                    const uint32_t e = static_cast<uint32_t>(ptrAddr[r + 1U]);
                    const uint32_t inL = (b + S - 1U) >> S_SHIFT;
                    const uint32_t inR = e >> S_SHIFT;
                    const uint32_t rawL = (inL < inR) ? ((inL << S_SHIFT) - b) : (e - b);
                    const uint32_t rawR = (inL < inR) ? (e - (inR << S_SHIFT)) : 0U;
                    if (inL < inR) {
                        bool hasBest = false;
                        #pragma unroll(1)
                        for (uint32_t pos = inL; pos < inR; pos += maxLeafSubs) {
                            const uint32_t cnt = (inR - pos < maxLeafSubs) ? (inR - pos) : maxLeafSubs;
                            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                            copy_gm_to_ubuf(leafChunk, const_cast<__gm__ int32_t*>(gmLeaf + (pos << COL_SHIFT)),
                                            0, 1, static_cast<uint16_t>(cnt * ROW_BLKS_I32), 0, 0);
                            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                            if (cnt > 1U) FoldRowsInPlaceRaw(leafChunk, cnt);
                            if (!hasBest) { CopyKeyRowSafe(bestKey, leafChunk); hasBest = true; }
                            else { set_vector_mask(0ULL, colMask); vmin(bestKey, bestKey, leafChunk, 1, 1, 1, 1, 8, 8, 8); }
                            pipe_barrier(PIPE_V);
                        }
                        CopyKeyRowSafe(stagedKey + (r << COL_SHIFT), bestKey);
                        pipe_barrier(PIPE_V);
                    }
                    if (rawL + rawR != 0U) {
                        failItems[failCnt++] = r | FLAG_RAWONLY | ((inL < inR) ? FLAG_MERGE : 0U);
                    }
                }
                if (failCnt == 0U) break;
            }
            if (failCnt == 0U) continue;

            FailPlan plans[2];
            bool hasInFlight[2] = {false, false};
            bool needWaitV2Mte2[2] = {false, false};
            uint16_t verifyRows[64];
            uint32_t verifyCnt = 0U;
            uint32_t curB = 0U, j = 0U;
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

            #pragma unroll(1)
            while (j < failCnt || hasInFlight[0] || hasInFlight[1]) {
                if (j < failCnt) {
                    const uint32_t item = failItems[j++];
                    const uint32_t r = item & ROW_MASK;
                    const uint32_t b = static_cast<uint32_t>(ptrAddr[r]);
                    const uint32_t e = static_cast<uint32_t>(ptrAddr[r + 1U]);
                    const uint32_t bL = b >> S_SHIFT;
                    const uint32_t bR = (e - 1U) >> S_SHIFT;
                    const uint32_t inL = (b + S - 1U) >> S_SHIFT;
                    const uint32_t inRExcl = e >> S_SHIFT;
                    const uint32_t rawL = (inL << S_SHIFT) - b;
                    const uint32_t rawR = e - (inRExcl << S_SHIFT);

                    const uint32_t bank = curB;
                    const event_t evt = bank ? EVENT_ID2 : EVENT_ID1;
                    if (needWaitV2Mte2[bank]) {
                        wait_flag(PIPE_V, PIPE_MTE2, evt);
                        needWaitV2Mte2[bank] = false;
                    }

                    uint32_t aBlkL = 0U, aBlkR = 0U, aRawLB = 0U, aRawLC = 0U, aRawRB = 0U, aRawRC = 0U, aVMode = 0U;
                    bool aHasBlk = false;
                    if (item & FLAG_RAWONLY) {
                        aRawLB = b;
                        aRawLC = (inL < inRExcl) ? rawL : (e - b);
                        aRawRB = inRExcl << S_SHIFT;
                        aRawRC = (inL < inRExcl) ? rawR : 0U;
                        aVMode = (item & FLAG_MERGE) ? 3U : 0U;
                    } else {
                        const bool wantL = (item & FLAG_L) != 0U;
                        const bool wantR = (item & FLAG_R) != 0U;
                        if (wantL && !wantR) {
                            aBlkL = inL; aBlkR = bR; aHasBlk = (inL <= bR);
                            aRawLB = b; aRawLC = rawL; aVMode = 1U;
                        } else if (!wantL && wantR) {
                            aBlkL = bL; aBlkR = inRExcl - 1U; aHasBlk = (inRExcl > bL);
                            aRawRB = inRExcl << S_SHIFT; aRawRC = rawR; aVMode = 2U;
                        } else if (inL >= inRExcl) {
                            aRawLB = b; aRawLC = e - b;
                        } else {
                            aBlkL = inL; aBlkR = inRExcl - 1U; aHasBlk = true;
                            aRawLB = b; aRawLC = rawL; aRawRB = inRExcl << S_SHIFT; aRawRC = rawR;
                        }
                    }
                    const bool issued = IssueBlockRangeMte2(ub, xGm, gmPre, gmSuf, bank, r, aBlkL, aBlkR, aHasBlk,
                                                            aRawLB, aRawLC, aRawRB, aRawRC, aVMode, plans[bank]);
                    if (issued) {
                        set_flag(PIPE_MTE2, PIPE_V, evt);
                        hasInFlight[bank] = true;
                    } else {
                        sameRows[sameCnt++] = static_cast<uint16_t>(r);
                    }
                }

                const uint32_t prev = curB ^ 1U;
                const uint32_t finB = hasInFlight[prev] ? prev : ((j >= failCnt && hasInFlight[curB]) ? curB : 2U);
                if (finB < 2U) {
                    const event_t fEvt = finB ? EVENT_ID2 : EVENT_ID1;
                    wait_flag(PIPE_MTE2, PIPE_V, fEvt);
                    const auto& q = plans[finB];
                    auto* gmKey = reinterpret_cast<__ubuf__ int32_t*>(ub + wb + finB * 512U);
                    auto* rawH = reinterpret_cast<__ubuf__ half*>(ub + wb + 1024U + finB * 4096U);

                    bool hasBest = false;
                    if (q.gmCnt != 0U) {
                        CopyKeyRowSafe(bestKey, gmKey);
                        hasBest = true;
                        if (q.gmCnt == 2U) {
                            pipe_barrier(PIPE_V);
                            set_vector_mask(0ULL, colMask);
                            vmin(bestKey, bestKey, gmKey + COLS, 1, 1, 1, 1, 8, 8, 8);
                        }
                        pipe_barrier(PIPE_V);
                    }
                    if (q.ubCnt != 0U) {
                        if (!hasBest) { CopyKeyRowSafe(bestKey, uKey + (q.ubIdx0 << COL_SHIFT)); hasBest = true; }
                        else { set_vector_mask(0ULL, colMask); vmin(bestKey, bestKey, uKey + (q.ubIdx0 << COL_SHIFT), 1, 1, 1, 1, 8, 8, 8); }
                        pipe_barrier(PIPE_V);
                        if (q.ubCnt == 2U) {
                            set_vector_mask(0ULL, colMask);
                            vmin(bestKey, bestKey, uKey + (q.ubIdx1 << COL_SHIFT), 1, 1, 1, 1, 8, 8, 8);
                            pipe_barrier(PIPE_V);
                        }
                    }
                    const uint32_t totRows = q.rawLCnt + q.rawRCnt;
                    if (totRows != 0U) {
                        const uint32_t totN64 = Fp16PackOps::Align64(totRows << COL_SHIFT);
                        if (q.rawLCnt != 0U) {
                            const uint32_t nL = q.rawLCnt << COL_SHIFT;
                            const uint32_t f64 = nL >> 6, t64 = nL & 63U;
                            if (f64) { Mask64(); vadds(rowId32, rowOffI32, static_cast<int32_t>(q.rawLBegin), static_cast<uint8_t>(f64), 1, 1, 8, 8); }
                            if (t64) { set_vector_mask(0ULL, (uint64_t{1} << t64) - 1ULL); vadds(rowId32 + (f64 << 6), rowOffI32 + (f64 << 6), static_cast<int32_t>(q.rawLBegin), 1, 1, 1, 8, 8); }
                        }
                        if (q.rawRCnt != 0U) {
                            const uint32_t offR = q.rawLCnt << COL_SHIFT;
                            const uint32_t nR = q.rawRCnt << COL_SHIFT;
                            const uint32_t f64 = nR >> 6, t64 = nR & 63U;
                            if (f64) { Mask64(); vadds(rowId32 + offR, rowOffI32, static_cast<int32_t>(q.rawRBegin), static_cast<uint8_t>(f64), 1, 1, 8, 8); }
                            if (t64) { set_vector_mask(0ULL, (uint64_t{1} << t64) - 1ULL); vadds(rowId32 + offR + (f64 << 6), rowOffI32 + (f64 << 6), static_cast<int32_t>(q.rawRBegin), 1, 1, 1, 8, 8); }
                        }
                        pipe_barrier(PIPE_V);
                        EncodeHalfKeysRaw(rawKey, packWork, reinterpret_cast<__ubuf__ int16_t*>(rawH),
                                          rowId32, c7fff, c1, totN64);
                        if (totRows > 1U) FoldRowsInPlaceRaw(rawKey, totRows);
                        if (!hasBest) { CopyKeyRowSafe(bestKey, rawKey); }
                        else { set_vector_mask(0ULL, colMask); vmin(bestKey, bestKey, rawKey, 1, 1, 1, 1, 8, 8, 8); }
                        pipe_barrier(PIPE_V);
                    }
                    set_flag(PIPE_V, PIPE_MTE2, fEvt);
                    needWaitV2Mte2[finB] = true;
                    hasInFlight[finB] = false;

                    auto* dstStg = stagedKey + (q.row << COL_SHIFT);
                    if (q.verifyMode == 3U) {
                        set_vector_mask(0ULL, colMask);
                        vmin(dstStg, dstStg, bestKey, 1, 1, 1, 1, 8, 8, 8);
                    } else {
                        CopyKeyRowSafe(dstStg, bestKey);
                    }
                    pipe_barrier(PIPE_V);

                    if (q.verifyMode == 1U || q.verifyMode == 2U) {
                        if (verifyCnt == 64U) FlushVerifyBatch(verifyMasks, verifyRows, verifyCnt, sameRows, sameCnt);
                        Mask128();
                        vand(reinterpret_cast<__ubuf__ uint16_t*>(chkI),
                             reinterpret_cast<__ubuf__ uint16_t*>(bestKey), cffff, 1, 1, 1, 1, 8, 8, 0);
                        pipe_barrier(PIPE_V);
                        Mask64();
                        vconv_s322f32(chkF, chkI, 1, 1, 1, 8, 8);
                        float lim = ptrFStack[q.verifyMode == 1U ? (q.row + 1U) : q.row];
                        vector_dup(limV, lim, 1, 1, 1, 8, 0);
                        pipe_barrier(PIPE_V);
                        if (q.verifyMode == 1U) vcmpv_ge(verifyMasks + (verifyCnt << 5), chkF, limV, 1, 1, 1, 1, 8, 8, 8);
                        else vcmpv_lt(verifyMasks + (verifyCnt << 5), chkF, limV, 1, 1, 1, 1, 8, 8, 8);
                        verifyRows[verifyCnt++] = static_cast<uint16_t>(q.row);
                    }
                }
                curB = prev;
            }
            if (needWaitV2Mte2[0]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            if (needWaitV2Mte2[1]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            FlushVerifyBatch(verifyMasks, verifyRows, verifyCnt, sameRows, sameCnt);
        }
    }

    // Decoupled y (DEC_ELEMS=2048 double-buffered) + bare-CCE vconv_s322s64 3-pass argOut (ZERO AscendC Cast!)
    __aicore__ inline void CommitResults(__ubuf__ uint8_t* ub,
                                         const __gm__ half* xGm, __gm__ half* yGm, __gm__ int64_t* argGm,
                                         uint32_t first, uint32_t last, uint32_t edges, bool hasNegZero) {
        const uint32_t local = last - first;
        const uint32_t elements = local << COL_SHIFT;
        const uint32_t myProtRows = (first < protectedArgRows)
            ? (((last < protectedArgRows) ? last : protectedArgRows) - first) : 0U;
        const uint32_t protElems = myProtRows << COL_SHIFT;
        constexpr uint32_t decRows = DEC_ELEMS >> COL_SHIFT;
        auto* stagedKey = reinterpret_cast<__ubuf__ int32_t*>(ub + offStaged);
        auto* c1 = reinterpret_cast<__ubuf__ int16_t*>(ub + OFF_C1);
        auto* c8000 = reinterpret_cast<__ubuf__ uint16_t*>(ub + OFF_C8000);
        auto* cffff = reinterpret_cast<__ubuf__ uint16_t*>(ub + OFF_CFFFF32);
        const uint32_t db = offP3Work;

        // Pass A: Pure y decode & async MTE3 write (512B bank-staggered -> ZERO UB bank conflict!)
        if (local != 0U) {
            auto* oddByteOff = reinterpret_cast<__ubuf__ uint32_t*>(ub + db);          // 8 KB  (%512 == db)
            auto* outVal0    = reinterpret_cast<__ubuf__ half*>(ub + db + 8448U);      // 4 KB  (%512 != db)
            auto* outVal1    = reinterpret_cast<__ubuf__ half*>(ub + db + 12544U);     // 4 KB  (%512 != db)
            auto* decS0      = reinterpret_cast<__ubuf__ int16_t*>(ub + db + 16896U);  // 4 KB  (%512 == db)
            auto* decS1      = reinterpret_cast<__ubuf__ uint16_t*>(ub + db + 20992U); // 4 KB  (%512 == db)
            auto* idx32Tmp   = reinterpret_cast<__ubuf__ int32_t*>(ub + db + 25088U);  // 8 KB
            auto* zMask      = ub + db + 33280U;                                       // 256 B
            auto* zeroH      = reinterpret_cast<__ubuf__ half*>(ub + db + 33536U);

            BuildStepSeqRaw(reinterpret_cast<__ubuf__ int32_t*>(oddByteOff), DEC_ELEMS, 2, 4);
            if (hasNegZero) {
                Mask128();
                vector_dup(zeroH, static_cast<half>(0), 1, 1, 1, 8, 0);
                pipe_barrier(PIPE_V);
            }
            bool pendY[2] = {false, false};
            uint32_t ob = 0U;
            #pragma unroll(1)
            for (uint32_t r0 = 0U; r0 < local; r0 += decRows) {
                const uint32_t n = (local - r0 < decRows) ? (local - r0) : decRows;
                const uint32_t elems = n << COL_SHIFT;
                const uint32_t n64 = Fp16PackOps::Align64(elems);
                const event_t evt = ob ? EVENT_ID4 : EVENT_ID3;
                if (pendY[ob]) { wait_flag(PIPE_MTE3, PIPE_V, evt); pendY[ob] = false; }
                auto* outVal = ob ? outVal1 : outVal0;
                auto* srcKeys = stagedKey + (r0 << COL_SHIFT);
                DecodeKeysToHalfRaw(outVal, srcKeys, oddByteOff, decS0, decS1, c1, c8000, n64);
                if (hasNegZero) {
                    const auto reps64 = static_cast<uint8_t>(n64 >> 6);
                    const auto repsH = static_cast<uint8_t>((n64 + 127U) >> 7);
                    Mask128();
                    vand(reinterpret_cast<__ubuf__ uint16_t*>(idx32Tmp), reinterpret_cast<__ubuf__ uint16_t*>(srcKeys),
                         cffff, reps64, 1, 1, 1, 8, 8, 0);
                    vcmpv_eq(zMask, outVal, zeroH, repsH, 1, 1, 1, 8, 8, 0);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    const auto* m64 = reinterpret_cast<const __ubuf__ uint64_t*>(zMask);
                    const auto* origPtr = reinterpret_cast<const __gm__ uint16_t*>(xGm);
                    auto* rawH = reinterpret_cast<__ubuf__ uint16_t*>(outVal);
                    const uint32_t nWords = n64 >> 6;
                    bool mod = false;
                    #pragma unroll(1)
                    for (uint32_t w = 0U; w < nWords; ++w) {
                        uint64_t hits = m64[w];
                        const uint32_t base = w << 6;
                        if (elems - base < 64U) hits &= (uint64_t{1} << (elems - base)) - 1ULL;
                        while (hits) {
                            const uint32_t at = base + static_cast<uint32_t>(GetSFFValue<1>(hits));
                            const uint32_t winner = static_cast<uint32_t>(idx32Tmp[at]);
                            if (winner < edges) {
                                rawH[at] = origPtr[(winner << COL_SHIFT) + (at & (COLS - 1U))];
                                mod = true;
                            }
                            hits &= hits - 1ULL;
                        }
                    }
                    if (mod) { set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); }
                }
                set_flag(PIPE_V, PIPE_MTE3, evt);
                wait_flag(PIPE_V, PIPE_MTE3, evt);
                copy_ubuf_to_gm(yGm + ((first + r0) << COL_SHIFT), outVal, 0, 1,
                                static_cast<uint16_t>(elems >> 4), 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, evt);
                pendY[ob] = true;
                ob ^= 1U;
            }
            if (pendY[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            if (pendY[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        }

        // Pass B: 512B bank-staggered bare-CCE vconv_s322s64 3-pass argOut expansion!
        const uint32_t deadCap = ((offStaged - OFF_PTRS) >> 3) & ~63U;
        const uint32_t preArg = (protElems < deadCap) ? protElems : deadCap;
        const uint32_t idx32Off = db;            // 8 KB (2048 i32, %512 == db)
        const uint32_t argOutOff0 = db + 8448U;  // 16 KB (2048 i64, %512 != db)
        const uint32_t argOutOff1 = db + 24832U; // 16 KB (2048 i64, %512 != db) -> end 41216 <= 45056!
        auto* idx32 = reinterpret_cast<__ubuf__ int32_t*>(ub + idx32Off);

        #pragma unroll(1)
        for (uint32_t pass = 0U; pass < 3U; ++pass) {
            const uint32_t startEl = (pass == 0U) ? protElems : ((pass == 1U) ? 0U : preArg);
            const uint32_t totEl = (pass == 0U) ? (elements - protElems)
                : ((pass == 1U) ? preArg : (protElems - preArg));
            bool pendA[2] = {false, false};
            uint32_t ob = 0U;
            #pragma unroll(1)
            for (uint32_t off = 0U; off < totEl; off += DEC_ELEMS) {
                const uint32_t cnt = (totEl - off < DEC_ELEMS) ? (totEl - off) : DEC_ELEMS;
                const uint32_t n64 = Fp16PackOps::Align64(cnt);
                const event_t evt = ob ? EVENT_ID4 : EVENT_ID3;
                if (pass != 1U && pendA[ob]) { wait_flag(PIPE_MTE3, PIPE_V, evt); pendA[ob] = false; }
                const uint32_t expOff = (pass == 1U) ? (OFF_PTRS + (off << 3)) : (ob ? argOutOff1 : argOutOff0);
                set_mask_norm();
                Mask128();
                vand(reinterpret_cast<__ubuf__ uint16_t*>(idx32),
                     reinterpret_cast<__ubuf__ uint16_t*>(stagedKey + startEl + off),
                     cffff, static_cast<uint8_t>(n64 >> 6), 1, 1, 1, 8, 8, 0);
                pipe_barrier(PIPE_V);
                auto* exp64 = reinterpret_cast<__ubuf__ int64_t*>(ub + expOff);
                const uint32_t full32 = cnt >> 5;
                const uint32_t tail32 = cnt & 31U;
                if (full32) {
                    set_vector_mask(0ULL, 0xFFFFFFFFULL);
                    vconv_s322s64(exp64, idx32, static_cast<uint8_t>(full32), 1, 1, 8, 4);
                }
                if (tail32) {
                    set_vector_mask(0ULL, (uint64_t{1} << tail32) - 1ULL);
                    vconv_s322s64(exp64 + (full32 << 5), idx32 + (full32 << 5), 1, 1, 1, 8, 4);
                }
                if (pass != 1U) {
                    set_flag(PIPE_V, PIPE_MTE3, evt);
                    wait_flag(PIPE_V, PIPE_MTE3, evt);
                    copy_ubuf_to_gm(argGm + (first << COL_SHIFT) + startEl + off,
                                    reinterpret_cast<const __ubuf__ int64_t*>(ub + expOff),
                                    0, 1, static_cast<uint16_t>(cnt >> 2), 0, 0);
                    set_flag(PIPE_MTE3, PIPE_V, evt);
                    pendA[ob] = true;
                    ob ^= 1U;
                } else {
                    pipe_barrier(PIPE_V);
                }
            }
            if (pendA[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            if (pendA[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);

            if (pass == 1U) {
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag_dev(8);
                set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                if (preArg != 0U) {
                    copy_ubuf_to_gm(argGm + (first << COL_SHIFT),
                                    reinterpret_cast<const __ubuf__ int64_t*>(ub + OFF_PTRS),
                                    0, 1, static_cast<uint16_t>(preArg >> 2), 0, 0);
                }
            }
        }
    }

public:
    __aicore__ inline void Run(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR argOut,
                               const SegmentMinCsrTilingData& data) {
        const uint32_t edges = static_cast<uint32_t>(data.edges);
        const uint32_t rows = static_cast<uint32_t>(data.rows);
        const uint32_t core = GetBlockIdx(), cores = GetBlockNum();

        numBlocks = (edges + S - 1U) >> S_SHIFT;
        groupBlocks = (numBlocks + cores - 1U) / cores;
        numGroups = (numBlocks + groupBlocks - 1U) / groupBlocks;
        invMgMul64 = (groupBlocks > 1U) ? (((uint64_t{1} << 32) + groupBlocks - 1ULL) / groupBlocks) : 0ULL;
        upperEntries = Fp16PackOps::SparseEntries(numGroups);

        const auto* xGm = reinterpret_cast<const __gm__ half*>(src);
        auto* yGm = reinterpret_cast<__gm__ half*>(out);
        const auto* ptrGm = reinterpret_cast<const __gm__ int64_t*>(indptr);
        auto* argGm = reinterpret_cast<__gm__ int64_t*>(argOut);

        auto* argI = reinterpret_cast<__gm__ int32_t*>(argOut);
        auto* gmPre = argI;
        auto* gmSuf = argI + (numBlocks << COL_SHIFT);
        auto* gmLeaf = argI + ((2U * numBlocks) << COL_SHIFT);
        auto* gmTot = argI + ((3U * numBlocks) << COL_SHIFT);
        auto* gmNegZ = reinterpret_cast<__gm__ int16_t*>(gmTot + (numGroups << COL_SHIFT));
        const uint64_t usedBytes = static_cast<uint64_t>(3U * numBlocks + numGroups) * ROW_BYTES +
            static_cast<uint64_t>(cores) * 32ULL;
        protectedArgRows = static_cast<uint32_t>((usedBytes + COLS * 8ULL - 1ULL) / (COLS * 8ULL));

        const uint32_t first = (rows * core) / cores;
        const uint32_t last = (rows * (core + 1U)) / cores;
        const uint32_t local = last - first;
        const uint32_t ptrBase = first & ~3U;
        const uint32_t ptrOff = first - ptrBase;
        const uint32_t ptrReadElems = ((ptrOff + local + 1U) + 3U) & ~3U;
        const uint32_t ptrBytes = Fp16PackOps::Align256((ptrReadElems + 4U) * sizeof(int64_t));

        offPtrF = OFF_PTRS + ptrBytes;
        const uint32_t ptrFBytes = Fp16PackOps::Align256((Fp16PackOps::Align64(local + 1U)) * sizeof(float));
        workBase = offPtrF + ptrFBytes;

        const uint32_t grpBytes = Fp16PackOps::Align256((groupBlocks << COL_SHIFT) * sizeof(int32_t));
        const uint32_t p1Scratch = 4U * SLAB_BYTES + (SLAB_BYTES >> 1) + 38912U;
        const uint32_t p1HsNeed = 2U * grpBytes + 512U;
        const uint32_t p1Bytes = ((p1Scratch > p1HsNeed) ? p1Scratch : p1HsNeed) + grpBytes;

        offUpper = workBase;
        offStaged = offUpper + Fp16PackOps::Align256(((upperEntries + 1U) << COL_SHIFT) * sizeof(int32_t));
        const uint32_t stagedElems = local ? (Fp16PackOps::Align64(local << COL_SHIFT) + 64U) : 64U;
        offP3Work = offStaged + Fp16PackOps::Align256(stagedElems * sizeof(int32_t));
        const uint32_t p23Bytes = (offP3Work - workBase) + P3_WORK_BYTES;
        const uint32_t totalUb = workBase + ((p1Bytes > p23Bytes) ? p1Bytes : p23Bytes);

        // ZERO TPipe! Direct bare UB pointer via ubAnchor!
        LocalTensor<uint8_t> ubAnchor(TPosition::VECCALC, 0, totalUb);
        auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubAnchor.GetPhyAddr());

        // ZERO tail-core scalar GM reads! Pure 32B-aligned copy_gm_to_ubuf for all cores!
        if (local != 0U) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ int64_t*>(ub + OFF_PTRS),
                            const_cast<__gm__ int64_t*>(ptrGm + ptrBase),
                            0, 1, static_cast<uint16_t>(ptrReadElems >> 2), 0, 0);
        }

        // Init constants & cmpMaskPtr0/1
        set_mask_norm();
        Mask128();
        vector_dup(reinterpret_cast<__ubuf__ int16_t*>(ub + OFF_C7FFF), int16_t{0x7fff}, 1, 1, 1, 8, 0);
        vector_dup(reinterpret_cast<__ubuf__ int16_t*>(ub + OFF_C1), int16_t{1}, 1, 1, 1, 8, 0);
        vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(ub + OFF_C8000), uint16_t{0x8000U}, 1, 1, 1, 8, 0);
        vector_dup(reinterpret_cast<__ubuf__ int16_t*>(ub + OFF_SENT16), int16_t{32767}, 1, 1, 1, 8, 0);
        Mask64();
        vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(ub + OFF_CFFFF32), uint32_t{0x0000ffffU}, 1, 1, 1, 8, 0);
        auto* cmpA = reinterpret_cast<__ubuf__ uint32_t*>(ub + OFF_CMPADDR);
        cmpMaskPtr0 = cmpA;
        cmpMaskPtr1 = cmpA + 8U;
        const uint32_t m0Addr = UbOff(ub + OFF_MASK0);
        set_vector_mask(0ULL, 0xFFULL);
        vector_dup(cmpA, m0Addr, 1, 1, 1, 8, 0);
        vector_dup(cmpA + 8U, m0Addr + 256U, 1, 1, 1, 8, 0);
        Mask64();
        pipe_barrier(PIPE_V);
        set_cmpmask(cmpMaskPtr0);
        pipe_barrier(PIPE_V);

        PublishPhase1(ub, xGm, gmPre, gmSuf, gmLeaf, gmTot, gmNegZ, edges, core);

        const uint32_t actualPtrOff = ptrOff;
        const bool hasNegZero = BuildUpperStAndPtrF(ub, gmTot, gmNegZ, local, actualPtrOff, edges, cores);

        if (local != 0U) {
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            const auto* ptrAddr = reinterpret_cast<const __ubuf__ int64_t*>(ub + OFF_PTRS) + actualPtrOff;
            const auto* ptrF = reinterpret_cast<const __ubuf__ float*>(ub + offPtrF);
            auto* stagedKey = reinterpret_cast<__ubuf__ int32_t*>(ub + offStaged);
            auto* uKey = reinterpret_cast<__ubuf__ int32_t*>(ub + offUpper);
            auto* cffff = reinterpret_cast<__ubuf__ uint16_t*>(ub + OFF_CFFFF32);
            auto* sameRows = reinterpret_cast<__ubuf__ uint16_t*>(ub + offP3Work + OFF_W_SAMEROWS);
            auto* failItems = reinterpret_cast<__ubuf__ uint32_t*>(ub + offP3Work + OFF_W_FAILITEMS);

            // L1-cached stack arrays (3.1 KB < 4 KB cold-alloc threshold!)
            uint32_t crossP0[256];
            uint32_t crossP1[256];
            float ptrFStack[260];

            uint32_t totalCross = 0U, sameCnt = 0U;
            uint32_t begin = static_cast<uint32_t>(ptrAddr[0]);
            ptrFStack[0] = ptrF[0];
            #pragma unroll(1)
            for (uint32_t lr = 0U; lr < local; ++lr) {
                const uint32_t end = static_cast<uint32_t>(ptrAddr[lr + 1U]);
                ptrFStack[lr + 1U] = ptrF[lr + 1U];
                if (begin < end) {
                    const uint32_t bL = begin >> S_SHIFT;
                    const uint32_t bR = (end - 1U) >> S_SHIFT;
                    const uint32_t gL = GroupOf(bL);
                    const uint32_t gR = GroupOf(bR);
                    if (gL == gR) {
                        sameRows[sameCnt++] = static_cast<uint16_t>(lr);
                    } else {
                        const uint32_t gap = gR - gL - 1U;
                        uint32_t st0 = upperEntries, st1 = upperEntries;
                        if (gap != 0U) {
                            const uint32_t lv = FloorLog(gap);
                            const uint32_t w = 1U << lv;
                            const uint32_t tbl = lv * (numGroups + 1U) + 1U - w;
                            st0 = tbl + gL + 1U;
                            st1 = tbl + gR - w;
                        }
                        crossP0[totalCross] = bL | (bR << 16);
                        crossP1[totalCross] = lr | (st0 << 8) | (st1 << 20);
                        ++totalCross;
                    }
                }
                begin = end;
            }

            uint32_t failCnt = 0U;
            if (totalCross != 0U) {
                const uint32_t wb = offP3Work;
                constexpr uint32_t bSlot = Fp16PackOps::Align256(BATCH_OUT * COLS * sizeof(int32_t)) + 256U;
                // Bank-staggered layout: sufB (%512==wb), preB (!=wb), u0 (!=wb), u1 (==wb), idxTmp (==wb), winF (!=wb), bVec/eVec (==wb)!
                const uint32_t tmpBase = wb + 4U * bSlot + 256U;
                auto* u0     = reinterpret_cast<__ubuf__ int32_t*>(ub + tmpBase);
                auto* u1     = reinterpret_cast<__ubuf__ int32_t*>(ub + tmpBase + bSlot);
                auto* idxTmp = reinterpret_cast<__ubuf__ int32_t*>(ub + tmpBase + 2U * bSlot + 256U);
                auto* winF   = reinterpret_cast<__ubuf__ float*>(ub + tmpBase + 3U * bSlot + 256U);
                auto* bVec   = reinterpret_cast<__ubuf__ float*>(ub + tmpBase + 4U * bSlot + 256U);
                auto* eVec   = reinterpret_cast<__ubuf__ float*>(ub + tmpBase + 5U * bSlot + 512U);
                auto* allMissL = ub + tmpBase + 6U * bSlot + 512U;
                auto* allMissR = ub + tmpBase + 6U * bSlot + 2560U;
                constexpr uint64_t colMask = (COLS == 64U) ? ~0ULL : ((uint64_t{1} << COLS) - 1ULL);

                bool needWaitV2Mte2[2] = {false, false};
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

                const uint32_t c0 = (totalCross < BATCH_OUT) ? totalCross : BATCH_OUT;
                IssueDrip(ub, 0U, gmSuf, gmPre, crossP0, 0U, 0U, c0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

                #pragma unroll(1)
                for (uint32_t base = 0U; base < totalCross; base += BATCH_OUT) {
                    const uint32_t batchIdx = base >> 3;
                    const uint32_t finB = batchIdx & 1U;
                    const uint32_t nxtB = finB ^ 1U;
                    const event_t fEvt = finB ? EVENT_ID2 : EVENT_ID1;
                    const event_t nEvt = nxtB ? EVENT_ID2 : EVENT_ID1;
                    const uint32_t cnt = (totalCross - base < BATCH_OUT) ? (totalCross - base) : BATCH_OUT;
                    const auto reps = static_cast<uint8_t>(((cnt << COL_SHIFT) + 63U) >> 6);
                    auto* sufB = reinterpret_cast<__ubuf__ int32_t*>(ub + wb + finB * (2U * bSlot));
                    auto* preB = reinterpret_cast<__ubuf__ int32_t*>(ub + wb + finB * (2U * bSlot) + bSlot);

                    const uint32_t nxtBase = base + BATCH_OUT;
                    const uint32_t nxtCnt = (nxtBase < totalCross)
                        ? ((totalCross - nxtBase < BATCH_OUT) ? (totalCross - nxtBase) : BATCH_OUT) : 0U;
                    const uint32_t d1End = (nxtCnt < DRIP) ? nxtCnt : DRIP;

                    // V-Step 1a: Copy u0/u1 via 1-cycle vor -> DRIP 1 (<=4 rows = <=8 GmToUb!) -> fill bVec/eVec!
                    MaskKeyRow16();
                    #pragma unroll(1)
                    for (uint32_t q = 0U; q < cnt; ++q) {
                        const uint32_t p1 = crossP1[base + q];
                        CopyKeyRowV(u0 + (q << COL_SHIFT), uKey + (((p1 >> 8) & 0xFFFU) << COL_SHIFT));
                        CopyKeyRowV(u1 + (q << COL_SHIFT), uKey + ((p1 >> 20) << COL_SHIFT));
                    }
                    if (d1End != 0U) {
                        if (needWaitV2Mte2[nxtB]) { wait_flag(PIPE_V, PIPE_MTE2, nEvt); needWaitV2Mte2[nxtB] = false; }
                        IssueDrip(ub, nxtB, gmSuf, gmPre, crossP0, nxtBase, 0U, d1End);
                    }
                    set_vector_mask(0ULL, colMask);
                    #pragma unroll(1)
                    for (uint32_t q = 0U; q < cnt; ++q) {
                        const uint32_t lr = crossP1[base + q] & 0xFFU;
                        float bv = ptrFStack[lr];
                        float ev = ptrFStack[lr + 1U];
                        vector_dup(bVec + (q << COL_SHIFT), bv, 1, 1, 1, 8, 0);
                        vector_dup(eVec + (q << COL_SHIFT), ev, 1, 1, 1, 8, 0);
                    }
                    pipe_barrier(PIPE_V);
                    Mask64();
                    vmin(u0, u0, u1, reps, 1, 1, 1, 8, 8, 8);

                    // V-Step 2: wait finB MTE2, PARALLEL vmin(sufB, preB) with vmin(u0, u1) -> saves 1 barrier/batch!
                    wait_flag(PIPE_MTE2, PIPE_V, fEvt);
                    vmin(sufB, sufB, preB, reps, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmin(u0, u0, sufB, reps, 1, 1, 1, 8, 8, 8);
                    set_flag(PIPE_V, PIPE_MTE2, fEvt);
                    needWaitV2Mte2[finB] = true;
                    pipe_barrier(PIPE_V);

                    if (nxtCnt != 0U) {
                        if (nxtCnt > d1End) {
                            IssueDrip(ub, nxtB, gmSuf, gmPre, crossP0, nxtBase, d1End, nxtCnt);
                        }
                        set_flag(PIPE_MTE2, PIPE_V, nEvt);
                    }

                    // V-Step 3: 1-cycle vor writeback to stagedKey + back-to-back missL/missR check!
                    MaskKeyRow16();
                    #pragma unroll(1)
                    for (uint32_t q = 0U; q < cnt; ++q) {
                        const uint32_t lr = crossP1[base + q] & 0xFFU;
                        CopyKeyRowV(stagedKey + (lr << COL_SHIFT), u0 + (q << COL_SHIFT));
                    }
                    Mask128();
                    vand(reinterpret_cast<__ubuf__ uint16_t*>(idxTmp), reinterpret_cast<__ubuf__ uint16_t*>(u0),
                         cffff, reps, 1, 1, 1, 8, 8, 0);
                    pipe_barrier(PIPE_V);
                    Mask64();
                    vconv_s322f32(winF, idxTmp, reps, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vcmpv_lt(allMissL + batchIdx * MISS_STRIDE, winF, bVec, reps, 1, 1, 1, 8, 8, 8);
                    vcmpv_ge(allMissR + batchIdx * MISS_STRIDE, winF, eVec, reps, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                if (needWaitV2Mte2[0]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                if (needWaitV2Mte2[1]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);

                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                #pragma unroll(1)
                for (uint32_t base = 0U; base < totalCross; base += BATCH_OUT) {
                    const uint32_t bi = base >> 3;
                    const uint32_t cnt = (totalCross - base < BATCH_OUT) ? (totalCross - base) : BATCH_OUT;
                    const auto* mLP = allMissL + bi * MISS_STRIDE;
                    const auto* mRP = allMissR + bi * MISS_STRIDE;
                    #pragma unroll(1)
                    for (uint32_t q = 0U; q < cnt; ++q) {
                        uint64_t ml = 0ULL, mr = 0ULL;
                        if constexpr (COLS == 16U) {
                            ml = reinterpret_cast<const __ubuf__ uint16_t*>(mLP)[q];
                            mr = reinterpret_cast<const __ubuf__ uint16_t*>(mRP)[q];
                        } else if constexpr (COLS == 32U) {
                            ml = reinterpret_cast<const __ubuf__ uint32_t*>(mLP)[q];
                            mr = reinterpret_cast<const __ubuf__ uint32_t*>(mRP)[q];
                        } else {
                            ml = reinterpret_cast<const __ubuf__ uint64_t*>(mLP)[q];
                            mr = reinterpret_cast<const __ubuf__ uint64_t*>(mRP)[q];
                        }
                        if (ml | mr) {
                            uint32_t fl = crossP1[base + q] & 0xFFU;
                            if (ml) fl |= FLAG_L;
                            if (mr) fl |= FLAG_R;
                            failItems[failCnt++] = fl;
                        }
                    }
                }
            }

            if (failCnt != 0U || sameCnt != 0U) {
                ResolveFailedAndSameG(ub, xGm, gmPre, gmSuf, gmLeaf, ptrAddr, ptrFStack,
                                      failItems, failCnt, sameRows, sameCnt, stagedKey);
            }
        }

        // All reads of gmPre/gmSuf/gmLeaf/gmTot/gmNegZ are 100% done! Fire non-blocking bare-CCE FFTS #2 (flag 8)!
        pipe_barrier(PIPE_MTE2);
        ffts_cross_core_sync(PIPE_MTE2, 0x0801);

        CommitResults(ub, xGm, yGm, argGm, first, last, edges, hasNegZero);
    }
};

// ===================================================================================================
// PATH = 6: 100% Bare-CCE + Zero-TPipe (<13.5 KB ELF!) Pure-UB Bc=256 GroupIndex + 32B Packed-Int32 Keys +
//           Cross-Block Packed P1 + Zero-Broadcast vcmpv_eq + Async Zero-Stall 1-Sided missL P3b +
//           Pre-converted Batch Edge Sweep P3c + Zero Cast<int16> Commit for Huge-E K=8 FP16 (U3!).
// ===================================================================================================
class Fp16Narrow8L2StKernel {
    static constexpr uint32_t ROW = 64U;
    static constexpr uint32_t COLS = 8U;
    static constexpr uint32_t COL_SHIFT = 3U;
    static constexpr uint32_t fineShift = 5U, fineRows = 32U;
    static constexpr uint32_t coarseShift = 8U, coarseRows = 256U;
    static constexpr uint32_t groupShift = 4U, localGroup = 16U;
    static constexpr uint32_t packetBytes = COLS * sizeof(int32_t); // 32 B
    static constexpr uint32_t FLAG_LEFT = 1U << 31;
    static constexpr uint32_t FLAG_RIGHT = 1U << 30;
    static constexpr uint32_t FLAG_SHORT = 1U << 29;
    static constexpr uint32_t ROW_MASK = 0xffffU;

    __ubuf__ uint32_t* cmpAddrPtr[3] = {};

    __aicore__ static inline uint32_t TableOffset(uint32_t count, uint32_t level, uint32_t width) {
        return level * (count + 1U) + 1U - width;
    }

    __aicore__ static inline uint32_t UbOff(const __ubuf__ void* p) {
        return static_cast<uint32_t>(reinterpret_cast<uint64_t>(p));
    }

    __aicore__ static inline void Mask64() {
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    }

    __aicore__ static inline void Mask128() {
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    }

    // 1-cycle PIPE_V 32B copy (caller must have set_vector_mask(0ULL, 0xFFFFULL) active!)
    __aicore__ static inline void CopyRow32V(__ubuf__ void* dst, const __ubuf__ void* src) {
        auto* d = reinterpret_cast<__ubuf__ int16_t*>(dst);
        auto* s = const_cast<__ubuf__ int16_t*>(reinterpret_cast<const __ubuf__ int16_t*>(src));
        vor(d, s, s, 1, 1, 1, 1, 8, 8, 8);
    }

    __aicore__ inline void BindCmpMask(uint32_t slot) {
        set_cmpmask(cmpAddrPtr[slot]);
        pipe_barrier(PIPE_V);
    }

    __aicore__ static inline void IssueCoarseSlabLoad(__ubuf__ half* dst, const __gm__ half* xGm,
                                                      uint32_t blk, uint32_t endCoarse, uint32_t edges,
                                                      event_t evt) {
        constexpr uint32_t slabCoarse = 4U;
        const uint32_t groups = (endCoarse - blk < slabCoarse) ? (endCoarse - blk) : slabCoarse;
        const uint32_t pos = blk << coarseShift;
        const uint32_t totalRows = groups << coarseShift;
        const uint32_t validRows = (edges - pos < totalRows) ? (edges - pos) : totalRows;
        const uint32_t elems = validRows << COL_SHIFT;
        copy_gm_to_ubuf(dst, const_cast<__gm__ half*>(xGm + (pos << COL_SHIFT)),
                        0, 1, static_cast<uint16_t>((elems + 15U) >> 4), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, evt);
    }

    __aicore__ inline void PublishFine32AndCoarse256(const __gm__ half* xGm, __gm__ int32_t* gmCoarseKey,
                                                     __gm__ int32_t* gmCoarseRow, __gm__ int32_t* gmFineKey,
                                                     uint32_t edges, uint32_t fineM,
                                                     uint32_t firstCoarse, uint32_t endCoarse,
                                                     __ubuf__ uint8_t* mask, __ubuf__ float* workF,
                                                     __ubuf__ int16_t* sent16, __ubuf__ int16_t* c7fff,
                                                     __ubuf__ int16_t* c1, __ubuf__ uint16_t* cFFFF32,
                                                     __ubuf__ uint16_t* cFFFF0000, float& sentinelF) {
        constexpr uint32_t slabCoarse = 4U;
        constexpr uint32_t maxFinePkts = 256U, maxCoarsePkts = 32U;

        // Compute sentinelF = float(edges) with ZERO scalar soft-float!
        {
            auto* tiPtr = reinterpret_cast<__ubuf__ int32_t*>(workF + 10240U);
            auto* tfPtr = workF + 10304U;
            tiPtr[0] = static_cast<int32_t>(edges);
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            Mask64();
            vconv_s322f32(tfPtr, tiPtr, 1, 1, 1, 8, 8);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            sentinelF = tfPtr[0];
        }

        if (firstCoarse < endCoarse) {
            auto* bank0 = reinterpret_cast<__ubuf__ half*>(workF);                   // 16 KB
            auto* bank1 = reinterpret_cast<__ubuf__ half*>(workF + 4096U);           // 16 KB
            auto* minRep = reinterpret_cast<__ubuf__ half*>(workF + 8192U);          // 8 KB
            auto* tmpF = workF + 10240U;                                             // 2 KB (512 f)
            auto* sel16 = reinterpret_cast<__ubuf__ int16_t*>(workF + 10752U);       // 16 KB (%512==0)
            auto* rowIdx16 = reinterpret_cast<__ubuf__ int16_t*>(workF + 14912U);    // 16 KB (%512==256)
            auto* h0 = reinterpret_cast<__ubuf__ half*>(workF + 19008U);             // 1 KB (%512==256)
            auto* h1 = reinterpret_cast<__ubuf__ half*>(workF + 19328U);             // 1 KB (%512==0)
            auto* s0 = reinterpret_cast<__ubuf__ int16_t*>(workF + 19008U);          // alias h0
            auto* s1 = reinterpret_cast<__ubuf__ int16_t*>(workF + 19328U);          // alias h1
            auto* tmpF2 = workF + 19584U;                                            // 1 KB (256 f)
            auto* fineBaseI32 = reinterpret_cast<__ubuf__ int32_t*>(workF + 19840U); // 1 KB
            auto* coarseBaseRow = reinterpret_cast<__ubuf__ int32_t*>(workF + 20096U);
            auto* coarseIdVec = reinterpret_cast<__ubuf__ int32_t*>(workF + 20160U);
            auto* t0H16 = reinterpret_cast<__ubuf__ half*>(workF + 20224U);          // 1 KB (32x16 halfs)
            auto* winHalf = reinterpret_cast<__ubuf__ half*>(workF + 20480U);        // 512 B (256 halfs)
            auto* locF = workF + 20608U;                                             // 1 KB
            auto* locI32 = reinterpret_cast<__ubuf__ int32_t*>(workF + 20864U);      // 1 KB
            auto* packWork = reinterpret_cast<__ubuf__ int32_t*>(workF + 21120U);    // 1 KB
            auto* cTmp = reinterpret_cast<__ubuf__ int32_t*>(workF + 21376U);        // 1 KB
            auto* cRaw = reinterpret_cast<__ubuf__ int32_t*>(workF + 21632U);        // 256 B
            auto* cLoc = reinterpret_cast<__ubuf__ int32_t*>(workF + 21696U);        // 256 B
            auto* fineOut = reinterpret_cast<__ubuf__ int32_t*>(workF + 21760U);     // 8 KB
            auto* coarseKeyOut = reinterpret_cast<__ubuf__ int32_t*>(workF + 23808U);// 1 KB
            auto* coarseRowOut = reinterpret_cast<__ubuf__ int32_t*>(workF + 24064U);// 1 KB

            // Build lookup templates while bank0 cold HBM load is in flight!
            {
                auto* tiPtr = reinterpret_cast<__ubuf__ int32_t*>(tmpF);
                #pragma unroll(1)
                for (int32_t i = 0; i < 16; ++i) tiPtr[i] = i;
                #pragma unroll(1)
                for (uint32_t g = 0U; g < 8U; ++g) {
                    #pragma unroll(1)
                    for (uint32_t c = 0U; c < 8U; ++c) {
                        fineBaseI32[g * 8U + c] = static_cast<int32_t>(g << fineShift);
                    }
                }
                #pragma unroll(1)
                for (uint32_t b = 0U; b < 4U; ++b) {
                    #pragma unroll(1)
                    for (uint32_t c = 0U; c < 8U; ++c) {
                        coarseBaseRow[b * 8U + c] = static_cast<int32_t>(b << coarseShift);
                        coarseIdVec[b * 8U + c] = static_cast<int32_t>(b);
                    }
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

                Mask64();
                auto* rowF = tmpF + 64U;
                auto* halfTmp = reinterpret_cast<__ubuf__ half*>(tmpF + 256U);
                auto* base16Lo = reinterpret_cast<__ubuf__ int16_t*>(tmpF + 320U);
                auto* base16Hi = reinterpret_cast<__ubuf__ int16_t*>(tmpF + 384U);
                vconv_s322f32(locF, tiPtr, 1, 1, 1, 8, 8);
                Mask128();
                vor(reinterpret_cast<__ubuf__ int16_t*>(fineBaseI32 + 64U),
                    reinterpret_cast<__ubuf__ int16_t*>(fineBaseI32),
                    reinterpret_cast<__ubuf__ int16_t*>(fineBaseI32), 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                Mask64();
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(rowF), reinterpret_cast<__ubuf__ uint32_t*>(locF), 1, 8, 2);
                Mask128();
                vor(reinterpret_cast<__ubuf__ int16_t*>(fineBaseI32 + 128U),
                    reinterpret_cast<__ubuf__ int16_t*>(fineBaseI32),
                    reinterpret_cast<__ubuf__ int16_t*>(fineBaseI32), 2, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                Mask64();
                vconv_f322f16r(halfTmp, rowF, 2, 1, 1, 4, 8);
                pipe_barrier(PIPE_V);
                Mask128();
                vconv_f162s16z(base16Lo, halfTmp, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadds(base16Hi, base16Lo, int16_t{16}, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vor(rowIdx16, base16Lo, base16Lo, 32, 1, 1, 1, 8, 0, 0);
                vor(rowIdx16 + 4096U, base16Hi, base16Hi, 32, 1, 1, 1, 8, 0, 0);
                pipe_barrier(PIPE_V);
            }

            uint32_t fineFlushStart = firstCoarse << 3;
            uint32_t coarseFlushStart = firstCoarse;
            uint32_t fineSlot = 0U, coarseSlot = 0U, curBank = 0U;

            #pragma unroll(1)
            for (uint32_t blk = firstCoarse; blk < endCoarse; blk += slabCoarse) {
                const uint32_t groups = (endCoarse - blk < slabCoarse) ? (endCoarse - blk) : slabCoarse;
                const uint32_t nf = groups << 3;
                const uint32_t pos = blk << coarseShift;
                const uint32_t validRows = (edges - pos < 1024U) ? (edges - pos) : 1024U;
                const event_t curEvt = curBank ? EVENT_ID2 : EVENT_ID1;
                const event_t nxtEvt = curBank ? EVENT_ID1 : EVENT_ID2;
                auto* cur = curBank ? bank1 : bank0;
                auto* nxt = curBank ? bank0 : bank1;

                wait_flag(PIPE_MTE2, PIPE_V, curEvt);
                if (blk + slabCoarse < endCoarse) {
                    if (blk > firstCoarse) wait_flag(PIPE_V, PIPE_MTE2, nxtEvt);
                    IssueCoarseSlabLoad(nxt, xGm, blk + slabCoarse, endCoarse, edges, nxtEvt);
                }

                if (validRows < 1024U) {
                    uint32_t padStart = validRows << COL_SHIFT;
                    auto* cur16 = reinterpret_cast<__ubuf__ uint16_t*>(cur);
                    if (padStart & 15U) {
                        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                        const uint32_t next16 = (padStart + 15U) & ~15U;
                        for (uint32_t i = padStart; i < next16; ++i) cur16[i] = uint16_t{0x7c00U};
                        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                        padStart = next16;
                    }
                    if (padStart < 8192U) {
                        const uint32_t rem = 8192U - padStart;
                        const uint32_t f128 = rem >> 7;
                        const uint32_t t128 = rem & 127U;
                        Mask128();
                        if (f128) vector_dup(cur16 + padStart, uint16_t{0x7c00U}, static_cast<uint8_t>(f128), 1, 1, 8, 0);
                        if (t128) {
                            if (t128 <= 64U) set_vector_mask(0ULL, (uint64_t{1} << t128) - 1ULL);
                            else set_vector_mask((uint64_t{1} << (t128 - 64U)) - 1ULL, ~0ULL);
                            vector_dup(cur16 + padStart + (f128 << 7), uint16_t{0x7c00U}, 1, 1, 1, 8, 0);
                        }
                        pipe_barrier(PIPE_V);
                    }
                }

                // Cross-block horizontal pack: 32 fine blocks x 256 halfs -> t0H16[32x16] & winHalf[256] (cuts 220 reps!)
                Mask128();
                vmin(minRep, cur, cur + 128U, 32, 1, 1, 1, 8, 16, 16);
                pipe_barrier(PIPE_V);
                Mask64();
                vmin(minRep, minRep, minRep + 64U, 32, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                Mask128();
                vmin(h0, minRep + 0U,  minRep + 32U, 4, 1, 8, 8, 8, 64, 64);
                vmin(h1, minRep + 16U, minRep + 48U, 4, 1, 8, 8, 8, 64, 64);
                pipe_barrier(PIPE_V);
                vmin(h0, h0, h1, 4, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                Mask64();
                vconv_f162f32(tmpF, h0, 8, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                vmin(tmpF2, tmpF, tmpF + 8U, 4, 1, 2, 2, 8, 16, 16);
                pipe_barrier(PIPE_V);
                vadds(tmpF,      tmpF2, 0.0f, 4, 2, 1, 16, 8);
                vadds(tmpF + 8U, tmpF2, 0.0f, 4, 2, 1, 16, 8);
                vconv_f322f16r(winHalf, tmpF2, 4, 1, 1, 4, 8);
                pipe_barrier(PIPE_V);
                vconv_f322f16r(t0H16, tmpF, 8, 1, 1, 4, 8);
                pipe_barrier(PIPE_V);

                // Direct src1BlkStride=0, src1RepStride=1 broadcast compare!
                Mask128();
                vcmpv_eq(mask,        cur,        t0H16, 32, 1, 1, 0, 8, 16, 1);
                vcmpv_eq(mask + 512U, cur + 128U, t0H16, 32, 1, 1, 0, 8, 16, 1);
                set_flag(PIPE_V, PIPE_MTE2, curEvt);
                pipe_barrier(PIPE_V);

                vsel(reinterpret_cast<__ubuf__ half*>(sel16),
                     reinterpret_cast<__ubuf__ half*>(rowIdx16),
                     reinterpret_cast<__ubuf__ half*>(sent16), 64, 1, 1, 1, 8, 8, 0, uint8_t{2});
                pipe_barrier(PIPE_V);

                // Cross-block horizontal int16 pack for sel16!
                vmin(sel16, sel16, sel16 + 4096U, 32, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                Mask64();
                vmin(sel16, sel16, sel16 + 64U, 32, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                Mask128();
                vmin(s0, sel16 + 0U,  sel16 + 32U, 4, 1, 8, 8, 8, 64, 64);
                vmin(s1, sel16 + 16U, sel16 + 48U, 4, 1, 8, 8, 8, 64, 64);
                pipe_barrier(PIPE_V);
                vmin(s0, s0, s1, 4, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                Mask64();
                vconv_s162f32(tmpF, s0, 8, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                vmin(locF, tmpF, tmpF + 8U, 4, 1, 2, 2, 8, 16, 16);
                pipe_barrier(PIPE_V);
                vconv_f322s32f(locI32, locF, 4, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(locI32, locI32, fineBaseI32, 4, 1, 1, 1, 8, 8, 8);

                // Encode 256 winning fine values -> fDst[0..255] = (rank16 << 16) | loc256!
                auto* fDst = fineOut + (fineSlot << COL_SHIFT);
                {
                    auto* mag16 = reinterpret_cast<__ubuf__ int16_t*>(fDst);
                    auto* sign16 = reinterpret_cast<__ubuf__ int16_t*>(packWork);
                    auto* wF = reinterpret_cast<__ubuf__ float*>(packWork);
                    auto* raw16 = reinterpret_cast<__ubuf__ int16_t*>(winHalf);
                    Mask128();
                    vand(mag16, raw16, c7fff, 2, 1, 1, 1, 8, 8, 0);
                    vshr(sign16, raw16, int32_t{15}, 2, 1, 1, 8, 8, false);
                    pipe_barrier(PIPE_V);
                    vor(sign16, sign16, c1, 2, 1, 1, 1, 8, 8, 0);
                    pipe_barrier(PIPE_V);
                    vmul(mag16, mag16, sign16, 2, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    Mask64();
                    vconv_s162f32(wF, mag16, 4, 1, 1, 8, 4);
                    pipe_barrier(PIPE_V);
                    vadds(wF, wF, 8454144.0f, 4, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vshl(reinterpret_cast<__ubuf__ uint32_t*>(fDst), reinterpret_cast<__ubuf__ uint32_t*>(packWork),
                         uint32_t{16}, 4, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadd(fDst, fDst, locI32, 4, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }

                // Fold 32 fine keys -> 4 coarse keys in 3 bare vmin<int32_t>!
                vmin(cTmp, fDst, fDst + 8U, 2, 1, 2, 2, 8, 16, 16);
                pipe_barrier(PIPE_V);
                vmin(cTmp + 128U, cTmp, cTmp + 8U, 1, 1, 2, 2, 8, 16, 16);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFULL);
                vmin(cRaw, cTmp + 128U, cTmp + 136U, 1, 1, 2, 2, 8, 16, 16);
                pipe_barrier(PIPE_V);

                auto* cKeyDst = coarseKeyOut + (coarseSlot << COL_SHIFT);
                auto* cRowDst = coarseRowOut + (coarseSlot << COL_SHIFT);
                Mask64(); // 64 uint16 = 32 int32 = 4 coarse blocks!
                vand(reinterpret_cast<__ubuf__ uint16_t*>(cLoc),
                     reinterpret_cast<__ubuf__ uint16_t*>(cRaw), cFFFF32, 1, 1, 1, 1, 8, 8, 0);
                vand(reinterpret_cast<__ubuf__ uint16_t*>(cKeyDst),
                     reinterpret_cast<__ubuf__ uint16_t*>(cRaw), cFFFF0000, 1, 1, 1, 1, 8, 8, 0);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFULL);
                vadd(cRowDst, cLoc, coarseBaseRow, 1, 1, 1, 1, 8, 8, 8);
                vadds(cTmp, coarseIdVec, static_cast<int32_t>(blk), 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadds(cRowDst, cRowDst, static_cast<int32_t>(pos), 1, 1, 1, 8, 8);
                vadd(cKeyDst, cKeyDst, cTmp, 1, 1, 1, 1, 8, 8, 8);
                Mask64();
                pipe_barrier(PIPE_V);

                fineSlot += nf;
                coarseSlot += groups;

                if (fineSlot + 32U > maxFinePkts || coarseSlot + slabCoarse > maxCoarsePkts ||
                    blk + groups == endCoarse) {
                    const uint32_t validFine = (fineFlushStart < fineM)
                        ? ((fineM - fineFlushStart < fineSlot) ? (fineM - fineFlushStart) : fineSlot) : 0U;
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    if (validFine) {
                        copy_ubuf_to_gm(gmFineKey + (fineFlushStart << COL_SHIFT), fineOut,
                                        0, 1, static_cast<uint16_t>(validFine), 0, 0);
                    }
                    copy_ubuf_to_gm(gmCoarseKey + (coarseFlushStart << COL_SHIFT), coarseKeyOut,
                                    0, 1, static_cast<uint16_t>(coarseSlot), 0, 0);
                    copy_ubuf_to_gm(gmCoarseRow + (coarseFlushStart << COL_SHIFT), coarseRowOut,
                                    0, 1, static_cast<uint16_t>(coarseSlot), 0, 0);
                    if (blk + groups < endCoarse) {
                        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    }
                    fineFlushStart += fineSlot;
                    coarseFlushStart += coarseSlot;
                    fineSlot = 0U;
                    coarseSlot = 0U;
                }
                curBank ^= 1U;
            }
            const uint32_t batches = (endCoarse - firstCoarse + slabCoarse - 1U) / slabCoarse;
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            if (batches > 1U) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        }

        // Non-blocking bare-CCE FFTS barrier #1 (flag 14)!
        pipe_barrier(PIPE_MTE3);
        ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
        if (firstCoarse < endCoarse) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
    }

    __aicore__ inline void Merge3Keys(__ubuf__ int32_t* dstKey, __ubuf__ int32_t* tmpKey,
                                      uint32_t sufAddr, uint32_t topAddr, uint32_t preAddr,
                                      __ubuf__ uint32_t* oSuf, __ubuf__ uint32_t* oLo,
                                      __ubuf__ uint32_t* oHi, __ubuf__ uint32_t* oPre, uint8_t repeats) {
        Mask128();
        vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(dstKey), oSuf, sufAddr, 8, 1, repeats);
        const uint32_t addrs[3] = {topAddr, topAddr, preAddr};
        __ubuf__ uint32_t* const offs[3] = {oLo, oHi, oPre};
        #pragma unroll(1)
        for (uint32_t s = 0U; s < 3U; ++s) {
            Mask128();
            vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(tmpKey), offs[s], addrs[s], 8, 1, repeats);
            pipe_barrier(PIPE_V);
            Mask64();
            vmin(dstKey, dstKey, tmpKey, repeats, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }

    // Phase 2: Split Precompute Part A (hidden in FFTS #1) + Part B (hidden in 50KB gmCoarse MTE2!) + Pure vmin GroupIndex!
    __aicore__ inline void LoadAndBuildGroupIndex(__ubuf__ uint8_t* mask0, __ubuf__ int64_t* ptrs,
                                                  uint32_t rows, __ubuf__ int32_t* pre, __ubuf__ int32_t* suf,
                                                  __ubuf__ int32_t* upper, __ubuf__ int32_t* coarseRow32,
                                                  __ubuf__ float* scratch, const __gm__ int32_t* gmCoarseKey,
                                                  const __gm__ int32_t* gmCoarseRow, uint32_t coarseM,
                                                  uint32_t groups, uint32_t paddedM, uint32_t sentinelSlot,
                                                  uint32_t edges) {
        int32_t sentKey = (int32_t{32767} << 16) | static_cast<int32_t>(coarseM);
        const uint32_t vecRows = (rows + ROW - 1U) & ~(ROW - 1U);
        const auto vReps = static_cast<uint8_t>(vecRows >> 6);
        auto* sI32 = reinterpret_cast<__ubuf__ int32_t*>(scratch);
        auto* lower = scratch;
        auto* upperF = scratch + 512U;
        auto* first = sI32 + 1024U;
        auto* last = sI32 + 1536U;
        auto* lo = sI32 + 2048U;
        auto* hi = sI32 + 2560U;
        auto* gFirst = sI32 + 3072U;
        auto* gLast = sI32 + 3584U;
        auto* length = sI32 + 4096U;
        auto* level = sI32 + 4608U;
        auto* power = sI32 + 5120U;
        auto* table = sI32 + 5632U;
        auto* work = scratch + 5632U;
        auto* zeroIV = reinterpret_cast<__ubuf__ int32_t*>(mask0 + 1024U);
        auto* oneIV = reinterpret_cast<__ubuf__ int32_t*>(mask0 + 1280U);
        auto* maxCmIV = reinterpret_cast<__ubuf__ int32_t*>(mask0 + 1536U);

        // HIDDEN INSIDE FFTS #1: Pad pre/coarseRow32 + Precompute Part A!
        Mask64();
        const uint32_t padEl = (paddedM + 1U - coarseM) << COL_SHIFT;
        const uint32_t f64 = padEl >> 6;
        const uint32_t t64 = padEl & 63U;
        auto* pPad = pre + (coarseM << COL_SHIFT);
        if (f64) vector_dup(pPad, sentKey, static_cast<uint8_t>(f64), 1, 1, 8, 0);
        if (t64) {
            set_vector_mask(0ULL, (uint64_t{1} << t64) - 1ULL);
            vector_dup(pPad + (f64 << 6), sentKey, 1, 1, 1, 8, 0);
        }
        set_vector_mask(0ULL, 0xFFULL);
        vector_dup(coarseRow32 + (coarseM << COL_SHIFT), static_cast<int32_t>(edges), 1, 1, 1, 8, 0);
        Mask64();

        if (rows) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            #pragma unroll(1)
            for (int32_t i = 0; i < 8; ++i) gFirst[i] = i;
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            set_vector_mask(0ULL, 0xFFULL);
            vadds(gFirst + 8U, gFirst, int32_t{8}, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFULL);
            vadds(gFirst + 16U, gFirst, int32_t{16}, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vadds(gFirst + 32U, gFirst, int32_t{32}, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            Mask64();
            #pragma unroll(1)
            for (uint32_t step = 64U; step < vecRows; step <<= 1) {
                const uint32_t cnt = (vecRows - step < step) ? (vecRows - step) : step;
                vadds(gFirst + step, gFirst, static_cast<int32_t>(step),
                      static_cast<uint8_t>(cnt >> 6), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
            vector_dup(zeroIV, int32_t{0}, 1, 1, 1, 8, 0);
            vector_dup(oneIV, int32_t{1}, 1, 1, 1, 8, 0);
            vector_dup(maxCmIV, static_cast<int32_t>(coarseM - 1U), 1, 1, 1, 8, 0);
            if (rows < vecRows) {
                vector_dup(length + (vecRows - 64U), int32_t{0}, 1, 1, 1, 8, 0);
                vector_dup(level + (vecRows - 64U), int32_t{0}, 1, 1, 1, 8, 0);
            }
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(gFirst),
                 reinterpret_cast<__ubuf__ uint32_t*>(gFirst), uint32_t{3}, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            const uint32_t ptrAddr = UbOff(ptrs);
            const uint32_t fullR = rows >> 6;
            const uint32_t tailR = rows & 63U;
            if (fullR) {
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(length),
                        reinterpret_cast<__ubuf__ uint32_t*>(gFirst), ptrAddr, 8U, static_cast<uint8_t>(fullR));
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(level),
                        reinterpret_cast<__ubuf__ uint32_t*>(gFirst), ptrAddr + 8U, 8U, static_cast<uint8_t>(fullR));
            }
            if (tailR) {
                set_vector_mask(0ULL, (uint64_t{1} << tailR) - 1ULL);
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(length + (fullR << 6)),
                        reinterpret_cast<__ubuf__ uint32_t*>(gFirst + (fullR << 6)), ptrAddr, 8U, 1U);
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(level + (fullR << 6)),
                        reinterpret_cast<__ubuf__ uint32_t*>(gFirst + (fullR << 6)), ptrAddr + 8U, 8U, 1U);
                Mask64();
            }
            pipe_barrier(PIPE_V);

            vconv_s322f32(lower, length, vReps, 1, 1, 8, 8);
            vconv_s322f32(upperF, level, vReps, 1, 1, 8, 8);
            vshr(reinterpret_cast<__ubuf__ uint32_t*>(first),
                 reinterpret_cast<__ubuf__ uint32_t*>(length), coarseShift, vReps, 1, 1, 8, 8, false);
            vadds(last, level, int32_t{-1}, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmin(first, first, maxCmIV, vReps, 1, 1, 1, 8, 8, 0);
            vmax(last, last, zeroIV, vReps, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vshr(reinterpret_cast<__ubuf__ uint32_t*>(last),
                 reinterpret_cast<__ubuf__ uint32_t*>(last), coarseShift, vReps, 1, 1, 8, 8, false);
            vshr(reinterpret_cast<__ubuf__ uint32_t*>(gFirst),
                 reinterpret_cast<__ubuf__ uint32_t*>(first), groupShift, vReps, 1, 1, 8, 8, false);
            pipe_barrier(PIPE_V);
            vmin(last, last, maxCmIV, vReps, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vshr(reinterpret_cast<__ubuf__ uint32_t*>(gLast),
                 reinterpret_cast<__ubuf__ uint32_t*>(last), groupShift, vReps, 1, 1, 8, 8, false);
            vadds(gFirst, gFirst, int32_t{1}, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmin(gFirst, gFirst, gLast, vReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsub(length, gLast, gFirst, vReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmin(gLast, length, oneIV, vReps, 1, 1, 1, 8, 8, 0);
            vmax(length, length, oneIV, vReps, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
        }

        // Wait FFTS #1 and IMMEDIATELY launch 50KB gmCoarseKey + gmCoarseRow MTE2!
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag_dev(14);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        copy_gm_to_ubuf(pre, const_cast<__gm__ int32_t*>(gmCoarseKey), 0, 1, static_cast<uint16_t>(coarseM), 0, 0);
        copy_gm_to_ubuf(coarseRow32, const_cast<__gm__ int32_t*>(gmCoarseRow), 0, 1, static_cast<uint16_t>(coarseM), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        // HIDDEN INSIDE 50KB MTE2: Precompute Part B (log2 -> lo/hi byte offsets)!
        if (rows) {
            const int32_t sentBytes = static_cast<int32_t>(sentinelSlot * packetBytes);
            auto* gp1IV = reinterpret_cast<__ubuf__ int32_t*>(mask0 + 1792U);
            vector_dup(gp1IV, static_cast<int32_t>(groups + 1U), 1, 1, 1, 8, 0);
            vconv_s322f32(work, length, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vshr(reinterpret_cast<__ubuf__ uint32_t*>(level),
                 reinterpret_cast<__ubuf__ uint32_t*>(work), uint32_t{23}, vReps, 1, 1, 8, 8, false);
            pipe_barrier(PIPE_V);
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(work),
                 reinterpret_cast<__ubuf__ uint32_t*>(level), uint32_t{23}, vReps, 1, 1, 8, 8);
            vadds(level, level, int32_t{-127}, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vconv_f322s32f(power, work, vReps, 1, 1, 8, 8);
            vmul(table, level, gp1IV, vReps, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vsub(table, table, power, vReps, 1, 1, 1, 8, 8, 8);
            vsub(hi, length, power, vReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(table, table, int32_t{1}, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(lo, table, gFirst, vReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(hi, lo, hi, vReps, 1, 1, 1, 8, 8, 8);
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(first),
                 reinterpret_cast<__ubuf__ uint32_t*>(first), uint32_t{5}, vReps, 1, 1, 8, 8);
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(last),
                 reinterpret_cast<__ubuf__ uint32_t*>(last), uint32_t{5}, vReps, 1, 1, 8, 8);
            vsub(gLast, zeroIV, gLast, vReps, 1, 1, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(lo),
                 reinterpret_cast<__ubuf__ uint32_t*>(lo), uint32_t{5}, vReps, 1, 1, 8, 8);
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(hi),
                 reinterpret_cast<__ubuf__ uint32_t*>(hi), uint32_t{5}, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(lo, lo, -sentBytes, vReps, 1, 1, 8, 8);
            vadds(hi, hi, -sentBytes, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            Mask128();
            vand(reinterpret_cast<__ubuf__ int16_t*>(lo), reinterpret_cast<__ubuf__ int16_t*>(lo),
                 reinterpret_cast<__ubuf__ int16_t*>(gLast), vReps, 1, 1, 1, 8, 8, 8);
            vand(reinterpret_cast<__ubuf__ int16_t*>(hi), reinterpret_cast<__ubuf__ int16_t*>(hi),
                 reinterpret_cast<__ubuf__ int16_t*>(gLast), vReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            Mask64();
            vadds(lo, lo, sentBytes, vReps, 1, 1, 8, 8);
            vadds(hi, hi, sentBytes, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }

        // Wait gmCoarseKey/Row MTE2 -> build pure vmin<int32_t> pre/suf + upperST!
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        copy_ubuf_to_ubuf(suf, pre, 0, 1, static_cast<uint16_t>(paddedM + 1U), 0, 0);
        pipe_barrier(PIPE_V);

        const auto gReps = static_cast<uint8_t>(groups);
        const auto g2Reps = static_cast<uint8_t>((groups + 1U) >> 1);
        Mask64();
        vmin(pre + 8U, pre + 8U, pre,      gReps, 2, 2, 2, 16, 16, 16);
        vmin(suf,      suf,      suf + 8U, gReps, 2, 2, 2, 16, 16, 16);
        pipe_barrier(PIPE_V);
        vmin(pre + 16U, pre + 16U, pre + 8U,  g2Reps, 4, 4, 4, 32, 32, 32);
        vmin(pre + 24U, pre + 24U, pre + 8U,  g2Reps, 4, 4, 4, 32, 32, 32);
        vmin(suf,       suf,       suf + 16U, g2Reps, 4, 4, 4, 32, 32, 32);
        vmin(suf + 8U,  suf + 8U,  suf + 16U, g2Reps, 4, 4, 4, 32, 32, 32);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vmin(pre + 32U, pre + 32U, pre + 24U, static_cast<uint8_t>(groups << 1), 1, 1, 0, 8, 8, 8);
        vmin(suf,       suf,       suf + 32U, static_cast<uint8_t>(groups << 1), 1, 1, 0, 8, 8, 8);
        pipe_barrier(PIPE_V);
        Mask64();
        vmin(pre + 64U, pre + 64U, pre + 56U, gReps, 1, 1, 0, 16, 16, 16);
        vmin(suf,       suf,       suf + 64U, gReps, 1, 1, 0, 16, 16, 16);
        pipe_barrier(PIPE_V);

        // Extract upper[0..groups-1] from suf[g*16] & build upperST with bare vmin<int32_t>!
        set_vector_mask(0ULL, 0xFFULL);
        vadds(upper, suf, int32_t{0}, gReps, 1, 1, 1, static_cast<uint8_t>(localGroup));
        pipe_barrier(PIPE_V);
        uint32_t prev = 0U, next = groups;
        #pragma unroll(1)
        for (uint32_t w = 2U; w <= groups; w <<= 1) {
            const uint32_t valid = groups - w + 1U;
            const uint32_t cnt = valid << COL_SHIFT;
            const uint32_t f64u = cnt & ~63U;
            auto* dU = upper + (next << COL_SHIFT);
            auto* lU = upper + (prev << COL_SHIFT);
            auto* rU = upper + ((prev + (w >> 1)) << COL_SHIFT);
            if (f64u) { Mask64(); vmin(dU, lU, rU, static_cast<uint8_t>(f64u >> 6), 1, 1, 1, 8, 8, 8); }
            if (cnt > f64u) {
                set_vector_mask(0ULL, (uint64_t{1} << (cnt - f64u)) - 1ULL);
                vmin(dU + f64u, lU + f64u, rU + f64u, 1, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);
            prev = next;
            next += valid;
        }
        set_vector_mask(0ULL, 0xFFULL);
        vector_dup(upper + (sentinelSlot << COL_SHIFT), sentKey, 1, 1, 1, 8, 0);
        Mask64();
        pipe_barrier(PIPE_V);
    }

    // Phase 3a: Records SEPARATE missL / missR flags per row (91% of U3 misses are missL-only!).
    __aicore__ inline uint32_t VectorGroupEnvelopes256(__ubuf__ uint8_t* mask, uint32_t rows, float sentinelF,
                                                       __ubuf__ int32_t* pre, __ubuf__ int32_t* suf,
                                                       __ubuf__ int32_t* upper, __ubuf__ int32_t* coarseRow32,
                                                       __ubuf__ float* out, __ubuf__ float* ids,
                                                       __ubuf__ float* scratch, __ubuf__ uint32_t* failedPtr,
                                                       __ubuf__ uint16_t* cFFFF32, __ubuf__ int32_t* colByteOff32) {
        constexpr uint32_t batch = 128U, plane = batch * COLS;
        constexpr uint32_t maskBytesPerBatch = plane >> 3;
        auto* sI32 = reinterpret_cast<__ubuf__ int32_t*>(scratch);
        auto* sU32 = reinterpret_cast<__ubuf__ uint32_t*>(scratch);
        auto* lower = scratch;
        auto* upperF = scratch + 512U;
        auto* first = sU32 + 1024U;
        auto* last = sU32 + 1536U;
        auto* lo = sU32 + 2048U;
        auto* hi = sU32 + 2560U;
        auto* oKey = sI32 + 3072U;
        auto* tmpKey = sI32 + 4096U;
        auto* oRowI32 = sI32 + 5120U;
        auto* v1 = scratch + 3072U;
        auto* i1 = scratch + 4096U;

        const uint32_t preAddr = UbOff(pre), sufAddr = UbOff(suf), topAddr = UbOff(upper), crAddr = UbOff(coarseRow32);
        auto* belowEnd = mask + 256U;
        auto* nonempty = mask + 512U;
        auto* batchMissL = mask + 1024U; // 4 x 128B = 512B [1024..1536)
        auto* batchMissR = mask + 1536U; // 4 x 128B = 512B [1536..2048)
        auto* zeroVec = reinterpret_cast<__ubuf__ float*>(mask + 2048U);
        auto* sentVec = reinterpret_cast<__ubuf__ float*>(mask + 2304U);

        Mask64();
        vector_dup(zeroVec, 0.0f, 1, 1, 1, 8, 0);
        vector_dup(sentVec, sentinelF, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);

        #pragma unroll(1)
        for (uint32_t pos = 0U; pos < rows; pos += batch) {
            const uint32_t n = (rows - pos < batch) ? (rows - pos) : batch;
            const auto reps = static_cast<uint8_t>((n + 7U) >> 3);
            auto* oV = out + (pos << COL_SHIFT);
            auto* oI = ids + (pos << COL_SHIFT);

            Merge3Keys(oKey, tmpKey, sufAddr, topAddr, preAddr, first + pos, lo + pos, hi + pos, last + pos, reps);

            Mask128();
            vand(reinterpret_cast<__ubuf__ uint16_t*>(tmpKey), reinterpret_cast<__ubuf__ uint16_t*>(oKey),
                 cFFFF32, reps, 1, 1, 1, 8, 8, 0);
            Mask64();
            vshr(oKey, oKey, int32_t{16}, reps, 1, 1, 8, 8, false);
            pipe_barrier(PIPE_V);
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(tmpKey),
                 reinterpret_cast<__ubuf__ uint32_t*>(tmpKey), uint32_t{5}, reps, 1, 1, 8, 8);
            vconv_s322f32(oV, oKey, reps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(tmpKey, tmpKey, colByteOff32, reps, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(oRowI32),
                    reinterpret_cast<__ubuf__ uint32_t*>(tmpKey), crAddr, 8, reps);
            pipe_barrier(PIPE_V);

            vconv_s322f32(oI, oRowI32, reps, 1, 1, 8, 8);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(v1), reinterpret_cast<__ubuf__ uint32_t*>(lower + pos), 1, 8, reps);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(i1), reinterpret_cast<__ubuf__ uint32_t*>(upperF + pos), 1, 8, reps);
            pipe_barrier(PIPE_V);
            vcmpv_lt(nonempty, v1, i1, reps, 1, 1, 1, 8, 8, 8);
            vcmpv_ge(mask,     oI, v1, reps, 1, 1, 1, 8, 8, 8);
            vcmpv_lt(belowEnd, oI, i1, reps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            BindCmpMask(1U);
            vsel(oV, oV, zeroVec, reps, 1, 1, 1, 8, 8, 0, uint8_t{2});
            vsel(oI, oI, sentVec, reps, 1, 1, 1, 8, 8, 0, uint8_t{2});

            auto* mL16 = reinterpret_cast<__ubuf__ int16_t*>(batchMissL + (pos >> 7) * maskBytesPerBatch);
            auto* mR16 = reinterpret_cast<__ubuf__ int16_t*>(batchMissR + (pos >> 7) * maskBytesPerBatch);
            auto* ge16 = reinterpret_cast<__ubuf__ int16_t*>(mask);
            auto* lt16 = reinterpret_cast<__ubuf__ int16_t*>(belowEnd);
            auto* ne16 = reinterpret_cast<__ubuf__ int16_t*>(nonempty);
            Mask64();
            vnot(ge16, ge16, 1, 1, 1, 8, 8);
            vnot(lt16, lt16, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vand(mL16, ge16, ne16, 1, 1, 1, 1, 8, 8, 8);
            vand(mR16, lt16, ne16, 1, 1, 1, 1, 8, 8, 8);
            BindCmpMask(0U);
        }

        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        uint32_t failed = 0U;
        #pragma unroll(1)
        for (uint32_t pos = 0U; pos < rows; pos += batch) {
            const uint32_t n = (rows - pos < batch) ? (rows - pos) : batch;
            const auto* mL64 = reinterpret_cast<const __ubuf__ uint64_t*>(batchMissL + (pos >> 7) * maskBytesPerBatch);
            const auto* mR64 = reinterpret_cast<const __ubuf__ uint64_t*>(batchMissR + (pos >> 7) * maskBytesPerBatch);
            #pragma unroll(1)
            for (uint32_t offset = 0U; offset < n; offset += 8U) {
                uint64_t mL = mL64[offset >> 3];
                uint64_t mR = mR64[offset >> 3];
                if (n - offset < 8U) {
                    const uint64_t keep = (uint64_t{1} << ((n - offset) << 3)) - 1ULL;
                    mL &= keep;
                    mR &= keep;
                }
                uint64_t m = mL | mR;
                while (m) {
                    const uint32_t lane = static_cast<uint32_t>(GetSFFValue<1>(m)) >> 3;
                    uint32_t fl = (pos + offset + lane);
                    if ((mL >> (lane << 3)) & 0xFFULL) fl |= FLAG_LEFT;
                    if ((mR >> (lane << 3)) & 0xFFULL) fl |= FLAG_RIGHT;
                    failedPtr[failed++] = fl;
                    m &= ~(uint64_t{255} << (lane << 3));
                }
            }
        }
        return failed;
    }

    // Phase 3b: 1-Sided missL/missR + Concurrent rareN DMA + Zero In-Loop V_S Stall + L1-cached row metadata!
    __aicore__ inline void ResolveCoarseMissesWithFine32(__ubuf__ uint8_t* mask, const __ubuf__ int64_t* ptrAddr,
                                                         uint32_t failed, float sentinelF, uint32_t groups,
                                                         uint32_t paddedM, uint32_t sentinelSlot,
                                                         const __gm__ int32_t* gmCoarseKey,
                                                         const __gm__ int32_t* gmFineKey,
                                                         __ubuf__ int32_t* pre, __ubuf__ int32_t* suf,
                                                         __ubuf__ int32_t* upper, __ubuf__ int32_t* coarseRow32,
                                                         __ubuf__ float* outPtr, __ubuf__ float* idsPtr,
                                                         __ubuf__ float* scratch, __ubuf__ uint32_t* failedPtr,
                                                         __ubuf__ uint16_t* cFFFF32, __ubuf__ int32_t* colByteOff32) {
        auto* actPtr = reinterpret_cast<__ubuf__ uint32_t*>(scratch); // [0..512)
        auto* actFlags = actPtr + 512U;                               // [512..1024)

        uint32_t nAll = 0U;
        set_vector_mask(0ULL, 0xFFULL);
        #pragma unroll(1)
        for (uint32_t j = 0U; j < failed; ++j) {
            const uint32_t entry = failedPtr[j];
            const uint32_t r = entry & ROW_MASK;
            const uint32_t b = static_cast<uint32_t>(ptrAddr[r]);
            const uint32_t e = static_cast<uint32_t>(ptrAddr[r + 1U]);
            if ((b >> fineShift) == ((e - 1U) >> fineShift)) {
                failedPtr[j] = r | FLAG_SHORT;
                vector_dup(outPtr + (r << COL_SHIFT), 32767.0f, 1, 1, 1, 8, 0);
                vector_dup(idsPtr + (r << COL_SHIFT), sentinelF, 1, 1, 1, 8, 0);
            } else {
                actPtr[nAll] = (j << 16) | r;
                actFlags[nAll] = entry & (FLAG_LEFT | FLAG_RIGHT);
                ++nAll;
            }
        }
        Mask64();
        if (!nAll) {
            pipe_barrier(PIPE_V);
            return;
        }

        const uint32_t preSentB = paddedM * packetBytes;
        const uint32_t uppSentB = sentinelSlot * packetBytes;
        const uint32_t preAddr = UbOff(pre), sufAddr = UbOff(suf), topAddr = UbOff(upper), crAddr = UbOff(coarseRow32);

        auto* sI32 = reinterpret_cast<__ubuf__ int32_t*>(scratch);
        auto* bPtr = sI32 + 1024U;
        auto* ePtr = bPtr + 8U;
        auto* blPtr = bPtr + 16U;
        auto* brPtr = bPtr + 24U;
        auto* pSuf = reinterpret_cast<__ubuf__ uint32_t*>(sI32 + 1088U);
        auto* pLo = pSuf + 8U;
        auto* pHi = pSuf + 16U;
        auto* pPre = pSuf + 24U;

        auto* cInKey = sI32 + 1152U;
        auto* tmpK = sI32 + 1216U;
        auto* keyArr = sI32 + 1280U; // 4 x 64 int32

        auto* cInV = scratch + 1536U;
        auto* cInI = scratch + 1600U;
        auto* rankArr = scratch + 1664U; // 4 x 64 float
        auto* rowArr = scratch + 1920U;  // 4 x 64 float
        auto* lowVec = scratch + 2176U;
        auto* highVec = scratch + 2240U;
        auto* bLBaseVec = scratch + 2304U;
        auto* bRBaseVec = scratch + 2368U;
        auto* bF4 = scratch + 2432U;
        auto* slotBuf = sI32 + 2560U;  // 1024 int32s (4 KB = 8 slots x 16 pkts)
        auto* foldTmp = sI32 + 3584U;  // 512 int32s (2 KB)
        auto* recheckPacked = reinterpret_cast<__ubuf__ uint32_t*>(sI32 + 4096U); // 2 KB (512 entries)
        auto* allNeedL = reinterpret_cast<__ubuf__ uint8_t*>(scratch + 4608U);    // 2 KB (64 x 32B)
        auto* allNeedR = reinterpret_cast<__ubuf__ uint8_t*>(scratch + 5120U);    // 2 KB
        auto* allBadL  = reinterpret_cast<__ubuf__ uint8_t*>(scratch + 5632U);    // 2 KB
        auto* allBadR  = reinterpret_cast<__ubuf__ uint8_t*>(scratch + 6144U);    // 2 KB

        uint32_t recheckCnt = 0U;
        uint32_t rRow[8], rB[8], rE[8];
        uint8_t rMd[8], rareOwner[4];
        uint32_t rareInL[4], rareCnt[4];
        uint8_t batchN[64], batchMd[512]; // 576 B stack!

        #pragma unroll(1)
        for (uint32_t pass = 0U; pass < 2U; ++pass) {
            const uint32_t totalN = (pass == 0U) ? nAll : recheckCnt;
            if (totalN == 0U) break;

            uint32_t batchCnt = 0U;
            bool needWaitMeta = false;

            #pragma unroll(1)
            for (uint32_t off = 0U; off < totalN; ) {
                if (needWaitMeta) {
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
                    needWaitMeta = false;
                }
                uint32_t n = 0U, rareN = 0U;
                while (off < totalN) {
                    const uint32_t packed = (pass == 0U) ? actPtr[off] : recheckPacked[off];
                    const uint32_t fl = (pass == 0U) ? actFlags[off] : (FLAG_LEFT | FLAG_RIGHT);
                    const uint32_t r = packed & ROW_MASK;
                    const uint32_t b = static_cast<uint32_t>(ptrAddr[r]);
                    const uint32_t e = static_cast<uint32_t>(ptrAddr[r + 1U]);
                    const uint32_t bL = b >> coarseShift, bR = (e - 1U) >> coarseShift;

                    uint8_t md = 0U;
                    uint32_t inL = bL + 1U, inR = bR;
                    if (bL < bR && (fl == FLAG_LEFT)) {
                        md = 1U; inL = bL + 1U; inR = bR;
                    } else if (bL < bR && (fl == FLAG_RIGHT)) {
                        md = 2U; inL = bL; inR = bR - 1U;
                    } else {
                        md = 0U; inL = bL + 1U; inR = (bR > 0U) ? (bR - 1U) : 0U;
                    }

                    bool isRare = false;
                    uint32_t sB = preSentB, loB = uppSentB, hiB = uppSentB, pB = preSentB;
                    const bool hasCoarse = (md == 0U) ? (bL + 1U < bR) : (inL <= inR);
                    if (hasCoarse) {
                        const uint32_t gL = inL >> groupShift, gR = inR >> groupShift;
                        if (gL < gR) {
                            sB = inL * packetBytes;
                            pB = inR * packetBytes;
                            const uint32_t gap = gR - gL - 1U;
                            if (gap) {
                                const uint32_t lvGap = FloorLog(gap);
                                const uint32_t wGap = 1U << lvGap;
                                const uint32_t tbl = TableOffset(groups, lvGap, wGap);
                                loB = (tbl + gL + 1U) * packetBytes;
                                if (gap != wGap) hiB = (tbl + gR - wGap) * packetBytes;
                            }
                        } else if (inL == (gL << groupShift)) {
                            pB = inR * packetBytes;
                        } else if (inR == ((gL << groupShift) + localGroup - 1U)) {
                            sB = inL * packetBytes;
                        } else {
                            isRare = true;
                        }
                    }
                    const uint32_t needSlots = isRare ? 2U : 1U;
                    if (n + rareN + needSlots > 8U) break;

                    rRow[n] = r; rB[n] = b; rE[n] = e; rMd[n] = md;
                    batchMd[off] = md;
                    bPtr[n] = static_cast<int32_t>(b);
                    ePtr[n] = static_cast<int32_t>(e);
                    blPtr[n] = static_cast<int32_t>(bL << coarseShift);
                    brPtr[n] = static_cast<int32_t>(bR << coarseShift);
                    pSuf[n] = sB; pLo[n] = loB; pHi[n] = hiB; pPre[n] = pB;
                    if (isRare) {
                        rareInL[rareN] = inL;
                        rareCnt[rareN] = inR - inL + 1U;
                        rareOwner[rareN] = static_cast<uint8_t>(n);
                        ++rareN;
                    }
                    ++n;
                    ++off;
                }
                batchN[batchCnt] = static_cast<uint8_t>(n);
                #pragma unroll(1)
                for (uint32_t k = n; k < 8U; ++k) {
                    bPtr[k] = 0; ePtr[k] = 0; blPtr[k] = 0; brPtr[k] = 0;
                    pSuf[k] = preSentB; pLo[k] = uppSentB; pHi[k] = uppSentB; pPre[k] = preSentB;
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

                Merge3Keys(cInKey, tmpK, sufAddr, topAddr, preAddr, pSuf, pLo, pHi, pPre, 1);

                const uint32_t totalSlots = n + rareN;
                Mask64();
                vector_dup(slotBuf, int32_t{0x7fff0000}, static_cast<uint8_t>(totalSlots << 1), 1, 1, 8, 0);
                vconv_s322f32(bF4, bPtr, 1, 1, 1, 8, 8);
                // Signal PIPE_S that bPtr/pSuf are 100% consumed -> next batch hides behind V!
                set_flag(PIPE_V, PIPE_S, EVENT_ID3);
                needWaitMeta = true;
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

                // Concurrent gmFineKey + rare gmCoarseKey DMA!
                #pragma unroll(1)
                for (uint32_t k = 0U; k < n; ++k) {
                    const uint32_t b = rB[k], e = rE[k];
                    const uint32_t bL = b >> coarseShift, bR = (e - 1U) >> coarseShift;
                    const uint32_t fL = b >> fineShift, fR = (e - 1U) >> fineShift;
                    const uint8_t md = rMd[k];
                    if (bL == bR) {
                        copy_gm_to_ubuf(slotBuf + (k << 7), const_cast<__gm__ int32_t*>(gmFineKey + (fL << COL_SHIFT)),
                                        0, 1, static_cast<uint16_t>(fR - fL), 0, 0);
                        copy_gm_to_ubuf(slotBuf + (k << 7) + 120U, const_cast<__gm__ int32_t*>(gmFineKey + (fR << COL_SHIFT)),
                                        0, 1, 1, 0, 0);
                    } else {
                        if (md != 2U) {
                            const uint32_t lCnt = ((bL + 1U) << 3) - fL;
                            copy_gm_to_ubuf(slotBuf + (k << 7), const_cast<__gm__ int32_t*>(gmFineKey + (fL << COL_SHIFT)),
                                            0, 1, static_cast<uint16_t>(lCnt), 0, 0);
                        }
                        if (md != 1U) {
                            const uint32_t rStart = bR << 3;
                            const uint32_t rCnt = fR - rStart + 1U;
                            copy_gm_to_ubuf(slotBuf + (k << 7) + ((16U - rCnt) << COL_SHIFT),
                                            const_cast<__gm__ int32_t*>(gmFineKey + (rStart << COL_SHIFT)),
                                            0, 1, static_cast<uint16_t>(rCnt), 0, 0);
                        }
                    }
                }
                #pragma unroll(1)
                for (uint32_t q = 0U; q < rareN; ++q) {
                    copy_gm_to_ubuf(slotBuf + ((n + q) << 7),
                                    const_cast<__gm__ int32_t*>(gmCoarseKey + (rareInL[q] << COL_SHIFT)),
                                    0, 1, static_cast<uint16_t>(rareCnt[q]), 0, 0);
                }
                pipe_barrier(PIPE_V);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(lowVec),    reinterpret_cast<__ubuf__ uint32_t*>(bF4),        1, 8, 1);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(highVec),   reinterpret_cast<__ubuf__ uint32_t*>(bF4 + 8U),   1, 8, 1);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bLBaseVec), reinterpret_cast<__ubuf__ uint32_t*>(bF4 + 16U),  1, 8, 1);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bRBaseVec), reinterpret_cast<__ubuf__ uint32_t*>(bF4 + 24U),  1, 8, 1);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

                // Extract guard blocks (only for first n fine slots), mask them out, and fold totalSlots 16->2!
                const auto nReps = static_cast<uint8_t>(n);
                set_vector_mask(0ULL, 0xFFULL);
                vadds(keyArr + 128U, slotBuf,        int32_t{0}, nReps, 1, 1, 1, 16);
                vadds(keyArr + 192U, slotBuf + 120U, int32_t{0}, nReps, 1, 1, 1, 16);
                pipe_barrier(PIPE_V);
                vector_dup(slotBuf,        int32_t{0x7fff0000}, nReps, 1, 1, 16, 0);
                vector_dup(slotBuf + 120U, int32_t{0x7fff0000}, nReps, 1, 1, 16, 0);
                pipe_barrier(PIPE_V);
                Mask64();
                vmin(foldTmp, slotBuf, slotBuf + 8U, static_cast<uint8_t>(totalSlots),             1, 2, 2, 8, 16, 16); pipe_barrier(PIPE_V);
                vmin(slotBuf, foldTmp, foldTmp + 8U, static_cast<uint8_t>((totalSlots + 1U) >> 1), 1, 2, 2, 8, 16, 16); pipe_barrier(PIPE_V);
                vmin(foldTmp, slotBuf, slotBuf + 8U, static_cast<uint8_t>((totalSlots + 3U) >> 2), 1, 2, 2, 8, 16, 16); pipe_barrier(PIPE_V);

                if (rareN) {
                    auto* rSrc = foldTmp + (n << 4);
                    vmin(slotBuf, rSrc, rSrc + 8U, 1, 1, 2, 2, 8, 16, 16);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, 0xFFFFULL);
                    #pragma unroll(1)
                for (uint32_t q = 0U; q < rareN; ++q) {
                        CopyRow32V(cInKey + (static_cast<uint32_t>(rareOwner[q]) << COL_SHIFT), slotBuf + (q << COL_SHIFT));
                    }
                    pipe_barrier(PIPE_V);
                }

                // Decode cInKey -> (cInV, cInI) via vgather(coarseRow32)!
                Mask128();
                vand(reinterpret_cast<__ubuf__ uint16_t*>(tmpK),
                     reinterpret_cast<__ubuf__ uint16_t*>(cInKey), cFFFF32, 1, 1, 1, 1, 8, 8, 0);
                Mask64();
                vshr(cInKey, cInKey, int32_t{16}, 1, 1, 1, 8, 8, false);
                pipe_barrier(PIPE_V);
                vshl(reinterpret_cast<__ubuf__ uint32_t*>(tmpK),
                     reinterpret_cast<__ubuf__ uint32_t*>(tmpK), uint32_t{5}, 1, 1, 1, 8, 8);
                vconv_s322f32(cInV, cInKey, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(tmpK, tmpK, colByteOff32, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(cInKey),
                        reinterpret_cast<__ubuf__ uint32_t*>(tmpK), crAddr, 8, 1);
                pipe_barrier(PIPE_V);
                vconv_s322f32(cInI, cInKey, 1, 1, 1, 8, 8);

                set_vector_mask(0ULL, 0xFFULL);
                vadds(keyArr,       foldTmp,      int32_t{0}, nReps, 1, 1, 1, 2);
                vadds(keyArr + 64U, foldTmp + 8U, int32_t{0}, nReps, 1, 1, 1, 2);
                pipe_barrier(PIPE_V);

                // Single-callsite 4-iter Unpack loop (tiny ELF!)
                #pragma unroll(1)
                for (uint32_t u = 0U; u < 4U; ++u) {
                    auto* kP = keyArr + (u << 6);
                    auto* baseP = (u & 1U) ? bRBaseVec : bLBaseVec;
                    Mask128();
                    vand(reinterpret_cast<__ubuf__ uint16_t*>(tmpK),
                         reinterpret_cast<__ubuf__ uint16_t*>(kP), cFFFF32, 1, 1, 1, 1, 8, 8, 0);
                    Mask64();
                    vshr(kP, kP, int32_t{16}, 1, 1, 1, 8, 8, false);
                    pipe_barrier(PIPE_V);
                    vconv_s322f32(rowArr + (u << 6), tmpK, 1, 1, 1, 8, 8);
                    vconv_s322f32(rankArr + (u << 6), kP, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadd(rowArr + (u << 6), rowArr + (u << 6), baseP, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }

                auto* vIn = rankArr;        auto* iIn = rowArr;
                auto* rInV = rankArr + 64U; auto* rInI = rowArr + 64U;
                auto* lv = rankArr + 128U;  auto* li = rowArr + 128U;
                auto* rv = rankArr + 192U;  auto* ri = rowArr + 192U;

                Mask64();
                vcmpv_lt(mask, cInV, vIn, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vsel(vIn, cInV, vIn, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
                vsel(iIn, cInI, iIn, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
                pipe_barrier(PIPE_V);
                vcmpv_lt(mask, rInV, vIn, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vsel(vIn, rInV, vIn, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
                vsel(iIn, rInI, iIn, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
                pipe_barrier(PIPE_V);

                auto* leftIn = mask + 256U; auto* rightIn = mask + 512U;
                auto* curNeedL = allNeedL + (batchCnt << 5);
                auto* curNeedR = allNeedR + (batchCnt << 5);
                auto* curBadL  = allBadL  + (batchCnt << 5);
                auto* curBadR  = allBadR  + (batchCnt << 5);
                vcmpv_ge(leftIn,  li, lowVec,  1, 1, 1, 1, 8, 8, 8);
                vcmpv_lt(rightIn, ri, highVec, 1, 1, 1, 1, 8, 8, 8);
                vcmpv_le(mask,    lv, vIn,     1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vand(reinterpret_cast<__ubuf__ int16_t*>(mask), reinterpret_cast<__ubuf__ int16_t*>(mask),
                     reinterpret_cast<__ubuf__ int16_t*>(leftIn), 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vsel(vIn, lv, vIn, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
                vsel(iIn, li, iIn, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
                pipe_barrier(PIPE_V);

                vcmpv_lt(mask, rv, vIn, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vand(reinterpret_cast<__ubuf__ int16_t*>(mask), reinterpret_cast<__ubuf__ int16_t*>(mask),
                     reinterpret_cast<__ubuf__ int16_t*>(rightIn), 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vsel(vIn, rv, vIn, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
                vsel(iIn, ri, iIn, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
                pipe_barrier(PIPE_V);

                vcmpv_le(curNeedL, lv, vIn, 1, 1, 1, 1, 8, 8, 8);
                vcmpv_lt(curNeedR, rv, vIn, 1, 1, 1, 1, 8, 8, 8);
                vcmpv_lt(curBadL, iIn, lowVec,  1, 1, 1, 1, 8, 8, 8);
                vcmpv_ge(curBadR, iIn, highVec, 1, 1, 1, 1, 8, 8, 8);
                set_vector_mask(0ULL, 0xFULL); // 4 int16 = 8 bytes (exact 64-bit mask, 0 overwrite!)
                vnot(reinterpret_cast<__ubuf__ int16_t*>(leftIn),  reinterpret_cast<__ubuf__ int16_t*>(leftIn),  1, 1, 1, 8, 8);
                vnot(reinterpret_cast<__ubuf__ int16_t*>(rightIn), reinterpret_cast<__ubuf__ int16_t*>(rightIn), 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vand(reinterpret_cast<__ubuf__ int16_t*>(curNeedL), reinterpret_cast<__ubuf__ int16_t*>(curNeedL),
                     reinterpret_cast<__ubuf__ int16_t*>(leftIn), 1, 1, 1, 1, 8, 8, 8);
                vand(reinterpret_cast<__ubuf__ int16_t*>(curNeedR), reinterpret_cast<__ubuf__ int16_t*>(curNeedR),
                     reinterpret_cast<__ubuf__ int16_t*>(rightIn), 1, 1, 1, 1, 8, 8, 8);

                set_vector_mask(0ULL, 0xFFFFULL);
                #pragma unroll(1)
                for (uint32_t k = 0U; k < n; ++k) {
                    const uint32_t dstOff = rRow[k] << COL_SHIFT;
                    CopyRow32V(outPtr + dstOff, vIn + (k << COL_SHIFT));
                    CopyRow32V(idsPtr + dstOff, iIn + (k << COL_SHIFT));
                }
                ++batchCnt;
            }
            if (needWaitMeta) wait_flag(PIPE_V, PIPE_S, EVENT_ID3);

            // SINGLE V_S drain per pass instead of 12+!
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            uint32_t curIdx = 0U;
            #pragma unroll(1)
            for (uint32_t bi = 0U; bi < batchCnt; ++bi) {
                const uint32_t n = batchN[bi];
                const auto* nl = allNeedL + (bi << 5);
                const auto* nr = allNeedR + (bi << 5);
                const auto* bl = allBadL  + (bi << 5);
                const auto* br = allBadR  + (bi << 5);
                #pragma unroll(1)
                for (uint32_t k = 0U; k < n; ++k, ++curIdx) {
                    const uint32_t packed = (pass == 0U) ? actPtr[curIdx] : recheckPacked[curIdx];
                    const uint8_t md = batchMd[curIdx];
                    if (pass == 0U && ((md == 1U && br[k] != 0U) || (md == 2U && bl[k] != 0U))) {
                        recheckPacked[recheckCnt++] = packed;
                    } else {
                        uint32_t flags = 0U;
                        if (md != 2U && nl[k]) flags |= FLAG_LEFT;
                        if (md != 1U && nr[k]) flags |= FLAG_RIGHT;
                        failedPtr[packed >> 16] = (packed & ROW_MASK) | flags;
                    }
                }
            }
        }
        Mask64();
        pipe_barrier(PIPE_V);
    }

    // Phase 3c: Pre-converted batch edgeB->float (ZERO in-loop V_S stall!) + double-buffered edge sweep (in FFTS #2 shadow!).
    __aicore__ inline void SweepEdgesCompact32(__ubuf__ uint8_t* mask, const __ubuf__ int64_t* ptrAddr,
                                               uint32_t failed, uint32_t edges, const __gm__ half* xGm,
                                               __ubuf__ float* out, __ubuf__ float* ids,
                                               const __ubuf__ uint32_t* failedPtr, __ubuf__ float* tailArea,
                                               __ubuf__ int16_t* c7fff, __ubuf__ int16_t* c1) {
        auto* bankH0 = reinterpret_cast<__ubuf__ half*>(tailArea);
        auto* bankH1 = reinterpret_cast<__ubuf__ half*>(tailArea + 256U);
        auto* curF = tailArea + 512U;
        auto* rowIdx32F = tailArea + 1024U;
        auto* edgeIdx = tailArea + 1280U;
        auto* winH = reinterpret_cast<__ubuf__ half*>(tailArea + 1536U);
        auto* mag16 = reinterpret_cast<__ubuf__ int16_t*>(tailArea + 1600U);
        auto* sign16 = reinterpret_cast<__ubuf__ int16_t*>(tailArea + 1664U);
        auto* winRankF = tailArea + 1728U;
        auto* bTmpI = reinterpret_cast<__ubuf__ int32_t*>(tailArea + 1792U);
        auto* bTmpF = tailArea + 1856U;
        auto* edgeR = reinterpret_cast<__ubuf__ uint16_t*>(tailArea + 2048U); // 2 KB (up to 1024)
        auto* edgeC = reinterpret_cast<__ubuf__ uint16_t*>(tailArea + 2560U); // 2 KB
        auto* edgeB = reinterpret_cast<__ubuf__ int32_t*>(tailArea + 3072U);  // 4 KB
        auto* edgeBF = tailArea + 4096U;                                      // 4 KB

        uint32_t nE = 0U;
        #pragma unroll(1)
        for (uint32_t j = 0U; j < failed; ++j) {
            const uint32_t entry = failedPtr[j];
            if (!(entry & (FLAG_LEFT | FLAG_RIGHT | FLAG_SHORT))) continue;
            const uint32_t r = entry & ROW_MASK;
            const uint32_t b = static_cast<uint32_t>(ptrAddr[r]);
            const uint32_t e = static_cast<uint32_t>(ptrAddr[r + 1U]);
            const uint32_t fL = b >> fineShift, fR = (e - 1U) >> fineShift;
            if (entry & FLAG_SHORT) {
                edgeR[nE] = static_cast<uint16_t>(r);
                edgeB[nE] = static_cast<int32_t>(b);
                edgeC[nE++] = static_cast<uint16_t>(e - b);
            } else {
                if (entry & FLAG_LEFT) {
                    const uint32_t sp = (fL + 1U) << fineShift;
                    if (sp > b) {
                        edgeR[nE] = static_cast<uint16_t>(r);
                        edgeB[nE] = static_cast<int32_t>(b);
                        edgeC[nE++] = static_cast<uint16_t>(sp - b);
                    }
                }
                if (entry & FLAG_RIGHT) {
                    const uint32_t rs = fR << fineShift;
                    if (e > rs) {
                        edgeR[nE] = static_cast<uint16_t>(r);
                        edgeB[nE] = static_cast<int32_t>(rs);
                        edgeC[nE++] = static_cast<uint16_t>(e - rs);
                    }
                }
            }
        }
        if (nE == 0U) return;

        // ONE batch int32->float for ALL edgeB[0..nE-1] + rowIdx32F -> ZERO in-loop V_S stall!
        #pragma unroll(1)
        for (int32_t i = 0; i < 32; ++i) bTmpI[i] = i;
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        Mask64();
        vconv_s322f32(bTmpF, bTmpI, 1, 1, 1, 8, 8);
        vconv_s322f32(edgeBF, edgeB, static_cast<uint8_t>((nE + 63U) >> 6), 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        pipe_barrier(PIPE_V);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(rowIdx32F),
              reinterpret_cast<__ubuf__ uint32_t*>(bTmpF), 1, 8, 4);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

        union { uint32_t bits; float value; } inf;
        inf.bits = 0x7f800000U;
        uint32_t curBank = 0U, infR = 0U, infC = 0U, infLead = 0U, infLoad = 0U, infBank = 0U;
        float infBF = 0.0f;
        bool needWait[2] = {false, false};

        #pragma unroll(1)
        for (uint32_t idx = 0U; idx <= nE; ++idx) {
            uint32_t newR = 0U, newC = 0U, newLead = 0U, newLoad = 0U;
            float newBF = 0.0f;
            if (idx < nE) {
                newR = edgeR[idx];
                const uint32_t newB = static_cast<uint32_t>(edgeB[idx]);
                newC = edgeC[idx];
                newBF = edgeBF[idx];
                const event_t evt = curBank ? EVENT_ID2 : EVENT_ID1;
                if (needWait[curBank]) { wait_flag(PIPE_V, PIPE_MTE2, evt); needWait[curBank] = false; }
                auto* dstH = curBank ? bankH1 : bankH0;
                const uint32_t aB = newB & ~1U;
                const uint32_t aC = ((newB + newC - aB) + 1U) & ~1U;
                if (aB + aC <= edges) {
                    copy_gm_to_ubuf(dstH, const_cast<__gm__ half*>(xGm + (aB << COL_SHIFT)),
                                    0, 1, static_cast<uint16_t>(aC >> 1), 0, 0);
                    newLead = newB - aB;
                    newLoad = aC;
                } else {
                    const uint32_t fullRows = (edges - aB) & ~1U;
                    if (fullRows) {
                        copy_gm_to_ubuf(dstH, const_cast<__gm__ half*>(xGm + (aB << COL_SHIFT)),
                                        0, 1, static_cast<uint16_t>(fullRows >> 1), 0, 0);
                    }
                    #pragma unroll(1)
                    for (uint32_t c = 0U; c < COLS; ++c) {
                        dstH[(fullRows << COL_SHIFT) + c] = xGm[((aB + fullRows) << COL_SHIFT) + c];
                    }
                    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                    newLead = newB - aB;
                    newLoad = edges - aB;
                }
                set_flag(PIPE_MTE2, PIPE_V, evt);
            }

            if (idx > 0U) {
                const event_t evt = infBank ? EVENT_ID2 : EVENT_ID1;
                auto* curH = infBank ? bankH1 : bankH0;
                wait_flag(PIPE_MTE2, PIPE_V, evt);
                Mask64();
                const uint32_t loadEl = infLoad << COL_SHIFT;
                vconv_f162f32(curF, curH, static_cast<uint8_t>((loadEl + 63U) >> 6), 1, 1, 8, 4);
                set_flag(PIPE_V, PIPE_MTE2, evt);
                needWait[infBank] = true;
                pipe_barrier(PIPE_V);

                auto* subF = curF + (infLead << COL_SHIFT);
                const uint32_t p2 = (infC <= 1U) ? 1U : (1U << (FloorLog(infC - 1U) + 1U));
                if (infC < p2) {
                    const uint32_t padEl = (p2 - infC) << COL_SHIFT;
                    const uint32_t f64 = padEl >> 6, t64 = padEl & 63U;
                    if (f64) vector_dup(subF + (infC << COL_SHIFT), inf.value, static_cast<uint8_t>(f64), 1, 1, 8, 0);
                    if (t64) {
                        set_vector_mask(0ULL, (uint64_t{1} << t64) - 1ULL);
                        vector_dup(subF + (infC << COL_SHIFT) + (f64 << 6), inf.value, 1, 1, 1, 8, 0);
                        Mask64();
                    }
                    pipe_barrier(PIPE_V);
                }
                vadds(edgeIdx, rowIdx32F, infBF, static_cast<uint8_t>((p2 + 7U) >> 3), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                #pragma unroll(1)
                for (uint32_t span = (p2 >> 1) << COL_SHIFT; span >= COLS; span >>= 1) {
                    const uint8_t reps = (span >= 64U) ? static_cast<uint8_t>(span >> 6) : uint8_t{1};
                    if (span < 64U) set_vector_mask(0ULL, (uint64_t{1} << span) - 1ULL);
                    else Mask64();
                    vcmpv_lt(mask, subF + span, subF, reps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                    vsel(subF,    subF + span,    subF,    reps, 1, 1, 1, 8, 8, 8, uint8_t{2});
                    vsel(edgeIdx, edgeIdx + span, edgeIdx, reps, 1, 1, 1, 8, 8, 8, uint8_t{2});
                    pipe_barrier(PIPE_V);
                }
                set_vector_mask(0ULL, 0xFFULL);
                vconv_f322f16r(winH, subF, 1, 1, 1, 4, 8);
                pipe_barrier(PIPE_V);
                Mask128();
                vand(mag16, reinterpret_cast<__ubuf__ int16_t*>(winH), c7fff, 1, 1, 1, 1, 8, 8, 0);
                vshr(sign16, reinterpret_cast<__ubuf__ int16_t*>(winH), int32_t{15}, 1, 1, 1, 8, 8, false);
                pipe_barrier(PIPE_V);
                vor(sign16, sign16, c1, 1, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
                vmul(mag16, mag16, sign16, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFULL);
                vconv_s162f32(winRankF, mag16, 1, 1, 1, 8, 4); pipe_barrier(PIPE_V);

                auto* oV = out + (infR << COL_SHIFT);
                auto* oI = ids + (infR << COL_SHIFT);
                auto* mLT = mask; auto* mEQ = mask + 256U; auto* mIdxLT = mask + 512U;
                vcmpv_lt(mLT,    winRankF, oV, 1, 1, 1, 1, 8, 8, 8);
                vcmpv_eq(mEQ,    winRankF, oV, 1, 1, 1, 1, 8, 8, 8);
                vcmpv_lt(mIdxLT, edgeIdx,  oI, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFULL);
                vand(reinterpret_cast<__ubuf__ int16_t*>(mEQ), reinterpret_cast<__ubuf__ int16_t*>(mEQ),
                     reinterpret_cast<__ubuf__ int16_t*>(mIdxLT), 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vor(reinterpret_cast<__ubuf__ int16_t*>(mLT), reinterpret_cast<__ubuf__ int16_t*>(mLT),
                    reinterpret_cast<__ubuf__ int16_t*>(mEQ), 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFULL);
                vsel(oV, winRankF, oV, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
                vsel(oI, edgeIdx,  oI, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
                Mask64();
                pipe_barrier(PIPE_V);
            }

            if (idx < nE) {
                infR = newR; infC = newC; infLead = newLead; infLoad = newLoad; infBF = newBF; infBank = curBank;
                curBank ^= 1U;
            }
        }
        if (needWait[0]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        if (needWait[1]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    }

    // Zero AscendC Cast templates! Pure bare-CCE vconv_f322s64z -> < 14.5 KB ELF!
    __aicore__ inline void CommitResults(__ubuf__ uint8_t* zMask, uint32_t start, uint32_t rows,
                                         uint32_t protectedArgRows, float sentinelF,
                                         const __gm__ half* xGm, __gm__ half* yGm, __gm__ int64_t* argGm,
                                         __ubuf__ float* vals, __ubuf__ float* ids, __ubuf__ float* tailArea,
                                         __ubuf__ int16_t* c1, __ubuf__ uint16_t* c8000) {
        const uint32_t elements = rows << COL_SHIFT, offset = start << COL_SHIFT;
        const uint32_t directory = protectedArgRows << COL_SHIFT;
        const uint32_t protectedCount = (offset >= directory) ? 0U :
            ((directory - offset < elements) ? (directory - offset) : elements);
        auto* expanded = reinterpret_cast<__ubuf__ int64_t*>(tailArea);            // 32 KB [0..8192)
        auto* decI32 = reinterpret_cast<__ubuf__ int32_t*>(tailArea + 8192U);      // 16 KB [8192..12288)
        auto* outHalf = reinterpret_cast<__ubuf__ half*>(tailArea + 12288U);       // 8 KB
        auto* decS0 = reinterpret_cast<__ubuf__ int16_t*>(tailArea + 14336U);      // 8 KB
        auto* decS1 = reinterpret_cast<__ubuf__ uint16_t*>(tailArea + 16384U);     // 8 KB
        auto* evenOff = reinterpret_cast<__ubuf__ int32_t*>(tailArea + 18432U);    // 4 KB (1024 u32)
        auto* zeroH = reinterpret_cast<__ubuf__ half*>(tailArea + 19456U);
        auto* sentVec = tailArea + 19520U;

        if (elements) {
            const uint32_t rounded = (elements + ROW - 1U) & ~(ROW - 1U);
            const auto zRepsF = static_cast<uint8_t>(rounded >> 6);
            const auto zRepsH = static_cast<uint8_t>((rounded + 127U) >> 7);
            auto* sMask = zMask + 1024U;
            auto* zMask16 = reinterpret_cast<__ubuf__ int16_t*>(zMask);
            auto* sMask16 = reinterpret_cast<__ubuf__ int16_t*>(sMask);

            // Bare-CCE float(signed_rank16) -> int32 -> vgather low16 -> exact IEEE-754 half!
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            #pragma unroll(1)
            for (int32_t i = 0; i < 8; ++i) evenOff[i] = i << 2;
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            set_vector_mask(0ULL, 0xFFULL);
            vadds(evenOff + 8U, evenOff, int32_t{32}, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFULL);
            vadds(evenOff + 16U, evenOff, int32_t{64}, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vadds(evenOff + 32U, evenOff, int32_t{128}, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            Mask64();
            #pragma unroll(1)
            for (uint32_t span = 64U; span < 1024U; span <<= 1) {
                vadds(evenOff + span, evenOff, static_cast<int32_t>(span << 2),
                      static_cast<uint8_t>(span >> 6), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }

            vconv_f322s32f(decI32, vals, zRepsF, 1, 1, 8, 8);
            vector_dup(sentVec, sentinelF, 1, 1, 1, 8, 0);
            Mask128();
            vector_dup(zeroH, static_cast<half>(0), 1, 1, 1, 8, 0);
            vector_dup(zMask16, int16_t{0}, 2, 1, 1, 8, 0);
            vector_dup(sMask16, int16_t{0}, 2, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);

            auto* rank16 = reinterpret_cast<__ubuf__ int16_t*>(outHalf);
            auto* rankU16 = reinterpret_cast<__ubuf__ uint16_t*>(outHalf);
            #pragma unroll(1)
            for (uint32_t p = 0U; p < rounded; p += 1024U) {
                const uint32_t cnt = (rounded - p < 1024U) ? (rounded - p) : 1024U;
                vgather(rankU16 + p, reinterpret_cast<__ubuf__ uint32_t*>(evenOff),
                        UbOff(decI32 + p), 8, static_cast<uint8_t>((cnt + 127U) >> 7));
            }
            pipe_barrier(PIPE_V);

            vand(decS1, rankU16, c8000, zRepsH, 1, 1, 1, 8, 8, 0);
            vshr(decS0, rank16, int32_t{15}, zRepsH, 1, 1, 8, 8, false);
            pipe_barrier(PIPE_V);
            vor(decS0, decS0, c1, zRepsH, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vmul(rank16, rank16, decS0, zRepsH, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vor(rankU16, rankU16, decS1, zRepsH, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // Vector-fold zMask into 32B sMask overlapped with Cast(float->int64)!
            vcmpv_eq(zMask, outHalf, zeroH, zRepsH, 1, 1, 1, 8, 8, 0);
            Mask64();
            vcmpv_lt(sMask, ids, sentVec, zRepsF, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            Mask128();
            vand(zMask16, zMask16, sMask16, 2, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vor(sMask16, zMask16, zMask16 + 128U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            Mask64();
            vor(sMask16, sMask16, sMask16 + 64U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vor(sMask16, sMask16, sMask16 + 32U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFULL);
            vor(sMask16, sMask16, sMask16 + 16U, 1, 1, 1, 1, 8, 8, 8);
            Mask64();
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);

            const uint32_t f32 = elements >> 5;
            const uint32_t t32 = elements & 31U;
            if (f32) {
                set_vector_mask(0ULL, 0xFFFFFFFFULL);
                vconv_f322s64z(expanded, ids, static_cast<uint8_t>(f32), 1, 1, 8, 4);
            }
            if (t32) {
                set_vector_mask(0ULL, (uint64_t{1} << t32) - 1ULL);
                vconv_f322s64z(expanded + (f32 << 5), ids + (f32 << 5), 1, 1, 1, 8, 4);
            }
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            const auto* s64 = reinterpret_cast<const __ubuf__ uint64_t*>(sMask);
            if (s64[0] | s64[1] | s64[2] | s64[3]) {
                const auto* m64 = reinterpret_cast<const __ubuf__ uint64_t*>(zMask);
                const uint32_t nWords = rounded >> 6;
                const auto* origPtr = reinterpret_cast<const __gm__ uint16_t*>(xGm);
                auto* rawH = reinterpret_cast<__ubuf__ uint16_t*>(outHalf);
                #pragma unroll(1)
                for (uint32_t w = 0U; w < nWords; ++w) {
                    uint64_t hits = m64[w];
                    const uint32_t base = w << 6;
                    if (elements - base < ROW) hits &= (uint64_t{1} << (elements - base)) - 1ULL;
                    while (hits) {
                        const uint32_t at = base + static_cast<uint32_t>(GetSFFValue<1>(hits));
                        const uint32_t winner = static_cast<uint32_t>(static_cast<int32_t>(ids[at]));
                        rawH[at] = origPtr[(winner << COL_SHIFT) + (at & (COLS - 1U))];
                        hits &= hits - 1ULL;
                    }
                }
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            }
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            copy_ubuf_to_gm(yGm + offset, outHalf, 0, 1, static_cast<uint16_t>(elements >> 4), 0, 0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            if (elements > protectedCount) {
                copy_ubuf_to_gm(argGm + offset + protectedCount, expanded + protectedCount,
                                0, 1, static_cast<uint16_t>((elements - protectedCount) >> 2), 0, 0);
            }
        }
        wait_flag_dev(8);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        if (protectedCount) {
            copy_ubuf_to_gm(argGm + offset, expanded, 0, 1, static_cast<uint16_t>(protectedCount >> 2), 0, 0);
        }
    }

public:
    __aicore__ inline void Run(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR argOut,
                               const SegmentMinCsrTilingData& data) {
        const uint32_t edges = static_cast<uint32_t>(data.edges);
        const uint32_t totalRows = static_cast<uint32_t>(data.rows);
        const uint32_t coarseM = (edges + coarseRows - 1U) >> coarseShift;
        const uint32_t fineM = (edges + fineRows - 1U) >> fineShift;
        const uint32_t groups = (coarseM + localGroup - 1U) >> groupShift;
        const uint32_t paddedM = ((groups + 1U) & ~1U) * localGroup;
        const uint32_t sentinelSlot = Fp16PackOps::SparseEntries(groups);
        const uint32_t upperEntries = sentinelSlot + 1U;
        const uint32_t core = GetBlockIdx(), cores = GetBlockNum();

        const auto* xGm = reinterpret_cast<const __gm__ half*>(src);
        auto* yGm = reinterpret_cast<__gm__ half*>(out);
        const auto* ptrGm = reinterpret_cast<const __gm__ int64_t*>(indptr);
        auto* argGm = reinterpret_cast<__gm__ int64_t*>(argOut);
        auto* scratchBase = reinterpret_cast<__gm__ int32_t*>(argOut);
        auto* gmCoarseKey = scratchBase;
        auto* gmCoarseRow = scratchBase + (coarseM << COL_SHIFT);
        auto* gmFineKey = scratchBase + ((2U * coarseM) << COL_SHIFT);

        constexpr uint32_t rowGroup = ROW / COLS;
        const uint32_t totalGroups = (totalRows + rowGroup - 1U) / rowGroup;
        const uint32_t first = totalGroups * core / cores;
        const uint32_t last = totalGroups * (core + 1U) / cores;
        const uint32_t start = first * rowGroup;
        const uint32_t stop = (last * rowGroup < totalRows) ? (last * rowGroup) : totalRows;
        const uint32_t rows = stop - start;
        const uint32_t staged = (last > first ? last - first : 1U) * rowGroup;

        const uint32_t ptrBytes = Fp16PackOps::Align256(((rows + 4U) / 4U) * 32U);
        const uint32_t stagedBytes = Fp16PackOps::Align256(staged * packetBytes);
        const uint32_t preBytes = Fp16PackOps::Align256((paddedM + 1U) * packetBytes);
        const uint32_t upperBytes = Fp16PackOps::Align256(upperEntries * packetBytes);
        const uint32_t coarseRowBytes = Fp16PackOps::Align256((coarseM + 1U) * packetBytes);
        const uint32_t p23Work = 2U * stagedBytes + 2048U + 2U * preBytes + upperBytes + coarseRowBytes + 28672U;
        const uint32_t p1Work = 102400U;
        const uint32_t workBase = 6144U + ptrBytes;
        const uint32_t totalUb = workBase + ((p23Work > p1Work) ? p23Work : p1Work);

        // ZERO TPipe! Direct bare UB pointer via ubAnchor!
        LocalTensor<uint8_t> ubAnchor(TPosition::VECCALC, 0, totalUb);
        auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubAnchor.GetPhyAddr());
        auto* mask = ub;
        auto* cmpAddr = reinterpret_cast<__ubuf__ uint32_t*>(ub + 4096U);
        auto* sent16 = reinterpret_cast<__ubuf__ int16_t*>(ub + 4352U);
        auto* c7fff = reinterpret_cast<__ubuf__ int16_t*>(ub + 4608U);
        auto* c1 = reinterpret_cast<__ubuf__ int16_t*>(ub + 4864U);
        auto* c8000 = reinterpret_cast<__ubuf__ uint16_t*>(ub + 5120U);
        auto* cFFFF32 = reinterpret_cast<__ubuf__ uint16_t*>(ub + 5376U);
        auto* cFFFF0000 = reinterpret_cast<__ubuf__ uint16_t*>(ub + 5632U);
        auto* colByteOff32 = reinterpret_cast<__ubuf__ int32_t*>(ub + 5888U);
        auto* ptrs = reinterpret_cast<__ubuf__ int64_t*>(ub + 6144U);
        auto* workF = reinterpret_cast<__ubuf__ float*>(ub + workBase);

        if (rows) {
            copy_gm_to_ubuf(ptrs, const_cast<__gm__ int64_t*>(ptrGm + start),
                            0, 1, static_cast<uint16_t>((rows + 4U) >> 2), 0, 0);
        }

        const uint32_t firstCoarse = coarseM * core / cores;
        const uint32_t endCoarse = coarseM * (core + 1U) / cores;
        if (firstCoarse < endCoarse) {
            IssueCoarseSlabLoad(reinterpret_cast<__ubuf__ half*>(workF), xGm, firstCoarse, endCoarse, edges, EVENT_ID1);
        }

        const uint32_t maskBase = UbOff(mask);
        const uint32_t offs[3] = {0U, 512U, 2048U};
        set_mask_norm();
        set_vector_mask(0ULL, 0xFFULL);
        #pragma unroll(1)
        for (uint32_t s = 0U; s < 3U; ++s) {
            auto* slot = cmpAddr + (s << 3);
            cmpAddrPtr[s] = slot;
            vector_dup(slot, maskBase + offs[s], 1, 1, 1, 8, 0);
        }
        Mask128();
        vector_dup(sent16, int16_t{32767}, 1, 1, 1, 8, 0);
        vector_dup(c7fff, int16_t{0x7fff}, 1, 1, 1, 8, 0);
        vector_dup(c1, int16_t{1}, 1, 1, 1, 8, 0);
        vector_dup(c8000, uint16_t{0x8000U}, 1, 1, 1, 8, 0);
        Mask64();
        vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(cFFFF32), uint32_t{0x0000ffffU}, 1, 1, 1, 8, 0);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(cFFFF0000), uint32_t{0xffff0000U}, 1, 1, 1, 8, 0);
        #pragma unroll(1)
        for (uint32_t i = 0U; i < 64U; ++i) colByteOff32[i] = static_cast<int32_t>((i & 7U) << 2);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        pipe_barrier(PIPE_V);
        BindCmpMask(0U);

        float sentinelF = 0.0f;
        PublishFine32AndCoarse256(xGm, gmCoarseKey, gmCoarseRow, gmFineKey, edges, fineM,
                                  firstCoarse, endCoarse, mask, workF, sent16, c7fff, c1,
                                  cFFFF32, cFFFF0000, sentinelF);

        if (rows) {
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        }

        const uint32_t stagedFloats = stagedBytes >> 2;
        const uint32_t preFloats = preBytes >> 2;
        const uint32_t upperFloats = upperBytes >> 2;
        const uint32_t coarseRowFloats = coarseRowBytes >> 2;

        uint32_t off = 0U;
        auto* stagedVal = workF + off; off += stagedFloats;
        auto* stagedArg = workF + off; off += stagedFloats;
        auto* failedPtr = reinterpret_cast<__ubuf__ uint32_t*>(workF + off); off += 512U;
        auto* tailArea = workF + off;
        auto* pre = reinterpret_cast<__ubuf__ int32_t*>(tailArea);
        auto* suf = reinterpret_cast<__ubuf__ int32_t*>(tailArea + preFloats);
        auto* upper = reinterpret_cast<__ubuf__ int32_t*>(tailArea + 2U * preFloats);
        auto* coarseRow32 = reinterpret_cast<__ubuf__ int32_t*>(tailArea + 2U * preFloats + upperFloats);
        auto* scratch = tailArea + 2U * preFloats + upperFloats + coarseRowFloats;

        LoadAndBuildGroupIndex(mask, ptrs, rows, pre, suf, upper, coarseRow32, scratch,
                               gmCoarseKey, gmCoarseRow, coarseM, groups, paddedM, sentinelSlot, edges);

        uint32_t failed = 0U;
        if (rows) {
            failed = VectorGroupEnvelopes256(mask, rows, sentinelF, pre, suf, upper, coarseRow32,
                                             stagedVal, stagedArg, scratch, failedPtr, cFFFF32, colByteOff32);
            if (failed) {
                ResolveCoarseMissesWithFine32(mask, ptrs, failed, sentinelF, groups, paddedM, sentinelSlot,
                                              gmCoarseKey, gmFineKey, pre, suf, upper, coarseRow32,
                                              stagedVal, stagedArg, scratch, failedPtr, cFFFF32, colByteOff32);
            }
        }
        // All reads of gmCoarseKey/gmCoarseRow/gmFineKey are 100% done! Fire non-blocking bare-CCE FFTS #2 (flag 8)!
        pipe_barrier(PIPE_MTE2);
        ffts_cross_core_sync(PIPE_MTE2, 0x0801);

        if (failed) {
            SweepEdgesCompact32(mask, ptrs, failed, edges, xGm, stagedVal, stagedArg, failedPtr, tailArea, c7fff, c1);
        }

        CommitResults(mask, start, rows, static_cast<uint32_t>(data.summaryRows), sentinelF,
                      xGm, yGm, argGm, stagedVal, stagedArg, tailArea, c1, c8000);
    }
};

// ===================================================================================================
// PATH = 7: Zero-SyncAll Vectorized Full 1D UB Sparse Table for K=1 FP16 (covers U6: 300, 3000, 1).
// ZERO scalar query loops! Every query is 2 Gather + 1 Min<int32_t> across 64 lanes in 1 vector pass!
// ===================================================================================================
class Fp16NarrowCol1Kernel {
public:
    __aicore__ inline void Run(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR argOut,
                               const SegmentMinCsrTilingData& t) {
        InitSocState();
        SetMaskNorm();
        ResetMask();

        const uint32_t edges = static_cast<uint32_t>(t.edges);
        const uint32_t rows = static_cast<uint32_t>(t.rows);
        const uint32_t rowsPerCore = t.summaryRows; // <= 64
        const uint32_t first = GetBlockIdx() * rowsPerCore;
        if (first >= rows) return;
        const uint32_t n = (rows - first < rowsPerCore) ? (rows - first) : rowsPerCore;

        const uint32_t stLevels = (edges > 1U) ? (FloorLog(edges) + 1U) : 1U;
        const uint32_t stStride = Fp16PackOps::Align64(edges + 8U); // 8 guard elems for shift=1,2,4 Gather

        GlobalTensor<half> x, y;
        GlobalTensor<int64_t> ptr, arg;
        x.SetGlobalBuffer((__gm__ half*)src);
        y.SetGlobalBuffer((__gm__ half*)out);
        ptr.SetGlobalBuffer((__gm__ int64_t*)indptr);
        arg.SetGlobalBuffer((__gm__ int64_t*)argOut);

        uint32_t ub = 0U;
        LocalTensor<int16_t> c7fff(TPosition::VECCALC, ub, 128); ub += 256U;
        LocalTensor<int16_t> c1(TPosition::VECCALC, ub, 128); ub += 256U;
        LocalTensor<uint16_t> c8000(TPosition::VECCALC, ub, 128); ub += 256U;
        LocalTensor<uint32_t> cffff32(TPosition::VECCALC, ub, 64); ub += 256U;
        LocalTensor<half> raw(TPosition::VECCALC, ub, stStride + 64U);
        ub += Fp16PackOps::Align256((stStride + 64U) * sizeof(half));
        LocalTensor<int64_t> ptrs(TPosition::VECCALC, ub, 72); // up to 65 int64s
        ub += Fp16PackOps::Align256(72U * sizeof(int64_t));
        LocalTensor<half> outVal(TPosition::VECCALC, ub, 64); ub += 256U;
        LocalTensor<int64_t> outArg(TPosition::VECCALC, ub, 64); ub += 512U;
        LocalTensor<int32_t> qScratch(TPosition::VECCALC, ub, 1024); ub += 4096U;
        LocalTensor<uint8_t> qMask(TPosition::VECCALC, ub, 256); ub += 256U;
        const uint32_t stBase = ub;
        LocalTensor<int32_t> st(TPosition::VECCALC, stBase, stLevels * stStride);

        // Launch MTE2 immediately while initializing constants & scratch
        if ((edges & 15U) == 0U) {
            DataCopy(raw, x, edges);
        } else {
            DataCopyPad(raw, x, DataCopyExtParams{1, edges * 2U, 0, 0, 0},
                        DataCopyPadExtParams<half>{false, 0, 0, static_cast<half>(0)});
        }
        uint32_t ptrLead = 0U;
        {
            const uint32_t aFirst = first & ~3U;
            const uint32_t aNeed = ((first + n + 1U - aFirst) + 3U) & ~3U;
            if (aFirst + aNeed <= rows + 1U) {
                DataCopy(ptrs, ptr[aFirst], aNeed);
                ptrLead = first - aFirst;
            } else {
                DataCopyPad(ptrs, ptr[first], DataCopyExtParams{1, (n + 1U) * 8U, 0, 0, 0},
                            DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
            }
        }

        Fp16PackOps::InitPackConsts(c7fff, c1, c8000, cffff32);
        // Temporarily alias work / rowIdx / shiftOff / shifted into st[4*stStride ..] (free until lv >= 4!)
        const uint32_t tmpSlot = (stLevels >= 8U) ? (4U * stStride) : (stLevels * stStride);
        LocalTensor<int32_t> work(TPosition::VECCALC, stBase + tmpSlot * 4U, stStride);
        LocalTensor<int32_t> rowIdx(TPosition::VECCALC, stBase + (tmpSlot + stStride) * 4U, stStride);
        LocalTensor<int32_t> shiftOff(TPosition::VECCALC, stBase + (tmpSlot + 2U * stStride) * 4U, stStride);
        LocalTensor<int32_t> shifted(TPosition::VECCALC, stBase + (tmpSlot + 3U * stStride) * 4U, stStride);

        Fp16PackOps::BuildStepSeq(rowIdx, stStride, 0, 1);
        Sync<HardEvent::MTE2_V>();
        Sync<HardEvent::MTE2_S>();

        // Place +0.0 sentinel at raw[edges] so empty queries Gather +0.0 directly!
        raw.ReinterpretCast<uint16_t>().SetValue(edges, uint16_t{0});
        Sync<HardEvent::S_V>();

        // Encode all src elements -> st[0 .. stStride - 1]
        const uint32_t encN64 = Fp16PackOps::Align64(edges);
        const uint32_t validAligned = (edges + 7U) & ~7U; // 32B aligned, <= stStride - 8!
        Fp16PackOps::EncodeHalfKeys(st, work, raw.ReinterpretCast<int16_t>(), rowIdx, c7fff, c1, encN64);
        if (edges < validAligned) {
            Sync<HardEvent::V_S>();
            for (uint32_t i = edges; i < validAligned; ++i) st.SetValue(i, int32_t{0x7fffffff});
            Sync<HardEvent::S_V>();
        }
        Duplicate(st[validAligned], int32_t{0x7fffffff}, stStride - validAligned);
        PipeBarrier<PIPE_V>();

        // Build levels 1, 2, 3 (shifts 1, 2, 4) using Gather into 32B-aligned shifted buffer
        const BinaryRepeatParams b888{1, 1, 1, 8, 8, 8};
        if (stLevels > 1U) {
            SetMaskNorm();
            ResetMask();
            ShiftLeft<int32_t, false>(rowIdx, rowIdx, int32_t{2}, MASK_PLACEHOLDER,
                                      static_cast<uint8_t>(stStride >> 6), UnaryRepeatParams{1, 1, 8, 8});
            PipeBarrier<PIPE_V>();
            const uint32_t maxSmallLv = (stLevels < 4U) ? stLevels : 4U;
            for (uint32_t lv = 1U; lv < maxSmallLv; ++lv) {
                const uint32_t shift = 1U << (lv - 1U);
                Adds(shiftOff, rowIdx, static_cast<int32_t>(shift << 2), validAligned);
                PipeBarrier<PIPE_V>();
                Gather(shifted, st[(lv - 1U) * stStride], shiftOff.ReinterpretCast<uint32_t>(), 0, validAligned);
                PipeBarrier<PIPE_V>();
                Min(st[lv * stStride], st[(lv - 1U) * stStride], shifted, validAligned);
                PipeBarrier<PIPE_V>();
                Duplicate(st[lv * stStride + validAligned], int32_t{0x7fffffff}, stStride - validAligned);
                PipeBarrier<PIPE_V>();
            }
            // Build levels 4 .. stLevels - 1 (shifts 8, 16, 32, ..., ALL 32B-aligned!)
            ResetMask();
            for (uint32_t lv = 4U; lv < stLevels; ++lv) {
                const uint32_t shift = 1U << (lv - 1U);
                const uint32_t valid = edges - (shift << 1) + 1U;
                const uint8_t reps = static_cast<uint8_t>((valid + 63U) >> 6);
                Min<int32_t, false>(st[lv * stStride], st[(lv - 1U) * stStride],
                                    st[(lv - 1U) * stStride + shift], MASK_PLACEHOLDER, reps, b888);
                PipeBarrier<PIPE_V>();
            }
        }
        ResetMask();

        // ==================== 100% Vectorized 64-Lane Query Resolution! ====================
        auto seq = qScratch;
        auto qBegin = qScratch[64];
        auto qEnd = qScratch[128];
        auto qLen = qScratch[192];
        auto qLenF = qScratch[256].ReinterpretCast<float>();
        auto qLv = qScratch[320];
        auto qW = qScratch[384];
        auto qOffA = qScratch[448];
        auto qOffB = qScratch[512];
        auto valA = qScratch[576];
        auto valB = qScratch[640];
        auto idx32 = qScratch[704];
        auto idxF = qScratch[768].ReinterpretCast<float>();

        Duplicate(qBegin, int32_t{0}, 128);
        Fp16PackOps::BuildStepSeq(seq, 64U, 0, 8);
        const uint32_t leadBytes = ptrLead << 3;
        Gather(qBegin, ptrs.ReinterpretCast<int32_t>(), seq.ReinterpretCast<uint32_t>(), leadBytes, n);
        Gather(qEnd, ptrs.ReinterpretCast<int32_t>(), seq.ReinterpretCast<uint32_t>(), leadBytes + 8U, n);
        PipeBarrier<PIPE_V>();

        Sub(qLen, qEnd, qBegin, 64);
        PipeBarrier<PIPE_V>();
        Cast(qLenF, qLen, RoundMode::CAST_NONE, 64);
        Maxs(qLen, qLen, int32_t{1}, 64);
        PipeBarrier<PIPE_V>();
        CompareScalar(qMask, qLenF, 0.0f, CMPMODE::GT, 64);
        Cast(qLenF, qLen, RoundMode::CAST_NONE, 64);
        PipeBarrier<PIPE_V>();
        ShiftRight(qLv, qLenF.ReinterpretCast<int32_t>(), 23, 64);
        PipeBarrier<PIPE_V>();
        ShiftLeft(qLenF.ReinterpretCast<int32_t>(), qLv, 23, 64);
        Adds(qLv, qLv, int32_t{-127}, 64);
        PipeBarrier<PIPE_V>();
        Cast(qW, qLenF, RoundMode::CAST_TRUNC, 64);
        Muls(qLv, qLv, static_cast<int32_t>(stStride), 64);
        PipeBarrier<PIPE_V>();

        // Clamp offsets to [0, edges - 1] so empty lanes never Gather out of bounds
        Maxs(qOffA, qBegin, int32_t{0}, 64);
        Sub(qOffB, qEnd, qW, 64);
        PipeBarrier<PIPE_V>();
        Mins(qOffA, qOffA, static_cast<int32_t>(edges - 1U), 64);
        Maxs(qOffB, qOffB, int32_t{0}, 64);
        PipeBarrier<PIPE_V>();
        Mins(qOffB, qOffB, static_cast<int32_t>(edges - 1U), 64);
        PipeBarrier<PIPE_V>();
        Add(qOffA, qLv, qOffA, 64);
        Add(qOffB, qLv, qOffB, 64);
        PipeBarrier<PIPE_V>();
        ShiftLeft(qOffA, qOffA, int32_t{2}, 64);
        ShiftLeft(qOffB, qOffB, int32_t{2}, 64);
        PipeBarrier<PIPE_V>();

        Gather(valA, st, qOffA.ReinterpretCast<uint32_t>(), 0, 64);
        Gather(valB, st, qOffB.ReinterpretCast<uint32_t>(), 0, 64);
        PipeBarrier<PIPE_V>();
        Min(valA, valA, valB, 64);
        PipeBarrier<PIPE_V>();

        const BinaryRepeatParams bcast16{1, 1, 0, 8, 8, 0};
        ResetMask();
        And<uint16_t, false>(idx32.ReinterpretCast<uint16_t>(), valA.ReinterpretCast<uint16_t>(),
                             cffff32.ReinterpretCast<uint16_t>(), MASK_PLACEHOLDER, 1, bcast16);
        PipeBarrier<PIPE_V>();
        Cast(idxF, idx32, RoundMode::CAST_NONE, 64);
        PipeBarrier<PIPE_V>();
        Select(idxF, qMask, idxF, static_cast<float>(static_cast<int32_t>(edges)),
               SELMODE::VSEL_TENSOR_SCALAR_MODE, 64);
        PipeBarrier<PIPE_V>();
        Cast(idx32, idxF, RoundMode::CAST_TRUNC, 64);
        PipeBarrier<PIPE_V>();
        ShiftLeft(qOffA, idx32, int32_t{1}, 64); // 2-byte half offset into raw (raw[edges] == +0.0!)
        Cast(outArg, idx32, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Gather(outVal, raw, qOffA.ReinterpretCast<uint32_t>(), 0, 64);
        Sync<HardEvent::V_MTE3>();

        if ((n & 15U) == 0U && (first & 15U) == 0U) {
            DataCopy(y[first], outVal, n);
        } else {
            DataCopyPad(y[first], outVal, DataCopyExtParams{1, n * 2U, 0, 0, 0});
        }
        if ((n & 3U) == 0U && (first & 3U) == 0U) {
            DataCopy(arg[first], outArg, n);
        } else {
            DataCopyPad(arg[first], outArg, DataCopyExtParams{1, n * 8U, 0, 0, 0});
        }
        PipeBarrier<PIPE_ALL>();
    }
};

// ===================================================================================================
// PATH = 8: AIV_ONLY Zero-SyncAll 1-Core-Per-Row 128-Row Double-Buffered Native Min<half> (U7!).
// Zero EncodeHalfKeys/DecodeKeysToHalf: direct half+float running minimum with >=8 cores clock lock!
// ===================================================================================================
class Fp16FewRowsWideKernel {
    static constexpr uint32_t COLS = 64U;
    static constexpr uint32_t COL_SHIFT = 6U;
    static constexpr uint32_t CHUNK_ROWS = 128U;
    static constexpr uint32_t CHUNK_ELEMS = CHUNK_ROWS * COLS; // 8192 halfs (16 KB)

public:
    __aicore__ inline void Run(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR argOut,
                               const SegmentMinCsrTilingData& t) {
        InitSocState();
        SetMaskNorm();
        ResetMask();

        const uint32_t rows = static_cast<uint32_t>(t.rows); // <= 16
        const uint32_t core = GetBlockIdx();
        if (core >= rows) return;

        const uint32_t edges = static_cast<uint32_t>(t.edges);

        GlobalTensor<half> x, y;
        GlobalTensor<uint16_t> srcBits;
        GlobalTensor<int64_t> ptr, arg;
        x.SetGlobalBuffer((__gm__ half*)src);
        srcBits.SetGlobalBuffer((__gm__ uint16_t*)src);
        y.SetGlobalBuffer((__gm__ half*)out);
        ptr.SetGlobalBuffer((__gm__ int64_t*)indptr);
        arg.SetGlobalBuffer((__gm__ int64_t*)argOut);

        uint32_t ub = 0U;
        LocalTensor<int64_t> ptrBuf(TPosition::VECCALC, ub, 32); ub += 256U;
        LocalTensor<uint32_t> cmpAddrSlot(TPosition::VECCALC, ub, 64); ub += 256U;
        LocalTensor<int16_t> sent16(TPosition::VECCALC, ub, 128); ub += 256U;
        LocalTensor<half> bestVal(TPosition::VECCALC, ub, 128); ub += 256U;
        LocalTensor<float> bestRowF(TPosition::VECCALC, ub, 64); ub += 256U;
        LocalTensor<int16_t> winLoc16(TPosition::VECCALC, ub, 128); ub += 256U;
        LocalTensor<float> winRowF(TPosition::VECCALC, ub, 64); ub += 256U;
        LocalTensor<uint8_t> cmpMask(TPosition::VECCALC, ub, 128); ub += 256U;
        LocalTensor<half> minRep(TPosition::VECCALC, ub, 128); ub += 256U;
        LocalTensor<int32_t> outIdx32(TPosition::VECCALC, ub, 64); ub += 256U;
        LocalTensor<int64_t> outArg64(TPosition::VECCALC, ub, 64); ub += 512U;
        LocalTensor<uint8_t> maskBuf(TPosition::VECCALC, ub, 1024); ub += 1024U;
        const uint32_t workBase = ub;

        uint32_t ptrIdx = 0U;
        if (((rows + 1U) & 3U) == 0U && rows + 1U <= 32U) {
            DataCopy(ptrBuf, ptr, rows + 1U);
            ptrIdx = core;
        } else {
            DataCopyPad(ptrBuf, ptr[core], DataCopyExtParams{1, 16U, 0, 0, 0},
                        DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
        }
        Sync<HardEvent::MTE2_S>();

        const uint32_t sBegin = static_cast<uint32_t>(ptrBuf.GetValue(ptrIdx));
        const uint32_t sEnd = static_cast<uint32_t>(ptrBuf.GetValue(ptrIdx + 1U));
        if (sBegin >= sEnd) {
            Duplicate(bestVal, static_cast<half>(0), COLS);
            Duplicate(outIdx32, static_cast<int32_t>(edges), COLS);
            PipeBarrier<PIPE_V>();
            Cast(outArg64, outIdx32, RoundMode::CAST_NONE, COLS);
            Sync<HardEvent::V_MTE3>();
            DataCopy(y[core << COL_SHIFT], bestVal, COLS);
            DataCopy(arg[core << COL_SHIFT], outArg64, COLS);
            PipeBarrier<PIPE_ALL>();
            return;
        }

        ub = workBase;
        LocalTensor<half> raw0(TPosition::VECCALC, ub, CHUNK_ELEMS); ub += CHUNK_ELEMS * sizeof(half);
        LocalTensor<half> raw1(TPosition::VECCALC, ub, CHUNK_ELEMS); ub += CHUNK_ELEMS * sizeof(half);
        LocalTensor<half> minTmp(TPosition::VECCALC, ub, CHUNK_ELEMS >> 1); ub += (CHUNK_ELEMS >> 1) * sizeof(half);
        LocalTensor<int16_t> sel16(TPosition::VECCALC, ub, CHUNK_ELEMS); ub += CHUNK_ELEMS * sizeof(int16_t);
        LocalTensor<int16_t> rowIdx16(TPosition::VECCALC, ub, CHUNK_ELEMS);

        const uint32_t totalRows = sEnd - sBegin;
        const uint32_t firstRows = (totalRows < CHUNK_ROWS) ? totalRows : CHUNK_ROWS;
        Sync<HardEvent::V_MTE2>();
        DataCopy(raw0, x[sBegin << COL_SHIFT], firstRows << COL_SHIFT);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        // Overlapped with first MTE2 load: build cmpPtr, sent16, and rowIdx16 (only 6 Adds!)
        __ubuf__ uint32_t* cmpPtr = reinterpret_cast<__ubuf__ uint32_t*>(cmpAddrSlot.GetPhyAddr());
        const uint32_t mAddr = static_cast<uint32_t>(
            reinterpret_cast<int64_t>(reinterpret_cast<__ubuf__ int64_t*>(maskBuf.GetPhyAddr())));
        Duplicate(cmpAddrSlot, mAddr, 8);
        Duplicate(sent16, int16_t{32767}, 128);
        Duplicate(rowIdx16, int16_t{0}, COLS);
        Duplicate(rowIdx16[COLS], int16_t{1}, COLS);
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        ResetMask();
        const UnaryRepeatParams u88{1, 1, 8, 8};
        const BinaryRepeatParams b888{1, 1, 1, 8, 8, 8};
        const BinaryRepeatParams bcastEq{1, 1, 1, 1, 8, 0};
        const BinaryRepeatParams selParams{1, 1, 1, 8, 8, 0};
        for (uint32_t r = 2U; r < CHUNK_ROWS; r <<= 1) {
            const uint32_t cnt = r << COL_SHIFT;
            Adds<int16_t, false>(rowIdx16[cnt], rowIdx16, static_cast<int16_t>(r),
                                 MASK_PLACEHOLDER, static_cast<uint8_t>(cnt >> 7), u88);
            PipeBarrier<PIPE_V>();
        }

        bool hasAcc = false;
        uint32_t bank = 0U;
        for (uint32_t off = 0U; off < totalRows; off += CHUNK_ROWS) {
            const uint32_t nRows = (totalRows - off < CHUNK_ROWS) ? (totalRows - off) : CHUNK_ROWS;
            const uint32_t nextOff = off + CHUNK_ROWS;
            const auto curEv = static_cast<event_t>(bank + 1U);
            const auto nxtEv = static_cast<event_t>((bank ^ 1U) + 1U);
            if (nextOff < totalRows) {
                const uint32_t nextRows = (totalRows - nextOff < CHUNK_ROWS) ? (totalRows - nextOff) : CHUNK_ROWS;
                if (off >= CHUNK_ROWS) WaitFlag<HardEvent::V_MTE2>(nxtEv);
                DataCopy(bank ? raw0 : raw1, x[(sBegin + nextOff) << COL_SHIFT], nextRows << COL_SHIFT);
                SetFlag<HardEvent::MTE2_V>(nxtEv);
            }
            WaitFlag<HardEvent::MTE2_V>(curEv);
            auto curRaw = bank ? raw1 : raw0;
            const uint32_t powRows = (nRows <= 4U) ? 4U : (2U << FloorLog(nRows - 1U));
            const uint32_t powElems = powRows << COL_SHIFT;
            const uint32_t halfBlk = powElems >> 1;
            const uint8_t reps = static_cast<uint8_t>(powElems >> 7);
            if (nRows < powRows) {
                Duplicate(curRaw[nRows << COL_SHIFT].ReinterpretCast<uint16_t>(), uint16_t{0x7c00U},
                          (powRows - nRows) << COL_SHIFT);
                PipeBarrier<PIPE_V>();
            }
            SetMaskNorm();
            ResetMask();
            if (powElems == 256U) {
                Min<half, false>(minRep, curRaw, curRaw[128], MASK_PLACEHOLDER, 1, b888);
                PipeBarrier<PIPE_V>();
            } else {
                Min<half, false>(minTmp, curRaw, curRaw[halfBlk], MASK_PLACEHOLDER,
                                 static_cast<uint8_t>(halfBlk >> 7), b888);
                PipeBarrier<PIPE_V>();
                for (uint32_t span = halfBlk >> 1; span > 128U; span >>= 1) {
                    Min<half, false>(minTmp, minTmp, minTmp[span], MASK_PLACEHOLDER,
                                     static_cast<uint8_t>(span >> 7), b888);
                    PipeBarrier<PIPE_V>();
                }
                Min<half, false>(minRep, minTmp, minTmp[128], MASK_PLACEHOLDER, 1, b888);
                PipeBarrier<PIPE_V>();
            }
            SetVectorMask<half>(0, ~uint64_t{0});
            Min<half, false>(minRep, minRep, minRep[COLS], MASK_PLACEHOLDER, 1, b888);
            PipeBarrier<PIPE_V>();
            ResetMask();
            DataCopy(minRep[COLS], minRep, COLS);
            PipeBarrier<PIPE_V>();

            Compare<half, uint8_t, false>(maskBuf, curRaw, minRep, CMPMODE::EQ, MASK_PLACEHOLDER, reps, bcastEq);
            set_cmpmask(cmpPtr);
            SetFlag<HardEvent::V_MTE2>(curEv);
            PipeBarrier<PIPE_V>();
            Select<half, SELMODE::VSEL_TENSOR_TENSOR_MODE>(
                sel16.ReinterpretCast<half>(), rowIdx16.ReinterpretCast<half>(), sent16.ReinterpretCast<half>(),
                reps, selParams);
            PipeBarrier<PIPE_V>();

            if (powElems == 256U) {
                Min<int16_t, false>(winLoc16, sel16, sel16[128], MASK_PLACEHOLDER, 1, b888);
                PipeBarrier<PIPE_V>();
            } else {
                for (uint32_t span = halfBlk; span > 128U; span >>= 1) {
                    Min<int16_t, false>(sel16, sel16, sel16[span], MASK_PLACEHOLDER,
                                        static_cast<uint8_t>(span >> 7), b888);
                    PipeBarrier<PIPE_V>();
                }
                Min<int16_t, false>(winLoc16, sel16, sel16[128], MASK_PLACEHOLDER, 1, b888);
                PipeBarrier<PIPE_V>();
            }
            SetVectorMask<int16_t>(0, ~uint64_t{0});
            Min<int16_t, false>(winLoc16, winLoc16, winLoc16[COLS], MASK_PLACEHOLDER, 1, b888);
            PipeBarrier<PIPE_V>();
            ResetMask();

            Cast(winRowF, winLoc16, RoundMode::CAST_NONE, COLS);
            PipeBarrier<PIPE_V>();
            Adds(winRowF, winRowF, static_cast<float>(static_cast<int32_t>(sBegin + off)), COLS);
            PipeBarrier<PIPE_V>();
            if (!hasAcc) {
                DataCopy(bestVal, minRep, 128);
                DataCopy(bestRowF, winRowF, COLS);
                hasAcc = true;
            } else {
                Compare(cmpMask, minRep, bestVal, CMPMODE::LT, 128);
                PipeBarrier<PIPE_V>();
                Select(bestRowF, cmpMask, winRowF, bestRowF, SELMODE::VSEL_TENSOR_TENSOR_MODE, COLS);
                Min(bestVal, bestVal, minRep, COLS);
            }
            PipeBarrier<PIPE_V>();
            bank ^= 1U;
        }
        WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>((bank ^ 1U) + 1U));
        if (totalRows > CHUNK_ROWS) {
            WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(bank + 1U));
        }

        Cast(outIdx32, bestRowF, RoundMode::CAST_TRUNC, COLS);
        PipeBarrier<PIPE_V>();
        Fp16PackOps::RepairHalfNegZero(bestVal, outIdx32, COLS, COLS, edges, srcBits, cmpMask);
        Cast(outArg64, outIdx32, RoundMode::CAST_NONE, COLS);
        Sync<HardEvent::V_MTE3>();
        DataCopy(y[core << COL_SHIFT], bestVal, COLS);
        DataCopy(arg[core << COL_SHIFT], outArg64, COLS);
        Sync<HardEvent::MTE3_V>();
        PipeBarrier<PIPE_ALL>();
    }
};

}  // namespace smcsr
