#pragma once

#include "kernel_operator.h"
#include "radius_tiling.h"

using namespace AscendC;

// One spatial brick per AIV. Streaming X tiles are visited in increasing GM order.
// Query coordinates stay resident in a compact per-core buffer (with an out-of-line reload
// fallback when a skewed partition exceeds YS_CAP). Both FP32 and FP16 paths fit inside a
// single 16 KiB AIV I-Cache page with 0 B workspace and exact non-FMA FP32 squared distances.
template <typename T> class EarlyBrickRadius {
    static constexpr bool IS_HALF = (sizeof(T) == 2);
    static constexpr int TILE_Y = RADIUS_EARLY_TILE, GROUP = 64, YS_CAP = 128;
    static constexpr int TILE_X = IS_HALF ? 5120 : 3584;
    static constexpr int FIRST_PERIOD = IS_HALF ? 2 : 3;
    static constexpr int FLUSH_CAP = IS_HALF ? 1280 : 1152;
    static constexpr int SPARSE_LIMIT = 10;
    static constexpr int STRIDE = 1280;
    static constexpr int SAFE_XS = STRIDE - 64;
    static constexpr int XS_FLOATS = 4 * STRIDE + 64;
    static constexpr int EARLY_DX = RADIUS_EARLY_DX;
    static constexpr int EARLY_DY = RADIUS_EARLY_DY;
    static constexpr int EARLY_DZ = RADIUS_EARLY_DZ;
    static constexpr int BRICKS = RADIUS_EARLY_BRICKS;
    static constexpr int RAW_BYTES = 3 * TILE_X * static_cast<int>(sizeof(T));
    static constexpr int WORK_BYTES = IS_HALF ? (56 * 1024) : (51 * 1024);
    static constexpr int STAGE_BYTES = 2 * RAW_BYTES + WORK_BYTES;
    static constexpr int WORK_OFFSET = RAW_BYTES;
    static constexpr int RAW1_OFFSET = STAGE_BYTES - RAW_BYTES;
    static constexpr int DIFF_BYTES = STAGE_BYTES - RAW_BYTES;
    static constexpr int PAIRS = IS_HALF ? 5312 : 6144;
    static constexpr int PAIRS_COLD = 1536;
    static constexpr int MASK_STRIDE = IS_HALF ? 768 : 512;
    static constexpr int MASK_BYTES = 6 * MASK_STRIDE;
    static constexpr int SUB_MASK_STRIDE = 256;
    static constexpr int SUB_MASK_BYTES = 4 * SUB_MASK_STRIDE;
    static constexpr int RGB_WORDS = ((3 * TILE_X) / 32 + 16 + 7) & ~7;
    static constexpr int OUT_ROW_BYTES = GROUP * 32 * static_cast<int>(sizeof(int64_t));
    // Place subX at 0 mod 512 right after 3*PAIRS + 128 (p0@64, p1, p2) so XOff(0)=0 vs p0@256 and XOff(1,2)=256 vs p1,p2@0!
    static constexpr int SUBX_OFF = (((3 * PAIRS + 128) * 4) + 511) & ~511;

    static_assert(STRIDE % 128 == 0);
    static_assert(TILE_X % 256 == 0);
    static_assert(PAIRS / 64 <= 255);
    static_assert((3 * PAIRS + 384) * 4 + 4096 <= DIFF_BYTES);
    static_assert(SUBX_OFF + XS_FLOATS * 4 <= DIFF_BYTES);
    static_assert(OUT_ROW_BYTES * 2 + 16384 <= STAGE_BYTES);
    static_assert(offsetof(RadiusEarlyTilingData, rgb) % 32 == 0);
    static_assert(offsetof(RadiusEarlyTilingData, lanes) % 32 == 0);
    static_assert(offsetof(RadiusEarlyTilingData, merge) % 32 == 0);

    struct Buffers {
        // Stage starts at 0 (512B-aligned). Layout: [raw0 | work | raw1].
        uint8_t stage[STAGE_BYTES];
        alignas(512) float xs[XS_FLOATS];   // 0 mod 512: d0@0 vs p0@256, d1,d2@256 vs p1,p2@0!
        float broadcast[3][GROUP * 8];      // 6,144 B
        float ys[4][YS_CAP];
        int32_t lane[TILE_X];
        int32_t hits[GROUP * 32];
        uint8_t masks[MASK_BYTES];
        uint8_t subMasks[SUB_MASK_BYTES];
        uint32_t rgb[RGB_WORDS];
        int32_t live[GROUP];
        uint8_t cnt[GROUP];
        int64_t ptr[40];
    };
    static_assert(offsetof(Buffers, stage) == 0);
    static_assert(offsetof(Buffers, xs) % 512 == 0);
    static_assert(sizeof(Buffers) <= 196096);

    __aicore__ static constexpr int XOff(int d) { return d == 0 ? 0 : (d * STRIDE + 64); }

    RadiusTilingData t;
    GM_ADDR tilingGm;
    __gm__ T *xGm, *yGm;
    __gm__ int64_t *outGm;
    __ubuf__ float *diffPtr;
    float lo[3], hi[3];
    float loMid[2], hiMid[2];
    float brickMidYZ[2];
    half lowerHalf[3], upperHalf[3];
    half loMidH[2], hiMidH[2];
    uint64_t activeMask;
    uint8_t subStart[4];
    uint8_t subLen[4];
    bool bankBusy[2];
    bool subReady;
    bool hasBrickMid;
    bool prefetchedNext;
    int8_t narrowAxis;
    int core, k, pitch, xb, xe, first, rows, active, nextFetchPos, nextFetchSlot;

    template <typename U> __aicore__ static inline __ubuf__ U *UB(uint32_t byteOff) {
        return reinterpret_cast<__ubuf__ U *>(static_cast<uintptr_t>(byteOff));
    }
    template <typename U> __aicore__ static inline LocalTensor<U> TensorAt(uint32_t byteOff, uint32_t count) {
        return LocalTensor<U>(TPosition::VECCALC, byteOff, count);
    }
    __aicore__ static inline int Min(int a, int b) { return a < b ? a : b; }
    __aicore__ static inline float Abs(float a) { return a < 0 ? -a : a; }

    __attribute__((noinline)) __aicore__ static half FloatToHalfDirected(float f, bool roundUp) {
        const uint32_t u = *reinterpret_cast<const uint32_t *>(&f);
        const uint32_t sign = (u >> 16) & 0x8000u;
        const uint32_t absU = u & 0x7FFFFFFFu;
        const bool away = (sign == 0u) ? roundUp : !roundUp;
        uint16_t mag;
        if (absU == 0u) {
            mag = 0u;
        } else if (absU > 0x477FE000u) {
            mag = away ? 0x7C00u : 0x7BFFu;
        } else if (absU < 0x38800000u) {
            mag = away ? 0x0400u : 0x0000u;
        } else {
            const uint32_t exp16 = (absU >> 23) - 112u;
            const uint32_t mant = (absU >> 13) & 0x3FFu;
            mag = static_cast<uint16_t>((exp16 << 10) | mant);
            if (away && (absU & 0x1FFFu) != 0u) ++mag;
        }
        const uint16_t h = static_cast<uint16_t>(sign | mag);
        return *reinterpret_cast<const half *>(&h);
    }

    __aicore__ inline int GetCount(int q) const { return static_cast<int>(UB<uint8_t>(offsetof(Buffers, cnt))[q]); }
    __aicore__ inline void SetCount(int q, int n) { UB<uint8_t>(offsetof(Buffers, cnt))[q] = static_cast<uint8_t>(n); }

    __aicore__ static inline uint32_t RawByteOff(int slot) { return slot ? RAW1_OFFSET : 0u; }
    __aicore__ static inline __ubuf__ float *SoaPtr() { return UB<float>(WORK_OFFSET); }
    __aicore__ static inline __ubuf__ float *XsPtr() { return UB<float>(offsetof(Buffers, xs)); }
    __aicore__ static inline __ubuf__ float *YsPtr() { return UB<float>(offsetof(Buffers, ys)); }
    __aicore__ static inline __ubuf__ int32_t *QiPtr() {
        return UB<int32_t>(offsetof(Buffers, ys) + 3 * YS_CAP * sizeof(float));
    }
    __aicore__ static inline __ubuf__ int32_t *LanePtr() { return UB<int32_t>(offsetof(Buffers, lane)); }
    __aicore__ static inline __ubuf__ int32_t *HitsPtr() { return UB<int32_t>(offsetof(Buffers, hits)); }
    __aicore__ static inline __ubuf__ float *BcastPtr() { return UB<float>(offsetof(Buffers, broadcast)); }
    __aicore__ static inline __ubuf__ uint8_t *MaskPtr() { return UB<uint8_t>(offsetof(Buffers, masks)); }
    __aicore__ static inline __ubuf__ uint8_t *SubMaskPtr() { return UB<uint8_t>(offsetof(Buffers, subMasks)); }
    __aicore__ static inline __ubuf__ uint32_t *RgbPtr() { return UB<uint32_t>(offsetof(Buffers, rgb)); }
    __aicore__ inline __ubuf__ float *SelPtr() const { return diffPtr + 64; }
    __aicore__ static inline __ubuf__ int32_t *LivePtr() { return UB<int32_t>(offsetof(Buffers, live)); }
    __aicore__ static inline __ubuf__ int64_t *PtrBuf() { return UB<int64_t>(offsetof(Buffers, ptr)); }

    __attribute__((noinline, section(".radius_early_fallback"))) __aicore__ void FetchPad(
        __gm__ T *gm, int pos, int n, int slot) {
        GlobalTensor<T> src;
        src.SetGlobalBuffer(gm + pos * 3);
        DataCopyPad(TensorAt<T>(RawByteOff(slot), 3 * TILE_X), src,
                    {1, static_cast<uint32_t>(3 * n * sizeof(T)), 0, 0, 0},
                    DataCopyPadExtParams<T>{false, 0, 0, 0});
    }
    __attribute__((noinline)) __aicore__ void Fetch(__gm__ T *gm, int pos, int n, int slot) {
        if (bankBusy[slot]) {
            wait_flag(PIPE_V, PIPE_MTE2, slot ? EVENT_ID2 : EVENT_ID1);
            bankBusy[slot] = false;
        }
        const uint32_t bytes = static_cast<uint32_t>(3 * n) * static_cast<uint32_t>(sizeof(T));
        const uint32_t offBytes = static_cast<uint32_t>(pos * 3) * static_cast<uint32_t>(sizeof(T));
        if (((offBytes | bytes) & 31u) == 0u) {
            copy_gm_to_ubuf(UB<void>(RawByteOff(slot)), gm + pos * 3, 0, 1, bytes >> 5, 0, 0);
        } else {
            FetchPad(gm, pos, n, slot);
        }
        set_flag(PIPE_MTE2, PIPE_V, slot ? EVENT_ID2 : EVENT_ID1);
    }
    __aicore__ inline void ReleaseBank(int slot) {
        set_flag(PIPE_V, PIPE_MTE2, slot ? EVENT_ID2 : EVENT_ID1);
        bankBusy[slot] = true;
    }
    __attribute__((noinline)) __aicore__ void TriggerDeferredFetch() {
        if constexpr (!IS_HALF) {
            if (!prefetchedNext && nextFetchPos < xe) {
                Fetch(xGm, nextFetchPos, Min(TILE_X, xe - nextFetchPos), nextFetchSlot);
                prefetchedNext = true;
            }
        }
    }
    __aicore__ inline void DrainBanks() {
        if (bankBusy[0]) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            bankBusy[0] = false;
        }
        if (bankBusy[1]) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            bankBusy[1] = false;
        }
    }

    __attribute__((noinline)) __aicore__ void DecodeY(int n) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        auto *soa = SoaPtr();
        if constexpr (IS_HALF) {
            auto *a = UB<uint16_t>(0);
            auto *b = UB<uint16_t>(12 * 1024);
            auto *pat = reinterpret_cast<__ubuf__ uint16_t *>(RgbPtr());
            set_mask_count();
            set_vector_mask(0, 3 * n);
            vreducev2(b, a, pat, 1, 1, 0, 8, 0);
            vreducev2(b + TILE_Y, a, pat + 32, 1, 1, 0, 8, 0);
            vreducev2(b + 2 * TILE_Y, a, pat + 16, 1, 1, 0, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);
            set_vector_mask(0, ~0ull);
            const uint8_t rep = static_cast<uint8_t>((n + 63) >> 6);
            auto *bh = UB<half>(12 * 1024);
            for (int d = 0; d < 3; ++d) vconv_f162f32(soa + d * TILE_Y, bh + d * TILE_Y, rep, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
        } else {
            auto *a = UB<uint32_t>(0);
            auto *b = reinterpret_cast<__ubuf__ uint32_t *>(soa);
            auto *p = RgbPtr();
            set_mask_count();
            set_vector_mask(0, 3 * n);
            vreducev2(b, a, p, 1, 1, 0, 8, 0);
            vreducev2(b + TILE_Y, a, p + 16, 1, 1, 0, 8, 0);
            vreducev2(b + 2 * TILE_Y, a, p + 8, 1, 1, 0, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);
        }
    }

    // Batched-barrier brick partitioning (4 barriers instead of 12, zero copy_ubuf_to_ubuf).
    __aicore__ inline int PartitionMask(int n, int brick) {
        auto *soa = SoaPtr();
        auto *redTmp = XsPtr();
        auto *extrema = XsPtr() + 256;
        auto *bits = MaskPtr();
        auto *words = reinterpret_cast<__ubuf__ uint16_t *>(bits);
        const int width = (n + 63) & ~63;
        const int full = n >> 6;
        if (full > 1) {
            set_vector_mask(0, ~0ull);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) {
                vcmin(redTmp + d * 64, soa + d * TILE_Y, static_cast<uint8_t>(full), 1, 1, 8, Order_t::ONLY_VALUE);
                vcmax(redTmp + d * 64 + 32, soa + d * TILE_Y, static_cast<uint8_t>(full), 1, 1, 8, Order_t::ONLY_VALUE);
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(0, (1ull << full) - 1ull);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) {
                vcmin(extrema + d * 16, redTmp + d * 64, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                vcmax(extrema + d * 16 + 8, redTmp + d * 64 + 32, 1, 1, 1, 8, Order_t::ONLY_VALUE);
            }
        } else {
            const int ns = Min(n, 64);
            set_vector_mask(0, ns == 64 ? ~0ull : ((1ull << ns) - 1ull));
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) {
                vcmin(extrema + d * 16, soa + d * TILE_Y, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                vcmax(extrema + d * 16 + 8, soa + d * TILE_Y, 1, 1, 1, 8, Order_t::ONLY_VALUE);
            }
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        bool dense = true;
        for (int d = 0; d < 3; ++d) dense &= (extrema[d * 16 + 8] - extrema[d * 16]) <= t.r;
        if (dense) return -1;

        const uint8_t repF = static_cast<uint8_t>(width >> 6);
        int nMasks = 0;
        hasBrickMid = true;
        set_vector_mask(0, ~0ull);
        #pragma clang loop unroll(disable)
        for (int d = 0; d < 3; ++d) {
            const int div = d == 0 ? EARLY_DX : d == 1 ? EARLY_DY : EARLY_DZ;
            const int side = brick % div;
            brick /= div;
            float low = extrema[d * 16], high = extrema[d * 16 + 8];
            if (!(low < high)) hasBrickMid = false;
            float step = (high - low) / div;
            float lower = low + step * side, upper = low + step * (side + 1);
            if (d > 0) brickMidYZ[d - 1] = 0.5f * (lower + upper);
            if (side) {
                vcmpvs_ge(bits + nMasks * 256, soa + d * TILE_Y, lower, repF, 1, 1, 8, 8);
                ++nMasks;
            }
            if (side + 1 < div) {
                vcmpvs_lt(bits + nMasks * 256, soa + d * TILE_Y, upper, repF, 1, 1, 8, 8);
                ++nMasks;
            }
        }
        pipe_barrier(PIPE_V);
        set_vector_mask(~0ull, ~0ull);
        while (nMasks > 1) {
            const int halfN = nMasks >> 1;
            for (int i = 0; i < halfN; ++i)
                vand(words + i * 128, words + i * 128, words + (nMasks - 1 - i) * 128, 1, 1, 1, 1, 8, 8, 8);
            nMasks = (nMasks + 1) >> 1;
            pipe_barrier(PIPE_V);
        }
        auto *p = reinterpret_cast<__ubuf__ uint32_t *>(bits);
        set_mask_count();
        set_vector_mask(0, n);
        vreducev2(UB<uint32_t>(0), reinterpret_cast<__ubuf__ uint32_t *>(LanePtr()), p, 1, 1, 0, 8, 0);
        set_mask_norm();
        pipe_barrier(PIPE_V);
        return get_rsvd_cnt();
    }

    __aicore__ inline int Partition(int begin, int n, int brick) {
        const int count = PartitionMask(n, brick);
        if (count <= 0 || count > YS_CAP) return count;
        auto *a = reinterpret_cast<__ubuf__ uint32_t *>(SoaPtr());
        auto *b = reinterpret_cast<__ubuf__ uint32_t *>(YsPtr());
        auto *p = reinterpret_cast<__ubuf__ uint32_t *>(MaskPtr());
        set_mask_count();
        set_vector_mask(0, n);
        #pragma clang loop unroll(disable)
        for (int d = 0; d < 3; ++d) vreducev2(b + d * YS_CAP, a + d * TILE_Y, p, 1, 1, 0, 8, 0);
        set_mask_norm();
        set_vector_mask(0, ~0ull);
        vadds(QiPtr(), UB<int32_t>(0), begin, static_cast<uint8_t>((count + 63) >> 6), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        return count;
    }

    __attribute__((noinline, aligned(4096), section(".radius_early_fallback"))) __aicore__ void RunOversizedBatch(
        int begin, int n, int matched) {
        for (int chunk = 0; chunk < matched; chunk += YS_CAP) {
            if (chunk > 0) {
                DrainBanks();
                Fetch(yGm, begin, n, 0);
                if (xe > xb) Fetch(xGm, xb, Min(TILE_X, xe - xb), 1);
                DecodeY(n);
                PartitionMask(n, core);
            }
            const int take = Min(YS_CAP, matched - chunk);
            auto *idx = UB<int32_t>(0) + chunk;
            auto *offB = reinterpret_cast<__ubuf__ int32_t *>(XsPtr());
            const uint8_t rep = static_cast<uint8_t>((take + 63) >> 6);
            set_vector_mask(0, ~0ull);
            vadds(QiPtr(), idx, begin, rep, 1, 1, 8, 8);
            vmuls(offB, idx, 4, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            auto *soa = SoaPtr();
            auto *ys = YsPtr();
            const int full = take >> 6, rem = take & 63;
            for (int d = 0; d < 3; ++d) {
                const uint32_t base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(soa + d * TILE_Y));
                if (full) {
                    set_vector_mask(0, ~0ull);
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(ys + d * YS_CAP),
                            reinterpret_cast<__ubuf__ uint32_t *>(offB), base, 8, static_cast<uint8_t>(full));
                }
                if (rem) {
                    set_vector_mask(0, (1ull << rem) - 1ull);
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(ys + d * YS_CAP + full * 64),
                            reinterpret_cast<__ubuf__ uint32_t *>(offB + full * 64), base, 8, 1);
                }
            }
            pipe_barrier(PIPE_V);
            ReleaseBank(0);
            for (first = 0; first < take; first += GROUP) {
                rows = Min(GROUP, take - first);
                Group();
            }
        }
    }

    __attribute__((noinline, section(".radius_early_fallback"))) __aicore__ void FlushOverflow(
        int n, int retained, int bank, int base, int count, bool &fresh, bool final) {
        auto *xs = XsPtr();
        if constexpr (IS_HALF) {
            copy_ubuf_to_ubuf(SubMaskPtr(), MaskPtr(), 0, 1, static_cast<uint16_t>(MASK_STRIDE >> 5), 0, 0);
            if (fresh && subReady && retained) {
                auto *xsH = reinterpret_cast<__ubuf__ half *>(xs);
                auto *tmp0 = UB<half>(RawByteOff(bank));
                const uint16_t blks = static_cast<uint16_t>((retained + 15) >> 4);
                const uint8_t repR = static_cast<uint8_t>((retained + 63) >> 6);
                copy_ubuf_to_ubuf(tmp0, xsH, 0, 1, blks, 0, 0);
                pipe_barrier(PIPE_V);
                set_vector_mask(0, ~0ull);
                vconv_f162f32(xs + XOff(2), xsH + 2 * STRIDE, repR, 1, 1, 8, 4);
                vconv_f162f32(xs + XOff(1), xsH + 1 * STRIDE, repR, 1, 1, 8, 4);
                vconv_f162f32(xs + XOff(0), tmp0, repR, 1, 1, 8, 4);
            }
            pipe_barrier(PIPE_V);
            if (retained) {
                diffPtr = UB<float>(RawByteOff(bank));
                FlushImpl(retained, false, fresh, PAIRS_COLD, 256);
                fresh = false;
                if (!active) return;
            }
            auto *axes = UB<half>(WORK_OFFSET + 256);
            auto *b = reinterpret_cast<__ubuf__ uint16_t *>(axes);
            auto *comp = UB<half>(RawByteOff(bank));
            auto *c = reinterpret_cast<__ubuf__ uint16_t *>(comp);
            auto *p16 = reinterpret_cast<__ubuf__ uint16_t *>(SubMaskPtr());
            auto *p32 = reinterpret_cast<__ubuf__ uint32_t *>(SubMaskPtr());
            for (int off = 0; off < n && active; off += 1024) {
                const int cn = Min(1024, n - off);
                const bool isLast = final && (off + cn == n);
                set_mask_count();
                set_vector_mask(0, cn);
                for (int d = 0; d < 3; ++d) vreducev2(c + d * 1024, b + d * TILE_X + off, p16 + (off >> 4), 1, 1, 0, 8, 0);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xs + XOff(3)),
                          reinterpret_cast<__ubuf__ uint32_t *>(LanePtr() + off), p32 + (off >> 5), 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);
                const int got = get_rsvd_cnt();
                if (!got) continue;
                set_vector_mask(0, ~0ull);
                const uint8_t repC = static_cast<uint8_t>((got + 63) >> 6);
                if (base) {
                    auto *ids = reinterpret_cast<__ubuf__ int32_t *>(xs + XOff(3));
                    vadds(ids, ids, base, repC, 1, 1, 8, 8);
                }
                for (int d = 0; d < 3; ++d) vconv_f162f32(xs + XOff(d), comp + d * 1024, repC, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                diffPtr = UB<float>(RawByteOff(bank));
                FlushImpl(got, isLast, fresh, PAIRS_COLD, 256);
                fresh = false;
            }
        } else {
            auto *sel = UB<int32_t>(WORK_OFFSET);
            const uint32_t coldDiffOff = WORK_OFFSET + TILE_X * static_cast<uint32_t>(sizeof(int32_t));
            if (retained) {
                diffPtr = UB<float>(coldDiffOff);
                FlushImpl(retained, false, fresh, PAIRS_COLD, 256);
                fresh = false;
                if (!active) return;
            }
            const uint32_t inBase = RawByteOff(bank);
            for (int off = 0; off < count && active; off += 1024) {
                const int got = Min(1024, count - off);
                const bool isLast = final && (off + got == count);
                set_vector_mask(0, ~0ull);
                const uint8_t repC = static_cast<uint8_t>((got + 63) >> 6);
                vadds(reinterpret_cast<__ubuf__ int32_t *>(xs + XOff(3)), sel + off, base, repC, 1, 1, 8, 8);
                vmuls(sel + off, sel + off, 12, repC, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                const int full = got >> 6, rem = got & 63;
                if (full) {
                    set_vector_mask(0, ~0ull);
                    for (int d = 0; d < 3; ++d)
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(xs + XOff(d)),
                                reinterpret_cast<__ubuf__ uint32_t *>(sel + off), inBase + 4u * d, 8,
                                static_cast<uint8_t>(full));
                }
                if (rem) {
                    set_vector_mask(0, (1ull << rem) - 1ull);
                    for (int d = 0; d < 3; ++d)
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(xs + XOff(d) + full * 64),
                                reinterpret_cast<__ubuf__ uint32_t *>(sel + off + full * 64), inBase + 4u * d, 8, 1);
                }
                pipe_barrier(PIPE_V);
                diffPtr = UB<float>(coldDiffOff);
                FlushImpl(got, isLast, fresh, PAIRS_COLD, 256);
                fresh = false;
            }
        }
    }

    // Single-shot 1-axis-first sparse filter (supports c0 <= 1280 for FP16, <= 1024 for FP32).
    __attribute__((noinline)) __aicore__ int PackSparse1D(int n, int pos, int bank, int base, int d0) {
        wait_flag(PIPE_MTE2, PIPE_V, bank ? EVENT_ID2 : EVENT_ID1);
        auto *bits = MaskPtr();
        auto *words = reinterpret_cast<__ubuf__ uint16_t *>(bits);
        auto *xs = XsPtr();
        const uint32_t inBase = RawByteOff(bank);
        const int d1 = d0 == 0 ? 1 : 0;
        const int d2 = d0 == 2 ? 1 : 2;
        constexpr uint8_t axisRep = static_cast<uint8_t>(MASK_STRIDE >> 8);
        auto *sel = UB<int32_t>(WORK_OFFSET + 16384);
        if constexpr (IS_HALF) {
            auto *a = UB<uint16_t>(inBase);
            auto *xH = UB<half>(WORK_OFFSET);
            auto *pat = reinterpret_cast<__ubuf__ uint16_t *>(RgbPtr()) + (d0 == 0 ? 0 : d0 == 1 ? 32 : 16);
            set_mask_count();
            set_vector_mask(0, 3 * n);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xH), a, pat, 1, 1, 0, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);
            const uint8_t repH = static_cast<uint8_t>((n + 127) >> 7);
            set_vector_mask(~0ull, ~0ull);
            vcmpvs_ge(bits, xH, lowerHalf[d0], repH, 1, 1, 8, 8);
            vcmpvs_le(bits + MASK_STRIDE, xH, upperHalf[d0], repH, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vand(words, words, words + (MASK_STRIDE >> 1), axisRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            auto *a = UB<uint32_t>(inBase);
            auto *xF = UB<float>(WORK_OFFSET);
            auto *pat = RgbPtr() + (d0 == 0 ? 0 : d0 == 1 ? 16 : 8);
            set_mask_count();
            set_vector_mask(0, 3 * n);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xF), a, pat, 1, 1, 0, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);
            const uint8_t repF = static_cast<uint8_t>((n + 63) >> 6);
            set_vector_mask(0, ~0ull);
            vcmpvs_ge(bits, xF, lo[d0], repF, 1, 1, 8, 8);
            vcmpvs_le(bits + MASK_STRIDE, xF, hi[d0], repF, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(~0ull, ~0ull);
            vand(words, words, words + (MASK_STRIDE >> 1), axisRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        set_mask_count();
        set_vector_mask(0, n);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(sel),
                  reinterpret_cast<__ubuf__ uint32_t *>(LanePtr()),
                  reinterpret_cast<__ubuf__ uint32_t *>(bits), 1, 1, 0, 8, 0);
        set_mask_norm();
        pipe_barrier(PIPE_V);
        const int c0 = get_rsvd_cnt();
        if (!c0) return 0;
        if (c0 > (IS_HALF ? 1280 : 1024)) return -1;

        const uint8_t repG = static_cast<uint8_t>((c0 + 63) >> 6);
        auto *offB = UB<int32_t>(WORK_OFFSET);
        set_vector_mask(0, ~0ull);
        vmuls(offB, sel, IS_HALF ? 6 : 12, repG, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if constexpr (IS_HALF) {
            auto *yH = UB<half>(WORK_OFFSET + 5120);
            auto *zH = UB<half>(WORK_OFFSET + 7680);
            auto *finSel = UB<int32_t>(WORK_OFFSET + 10240);
            const int full = c0 >> 7, rem = c0 & 127;
            if (full) {
                set_vector_mask(~0ull, ~0ull);
                vgather(reinterpret_cast<__ubuf__ uint16_t *>(yH), reinterpret_cast<__ubuf__ uint32_t *>(offB),
                        inBase + 2u * d1, 8, static_cast<uint8_t>(full));
                vgather(reinterpret_cast<__ubuf__ uint16_t *>(zH), reinterpret_cast<__ubuf__ uint32_t *>(offB),
                        inBase + 2u * d2, 8, static_cast<uint8_t>(full));
            }
            if (rem) {
                set_vector_mask(rem > 64 ? ((1ull << (rem - 64)) - 1ull) : 0ull,
                                rem >= 64 ? ~0ull : ((1ull << rem) - 1ull));
                vgather(reinterpret_cast<__ubuf__ uint16_t *>(yH) + full * 128,
                        reinterpret_cast<__ubuf__ uint32_t *>(offB + full * 128), inBase + 2u * d1, 8, 1);
                vgather(reinterpret_cast<__ubuf__ uint16_t *>(zH) + full * 128,
                        reinterpret_cast<__ubuf__ uint32_t *>(offB + full * 128), inBase + 2u * d2, 8, 1);
            }
            pipe_barrier(PIPE_V);
            const uint8_t repH = static_cast<uint8_t>((c0 + 127) >> 7);
            set_vector_mask(~0ull, ~0ull);
            vcmpvs_ge(bits + 0 * 256, yH, lowerHalf[d1], repH, 1, 1, 8, 8);
            vcmpvs_le(bits + 1 * 256, yH, upperHalf[d1], repH, 1, 1, 8, 8);
            vcmpvs_ge(bits + 2 * 256, zH, lowerHalf[d2], repH, 1, 1, 8, 8);
            vcmpvs_le(bits + 3 * 256, zH, upperHalf[d2], repH, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vand(words, words, words + 128, 1, 1, 1, 1, 8, 8, 8);
            vand(words + 256, words + 256, words + 384, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vand(words, words, words + 256, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_mask_count();
            set_vector_mask(0, c0);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(finSel),
                      reinterpret_cast<__ubuf__ uint32_t *>(sel),
                      reinterpret_cast<__ubuf__ uint32_t *>(bits), 1, 1, 0, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);
            const int cnt = get_rsvd_cnt();
            if (!cnt) return 0;
            if (pos + cnt > SAFE_XS) return -1;
            const uint8_t repC = static_cast<uint8_t>((cnt + 63) >> 6);
            set_vector_mask(0, ~0ull);
            vadds(reinterpret_cast<__ubuf__ int32_t *>(xs + XOff(3) + pos), finSel, base, repC, 1, 1, 8, 8);
            vmuls(finSel, finSel, 6, repC, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            auto *comp16 = UB<uint16_t>(WORK_OFFSET);
            const int fC = cnt >> 7, rC = cnt & 127;
            if (fC) {
                set_vector_mask(~0ull, ~0ull);
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 3; ++d)
                    vgather(comp16 + d * 1280, reinterpret_cast<__ubuf__ uint32_t *>(finSel),
                            inBase + 2u * d, 8, static_cast<uint8_t>(fC));
            }
            if (rC) {
                set_vector_mask(rC > 64 ? ((1ull << (rC - 64)) - 1ull) : 0ull,
                                rC >= 64 ? ~0ull : ((1ull << rC) - 1ull));
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 3; ++d)
                    vgather(comp16 + d * 1280 + fC * 128,
                            reinterpret_cast<__ubuf__ uint32_t *>(finSel + fC * 128), inBase + 2u * d, 8, 1);
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(0, ~0ull);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d)
                vconv_f162f32(xs + XOff(d) + pos, reinterpret_cast<__ubuf__ half *>(comp16 + d * 1280),
                              repC, 1, 1, 8, 4);
            return cnt;
        } else {
            auto *yF = UB<float>(WORK_OFFSET + 4096);
            auto *zF = UB<float>(WORK_OFFSET + 8192);
            auto *finSel = UB<int32_t>(WORK_OFFSET + 12288);
            const int full = c0 >> 6, rem = c0 & 63;
            if (full) {
                set_vector_mask(0, ~0ull);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(yF), reinterpret_cast<__ubuf__ uint32_t *>(offB),
                        inBase + 4u * d1, 8, static_cast<uint8_t>(full));
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(zF), reinterpret_cast<__ubuf__ uint32_t *>(offB),
                        inBase + 4u * d2, 8, static_cast<uint8_t>(full));
            }
            if (rem) {
                set_vector_mask(0, (1ull << rem) - 1ull);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(yF + full * 64),
                        reinterpret_cast<__ubuf__ uint32_t *>(offB + full * 64), inBase + 4u * d1, 8, 1);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(zF + full * 64),
                        reinterpret_cast<__ubuf__ uint32_t *>(offB + full * 64), inBase + 4u * d2, 8, 1);
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(0, ~0ull);
            vcmpvs_ge(bits + 0 * 256, yF, lo[d1], repG, 1, 1, 8, 8);
            vcmpvs_le(bits + 1 * 256, yF, hi[d1], repG, 1, 1, 8, 8);
            vcmpvs_ge(bits + 2 * 256, zF, lo[d2], repG, 1, 1, 8, 8);
            vcmpvs_le(bits + 3 * 256, zF, hi[d2], repG, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(~0ull, ~0ull);
            vand(words, words, words + 128, 1, 1, 1, 1, 8, 8, 8);
            vand(words + 256, words + 256, words + 384, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vand(words, words, words + 256, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_mask_count();
            set_vector_mask(0, c0);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(finSel),
                      reinterpret_cast<__ubuf__ uint32_t *>(sel),
                      reinterpret_cast<__ubuf__ uint32_t *>(bits), 1, 1, 0, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);
            const int cnt = get_rsvd_cnt();
            if (!cnt) return 0;
            if (pos + cnt > SAFE_XS) return -1;
            const uint8_t repC = static_cast<uint8_t>((cnt + 63) >> 6);
            set_vector_mask(0, ~0ull);
            vadds(reinterpret_cast<__ubuf__ int32_t *>(xs + 3 * STRIDE + pos), finSel, base, repC, 1, 1, 8, 8);
            vmuls(finSel, finSel, 12, repC, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            const int fC = cnt >> 6, rC = cnt & 63;
            if (fC) {
                set_vector_mask(0, ~0ull);
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 3; ++d)
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(xs + d * STRIDE + pos),
                            reinterpret_cast<__ubuf__ uint32_t *>(finSel), inBase + 4u * d, 8,
                            static_cast<uint8_t>(fC));
            }
            if (rC) {
                set_vector_mask(0, (1ull << rC) - 1ull);
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 3; ++d)
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(xs + d * STRIDE + pos + fC * 64),
                            reinterpret_cast<__ubuf__ uint32_t *>(finSel + fC * 64), inBase + 4u * d, 8, 1);
            }
            return cnt;
        }
    }

    __attribute__((noinline, section(".radius_early_fallback"))) __aicore__ void HandleSparseFallback(
        int n, int retained, int slot, int pos, bool &fresh, bool final) {
        if (retained) {
            diffPtr = UB<float>(slot ? WORK_OFFSET : 0u);
            pipe_barrier(PIPE_V);
            FlushImpl(retained, false, fresh, PAIRS, 512);
            fresh = false;
        }
        if (!active) return;
        set_flag(PIPE_MTE2, PIPE_V, slot ? EVENT_ID2 : EVENT_ID1);
        const int p2 = PackHalf(n, 0, slot, pos);
        if (p2 < 0) {
            FlushOverflow(n, 0, slot, pos, -p2 - 1, fresh, final);
        } else if (p2 > 0) {
            diffPtr = UB<float>(slot ? WORK_OFFSET : 0u);
            pipe_barrier(PIPE_V);
            FlushImpl(p2, final, fresh, PAIRS, 512);
            fresh = false;
        }
    }

    __attribute__((noinline)) __aicore__ int PackHalf(int n, int pos, int bank, int base, bool storeHalf = false) {
        wait_flag(PIPE_MTE2, PIPE_V, bank ? EVENT_ID2 : EVENT_ID1);
        auto *bits = MaskPtr();
        auto *words = reinterpret_cast<__ubuf__ uint16_t *>(bits);
        auto *pat = reinterpret_cast<__ubuf__ uint16_t *>(RgbPtr());
        auto *xs = XsPtr();
        constexpr uint8_t axisRep = static_cast<uint8_t>(MASK_STRIDE >> 8);
        const uint8_t repH = static_cast<uint8_t>((n + 127) >> 7);
        if constexpr (IS_HALF) {
            auto *a = UB<uint16_t>(RawByteOff(bank));
            auto *axes = UB<half>(WORK_OFFSET + 256); // 256 mod 512 vs a@0 mod 512 -> zero bank conflict!
            auto *b = reinterpret_cast<__ubuf__ uint16_t *>(axes);
            set_mask_count();
            set_vector_mask(0, 3 * n);
            vreducev2(b, a, pat, 1, 1, 0, 8, 0);
            vreducev2(b + TILE_X, a, pat + 32, 1, 1, 0, 8, 0);
            vreducev2(b + 2 * TILE_X, a, pat + 16, 1, 1, 0, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);
            set_vector_mask(~0ull, ~0ull);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) {
                vcmpvs_ge(bits + d * MASK_STRIDE, axes + d * TILE_X, lowerHalf[d], repH, 1, 1, 8, 8);
                vcmpvs_le(bits + (3 + d) * MASK_STRIDE, axes + d * TILE_X, upperHalf[d], repH, 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
            vand(words, words, words + 3 * (MASK_STRIDE >> 1), static_cast<uint8_t>(3 * axisRep), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vand(words, words, words + (MASK_STRIDE >> 1), axisRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vand(words, words, words + 2 * (MASK_STRIDE >> 1), axisRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            auto *sel = UB<int32_t>(RawByteOff(bank));
            auto *p32 = reinterpret_cast<__ubuf__ uint32_t *>(bits);
            set_mask_count();
            set_vector_mask(0, n);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(sel),
                      reinterpret_cast<__ubuf__ uint32_t *>(LanePtr()), p32, 1, 1, 0, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);
            const int count = get_rsvd_cnt();
            if (!count) return 0;
            if (pos + count > SAFE_XS) return -(count + 1);
            const uint8_t repC = static_cast<uint8_t>((count + 63) >> 6);
            set_vector_mask(0, ~0ull);
            vadds(reinterpret_cast<__ubuf__ int32_t *>(xs + XOff(3) + pos), sel, base, repC, 1, 1, 8, 8);
            if (storeHalf) {
                auto *c = reinterpret_cast<__ubuf__ uint16_t *>(xs);
                set_mask_count();
                set_vector_mask(0, n);
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 3; ++d)
                    vreducev2(c + d * STRIDE + pos, b + d * TILE_X, words, 1, 1, 0, 8, 0);
                set_mask_norm();
                return count;
            }
            auto *comp = UB<half>(RawByteOff(bank) + TILE_X * static_cast<uint32_t>(sizeof(int32_t)));
            auto *c = reinterpret_cast<__ubuf__ uint16_t *>(comp);
            set_mask_count();
            set_vector_mask(0, n);
            for (int d = 0; d < 3; ++d) vreducev2(c + d * STRIDE, b + d * TILE_X, words, 1, 1, 0, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);
            set_vector_mask(0, ~0ull);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d)
                vconv_f162f32(xs + XOff(d) + pos, comp + d * STRIDE, repC, 1, 1, 8, 4);
            return count;
        } else {
            auto *input = UB<float>(RawByteOff(bank));
            auto *packed = UB<half>(WORK_OFFSET + 256); // 256 mod 512 vs input@0 & axes@0 -> zero bank conflict!
            auto *axes = UB<half>(WORK_OFFSET + 512 + 3 * TILE_X * 2); // 0 mod 512!
            set_vector_mask(0, ~0ull);
            vconv_f322f16r(packed, input, static_cast<uint8_t>((3 * n + 63) >> 6), 1, 1, 4, 8);
            pipe_barrier(PIPE_V);
            auto *a = reinterpret_cast<__ubuf__ uint16_t *>(packed);
            auto *b = reinterpret_cast<__ubuf__ uint16_t *>(axes);
            set_mask_count();
            set_vector_mask(0, 3 * n);
            vreducev2(b, a, pat, 1, 1, 0, 8, 0);
            vreducev2(b + TILE_X, a, pat + 32, 1, 1, 0, 8, 0);
            vreducev2(b + 2 * TILE_X, a, pat + 16, 1, 1, 0, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);
            set_vector_mask(~0ull, ~0ull);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) {
                vcmpvs_ge(bits + d * MASK_STRIDE, axes + d * TILE_X, lowerHalf[d], repH, 1, 1, 8, 8);
                vcmpvs_le(bits + (3 + d) * MASK_STRIDE, axes + d * TILE_X, upperHalf[d], repH, 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
            vand(words, words, words + 3 * (MASK_STRIDE >> 1), static_cast<uint8_t>(3 * axisRep), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vand(words, words, words + (MASK_STRIDE >> 1), axisRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vand(words, words, words + 2 * (MASK_STRIDE >> 1), axisRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            auto *sel = UB<int32_t>(WORK_OFFSET);
            auto *p32 = reinterpret_cast<__ubuf__ uint32_t *>(bits);
            set_mask_count();
            set_vector_mask(0, n);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(sel),
                      reinterpret_cast<__ubuf__ uint32_t *>(LanePtr()), p32, 1, 1, 0, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);
            const int count = get_rsvd_cnt();
            if (!count) return 0;
            if (pos + count > SAFE_XS) return -(count + 1);
            set_vector_mask(0, ~0ull);
            const uint8_t repC = static_cast<uint8_t>((count + 63) >> 6);
            vadds(reinterpret_cast<__ubuf__ int32_t *>(xs + XOff(3) + pos), sel, base, repC, 1, 1, 8, 8);
            vmuls(sel, sel, 12, repC, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            const uint32_t inBase = RawByteOff(bank);
            const int full = count >> 6, rem = count & 63;
            if (full) {
                set_vector_mask(0, ~0ull);
                for (int d = 0; d < 3; ++d)
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(xs + XOff(d) + pos),
                            reinterpret_cast<__ubuf__ uint32_t *>(sel), inBase + 4u * d, 8,
                            static_cast<uint8_t>(full));
            }
            if (rem) {
                set_vector_mask(0, (1ull << rem) - 1ull);
                for (int d = 0; d < 3; ++d)
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(xs + XOff(d) + pos + full * 64),
                            reinterpret_cast<__ubuf__ uint32_t *>(sel + full * 64), inBase + 4u * d, 8, 1);
            }
            return count;
        }
    }

    __attribute__((noinline)) __aicore__ void ComputeBoxBounds(bool &allFinite, float midOut[2], bool needMid) {
        allFinite = true;
        narrowAxis = -1;
        float bestW = 3.0f * t.r;
        const uint16_t negInf = 0xFC00u, posInf = 0x7C00u;
        #pragma clang loop unroll(disable)
        for (int d = 0; d < 3; ++d) {
            const float a = diffPtr[d * 16], b = diffPtr[d * 16 + 8];
            if (!(a <= b)) {
                allFinite = false;
                lo[d] = -3.40282346e38f;
                hi[d] = 3.40282346e38f;
                lowerHalf[d] = *reinterpret_cast<const half *>(&negInf);
                upperHalf[d] = *reinterpret_cast<const half *>(&posInf);
                continue;
            }
            const float pad = 0.00011f + (Abs(a) + Abs(b) + t.r) * 0.00001f;
            lo[d] = (a - t.r) - pad;
            hi[d] = (b + t.r) + pad;
            const float span = hi[d] - lo[d];
            if (span <= bestW) {
                bestW = span;
                narrowAxis = static_cast<int8_t>(d);
            }
            const float loH = !IS_HALF ? (lo[d] - (Abs(lo[d]) * .001f + .000062f)) : lo[d];
            const float hiH = !IS_HALF ? (hi[d] + (Abs(hi[d]) * .001f + .000062f)) : hi[d];
            lowerHalf[d] = FloatToHalfDirected(loH, false);
            upperHalf[d] = FloatToHalfDirected(hiH, true);
            if (needMid && d > 0) {
                const float m = midOut[d - 1];
                loMid[d - 1] = (m - t.r) - pad;
                hiMid[d - 1] = (m + t.r) + pad;
                if constexpr (IS_HALF) {
                    loMidH[d - 1] = FloatToHalfDirected(loMid[d - 1], false);
                    hiMidH[d - 1] = FloatToHalfDirected(hiMid[d - 1], true);
                }
            }
        }
        if (!allFinite) narrowAxis = -1;
    }

    // Fused SetupGroupBox: uses PartitionMask's brickMidYZ to fuse vcmpvs_lt with vcmin/vcmax under ONE V->S fence!
    __attribute__((noinline)) __aicore__ void SetupGroupBox() {
        subReady = false;
        auto *ys = YsPtr();
        auto *bcast = BcastPtr();
        auto *bits = MaskPtr();
        const uint64_t rMask = rows == 64 ? ~0ull : ((1ull << rows) - 1ull);
        const uint8_t brcRep = static_cast<uint8_t>((rows + 7) >> 3);
        const bool canQuad = (rows >= 16 && hasBrickMid);
        set_vector_mask(0, rMask);
        #pragma clang loop unroll(disable)
        for (int d = 0; d < 3; ++d) {
            vcmin(diffPtr + d * 16, ys + d * YS_CAP + first, 1, 1, 1, 8, Order_t::ONLY_VALUE);
            vcmax(diffPtr + d * 16 + 8, ys + d * YS_CAP + first, 1, 1, 1, 8, Order_t::ONLY_VALUE);
        }
        if (canQuad) {
            vcmpvs_lt(bits, ys + 1 * YS_CAP + first, brickMidYZ[0], 1, 1, 1, 8, 8);
            vcmpvs_lt(bits + 32, ys + 2 * YS_CAP + first, brickMidYZ[1], 1, 1, 1, 8, 8);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        bool allFinite = true;
        float midYZ[2] = {brickMidYZ[0], brickMidYZ[1]};
        ComputeBoxBounds(allFinite, midYZ, canQuad);
        if (canQuad && allFinite) {
            const uint64_t ym = *reinterpret_cast<__ubuf__ uint64_t *>(bits) & rMask;
            const uint64_t zm = *reinterpret_cast<__ubuf__ uint64_t *>(bits + 32) & rMask;
            const uint64_t yh = rMask ^ ym, zh = rMask ^ zm;
            auto *live = LivePtr();
            int idx = 0;
            #pragma clang loop unroll(disable)
            for (int g = 0; g < 4; ++g) {
                uint64_t m = ((g & 1) ? yh : ym) & ((g & 2) ? zh : zm);
                subStart[g] = static_cast<uint8_t>(idx);
                while (m) {
                    const int q = __builtin_ctzll(m);
                    live[idx++] = q * 4;
                    m &= m - 1;
                }
                subLen[g] = static_cast<uint8_t>(idx - subStart[g]);
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            auto *liveU = reinterpret_cast<__ubuf__ uint32_t *>(live);
            auto *sel = SelPtr();
            const uint16_t rowBlks = static_cast<uint16_t>((rows + 7) >> 3);
            set_vector_mask(0, rMask);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d)
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(sel + d * GROUP), liveU,
                        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ys + d * YS_CAP + first)), 8, 1);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(diffPtr), liveU,
                    static_cast<uint32_t>(reinterpret_cast<uintptr_t>(QiPtr() + first)), 8, 1);
            pipe_barrier(PIPE_V);
            set_vector_mask(~0ull, ~0ull);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) {
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(bcast + d * GROUP * 8),
                      reinterpret_cast<__ubuf__ uint32_t *>(sel + d * GROUP), 1, 8, brcRep);
                copy_ubuf_to_ubuf(ys + d * YS_CAP + first, sel + d * GROUP, 0, 1, rowBlks, 0, 0);
            }
            copy_ubuf_to_ubuf(QiPtr() + first, diffPtr, 0, 1, rowBlks, 0, 0);
            pipe_barrier(PIPE_V);
            subReady = true;
            return;
        }
        set_vector_mask(~0ull, ~0ull);
        #pragma clang loop unroll(disable)
        for (int d = 0; d < 3; ++d)
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(bcast + d * GROUP * 8),
                  reinterpret_cast<__ubuf__ uint32_t *>(ys + d * YS_CAP + first), 1, 8, brcRep);
        pipe_barrier(PIPE_V);
    }

    // Batched-barrier ShrinkBox: all 3 vgather under 1 barrier, then all 3 vbrcb + 6 vcmin/vcmax!
    __attribute__((noinline)) __aicore__ void ShrinkBox() {
        auto *ys = YsPtr();
        auto *sel = SelPtr();
        auto *bcast = BcastPtr();
        auto *liveU = reinterpret_cast<__ubuf__ uint32_t *>(LivePtr());
        const uint64_t actMask = active == 64 ? ~0ull : ((1ull << active) - 1ull);
        const uint8_t brcRep = static_cast<uint8_t>((active + 7) >> 3);
        set_vector_mask(0, actMask);
        for (int d = 0; d < 3; ++d)
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(sel + d * GROUP), liveU,
                    static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ys + d * YS_CAP + first)), 8, 1);
        pipe_barrier(PIPE_V);
        set_vector_mask(~0ull, ~0ull);
        for (int d = 0; d < 3; ++d)
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(bcast + d * GROUP * 8),
                  reinterpret_cast<__ubuf__ uint32_t *>(sel + d * GROUP), 1, 8, brcRep);
        set_vector_mask(0, actMask);
        for (int d = 0; d < 3; ++d) {
            vcmin(diffPtr + d * 16, sel + d * GROUP, 1, 1, 1, 8, Order_t::ONLY_VALUE);
            vcmax(diffPtr + d * 16 + 8, sel + d * GROUP, 1, 1, 1, 8, Order_t::ONLY_VALUE);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        bool dummy = true;
        float midDummy[2] = {0.f, 0.f};
        ComputeBoxBounds(dummy, midDummy, false);
    }

    __attribute__((noinline, section(".radius_early_fallback"))) __aicore__ void ApplyIgnoreSamePtr(
        __ubuf__ int32_t *idx, int width, uint64_t batchMask, int num, int maskBytes) {
        auto *same = MaskPtr() + MASK_BYTES / 2;
        auto *qi = QiPtr() + first;
        set_vector_mask(0, ~0ull);
        const uint8_t repF = static_cast<uint8_t>(width >> 6);
        uint64_t m = batchMask;
        for (int i = 0; i < num; ++i, m &= m - 1) {
            const int q = __builtin_ctzll(m);
            vcmpvs_eq(same + i * maskBytes, idx, qi[q], repF, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        const uint8_t repW = static_cast<uint8_t>((num * maskBytes + 255) >> 8);
        auto *m16 = reinterpret_cast<__ubuf__ uint16_t *>(MaskPtr());
        auto *s16 = reinterpret_cast<__ubuf__ uint16_t *>(same);
        set_vector_mask(~0ull, ~0ull);
        vnot(s16, s16, repW, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vand(m16, m16, s16, repW, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    // Zero-bank-conflict 3-plane exact FP32 scorer:
    // p0=256 mod 512 vs xSrc+XOff(0)@0 mod 512; p1,p2=0 mod 512 vs xSrc+XOff(1,2)@256 mod 512!
    __attribute__((noinline)) __aicore__ void ScorePtr(
        __ubuf__ float *xSrc, int pos, int width, int base, int num, int maskBytes) {
        const int plane = width * num;
        const int chunks = width >> 6;
        const int p0 = 64;                      // +256 B (256 mod 512)
        const int p1 = (p0 + plane + 127) & ~127; // 0 mod 512
        const int p2 = (p1 + plane + 127) & ~127; // 0 mod 512
        auto *bcast = BcastPtr();
        set_vector_mask(0, ~0ull);
        if (chunks <= num) {
            const uint8_t dstRep = static_cast<uint8_t>(chunks << 3);
            auto *x0 = xSrc + XOff(0) + pos;
            auto *x1 = xSrc + XOff(1) + pos;
            auto *x2 = xSrc + XOff(2) + pos;
            auto *b0 = bcast + (0 * GROUP + base) * 8;
            auto *b1 = bcast + (1 * GROUP + base) * 8;
            auto *b2 = bcast + (2 * GROUP + base) * 8;
            #pragma clang loop unroll(disable)
            for (int r = 0; r < chunks; ++r) {
                const int off = r * 64;
                vsub(diffPtr + p0 + off, x0 + off, b0, static_cast<uint8_t>(num), 1, 1, 0, dstRep, 0, 1);
                vsub(diffPtr + p1 + off, x1 + off, b1, static_cast<uint8_t>(num), 1, 1, 0, dstRep, 0, 1);
                vsub(diffPtr + p2 + off, x2 + off, b2, static_cast<uint8_t>(num), 1, 1, 0, dstRep, 0, 1);
            }
        } else {
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) {
                auto *dBase = diffPtr + (d == 0 ? p0 : d == 1 ? p1 : p2);
                auto *xBase = xSrc + XOff(d) + pos;
                auto *bBase = bcast + (d * GROUP + base) * 8;
                for (int row = 0; row < num; ++row)
                    vsub(dBase + row * width, xBase, bBase + row * 8, static_cast<uint8_t>(chunks), 1, 1, 0, 8, 8, 0);
            }
        }
        pipe_barrier(PIPE_V);
        const uint8_t repP = static_cast<uint8_t>(plane >> 6);
        if constexpr (IS_HALF) {
            vmul(diffPtr + p0, diffPtr + p0, diffPtr + p0, repP, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(diffPtr + p0, diffPtr + p1, diffPtr + p1, repP, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(diffPtr + p0, diffPtr + p2, diffPtr + p2, repP, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            vmul(diffPtr + p0, diffPtr + p0, diffPtr + p0, repP, 1, 1, 1, 8, 8, 8);
            vmul(diffPtr + p1, diffPtr + p1, diffPtr + p1, repP, 1, 1, 1, 8, 8, 8);
            vmul(diffPtr + p2, diffPtr + p2, diffPtr + p2, repP, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(diffPtr + p0, diffPtr + p0, diffPtr + p1, repP, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(diffPtr + p0, diffPtr + p0, diffPtr + p2, repP, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        auto *bits = MaskPtr();
        if ((width & 255) == 0) {
            vcmpvs_le(bits, diffPtr + p0, t.r2, repP, 1, 1, 8, 8);
        } else {
            #pragma clang loop unroll(disable)
            for (int row = 0; row < num; ++row)
                vcmpvs_le(bits + row * maskBytes, diffPtr + p0 + row * width, t.r2,
                          static_cast<uint8_t>(chunks), 1, 1, 8, 8);
        }
    }

    __attribute__((noinline, section(".radius_early_fallback"))) __aicore__ int UpdateActiveWide(
        uint64_t &nextMask) {
        auto *words = reinterpret_cast<__ubuf__ uint32_t *>(MaskPtr());
        auto *live = LivePtr();
        int remaining = 0, lastWord = -1;
        uint32_t curW = 0;
        for (uint64_t m = activeMask; m; m &= m - 1) {
            const int q = __builtin_ctzll(m);
            const int bit = q * pitch, word = bit >> 5, shift = bit & 31;
            if (word != lastWord) {
                curW = words[word];
                lastWord = word;
            }
            uint32_t gaps = curW >> shift;
            if (shift + k > 32) gaps |= words[word + 1] << (32 - shift);
            if (gaps) {
                const int n = __builtin_ctz(gaps);
                if (n < k) {
                    SetCount(q, n);
                    live[remaining++] = q * 4;
                    nextMask |= (1ull << q);
                }
            }
        }
        return remaining;
    }

    __attribute__((noinline)) __aicore__ void UpdateActive(bool allowShrink) {
        auto *maskB = MaskPtr();
        auto *hits = HitsPtr();
        set_vector_mask(0, ~0ull);
        vcmpvs_eq(maskB, hits, -1, static_cast<uint8_t>((rows * pitch + 63) >> 6), 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        auto *live = LivePtr();
        uint64_t nextMask = 0;
        int remaining = 0;
        if (pitch == 8) {
            auto *w64p = reinterpret_cast<__ubuf__ uint64_t *>(maskB);
            const uint64_t kBit = (1ull << (k - 1)) * 0x0101010101010101ull;
            const int nGrp = (rows + 7) >> 3;
            #pragma clang loop unroll(disable)
            for (int g = 0; g < nGrp; ++g) {
                const uint64_t w64 = w64p[g];
                uint64_t actB = w64 & kBit;
                if (!actB) continue;
                while (actB) {
                    const int bit = __builtin_ctzll(actB);
                    actB &= actB - 1;
                    const int q = (g << 3) + (bit >> 3);
                    if (q >= rows) break;
                    const uint32_t byte = static_cast<uint32_t>((w64 >> (bit & ~7)) & 0xffu);
                    SetCount(q, __builtin_ctz(byte));
                    live[remaining++] = q * 4;
                    nextMask |= (1ull << q);
                }
            }
        } else {
            remaining = UpdateActiveWide(nextMask);
        }
        const bool shrink = allowShrink && remaining && remaining != active;
        active = remaining;
        activeMask = nextMask;
        if (remaining) TriggerDeferredFetch();
        if (shrink) {
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            ShrinkBox();
        }
    }

    // Fresh Flush #1 4-quadrant (Y x Z) exact FP32 scorer!
    // On IS_HALF: xs stays half from PackHalf -> 128-lane quad filter & compact -> per-quad f16->f32 -> exact FP32 ScorePtr!
    __attribute__((noinline)) __aicore__ void FlushQuadrants(int size, bool final) {
        auto *xs = XsPtr();
        auto *xsU = reinterpret_cast<__ubuf__ uint32_t *>(xs);
        auto *subX = reinterpret_cast<__ubuf__ float *>(reinterpret_cast<__ubuf__ uint8_t *>(diffPtr) + SUBX_OFF);
        auto *subXU = reinterpret_cast<__ubuf__ uint32_t *>(subX);
        auto *subId = reinterpret_cast<__ubuf__ int32_t *>(subX + XOff(3));
        auto *scratch = reinterpret_cast<__ubuf__ int32_t *>(diffPtr + 128 + PAIRS);
        auto *hits = HitsPtr();
        auto *maskB = MaskPtr();
        auto *maskW = reinterpret_cast<__ubuf__ uint16_t *>(maskB);
        auto *subB = SubMaskPtr();
        auto *subW = reinterpret_cast<__ubuf__ uint16_t *>(subB);
        const int maskCap = t.ignore_same_index ? (MASK_BYTES / 2) : MASK_BYTES;
        const uint16_t rowBlk = static_cast<uint16_t>(pitch >> 3);
        const uint64_t pitchMask = (1ull << pitch) - 1ull;
        if constexpr (IS_HALF) {
            auto *xsH = reinterpret_cast<__ubuf__ half *>(xs);
            const uint8_t repAllH = static_cast<uint8_t>((size + 127) >> 7);
            set_vector_mask(~0ull, ~0ull);
            vcmpvs_le(maskB + 0 * SUB_MASK_STRIDE, xsH + 1 * STRIDE, hiMidH[0], repAllH, 1, 1, 8, 8);
            vcmpvs_ge(maskB + 1 * SUB_MASK_STRIDE, xsH + 1 * STRIDE, loMidH[0], repAllH, 1, 1, 8, 8);
            vcmpvs_le(maskB + 2 * SUB_MASK_STRIDE, xsH + 2 * STRIDE, hiMidH[1], repAllH, 1, 1, 8, 8);
            vcmpvs_ge(maskB + 3 * SUB_MASK_STRIDE, xsH + 2 * STRIDE, loMidH[1], repAllH, 1, 1, 8, 8);
        } else {
            const uint8_t repAll = static_cast<uint8_t>((size + 63) >> 6);
            set_vector_mask(0, ~0ull);
            vcmpvs_le(maskB + 0 * SUB_MASK_STRIDE, xs + XOff(1), hiMid[0], repAll, 1, 1, 8, 8);
            vcmpvs_ge(maskB + 1 * SUB_MASK_STRIDE, xs + XOff(1), loMid[0], repAll, 1, 1, 8, 8);
            vcmpvs_le(maskB + 2 * SUB_MASK_STRIDE, xs + XOff(2), hiMid[1], repAll, 1, 1, 8, 8);
            vcmpvs_ge(maskB + 3 * SUB_MASK_STRIDE, xs + XOff(2), loMid[1], repAll, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        set_vector_mask(~0ull, ~0ull);
        #pragma clang loop unroll(disable)
        for (int g = 0; g < 4; ++g) {
            const int yIdx = g & 1, zIdx = 2 + ((g >> 1) & 1);
            vand(subW + g * 128, maskW + yIdx * 128, maskW + zIdx * 128, 1, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        #pragma clang loop unroll(disable)
        for (int g = 0; g < 4; ++g) {
            const int qCnt = subLen[g];
            if (!qCnt) continue;
            const int qBase = subStart[g];
            auto *p32 = reinterpret_cast<__ubuf__ uint32_t *>(subB + g * SUB_MASK_STRIDE);
            set_mask_count();
            set_vector_mask(0, size);
            if constexpr (IS_HALF) {
                auto *xsU16 = reinterpret_cast<__ubuf__ uint16_t *>(xs);
                auto *subH = reinterpret_cast<__ubuf__ uint16_t *>(diffPtr);
                auto *p16 = reinterpret_cast<__ubuf__ uint16_t *>(p32);
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 3; ++d)
                    vreducev2(subH + d * STRIDE, xsU16 + d * STRIDE, p16, 1, 1, 0, 8, 0);
                vreducev2(subXU + XOff(3), xsU + XOff(3), p32, 1, 1, 0, 8, 0);
            } else {
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 4; ++d)
                    vreducev2(subXU + XOff(d), xsU + XOff(d), p32, 1, 1, 0, 8, 0);
            }
            set_mask_norm();
            pipe_barrier(PIPE_V);
            const int subN = get_rsvd_cnt();
            if (!subN) {
                set_vector_mask(0, pitchMask);
                vector_dup(hits + qBase * pitch, -1, static_cast<uint8_t>(qCnt), 1, 1,
                           static_cast<uint8_t>(rowBlk), 0);
                continue;
            }
            if constexpr (IS_HALF) {
                auto *subH = reinterpret_cast<__ubuf__ half *>(diffPtr);
                const uint8_t repS = static_cast<uint8_t>((subN + 63) >> 6);
                set_vector_mask(0, ~0ull);
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 3; ++d)
                    vconv_f162f32(subX + XOff(d), subH + d * STRIDE, repS, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
            }
            const int width = (subN + 63) & ~63;
            const int maskBytes = ((width >> 3) + 31) & ~31;
            const int batchCap = (qCnt * width <= PAIRS && qCnt * maskBytes <= maskCap)
                                     ? qCnt
                                     : Min(PAIRS / width, maskCap / maskBytes);
            const int packStride = ((subN > pitch ? subN : pitch) + 7) & ~7;
            for (int b = 0; b < qCnt;) {
                const int num = Min(qCnt - b, batchCap);
                ScorePtr(subX, 0, width, qBase + b, num, maskBytes);
                set_vector_mask(0, pitchMask);
                vector_dup(scratch, -1, static_cast<uint8_t>(num), 1, 1,
                           static_cast<uint8_t>(packStride >> 3), 0);
                pipe_barrier(PIPE_V);
                if (t.ignore_same_index) {
                    const uint64_t bm = (num == 64 ? ~0ull : ((1ull << num) - 1ull)) << (qBase + b);
                    ApplyIgnoreSamePtr(subId, width, bm, num, maskBytes);
                }
                set_mask_count();
                set_vector_mask(0, subN);
                auto *ids = reinterpret_cast<__ubuf__ uint32_t *>(subId);
                auto *m32 = reinterpret_cast<__ubuf__ uint32_t *>(maskB);
                const int mStep = maskBytes >> 2;
                for (int i = 0; i < num; ++i)
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(scratch + i * packStride),
                              ids, m32 + i * mStep, 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);
                copy_ubuf_to_ubuf(hits + (qBase + b) * pitch, scratch, 0, static_cast<uint16_t>(num),
                                  rowBlk, static_cast<uint16_t>((packStride - pitch) >> 3), 0);
                b += num;
                if (b < qCnt) pipe_barrier(PIPE_V);
            }
        }
        pipe_barrier(PIPE_V);
        if (!final) UpdateActive(true);
    }

    // Vector-compacted sparse tail flush: eliminates serial UB-load bitmask scan & ids indirection.
    __attribute__((noinline)) __aicore__ void FlushSparse(int size, bool final) {
        auto *xs = XsPtr();
        auto *ids = reinterpret_cast<__ubuf__ int32_t *>(xs + XOff(3));
        auto *hits = HitsPtr();
        auto *live = LivePtr();
        auto *scratch = reinterpret_cast<__ubuf__ int32_t *>(diffPtr + 128 + PAIRS);
        const uint64_t pitchMask = (1ull << pitch) - 1ull;
        const int limit = Min(768, (PAIRS / active) & ~63);
        #pragma clang loop unroll(disable)
        for (int pos = 0; pos < size && active; pos += limit) {
            const int len = Min(limit, size - pos);
            const int width = (len + 63) & ~63;
            const int maskBytes = ((width >> 3) + 31) & ~31;
            const int packStride = ((len > pitch ? len : pitch) + 7) & ~7;
            ScorePtr(xs, pos, width, 0, active, maskBytes);
            set_vector_mask(0, pitchMask);
            vector_dup(scratch, -1, static_cast<uint8_t>(active), 1, 1,
                       static_cast<uint8_t>(packStride >> 3), 0);
            pipe_barrier(PIPE_V);
            if (t.ignore_same_index) ApplyIgnoreSamePtr(ids + pos, width, activeMask, active, maskBytes);
            set_mask_count();
            set_vector_mask(0, len);
            auto *idU = reinterpret_cast<__ubuf__ uint32_t *>(ids + pos);
            auto *m32 = reinterpret_cast<__ubuf__ uint32_t *>(MaskPtr());
            const int mStep = maskBytes >> 2;
            #pragma clang loop unroll(disable)
            for (int row = 0; row < active; ++row)
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(scratch + row * packStride),
                          idU, m32 + row * mStep, 1, 1, 0, 8, 0);
            set_mask_norm();
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            uint64_t nextMask = 0;
            int remaining = 0;
            int row = 0;
            #pragma clang loop unroll(disable)
            for (uint64_t m = activeMask; m; m &= m - 1, ++row) {
                const int q = __builtin_ctzll(m);
                int c = GetCount(q);
                const int locBase = q * pitch;
                auto *src = scratch + row * packStride;
                if (pitch == 8) {
                    auto *src64 = reinterpret_cast<__ubuf__ uint64_t *>(src);
                    #pragma clang loop unroll(disable)
                    for (int o = 0; o < 4 && c < k; o += 2) {
                        const uint64_t p01 = src64[o], p23 = src64[o + 1];
                        const int j0 = static_cast<int32_t>(p01), j1 = static_cast<int32_t>(p01 >> 32);
                        if (j0 < 0) break;
                        hits[locBase + c++] = j0;
                        if (j1 < 0 || c >= k) break;
                        hits[locBase + c++] = j1;
                        const int j2 = static_cast<int32_t>(p23), j3 = static_cast<int32_t>(p23 >> 32);
                        if (j2 < 0 || c >= k) break;
                        hits[locBase + c++] = j2;
                        if (j3 < 0 || c >= k) break;
                        hits[locBase + c++] = j3;
                    }
                } else {
                    for (int tIdx = 0; c < k; ++tIdx) {
                        const int j = src[tIdx];
                        if (j < 0) break;
                        hits[locBase + c++] = j;
                    }
                }
                if (c < k) {
                    SetCount(q, c);
                    live[remaining++] = q * 4;
                    nextMask |= (1ull << q);
                }
            }
            const bool shrink = (!final || pos + len < size) && remaining && remaining != active;
            active = remaining;
            activeMask = nextMask;
            if (remaining && pos + len >= size) TriggerDeferredFetch();
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            if (shrink) ShrinkBox();
        }
    }

    __attribute__((noinline, section(".radius_early_fallback"))) __aicore__ void FlushImpl(
        int size, bool final, bool fresh, int pairsCap, int limit) {
        auto *xs = XsPtr();
        auto *index = reinterpret_cast<__ubuf__ int32_t *>(xs + XOff(3));
        auto *scratch = reinterpret_cast<__ubuf__ int32_t *>(diffPtr + 128 + pairsCap);
        auto *offsets = reinterpret_cast<__ubuf__ uint32_t *>(diffPtr + 3 * pairsCap + 384);
        auto *hits = HitsPtr();
        auto *maskB = MaskPtr();
        const int maskCap = t.ignore_same_index ? (MASK_BYTES / 2) : MASK_BYTES;
        const uint16_t rowBlk = static_cast<uint16_t>(pitch >> 3);
        const uint64_t pitchMask = (1ull << pitch) - 1ull;
        bool offLoaded = false;
        for (int pos = 0; pos < size && active; pos += limit) {
            if (!fresh && !offLoaded) {
                copy_gm_to_ubuf(offsets,
                                reinterpret_cast<__gm__ uint32_t *>(tilingGm) + offsetof(RadiusEarlyTilingData, merge) / 4,
                                0, 1, static_cast<uint16_t>((k * pitch) >> 3), 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                offLoaded = true;
            }
            const int len = Min(size - pos, limit), width = (len + 63) & ~63;
            const int maskBytes = ((width >> 3) + 31) & ~31;
            const int packStride = width + 32;
            const int batchCap = Min(pairsCap / packStride, maskCap / maskBytes);
            uint64_t curMask = activeMask;
            for (int base = 0; base < active;) {
                const int num = Min(active - base, batchCap);
                ScorePtr(xs, pos, width, base, num, maskBytes);
                set_vector_mask(0, pitchMask);
                vector_dup(scratch + 32, -1, static_cast<uint8_t>(num), 1, 1,
                           static_cast<uint8_t>(packStride >> 3), 0);
                if (!fresh) {
                    uint64_t m = curMask;
                    for (int i = 0; i < num; ++i, m &= m - 1) {
                        const int q = __builtin_ctzll(m);
                        if (GetCount(q))
                            copy_ubuf_to_ubuf(scratch + i * packStride, hits + q * pitch, 0, 1, rowBlk, 0, 0);
                    }
                }
                pipe_barrier(PIPE_V);
                if (t.ignore_same_index) ApplyIgnoreSamePtr(index + pos, width, curMask, num, maskBytes);
                set_mask_count();
                set_vector_mask(0, len);
                auto *ids = reinterpret_cast<__ubuf__ uint32_t *>(index + pos);
                auto *m32 = reinterpret_cast<__ubuf__ uint32_t *>(maskB);
                const int mStep = maskBytes >> 2;
                for (int i = 0; i < num; ++i) {
                    auto *dest = reinterpret_cast<__ubuf__ uint32_t *>(scratch + i * packStride + 32);
                    vreducev2(dest, ids, m32 + i * mStep, 1, 1, 0, 8, 0);
                }
                set_mask_norm();
                pipe_barrier(PIPE_V);
                if (fresh) {
                    copy_ubuf_to_ubuf(hits + base * pitch, scratch + 32, 0, static_cast<uint16_t>(num),
                                      rowBlk, static_cast<uint16_t>((packStride - pitch) >> 3), 0);
                    for (int i = 0; i < num; ++i) curMask &= curMask - 1;
                } else {
                    set_vector_mask(0, pitchMask);
                    for (int i = 0; i < num; ++i, curMask &= curMask - 1) {
                        const int q = __builtin_ctzll(curMask);
                        const int old = GetCount(q);
                        auto *pack = scratch + i * packStride;
                        if (old) {
                            vgather(reinterpret_cast<__ubuf__ uint32_t *>(hits + q * pitch),
                                    offsets + old * pitch,
                                    static_cast<uint32_t>(reinterpret_cast<uintptr_t>(pack)), 8, 1);
                        } else {
                            copy_ubuf_to_ubuf(hits + q * pitch, pack + 32, 0, 1, rowBlk, 0, 0);
                        }
                    }
                }
                pipe_barrier(PIPE_V);
                base += num;
            }
            if (final && pos + len == size) return;
            fresh = false;
            UpdateActive(pos + len < size || !final);
        }
    }

    __attribute__((noinline, section(".radius_early_fallback"))) __aicore__ void Store2DPad(
        __ubuf__ int64_t *qOut) {
        const uint32_t rowBytes = static_cast<uint32_t>(k * 8);
        const DataCopyExtParams cp{
            2, rowBytes, static_cast<uint32_t>((OUT_ROW_BYTES >> 5) - ((rowBytes + 31u) >> 5)),
            static_cast<uint32_t>((t.m - 1) * rowBytes), 0};
        GlobalTensor<int64_t> outT;
        outT.SetGlobalBuffer(outGm);
        auto qT = TensorAt<int64_t>(16384u, OUT_ROW_BYTES * 2 / sizeof(int64_t));
        auto *qi = QiPtr() + first;
        for (int q = 0; q < rows; ++q) DataCopyPad(outT[qi[q] * k], qT[q * pitch], cp);
    }

    __aicore__ inline void Write() {
        auto *q32 = UB<int32_t>(0);
        auto *sign = UB<int32_t>(8192);
        auto *qOut = UB<int64_t>(16384);
        auto *jOut = UB<int64_t>(16384 + OUT_ROW_BYTES);
        auto *hits = HitsPtr();
        auto *qi = QiPtr() + first;
        const int blocks = pitch >> 3;
        const uint8_t brcRep = static_cast<uint8_t>((rows + 7) >> 3);
        const uint8_t rep32 = static_cast<uint8_t>((rows * pitch + 63) >> 6);
        const uint8_t rep64 = static_cast<uint8_t>((rows * pitch + 31) >> 5);
        set_vector_mask(~0ull, ~0ull);
        for (int b = 0; b < blocks; ++b)
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(q32 + b * 8),
                  reinterpret_cast<__ubuf__ uint32_t *>(qi), blocks, blocks * 8, brcRep);
        set_vector_mask(0, ~0ull);
        vmins(sign, hits, 0, rep32, 1, 1, 8, 8);
        set_vector_mask(0, 0xffffffffull);
        vconv_s322s64(jOut, hits, rep64, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        set_vector_mask(~0ull, ~0ull);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(q32), reinterpret_cast<__ubuf__ uint16_t *>(q32),
            reinterpret_cast<__ubuf__ uint16_t *>(sign), rep32, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0, 0xffffffffull);
        vconv_s322s64(qOut, q32, rep64, 1, 1, 8, 4);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        if ((k & 3) == 0 && (t.m - 1) * (k >> 2) <= 65535) {
            const uint16_t rowBlk = static_cast<uint16_t>(k >> 2);
            const uint16_t srcGap = static_cast<uint16_t>((OUT_ROW_BYTES >> 5) - rowBlk);
            const uint16_t gmGap = static_cast<uint16_t>((t.m - 1) * rowBlk);
            auto *qi64 = reinterpret_cast<__ubuf__ uint64_t *>(qi);
            int q = 0;
            #pragma clang loop unroll(disable)
            for (; q + 4 <= rows; q += 4) {
                const uint64_t g01 = qi64[q >> 1], g23 = qi64[(q >> 1) + 1];
                const int g0 = static_cast<int32_t>(g01), g1 = static_cast<int32_t>(g01 >> 32);
                const int g2 = static_cast<int32_t>(g23), g3 = static_cast<int32_t>(g23 >> 32);
                copy_ubuf_to_gm(outGm + static_cast<int64_t>(g0) * k, qOut + (q + 0) * pitch, 0, 2, rowBlk, srcGap, gmGap);
                copy_ubuf_to_gm(outGm + static_cast<int64_t>(g1) * k, qOut + (q + 1) * pitch, 0, 2, rowBlk, srcGap, gmGap);
                copy_ubuf_to_gm(outGm + static_cast<int64_t>(g2) * k, qOut + (q + 2) * pitch, 0, 2, rowBlk, srcGap, gmGap);
                copy_ubuf_to_gm(outGm + static_cast<int64_t>(g3) * k, qOut + (q + 3) * pitch, 0, 2, rowBlk, srcGap, gmGap);
            }
            for (; q < rows; ++q)
                copy_ubuf_to_gm(outGm + static_cast<int64_t>(qi[q]) * k, qOut + q * pitch, 0, 2, rowBlk, srcGap, gmGap);
        } else {
            Store2DPad(qOut);
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }

    __attribute__((noinline)) __aicore__ void Group() {
        active = rows;
        activeMask = rows == 64 ? ~0ull : ((1ull << rows) - 1ull);
        bool fresh = true;
        if (xe > xb) {
            const int bank = first == 0 ? 1 : 0;
            if (first) Fetch(xGm, xb, Min(TILE_X, xe - xb), bank);
            diffPtr = UB<float>(WORK_OFFSET);
            SetupGroupBox();
            int retained = 0, tiles = 0, slot = bank;
            for (int pos = xb; pos < xe; pos += TILE_X, slot ^= 1) {
                const int n = Min(TILE_X, xe - pos), next = pos + n;
                const int pLim = fresh ? FIRST_PERIOD
                                       : (IS_HALF ? (active == 1 ? 1 : (active <= 3 ? 2 : 1))
                                                  : (active <= 3 ? 2 : 3));
                nextFetchPos = next;
                nextFetchSlot = slot ^ 1;
                prefetchedNext = false;
                if (next < xe && (IS_HALF || tiles + 1 < pLim)) {
                    Fetch(xGm, next, Min(TILE_X, xe - next), slot ^ 1);
                    prefetchedNext = true;
                }
                const bool useSparsePack = IS_HALF && !fresh && narrowAxis >= 0 && retained <= SAFE_XS - 64;
                const bool storeHalf = IS_HALF && fresh && subReady;
                const int packed = useSparsePack ? PackSparse1D(n, retained, slot, pos, narrowAxis)
                                                 : PackHalf(n, retained, slot, pos, storeHalf);
                if (packed < 0) {
                    if (useSparsePack) HandleSparseFallback(n, retained, slot, pos, fresh, next == xe);
                    else FlushOverflow(n, retained, slot, pos, -packed - 1, fresh, next == xe);
                    retained = tiles = 0;
                    ReleaseBank(slot);
                    if (!active) {
                        if (prefetchedNext) wait_flag(PIPE_MTE2, PIPE_V, (slot ^ 1) ? EVENT_ID2 : EVENT_ID1);
                        break;
                    }
                    TriggerDeferredFetch();
                    continue;
                }
                const int valid = retained + packed;
                const bool sparseMode = !fresh && active <= SPARSE_LIMIT;
                const bool doFlush = (++tiles >= pLim || valid >= FLUSH_CAP || next == xe);
                if (doFlush) {
                    diffPtr = UB<float>(slot ? WORK_OFFSET : 0u);
                    if (valid) {
                        pipe_barrier(PIPE_V);
                        if (sparseMode) FlushSparse(valid, next == xe);
                        else if (fresh && subReady) FlushQuadrants(valid, next == xe);
                        else FlushImpl(valid, next == xe, fresh, PAIRS, 512);
                        fresh = false;
                    }
                    retained = tiles = 0;
                    ReleaseBank(slot);
                    if (!active) {
                        if (prefetchedNext) wait_flag(PIPE_MTE2, PIPE_V, (slot ^ 1) ? EVENT_ID2 : EVENT_ID1);
                        break;
                    }
                    TriggerDeferredFetch();
                } else {
                    if (storeHalf) {
                        retained = (valid + 15) & ~15;
                        if (valid != retained) {
                            pipe_barrier(PIPE_V);
                            set_vector_mask(0, static_cast<uint64_t>((0xffffu << (valid & 15)) & 0xffffu));
                            vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(XsPtr()) + (valid & ~15),
                                       static_cast<uint16_t>(0x7E00u), 1, 1, 1, 8, 0);
                        }
                    } else {
                        retained = (valid + 7) & ~7;
                        if (valid != retained) {
                            pipe_barrier(PIPE_V);
                            set_vector_mask(0, static_cast<uint64_t>((0xffu << (valid & 7)) & 0xffu));
                            vector_dup(XsPtr() + (valid & ~7), __builtin_nanf(""), 1, 1, 1, 8, 0);
                        }
                    }
                    ReleaseBank(slot);
                    TriggerDeferredFetch();
                }
            }
            DrainBanks();
        } else {
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        }
        if (fresh) {
            set_vector_mask(0, ~0ull);
            vector_dup(HitsPtr(), -1, static_cast<uint8_t>((rows * pitch + 63) >> 6), 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
        }
        Write();
    }

    __aicore__ inline int End(bool isX, int i) {
        const int total = isX ? t.n : t.m;
        if (!i) return 0;
        if (i >= (isX ? t.rx : t.ry) - 1) return total;
        const int64_t v = PtrBuf()[(isX ? 0 : 20) + i];
        return v < 0 ? 0 : v > total ? total : static_cast<int>(v);
    }

    __attribute__((noinline, section(".radius_early_fallback"))) __aicore__ void LoadPtrs(
        GM_ADDR pxx, GM_ADDR pyy) {
        GlobalTensor<int64_t> px, py;
        px.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(pxx));
        py.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(pyy));
        auto p = TensorAt<int64_t>(offsetof(Buffers, ptr), 40);
        DataCopyPad(p, px, {1, static_cast<uint32_t>(t.rx * sizeof(int64_t)), 0, 0, 0},
                    DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
        DataCopyPad(p[20], py, {1, static_cast<uint32_t>(t.ry * sizeof(int64_t)), 0, 0, 0},
                    DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
    }

    __attribute__((noinline, section(".radius_early_fallback"))) __aicore__ int ContiguousQueries(int begin, int n) {
        const int start = n * core / BRICKS;
        const int matched = n * (core + 1) / BRICKS - start;
        if (!matched) return 0;
        auto *soa = SoaPtr();
        auto *ys = YsPtr();
        auto *lane = LanePtr();
        auto *idx = reinterpret_cast<__ubuf__ int32_t *>(XsPtr());
        set_vector_mask(0, ~0ull);
        const uint8_t rep = static_cast<uint8_t>((matched + 63) >> 6);
        vadds(idx, lane, start, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(idx, idx, 4, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        const int full = matched >> 6, rem = matched & 63;
        for (int d = 0; d < 3; ++d) {
            const uint32_t base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(soa + d * TILE_Y));
            if (full) {
                set_vector_mask(0, ~0ull);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(ys + d * YS_CAP),
                        reinterpret_cast<__ubuf__ uint32_t *>(idx), base, 8, static_cast<uint8_t>(full));
            }
            if (rem) {
                set_vector_mask(0, (1ull << rem) - 1ull);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(ys + d * YS_CAP + full * 64),
                        reinterpret_cast<__ubuf__ uint32_t *>(idx + full * 64), base, 8, 1);
            }
        }
        set_vector_mask(0, ~0ull);
        vadds(QiPtr(), lane, begin + start, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        return matched;
    }

public:
    __attribute__((noinline, aligned(16384))) __aicore__ void Run(
        GM_ADDR xx, GM_ADDR yy, GM_ADDR pxx, GM_ADDR pyy, GM_ADDR oo, const RadiusTilingData &data, GM_ADDR tiling) {
        ICachePreLoad(8);
        set_mask_norm();
        t = data;
        tilingGm = tiling;
        core = GetBlockIdx();
        k = t.max_num_neighbors;
        pitch = (k + 7) & ~7;
        bankBusy[0] = bankBusy[1] = false;
        xGm = reinterpret_cast<__gm__ T *>(xx);
        yGm = reinterpret_cast<__gm__ T *>(yy);
        outGm = reinterpret_cast<__gm__ int64_t *>(oo);
        // Issue MTE2 data fetches immediately (zero MTE2 tiling reads); seed rgb & lane in UB in parallel!
        const bool singleBatch = (t.rx == 2 && t.ry == 2);
        if (singleBatch) {
            if (t.m > 0) Fetch(yGm, 0, t.m, 0);
            if (t.n > 0) Fetch(xGm, 0, Min(TILE_X, t.n), 1);
        } else {
            LoadPtrs(pxx, pyy);
        }
        auto *rgb = RgbPtr();
        auto *rgb64 = reinterpret_cast<__ubuf__ uint64_t *>(rgb);
        #pragma clang loop unroll(disable)
        for (int i = 0; i < 12; i += 3) {
            rgb64[i + 0] = 0x9249249249249249ull;
            rgb64[i + 1] = 0x4924924924924924ull;
            rgb64[i + 2] = 0x2492492492492492ull;
        }
        auto *lane = LanePtr();
        auto *l64 = reinterpret_cast<__ubuf__ uint64_t *>(lane);
        #pragma clang loop unroll(disable)
        for (int i = 0; i < 16; ++i)
            l64[i] = static_cast<uint64_t>(2 * i) | (static_cast<uint64_t>(2 * i + 1) << 32);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        copy_ubuf_to_ubuf(rgb + 24, rgb, 0, 1, 3, 0, 0);
        set_vector_mask(0, 0xFFFFFFFFull);
        vadds(lane + 32, lane, 32, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        copy_ubuf_to_ubuf(rgb + 48, rgb, 0, 1, 6, 0, 0);
        set_vector_mask(0, ~0ull);
        vadds(lane + 64, lane, 64, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        copy_ubuf_to_ubuf(rgb + 96, rgb, 0, 1, 12, 0, 0);
        vadds(lane + 128, lane, 128, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        copy_ubuf_to_ubuf(rgb + 192, rgb, 0, 1, IS_HALF ? 24 : 20, 0, 0);
        vadds(lane + 256, lane, 256, 4, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if constexpr (IS_HALF) copy_ubuf_to_ubuf(rgb + 384, rgb, 0, 1, 14, 0, 0);
        for (int i = 512; i < TILE_Y; i *= 2) {
            vadds(lane + i, lane, i, static_cast<uint8_t>(i >> 6), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        if constexpr (TILE_X <= 4096) {
            vadds(lane + TILE_Y, lane, TILE_Y, static_cast<uint8_t>((TILE_X - TILE_Y) >> 6), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            vadds(lane + TILE_Y, lane, TILE_Y, static_cast<uint8_t>(TILE_Y >> 6), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(lane + 2 * TILE_Y, lane, 2 * TILE_Y, static_cast<uint8_t>((TILE_X - 2 * TILE_Y) >> 6), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        if (!singleBatch) {
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        }
        for (int b = 0; b < t.ry - 1; ++b) {
            xb = End(true, b);
            xe = End(true, b + 1);
            const int begin = End(false, b), n = End(false, b + 1) - begin;
            if (n <= 0) continue;
            if (!singleBatch) {
                Fetch(yGm, begin, n, 0);
                if (xe > xb) Fetch(xGm, xb, Min(TILE_X, xe - xb), 1);
            }
            DecodeY(n);
            int matched = Partition(begin, n, core);
            if (matched < 0) {
                hasBrickMid = false;
                matched = ContiguousQueries(begin, n);
            }
            if (!matched && xe > xb) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            if (matched > YS_CAP) {
                RunOversizedBatch(begin, n, matched);
            } else {
                ReleaseBank(0);
                for (first = 0; first < matched; first += GROUP) {
                    rows = Min(GROUP, matched - first);
                    Group();
                }
            }
            DrainBanks();
        }
    }
};
