#pragma once

#include "kernel_operator.h"
#include "radius_tiling.h"
#include "radius_batch_ptr.h"

using namespace AscendC;

// The generic scorer does not use the vector ordinal table. Its 10.5 KiB
// can preload both pointer arrays without consuming any additional UB.
constexpr int RADIUS_SMALL_PTR_CACHE = 512;

template <typename T, uint32_t D, bool Fast>
class KernelSmall {
    static constexpr uint32_t N = 1024, Q = RADIUS_SMALL_QUERIES;
    static constexpr uint32_t PLANE = Fast && D == 3 ? RADIUS_SMALL_D3_PLANE : RADIUS_SMALL_PLANE;
    static constexpr uint32_t SLOTS = Q * 64;
    static constexpr uint32_t PTR_STRIDE = 20;
    // During input setup scratch holds staged coordinates and the generic D3 mask.
    // During distance evaluation each of its D planes holds count * width floats.
    struct Buffers {
        float scratch[D * PLANE];
        float coords[D * N];
        T yRaw[Q * D];
        float yCast[Q * D];
        float yBlocks[Q * D * 8];
        int64_t ptrs[2 * PTR_STRIDE];
        uint64_t masks[Q * N / 64];
        int64_t output[2 * SLOTS];
        uint32_t rgb[RADIUS_RGB_WORDS];
        uint16_t ordinals[PLANE];
    };
    static_assert(sizeof(Buffers) <= 191 * 1024, "Small radius buffers must fit in UB");
    static constexpr uint32_t X_FLOAT = D * N * sizeof(float);
    static constexpr uint32_t X_RAW = sizeof(T) == 2 ? 2 * X_FLOAT : X_FLOAT;

    template <typename U>
    __aicore__ inline LocalTensor<U> Buffer(uint32_t offset) {
        return LocalTensor<U>(TPosition::VECCALC, offset, (sizeof(Buffers) - offset) / sizeof(U));
    }
    GlobalTensor<T> xGM, yGM;
    GlobalTensor<int32_t> outGM;
    uint32_t width, k, rowStride, xBegin, xEnd, yEnd, batch;
    uint32_t n, m, rx, ry, ignoreSame;

    template <typename U>
    __aicore__ inline void Load(const LocalTensor<U> &dst, const GlobalTensor<U> &src, uint32_t count) {
        const uint32_t bytes = count * sizeof(U);
        if ((bytes & 31u) == 0) {
            DataCopy(dst, src, count);
        } else {
            DataCopyPad(dst, src, DataCopyExtParams{1, bytes, 0, 0, 0},
                        DataCopyPadExtParams<U>{false, 0, 0, 0});
        }
    }

    __aicore__ inline void LoadPtr(GM_ADDR addr, uint32_t size, uint32_t offset) {
        if (size == 2) return;
        GlobalTensor<int32_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(addr));
        DataCopyPad(Buffer<int32_t>(offsetof(Buffers, ptrs))[offset * 2], gm,
                    DataCopyExtParams{1, size * 8u, 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    }

    __aicore__ inline uint32_t Clip(int64_t value, uint32_t limit) {
        return value < 0 ? 0 : value > limit ? limit : static_cast<uint32_t>(value);
    }

    __aicore__ inline uint32_t Boundary(uint32_t offset, uint32_t i, uint32_t size, uint32_t limit) {
        if (i >= size - 1) return limit;
        const int64_t value = Buffer<int64_t>(offsetof(Buffers, ptrs)).GetValue(offset + i);
        return value < 0 ? 0 : value > limit ? limit : static_cast<uint32_t>(value);
    }

    __aicore__ inline void StoreRgbPairs(uint32_t beginPair, uint32_t endPair) {
        auto rgb = Buffer<uint64_t>(offsetof(Buffers, rgb));
        for (uint32_t i = beginPair; i < endPair; i += 3) {
            rgb.SetValue(i,     0x9249249249249249ULL);
            rgb.SetValue(i + 1, 0x4924924924924924ULL);
            rgb.SetValue(i + 2, 0x2492492492492492ULL);
        }
    }

    __aicore__ inline void StoreInt32Ramp32(const LocalTensor<int32_t> &lanes) {
        auto pairs = lanes.template ReinterpretCast<uint64_t>();
        #pragma unroll
        for (uint32_t i = 0; i < 16; ++i) {
            const uint64_t lo = static_cast<uint64_t>(2 * i);
            const uint64_t hi = static_cast<uint64_t>(2 * i + 1);
            pairs.SetValue(i, lo | (hi << 32));
        }
    }

    __aicore__ inline void PreparePattern() {
        auto pairs = Buffer<uint64_t>(offsetof(Buffers, scratch));
        for (uint32_t i = 0; i < 3 * (width / 64) + 8; i += 3) {
            pairs.SetValue(i,     0x9249249249249249ULL);
            pairs.SetValue(i + 1, 0x4924924924924924ULL);
            pairs.SetValue(i + 2, 0x2492492492492492ULL);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
    }

    // The short tile has five vector repeats. Build its masks while
    // MTE2 fetches input. The first 256 ordinal IDs seed the remaining 64.
    __aicore__ inline void PrepareShortLookup() {
        auto rgb = Buffer<uint64_t>(offsetof(Buffers, rgb));
        for (uint32_t i = 0; i < 24; i += 3) {
            rgb.SetValue(i, 0x9249249249249249ULL);
            rgb.SetValue(i + 1, 0x4924924924924924ULL);
            rgb.SetValue(i + 2, 0x2492492492492492ULL);
        }
        auto lanes = Buffer<int32_t>(offsetof(Buffers, ordinals));
        auto pairs = lanes.template ReinterpretCast<uint64_t>();
        pairs.SetValue(0, 0x0000000100000000ULL);
        pairs.SetValue(1, 0x0000000300000002ULL);
        pairs.SetValue(2, 0x0000000500000004ULL);
        pairs.SetValue(3, 0x0000000700000006ULL);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        for (uint32_t span = 8; span < RADIUS_SMALL_LANES; span *= 2) {
            Adds(lanes[span], lanes, static_cast<int32_t>(span), span);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void PrepareX(uint32_t countX) {
        auto src = Buffer<float>(X_FLOAT);
        auto soa = Buffer<float>(offsetof(Buffers, coords));
        if constexpr (Fast) {
            auto *in = reinterpret_cast<__ubuf__ uint32_t *>(src.GetPhyAddr());
            auto *out = reinterpret_cast<__ubuf__ uint32_t *>(soa.GetPhyAddr());
            SetMaskCount();
            set_vector_mask(0, D * countX);
            if constexpr (D == 2) {
                vreducev2(out, in, in, 1, 1, 1, 8, 0);
                vreducev2(out + width, in, in, 1, 1, 2, 8, 0);
            } else {
                auto *rgb = reinterpret_cast<__ubuf__ uint32_t *>(Buffer<uint32_t>(offsetof(Buffers, rgb)).GetPhyAddr());
                vreducev2(out, in, rgb, 1, 1, 0, 8, 0);
                vreducev2(out + width, in, rgb + 16, 1, 1, 0, 8, 0);
                vreducev2(out + 2 * width, in, rgb + 8, 1, 1, 0, 8, 0);
            }
            SetMaskNorm();
        } else if constexpr (D == 2) {
            uint64_t kept;
            GatherMask(soa, src, 1, true, countX * 2, {1, 1, 8, 0}, kept);
            GatherMask(soa[width], src, 2, true, countX * 2, {1, 1, 8, 0}, kept);
        } else {
            auto words = Buffer<uint32_t>(offsetof(Buffers, scratch));
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            uint64_t kept;
            GatherMask(soa,            src, words,     true, 3 * countX, {1, 1, 8, 0}, kept);
            GatherMask(soa[width],     src, words[16], true, 3 * countX, {1, 1, 8, 0}, kept);
            GatherMask(soa[2 * width], src, words[8],  true, 3 * countX, {1, 1, 8, 0}, kept);
        }
        PipeBarrier<PIPE_V>();
    }

    template <bool PackedMask = false>
    __aicore__ inline void Distance(uint32_t first, uint32_t count, float r2) {
        auto diff = Buffer<float>(offsetof(Buffers, scratch));
        auto soa = Buffer<float>(offsetof(Buffers, coords));
        const uint32_t plane = count * width;
        auto yBlocks = Buffer<float>(offsetof(Buffers, yBlocks))[first * D * 8];
        for (uint32_t col = 0; col < width; col += 64) {
            for (uint32_t dim = 0; dim < D; ++dim) {
                Sub<float, false>(diff[dim * plane + col], soa[dim * width + col], yBlocks[dim * 8],
                                  64, count, {1, 1, 0, static_cast<uint8_t>(width / 8), 0, D});
            }
        }
        PipeBarrier<PIPE_V>();
        if constexpr (Fast && D == 3) {
            if ((3 * plane) <= 255 * 64) {
                Mul<float, false>(diff, diff, diff, 64, (3 * plane) >> 6, {1, 1, 1, 8, 8, 8});
            } else {
                Mul<float, false>(diff, diff, diff, 64, (2 * plane) >> 6, {1, 1, 1, 8, 8, 8});
                auto z = diff[2 * plane];
                Mul<float, false>(z, z, z, 64, plane >> 6, {1, 1, 1, 8, 8, 8});
            }
        } else {
            Mul<float, false>(diff, diff, diff, 64, (D * plane) >> 6, {1, 1, 1, 8, 8, 8});
        }
        PipeBarrier<PIPE_V>();
        Add<float, false>(diff, diff, diff[plane], 64, plane >> 6, {1, 1, 1, 8, 8, 8});
        if constexpr (D == 3) {
            PipeBarrier<PIPE_V>();
            Add<float, false>(diff, diff, diff[2 * plane], 64, plane >> 6, {1, 1, 1, 8, 8, 8});
        }
        PipeBarrier<PIPE_V>();
        if constexpr (Fast && D == 3 && !PackedMask) {
            auto maskBytes = Buffer<uint8_t>(offsetof(Buffers, masks));
            const uint32_t maskRowBytes = ((width >> 3) + 31u) & ~31u;
            for (uint32_t q = 0; q < count; ++q) {
                CompareScalar<float, uint8_t, false>(maskBytes[(first + q) * maskRowBytes], diff[q * width],
                                                     r2, CMPMODE::LE, 64, width >> 6, {});
            }
        } else {
            CompareScalar<float, uint8_t, false>(Buffer<uint8_t>(offsetof(Buffers, masks))[first * (width / 8)],
                                                diff, r2, CMPMODE::LE, 64, plane >> 6, {});
            if constexpr (!Fast) PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void Consume(uint32_t q, uint32_t row, uint32_t maskOffset) {
        while (q >= yEnd) {
            yEnd = Boundary(PTR_STRIDE, batch + 1, ry, m);
            xBegin = xEnd;
            xEnd = Boundary(0, batch + 1, rx, n);
            ++batch;
        }
        ConsumeRange(q, row, maskOffset);
    }

    __attribute__((noinline, section(".radius_tail_code"))) __aicore__ void ConsumeRange(uint32_t q, uint32_t row, uint32_t maskOffset) {
        auto mask = Buffer<uint64_t>(offsetof(Buffers, masks));
        auto outQ = Buffer<int64_t>(offsetof(Buffers, output));
        auto outJ = outQ[rowStride];
        uint32_t found = 0;
        const uint32_t firstWord = xBegin >> 6;
        for (uint32_t w = firstWord; (w << 6) < xEnd; ++w) {
            uint64_t bits = mask.GetValue(maskOffset + w);
            if (w == firstWord) bits &= ~0ULL << (xBegin & 63);
            if (ignoreSame && w == (q >> 6)) bits &= ~(1ULL << (q & 63));
            if (!bits) continue;
            if (k == 1) {
                const uint32_t j = (w << 6) + static_cast<uint32_t>(GetSFFValue<1>(bits));
                if (j < xEnd) {
                    outQ.SetValue(row, q);
                    outJ.SetValue(row, j);
                }
                return;
            }
            do {
                const uint32_t j = (w << 6) + static_cast<uint32_t>(GetSFFValue<1>(bits));
                if (j >= xEnd) return;
                outQ.SetValue(row + found, q);
                outJ.SetValue(row + found, j);
                if (++found == k) return;
                bits &= bits - 1;
            } while (bits);
        }
    }

    // Fast 1-word (width == 64) scalar bitmask extraction for tiny single-batch 3D tiles.
    __aicore__ inline void ExtractWidth64Hits(uint32_t begin, uint32_t count) {
        auto mask = Buffer<uint64_t>(offsetof(Buffers, masks));
        auto qOut = Buffer<int64_t>(offsetof(Buffers, output));
        auto jOut = qOut[rowStride];
        const uint64_t tailMask = ~0ULL >> ((0u - n) & 63u);
        for (uint32_t q = 0; q < count; ++q) {
            uint64_t b = mask.GetValue(q) & tailMask;
            if (!b) continue;
            const int64_t qv = static_cast<int64_t>(begin + q);
            uint32_t pos = q * k;
            const uint32_t end = pos + k;
            do {
                qOut.SetValue(pos, qv);
                jOut.SetValue(pos, GetSFFValue<1>(b));
                if (++pos == end) break;
                b &= b - 1;
            } while (b);
        }
    }

    template <bool ShortTile = false>
    __aicore__ inline void VectorCompactHits(uint32_t begin, uint32_t count) {
        auto baseScratch = Buffer<int32_t>(offsetof(Buffers, scratch));
        auto j32 = baseScratch;
        auto pack = baseScratch[PLANE];
        auto q32 = baseScratch[2 * PLANE];
        auto sign = pack;
        auto lane32 = Buffer<int32_t>(offsetof(Buffers, ordinals));
        auto qIdx = lane32[N];
        const uint32_t maskRowWords = (((width >> 3) + 31u) & ~31u) >> 2;
        // Overlaps with Distance()'s trailing CompareScalar (which only reads scratch[0..plane)).
        Duplicate<int32_t, true>(pack, -1, static_cast<uint64_t>(k),
                                 static_cast<uint8_t>(count), 1,
                                 static_cast<uint8_t>(width >> 3));
        Adds(qIdx, lane32, static_cast<int32_t>(begin), (count + 7u) & ~7u);
        if constexpr (ShortTile) {
            Adds(lane32[RADIUS_SMALL_LANES], lane32, static_cast<int32_t>(RADIUS_SMALL_LANES),
                 RADIUS_SHORT_WIDTH - RADIUS_SMALL_LANES);
        }
        PipeBarrier<PIPE_V>();

        auto *packAddr = reinterpret_cast<__ubuf__ uint32_t *>(pack.GetPhyAddr());
        auto *laneAddr = reinterpret_cast<__ubuf__ uint32_t *>(lane32.GetPhyAddr());
        auto *maskAddr = reinterpret_cast<__ubuf__ uint32_t *>(Buffer<uint32_t>(offsetof(Buffers, masks)).GetPhyAddr());
        SetMaskCount();
        set_vector_mask(0, n);
        for (uint32_t q = 0; q < count; ++q) {
            vreducev2(packAddr + q * width, laneAddr, maskAddr + q * maskRowWords, 1, 1, 0, 8, 0);
        }
        SetMaskNorm();
        PipeBarrier<PIPE_V>();

        auto outQ = Buffer<int64_t>(offsetof(Buffers, output));
        auto outJ = outQ[rowStride];
        const uint32_t totalSlots = count * k;
        const uint32_t blocks = k >> 3;
        DataCopy(j32, pack, {static_cast<uint16_t>(count), static_cast<uint16_t>(blocks),
                             static_cast<uint16_t>((width - k) >> 3), 0});
        for (uint32_t b = 0; b < blocks; ++b) {
            Brcb(q32[b * 8], qIdx, (count + 7u) >> 3,
                 {static_cast<uint16_t>(blocks), static_cast<uint16_t>(blocks * 8)});
        }
        PipeBarrier<PIPE_V>();
        Cast(outJ, j32, RoundMode::CAST_NONE, totalSlots);
        Mins(sign, j32, 0, totalSlots);
        PipeBarrier<PIPE_V>();
        auto qWords = q32.template ReinterpretCast<uint16_t>();
        Or(qWords, qWords, sign.template ReinterpretCast<uint16_t>(), 2 * totalSlots);
        PipeBarrier<PIPE_V>();
        Cast(outQ, q32, RoundMode::CAST_NONE, totalSlots);
    }

    // Keep the legacy scalar tail callable outside the shared vector text region.
    __attribute__((noinline, section(".radius_tail_code"))) __aicore__ void SingleBatchHits(uint32_t begin, uint32_t count) {
        auto mask = Buffer<uint64_t>(offsetof(Buffers, masks));
        auto qOut = Buffer<int64_t>(offsetof(Buffers, output));
        auto jOut = qOut[rowStride];
        const uint32_t words = width / 64;
        const uint32_t maskRowWords = (((width >> 3) + 31u) & ~31u) >> 3;
        for (uint32_t q = 0; q < count; ++q) {
            uint32_t found = 0;
            for (uint32_t w = 0; w < words && found < k; ++w) {
                uint64_t bits = mask.GetValue(q * maskRowWords + w);
                if (w + 1 == words) bits &= ~0ULL >> ((0u - n) & 63);
                while (bits) {
                    uint32_t row = q * k + found;
                    qOut.SetValue(row, begin + q);
                    jOut.SetValue(row, w * 64 + static_cast<uint32_t>(GetSFFValue<1>(bits)));
                    if (++found == k) break;
                    bits &= bits - 1;
                }
            }
        }
    }

    __aicore__ inline uint64_t Prefix(uint32_t size) {
        return size >= 64 ? ~0ULL : (1ULL << size) - 1;
    }

    // Cold Pass-2 fallback for RunFirstNeighborD2Bare (out-of-line so hot path stays < 1.5 KiB).
    __attribute__((noinline, section(".radius_tail_code"))) static __aicore__ void
    RunFirstNeighborD2ColdTail(GM_ADDR x, uint32_t n, float r2, uint32_t count, uint32_t begin,
                               uint32_t loCount, uint32_t loMiss, uint32_t hiMiss, uint32_t hiCol,
                               uint64_t lo1, uint64_t hi1, bool hasTailX, uint32_t rowStride,
                               uint32_t offDiff, uint32_t offXRaw, uint32_t offXFloat,
                               uint32_t offSoa, uint32_t offYBlocks, uint32_t offMasks, uint32_t offOut) {
        constexpr bool IS_HALF = (sizeof(T) == 2);
        auto *xGm = reinterpret_cast<__gm__ T *>(x);
        auto *xRaw = reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(offXRaw));
        auto *soa = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(offSoa));
        auto *yBlocks = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(offYBlocks));
        auto *d0 = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(offDiff));
        const uint32_t plane = count * 64u;
        const uint32_t planeStride = (plane + 127u) & ~127u;
        auto *d1 = d0 + planeStride + 64u;
        auto *maskB = reinterpret_cast<__ubuf__ uint8_t *>(static_cast<uintptr_t>(offMasks));
        auto *mask64 = reinterpret_cast<__ubuf__ uint64_t *>(static_cast<uintptr_t>(offMasks));
        auto *outQ = reinterpret_cast<__ubuf__ int64_t *>(static_cast<uintptr_t>(offOut));
        auto *outJ = outQ + rowStride;

        if (!hasTailX && n > 64u) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            const uint32_t tailElems = (n - 64u) * 2u;
            const uint32_t tailBytes = tailElems * static_cast<uint32_t>(sizeof(T));
            if ((tailBytes & 31u) == 0u) {
                copy_gm_to_ubuf(xRaw + 128, xGm + 128, 0, 1, static_cast<uint16_t>(tailBytes >> 5), 0, 0);
            } else if ((tailBytes & 3u) == 0u) {
                copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t *>(xRaw + 128),
                                          reinterpret_cast<__gm__ uint32_t *>(xGm + 128),
                                          0, 1, tailBytes, 0, 0, 0, 0);
            } else {
                copy_gm_to_ubuf_align_b16(xRaw + 128, xGm + 128, 0, 1, tailBytes, 0, 0, 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            __ubuf__ uint32_t *in32;
            if constexpr (IS_HALF) {
                auto *xFloat = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(offXFloat));
                set_mask_norm();
                set_vector_mask(0, ~0ull);
                vconv_f162f32(xFloat + 128, reinterpret_cast<__ubuf__ half *>(xRaw + 128),
                              static_cast<uint8_t>((tailElems + 63u) >> 6), 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                in32 = reinterpret_cast<__ubuf__ uint32_t *>(xFloat + 128);
            } else {
                in32 = reinterpret_cast<__ubuf__ uint32_t *>(xRaw + 128);
            }
            auto *outPtr = reinterpret_cast<__ubuf__ uint32_t *>(soa);
            set_mask_count();
            set_vector_mask(0, tailElems);
            vreducev2(outPtr + 64,       in32, in32, 1, 1, 1, 8, 0);
            vreducev2(outPtr + 128 + 64, in32, in32, 1, 1, 2, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);
        } else {
            set_flag(PIPE_S, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        }
        set_mask_norm();
        set_vector_mask(0, ~0ull);
        const uint8_t rep = static_cast<uint8_t>(count);
        vsub(d0, soa + 64,  yBlocks,     rep, 1, 1, 0, 8, 0, 2);
        vsub(d1, soa + 192, yBlocks + 8, rep, 1, 1, 0, 8, 0, 2);
        pipe_barrier(PIPE_V);
        if constexpr (IS_HALF) {
            vmul(d0, d0, d0, rep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(d0, d1, d1, rep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            vmul(d0, d0, d0, rep, 1, 1, 1, 8, 8, 8);
            vmul(d1, d1, d1, rep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(d0, d0, d1, rep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        vcmpvs_le(maskB, d0, r2, rep, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        if (loMiss && lo1 != 0u) {
            for (uint32_t i = 0; i < loCount; ++i) {
                if (outJ[i] < 0) {
                    const uint64_t b = mask64[i] & lo1;
                    if (b) {
                        outQ[i] = static_cast<int64_t>(begin + i);
                        outJ[i] = 64 + GetSFFValue<1>(b);
                    }
                }
            }
        }
        if (hiMiss && hiCol == 0u && hi1 != 0u) {
            for (uint32_t i = loCount; i < count; ++i) {
                if (outJ[i] < 0) {
                    const uint64_t b = mask64[i] & hi1;
                    if (b) {
                        outQ[i] = static_cast<int64_t>(begin + i);
                        outJ[i] = 64 + GetSFFValue<1>(b);
                    }
                }
            }
        }
    }

    // Cold lazy-tail x[64..n) fetch for fp16 when second batch starts past lane 64.
    __attribute__((noinline, section(".radius_tail_code"))) static __aicore__ void
    LoadD2TailLazy(GM_ADDR x, uint32_t n, uint32_t offXRaw, uint32_t offXFloat, uint32_t offSoa) {
        constexpr bool IS_HALF = (sizeof(T) == 2);
        auto *xGm = reinterpret_cast<__gm__ T *>(x);
        auto *xRaw = reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(offXRaw));
        auto *soaU = reinterpret_cast<__ubuf__ uint32_t *>(static_cast<uintptr_t>(offSoa));
        const uint32_t tailElems = (n - 64u) * 2u;
        const uint32_t tailBytes = tailElems * static_cast<uint32_t>(sizeof(T));
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        if ((tailBytes & 31u) == 0u) {
            copy_gm_to_ubuf(xRaw + 128, xGm + 128, 0, 1, static_cast<uint16_t>(tailBytes >> 5), 0, 0);
        } else if ((tailBytes & 3u) == 0u) {
            copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t *>(xRaw + 128),
                                      reinterpret_cast<__gm__ uint32_t *>(xGm + 128),
                                      0, 1, tailBytes, 0, 0, 0, 0);
        } else {
            copy_gm_to_ubuf_align_b16(xRaw + 128, xGm + 128, 0, 1, tailBytes, 0, 0, 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        __ubuf__ uint32_t *inHi;
        if constexpr (IS_HALF) {
            auto *xFloat = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(offXFloat));
            set_mask_norm();
            set_vector_mask(0, ~0ull);
            vconv_f162f32(xFloat + 128, reinterpret_cast<__ubuf__ half *>(xRaw + 128),
                          static_cast<uint8_t>((tailElems + 63u) >> 6), 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            inHi = reinterpret_cast<__ubuf__ uint32_t *>(xFloat + 128);
        } else {
            inHi = reinterpret_cast<__ubuf__ uint32_t *>(xRaw + 128);
        }
        set_mask_count();
        set_vector_mask(0, tailElems);
        vreducev2(soaU + 64,       inHi, inHi, 1, 1, 1, 8, 0);
        vreducev2(soaU + 128 + 64, inHi, inHi, 1, 1, 2, 8, 0);
        set_mask_norm();
    }

    // Bare-CCE 2D first-neighbor kernel (64 <= N <= 128, M >= 16 & aligned 16, K == 1, rx == ry <= 3, !ignore_same).
    // All cores prefetch full 16-row Y tiles at cycle 0 (zero straggler), < 2 KiB hot body.
    __attribute__((noinline, aligned(4096), section(".text.radius_small_d2"))) static __aicore__ void
    RunFirstNeighborD2Bare(GM_ADDR x, GM_ADDR y, GM_ADDR px, GM_ADDR py, GM_ADDR out, GM_ADDR tiling) {
        ICachePreLoad(2);
        constexpr bool IS_HALF = (sizeof(T) == 2);
        constexpr uint32_t ROWS = 16;

        // Zero-conflict UB layout (< 48 KiB), bank-group staggered (0 vs 256 mod 512 B).
        constexpr uint32_t OFF_DIFF    = 0;                           // 33,280 B
        constexpr uint32_t OFF_XRAW    = 33792;                       // 1,024 B  (0 mod 512)
        constexpr uint32_t OFF_XFLOAT  = 35072;                       // 1,024 B  (256 mod 512, fp16 cast)
        constexpr uint32_t OFF_SOA     = IS_HALF ? 36352 : 35072;     // 1,024 B  (0 / 256 mod 512)
        constexpr uint32_t OFF_YRAW    = 37376;                       // 512 B    (0 mod 512)
        constexpr uint32_t OFF_YCAST   = 38144;                       // 512 B    (256 mod 512)
        constexpr uint32_t OFF_YBLOCKS = IS_HALF ? 38912 : 39168;     // 4,096 B  (0 / 256 mod 512)
        constexpr uint32_t OFF_MASKS   = 43264;                       // 512 B    (256 mod 512)
        constexpr uint32_t OFF_OUT     = 44032;                       // 1,024 B  (0 mod 512)

        dc_preload(reinterpret_cast<__gm__ uint64_t *>(tiling), 0);
        dc_preload(reinterpret_cast<__gm__ uint64_t *>(px), 0);
        dc_preload(reinterpret_cast<__gm__ uint64_t *>(py), 0);
        set_mask_norm();

        auto *xGm = reinterpret_cast<__gm__ T *>(x);
        auto *yGm = reinterpret_cast<__gm__ T *>(y);
        auto *outGm = reinterpret_cast<__gm__ int64_t *>(out);
        auto *xRaw = reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(OFF_XRAW));
        auto *yRaw = reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(OFF_YRAW));

        const uint32_t core = GetBlockIdx();
        const uint32_t begin = core * ROWS;
        // Host guarantees (m & 15) == 0 and blocks == m / 16: every core has a full aligned 16-row tile at cycle 0.
        copy_gm_to_ubuf(yRaw, yGm + begin * 2, 0, 1, static_cast<uint16_t>((ROWS * 2 * sizeof(T)) >> 5), 0, 0);
        copy_gm_to_ubuf(xRaw, xGm, 0, 1, static_cast<uint16_t>((64 * 2 * sizeof(T)) >> 5), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        const auto &t = *reinterpret_cast<const __gm__ RadiusSmallTilingData *>(tiling);
        const uint32_t n = t.n;
        const uint32_t m = t.m;
        const uint32_t rx = t.rx;
        const uint32_t ry = t.ry;
        float r2 = t.r2;

        const bool preLoadTailX = (!IS_HALF && n > 64u);
        if (preLoadTailX) {
            const uint32_t tailBytes = (n - 64u) * 2u * static_cast<uint32_t>(sizeof(T));
            if ((tailBytes & 31u) == 0u) {
                copy_gm_to_ubuf(xRaw + 128, xGm + 128, 0, 1, static_cast<uint16_t>(tailBytes >> 5), 0, 0);
            } else {
                copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t *>(xRaw + 128),
                                          reinterpret_cast<__gm__ uint32_t *>(xGm + 128),
                                          0, 1, tailBytes, 0, 0, 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }

        auto *soa = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(OFF_SOA));
        auto *yBlocks = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(OFF_YBLOCKS));
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if constexpr (IS_HALF) {
            auto *yCast = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(OFF_YCAST));
            auto *xFloat = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(OFF_XFLOAT));
            set_vector_mask(0, ~0ull);
            vconv_f162f32(yCast, reinterpret_cast<__ubuf__ half *>(yRaw), 1, 1, 1, 8, 4);
            vconv_f162f32(xFloat, reinterpret_cast<__ubuf__ half *>(xRaw), 2, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            set_vector_mask(~0ull, ~0ull);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(yBlocks),
                  reinterpret_cast<__ubuf__ uint32_t *>(yCast), 1, 8, 4);
        } else {
            set_vector_mask(~0ull, ~0ull);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(yBlocks),
                  reinterpret_cast<__ubuf__ uint32_t *>(yRaw), 1, 8, 4);
        }

        // Read preloaded batch cuts (px[1], py[1]) and clamp strictly to [0, n] / [0, m].
        const int64_t rawCutX = rx == 2u ? static_cast<int64_t>(n) : reinterpret_cast<const __gm__ int64_t *>(px)[1];
        const int64_t rawCutY = ry == 2u ? static_cast<int64_t>(m) : reinterpret_cast<const __gm__ int64_t *>(py)[1];
        const uint32_t splitX = rawCutX <= 0 ? 0u : (rawCutX >= static_cast<int64_t>(n) ? n : static_cast<uint32_t>(rawCutX));
        uint32_t loCount = 0u;
        if (rawCutY > static_cast<int64_t>(begin)) {
            const int64_t rem = rawCutY - static_cast<int64_t>(begin);
            loCount = rem >= static_cast<int64_t>(ROWS) ? ROWS : static_cast<uint32_t>(rem);
        }
        const uint32_t hiCount = ROWS - loCount;
        auto pref = [](uint32_t sz) -> uint64_t { return sz >= 64u ? ~0ULL : (1ULL << sz) - 1ULL; };
        const uint64_t lo0 = pref(splitX);
        const uint64_t lo1 = splitX <= 64u ? 0ULL : pref(splitX - 64u);
        const uint64_t hi0 = pref(n) ^ lo0;
        const uint64_t hi1 = pref(n <= 64u ? 0u : n - 64u) ^ lo1;
        const uint32_t hiCol = hi0 != 0ULL ? 0u : 64u;

        const bool needLoX = (loCount > 0u) || (hiCount > 0u && hiCol == 0u);
        const bool needHiX = (hiCount > 0u && hiCol == 64u && n > 64u);
        auto *soaU = reinterpret_cast<__ubuf__ uint32_t *>(soa);
        if (needLoX) {
            auto *inLo = reinterpret_cast<__ubuf__ uint32_t *>(static_cast<uintptr_t>(IS_HALF ? OFF_XFLOAT : OFF_XRAW));
            set_mask_count();
            set_vector_mask(0, 128u);
            vreducev2(soaU,       inLo, inLo, 1, 1, 1, 8, 0);
            vreducev2(soaU + 128, inLo, inLo, 1, 1, 2, 8, 0);
            set_mask_norm();
        }
        bool hasTailX = false;
        bool waitedTail = false;
        if (needHiX) {
            if (preLoadTailX) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                waitedTail = true;
                auto *inHi = reinterpret_cast<__ubuf__ uint32_t *>(xRaw + 128);
                set_mask_count();
                set_vector_mask(0, (n - 64u) * 2u);
                vreducev2(soaU + 64,       inHi, inHi, 1, 1, 1, 8, 0);
                vreducev2(soaU + 128 + 64, inHi, inHi, 1, 1, 2, 8, 0);
                set_mask_norm();
            } else {
                LoadD2TailLazy(x, n, OFF_XRAW, OFF_XFLOAT, OFF_SOA);
            }
            hasTailX = true;
        }
        pipe_barrier(PIPE_V);

        // Pass 1: single 64-lane half per query.
        auto *d0 = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(OFF_DIFF));
        auto *d1 = d0 + 1024u + 64u;

        set_vector_mask(0, ~0ull);
        if (loCount > 0u && hiCount > 0u && hiCol == 64u) {
            vsub(d0,                soa,       yBlocks,                    static_cast<uint8_t>(loCount), 1, 1, 0, 8, 0, 2);
            vsub(d0 + loCount * 64, soa + 64,  yBlocks + loCount * 16,     static_cast<uint8_t>(hiCount), 1, 1, 0, 8, 0, 2);
            vsub(d1,                soa + 128, yBlocks + 8,                static_cast<uint8_t>(loCount), 1, 1, 0, 8, 0, 2);
            vsub(d1 + loCount * 64, soa + 192, yBlocks + loCount * 16 + 8, static_cast<uint8_t>(hiCount), 1, 1, 0, 8, 0, 2);
        } else {
            const uint32_t col = loCount > 0u ? 0u : hiCol;
            vsub(d0, soa + col,       yBlocks,     ROWS, 1, 1, 0, 8, 0, 2);
            vsub(d1, soa + 128 + col, yBlocks + 8, ROWS, 1, 1, 0, 8, 0, 2);
        }
        pipe_barrier(PIPE_V);

        if constexpr (IS_HALF) {
            vmul(d0, d0, d0, ROWS, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(d0, d1, d1, ROWS, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            vmul(d0, d0, d0, ROWS, 1, 1, 1, 8, 8, 8);
            vmul(d1, d1, d1, ROWS, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(d0, d0, d1, ROWS, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }

        auto *maskB = reinterpret_cast<__ubuf__ uint8_t *>(static_cast<uintptr_t>(OFF_MASKS));
        vcmpvs_le(maskB, d0, r2, ROWS, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        if (preLoadTailX && !waitedTail) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }

        auto *mask64 = reinterpret_cast<__ubuf__ uint64_t *>(static_cast<uintptr_t>(OFF_MASKS));
        auto *outQ = reinterpret_cast<__ubuf__ int64_t *>(static_cast<uintptr_t>(OFF_OUT));
        auto *outJ = outQ + ROWS;
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

        uint32_t loMiss = 0u, hiMiss = 0u;
        uint32_t q = 0u;
        for (; q + 4u <= loCount; q += 4u) {
            const int64_t j0 = GetSFFValue<1>(mask64[q]     & lo0);
            const int64_t j1 = GetSFFValue<1>(mask64[q + 1] & lo0);
            const int64_t j2 = GetSFFValue<1>(mask64[q + 2] & lo0);
            const int64_t j3 = GetSFFValue<1>(mask64[q + 3] & lo0);
            outQ[q]     = static_cast<int64_t>(begin + q)     | (j0 >> 63);
            outQ[q + 1] = static_cast<int64_t>(begin + q + 1) | (j1 >> 63);
            outQ[q + 2] = static_cast<int64_t>(begin + q + 2) | (j2 >> 63);
            outQ[q + 3] = static_cast<int64_t>(begin + q + 3) | (j3 >> 63);
            outJ[q]     = j0;
            outJ[q + 1] = j1;
            outJ[q + 2] = j2;
            outJ[q + 3] = j3;
            loMiss |= static_cast<uint32_t>((j0 | j1 | j2 | j3) < 0);
        }
        for (; q < loCount; ++q) {
            const int64_t j = GetSFFValue<1>(mask64[q] & lo0);
            outQ[q] = static_cast<int64_t>(begin + q) | (j >> 63);
            outJ[q] = j;
            loMiss |= static_cast<uint32_t>(j < 0);
        }
        if (hiCount > 0u) {
            if (hiCol == 0u) {
                for (; q + 4u <= ROWS; q += 4u) {
                    const int64_t j0 = GetSFFValue<1>(mask64[q]     & hi0);
                    const int64_t j1 = GetSFFValue<1>(mask64[q + 1] & hi0);
                    const int64_t j2 = GetSFFValue<1>(mask64[q + 2] & hi0);
                    const int64_t j3 = GetSFFValue<1>(mask64[q + 3] & hi0);
                    outQ[q]     = static_cast<int64_t>(begin + q)     | (j0 >> 63);
                    outQ[q + 1] = static_cast<int64_t>(begin + q + 1) | (j1 >> 63);
                    outQ[q + 2] = static_cast<int64_t>(begin + q + 2) | (j2 >> 63);
                    outQ[q + 3] = static_cast<int64_t>(begin + q + 3) | (j3 >> 63);
                    outJ[q]     = j0;
                    outJ[q + 1] = j1;
                    outJ[q + 2] = j2;
                    outJ[q + 3] = j3;
                    hiMiss |= static_cast<uint32_t>((j0 | j1 | j2 | j3) < 0);
                }
                for (; q < ROWS; ++q) {
                    const int64_t j = GetSFFValue<1>(mask64[q] & hi0);
                    outQ[q] = static_cast<int64_t>(begin + q) | (j >> 63);
                    outJ[q] = j;
                    hiMiss |= static_cast<uint32_t>(j < 0);
                }
            } else {
                for (; q + 4u <= ROWS; q += 4u) {
                    const int64_t r0  = GetSFFValue<1>(mask64[q]     & hi1);
                    const int64_t r1  = GetSFFValue<1>(mask64[q + 1] & hi1);
                    const int64_t r2v = GetSFFValue<1>(mask64[q + 2] & hi1);
                    const int64_t r3  = GetSFFValue<1>(mask64[q + 3] & hi1);
                    const int64_t j0  = r0  | ((~r0  >> 63) & 64);
                    const int64_t j1  = r1  | ((~r1  >> 63) & 64);
                    const int64_t j2  = r2v | ((~r2v >> 63) & 64);
                    const int64_t j3  = r3  | ((~r3  >> 63) & 64);
                    outQ[q]     = static_cast<int64_t>(begin + q)     | (j0 >> 63);
                    outQ[q + 1] = static_cast<int64_t>(begin + q + 1) | (j1 >> 63);
                    outQ[q + 2] = static_cast<int64_t>(begin + q + 2) | (j2 >> 63);
                    outQ[q + 3] = static_cast<int64_t>(begin + q + 3) | (j3 >> 63);
                    outJ[q]     = j0;
                    outJ[q + 1] = j1;
                    outJ[q + 2] = j2;
                    outJ[q + 3] = j3;
                }
                for (; q < ROWS; ++q) {
                    const int64_t r0 = GetSFFValue<1>(mask64[q] & hi1);
                    const int64_t j = r0 | ((~r0 >> 63) & 64);
                    outQ[q] = static_cast<int64_t>(begin + q) | (j >> 63);
                    outJ[q] = j;
                }
            }
        }

        if (__builtin_expect((loMiss && lo1 != 0ULL) || (hiMiss && hiCol == 0u && hi1 != 0ULL), 0)) {
            RunFirstNeighborD2ColdTail(x, n, r2, ROWS, begin, loCount, loMiss, hiMiss, hiCol,
                                       lo1, hi1, hasTailX, ROWS,
                                       OFF_DIFF, OFF_XRAW, OFF_XFLOAT, OFF_SOA, OFF_YBLOCKS, OFF_MASKS, OFF_OUT);
        }

        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(outGm + begin, outQ, 0, 2, static_cast<uint16_t>(ROWS >> 2),
                        0, static_cast<uint16_t>((m - ROWS) >> 2));
    }

    // Cold scalar fallback for RunWidth64D3Bare when (k & 7) != 0.
    __attribute__((noinline, section(".radius_tail_code"))) static __aicore__ void
    ExtractWidth64ScalarCold(uint32_t n, uint32_t k, uint32_t begin, uint32_t count, uint32_t rowStrideSlots,
                             uint32_t offMasks, uint32_t offOut) {
        auto *outQ = reinterpret_cast<__ubuf__ int64_t *>(static_cast<uintptr_t>(offOut));
        auto *outJ = outQ + rowStrideSlots;
        auto *out32 = reinterpret_cast<__ubuf__ int32_t *>(outQ);
        set_mask_norm();
        set_vector_mask(0, ~0ull);
        uint32_t dupLeft = (rowStrideSlots + 15u) >> 4;
        uint32_t dupOff = 0u;
        while (dupLeft > 0u) {
            const uint32_t take = dupLeft > 255u ? 255u : dupLeft;
            vector_dup(out32 + dupOff, int32_t(-1), static_cast<uint8_t>(take), 1, 1, 8, 0);
            dupOff += take * 64u;
            dupLeft -= take;
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        auto *mask64 = reinterpret_cast<__ubuf__ uint64_t *>(static_cast<uintptr_t>(offMasks));
        const uint64_t tailMask = ~0ULL >> ((64u - n) & 63u);
        for (uint32_t q = 0u; q < count; ++q) {
            uint64_t b = mask64[q * 4u] & tailMask;
            if (!b) continue;
            const int64_t qv = static_cast<int64_t>(begin + q);
            uint32_t pos = q * k;
            const uint32_t end = pos + k;
            do {
                outQ[pos] = qv;
                outJ[pos] = GetSFFValue<1>(b);
                if (++pos == end) break;
                b &= b - 1u;
            } while (b);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    }

    // Bare-CCE single-word (N <= 64) 3D kernel (single batch, !ignore_same_index).
    // 1-stage MTE2 overlapped with lanes/pack/q32 setup + pure-vector vreducev2 compact (zero V->S stall).
    __attribute__((noinline, aligned(4096), section(".text.radius_small_w64"))) static __aicore__ void
    RunWidth64D3Bare(GM_ADDR x, GM_ADDR y, GM_ADDR out, GM_ADDR tiling) {
        ICachePreLoad(2);
        constexpr bool IS_HALF = (sizeof(T) == 2);

        // Zero-conflict UB layout (< 166 KiB), supports up to count=64, k=64.
        constexpr uint32_t OFF_DIFF    = 0;                           // 49,664 B (0 mod 512)
        constexpr uint32_t OFF_PACK    = 50176;                       // 16,384 B (64 * 64 * 4 B, 0 mod 512)
        constexpr uint32_t OFF_Q32     = 66816;                       // 16,384 B (64 * 64 * 4 B, 256 mod 512)
        constexpr uint32_t OFF_XRAW    = 83456;                       // 1,024 B  (0 mod 512)
        constexpr uint32_t OFF_XSOAH   = 84736;                       // 512 B    (256 mod 512)
        constexpr uint32_t OFF_SOA     = IS_HALF ? 85504 : 84736;     // 1,024 B  (0 / 256 mod 512)
        constexpr uint32_t OFF_YRAW    = 86528;                       // 1,024 B  (0 mod 512)
        constexpr uint32_t OFF_YCAST   = 88832;                       // 1,024 B  (256 mod 512)
        constexpr uint32_t OFF_YBLOCKS = IS_HALF ? 90112 : 90368;     // 6,144 B  (0 / 256 mod 512)
        constexpr uint32_t OFF_MASKS   = 96512;                       // 2,048 B  (64 * 32 B, 256 mod 512)
        constexpr uint32_t OFF_LANES   = 98560;                       // 256 B    (64 * 4 B, 256 mod 512)
        constexpr uint32_t OFF_QIDX    = 98816;                       // 256 B    (64 * 4 B, 0 mod 512)
        constexpr uint32_t OFF_RGB     = 99072;                       // 256 B    (256 mod 512)
        constexpr uint32_t OFF_OUT     = 99328;                       // 65,792 B (0 mod 512)
        constexpr uint32_t OFF_J32     = 256;                         // 16,384 B (256 mod 512)
        constexpr uint32_t OFF_SIGN    = 16896;                       // 16,384 B (0 mod 512)
        static_assert(OFF_OUT + 65792 <= 191 * 1024);

        const auto &t = *reinterpret_cast<const __gm__ RadiusSmallTilingData *>(tiling);
        const uint32_t n = t.n;
        const uint32_t m = t.m;
        const uint32_t k = t.k;
        float r2 = t.r2;
        const uint32_t core = GetBlockIdx();
        const uint32_t begin = core * t.base + (core < t.extra ? core : t.extra);
        const uint32_t count = t.base + (core < t.extra);
        if (count == 0u) return;

        set_mask_norm();
        auto *xGm = reinterpret_cast<__gm__ T *>(x);
        auto *yGm = reinterpret_cast<__gm__ T *>(y);
        auto *outGm = reinterpret_cast<__gm__ int64_t *>(out);
        auto *xRaw = reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(OFF_XRAW));
        auto *yRaw = reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(OFF_YRAW));

        // 1-stage MTE2: single HBM round-trip for all of x and core's y slice.
        const uint32_t xBytes = n * 3u * static_cast<uint32_t>(sizeof(T));
        if ((xBytes & 31u) == 0u) {
            copy_gm_to_ubuf(xRaw, xGm, 0, 1, static_cast<uint16_t>(xBytes >> 5), 0, 0);
        } else if ((xBytes & 3u) == 0u) {
            copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t *>(xRaw),
                                      reinterpret_cast<__gm__ uint32_t *>(xGm),
                                      0, 1, xBytes, 0, 0, 0, 0);
        } else {
            copy_gm_to_ubuf_align_b16(xRaw, xGm, 0, 1, xBytes, 0, 0, 0, 0);
        }
        const uint32_t yBytes = count * 3u * static_cast<uint32_t>(sizeof(T));
        if ((yBytes & 31u) == 0u) {
            copy_gm_to_ubuf(yRaw, yGm + begin * 3, 0, 1, static_cast<uint16_t>(yBytes >> 5), 0, 0);
        } else if ((yBytes & 3u) == 0u) {
            copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t *>(yRaw),
                                      reinterpret_cast<__gm__ uint32_t *>(yGm + begin * 3),
                                      0, 1, yBytes, 0, 0, 0, 0);
        } else {
            copy_gm_to_ubuf_align_b16(yRaw, yGm + begin * 3, 0, 1, yBytes, 0, 0, 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        // Seed 96B RGB + lanes[0..7] and build lanes[0..63], pack=-1, q32 overlapped with MTE2!
        auto *rgb64 = reinterpret_cast<__ubuf__ uint64_t *>(static_cast<uintptr_t>(OFF_RGB));
        #pragma unroll
        for (uint32_t i = 0; i < 12; i += 3) {
            rgb64[i]     = 0x9249249249249249ULL;
            rgb64[i + 1] = 0x4924924924924924ULL;
            rgb64[i + 2] = 0x2492492492492492ULL;
        }
        auto *lane64 = reinterpret_cast<__ubuf__ uint64_t *>(static_cast<uintptr_t>(OFF_LANES));
        lane64[0] = 0x0000000100000000ULL;
        lane64[1] = 0x0000000300000002ULL;
        lane64[2] = 0x0000000500000004ULL;
        lane64[3] = 0x0000000700000006ULL;

        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

        const bool vecCompact = ((k & 7u) == 0u);
        auto *lanes = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uintptr_t>(OFF_LANES));
        auto *pack  = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uintptr_t>(OFF_PACK));
        auto *q32   = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uintptr_t>(OFF_Q32));
        if (vecCompact) {
            set_vector_mask(0, 0xFFULL);
            #pragma clang loop unroll(disable)
            for (int32_t s = 8; s < 64; s += 8) {
                vadds(lanes + s, lanes, s, 1, 1, 1, 8, 8);
            }
            set_vector_mask(0, ~0ull);
            vector_dup(pack, int32_t(-1), static_cast<uint8_t>(count), 1, 1, 8, 0);
            if (k == 64u) {
                #pragma clang loop unroll(disable)
                for (uint32_t q = 0u; q < count; ++q) {
                    vector_dup(q32 + q * 64u, static_cast<int32_t>(begin + q), 1, 1, 1, 8, 0);
                }
            } else {
                auto *qIdx = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uintptr_t>(OFF_QIDX));
                pipe_barrier(PIPE_V);
                vadds(qIdx, lanes, static_cast<int32_t>(begin), 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                const uint16_t blocks = static_cast<uint16_t>(k >> 3);
                const uint8_t qBrcRep = static_cast<uint8_t>((count + 7u) >> 3);
                set_vector_mask(~0ull, ~0ull);
                for (uint16_t b = 0; b < blocks; ++b) {
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(q32 + b * 8u),
                          reinterpret_cast<__ubuf__ uint32_t *>(qIdx), blocks, blocks * 8u, qBrcRep);
                }
            }
        }

        auto *soa = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(OFF_SOA));
        auto *yBlocks = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(OFF_YBLOCKS));
        auto *rgb32 = reinterpret_cast<__ubuf__ uint32_t *>(static_cast<uintptr_t>(OFF_RGB));
        const uint8_t yBrcRep = static_cast<uint8_t>((count * 3u + 7u) >> 3);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if constexpr (IS_HALF) {
            auto *yCast = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(OFF_YCAST));
            auto *xSoaH = reinterpret_cast<__ubuf__ half *>(static_cast<uintptr_t>(OFF_XSOAH));
            auto *a16 = reinterpret_cast<__ubuf__ uint16_t *>(xRaw);
            auto *b16 = reinterpret_cast<__ubuf__ uint16_t *>(xSoaH);
            auto *pat16 = reinterpret_cast<__ubuf__ uint16_t *>(rgb32);
            set_vector_mask(0, ~0ull);
            vconv_f162f32(yCast, reinterpret_cast<__ubuf__ half *>(yRaw),
                          static_cast<uint8_t>((count * 3u + 63u) >> 6), 1, 1, 8, 4);
            set_mask_count();
            set_vector_mask(0, 3u * n);
            vreducev2(b16,       a16, pat16,      1, 1, 0, 8, 0);
            vreducev2(b16 + 64,  a16, pat16 + 32, 1, 1, 0, 8, 0);
            vreducev2(b16 + 128, a16, pat16 + 16, 1, 1, 0, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);
            set_vector_mask(~0ull, ~0ull);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(yBlocks),
                  reinterpret_cast<__ubuf__ uint32_t *>(yCast), 1, 8, yBrcRep);
            set_vector_mask(0, ~0ull);
            vconv_f162f32(soa, xSoaH, 3, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
        } else {
            auto *a32 = reinterpret_cast<__ubuf__ uint32_t *>(xRaw);
            auto *b32 = reinterpret_cast<__ubuf__ uint32_t *>(soa);
            set_vector_mask(~0ull, ~0ull);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(yBlocks),
                  reinterpret_cast<__ubuf__ uint32_t *>(yRaw), 1, 8, yBrcRep);
            set_mask_count();
            set_vector_mask(0, 3u * n);
            vreducev2(b32,       a32, rgb32,      1, 1, 0, 8, 0);
            vreducev2(b32 + 64,  a32, rgb32 + 16, 1, 1, 0, 8, 0);
            vreducev2(b32 + 128, a32, rgb32 + 8,  1, 1, 0, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);
            set_vector_mask(0, ~0ull);
        }

        const uint32_t plane = count * 64u;
        const uint32_t planeStride = (plane + 127u) & ~127u;
        auto *d0 = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(OFF_DIFF));
        auto *d1 = d0 + planeStride + 64u;
        auto *d2 = d0 + 2u * planeStride + 64u;
        const uint8_t rep = static_cast<uint8_t>(count);

        vsub(d0, soa,       yBlocks,      rep, 1, 1, 0, 8, 0, 3);
        vsub(d1, soa + 64,  yBlocks + 8,  rep, 1, 1, 0, 8, 0, 3);
        vsub(d2, soa + 128, yBlocks + 16, rep, 1, 1, 0, 8, 0, 3);
        pipe_barrier(PIPE_V);

        if constexpr (IS_HALF) {
            vmul(d0, d0, d0, rep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(d0, d1, d1, rep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(d0, d2, d2, rep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            vmul(d0, d0, d0, rep, 1, 1, 1, 8, 8, 8);
            vmul(d1, d1, d1, rep, 1, 1, 1, 8, 8, 8);
            vmul(d2, d2, d2, rep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(d0, d0, d1, rep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(d0, d0, d2, rep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }

        auto *maskB = reinterpret_cast<__ubuf__ uint8_t *>(static_cast<uintptr_t>(OFF_MASKS));
        #pragma clang loop unroll(disable)
        for (uint32_t q = 0u; q < count; ++q) {
            vcmpvs_le(maskB + q * 32u, d0 + q * 64u, r2, 1, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);

        const uint32_t outSlots = count * k;
        const uint32_t rowStrideSlots = (outSlots + 3u) & ~3u;
        auto *outQ = reinterpret_cast<__ubuf__ int64_t *>(static_cast<uintptr_t>(OFF_OUT));
        auto *outJ = outQ + rowStrideSlots;

        if (vecCompact) {
            auto *packU = reinterpret_cast<__ubuf__ uint32_t *>(pack);
            auto *laneU = reinterpret_cast<__ubuf__ uint32_t *>(lanes);
            auto *maskU = reinterpret_cast<__ubuf__ uint32_t *>(maskB);
            set_mask_count();
            set_vector_mask(0, n);
            #pragma clang loop unroll(disable)
            for (uint32_t q = 0u; q < count; ++q) {
                vreducev2(packU + q * 64u, laneU, maskU + q * 8u, 1, 1, 0, 8, 0);
            }
            set_mask_norm();
            pipe_barrier(PIPE_V);

            __ubuf__ int32_t *j32 = pack;
            if (k < 64u) {
                j32 = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uintptr_t>(OFF_J32));
                copy_ubuf_to_ubuf(j32, pack, 0, static_cast<uint16_t>(count),
                                  static_cast<uint16_t>(k >> 3), static_cast<uint16_t>((64u - k) >> 3), 0);
                pipe_barrier(PIPE_V);
            }
            auto *sign = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uintptr_t>(OFF_SIGN));
            const uint8_t rep32 = static_cast<uint8_t>((outSlots + 63u) >> 6);
            const uint8_t rep64 = static_cast<uint8_t>((outSlots + 31u) >> 5);
            set_vector_mask(0, ~0ull);
            vmins(sign, j32, int32_t(0), rep32, 1, 1, 8, 8);
            set_vector_mask(0, 0xffffffffull);
            vconv_s322s64(outJ, j32, rep64, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);

            set_vector_mask(~0ull, ~0ull);
            vor(reinterpret_cast<__ubuf__ uint16_t *>(q32),
                reinterpret_cast<__ubuf__ uint16_t *>(q32),
                reinterpret_cast<__ubuf__ uint16_t *>(sign),
                rep32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            set_vector_mask(0, 0xffffffffull);
            vconv_s322s64(outQ, q32, rep64, 1, 1, 8, 4);

            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        } else {
            ExtractWidth64ScalarCold(n, k, begin, count, rowStrideSlots, OFF_MASKS, OFF_OUT);
        }

        if (((begin * k) & 3u) == 0u && (outSlots & 3u) == 0u && ((m * k) & 3u) == 0u) {
            copy_ubuf_to_gm(outGm + static_cast<int64_t>(begin) * k, outQ, 0, 2,
                            static_cast<uint16_t>(outSlots >> 2), 0,
                            static_cast<uint16_t>(((m - count) * k) >> 2));
        } else {
            const uint32_t rowBytes = outSlots * 8u;
            copy_ubuf_to_gm_align_b32(outGm + static_cast<int64_t>(begin) * k, outQ, 0, 1, rowBytes, 0, 0, 0, 0);
            copy_ubuf_to_gm_align_b32(outGm + static_cast<int64_t>(m + begin) * k, outJ, 0, 1, rowBytes, 0, 0, 0, 0);
        }
    }

public:
    __aicore__ inline void PrefetchShortTile(GM_ADDR x, GM_ADDR y, GM_ADDR out) {
        GlobalTensor<T> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(x));
        DataCopy(Buffer<T>(X_RAW), gm, RADIUS_SHORT_X_PREFIX * D);
        const uint32_t core = GetBlockIdx();
        if (core + 1 < GetBlockNum()) {
            GlobalTensor<T> gmY;
            gmY.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(y) + core * RADIUS_SHORT_ROWS * D);
            DataCopy(Buffer<T>(offsetof(Buffers, yRaw)), gmY, RADIUS_SHORT_ROWS * D);
        }
        auto line = Buffer<int32_t>(offsetof(Buffers, ptrs));
        Duplicate(line, int32_t(-1), 16);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        GlobalTensor<int32_t> gmOut;
        gmOut.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(out) + core * RADIUS_SHORT_ROWS * RADIUS_SHORT_K * 2);
        DataCopy(gmOut, line, 8);
    }

    template<bool Stream = false, bool ShortTile = false>
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR y, GM_ADDR px, GM_ADDR py, GM_ADDR out,
                               GM_ADDR tiling) {
        if constexpr (!Stream && Fast && D == 2) {
            RunFirstNeighborD2Bare(x, y, px, py, out, tiling);
            return;
        }
        if constexpr (!Stream && Fast && D == 3 && !ShortTile) {
            dc_preload(reinterpret_cast<__gm__ uint64_t *>(tiling), 0);
            if (reinterpret_cast<const __gm__ RadiusSmallTilingData *>(tiling)->width == 64u) {
                RunWidth64D3Bare(x, y, out, tiling);
                return;
            }
        }
        const uint32_t core = GetBlockIdx();

        uint32_t begin, count, maxQ;
        float r2;
        if constexpr (Stream) {
            const auto &t = *reinterpret_cast<const __gm__ RadiusTilingData *>(tiling);
            n = t.n;
            m = t.m;
            k = t.max_num_neighbors;
            r2 = t.r2;
            ignoreSame = t.ignore_same_index;
            width = (n + 63) & ~63u;
            begin = m * core / t.used_cores;
            count = m * (core + 1) / t.used_cores - begin;
            maxQ = (PLANE / width) & ~3u;
        } else {
            const auto &t = *reinterpret_cast<const __gm__ RadiusSmallTilingData *>(tiling);
            n = t.n;
            m = t.m;
            rx = t.rx;
            ry = t.ry;
            ignoreSame = t.ignore_same_index;
            r2 = t.r2;
            k = ShortTile ? RADIUS_SHORT_K : t.k;
            width = ShortTile ? RADIUS_SHORT_WIDTH : t.width;
            if constexpr (ShortTile) {
                begin = core * RADIUS_SHORT_ROWS;
                count = m - begin < RADIUS_SHORT_ROWS ? m - begin : RADIUS_SHORT_ROWS;
            } else {
                begin = core * t.base + (core < t.extra ? core : t.extra);
                count = t.base + (core < t.extra);
            }
            maxQ = t.max_queries;
        }
        xGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(x));
        yGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(y));
        outGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(out));

        if constexpr (ShortTile) {
            auto line = Buffer<int32_t>(offsetof(Buffers, ptrs));
            DataCopy(outGM[2 * (m + begin) * k], line, 8);
        }

        if constexpr (!Fast && !Stream) {
            LoadPtr(px, rx, 0);
            LoadPtr(py, ry, PTR_STRIDE);
        }
        if constexpr (Stream) {
            const auto &g = *reinterpret_cast<const __gm__ RadiusTilingData *>(tiling);
            if (g.rx <= RADIUS_SMALL_PTR_CACHE && g.ry <= RADIUS_SMALL_PTR_CACHE) {
                static_assert(sizeof(Buffers::ordinals) >= 2 * RADIUS_SMALL_PTR_CACHE * sizeof(int64_t));
                auto table = Buffer<int32_t>(offsetof(Buffers, ordinals));
                GlobalTensor<int32_t> ptrX, ptrY;
                ptrX.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(px));
                ptrY.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(py));
                DataCopyPad(table, ptrX, DataCopyExtParams{1, static_cast<uint32_t>(g.rx * 8), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                DataCopyPad(table[2 * RADIUS_SMALL_PTR_CACHE], ptrY,
                            DataCopyExtParams{1, static_cast<uint32_t>(g.ry * 8), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            }
        }
        if constexpr (ShortTile) {
            Load(Buffer<T>(X_RAW)[RADIUS_SHORT_X_PREFIX * D], xGM[RADIUS_SHORT_X_PREFIX * D], (n - RADIUS_SHORT_X_PREFIX) * D);
            if (core + 1 == GetBlockNum()) {
                Load(Buffer<T>(offsetof(Buffers, yRaw)), yGM[begin * D], count * D);
            }
        } else {
            Load(Buffer<T>(X_RAW), xGM, n * D);
            Load(Buffer<T>(offsetof(Buffers, yRaw)), yGM[begin * D], count * D);
        }

        auto out32 = Buffer<int32_t>(offsetof(Buffers, output));
        rowStride = (count * k + 3) & ~3u;
        if constexpr (!Fast) {
            Duplicate(out32, -1, 4 * rowStride);
            if constexpr (D == 3) PreparePattern();
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else if constexpr (D == 3) {
            if constexpr (ShortTile) {
                PrepareShortLookup();
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                const uint32_t needPairs = (3 * (width / 64) + 12 + 2) / 3 * 3;
                StoreRgbPairs(0, needPairs);
                auto lanes = Buffer<int32_t>(offsetof(Buffers, ordinals));
                StoreInt32Ramp32(lanes);
                SetFlag<HardEvent::S_V>(EVENT_ID1);
                WaitFlag<HardEvent::S_V>(EVENT_ID1);
                Adds(lanes[32], lanes, 32, 32);
                PipeBarrier<PIPE_V>();
                for (uint32_t s = 64; s < width; s <<= 1) {
                    const uint32_t take = width - s < s ? width - s : s;
                    Adds(lanes[s], lanes, static_cast<int32_t>(s), take);
                    PipeBarrier<PIPE_V>();
                }
                if (k & 7u) Duplicate(out32, -1, 4 * rowStride);
            }
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        LocalTensor<float> yF;
        if constexpr (sizeof(T) == 2) {
            yF = Buffer<float>(offsetof(Buffers, yCast));
            Cast(yF, Buffer<T>(offsetof(Buffers, yRaw)), RoundMode::CAST_NONE, count * D);
            Cast(Buffer<float>(X_FLOAT), Buffer<T>(X_RAW), RoundMode::CAST_NONE, n * D);
            PipeBarrier<PIPE_V>();
        } else {
            yF = Buffer<float>(offsetof(Buffers, yRaw));
        }
        Brcb(Buffer<float>(offsetof(Buffers, yBlocks)), yF, (count * D + 7) / 8, {1, 8});
        PrepareX(n);
        SetMaskNorm();
        SetVectorMask<float>(64);
        if constexpr (ShortTile) {
            Distance<false>(0, count, r2);
            VectorCompactHits<true>(begin, count);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        } else if constexpr (Fast && D == 3) {
            Distance<false>(0, count, r2);
            if ((k & 7u) == 0) {
                VectorCompactHits<false>(begin, count);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                SingleBatchHits(begin, count);
                SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            }
        } else {
            for (uint32_t first = 0; first < count; first += maxQ) {
                const uint32_t left = count - first;
                Distance<true>(first, left < maxQ ? left : maxQ, r2);
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            if constexpr (Stream) {
                const auto &t = *reinterpret_cast<const __gm__ RadiusTilingData *>(tiling);
                if (t.rx <= RADIUS_SMALL_PTR_CACHE && t.ry <= RADIUS_SMALL_PTR_CACHE) {
                    auto table = Buffer<int64_t>(offsetof(Buffers, ordinals));
                    auto xt = table, yt = table[RADIUS_SMALL_PTR_CACHE];
                    uint32_t lo = 0, hi = t.ry - 1;
                    while (lo + 1 < hi) {
                        uint32_t mid = (lo + hi) / 2;
                        if (yt.GetValue(mid) <= begin) lo = mid;
                        else hi = mid;
                    }
                    for (uint32_t q = begin; q < begin + count; ++q) {
                        while (lo + 2 < t.ry && yt.GetValue(lo + 1) <= q) ++lo;
                        xBegin = lo == 0 ? 0 : lo >= t.rx - 1 ? n : Clip(xt.GetValue(lo), n);
                        xEnd = lo + 1 >= t.rx - 1 ? n : Clip(xt.GetValue(lo + 1), n);
                        ConsumeRange(q, (q - begin) * k, (q - begin) * (width / 64));
                    }
                } else {
                    auto ptr = Buffer<int64_t>(offsetof(Buffers, ptrs));
                    RadiusBatchPtr xs(px, ptr, t.rx, n), ys(py, ptr[PTR_STRIDE], t.ry, m);
                    int64_t b = 0;
                    for (uint32_t q = begin; q < begin + count;) {
                        b = ys.BatchOf(q, b);
                        xBegin = xs.End(b);
                        xEnd = xs.End(b + 1);
                        const uint32_t end = ys.End(b + 1);
                        for (; q < end && q < begin + count; ++q)
                            ConsumeRange(q, (q - begin) * k, (q - begin) * (width / 64));
                    }
                }
            } else {
                batch = 0;
                xBegin = 0;
                yEnd = (ry == 2 && rx == 2) ? m : 0;
                xEnd = yEnd ? n : 0;
                for (uint32_t q = 0; q < count; ++q) {
                    Consume(begin + q, q * k, q * (width / 64));
                }
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        }
        if constexpr (ShortTile) {
            PipeBarrier<PIPE_MTE3>();
            const DataCopyExtParams copy{2, count * k * 8u, 0, (m - count) * k * 8u, 0};
            DataCopyPad(outGM[2 * begin * k], out32, copy);
        } else {
            const uint32_t outSlots = count * k;
            if (((begin * k) & 3u) == 0 && (outSlots & 3u) == 0 && ((m * k) & 3u) == 0) {
                DataCopy(outGM[2 * begin * k], out32,
                         DataCopyParams{2, static_cast<uint16_t>(outSlots >> 2), 0,
                                        static_cast<uint16_t>(((m - count) * k) >> 2)});
            } else {
                const DataCopyExtParams copy{2, outSlots * 8u, 0, (m - count) * k * 8u, 0};
                DataCopyPad(outGM[2 * begin * k], out32, copy);
            }
        }
    }
};

// Bare-CCE single-wave local 3D kernel (width == 320, k == 16, single batch, no ignore_same).
// Zero-conflict 256B bank-group UB layout, 2-stage MTE2 + bit-exact vmla for fp16, 1-stage compact for fp32.
// Placed in its own 4KB-aligned text section so it fits in 1-2 I-cache blocks and never shifts other kernels.
template <typename T>
__attribute__((noinline, aligned(4096), section(".text.radius_small_local"))) __aicore__ void
RunLocalSmall3(GM_ADDR x, GM_ADDR y, GM_ADDR px, GM_ADDR py, GM_ADDR out, GM_ADDR tiling) {
    (void)px;
    (void)py;
    constexpr bool IS_HALF = (sizeof(T) == 2);
    ICachePreLoad(IS_HALF ? 2 : 1);
    constexpr uint32_t WIDTH = RADIUS_SHORT_WIDTH;       // 320
    constexpr uint32_t PACK_STRIDE = 384;                // 1,536 B (0 mod 512 -> 0 BG conflict vs lanes)
    constexpr uint32_t K = RADIUS_SHORT_K;               // 16
    constexpr uint32_t ROWS = RADIUS_SHORT_ROWS;         // 16
    constexpr uint32_t X_PRE = RADIUS_SHORT_X_PREFIX;    // 256

    // Zero-conflict UB layout (< 110 KiB): dst vs src0 always staggered (0 vs 256 mod 512 B).
    constexpr uint32_t OFF_DIFF    = 0;                  // 62,464 B (0 mod 512)
    constexpr uint32_t OFF_PACK    = 62464;              // 24,576 B (16 * 384 * 4 B, 0 mod 512)
    constexpr uint32_t OFF_LANES   = 87296;              // 1,280 B  (320 * 4 B, 256 mod 512)
    constexpr uint32_t OFF_MASKS   = 88832;              // 1,024 B  (16 * 64 B, 256 mod 512)
    constexpr uint32_t OFF_XRAW    = 90112;              // 3,840 B  (0 mod 512; fp16 uses 1,920 B)
    constexpr uint32_t OFF_XSOALO  = 92416;              // 1,536 B  (fp16 only, 256 mod 512)
    constexpr uint32_t OFF_XSOAHI  = 93952;              // 384 B    (fp16 only, 256 mod 512)
    constexpr uint32_t OFF_SOALO   = IS_HALF ? 94720 : 94976; // 0 mod 512 (fp16) / 256 mod 512 (fp32)
    constexpr uint32_t OFF_SOAHI   = 97792;              // 768 B    (fp16 only, 0 mod 512)
    constexpr uint32_t OFF_YRAW    = 99328;              // 512 B    (0 mod 512)
    constexpr uint32_t OFF_YCAST   = 100096;             // 512 B    (256 mod 512)
    constexpr uint32_t OFF_YBLOCKS = IS_HALF ? 100864 : 101120; // 1,536 B (0 / 256 mod 512)
    constexpr uint32_t OFF_QIDX    = 102912;             // 256 B    (0 mod 512)
    constexpr uint32_t OFF_RGB     = 103168;             // 256 B    (256 mod 512)
    constexpr uint32_t OFF_Q32     = 103680;             // 1,024 B  (256 mod 512)
    constexpr uint32_t OFF_OUT     = 104960;             // 4,096 B  (0 mod 512)
    constexpr uint32_t OFF_J32     = 256;                // 1,024 B  (256 mod 512)
    constexpr uint32_t OFF_SIGN    = 1536;               // 1,024 B  (0 mod 512)
    static_assert(OFF_OUT + 4096 <= 191 * 1024);

    auto *xGm = reinterpret_cast<__gm__ T *>(x);
    auto *yGm = reinterpret_cast<__gm__ T *>(y);
    auto *outGm = reinterpret_cast<__gm__ int64_t *>(out);

    auto *xRaw = reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(OFF_XRAW));
    auto *yRaw = reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(OFF_YRAW));

    // Cycle 0: preload tiling to D-cache + blind 32B-aligned DMA for x[0..256) and full-tile y.
    dc_preload(reinterpret_cast<__gm__ uint64_t *>(tiling), 0);
    set_mask_norm();
    copy_gm_to_ubuf(xRaw, xGm, 0, 1, static_cast<uint16_t>((X_PRE * 3 * sizeof(T)) >> 5), 0, 0);

    const uint32_t core = GetBlockIdx();
    const uint32_t blkNum = GetBlockNum();
    const bool fullTile = (core + 1u < blkNum);
    const uint32_t begin = core * ROWS;
    if (fullTile) {
        copy_gm_to_ubuf(yRaw, yGm + begin * 3, 0, 1, static_cast<uint16_t>((ROWS * 3 * sizeof(T)) >> 5), 0, 0);
        if constexpr (IS_HALF) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    // Seed 96B period-3 RGB (3 blocks) + lanes[0..7] while tiling preloads into D-cache.
    auto *rgb64 = reinterpret_cast<__ubuf__ uint64_t *>(static_cast<uintptr_t>(OFF_RGB));
    #pragma unroll
    for (uint32_t i = 0; i < 12; i += 3) {
        rgb64[i]     = 0x9249249249249249ULL;
        rgb64[i + 1] = 0x4924924924924924ULL;
        rgb64[i + 2] = 0x2492492492492492ULL;
    }
    auto *lane64 = reinterpret_cast<__ubuf__ uint64_t *>(static_cast<uintptr_t>(OFF_LANES));
    lane64[0] = 0x0000000100000000ULL;
    lane64[1] = 0x0000000300000002ULL;
    lane64[2] = 0x0000000500000004ULL;
    lane64[3] = 0x0000000700000006ULL;

    // Read preloaded tiling scalars and issue remaining x[256..n) (+ last-core y) right away.
    const auto &t = *reinterpret_cast<const __gm__ RadiusSmallTilingData *>(tiling);
    const uint32_t n = t.n;
    const uint32_t m = t.m;
    float r2 = t.r2;
    const uint32_t count = fullTile ? ROWS : (m - begin);

    const uint32_t tailN = n - X_PRE;
    const uint32_t tailBytes = tailN * 3u * static_cast<uint32_t>(sizeof(T));
    if (tailBytes) {
        if ((tailBytes & 31u) == 0u) {
            copy_gm_to_ubuf(xRaw + X_PRE * 3, xGm + X_PRE * 3, 0, 1, static_cast<uint16_t>(tailBytes >> 5), 0, 0);
        } else if ((tailBytes & 3u) == 0u) {
            copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t *>(xRaw + X_PRE * 3),
                                      reinterpret_cast<__gm__ uint32_t *>(xGm + X_PRE * 3),
                                      0, 1, tailBytes, 0, 0, 0, 0);
        } else {
            copy_gm_to_ubuf_align_b16(xRaw + X_PRE * 3, xGm + X_PRE * 3, 0, 1, tailBytes, 0, 0, 0, 0);
        }
    }
    if (!fullTile) {
        const uint32_t yBytes = count * 3u * static_cast<uint32_t>(sizeof(T));
        if ((yBytes & 31u) == 0u) {
            copy_gm_to_ubuf(yRaw, yGm + begin * 3, 0, 1, static_cast<uint16_t>(yBytes >> 5), 0, 0);
        } else if ((yBytes & 3u) == 0u) {
            copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t *>(yRaw),
                                      reinterpret_cast<__gm__ uint32_t *>(yGm + begin * 3),
                                      0, 1, yBytes, 0, 0, 0, 0);
        } else {
            copy_gm_to_ubuf_align_b16(yRaw, yGm + begin * 3, 0, 1, yBytes, 0, 0, 0, 0);
        }
        if constexpr (IS_HALF) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    if constexpr (IS_HALF) {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    } else {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    // Overlap rgb expansion (96->192B), lanes[8..319], qIdx, q32, pack=-1 with MTE2.
    auto *lanes = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uintptr_t>(OFF_LANES));
    auto *qIdx  = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uintptr_t>(OFF_QIDX));
    auto *rgb32 = reinterpret_cast<__ubuf__ uint32_t *>(static_cast<uintptr_t>(OFF_RGB));
    auto *pack  = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uintptr_t>(OFF_PACK));
    auto *q32   = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uintptr_t>(OFF_Q32));

    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    copy_ubuf_to_ubuf(rgb32 + 24, rgb32, 0, 1, 3, 0, 0);
    set_vector_mask(0, 0xFFULL);
    #pragma clang loop unroll(disable)
    for (int32_t s = 8; s < 64; s += 8) {
        vadds(lanes + s, lanes, s, 1, 1, 1, 8, 8);
    }
    set_vector_mask(0, (1ull << K) - 1ull);
    vector_dup(pack, int32_t(-1), static_cast<uint8_t>(count), 1, 1, static_cast<uint8_t>(PACK_STRIDE >> 3), 0);
    pipe_barrier(PIPE_V);

    set_vector_mask(0, ~0ull);
    vadds(lanes + 64,  lanes, 64,  1, 1, 1, 8, 8);
    vadds(lanes + 128, lanes, 128, 1, 1, 1, 8, 8);
    vadds(lanes + 192, lanes, 192, 1, 1, 1, 8, 8);
    vadds(lanes + 256, lanes, 256, 1, 1, 1, 8, 8);
    vadds(qIdx, lanes, static_cast<int32_t>(begin), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    const uint8_t qBrcRep = static_cast<uint8_t>((count + 7u) >> 3);
    set_vector_mask(~0ull, ~0ull);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(q32),
          reinterpret_cast<__ubuf__ uint32_t *>(qIdx), 2, 16, qBrcRep);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(q32 + 8),
          reinterpret_cast<__ubuf__ uint32_t *>(qIdx), 2, 16, qBrcRep);

    auto *soaLo = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(OFF_SOALO));
    auto *yBlocks = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(OFF_YBLOCKS));
    const uint8_t yBrcRep = static_cast<uint8_t>((count * 3u + 7u) >> 3);
    const uint32_t plane = count * WIDTH;
    const uint32_t planeStride = (plane + 127u) & ~127u;
    auto *d0 = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(OFF_DIFF));
    auto *d1 = d0 + planeStride + 64u;
    auto *d2 = d0 + 2u * planeStride + 64u;
    const uint8_t repCount = static_cast<uint8_t>(count);
    const uint8_t repPlane = static_cast<uint8_t>(plane >> 6);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if constexpr (IS_HALF) {
        auto *yF = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(OFF_YCAST));
        auto *xSoaLo = reinterpret_cast<__ubuf__ half *>(static_cast<uintptr_t>(OFF_XSOALO));
        auto *a16 = reinterpret_cast<__ubuf__ uint16_t *>(xRaw);
        auto *b16 = reinterpret_cast<__ubuf__ uint16_t *>(xSoaLo);
        auto *pat16 = reinterpret_cast<__ubuf__ uint16_t *>(rgb32);
        set_vector_mask(0, ~0ull);
        vconv_f162f32(yF, reinterpret_cast<__ubuf__ half *>(yRaw),
                      static_cast<uint8_t>((count * 3u + 63u) >> 6), 1, 1, 8, 4);
        set_mask_count();
        set_vector_mask(0, 3u * X_PRE);
        vreducev2(b16,             a16, pat16,      1, 1, 0, 8, 0);
        vreducev2(b16 + X_PRE,     a16, pat16 + 32, 1, 1, 0, 8, 0);
        vreducev2(b16 + 2 * X_PRE, a16, pat16 + 16, 1, 1, 0, 8, 0);
        set_mask_norm();
        pipe_barrier(PIPE_V);
        set_vector_mask(~0ull, ~0ull);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(yBlocks),
              reinterpret_cast<__ubuf__ uint32_t *>(yF), 1, 8, yBrcRep);
        set_vector_mask(0, ~0ull);
        vconv_f162f32(soaLo, xSoaLo, 12, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);

        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 4; ++r) {
            const uint32_t col = r * 64u;
            vsub(d0 + col, soaLo + col,             yBlocks,      repCount, 1, 1, 0, 40, 0, 3);
            vsub(d1 + col, soaLo + X_PRE + col,     yBlocks + 8,  repCount, 1, 1, 0, 40, 0, 3);
            vsub(d2 + col, soaLo + 2 * X_PRE + col, yBlocks + 16, repCount, 1, 1, 0, 40, 0, 3);
        }

        auto *soaHi = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(OFF_SOAHI));
        auto *xSoaHi = reinterpret_cast<__ubuf__ half *>(static_cast<uintptr_t>(OFF_XSOAHI));
        auto *a16Hi = reinterpret_cast<__ubuf__ uint16_t *>(xRaw + X_PRE * 3);
        auto *b16Hi = reinterpret_cast<__ubuf__ uint16_t *>(xSoaHi);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        set_mask_count();
        set_vector_mask(0, 3u * tailN);
        vreducev2(b16Hi,       a16Hi, pat16,      1, 1, 0, 8, 0);
        vreducev2(b16Hi + 64,  a16Hi, pat16 + 32, 1, 1, 0, 8, 0);
        vreducev2(b16Hi + 128, a16Hi, pat16 + 16, 1, 1, 0, 8, 0);
        set_mask_norm();
        pipe_barrier(PIPE_V);
        set_vector_mask(0, ~0ull);
        vconv_f162f32(soaHi, xSoaHi, 3, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);

        vsub(d0 + X_PRE, soaHi,       yBlocks,      repCount, 1, 1, 0, 40, 0, 3);
        vsub(d1 + X_PRE, soaHi + 64,  yBlocks + 8,  repCount, 1, 1, 0, 40, 0, 3);
        vsub(d2 + X_PRE, soaHi + 128, yBlocks + 16, repCount, 1, 1, 0, 40, 0, 3);
        pipe_barrier(PIPE_V);

        vmul(d0, d0, d0, repPlane, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(d0, d1, d1, repPlane, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(d0, d2, d2, repPlane, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        auto *a32 = reinterpret_cast<__ubuf__ uint32_t *>(xRaw);
        auto *b32 = reinterpret_cast<__ubuf__ uint32_t *>(soaLo);
        set_vector_mask(~0ull, ~0ull);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(yBlocks),
              reinterpret_cast<__ubuf__ uint32_t *>(yRaw), 1, 8, yBrcRep);
        set_mask_count();
        set_vector_mask(0, 3u * n);
        vreducev2(b32,             a32, rgb32,      1, 1, 0, 8, 0);
        vreducev2(b32 + WIDTH,     a32, rgb32 + 16, 1, 1, 0, 8, 0);
        vreducev2(b32 + 2 * WIDTH, a32, rgb32 + 8,  1, 1, 0, 8, 0);
        set_mask_norm();
        pipe_barrier(PIPE_V);

        set_vector_mask(0, ~0ull);
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < 5; ++r) {
            const uint32_t col = r * 64u;
            vsub(d0 + col, soaLo + col,             yBlocks,      repCount, 1, 1, 0, 40, 0, 3);
            vsub(d1 + col, soaLo + WIDTH + col,     yBlocks + 8,  repCount, 1, 1, 0, 40, 0, 3);
            vsub(d2 + col, soaLo + 2 * WIDTH + col, yBlocks + 16, repCount, 1, 1, 0, 40, 0, 3);
        }
        pipe_barrier(PIPE_V);

        vmul(d0, d0, d0, repPlane, 1, 1, 1, 8, 8, 8);
        vmul(d1, d1, d1, repPlane, 1, 1, 1, 8, 8, 8);
        vmul(d2, d2, d2, repPlane, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vadd(d0, d0, d1, repPlane, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vadd(d0, d0, d2, repPlane, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    auto *maskB = reinterpret_cast<__ubuf__ uint8_t *>(static_cast<uintptr_t>(OFF_MASKS));
    #pragma clang loop unroll(disable)
    for (uint32_t q = 0; q < count; ++q) {
        vcmpvs_le(maskB + q * 64u, d0 + q * WIDTH, r2, 5, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);

    // Compact hit indices (j) per query into bank-conflict-free pack rows (stride 384).
    auto *packU = reinterpret_cast<__ubuf__ uint32_t *>(pack);
    auto *laneU = reinterpret_cast<__ubuf__ uint32_t *>(lanes);
    auto *maskU = reinterpret_cast<__ubuf__ uint32_t *>(maskB);
    set_mask_count();
    set_vector_mask(0, n);
    #pragma clang loop unroll(disable)
    for (uint32_t q = 0; q < count; ++q) {
        vreducev2(packU + q * PACK_STRIDE, laneU, maskU + q * 16u, 1, 1, 0, 8, 0);
    }
    set_mask_norm();
    pipe_barrier(PIPE_V);

    // Extract first K=16 hits/query and pack (outQ, outJ) as int64.
    auto *j32  = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uintptr_t>(OFF_J32));
    auto *sign = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uintptr_t>(OFF_SIGN));
    const uint32_t totalSlots = count * K;
    const uint32_t rowStrideSlots = ((count + 1u) & ~1u) * K;
    auto *outQ = reinterpret_cast<__ubuf__ int64_t *>(static_cast<uintptr_t>(OFF_OUT));
    auto *outJ = outQ + rowStrideSlots;

    copy_ubuf_to_ubuf(j32, pack, 0, static_cast<uint16_t>(count), 2, static_cast<uint16_t>((PACK_STRIDE - K) >> 3), 0);
    pipe_barrier(PIPE_V);

    const uint8_t rep32 = static_cast<uint8_t>((totalSlots + 63u) >> 6);
    const uint8_t rep64 = static_cast<uint8_t>((totalSlots + 31u) >> 5);
    set_vector_mask(0, ~0ull);
    vmins(sign, j32, int32_t(0), rep32, 1, 1, 8, 8);
    set_vector_mask(0, 0xffffffffull);
    vconv_s322s64(outJ, j32, rep64, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    set_vector_mask(~0ull, ~0ull);
    vor(reinterpret_cast<__ubuf__ uint16_t *>(q32),
        reinterpret_cast<__ubuf__ uint16_t *>(q32),
        reinterpret_cast<__ubuf__ uint16_t *>(sign),
        rep32, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    set_vector_mask(0, 0xffffffffull);
    vconv_s322s64(outQ, q32, rep64, 1, 1, 8, 4);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    // Single 2D aligned 128B-granularity MTE3 store for both output rows.
    const uint16_t burstBlk = static_cast<uint16_t>(count * 4u);
    const uint16_t srcGapBlk = static_cast<uint16_t>((count & 1u) ? 4u : 0u);
    const uint16_t dstGapBlk = static_cast<uint16_t>((m - count) * 4u);
    copy_ubuf_to_gm(outGm + static_cast<int64_t>(begin) * K, outQ, 0, 2, burstBlk, srcGapBlk, dstGapBlk);
}
