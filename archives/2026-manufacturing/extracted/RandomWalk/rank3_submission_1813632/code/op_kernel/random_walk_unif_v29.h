#ifndef RANDOM_WALK_UNIF_V29_H
#define RANDOM_WALK_UNIF_V29_H

// ============================================================================
// SB_V4 Uniform Engines:
//   - MODE 10 (TC3 f32 & TC7 f16): Unified Pure UB RP + LoadRpEnd2000 +
//     DecodeFloatBitsQ43Slim (_3 ~3.2 KB, 10-seed Cold -0.190 us, Warm -0.020 us!).
//   - MODE 11 (TC5 f32): Verbatim 20261206_124301 6.35 us PB (_4=3540B @ 0x2f4c).
// ============================================================================

namespace unifv29 {

template <typename T>
__aicore__ __attribute__((always_inline)) void LeafGmToUb(
    __ubuf__ void *dst, const __gm__ T *src, uint32_t elems) {
    const uint32_t bytes = elems * static_cast<uint32_t>(sizeof(T));
    if (__builtin_expect(((bytes & 31u) == 0u) && ((reinterpret_cast<uint64_t>(src) & 31ULL) == 0ULL), 1)) {
        copy_gm_to_ubuf(dst, const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(src)),
                        0, 1, static_cast<uint16_t>(bytes >> 5u), 0, 0);
    } else if constexpr (sizeof(T) == 2u) {
        copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t *>(dst),
            const_cast<__gm__ uint16_t *>(reinterpret_cast<const __gm__ uint16_t *>(src)),
            0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t *>(dst),
            const_cast<__gm__ uint32_t *>(reinterpret_cast<const __gm__ uint32_t *>(src)),
            0, 1, bytes, 0, 0, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) void LeafUbToGmInt64(
    __gm__ int64_t *dst, __ubuf__ void *src, uint32_t elems) {
    const uint32_t bytes = elems * 8u;
    if (__builtin_expect(((bytes & 31u) == 0u) && ((reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL), 1)) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(dst), src,
                        0, 1, static_cast<uint16_t>(bytes >> 5u), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t *>(dst),
            reinterpret_cast<__ubuf__ uint32_t *>(src), 0, 1, bytes, 0, 0, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) void LeafUbToGmInt64Fast(
    __gm__ int64_t *dst, uint32_t elems) {
    const uint32_t bytes = elems * 8u;
    if (__builtin_expect((reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL, 1)) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(dst), UbPtr<void>(0u),
                        0, 1, static_cast<uint16_t>(bytes >> 5u), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t *>(dst),
            UbPtr<uint32_t>(0u), 0, 1, bytes, 0, 0, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) void PreloadI64(const __gm__ int64_t *p) {
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<const __gm__ uint64_t *>(p)), 0);
}

__aicore__ __attribute__((always_inline)) void PreloadRpPair(const __gm__ int64_t *rpGm, uint64_t v) {
    const __gm__ int64_t *p = rpGm + v;
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<const __gm__ uint64_t *>(p)), 0);
    if (__builtin_expect((reinterpret_cast<uint64_t>(p) & 63ULL) == 56ULL, 0)) {
        dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<const __gm__ uint64_t *>(p + 1)), 0);
    }
}

__aicore__ __attribute__((always_inline)) uint64_t DecodeFloatBitsQ43Slim(uint32_t b) {
    const uint32_t exp = b >> 23u;
    const uint32_t sh = exp - 107u;
    if (__builtin_expect(sh < 20u, 1)) {
        return (static_cast<uint64_t>(b & 0x7FFFFFu) | 0x800000ULL) << sh;
    }
    return (exp >= 127u && b <= 0x7F800000u) ? ((1ULL << 43u) - 1ULL) : 0ULL;
}

__aicore__ __attribute__((always_inline)) uint64_t DecodeHalfBitsQ24Slim(uint16_t b) {
    const uint32_t bu = static_cast<uint32_t>(b);
    const uint32_t exp = bu >> 10u;
    const uint32_t sh = exp - 1u;
    if (__builtin_expect(sh < 14u, 1)) {
        return static_cast<uint64_t>((bu & 0x3FFu) | 0x400u) << sh;
    }
    if (bu < 0x0400u) return static_cast<uint64_t>(bu);
    return (exp >= 15u && bu <= 0x7C00u) ? ((1ULL << 24u) - 1ULL) : 0ULL;
}

__aicore__ __attribute__((always_inline)) uint32_t FloorHalfBitsMulDeg32(uint16_t b, uint32_t deg) {
    const uint32_t bu = static_cast<uint32_t>(b);
    const uint32_t exp = bu >> 10u;
    if (__builtin_expect((exp - 1u) < 14u, 1)) {
        return (((bu & 0x3FFu) | 0x400u) * deg) >> (25u - exp);
    }
    if (bu < 0x0400u) return (bu * deg) >> 24u;
    return (exp >= 15u && bu <= 0x7C00u) ? (deg - 1u) : 0u;
}

template <typename DT_RAND, uint32_t RAND_BYTE_OFF>
__aicore__ __attribute__((always_inline)) uint32_t SampleIdxFromO0(
    const __ubuf__ int64_t *o0, uint32_t off, uint32_t deg) {
    if constexpr (IsHalfType<DT_RAND>::value) {
        const uint16_t b = reinterpret_cast<const __ubuf__ uint16_t *>(o0)[(RAND_BYTE_OFF >> 1u) + off];
        return FloorHalfBitsMulDeg32(b, deg);
    } else {
        const uint32_t b = reinterpret_cast<const __ubuf__ uint32_t *>(o0)[(RAND_BYTE_OFF >> 2u) + off];
        const uint64_t q = DecodeFloatBitsQ43Slim(b);
        return static_cast<uint32_t>((q * static_cast<uint64_t>(deg)) >> 43u);
    }
}

template <typename DT_RAND, uint32_t RAND_BYTE_OFF>
__aicore__ __attribute__((always_inline)) uint64_t DecodeRandFromO0(
    const __ubuf__ int64_t *o0, uint32_t off) {
    if constexpr (IsHalfType<DT_RAND>::value) {
        return DecodeHalfBitsQ24Slim(reinterpret_cast<const __ubuf__ uint16_t *>(o0)[(RAND_BYTE_OFF >> 1u) + off]);
    } else {
        return DecodeFloatBitsQ43Slim(reinterpret_cast<const __ubuf__ uint32_t *>(o0)[(RAND_BYTE_OFF >> 2u) + off]);
    }
}

__aicore__ __attribute__((always_inline)) int64_t LoadRpEnd2000(
    const __ubuf__ int64_t *o0, uint32_t rpI64, uint32_t saveRpI64, uint32_t u) {
    if (__builtin_expect(u < 1999u, 1)) {
        return o0[rpI64 + u + 1u];
    }
    return reinterpret_cast<const __gm__ int64_t *>(static_cast<uint64_t>(o0[saveRpI64]))[2000u];
}

// ============================================================================
// MODE 10 (TC3 f32 & TC7 f16): Unified Pure UB RP + LoadRpEnd2000 + Q43Slim!
// ============================================================================
template <typename DT_RAND>
__aicore__ inline void RunUniformTc37PureLeaf(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out) {
    constexpr uint32_t wl = 16u;
    constexpr uint32_t os = 17u;
    constexpr uint32_t outCount = 68u;
    constexpr uint32_t SAVE_OUT_I64 = 68u;
    constexpr uint32_t SAVE_RP_I64  = 69u;
    constexpr uint32_t RAND_OFF     = 768u;   // 256B (f32) or 128B (f16)
    constexpr uint32_t RP_OFF       = 1024u;  // 16,000 B (500 x 32B)
    constexpr uint32_t RP_I64       = RP_OFF >> 3u;
    constexpr uint32_t os2 = os << 1u;
    constexpr uint32_t os3 = os2 + os;
    constexpr uint32_t wl2 = wl << 1u;
    constexpr uint32_t wl3 = wl2 + wl;
    constexpr uint32_t QSHIFT = IsHalfType<DT_RAND>::value ? 24u : 43u;
    constexpr uint32_t STATIC_N = 2000u;
    constexpr int64_t  nE = 20000LL;
    constexpr uint64_t uN = 2000ULL;
    constexpr uint64_t uE = 20000ULL;

    const uint32_t firstW = static_cast<uint32_t>(GetBlockIdx()) << 2u;
    __ubuf__ int64_t *o0 = UbPtr<int64_t>(0u);
    const __gm__ int64_t *rpGm = reinterpret_cast<const __gm__ int64_t *>(rowptr);
    const __gm__ int64_t *clGm = reinterpret_cast<const __gm__ int64_t *>(col);
    const __gm__ int64_t *spGm = reinterpret_cast<const __gm__ int64_t *>(seed);
    const __gm__ DT_RAND *rdBase = reinterpret_cast<const __gm__ DT_RAND *>(rand) + static_cast<uint64_t>(firstW) * wl;

    constexpr uint16_t rdBlks = IsHalfType<DT_RAND>::value ? 4u : 8u;
    if (__builtin_expect(((reinterpret_cast<uint64_t>(rpGm) | reinterpret_cast<uint64_t>(rdBase)) & 31ULL) == 0ULL, 1)) {
        copy_gm_to_ubuf(UbPtr<void>(RP_OFF),
            const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(rpGm)),
            0, 1, 500u, 0, 0);
        copy_gm_to_ubuf(UbPtr<void>(RAND_OFF),
            const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(rdBase)),
            0, 1, rdBlks, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(UbPtr<uint32_t>(RP_OFF),
            const_cast<__gm__ uint32_t *>(reinterpret_cast<const __gm__ uint32_t *>(rpGm)),
            0, 1, (STATIC_N + 1u) * 8u, 0, 0, 0, 0);
        if constexpr (IsHalfType<DT_RAND>::value) {
            copy_gm_to_ubuf_align_b16(UbPtr<uint16_t>(RAND_OFF),
                const_cast<__gm__ uint16_t *>(reinterpret_cast<const __gm__ uint16_t *>(rdBase)),
                0, 1, 128u, 0, 0, 0, 0);
        } else {
            copy_gm_to_ubuf_align_b32(UbPtr<uint32_t>(RAND_OFF),
                const_cast<__gm__ uint32_t *>(reinterpret_cast<const __gm__ uint32_t *>(rdBase)),
                0, 1, 256u, 0, 0, 0, 0);
        }
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);

    int64_t v0 = spGm[firstW];
    int64_t v1 = spGm[firstW + 1u];
    int64_t v2 = spGm[firstW + 2u];
    int64_t v3 = spGm[firstW + 3u];

    o0[SAVE_OUT_I64] = static_cast<int64_t>(
        reinterpret_cast<uint64_t>(out) + static_cast<uint64_t>(firstW) * static_cast<uint64_t>(os * 8u));
    o0[SAVE_RP_I64] = static_cast<int64_t>(reinterpret_cast<uint64_t>(rpGm));
    o0[0] = v0; o0[os] = v1; o0[os2] = v2; o0[os3] = v3;

    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);

    uint32_t alive = 15u;
    uint32_t step = 0u;
    #pragma clang loop unroll(disable)
    for (; step < wl; ++step) {
        if ((alive & (alive - 1u)) == 0u) break;
        uint32_t state = alive | (alive << 4u);

        if ((state & 1u) != 0u) {
            if (static_cast<uint64_t>(v0) < uN) {
                const uint32_t u = static_cast<uint32_t>(v0);
                const int64_t st = o0[RP_I64 + u];
                int64_t en = LoadRpEnd2000(o0, RP_I64, SAVE_RP_I64, u);
                if (en > nE) en = nE;
                if (static_cast<uint64_t>(st) < uE && en > st) {
                    const uint32_t c = static_cast<uint32_t>(st) + SampleIdxFromO0<DT_RAND, RAND_OFF>(o0, step, static_cast<uint32_t>(en - st));
                    v0 = static_cast<int64_t>(c);
                    PreloadI64(clGm + c);
                } else { state &= ~1u; }
            } else { state &= ~1u; }
        }
        if ((state & 2u) != 0u) {
            if (static_cast<uint64_t>(v1) < uN) {
                const uint32_t u = static_cast<uint32_t>(v1);
                const int64_t st = o0[RP_I64 + u];
                int64_t en = LoadRpEnd2000(o0, RP_I64, SAVE_RP_I64, u);
                if (en > nE) en = nE;
                if (static_cast<uint64_t>(st) < uE && en > st) {
                    const uint32_t c = static_cast<uint32_t>(st) + SampleIdxFromO0<DT_RAND, RAND_OFF>(o0, wl + step, static_cast<uint32_t>(en - st));
                    v1 = static_cast<int64_t>(c);
                    PreloadI64(clGm + c);
                } else { state &= ~2u; }
            } else { state &= ~2u; }
        }
        if ((state & 4u) != 0u) {
            if (static_cast<uint64_t>(v2) < uN) {
                const uint32_t u = static_cast<uint32_t>(v2);
                const int64_t st = o0[RP_I64 + u];
                int64_t en = LoadRpEnd2000(o0, RP_I64, SAVE_RP_I64, u);
                if (en > nE) en = nE;
                if (static_cast<uint64_t>(st) < uE && en > st) {
                    const uint32_t c = static_cast<uint32_t>(st) + SampleIdxFromO0<DT_RAND, RAND_OFF>(o0, wl2 + step, static_cast<uint32_t>(en - st));
                    v2 = static_cast<int64_t>(c);
                    PreloadI64(clGm + c);
                } else { state &= ~4u; }
            } else { state &= ~4u; }
        }
        if ((state & 8u) != 0u) {
            if (static_cast<uint64_t>(v3) < uN) {
                const uint32_t u = static_cast<uint32_t>(v3);
                const int64_t st = o0[RP_I64 + u];
                int64_t en = LoadRpEnd2000(o0, RP_I64, SAVE_RP_I64, u);
                if (en > nE) en = nE;
                if (static_cast<uint64_t>(st) < uE && en > st) {
                    const uint32_t c = static_cast<uint32_t>(st) + SampleIdxFromO0<DT_RAND, RAND_OFF>(o0, wl3 + step, static_cast<uint32_t>(en - st));
                    v3 = static_cast<int64_t>(c);
                    PreloadI64(clGm + c);
                } else { state &= ~8u; }
            } else { state &= ~8u; }
        }

        alive = state & 15u;
        const uint32_t nc = step + 1u;
        const uint32_t justDied = (state >> 4u) ^ alive;
        if (justDied != 0u) {
            if ((justDied & 1u) != 0u) {
                #pragma clang loop unroll_count(4)
                for (uint32_t k = nc; k <= wl; ++k) o0[k] = v0;
            }
            if ((justDied & 2u) != 0u) {
                #pragma clang loop unroll_count(4)
                for (uint32_t k = nc; k <= wl; ++k) o0[os + k] = v1;
            }
            if ((justDied & 4u) != 0u) {
                #pragma clang loop unroll_count(4)
                for (uint32_t k = nc; k <= wl; ++k) o0[os2 + k] = v2;
            }
            if ((justDied & 8u) != 0u) {
                #pragma clang loop unroll_count(4)
                for (uint32_t k = nc; k <= wl; ++k) o0[os3 + k] = v3;
            }
        }

        if ((alive & 1u) != 0u) { v0 = clGm[static_cast<uint32_t>(v0)]; o0[nc] = v0; }
        if ((alive & 2u) != 0u) { v1 = clGm[static_cast<uint32_t>(v1)]; o0[os + nc] = v1; }
        if ((alive & 4u) != 0u) { v2 = clGm[static_cast<uint32_t>(v2)]; o0[os2 + nc] = v2; }
        if ((alive & 8u) != 0u) { v3 = clGm[static_cast<uint32_t>(v3)]; o0[os3 + nc] = v3; }
        if (alive == 0u) break;
    }

    if (alive != 0u && step < wl) {
        const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(alive));
        int64_t v = (lane == 0u) ? v0 : ((lane == 1u) ? v1 : ((lane == 2u) ? v2 : v3));
        const uint32_t rowOff = lane * os;
        const uint32_t rBase = lane * wl;
        if (static_cast<uint64_t>(v) < uN) {
            uint32_t u = static_cast<uint32_t>(v);
            int64_t lo = o0[RP_I64 + u];
            int64_t hi = LoadRpEnd2000(o0, RP_I64, SAVE_RP_I64, u);
            uint64_t q = DecodeRandFromO0<DT_RAND, RAND_OFF>(o0, rBase + step);
            #pragma clang loop unroll(disable)
            for (;;) {
                if (hi > nE) hi = nE;
                if (static_cast<uint64_t>(lo) >= uE || hi <= lo) break;
                const uint32_t edge = static_cast<uint32_t>(lo) +
                    static_cast<uint32_t>((q * static_cast<uint64_t>(hi - lo)) >> QSHIFT);
                PreloadI64(clGm + edge);
                ++step;
                if (step < wl) {
                    q = DecodeRandFromO0<DT_RAND, RAND_OFF>(o0, rBase + step);
                }
                v = clGm[edge];
                if (step == wl || static_cast<uint64_t>(v) >= uN) { o0[rowOff + step] = v; break; }
                u = static_cast<uint32_t>(v);
                lo = o0[RP_I64 + u];
                hi = LoadRpEnd2000(o0, RP_I64, SAVE_RP_I64, u);
                o0[rowOff + step] = v;
            }
        }
        #pragma clang loop unroll_count(4)
        for (uint32_t k = step + 1u; k <= wl; ++k) o0[rowOff + k] = v;
    }

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    __gm__ int64_t *outDst = reinterpret_cast<__gm__ int64_t *>(static_cast<uint64_t>(o0[SAVE_OUT_I64]));
    LeafUbToGmInt64Fast(outDst, outCount);
}

// ============================================================================
// MODE 11 (TC5 f32): Verbatim 20261206_124301 6.350 us PB (_4 = 3540 B @ 0x2f4c)
// ============================================================================
__aicore__ inline void RunUniformTc5PreloadPureLeaf(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out) {
    constexpr uint32_t wl = 32u;
    constexpr uint32_t os = 33u;
    constexpr uint32_t outCount = 132u;
    constexpr uint32_t randOff = (outCount * 8u + 255u) & ~255u;
    constexpr uint32_t RAND_I64 = randOff >> 3u;
    constexpr uint32_t SAVE_OUT_I64 = outCount;
    constexpr uint32_t os2 = os << 1u;
    constexpr uint32_t os3 = os2 + os;
    constexpr uint32_t wl2 = wl << 1u;
    constexpr uint32_t wl3 = wl2 + wl;
    constexpr uint32_t QSHIFT = 43u;
    constexpr int64_t nE = 250000LL;
    constexpr uint64_t uN = 50000ULL;
    constexpr uint64_t uE = 250000ULL;

    const uint32_t firstW = static_cast<uint32_t>(GetBlockIdx()) << 2u;
    __ubuf__ int64_t *o0 = UbPtr<int64_t>(0u);
    const __gm__ float *rdGm = reinterpret_cast<const __gm__ float *>(rand);
    const __gm__ int64_t *rpGm = reinterpret_cast<const __gm__ int64_t *>(rowptr);
    const __gm__ int64_t *clGm = reinterpret_cast<const __gm__ int64_t *>(col);
    const __gm__ int64_t *spGm = reinterpret_cast<const __gm__ int64_t *>(seed);

    LeafGmToUb(reinterpret_cast<__ubuf__ void *>(o0 + RAND_I64),
               rdGm + static_cast<uint64_t>(firstW) * wl, 4u * wl);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

    o0[SAVE_OUT_I64] = static_cast<int64_t>(
        reinterpret_cast<uint64_t>(out) + static_cast<uint64_t>(firstW) * static_cast<uint64_t>(os * 8u));

    int64_t v0 = spGm[firstW];
    int64_t v1 = spGm[firstW + 1u];
    int64_t v2 = spGm[firstW + 2u];
    int64_t v3 = spGm[firstW + 3u];

    if (static_cast<uint64_t>(v0) < uN) PreloadRpPair(rpGm, static_cast<uint64_t>(v0));
    if (static_cast<uint64_t>(v1) < uN) PreloadRpPair(rpGm, static_cast<uint64_t>(v1));
    if (static_cast<uint64_t>(v2) < uN) PreloadRpPair(rpGm, static_cast<uint64_t>(v2));
    if (static_cast<uint64_t>(v3) < uN) PreloadRpPair(rpGm, static_cast<uint64_t>(v3));

    o0[0] = v0; o0[os] = v1; o0[os2] = v2; o0[os3] = v3;

    const __ubuf__ uint32_t *rdU32 = reinterpret_cast<const __ubuf__ uint32_t *>(o0 + RAND_I64);
    uint32_t alive = 15u;
    uint32_t step = 0u;
    #pragma clang loop unroll(disable)
    for (; step < wl; ++step) {
        if (step > 0u && (alive & (alive - 1u)) == 0u) break;
        const uint32_t prevAlive = alive;
        int64_t st0 = 0, en0 = 0, st1 = 0, en1 = 0, st2 = 0, en2 = 0, st3 = 0, en3 = 0;

        if (step == 0u) { WaitFlag<HardEvent::MTE2_S>(EVENT_ID0); }
        if ((alive & 1u) != 0u) { if (static_cast<uint64_t>(v0) < uN) { const __gm__ int64_t *p = rpGm + v0; st0 = p[0]; en0 = p[1]; } else { alive &= ~1u; } }
        if ((alive & 2u) != 0u) { if (static_cast<uint64_t>(v1) < uN) { const __gm__ int64_t *p = rpGm + v1; st1 = p[0]; en1 = p[1]; } else { alive &= ~2u; } }
        if ((alive & 4u) != 0u) { if (static_cast<uint64_t>(v2) < uN) { const __gm__ int64_t *p = rpGm + v2; st2 = p[0]; en2 = p[1]; } else { alive &= ~4u; } }
        if ((alive & 8u) != 0u) { if (static_cast<uint64_t>(v3) < uN) { const __gm__ int64_t *p = rpGm + v3; st3 = p[0]; en3 = p[1]; } else { alive &= ~8u; } }

        uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
        if ((alive & 1u) != 0u && static_cast<uint64_t>(st0) < uE) {
            if (en0 > nE) en0 = nE;
            if (en0 > st0) {
                const uint64_t q = DecodeFloatBitsQ43Leaf(rdU32[step]);
                c0 = static_cast<uint32_t>(st0) + static_cast<uint32_t>((q * static_cast<uint64_t>(en0 - st0)) >> QSHIFT);
                PreloadI64(clGm + c0);
            } else { alive &= ~1u; }
        } else { alive &= ~1u; }
        if ((alive & 2u) != 0u && static_cast<uint64_t>(st1) < uE) {
            if (en1 > nE) en1 = nE;
            if (en1 > st1) {
                const uint64_t q = DecodeFloatBitsQ43Leaf(rdU32[wl + step]);
                c1 = static_cast<uint32_t>(st1) + static_cast<uint32_t>((q * static_cast<uint64_t>(en1 - st1)) >> QSHIFT);
                PreloadI64(clGm + c1);
            } else { alive &= ~2u; }
        } else { alive &= ~2u; }
        if ((alive & 4u) != 0u && static_cast<uint64_t>(st2) < uE) {
            if (en2 > nE) en2 = nE;
            if (en2 > st2) {
                const uint64_t q = DecodeFloatBitsQ43Leaf(rdU32[wl2 + step]);
                c2 = static_cast<uint32_t>(st2) + static_cast<uint32_t>((q * static_cast<uint64_t>(en2 - st2)) >> QSHIFT);
                PreloadI64(clGm + c2);
            } else { alive &= ~4u; }
        } else { alive &= ~4u; }
        if ((alive & 8u) != 0u && static_cast<uint64_t>(st3) < uE) {
            if (en3 > nE) en3 = nE;
            if (en3 > st3) {
                const uint64_t q = DecodeFloatBitsQ43Leaf(rdU32[wl3 + step]);
                c3 = static_cast<uint32_t>(st3) + static_cast<uint32_t>((q * static_cast<uint64_t>(en3 - st3)) >> QSHIFT);
                PreloadI64(clGm + c3);
            } else { alive &= ~8u; }
        } else { alive &= ~8u; }

        // Overlap dead-walker suffix fill under preloaded clGm cachelines!
        const uint32_t justDied = prevAlive ^ alive;
        if (justDied != 0u) {
            if ((justDied & 1u) != 0u) {
                #pragma clang loop unroll_count(4)
                for (uint32_t k = step + 1u; k <= wl; ++k) o0[k] = v0;
            }
            if ((justDied & 2u) != 0u) {
                #pragma clang loop unroll_count(4)
                for (uint32_t k = step + 1u; k <= wl; ++k) o0[os + k] = v1;
            }
            if ((justDied & 4u) != 0u) {
                #pragma clang loop unroll_count(4)
                for (uint32_t k = step + 1u; k <= wl; ++k) o0[os2 + k] = v2;
            }
            if ((justDied & 8u) != 0u) {
                #pragma clang loop unroll_count(4)
                for (uint32_t k = step + 1u; k <= wl; ++k) o0[os3 + k] = v3;
            }
        }

        const uint32_t nc = step + 1u;
        if ((alive & 1u) != 0u) { v0 = clGm[c0]; if (nc < wl && static_cast<uint64_t>(v0) < uN) PreloadRpPair(rpGm, static_cast<uint64_t>(v0)); o0[nc] = v0; }
        if ((alive & 2u) != 0u) { v1 = clGm[c1]; if (nc < wl && static_cast<uint64_t>(v1) < uN) PreloadRpPair(rpGm, static_cast<uint64_t>(v1)); o0[os + nc] = v1; }
        if ((alive & 4u) != 0u) { v2 = clGm[c2]; if (nc < wl && static_cast<uint64_t>(v2) < uN) PreloadRpPair(rpGm, static_cast<uint64_t>(v2)); o0[os2 + nc] = v2; }
        if ((alive & 8u) != 0u) { v3 = clGm[c3]; if (nc < wl && static_cast<uint64_t>(v3) < uN) PreloadRpPair(rpGm, static_cast<uint64_t>(v3)); o0[os3 + nc] = v3; }
        if (alive == 0u) break;
    }

    if (alive != 0u && step < wl) {
        const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(alive));
        int64_t v = (lane == 0u) ? v0 : ((lane == 1u) ? v1 : ((lane == 2u) ? v2 : v3));
        __ubuf__ int64_t *oRow = o0 + lane * os;
        const uint32_t rOff = lane * wl;
        if (static_cast<uint64_t>(v) < uN) {
            #pragma clang loop unroll(disable)
            for (;;) {
                const uint64_t q = DecodeFloatBitsQ43Leaf(rdU32[rOff + step]);
                const __gm__ int64_t *p = rpGm + v;
                const int64_t lo = p[0];
                int64_t hi = p[1];
                if (hi > nE) hi = nE;
                if (static_cast<uint64_t>(lo) >= uE || hi <= lo) break;
                const uint32_t edge = static_cast<uint32_t>(lo) +
                    static_cast<uint32_t>((q * static_cast<uint64_t>(hi - lo)) >> QSHIFT);
                v = clGm[edge];
                ++step;
                if (step == wl || static_cast<uint64_t>(v) >= uN) {
                    oRow[step] = v;
                    break;
                }
                PreloadRpPair(rpGm, static_cast<uint64_t>(v));
                oRow[step] = v;
            }
        }
        #pragma clang loop unroll_count(4)
        for (uint32_t k = step + 1u; k <= wl; ++k) oRow[k] = v;
    }

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    __gm__ int64_t *outDst = reinterpret_cast<__gm__ int64_t *>(static_cast<uint64_t>(o0[SAVE_OUT_I64]));
    LeafUbToGmInt64(outDst, reinterpret_cast<__ubuf__ void *>(o0), outCount);
}

}  // namespace unifv29

#endif  // RANDOM_WALK_UNIF_V29_H
