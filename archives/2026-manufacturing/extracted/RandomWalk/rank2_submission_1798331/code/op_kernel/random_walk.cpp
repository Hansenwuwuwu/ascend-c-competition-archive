// Module 00_common.inl: Zero-Stack UB Primitives, DMA & Exact Bit-Level Math
#define K_MAX_SHAPE_DIM 0
#include <cstdint>
#include "kernel_operator.h"
#include "random_walk_tiling.h"
#include "tiling_key_random_walk.h"
#if !defined(__DAV_C220_CUBE__)
constexpr uint32_t kSafeUbBytes = 0x2DC00u;
constexpr uint64_t kF64OneBits = 0x3FF0000000000000ULL;
#define RW_STATIC_ASSERT_UB(END_B) static_assert((END_B) <= kSafeUbBytes, "UB > 0x2DC00")
#if defined(__CCE_AICORE__) && !defined(ASCENDC_CPU_DEBUG)
#define RW_ON_DEVICE 1
#define RW_KERNEL_EXIT_BARRIER() ((void)0)
#else
#define RW_ON_DEVICE 0
#define RW_KERNEL_EXIT_BARRIER() AscendC::PipeBarrier<PIPE_ALL>()
#endif
template <AscendC::HardEvent EV> static __aicore__ inline void SyncPipe(event_t id = EVENT_ID0) {
    AscendC::SetFlag<EV>(id);
    AscendC::WaitFlag<EV>(id);
}
template <AscendC::HardEvent EV> static __aicore__ inline void SyncSlot(bool is0) { is0 ? SyncPipe<EV>(EVENT_ID0) : SyncPipe<EV>(EVENT_ID1); }
template <AscendC::HardEvent EV> static __aicore__ inline void SetSlot(bool is0) { is0 ? AscendC::SetFlag<EV>(EVENT_ID0) : AscendC::SetFlag<EV>(EVENT_ID1); }
template <AscendC::HardEvent EV> static __aicore__ inline void WaitSlot(bool is0) { is0 ? AscendC::WaitFlag<EV>(EVENT_ID0) : AscendC::WaitFlag<EV>(EVENT_ID1); }
static __aicore__ inline uint64_t F16ExactIntU64(uint32_t h) {
    const uint32_t e = (h >> 10u) & 31u;
    return (e < 15u) ? 0ULL : static_cast<uint64_t>((0x400u | (h & 0x3FFu)) >> (25u - e));
}
#if RW_ON_DEVICE
template <typename T> static __aicore__ inline __ubuf__ T *UbPtr(uint32_t off) { return reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(off)); }
template <typename P> static __aicore__ inline void PrefetchLine(const __gm__ P *p) { dc_preload(reinterpret_cast<__gm__ uint64_t *>(reinterpret_cast<uint64_t>(p) & ~63ULL), 0LL); }
static __aicore__ inline void RawFill256B(uint32_t off, uint32_t val, uint8_t reps256) {
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(UbPtr<uint32_t>(off), val, reps256, 1, 1, 8, 0);
}
static __aicore__ inline void ZeroUbBytes32B(uint32_t off, uint32_t len) {
    for (uint32_t n64 = len >> 8u; n64 > 0u; ) {
        const uint32_t r = (n64 > 255u) ? 255u : n64;
        RawFill256B(off, 0u, static_cast<uint8_t>(r));
        off += r << 8u;
        n64 -= r;
    }
    const uint32_t rem = (len >> 2u) & 63u;
    if (rem > 0u) {
        set_vector_mask(0ULL, (1ULL << rem) - 1ULL);
        vector_dup(UbPtr<uint32_t>(off), 0u, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, ~0ULL);
    }
}
static __aicore__ inline void RawSetCmpMaskAddr(uint32_t cmpOff, uint32_t maskOff) {
    set_vector_mask(0ULL, 0xFFULL);
    vector_dup(UbPtr<uint32_t>(cmpOff), maskOff, 1, 1, 1, 8, 0);
    AscendC::PipeBarrier<PIPE_V>();
    set_cmpmask(UbPtr<uint32_t>(cmpOff));
    AscendC::PipeBarrier<PIPE_V>();
}
static __aicore__ inline void RawCopyGm2Ub32(uint32_t d, GM_ADDR s, uint32_t b) { if (b > 0u) copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(static_cast<uintptr_t>(d)), reinterpret_cast<__gm__ void *>(s), 0, 1, static_cast<uint16_t>(b >> 5u), 0, 0); }
static __aicore__ inline void RawCopyUb2Gm32(GM_ADDR d, uint32_t s, uint32_t b) { if (b > 0u) copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(d), reinterpret_cast<__ubuf__ void *>(static_cast<uintptr_t>(s)), 0, 1, static_cast<uint16_t>(b >> 5u), 0, 0); }
static __aicore__ inline void RawCopyGm2UbI64(uint32_t d, GM_ADDR s, int64_t n) { RawCopyGm2Ub32(d, s, static_cast<uint32_t>(((n + 3LL) >> 2) << 5)); }
static __aicore__ inline void SetMask(uint64_t hi, uint64_t lo) { set_vector_mask(hi, lo); }
static __aicore__ inline void SetMaskNormDev() { AscendC::SetMaskNorm(); }
static __aicore__ inline void RawOrU16(uint32_t d, uint32_t s0, uint32_t s1, uint32_t, uint8_t reps) { vor(UbPtr<uint16_t>(d), UbPtr<uint16_t>(s0), UbPtr<uint16_t>(s1), reps, 1, 1, 1, 8, 8, 8); }
static __aicore__ inline void Shl1U32Ub(uint32_t d, int32_t n) {
    vshl(UbPtr<int32_t>(d), UbPtr<int32_t>(d), 1u, static_cast<uint8_t>((n + 63) >> 6), 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
}
static __aicore__ inline void ConvF16ToF32Ub(uint32_t d, uint32_t s, int32_t al64) {
    set_vector_mask(0ULL, ~0ULL);
    vconv_f162f32(UbPtr<float>(d), UbPtr<half>(s), static_cast<uint8_t>(al64 >> 6), 1, 1, 8, 4);
}
static __aicore__ inline void PinU16Ub(uint32_t base, uint32_t idx, uint16_t val) {
    const uint32_t ln = idx & 127u;
    set_vector_mask((ln >= 64u) ? (1ULL << (ln - 64u)) : 0ULL, (ln < 64u) ? (1ULL << ln) : 0ULL);
    vector_dup(UbPtr<uint16_t>(base + (idx & ~127u) * 2u), val, 1, 1, 1, 8, 0);
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::PipeBarrier<PIPE_V>();
}
static __aicore__ inline void CompactI64ToU32UbNoBar(uint32_t d, uint32_t s, int32_t n) { vreducev2(UbPtr<uint32_t>(d), UbPtr<uint32_t>(s), UbPtr<uint32_t>(s), static_cast<uint8_t>(((n * 2) + 63) >> 6), 1, 1, 8, 8); }
static __aicore__ inline void CompactI64ToU32Ub(uint32_t dstOff, uint32_t srcOff, int32_t cnt, bool shift1 = false) {
    set_vector_mask(0ULL, ~0ULL);
    CompactI64ToU32UbNoBar(dstOff, srcOff, cnt);
    AscendC::PipeBarrier<PIPE_V>();
    if (shift1) Shl1U32Ub(dstOff, cnt);
}
static __aicore__ inline void ZeroTailColOffUb(uint32_t colOffBase, int32_t numEdges) {
    const uint32_t remE = static_cast<uint32_t>(numEdges & 63);
    if (remE != 0u) {
        set_vector_mask(0ULL, (~0ULL) << remE);
        vector_dup(UbPtr<uint32_t>(colOffBase + static_cast<uint32_t>(numEdges & ~63) * 4u), 0u, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, ~0ULL);
    }
    RawFill256B(colOffBase + static_cast<uint32_t>((numEdges + 63) & ~63) * 4u, 0u, 2u);
    AscendC::PipeBarrier<PIPE_V>();
}
#else
template <typename T> static __aicore__ inline __ubuf__ T *UbPtr(uint32_t off) {
    auto base = AscendC::LocalTensor<uint8_t>(AscendC::TPosition::VECCALC, 0u, 64).GetPhyAddr();
    return reinterpret_cast<__ubuf__ T *>(reinterpret_cast<uint8_t *>(base) + off);
}
template <typename P> static __aicore__ inline void PrefetchLine(const __gm__ P *) {}
static __aicore__ inline void RawFill256B(uint32_t off, uint32_t val, uint8_t reps256) { for (uint32_t i = 0u; i < static_cast<uint32_t>(reps256) * 64u; ++i) UbPtr<uint32_t>(off)[i] = val; }
static __aicore__ inline void ZeroUbBytes32B(uint32_t off, uint32_t len) { for (uint32_t i = 0u; i < (len >> 2u); ++i) UbPtr<uint32_t>(off)[i] = 0u; }
static __aicore__ inline void RawSetCmpMaskAddr(uint32_t, uint32_t) {}
static __aicore__ inline void RawCopyGm2Ub32(uint32_t d, GM_ADDR s, uint32_t b) { for (uint32_t i = 0u; i < b; ++i) UbPtr<uint8_t>(d)[i] = reinterpret_cast<const __gm__ uint8_t *>(s)[i]; }
static __aicore__ inline void RawCopyUb2Gm32(GM_ADDR d, uint32_t s, uint32_t b) { for (uint32_t i = 0u; i < b; ++i) reinterpret_cast<__gm__ uint8_t *>(d)[i] = UbPtr<uint8_t>(s)[i]; }
static __aicore__ inline void RawCopyGm2UbI64(uint32_t d, GM_ADDR s, int64_t n) { for (int64_t i = 0; i < n; ++i) UbPtr<int64_t>(d)[i] = reinterpret_cast<const __gm__ int64_t *>(s)[i]; }
static __aicore__ inline void SetMask(uint64_t, uint64_t) {}
static __aicore__ inline void SetMaskNormDev() {}
static __aicore__ inline void RawOrU16(uint32_t d, uint32_t s0, uint32_t s1, uint32_t bmB, uint8_t) { for (uint32_t i = 0u; i < (bmB >> 3u); ++i) UbPtr<uint64_t>(d)[i] = UbPtr<uint64_t>(s0)[i] | UbPtr<uint64_t>(s1)[i]; }
static __aicore__ inline void Shl1U32Ub(uint32_t d, int32_t n) { for (int32_t i = 0; i < n; ++i) UbPtr<uint32_t>(d)[i] <<= 1u; }
static __aicore__ inline void ConvF16ToF32Ub(uint32_t d, uint32_t s, int32_t al64) { for (int32_t i = 0; i < al64; ++i) UbPtr<float>(d)[i] = static_cast<float>(UbPtr<half>(s)[i]); }
static __aicore__ inline void PinU16Ub(uint32_t base, uint32_t idx, uint16_t val) { UbPtr<uint16_t>(base)[idx] = val; }
static __aicore__ inline void CompactI64ToU32UbNoBar(uint32_t d, uint32_t s, int32_t n) { for (int32_t i = 0; i < n; ++i) UbPtr<uint32_t>(d)[i] = UbPtr<uint32_t>(s)[i * 2]; }
static __aicore__ inline void CompactI64ToU32Ub(uint32_t d, uint32_t s, int32_t n, bool sh1 = false) {
    CompactI64ToU32UbNoBar(d, s, n);
    if (sh1) Shl1U32Ub(d, n);
}
static __aicore__ inline void ZeroTailColOffUb(uint32_t base, int32_t nE) { for (int32_t i = nE; i < ((nE + 63) & ~63) + 128; ++i) UbPtr<uint32_t>(base)[i] = 0u; }
#endif
static __aicore__ inline __ubuf__ uint64_t *UbU64(uint32_t o) { return UbPtr<uint64_t>(o); }
static __aicore__ inline __ubuf__ int64_t *UbI64(uint32_t o) { return UbPtr<int64_t>(o); }
static __aicore__ inline __ubuf__ uint32_t *UbU32(uint32_t o) { return UbPtr<uint32_t>(o); }
static __aicore__ inline __ubuf__ int32_t *UbI32(uint32_t o) { return UbPtr<int32_t>(o); }
static __aicore__ inline __ubuf__ uint16_t *UbU16(uint32_t o) { return UbPtr<uint16_t>(o); }
static __aicore__ inline __ubuf__ float *UbF32(uint32_t o) { return UbPtr<float>(o); }
static __aicore__ inline __ubuf__ half *UbF16(uint32_t o) { return UbPtr<half>(o); }
template <bool SET_CMP = true> static __aicore__ inline void RawSelectNodeWtF16(
    uint32_t dstOff, uint32_t maskOff, uint32_t cmpOff, uint32_t w1Off, uint32_t w2Off, int32_t alN) {
#if RW_ON_DEVICE
    if constexpr (SET_CMP) RawSetCmpMaskAddr(cmpOff, maskOff);
    set_vector_mask(~0ULL, ~0ULL);
    vsel(UbF16(dstOff), UbF16(w1Off), UbF16(w2Off), static_cast<uint8_t>(alN >> 7), 1, 1, 1, 8, 0, 0,
         static_cast<uint8_t>(AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE));
#else
    (void)cmpOff;
    for (int32_t i = 0; i < alN; ++i) UbU16(dstOff)[i] = ((UbPtr<uint8_t>(maskOff)[i >> 3] >> (i & 7)) & 1u) ? UbU16(w1Off)[0] : UbU16(w2Off)[0];
#endif
    AscendC::PipeBarrier<PIPE_V>();
}
static __aicore__ inline void RawGatherAndMaskF16(
    uint32_t ewOff, uint32_t nwOff, uint32_t colAddr, int32_t span128, int32_t reps, int32_t hPad, int32_t span) {
#if RW_ON_DEVICE
    set_vector_mask(~0ULL, ~0ULL);
    vgather(UbU16(ewOff), UbU32(colAddr), nwOff, 8u, static_cast<uint8_t>(reps));
    AscendC::PipeBarrier<PIPE_V>();
    const uint32_t vLast = static_cast<uint32_t>(span & 127);
    if (hPad == 0 && vLast == 0u) return;
    const uint64_t hLo = (hPad > 0) ? ((1ULL << static_cast<uint32_t>(hPad)) - 1ULL) : 0ULL;
    const uint64_t tLo = (vLast != 0u && vLast < 64u) ? ((~0ULL) << vLast) : 0ULL;
    const uint64_t tHi = (vLast == 0u) ? 0ULL : ((vLast < 64u) ? ~0ULL : ((~0ULL) << (vLast - 64u)));
    const uint64_t lo0 = (reps == 1) ? (hLo | tLo) : hLo, hi0 = (reps == 1) ? tHi : 0ULL;
    if ((lo0 | hi0) != 0ULL) {
        set_vector_mask(hi0, lo0);
        vector_dup(UbU16(ewOff), static_cast<uint16_t>(0), 1, 1, 1, 8, 0);
    }
    if (reps > 1 && (tLo | tHi) != 0ULL) {
        set_vector_mask(tHi, tLo);
        vector_dup(UbU16(ewOff + static_cast<uint32_t>(span128 - 128) * 2u), static_cast<uint16_t>(0), 1, 1, 1, 8, 0);
    }
    set_vector_mask(~0ULL, ~0ULL);
#else
    (void)reps;
    for (int32_t i = 0; i < span128; ++i) UbU16(ewOff)[i] = (i < hPad || i >= span) ? 0u : UbU16(nwOff)[UbU32(colAddr)[i] >> 1u];
#endif
    AscendC::PipeBarrier<PIPE_V>();
}
template <bool DO_CONV = false> static __aicore__ inline void RawSub16AndBlkReduceF16(
    uint32_t ewOff, uint32_t s16Off, uint32_t bsOff, int32_t reps, bool needBlk, bool small16 = false) {
#if RW_ON_DEVICE
    set_vector_mask(~0ULL, ~0ULL);
    if constexpr (DO_CONV) {
        if (small16) {
            vcgadd(UbF16(s16Off), UbF16(ewOff), 1, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            vconv_f162s16f(UbPtr<int16_t>(ewOff), UbF16(ewOff), 1, 1, 1, 8, 8);
            vconv_f162s16f(UbPtr<int16_t>(s16Off), UbF16(s16Off), 1, 1, 1, 8, 8);
            return;
        }
    }
    vcgadd(UbF16(s16Off), UbF16(ewOff), reps, 1, 1, 8);
    if (needBlk) vcadd(UbF16(bsOff), UbF16(ewOff), reps, 1, 1, 8, 0);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (DO_CONV) {
        vconv_f162s16f(UbPtr<int16_t>(ewOff), UbF16(ewOff), static_cast<uint8_t>(reps), 1, 1, 8, 8);
        vconv_f162s16f(UbPtr<int16_t>(s16Off), UbF16(s16Off), static_cast<uint8_t>((reps + 15) >> 4), 1, 1, 8, 8);
        if (needBlk) vconv_f162s16f(UbPtr<int16_t>(bsOff), UbF16(bsOff), 1, 1, 1, 8, 8);
    }
#else
    if constexpr (DO_CONV) {
        if (small16) {
            uint32_t gs = 0u;
            for (int32_t j = 0; j < 16; ++j) {
                const uint32_t w = static_cast<uint32_t>(F16ExactIntU64(UbU16(ewOff)[j]));
                UbU16(ewOff)[j] = static_cast<uint16_t>(w);
                gs += w;
            }
            UbU16(s16Off)[0] = static_cast<uint16_t>(gs);
            return;
        }
    }
    for (int32_t r = 0; r < reps; ++r) {
        uint32_t bs = 0u;
        for (int32_t g = 0; g < 8; ++g) {
            uint32_t gs = 0u;
            for (int32_t j = 0; j < 16; ++j) {
                const int32_t idx = r * 128 + g * 16 + j;
                const uint32_t w = static_cast<uint32_t>(F16ExactIntU64(UbU16(ewOff)[idx]));
                if constexpr (DO_CONV) UbU16(ewOff)[idx] = static_cast<uint16_t>(w);
                gs += w;
            }
            UbU16(s16Off)[r * 8 + g] = static_cast<uint16_t>(gs);
            bs += gs;
        }
        if (needBlk) UbU16(bsOff)[r] = static_cast<uint16_t>(bs);
    }
#endif
}
template <uint32_t SH> static __aicore__ inline void ScatterTailNodeWtU16(
    const __ubuf__ uint32_t *colOff, int32_t beg, int32_t end, uint16_t w1H, __ubuf__ uint16_t *nwU16) {
    int32_t i = beg;
    if ((i < end) && (i & 1)) nwU16[colOff[i++] >> SH] = w1H;
    #pragma clang loop unroll(disable)
    for (; i + 8 <= end; i += 8) {
        const __ubuf__ uint64_t *pp = reinterpret_cast<const __ubuf__ uint64_t *>(colOff + i);
        const uint64_t p0 = pp[0], p1 = pp[1], p2 = pp[2], p3 = pp[3];
        nwU16[static_cast<uint32_t>(p0) >> SH] = w1H;
        nwU16[static_cast<uint32_t>(p0 >> 32u) >> SH] = w1H;
        nwU16[static_cast<uint32_t>(p1) >> SH] = w1H;
        nwU16[static_cast<uint32_t>(p1 >> 32u) >> SH] = w1H;
        nwU16[static_cast<uint32_t>(p2) >> SH] = w1H;
        nwU16[static_cast<uint32_t>(p2 >> 32u) >> SH] = w1H;
        nwU16[static_cast<uint32_t>(p3) >> SH] = w1H;
        nwU16[static_cast<uint32_t>(p3 >> 32u) >> SH] = w1H;
    }
    #pragma clang loop unroll(disable)
    for (; i < end; ++i) nwU16[colOff[i] >> SH] = w1H;
}
static __aicore__ inline uint32_t M2DivWb(uint32_t d, uint32_t recip) {
    return (recip == 0u) ? d : static_cast<uint32_t>((static_cast<uint64_t>(d) * recip) >> 32u);
}
static __aicore__ inline int32_t EmitOvCmpI32PipeV(uint32_t maskOff, uint32_t colOffBase, int32_t ob, int32_t oe, uint32_t prevU) {
    const int32_t sAl = ob & ~7, nW64 = ((ob - sAl) + (oe - ob) + 63) >> 6;
#if RW_ON_DEVICE
    set_vector_mask(0ULL, ~0ULL);
    #pragma clang loop unroll(disable)
    for (int32_t wDone = 0; wDone < nW64; ) {
        const int32_t curR = (nW64 - wDone > 252) ? 252 : (nW64 - wDone);
        vcmpvs_eq(UbPtr<uint8_t>(maskOff + static_cast<uint32_t>(wDone) * 8u),
                  UbI32(colOffBase + static_cast<uint32_t>(sAl + (wDone << 6)) * 4u),
                  static_cast<int32_t>(prevU << 1u), static_cast<uint8_t>(curR), 1u, 1u, 8u, 8u);
        wDone += curR;
    }
    set_vector_mask(~0ULL, ~0ULL);
#else
    const uint32_t pSh = prevU << 1u;
    for (int32_t w = 0; w < nW64; ++w) {
        uint64_t m = 0ULL;
        for (int32_t j = 0; j < 64; ++j)
            if (sAl + (w << 6) + j >= ob && sAl + (w << 6) + j < oe && UbU32(colOffBase)[sAl + (w << 6) + j] == pSh) m |= (1ULL << static_cast<uint32_t>(j));
        UbU64(maskOff)[w] = m;
    }
#endif
    return nW64;
}
static __aicore__ inline uint32_t CountOvMask64Ub(uint32_t maskOff, uint32_t hitOff, int32_t ob, int32_t oe, int32_t nW64, uint64_t &hitRegOut) {
    const __ubuf__ uint64_t *bm64 = UbU64(maskOff);
    __ubuf__ uint16_t *hitUb = UbU16(hitOff);
    const int32_t hPad = ob & 7;
    const uint32_t rem = static_cast<uint32_t>((hPad + (oe - ob)) & 63);
    const uint64_t headM = (~0ULL) << static_cast<uint32_t>(hPad), tailM = (rem == 0u) ? ~0ULL : ((1ULL << rem) - 1ULL);
    uint32_t cnt = 0u;
    uint64_t hitReg = 0ULL;
    int32_t w = 0;
    #pragma clang loop unroll(disable)
    for (; w + 4 <= nW64; w += 4) {
        uint64_t a0 = bm64[w], a1 = bm64[w + 1], a2 = bm64[w + 2], a3 = bm64[w + 3];
        if (w == 0) a0 &= headM;
        if (w + 4 == nW64) a3 &= tailM;
        if (__builtin_expect((a0 | a1 | a2 | a3) != 0ULL, 0)) {
            #pragma clang loop unroll(disable)
            for (int32_t j = 0; j < 4; ++j) {
                uint64_t m = (j == 0) ? a0 : ((j == 1) ? a1 : ((j == 2) ? a2 : a3));
                const int32_t bp = ((w + j) << 6) - hPad;
                #pragma clang loop unroll(disable)
                for (; m != 0ULL; m &= m - 1ULL) {
                    const uint32_t pos = static_cast<uint32_t>(bp + (63 - __builtin_clzll(m & (0ULL - m))));
                    if (cnt < 4u) hitReg |= static_cast<uint64_t>(pos) << (cnt << 4u);
                    else if (cnt < 64u) hitUb[cnt] = static_cast<uint16_t>(pos);
                    ++cnt;
                }
            }
        }
    }
    #pragma clang loop unroll(disable)
    for (; w < nW64; ++w) {
        uint64_t m = bm64[w];
        if (w == 0) m &= headM;
        if (w + 1 == nW64) m &= tailM;
        if (__builtin_expect(m != 0ULL, 0)) {
            const int32_t bp = (w << 6) - hPad;
            #pragma clang loop unroll(disable)
            for (; m != 0ULL; m &= m - 1ULL) {
                const uint32_t pos = static_cast<uint32_t>(bp + (63 - __builtin_clzll(m & (0ULL - m))));
                if (cnt < 4u) hitReg |= static_cast<uint64_t>(pos) << (cnt << 4u);
                else if (cnt < 64u) hitUb[cnt] = static_cast<uint16_t>(pos);
                ++cnt;
            }
        }
    }
    hitRegOut = hitReg;
    return cnt;
}
static __aicore__ __attribute__((cold, noinline)) uint32_t PickOvFallbackUb(
    uint32_t colOffBase, int32_t ob, int32_t oe, uint32_t prevU, uint32_t w0U, uint32_t wbU, uint64_t oTh) {
    const __ubuf__ uint32_t *colOff = UbU32(colOffBase);
    const uint32_t pSh = prevU << 1u;
    uint64_t acc = 0ULL;
    #pragma clang loop unroll(disable)
    for (int32_t j = ob; j < oe; ++j) {
        const uint32_t cVal = colOff[j];
        acc += static_cast<uint64_t>((cVal == pSh) ? w0U : wbU);
        if (acc > oTh) return cVal >> 1u;
    }
    return colOff[oe - 1] >> 1u;
}
static __aicore__ inline uint32_t PickOvHitsFast(
    uint32_t colOffBase, uint32_t hitOff, int32_t ob, int32_t oe, uint32_t cPrev, uint64_t hitReg,
    uint32_t prevU, uint32_t w0U, uint32_t wbU, uint32_t recipWb, uint64_t oTh) {
    if (__builtin_expect(cPrev > 64u, 0)) return PickOvFallbackUb(colOffBase, ob, oe, prevU, w0U, wbU, oTh);
    const __ubuf__ uint32_t *colOff = UbU32(colOffBase);
    const __ubuf__ uint16_t *hitUb = UbU16(hitOff);
    const uint32_t ovLen = static_cast<uint32_t>(oe - ob);
    uint64_t acc = 0ULL;
    uint32_t cur = 0u;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < cPrev; ++i) {
        const uint32_t h = (i < 4u) ? static_cast<uint32_t>((hitReg >> (i << 4u)) & 0xFFFFu) : static_cast<uint32_t>(hitUb[i]);
        const uint64_t gw = static_cast<uint64_t>(h - cur) * wbU;
        if (acc + gw > oTh) return colOff[ob + static_cast<int32_t>(cur + M2DivWb(static_cast<uint32_t>(oTh - acc), recipWb))] >> 1u;
        acc += gw;
        if (acc + static_cast<uint64_t>(w0U) > oTh) return prevU;
        acc += static_cast<uint64_t>(w0U);
        cur = h + 1u;
    }
    const uint32_t k = cur + M2DivWb(static_cast<uint32_t>(oTh - acc), recipWb);
    return colOff[ob + static_cast<int32_t>((k < ovLen) ? k : (ovLen - 1u))] >> 1u;
}
template <typename DT_RAND> static __aicore__ inline int32_t RawLaunchRandDma(
    GM_ADDR rand, int64_t rawOff, int32_t elems, int64_t totalValidRand, uint32_t dstOff, int32_t &rndBlkOut) {
    constexpr int32_t kBlk = static_cast<int32_t>(32u / sizeof(DT_RAND));
    const int64_t alOff = rawOff & ~static_cast<int64_t>(kBlk - 1);
    const int32_t head = static_cast<int32_t>(rawOff - alOff), tot = head + elems;
    rndBlkOut = (tot + kBlk - 1) & ~(kBlk - 1);
#if RW_ON_DEVICE
    (void)totalValidRand;
    RawCopyGm2Ub32(dstOff, rand + static_cast<uint64_t>(alOff) * sizeof(DT_RAND), static_cast<uint32_t>(rndBlkOut) * sizeof(DT_RAND));
#else
    const int32_t lim = (alOff + tot <= totalValidRand) ? tot : static_cast<int32_t>(totalValidRand - alOff);
    for (int32_t i = 0; i < rndBlkOut; ++i)
        UbPtr<DT_RAND>(dstOff)[i] = (i < lim) ? (reinterpret_cast<const __gm__ DT_RAND *>(rand) + alOff)[i] : static_cast<DT_RAND>(0);
#endif
    return head;
}
template <bool FROM_VEC = false> static __aicore__ inline void RawFlushOutI64(
    GM_ADDR out, int64_t baseI64Off, int64_t totalI64, uint32_t srcUbOff, bool waitDone = true) {
    if (totalI64 <= 0) return;
    if constexpr (FROM_VEC) SyncPipe<AscendC::HardEvent::V_MTE3>();
    else SyncPipe<AscendC::HardEvent::S_MTE3>();
#if RW_ON_DEVICE
    __gm__ int32_t *dst32 = reinterpret_cast<__gm__ int32_t *>(out) + baseI64Off * 2LL;
    __ubuf__ int32_t *src32 = UbI32(srcUbOff);
    const int64_t mainI64 = totalI64 & ~3LL, tailI64 = totalI64 & 3LL;
    if (mainI64 > 0) copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(dst32), reinterpret_cast<__ubuf__ void *>(src32), 0, 1, static_cast<uint16_t>(mainI64 >> 2), 0, 0);
    if (tailI64 > 0) copy_ubuf_to_gm_align_b32(dst32 + mainI64 * 2LL, src32 + mainI64 * 2LL, 0, 1, static_cast<uint32_t>(tailI64 * 8LL), 0u, 0u, 0u, 0u);
    if (waitDone) SyncPipe<AscendC::HardEvent::MTE3_S>();
#else
    (void)waitDone;
    for (int64_t i = 0; i < totalI64; ++i) (reinterpret_cast<__gm__ int64_t *>(out) + baseI64Off)[i] = UbI64(srcUbOff)[i];
    SyncPipe<AscendC::HardEvent::MTE3_S>();
#endif
}
static __aicore__ inline bool SliceCoreFast(const __gm__ RandomWalkTilingData *td, int64_t &batchSize, int64_t &wStart, int64_t &wEnd) {
    const uint32_t cid = static_cast<uint32_t>(AscendC::GetBlockIdx()), uc = static_cast<uint32_t>(td->usedCores);
    batchSize = static_cast<int64_t>(td->batchSize);
    if (batchSize <= 0 || cid >= uc) return false;
    const uint32_t bg = static_cast<uint32_t>(td->baseGroups), rg = static_cast<uint32_t>(td->remGroups);
    const uint32_t gStart = cid * bg + ((cid < rg) ? cid : rg), myG = bg + ((cid < rg) ? 1u : 0u);
    const uint32_t sh = static_cast<uint32_t>(td->packedFlags & 3u);
    wStart = static_cast<int64_t>(gStart) << sh;
    wEnd = static_cast<int64_t>(gStart + myG) << sh;
    if (wEnd > batchSize) wEnd = batchSize;
    return wStart < wEnd;
}
static __aicore__ inline bool SliceCoreWalkers(
    int32_t cid, const __gm__ RandomWalkTilingData *td, int64_t batchSize, int64_t &wStart, int64_t &wEnd) {
    const int32_t uc = static_cast<int32_t>(td->usedCores);
    if (batchSize <= 0 || cid >= uc) return false;
    const uint32_t sh = static_cast<uint32_t>(td->packedFlags & 3u), ucid = static_cast<uint32_t>(cid);
    uint32_t baseG = static_cast<uint32_t>(td->baseGroups), remG = static_cast<uint32_t>(td->remGroups);
    if (__builtin_expect(baseG == 0xFFFFu, 0)) {
        const uint32_t nG = (static_cast<uint32_t>(batchSize) + (1u << sh) - 1u) >> sh;
        baseG = nG / static_cast<uint32_t>(uc);
        remG = nG % static_cast<uint32_t>(uc);
    }
    const uint32_t gStart = ucid * baseG + ((ucid < remG) ? ucid : remG);
    wStart = static_cast<int64_t>(gStart) << sh;
    wEnd = static_cast<int64_t>(gStart + baseG + ((ucid < remG) ? 1u : 0u)) << sh;
    if (wEnd > batchSize) wEnd = batchSize;
    return wStart < wEnd;
}
static __aicore__ inline bool SliceWalkersSeam32B(
    int32_t cid, const __gm__ RandomWalkTilingData *td, int64_t batchSize, int64_t outCols,
    int64_t &wStart, int64_t &wEnd, int32_t &headSkip, int32_t &tailExtra, int64_t &aBeg, int64_t &aEnd) {
    if (!SliceCoreWalkers(cid, td, batchSize, wStart, wEnd)) return false;
    const int64_t eBeg = wStart * outCols, eEnd = wEnd * outCols;
    aBeg = (eBeg + 3LL) & ~3LL;
    aEnd = (wEnd == batchSize) ? eEnd : ((eEnd + 3LL) & ~3LL);
    headSkip = static_cast<int32_t>(aBeg - eBeg);
    tailExtra = static_cast<int32_t>(aEnd - eEnd);
    return aBeg < aEnd;
}
static __aicore__ inline uint32_t Fp16BitsToF32Bits(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h), sign = (u & 0x8000u) << 16u, exp = (u >> 10u) & 0x1Fu, mant = u & 0x03FFu;
    if (__builtin_expect(exp - 1u < 30u, 1)) return sign | ((exp + 112u) << 23u) | (mant << 13u);
    if (exp == 31u || mant == 0u) return (exp == 31u) ? (sign | 0x7F800000u | (mant << 13u)) : sign;
    const uint32_t sh = static_cast<uint32_t>(__builtin_clz(mant) - 21);
    return sign | ((113u - sh) << 23u) | (((mant << sh) & 0x03FFu) << 13u);
}
template <typename DT_RAND> static __aicore__ inline uint32_t ReadRandF32Bits(const __gm__ DT_RAND *ptr, int64_t idx) {
    if constexpr (sizeof(DT_RAND) == 4) return reinterpret_cast<const __gm__ uint32_t *>(ptr)[idx];
    return Fp16BitsToF32Bits(reinterpret_cast<const __gm__ uint16_t *>(ptr)[idx]);
}
static __aicore__ inline int64_t UniformPickOffsetPos(uint32_t rvBits, uint64_t udeg) {
    const int64_t exp = static_cast<int64_t>((rvBits >> 23u) & 0xFFu), ec = (exp > 126) ? 126 : exp;
    uint64_t off = (udeg * static_cast<uint64_t>(0x800000u | (rvBits & 0x7FFFFFu))) >> static_cast<uint32_t>((ec < 87) ? 63 : (150 - ec));
    if (exp >= 127) off = udeg - 1ULL;
    return (static_cast<int32_t>(rvBits) <= 0) ? 0LL : static_cast<int64_t>(off);
}
static __aicore__ inline int64_t UniformPickOffsetHalfPos(uint16_t h, uint64_t udeg) {
    const int64_t exp = static_cast<int64_t>((static_cast<uint32_t>(h) >> 10u) & 0x1Fu), ec = (exp > 14) ? 14 : exp;
    const uint64_t sig = static_cast<uint64_t>(((exp != 0) ? 0x400u : 0u) | (static_cast<uint32_t>(h) & 0x3FFu));
    uint64_t off = (udeg * sig) >> static_cast<uint32_t>((ec != 0) ? (25 - ec) : 24);
    if (exp >= 15) off = udeg - 1ULL;
    return ((h & 0x8000u) != 0u) ? 0LL : static_cast<int64_t>(off);
}
template <typename DT_RAND> static __aicore__ inline int64_t PickUniformRand(const __gm__ DT_RAND *ptr, int64_t idx, uint64_t udeg) {
    if constexpr (sizeof(DT_RAND) == 4) return UniformPickOffsetPos(reinterpret_cast<const __gm__ uint32_t *>(ptr)[idx], udeg);
    return UniformPickOffsetHalfPos(reinterpret_cast<const __gm__ uint16_t *>(ptr)[idx], udeg);
}
static __aicore__ inline uint64_t ExactThreshFastU24(uint64_t totalScaled, uint32_t rvBits) {
    const uint32_t exp = (rvBits >> 23u) & 0xFFu;
    if (totalScaled == 0ULL || (rvBits >> 31u) != 0u || exp < 87u) return 0ULL;
    return (exp >= 127u) ? totalScaled : ((totalScaled * static_cast<uint64_t>((1u << 23u) | (rvBits & 0x7FFFFFu))) >> (150u - exp));
}
static __aicore__ inline int32_t PickTrivialBiasedStep(const __ubuf__ uint32_t *colOff, int32_t s, int32_t deg, uint32_t rvBits) {
    if (deg == 1 || rvBits == 0u || (rvBits >> 31u) != 0u || (deg == 2 && colOff[s] == colOff[s + 1])) return static_cast<int32_t>(colOff[s] >> 1u);
    return (((rvBits >> 23u) & 0xFFu) >= 127u) ? static_cast<int32_t>(colOff[s + deg - 1] >> 1u) : -1;
}
static __aicore__ inline uint32_t SumU16Swar(uint32_t off, int32_t cnt) {
    constexpr uint64_t kMul4 = 0x0001000100010001ULL;
    const __ubuf__ uint64_t *p64 = UbU64(off);
    const int32_t fq = cnt >> 2, rr = cnt & 3;
    uint64_t s = 0ULL;
    #pragma clang loop unroll(disable)
    for (int32_t q = 0; q < fq; ++q) s += (p64[q] * kMul4) >> 48u;
    if (rr > 0) s += ((p64[fq] & ((1ULL << static_cast<uint32_t>(rr << 4)) - 1ULL)) * kMul4) >> 48u;
    return static_cast<uint32_t>(s);
}
static __aicore__ inline int32_t AdvanceU16Swar(const __ubuf__ uint64_t *p, int32_t cnt, uint64_t th, uint64_t &prefix) {
    constexpr uint64_t kMul4 = 0x0001000100010001ULL;
    const int32_t nQ = (cnt + 3) >> 2;
    uint64_t pr = prefix, q = p[0];
    int32_t base = 0;
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < nQ; ++i) {
        q = p[i];
        const uint64_t si = (q * kMul4) >> 48u;
        if (pr + si > th || i == nQ - 1) { base = i << 2; break; }
        pr += si;
    }
    const int32_t rem = cnt - 1 - base;
    #pragma unroll
    for (int32_t k = 0; k < 3; ++k) {
        const uint64_t w = (q >> static_cast<uint32_t>(k << 4)) & 0xFFFFULL;
        if (rem <= k || pr + w > th) { prefix = pr; return base + k; }
        pr += w;
    }
    prefix = pr;
    return base + 3;
}
static __aicore__ inline int32_t StepQuadU16(uint64_t q, int32_t rem, uint64_t th, uint64_t &pr) {
    uint64_t w = q & 0xFFFFULL;
    if (rem <= 0 || pr + w > th) return 0;
    pr += w;
    w = (q >> 16u) & 0xFFFFULL;
    if (rem <= 1 || pr + w > th) return 1;
    pr += w;
    w = (q >> 32u) & 0xFFFFULL;
    if (rem <= 2 || pr + w > th) return 2;
    pr += w;
    return 3;
}
static __aicore__ inline int32_t Advance16U16Fast(const __ubuf__ uint64_t *p, uint64_t th, uint64_t pr) {
    constexpr uint64_t kMul4 = 0x0001000100010001ULL;
    #pragma clang loop unroll(disable)
    for (int32_t qi = 0; qi < 4; ++qi) {
        const uint64_t q = p[qi], s = (q * kMul4) >> 48u;
        if (pr + s > th || qi == 3) return (qi << 2) + StepQuadU16(q, 3, th, pr);
        pr += s;
    }
    return 15;
}
static __aicore__ inline void FillDeadTailUb(__ubuf__ int64_t *rk, int64_t f, int64_t wl, int64_t vk) {
    #pragma clang loop unroll(disable)
    for (; f + 1 <= wl; f += 2) { rk[f] = vk; rk[f + 1] = vk; }
    if (f <= wl) rk[f] = vk;
}
static __aicore__ inline void Set4U64(__ubuf__ uint64_t *p, uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    p[0] = a;
    p[1] = b;
    p[2] = c;
    p[3] = d;
}
static __aicore__ inline void SwapU64(uint64_t &a, uint64_t &b) {
    const uint64_t t = a;
    a = b;
    b = t;
}
static __aicore__ inline bool PopSurvMeta(uint64_t &nk, uint32_t survOff, uint64_t &cMeta) {
    const uint32_t sIdx = static_cast<uint32_t>((nk >> 1u) & 0x7FFFu);
    if (sIdx >= static_cast<uint32_t>((nk >> 16u) & 0xFFFFu)) { cMeta = 0ULL; return false; }
    nk += 2ULL;
    cMeta = UbU64(survOff)[sIdx];
    return true;
}
static __aicore__ inline uint64_t PackU16x4(int32_t a, int32_t b, int32_t c, int32_t d) {
    return static_cast<uint64_t>(static_cast<uint32_t>(a)) | (static_cast<uint64_t>(static_cast<uint32_t>(b)) << 16u) |
           (static_cast<uint64_t>(static_cast<uint32_t>(c)) << 32u) | (static_cast<uint64_t>(static_cast<uint32_t>(d)) << 48u);
}
static __aicore__ inline uint64_t NormF64Part(uint64_t x, int32_t &e) {
    e = static_cast<int32_t>((x >> 52u) & 0x7FFULL);
    uint64_t m = x & 0xFFFFFFFFFFFFFULL;
    if (e != 0) return m | (1ULL << 52u);
    const int32_t lz = __builtin_clzll(m) - 11;
    e = 1 - lz;
    return (m << static_cast<uint32_t>(lz)) | (1ULL << 52u);
}
static __aicore__ inline uint64_t U64ToF64Exact(uint64_t x) {
    if (x == 0ULL) return 0ULL;
    const int32_t msb = 63 - __builtin_clzll(x);
    const uint64_t exp = static_cast<uint64_t>(1023 + msb);
    if (msb <= 52) return (exp << 52u) | ((x << static_cast<uint32_t>(52 - msb)) & 0xFFFFFFFFFFFFFULL);
    const uint32_t sh = static_cast<uint32_t>(msb - 52);
    uint64_t q = x >> sh;
    const uint64_t rem = x & ((1ULL << sh) - 1ULL), halfWay = 1ULL << (sh - 1u);
    if (rem > halfWay || (rem == halfWay && (q & 1ULL) != 0ULL)) ++q;
    return (q >= (1ULL << 53u)) ? ((exp + 1ULL) << 52u) : ((exp << 52u) | (q & 0xFFFFFFFFFFFFFULL));
}
static __aicore__ inline uint64_t F32BitsToF64Pos(uint32_t f) {
    const uint32_t exp = (f >> 23u) & 0xFFu, mant = f & 0x7FFFFFu;
    if ((f >> 31u) != 0u || (exp == 0u && mant == 0u)) return 0ULL;
    if (exp == 0xFFu) return 0x7FF0000000000000ULL;
    if (exp == 0u) {
        const int32_t lz = __builtin_clz(mant) - 8;
        return (static_cast<uint64_t>(1023 - 126 - lz) << 52u) | (((static_cast<uint64_t>(mant) << static_cast<uint32_t>(lz)) & 0x7FFFFFULL) << 29u);
    }
    return ((static_cast<uint64_t>(exp) + 896ULL) << 52u) | (static_cast<uint64_t>(mant) << 29u);
}
static __aicore__ __attribute__((cold, noinline)) uint64_t F64AddPos(uint64_t a, uint64_t b) {
    if (a == 0ULL || b == 0ULL) return a | b;
    if (a < b) SwapU64(a, b);
    uint32_t ea = static_cast<uint32_t>((a >> 52u) & 0x7FFULL), eb = static_cast<uint32_t>((b >> 52u) & 0x7FFULL);
    if (ea == 0x7FFu) return a;
    uint64_t ma = ((ea == 0u) ? (a & 0xFFFFFFFFFFFFFULL) : ((1ULL << 52u) | (a & 0xFFFFFFFFFFFFFULL))) << 3u;
    uint64_t mb = ((eb == 0u) ? (b & 0xFFFFFFFFFFFFFULL) : ((1ULL << 52u) | (b & 0xFFFFFFFFFFFFFULL))) << 3u;
    const uint32_t d = ((ea == 0u) ? 1u : ea) - ((eb == 0u) ? 1u : eb);
    if (ea == 0u) ea = 1u;
    if (d >= 60u) mb = (mb != 0ULL) ? 1ULL : 0ULL;
    else if (d > 0u) mb = (mb >> d) | (((mb & ((1ULL << d) - 1ULL)) != 0ULL) ? 1ULL : 0ULL);
    uint64_t m = ma + mb;
    if (m >= (1ULL << 56u)) { m = (m >> 1u) | (m & 1ULL); ++ea; }
    uint64_t sig = m >> 3u;
    if (((m >> 2u) & 1ULL) != 0ULL && ((m & 3ULL) != 0ULL || (sig & 1ULL) != 0ULL) && ++sig >= (1ULL << 53u)) { sig >>= 1u; ++ea; }
    return (ea >= 0x7FFu) ? 0x7FF0000000000000ULL : ((static_cast<uint64_t>(ea) << 52u) | (sig & 0xFFFFFFFFFFFFFULL));
}
static __aicore__ __attribute__((cold, noinline)) uint64_t F64MulPos(uint64_t a, uint64_t b) {
    if (a == 0ULL || b == 0ULL) return 0ULL;
    int32_t ea = 0, eb = 0;
    const uint64_t ma = NormF64Part(a, ea), mb = NormF64Part(b, eb);
    int32_t e = ea + eb - 1023;
    const uint64_t a0 = ma & 0xFFFFFFFFULL, a1 = ma >> 32u, b0 = mb & 0xFFFFFFFFULL, b1 = mb >> 32u;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0;
    const uint64_t mid = (p00 >> 32u) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    uint64_t hi = a1 * b1 + (p01 >> 32u) + (p10 >> 32u) + (mid >> 32u), lo = (p00 & 0xFFFFFFFFULL) | (mid << 32u);
    if ((hi >> 41u) != 0ULL) ++e;
    else { hi = (hi << 1u) | (lo >> 63u); lo <<= 1u; }
    if (e <= 0) return 0ULL;
    if (e >= 0x7FF) return 0x7FF0000000000000ULL;
    uint64_t sig = (lo >> 53u) | (hi << 11u);
    const uint64_t rem = lo & ((1ULL << 53u) - 1ULL), halfWay = 1ULL << 52u;
    if ((rem > halfWay || (rem == halfWay && (sig & 1ULL) != 0ULL)) && ++sig >= (1ULL << 53u)) { sig >>= 1u; ++e; }
    return (static_cast<uint64_t>(e) << 52u) | (sig & 0xFFFFFFFFFFFFFULL);
}
static __aicore__ __attribute__((cold, noinline)) uint64_t ExactThreshSlowFallback(uint64_t totalScaled, uint32_t rvBits) {
    const uint64_t d = F64MulPos(F32BitsToF64Pos(rvBits), U64ToF64Exact(totalScaled));
    const uint32_t de = static_cast<uint32_t>((d >> 52u) & 0x7FFULL);
    if ((d >> 63u) != 0ULL || de < 1023u) return 0ULL;
    const uint32_t sh = de - 1023u;
    if (sh >= 64u) return ~0ULL;
    const uint64_t sig = (1ULL << 52u) | (d & 0xFFFFFFFFFFFFFULL);
    return (sh >= 52u) ? (sig << (sh - 52u)) : (sig >> (52u - sh));
}
// Module 01_mode0_uniform.inl: WR Mode4 Leaf, Mode0 4-Way Core & Mode5 Vec UB-CSR
template <typename DT_RAND> static __aicore__ inline void RunMode4TinyLeaf(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out, GM_ADDR tiling) {
    const __gm__ int64_t *rp = reinterpret_cast<const __gm__ int64_t *>(rowptr), *cp = reinterpret_cast<const __gm__ int64_t *>(col);
    const __gm__ int64_t *sp = reinterpret_cast<const __gm__ int64_t *>(seed);
    const __gm__ DT_RAND *randPtr = reinterpret_cast<const __gm__ DT_RAND *>(rand);
    if (rowptr != nullptr && col != nullptr && seed != nullptr && rand != nullptr) {
        PrefetchLine(sp);
        PrefetchLine(rp);
        PrefetchLine(cp);
        PrefetchLine(randPtr);
    }
    const __gm__ RandomWalkTilingData *td = reinterpret_cast<const __gm__ RandomWalkTilingData *>(tiling);
    const uint32_t cid = static_cast<uint32_t>(AscendC::GetBlockIdx()), uc = static_cast<uint32_t>(td->usedCores);
    const int64_t batchSize = static_cast<int64_t>(td->batchSize);
    if (batchSize <= 0 || cid >= uc) return;
    const int64_t numNodes = static_cast<int64_t>(td->numNodes), numEdges = static_cast<int64_t>(td->numEdges), wl = static_cast<int64_t>(td->walkLength), outCols = wl + 1;
    const int64_t wStart = (uc > 1u) ? static_cast<int64_t>(cid) : 0LL, wCnt = (uc > 1u) ? 1LL : batchSize, wEnd = wStart + wCnt;
    const int64_t eBeg = wStart * outCols, eEnd = wEnd * outCols, aBeg = (eBeg + 3LL) & ~3LL, aEnd = (wEnd == batchSize) ? eEnd : ((eEnd + 3LL) & ~3LL);
    const int64_t headSkip = aBeg - eBeg, tailExtra = aEnd - eEnd, remW = wCnt + ((tailExtra > 0) ? 1 : 0), lastLim = (tailExtra > 0) ? (tailExtra - 1) : wl;
    sp += wStart;
    randPtr += wStart * wl;
    if (numNodes >= 8 && numEdges > 24 && wl > 0) {
        PrefetchLine(rp + 8);
        PrefetchLine(cp + 8);
        PrefetchLine(cp + 16);
        PrefetchLine((wStart > 0) ? reinterpret_cast<const __gm__ int64_t *>(randPtr) : (cp + 24));
    }
    GM_ADDR outDst = out + static_cast<uint64_t>(aBeg) * 8ULL;
    __ubuf__ int64_t *r = UbI64(32u) - headSkip;
    uint64_t ctrl = static_cast<uint64_t>(aEnd - aBeg) | ((numEdges > 0) ? (1ULL << 19u) : 0ULL) |
                    (static_cast<uint64_t>(lastLim) << 20u) | (static_cast<uint64_t>(wl) << 30u) | (static_cast<uint64_t>(remW) << 48u);
    #pragma clang loop unroll(disable)
    for (; (ctrl >> 48u) != 0ULL; ctrl -= (1ULL << 48u)) {
        int64_t v = *sp++;
        r[0] = v;
        const int64_t curWl = static_cast<int64_t>((ctrl >> 30u) & 0x3FFULL);
        const int64_t sLim = ((ctrl >> 48u) == 1ULL) ? static_cast<int64_t>((ctrl >> 20u) & 0x3FFULL) : curWl;
        int64_t step = 0;
        if ((ctrl & (1ULL << 19u)) != 0ULL) {
            for (; step < sLim; ++step) {
                const int64_t s = rp[v], e = rp[v + 1];
                if (e <= s) break;
                v = cp[s + PickUniformRand<DT_RAND>(randPtr, step, static_cast<uint64_t>(e - s))];
                r[step + 1] = v;
            }
        }
        #pragma clang loop unroll(disable)
        for (; step < sLim; ++step) r[step + 1] = v;
        r += curWl + 1;
        randPtr += curWl;
    }
    RawFlushOutI64(outDst, 0LL, static_cast<int64_t>(ctrl & 0x3FFULL), 32u, false);
    RW_KERNEL_EXIT_BARRIER();
}
static __aicore__ inline void WaitMte2Once(uint64_t &stPack) {
    if ((stPack >> 63u) != 0ULL) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        stPack &= ~(1ULL << 63u);
    }
}
static __aicore__ inline void DrainOneDeadTail(uint64_t &dpEarly, int64_t wl, int64_t outCols) {
    const uint32_t lane = ((dpEarly & 0xFFFFULL) != 0ULL) ? (((dpEarly & 0xFFULL) != 0ULL) ? 0u : 1u) : (((dpEarly & 0xFF0000ULL) != 0ULL) ? 2u : 3u);
    const uint32_t tz = lane << 3u;
    const int64_t f = static_cast<int64_t>((dpEarly >> tz) & 0xFFu);
    dpEarly &= ~(0xFFULL << tz);
    __ubuf__ int64_t *rk = UbI64(0u) + static_cast<int64_t>(lane) * outCols;
    FillDeadTailUb(rk, f, wl, rk[f - 1]);
}
static __aicore__ inline void PrefetchRpPair(const __gm__ int64_t *rpPtr, int64_t v) {
    PrefetchLine(rpPtr + v);
    if ((reinterpret_cast<uint64_t>(rpPtr + v) & 63ULL) == 56ULL) PrefetchLine(rpPtr + v + 1);
}
template <typename DT_RAND, bool RP_UB, bool RAND_UB> static __aicore__ inline void Mode0StepP1(
    uint64_t &stPack, const __gm__ int64_t *rpPtr, const __gm__ int64_t *colPtr, const __gm__ DT_RAND *randGm,
    int64_t v, int64_t &idxOut, int64_t rOff, uint32_t bit, uint32_t shBits, int64_t ns) {
    if ((stPack & bit) == 0ULL) return;
    const bool rpReady = RP_UB && ((stPack >> 63u) == 0ULL);
    const int64_t s = rpReady ? UbI64(16384u)[v] : rpPtr[v], d = (rpReady ? UbI64(16384u)[v + 1] : rpPtr[v + 1]) - s;
    if (d > 0) {
        if constexpr (RAND_UB) {
            WaitMte2Once(stPack);
            idxOut = s + UniformPickOffsetPos(UbU32(16384u)[rOff], static_cast<uint64_t>(d));
        } else idxOut = s + PickUniformRand<DT_RAND>(randGm, rOff, static_cast<uint64_t>(d));
        PrefetchLine(colPtr + idxOut);
    } else stPack = (stPack & ~static_cast<uint64_t>(bit)) | (static_cast<uint64_t>(ns) << shBits);
}
template <bool RP_UB> static __aicore__ inline void Mode0StepP2(
    uint64_t stPack, const __gm__ int64_t *rpPtr, const __gm__ int64_t *colPtr,
    int64_t &v, int64_t idxIn, int64_t oOff, uint32_t bit, bool needPf) {
    if ((stPack & bit) == 0ULL) return;
    v = colPtr[idxIn];
    if constexpr (!RP_UB) { if (needPf) PrefetchRpPair(rpPtr, v); }
    UbI64(0u)[oOff] = v;
}
template <typename DT_RAND, bool RP_UB, bool MULTI> static __aicore__ inline void RunMode0Slice4(
    const __gm__ int64_t *rpPtr, const __gm__ int64_t *colPtr, GM_ADDR seed, GM_ADDR rand, GM_ADDR out,
    int64_t batchSize, int64_t wStart, int64_t curB, int64_t wl, int64_t numNodes, bool waitOut) {
    constexpr bool kRandUb = (!RP_UB) && (sizeof(DT_RAND) == 4);
    const int64_t outCols = wl + 1;
    UbU64(0x3F00u)[0] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out + static_cast<uint64_t>(wStart * outCols) * 8ULL));
    uint32_t rHeadU = 0u;
    if constexpr (kRandUb) {
        if constexpr (MULTI) SyncPipe<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        int32_t rndBlk = 0;
        rHeadU = static_cast<uint32_t>(RawLaunchRandDma<DT_RAND>(rand, wStart * wl, static_cast<int32_t>(curB * wl), batchSize * wl, 16384u, rndBlk));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    } else if constexpr (RP_UB && !MULTI) {
        RawCopyGm2UbI64(16384u, reinterpret_cast<GM_ADDR>(const_cast<__gm__ int64_t *>(rpPtr)), numNodes + 1LL);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    }
    const __gm__ DT_RAND *randGm = kRandUb ? nullptr : (reinterpret_cast<const __gm__ DT_RAND *>(rand) + wStart * wl);
    int64_t v0 = 0, v1 = 0, v2 = 0, v3 = 0;
    {
        const __gm__ int64_t *seedPtr = reinterpret_cast<const __gm__ int64_t *>(seed) + wStart;
        PrefetchLine(seedPtr);
        if constexpr (!kRandUb) {
            const __gm__ DT_RAND *rPf = randGm;
            PrefetchLine(rPf);
            if (__builtin_expect(curB == 4, 1)) {
                rPf += wl; PrefetchLine(rPf); rPf += wl; PrefetchLine(rPf); rPf += wl; PrefetchLine(rPf);
            } else {
                if (curB > 1) { rPf += wl; PrefetchLine(rPf); }
                if (curB > 2) { rPf += wl; PrefetchLine(rPf); }
            }
        }
        v0 = seedPtr[0];
        UbI64(0u)[0] = v0;
        if constexpr (!RP_UB || !MULTI) PrefetchRpPair(rpPtr, v0);
        if (__builtin_expect(curB == 4, 1)) {
            v1 = seedPtr[1]; v2 = seedPtr[2]; v3 = seedPtr[3];
            UbI64(0u)[outCols] = v1; UbI64(0u)[2 * outCols] = v2; UbI64(0u)[3 * outCols] = v3;
            if constexpr (!RP_UB || !MULTI) { PrefetchRpPair(rpPtr, v1); PrefetchRpPair(rpPtr, v2); PrefetchRpPair(rpPtr, v3); }
        } else {
            if (curB > 1) { v1 = seedPtr[1]; UbI64(0u)[outCols] = v1; if constexpr (!RP_UB || !MULTI) PrefetchRpPair(rpPtr, v1); }
            if (curB > 2) { v2 = seedPtr[2]; UbI64(0u)[2 * outCols] = v2; if constexpr (!RP_UB || !MULTI) PrefetchRpPair(rpPtr, v2); }
        }
    }
    constexpr bool kHasMte2 = kRandUb || (RP_UB && !MULTI);
    uint64_t stPack = ((1ULL << static_cast<uint32_t>(curB)) - 1ULL) | (static_cast<uint64_t>(curB) << 40u) |
                      (static_cast<uint64_t>(rHeadU) << 48u) | (kHasMte2 ? (1ULL << 63u) : 0ULL);
    int64_t step = 0;
    #pragma clang loop unroll(disable)
    for (; step < wl; ++step) {
        if (((0x0117u >> static_cast<uint32_t>(stPack & 0xFu)) & 1u) != 0u) break;
        const int64_t ns = step + 1, rOff0 = (kRandUb ? static_cast<int64_t>((stPack >> 48u) & 0xFFULL) : 0LL) + step;
        int64_t idx0 = 0, idx1 = 0, idx2 = 0, idx3 = 0;
        Mode0StepP1<DT_RAND, RP_UB, kRandUb>(stPack, rpPtr, colPtr, randGm, v0, idx0, rOff0, 1u, 8u, ns);
        Mode0StepP1<DT_RAND, RP_UB, kRandUb>(stPack, rpPtr, colPtr, randGm, v1, idx1, rOff0 + wl, 2u, 16u, ns);
        Mode0StepP1<DT_RAND, RP_UB, kRandUb>(stPack, rpPtr, colPtr, randGm, v2, idx2, rOff0 + 2 * wl, 4u, 24u, ns);
        Mode0StepP1<DT_RAND, RP_UB, kRandUb>(stPack, rpPtr, colPtr, randGm, v3, idx3, rOff0 + 3 * wl, 8u, 32u, ns);
        if ((stPack & 0xFu) == 0ULL) break;
        uint64_t dpNow = (stPack >> 8u) & 0xFFFFFFFFULL;
        if (dpNow != 0ULL) {
            DrainOneDeadTail(dpNow, wl, outCols);
            stPack = (stPack & 0xFFFFFF00000000FFULL) | (dpNow << 8u);
        }
        const bool needPf = (ns < wl);
        Mode0StepP2<RP_UB>(stPack, rpPtr, colPtr, v0, idx0, ns, 1u, needPf);
        Mode0StepP2<RP_UB>(stPack, rpPtr, colPtr, v1, idx1, outCols + ns, 2u, needPf);
        Mode0StepP2<RP_UB>(stPack, rpPtr, colPtr, v2, idx2, 2 * outCols + ns, 4u, needPf);
        Mode0StepP2<RP_UB>(stPack, rpPtr, colPtr, v3, idx3, 3 * outCols + ns, 8u, needPf);
        if constexpr (RP_UB && !MULTI) { if (needPf) WaitMte2Once(stPack); }
    }
    uint64_t dpEarly = (stPack >> 8u) & 0xFFFFFFFFULL;
    const uint32_t remAl = static_cast<uint32_t>(stPack & 0xFu);
    if (remAl != 0u && step < wl) {
        if constexpr (kHasMte2) WaitMte2Once(stPack);
        const int32_t k = (remAl >= 4u) ? ((remAl & 4u) ? 2 : 3) : ((remAl & 1u) ? 0 : 1);
        int64_t vk = (k == 0) ? v0 : ((k == 1) ? v1 : ((k == 2) ? v2 : v3));
        __ubuf__ int64_t *rk = UbI64(0u) + static_cast<int64_t>(k) * outCols;
        const int64_t rBase = (kRandUb ? static_cast<int64_t>((stPack >> 48u) & 0xFFULL) : 0LL) + static_cast<int64_t>(k) * wl;
        #pragma clang loop unroll(disable)
        for (; step < wl; ++step) {
            uint32_t rvPre = 0u;
            if constexpr (RP_UB) {
                if constexpr (sizeof(DT_RAND) == 4) rvPre = reinterpret_cast<const __gm__ uint32_t *>(randGm)[rBase + step];
                else rvPre = static_cast<uint32_t>(reinterpret_cast<const __gm__ uint16_t *>(randGm)[rBase + step]);
            } else if constexpr (kRandUb) {
                rvPre = UbU32(16384u)[rBase + step];
            }
            const int64_t s = RP_UB ? UbI64(16384u)[vk] : rpPtr[vk], d = (RP_UB ? UbI64(16384u)[vk + 1] : rpPtr[vk + 1]) - s;
            if (d <= 0) { FillDeadTailUb(rk, step + 1, wl, vk); break; }
            int64_t off = 0;
            if constexpr (RP_UB) {
                off = (sizeof(DT_RAND) == 4) ? UniformPickOffsetPos(rvPre, static_cast<uint64_t>(d)) : UniformPickOffsetHalfPos(static_cast<uint16_t>(rvPre), static_cast<uint64_t>(d));
            } else if constexpr (kRandUb) off = UniformPickOffsetPos(rvPre, static_cast<uint64_t>(d));
            else off = PickUniformRand<DT_RAND>(randGm, rBase + step, static_cast<uint64_t>(d));
            const int64_t idx1 = s + off;
            if (dpEarly != 0ULL) {
                PrefetchLine(colPtr + idx1);
                DrainOneDeadTail(dpEarly, wl, outCols);
            }
            vk = colPtr[idx1];
            if constexpr (!RP_UB) { if (step + 1 < wl) PrefetchRpPair(rpPtr, vk); }
            rk[step + 1] = vk;
        }
    }
    #pragma clang loop unroll(disable)
    while (dpEarly != 0ULL) DrainOneDeadTail(dpEarly, wl, outCols);
    if constexpr (kHasMte2) WaitMte2Once(stPack);
    RawFlushOutI64(reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(UbU64(0x3F00u)[0])), 0LL,
                   static_cast<int64_t>((stPack >> 40u) & 7ULL) * outCols, 0u, MULTI ? waitOut : false);
}
template <typename DT_RAND, bool RP_UB> static __aicore__ __attribute__((cold, noinline)) void RunMode0MultiChunkCold(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out, const __gm__ RandomWalkTilingData *td,
    int64_t batchSize, int64_t wStart, int64_t wEnd) {
    const int64_t wl = static_cast<int64_t>(td->walkLength), numNodes = static_cast<int64_t>(td->numNodes);
    if constexpr (RP_UB) {
        RawCopyGm2UbI64(16384u, rowptr, numNodes + 1LL);
        SyncPipe<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    }
    const __gm__ int64_t *rpPtr = reinterpret_cast<const __gm__ int64_t *>(rowptr), *colPtr = reinterpret_cast<const __gm__ int64_t *>(col);
    for (int64_t bw = wStart; bw < wEnd; bw += 4) {
        const int64_t cb = (bw + 4 < wEnd) ? 4 : (wEnd - bw);
        RunMode0Slice4<DT_RAND, RP_UB, true>(rpPtr, colPtr, seed, rand, out, batchSize, bw, cb, wl, numNodes, bw + cb < wEnd);
    }
    RW_KERNEL_EXIT_BARRIER();
}
template <typename DT_RAND, bool RP_UB> static __aicore__ inline void RunMode0Core4(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out, GM_ADDR tiling) {
    int64_t batchSize = 0, wStart = 0, wEnd = 0, wl = 0, numNodes = 0;
    {
        const __gm__ RandomWalkTilingData *td = reinterpret_cast<const __gm__ RandomWalkTilingData *>(tiling);
        if (!SliceCoreFast(td, batchSize, wStart, wEnd)) return;
        if (__builtin_expect(wEnd - wStart > 4, 0)) {
            RunMode0MultiChunkCold<DT_RAND, RP_UB>(rowptr, col, seed, rand, out, td, batchSize, wStart, wEnd);
            return;
        }
        wl = static_cast<int64_t>(td->walkLength);
        numNodes = static_cast<int64_t>(td->numNodes);
    }
    RunMode0Slice4<DT_RAND, RP_UB, false>(reinterpret_cast<const __gm__ int64_t *>(rowptr), reinterpret_cast<const __gm__ int64_t *>(col),
                                          seed, rand, out, batchSize, wStart, wEnd - wStart, wl, numNodes, false);
    RW_KERNEL_EXIT_BARRIER();
}
enum Mode0VecCsr : uint32_t {
    kM0Out = 0x00000u, kM0RpRaw = 0x04000u, kM0ColRaw = 0x06200u, kM0RpByte = 0x0A400u,
    kM0RpNext = 0x0B500u, kM0DegF = 0x0C600u, kM0RpIdx = 0x0D700u, kM0ColByte = 0x0E800u,
    kM0SeedRaw = 0x10900u, kM0RandF32 = 0x10D00u, kM0RandHi = 0x13000u, kM0RandLo = 0x15300u,
    kM0RandHalf = 0x17500u, kM0ZeroW = 0x18700u, kM0StepBuf = 0x18800u, kM0OutIdx = 0x1C900u,
    kM0S = 0x20A00u, kM0DegFL = 0x20B00u, kM0HiL = 0x20C00u, kM0LoL = 0x20D00u,
    kM0Sum = 0x20E00u, kM0Q = 0x20F00u, kM0Q4 = 0x21000u, kM0QM1 = 0x21100u,
    kM0RandOff = 0x21200u, kM0Zero = 0x21300u, kM0OneM1 = 0x21400u,
    kM0MaskHi = 0x21500u, kM0MaxE = 0x21600u, kM0End = 0x21700u
};
RW_STATIC_ASSERT_UB(kM0End);
template <typename DT_RAND> static __aicore__ inline void RunMode0VecUbCsr(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out, GM_ADDR tiling) {
    AscendC::InitSocState();
    const __gm__ RandomWalkTilingData *td = reinterpret_cast<const __gm__ RandomWalkTilingData *>(tiling);
    int64_t batchSize = 0, wStart = 0, wEnd = 0;
    if (!SliceCoreFast(td, batchSize, wStart, wEnd)) return;
    const int32_t numNodes = td->numNodes, numEdges = td->numEdges, wl = td->walkLength, outCols = wl + 1;
    const int64_t curB = wEnd - wStart;
    RawCopyGm2UbI64(kM0RpRaw, rowptr, static_cast<int64_t>(numNodes + 1));
    RawCopyGm2UbI64(kM0ColRaw, col, static_cast<int64_t>(numEdges));
    RawCopyGm2UbI64(kM0SeedRaw, seed + static_cast<uint64_t>(wStart) * 8ULL, curB);
    int32_t rndBlk = 0;
    const int32_t randHead = RawLaunchRandDma<DT_RAND>(rand, wStart * static_cast<int64_t>(wl), static_cast<int32_t>(curB) * wl,
                                                       batchSize * static_cast<int64_t>(wl), (sizeof(DT_RAND) == 2) ? kM0RandHalf : kM0RandF32, rndBlk);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
#if RW_ON_DEVICE
    const uint8_t nReps = static_cast<uint8_t>(((numNodes + 63) & ~63) >> 6), eReps = static_cast<uint8_t>(((numEdges + 63) & ~63) >> 6), rReps = static_cast<uint8_t>(((rndBlk + 63) & ~63) >> 6);
    const int32_t nGrps = static_cast<int32_t>((curB + 3LL) >> 2);
    const uint32_t grpBytes = static_cast<uint32_t>(outCols) * 32u;
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(UbU32(kM0Zero), 0u, 1, 1, 1, 8, 0);
    vector_dup(UbU32(kM0ZeroW), 0u, 1, 1, 1, 8, 0);
    vector_dup(UbU32(kM0OneM1), 0x3F7FFFFFu, 1, 1, 1, 8, 0);
    vector_dup(UbU32(kM0MaskHi), 0xFFFFF000u, 1, 1, 1, 8, 0);
    vector_dup(UbU32(kM0MaxE), static_cast<uint32_t>(numEdges - 1), 1, 1, 1, 8, 0);
    const uint32_t outIdxPadB = ((static_cast<uint32_t>(curB) * static_cast<uint32_t>(outCols) * 8u) + 255u) & ~255u;
    if (outIdxPadB > grpBytes) ZeroUbBytes32B(kM0OutIdx + grpBytes, outIdxPadB - grpBytes);
    Set4U64(UbU64(kM0RpIdx), 0x0000000800000004ULL, 0x000000100000000CULL, 0x0000001800000014ULL, 0x000000200000001CULL);
    #pragma clang loop unroll(disable)
    for (int32_t b = 0; b < 4; ++b)
        for (int32_t j = 0; j < outCols; ++j) UbU64(kM0OutIdx)[b * outCols + j] = static_cast<uint64_t>(256u + static_cast<uint32_t>(b) * 4u + static_cast<uint32_t>(j) * 256u);
    const uint32_t stepU = static_cast<uint32_t>(wl * 4), b0 = static_cast<uint32_t>(randHead * 4);
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k)
        UbU64(kM0RandOff)[k] = static_cast<uint64_t>(b0 + stepU * (k * 2u)) | (static_cast<uint64_t>(b0 + stepU * (k * 2u + 1u)) << 32u);
    SyncPipe<AscendC::HardEvent::S_V>();
    for (uint32_t s = 8u; s <= 32u; s <<= 1u) {
        set_vector_mask(0ULL, (1ULL << s) - 1ULL);
        vadds(UbI32(kM0RpIdx + s * 4u), UbI32(kM0RpIdx), static_cast<int32_t>(s * 4u), 1, 1, 1, 8, 8);
        vadds(UbI32(kM0RandOff + s * 4u), UbI32(kM0RandOff), wl * 4 * static_cast<int32_t>(s), 1, 1, 1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }
    set_vector_mask(0ULL, ~0ULL);
    for (int32_t w = 64, nPad64 = (numNodes + 63) & ~63; w < nPad64; w <<= 1) {
        vadds(UbI32(kM0RpIdx + static_cast<uint32_t>(w) * 4u), UbI32(kM0RpIdx), w * 4, static_cast<uint8_t>(((nPad64 - w < w) ? (nPad64 - w) : w) >> 6), 1, 1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }
    if (nGrps > 1) {
        const uint32_t grpU32 = static_cast<uint32_t>(outCols) * 8u, full64 = grpU32 >> 6u, rem = grpU32 & 63u;
        for (int32_t p = 0; p < 2; ++p) {
            const uint32_t cnt = (p == 0) ? full64 : rem;
            if (cnt == 0u) continue;
            set_vector_mask(0ULL, 0x5555555555555555ULL & ((p == 0) ? ~0ULL : ((1ULL << rem) - 1ULL)));
            const uint32_t tOff = (p == 0) ? 0u : (full64 * 256u);
            const uint8_t rp = (p == 0) ? static_cast<uint8_t>(full64) : 1u;
            #pragma clang loop unroll(disable)
            for (int32_t g = 1; g < nGrps; ++g)
                vadds(UbI32(kM0OutIdx + static_cast<uint32_t>(g) * grpBytes + tOff), UbI32(kM0OutIdx + tOff), g * 16, rp, 1, 1, 8, 8);
        }
        set_vector_mask(0ULL, ~0ULL);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    CompactI64ToU32UbNoBar(kM0RpByte, kM0RpRaw, numNodes + 1);
    CompactI64ToU32UbNoBar(kM0ColByte, kM0ColRaw, numEdges);
    CompactI64ToU32UbNoBar(kM0StepBuf, kM0SeedRaw, static_cast<int32_t>(curB));
    if constexpr (sizeof(DT_RAND) == 2) vconv_f162f32(UbF32(kM0RandF32), UbF16(kM0RandHalf), rReps, 1, 1, 8, 4);
    AscendC::PipeBarrier<PIPE_V>();
    vgather(UbU32(kM0RpNext), UbU32(kM0RpIdx), kM0RpByte, 8u, nReps);
    vshl(UbI32(kM0ColByte), UbI32(kM0ColByte), 2u, eReps, 1, 1, 8, 8);
    vmax(UbF32(kM0RandF32), UbF32(kM0RandF32), UbF32(kM0Zero), rReps, 1, 1, 0, 8, 8, 0);
    if (curB < 64) {
        set_vector_mask(0ULL, (~0ULL) << static_cast<uint32_t>(curB));
        vector_dup(UbI32(kM0StepBuf), 0, 1, 1, 1, 8, 0);
        vector_dup(UbI32(kM0RandOff), 0, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, ~0ULL);
    }
    AscendC::PipeBarrier<PIPE_V>();
    vsub(UbI32(kM0RpNext), UbI32(kM0RpNext), UbI32(kM0RpByte), nReps, 1, 1, 1, 8, 8, 8);
    vmax(UbI32(kM0RpByte), UbI32(kM0RpByte), UbI32(kM0Zero), nReps, 1, 1, 0, 8, 8, 0);
    vshl(UbI32(kM0StepBuf), UbI32(kM0StepBuf), 2u, 1, 1, 1, 8, 8);
    vmin(UbF32(kM0RandF32), UbF32(kM0RandF32), UbF32(kM0OneM1), rReps, 1, 1, 0, 8, 8, 0);
    AscendC::PipeBarrier<PIPE_V>();
    vmax(UbI32(kM0RpNext), UbI32(kM0RpNext), UbI32(kM0Zero), nReps, 1, 1, 0, 8, 8, 0);
    vmin(UbI32(kM0RpByte), UbI32(kM0RpByte), UbI32(kM0MaxE), nReps, 1, 1, 0, 8, 8, 0);
    set_vector_mask(~0ULL, ~0ULL);
    vand(UbU16(kM0RandHi), UbU16(kM0RandF32), UbU16(kM0MaskHi), rReps, 1, 1, 1, 8, 8, 0);
    set_vector_mask(0ULL, ~0ULL);
    AscendC::PipeBarrier<PIPE_V>();
    vconv_s322f32(UbF32(kM0DegF), UbI32(kM0RpNext), nReps, 1, 1, 8, 8);
    vshl(UbI32(kM0RpByte), UbI32(kM0RpByte), 2u, nReps, 1, 1, 8, 8);
    vsub(UbF32(kM0RandLo), UbF32(kM0RandF32), UbF32(kM0RandHi), rReps, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    const uint64_t flushPack = static_cast<uint64_t>(outCols) | (static_cast<uint64_t>(curB * outCols) << 8u);
    #pragma clang loop unroll(disable)
    for (int32_t step = 0; step < wl; ++step) {
        const uint32_t curV = kM0StepBuf + static_cast<uint32_t>(step) * 256u;
        vgather(UbU32(kM0S), UbU32(curV), kM0RpByte, 8u, 1);
        vgather(UbU32(kM0DegFL), UbU32(curV), kM0DegF, 8u, 1);
        vgather(UbU32(kM0HiL), UbU32(kM0RandOff), kM0RandHi, 8u, 1);
        vgather(UbU32(kM0LoL), UbU32(kM0RandOff), kM0RandLo, 8u, 1);
        AscendC::PipeBarrier<PIPE_V>();
        vadds(UbI32(kM0RandOff), UbI32(kM0RandOff), 4, 1, 1, 1, 8, 8);
        vmul(UbF32(kM0HiL), UbF32(kM0HiL), UbF32(kM0DegFL), 1, 1, 1, 1, 8, 8, 8);
        vmul(UbF32(kM0LoL), UbF32(kM0LoL), UbF32(kM0DegFL), 1, 1, 1, 1, 8, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        vadd(UbF32(kM0Sum), UbF32(kM0HiL), UbF32(kM0LoL), 1, 1, 1, 1, 8, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        vconv_f322s32f(UbI32(kM0Q), UbF32(kM0Sum), 1, 1, 1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        vconv_s322f32(UbF32(kM0Sum), UbI32(kM0Q), 1, 1, 1, 8, 8);
        vshl(UbI32(kM0Q4), UbI32(kM0Q), 2u, 1, 1, 1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        vsub(UbF32(kM0Sum), UbF32(kM0Sum), UbF32(kM0HiL), 1, 1, 1, 1, 8, 8, 8);
        vadds(UbI32(kM0QM1), UbI32(kM0Q4), -4, 1, 1, 1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        vcmp_gt(UbF32(kM0Sum), UbF32(kM0LoL), 1, 1, 1, 1, 8, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        vsel(UbF32(kM0Q), UbF32(kM0QM1), UbF32(kM0Q4), 1, 1, 1, 1, 8, 8, 8, 0);
        AscendC::PipeBarrier<PIPE_V>();
        vadd(UbI32(kM0S), UbI32(kM0S), UbI32(kM0Q), 1, 1, 1, 1, 8, 8, 8);
        vcmp_gt(UbF32(kM0DegFL), UbF32(kM0Zero), 1, 1, 1, 1, 8, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        vgather(UbU32(kM0Q), UbU32(kM0S), kM0ColByte, 8u, 1);
        AscendC::PipeBarrier<PIPE_V>();
        vsel(UbF32(curV + 256u), UbF32(kM0Q), UbF32(curV), 1, 1, 1, 1, 8, 8, 8, 0);
        AscendC::PipeBarrier<PIPE_V>();
    }
    const int32_t chTot = static_cast<int32_t>(flushPack >> 8u);
    vshr(UbI32(kM0StepBuf), UbI32(kM0StepBuf), 2, static_cast<uint8_t>(flushPack & 0xFFULL), 1, 1, 8, 8, false);
    AscendC::PipeBarrier<PIPE_V>();
    vgather(UbU32(kM0Out), UbU32(kM0OutIdx), kM0ZeroW, 8u, static_cast<uint8_t>(((chTot * 2 + 63) & ~63) >> 6));
    RawFlushOutI64<true>(out, wStart * outCols, static_cast<int64_t>(chTot), kM0Out, false);
#else
    (void)randHead; (void)rndBlk;
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    SyncPipe<AscendC::HardEvent::V_S>();
    for (int32_t b = 0; b < static_cast<int32_t>(curB); ++b) {
        int64_t v = UbI64(kM0SeedRaw)[b];
        UbI64(kM0Out)[b * outCols] = v;
        for (int32_t step = 0; step < wl; ++step) {
            const int64_t s = UbI64(kM0RpRaw)[v], d = UbI64(kM0RpRaw)[v + 1] - s;
            if (d > 0) v = UbI64(kM0ColRaw)[s + PickUniformRand<DT_RAND>(reinterpret_cast<const __gm__ DT_RAND *>(rand), (wStart + b) * wl + step, static_cast<uint64_t>(d))];
            UbI64(kM0Out)[b * outCols + step + 1] = v;
        }
    }
    RawFlushOutI64(out, wStart * outCols, curB * outCols, kM0Out, false);
#endif
    RW_KERNEL_EXIT_BARRIER();
}
// Module 02_mode1_vgather.inl: Zero-Spill Leaf Compact256 Engine (v21)
enum Mode1Ub : uint32_t {
    kM1ColOff = 0x00000u, kM1Rowptr = 0x01200u, kM1RandF32 = 0x01700u,
    kM1Slot0 = 0x02100u, kM1SlotStride = 0x0C00u, kM1EwOff = 0x0000u, kM1S16Off = 0x0900u, kM1BsOff = 0x0A00u,
    kM1NodeWt0 = 0x03A00u, kM1NodeWt1 = 0x03C00u,
    kM1W1Vec = 0x03E00u, kM1W2Vec = 0x03F00u, kM1BmScr = 0x04000u,
    kM1Cfg = 0x04200u, kM1Surv = 0x04300u, kM1Out = 0x04500u, kM1Col4 = 0x05700u,
    kM1EdgeBm = 0x06800u, kM1RpTmp = 0x06800u, kM1ColTmp = 0x07100u,
    kM1NwPool = 0x25C00u, kM1Lut = 0x2BC00u, kM1End = 0x2DC00u
};
RW_STATIC_ASSERT_UB(kM1End);
static __aicore__ inline uint64_t CommitM1Step(uint64_t cMeta, uint32_t nxtU, uint32_t prevU, uint32_t nxtStep) {
    UbI64(kM1Out)[static_cast<uint32_t>((cMeta >> 50u) & 0x3FFu) + nxtStep] = static_cast<int64_t>(nxtU);
    return (cMeta & 0xFFFDFFFFFF000000ULL) | static_cast<uint64_t>(nxtU) | (static_cast<uint64_t>(prevU) << 8u) | (static_cast<uint64_t>(nxtStep) << 16u);
}
static __aicore__ __attribute__((noinline)) void IssueMode1SparseTablePipeV(uint64_t g4) {
    const int32_t alN = static_cast<int32_t>(g4 & 0xFFFFu), nBmWords = (alN <= 128) ? 4 : 8;
    const uint32_t eStr = static_cast<uint32_t>((g4 >> 16u) & 0xFFFFu) << 5u, s8L = static_cast<uint32_t>((g4 >> 32u) & 0xFFFFu) << 5u;
    const int32_t maxStLvl = static_cast<int32_t>((g4 >> 48u) & 0xFFu), ePad64 = static_cast<int32_t>(g4 >> 56u) << 6, nB8 = ePad64 >> 3;
    const uint32_t e2Off = kM1EdgeBm + eStr, e4Off = e2Off + eStr, st8Off = e4Off + eStr;
    const uint32_t rowBytes = static_cast<uint32_t>(ePad64) * 4u, lutStride = static_cast<uint32_t>(alN) * 4u;
    const uint32_t rowsOff = (e2Off + 255u) & ~255u, zeroRowOff = rowsOff + static_cast<uint32_t>(nBmWords) * rowBytes;
#if RW_ON_DEVICE
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    for (int32_t w = 1; w < nBmWords; ++w)
        vadds(UbI32(kM1Lut + static_cast<uint32_t>(w) * (lutStride + 128u)), UbI32(kM1Lut), 0, 1, 1, 1, 8, 8);
    const uint8_t eReps = static_cast<uint8_t>(ePad64 >> 6), repS = static_cast<uint8_t>(ePad64 >> 3);
    set_vector_mask(0ULL, ~0ULL);
    vshl(UbI32(kM1Col4), UbI32(kM1ColOff), 1u, eReps, 1, 1, 8, 8);
    if (nBmWords < 8) RawFill256B(zeroRowOff, 0u, eReps);
    AscendC::PipeBarrier<PIPE_V>();
    #pragma clang loop unroll(disable)
    for (int32_t w = 0; w < nBmWords; ++w)
        vgather(UbU32(rowsOff + static_cast<uint32_t>(w) * rowBytes), UbU32(kM1Col4), kM1Lut + static_cast<uint32_t>(w) * lutStride, 8u, eReps);
    AscendC::PipeBarrier<PIPE_V>();
    uint64_t srcList[16], dstList[16];
    #pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
        const uint64_t rb = (k < nBmWords) ? (static_cast<uint64_t>(rowsOff) + static_cast<uint64_t>(k) * rowBytes) : static_cast<uint64_t>(zeroRowOff);
        srcList[k] = rb;
        srcList[8 + k] = rb + 32ULL;
        dstList[2 * k] = static_cast<uint64_t>(kM1EdgeBm) + static_cast<uint64_t>(k) * 32ULL;
        dstList[2 * k + 1] = static_cast<uint64_t>(kM1EdgeBm) + static_cast<uint64_t>(8 + k) * 32ULL;
    }
    const uint8_t tdReps = static_cast<uint8_t>(ePad64 >> 4);
    AscendC::TransDataTo5HD<uint32_t>(dstList, srcList, AscendC::TransDataTo5HDParams{false, false, tdReps, static_cast<uint16_t>((tdReps > 1u) ? 16u : 0u), static_cast<uint16_t>((tdReps > 1u) ? 2u : 0u)});
    AscendC::PipeBarrier<PIPE_V>();
    RawFill256B(kM1EdgeBm + static_cast<uint32_t>(ePad64) * 32u, 0u, 1u);
    RawFill256B(e2Off + static_cast<uint32_t>(ePad64) * 32u, 0u, 1u);
    RawFill256B(e4Off + static_cast<uint32_t>(ePad64) * 32u, 0u, 1u);
    AscendC::PipeBarrier<PIPE_V>();
    set_vector_mask(~0ULL, ~0ULL);
    vor(UbU16(e2Off), UbU16(kM1EdgeBm), UbU16(kM1EdgeBm + 32u), repS, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vor(UbU16(e4Off), UbU16(e2Off), UbU16(e2Off + 64u), repS, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vor(UbU16(st8Off), UbU16(e4Off), UbU16(e4Off + 128u), static_cast<uint8_t>(nB8 >> 3), 1, 8, 8, 8, 64, 64);
    AscendC::PipeBarrier<PIPE_V>();
    #pragma clang loop unroll(disable)
    for (int32_t lvl = 1; lvl <= maxStLvl; ++lvl) {
        const int32_t sp = 1 << (lvl - 1);
        const uint32_t pb = st8Off + static_cast<uint32_t>(lvl - 1) * s8L;
        vor(UbU16(pb + s8L), UbU16(pb), UbU16(pb + static_cast<uint32_t>(sp) * 32u), static_cast<uint8_t>((nB8 - sp + 7) >> 3), 1, 1, 1, 8, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }
#else
    (void)nBmWords; (void)rowBytes; (void)lutStride; (void)rowsOff; (void)zeroRowOff;
    ZeroUbBytes32B(kM1EdgeBm, static_cast<uint32_t>(ePad64 + 8) * 32u);
    for (int32_t i = 0; i < ePad64; ++i) UbU32(kM1EdgeBm + static_cast<uint32_t>(i) * 32u)[(UbU32(kM1ColOff)[i] >> 1u) >> 5u] = 1u << ((UbU32(kM1ColOff)[i] >> 1u) & 31u);
    for (int32_t i = 0; i < ePad64; ++i) RawOrU16(e2Off + static_cast<uint32_t>(i) * 32u, kM1EdgeBm + static_cast<uint32_t>(i) * 32u, kM1EdgeBm + static_cast<uint32_t>(i + 1) * 32u, 32u, 1u);
    for (int32_t i = 0; i < ePad64; ++i) RawOrU16(e4Off + static_cast<uint32_t>(i) * 32u, e2Off + static_cast<uint32_t>(i) * 32u, e2Off + static_cast<uint32_t>(i + 2) * 32u, 32u, 1u);
    for (int32_t i = 0; i < nB8; ++i) RawOrU16(st8Off + static_cast<uint32_t>(i) * 32u, e4Off + static_cast<uint32_t>(i) * 256u, e4Off + static_cast<uint32_t>(i) * 256u + 128u, 32u, 1u);
    for (int32_t lvl = 1; lvl <= maxStLvl; ++lvl)
        for (int32_t i = 0, sp = 1 << (lvl - 1); i + sp < nB8; ++i)
            RawOrU16(st8Off + static_cast<uint32_t>(lvl) * s8L + static_cast<uint32_t>(i) * 32u, st8Off + static_cast<uint32_t>(lvl - 1) * s8L + static_cast<uint32_t>(i) * 32u, st8Off + static_cast<uint32_t>(lvl - 1) * s8L + static_cast<uint32_t>(i + sp) * 32u, 32u, 1u);
#endif
    RawSetCmpMaskAddr(kM1BmScr + 256u, kM1BmScr + 96u);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
}
static __aicore__ inline void BuildAndEvalM1Slot(
    uint32_t curK, uint32_t prevU32, int32_t ps, int32_t pdeg, int32_t s, int32_t deg, bool isSub,
    uint64_t g4, uint64_t hPack, uint64_t pMask) {
    const uint32_t sbV = (curK == 0u) ? kM1Slot0 : (kM1Slot0 + kM1SlotStride);
    const int32_t alN = static_cast<int32_t>(g4 & 0xFFFFu);
    const bool hasPool = (alN == 128) && ((g4 >> 56u) <= 8ULL);
    const bool usePool = hasPool && (!isSub) && (pdeg > 0);
    const uint32_t nwOff = usePool ? (kM1NwPool + (prevU32 << 8u)) : ((curK == 0u) ? kM1NodeWt0 : kM1NodeWt1);
    SyncSlot<AscendC::HardEvent::S_V>(curK == 0u);
    bool needBuild = true;
    if (usePool) {
        const uint64_t bit = 1ULL << (prevU32 & 63u);
        needBuild = ((pMask & bit) == 0ULL);
        if (needBuild) UbU64(kM1Cfg + 128u)[prevU32 >> 6u] = pMask | bit;
    } else if (!hasPool) {
        needBuild = (UbU32(kM1Cfg + 112u)[curK] != prevU32) || isSub;
    }
    if (needBuild) {
        if (isSub || pdeg <= 0) {
            const uint32_t wFill = isSub ? static_cast<uint32_t>((hPack >> 16u) & 0xFFFFu) : static_cast<uint32_t>((hPack >> 32u) & 0xFFFFu);
            RawFill256B(nwOff, wFill | (wFill << 16u), static_cast<uint8_t>(alN >> 7));
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            const uint32_t eStr = static_cast<uint32_t>((g4 >> 16u) & 0xFFFFu) << 5u, s8L = static_cast<uint32_t>((g4 >> 32u) & 0xFFFFu) << 5u;
            const int32_t pe = ps + pdeg;
            const uint32_t e2 = kM1EdgeBm + eStr, e4 = e2 + eStr, st8 = e4 + eStr, dstBm = kM1BmScr + 96u;
            SetMask(0ULL, 0xFFFFULL);
            if (pdeg == 1) RawOrU16(dstBm, kM1EdgeBm + static_cast<uint32_t>(ps) * 32u, kM1EdgeBm + static_cast<uint32_t>(ps) * 32u, 32u, 1u);
            else if (pdeg <= 4) RawOrU16(dstBm, e2 + static_cast<uint32_t>(ps) * 32u, e2 + static_cast<uint32_t>(pe - 2) * 32u, 32u, 1u);
            else if (pdeg <= 8) RawOrU16(dstBm, e4 + static_cast<uint32_t>(ps) * 32u, e4 + static_cast<uint32_t>(pe - 4) * 32u, 32u, 1u);
            else {
                const int32_t b0 = (ps + 7) >> 3, b1 = pe >> 3, bCnt = (pdeg <= 16) ? 0 : (b1 - b0);
                RawOrU16(kM1BmScr, e4 + static_cast<uint32_t>(ps) * 32u, e4 + static_cast<uint32_t>(ps + 4) * 32u, 32u, 1u);
                RawOrU16(kM1BmScr + 32u, e4 + static_cast<uint32_t>(pe - 8) * 32u, e4 + static_cast<uint32_t>(pe - 4) * 32u, 32u, 1u);
                if (bCnt > 0) {
                    const int32_t lvl = (bCnt <= 1) ? 0 : (31 - __builtin_clz(static_cast<uint32_t>(bCnt - 1)));
                    const uint32_t lb = st8 + static_cast<uint32_t>(lvl) * s8L;
                    RawOrU16(kM1BmScr + 64u, lb + static_cast<uint32_t>(b0) * 32u, lb + static_cast<uint32_t>(b1 - (1 << lvl)) * 32u, 32u, 1u);
                }
                AscendC::PipeBarrier<PIPE_V>();
                RawOrU16((bCnt <= 0) ? dstBm : kM1BmScr, kM1BmScr, kM1BmScr + 32u, 32u, 1u);
                if (bCnt > 0) {
                    AscendC::PipeBarrier<PIPE_V>();
                    RawOrU16(dstBm, kM1BmScr, kM1BmScr + 64u, 32u, 1u);
                }
            }
            SetMask(~0ULL, ~0ULL);
            AscendC::PipeBarrier<PIPE_V>();
            RawSelectNodeWtF16<false>(nwOff, dstBm, kM1BmScr + 256u, kM1W1Vec, kM1W2Vec, alN);
        }
        PinU16Ub(nwOff, prevU32, static_cast<uint16_t>(hPack & 0xFFFFu));
        if (!hasPool) UbU32(kM1Cfg + 112u)[curK] = isSub ? 0xFFFFFFFFu : prevU32;
    }
    const int32_t sAl = s & ~7, hPad = s - sAl, tSpan = hPad + deg, cSpan128 = (tSpan + 127) & ~127, reps = cSpan128 >> 7;
    RawGatherAndMaskF16(sbV + kM1EwOff, nwOff, kM1ColOff + static_cast<uint32_t>(sAl) * 4u, cSpan128, reps, hPad, tSpan);
    RawSub16AndBlkReduceF16<true>(sbV + kM1EwOff, sbV + kM1S16Off, sbV + kM1BsOff, reps, reps > 2, tSpan <= 16);
    SetSlot<AscendC::HardEvent::V_S>(curK == 0u);
}
static __aicore__ inline int32_t AdvanceQuad4M1(uint64_t q0, uint64_t q1, uint64_t q2, uint64_t q3, uint64_t th, uint64_t &pr) {
    constexpr uint64_t kMul4 = 0x0001000100010001ULL;
    const uint64_t s0 = (q0 * kMul4) >> 48u, s1 = (q1 * kMul4) >> 48u, s2 = (q2 * kMul4) >> 48u;
    uint64_t q = q0;
    int32_t base = 0;
    if (pr + s0 <= th) {
        pr += s0;
        if (pr + s1 <= th) {
            pr += s1;
            if (pr + s2 <= th) { pr += s2; q = q3; base = 12; }
            else { q = q2; base = 8; }
        } else { q = q1; base = 4; }
    }
    return base + StepQuadU16(q, 3, th, pr);
}
static __aicore__ inline uint32_t PickM1SlotFast(uint32_t sb, uint64_t cp) {
    constexpr uint64_t kMul4 = 0x0001000100010001ULL;
    const int32_t cs = static_cast<int32_t>(cp & 0xFFFFu), cdeg = static_cast<int32_t>((cp >> 16u) & 0xFFFFu), hpad = cs & 7, tspan = hpad + cdeg;
    const uint32_t crv = static_cast<uint32_t>(cp >> 32u);
    uint64_t th = 0ULL, pr = 0ULL;
    int32_t s16Win = 0;
    if (tspan <= 16) {
        th = ExactThreshFastU24(static_cast<uint64_t>(UbU32(sb + kM1S16Off)[0] & 0xFFFFu), crv);
    } else if (tspan <= 256) {
        const __ubuf__ uint64_t *pS16 = UbU64(sb + kM1S16Off);
        if (tspan <= 128) {
            const uint64_t q0 = pS16[0], q1 = pS16[1];
            const uint64_t s0 = (q0 * kMul4) >> 48u, s1 = (q1 * kMul4) >> 48u;
            th = ExactThreshFastU24(s0 + s1, crv);
            s16Win = (s0 <= th) ? (pr = s0, 4 + StepQuadU16(q1, 3, th, pr)) : StepQuadU16(q0, 3, th, pr);
        } else {
            const uint64_t q0 = pS16[0], q1 = pS16[1], q2 = pS16[2], q3 = pS16[3];
            const uint64_t s0 = (q0 * kMul4) >> 48u, s1 = (q1 * kMul4) >> 48u, s2 = (q2 * kMul4) >> 48u, s3 = (q3 * kMul4) >> 48u;
            th = ExactThreshFastU24(s0 + s1 + s2 + s3, crv);
            s16Win = AdvanceQuad4M1(q0, q1, q2, q3, th, pr);
        }
    } else {
        const int32_t reps = (tspan + 127) >> 7, totalSub16 = (tspan + 15) >> 4;
        const __ubuf__ uint64_t *pBs = UbU64(sb + kM1BsOff);
        const uint64_t b0 = (reps < 4) ? (pBs[0] & ((1ULL << static_cast<uint32_t>(reps << 4)) - 1ULL)) : pBs[0];
        const uint64_t s0 = (b0 * kMul4) >> 48u;
        int32_t bWin = 0;
        if (reps <= 4) {
            th = ExactThreshFastU24(s0, crv);
            bWin = StepQuadU16(b0, reps - 1, th, pr);
        } else {
            const uint64_t b1 = (reps < 8) ? (pBs[1] & ((1ULL << static_cast<uint32_t>((reps - 4) << 4)) - 1ULL)) : pBs[1];
            th = ExactThreshFastU24(s0 + ((b1 * kMul4) >> 48u), crv);
            bWin = (s0 <= th) ? (pr = s0, 4 + StepQuadU16(b1, reps - 5, th, pr)) : StepQuadU16(b0, 3, th, pr);
        }
        const int32_t s16Base = bWin << 3, s16Cnt = (s16Base + 8 < totalSub16) ? 8 : (totalSub16 - s16Base);
        const __ubuf__ uint64_t *pS16 = UbU64(sb + kM1S16Off + static_cast<uint32_t>(s16Base) * 2u);
        const uint64_t sq0 = pS16[0], sq1 = pS16[1], sq0Sum = (sq0 * kMul4) >> 48u;
        if (s16Cnt > 4 && pr + sq0Sum <= th) {
            pr += sq0Sum;
            s16Win = s16Base + 4 + StepQuadU16(sq1, s16Cnt - 5, th, pr);
        } else {
            s16Win = s16Base + StepQuadU16(sq0, s16Cnt - 1, th, pr);
        }
    }
    const __ubuf__ uint64_t *pEw = UbU64(sb + kM1EwOff + static_cast<uint32_t>(s16Win << 5));
    const int32_t k = (s16Win << 4) + AdvanceQuad4M1(pEw[0], pEw[1], pEw[2], pEw[3], th, pr) - hpad;
    const int32_t kBeg = ((s16Win << 4) > hpad) ? ((s16Win << 4) - hpad) : 0, kEnd = (((s16Win + 1) << 4) - hpad < cdeg) ? (((s16Win + 1) << 4) - hpad) : cdeg;
    return UbU32(kM1ColOff)[cs + ((k < kBeg) ? kBeg : ((k >= kEnd) ? (kEnd - 1) : k))] >> 1u;
}
static __aicore__ __attribute__((noinline)) void RunMode1Hot(int32_t nSurv) {
    UbU64(kM1Cfg + 112u)[0] = ~0ULL;
    uint64_t cMeta = UbU64(kM1Surv)[0], aMeta = (nSurv > 1) ? UbU64(kM1Surv)[1] : 0ULL;
    uint64_t nk = ((nSurv > 1) ? 4ULL : 2ULL) | (static_cast<uint64_t>(static_cast<uint32_t>(nSurv)) << 16u);
    #pragma clang loop unroll(disable)
    while (((cMeta | aMeta) & (1ULL << 48u)) != 0ULL) {
        const uint32_t curK = static_cast<uint32_t>(nk & 1ULL);
        if ((cMeta & (1ULL << 49u)) != 0ULL) {
            WaitSlot<AscendC::HardEvent::V_S>(curK == 0u);
            const uint32_t nxtU = PickM1SlotFast((curK != 0u) ? (kM1Slot0 + kM1SlotStride) : kM1Slot0, UbU64(kM1Cfg)[12u + curK]);
            cMeta = CommitM1Step(cMeta, nxtU, static_cast<uint32_t>(cMeta & 0xFFu), static_cast<uint32_t>((cMeta >> 16u) & 0xFFu) + 1u);
        }
        #pragma clang loop unroll(disable)
        while ((cMeta & (1ULL << 48u)) != 0ULL) {
            uint32_t cstep = static_cast<uint32_t>((cMeta >> 16u) & 0xFFu);
            const uint32_t clim = static_cast<uint32_t>((cMeta >> 24u) & 0xFFu);
            if (cstep >= clim) {
                if (!PopSurvMeta(nk, kM1Surv, cMeta)) break;
                cstep = static_cast<uint32_t>((cMeta >> 16u) & 0xFFu);
            }
            const uint32_t cv = static_cast<uint32_t>(cMeta & 0xFFu), prevU32 = static_cast<uint32_t>((cMeta >> 8u) & 0xFFu);
            const __ubuf__ int32_t *rpUb = UbI32(kM1Rowptr);
            const int32_t s = rpUb[cv], e = rpUb[cv + 1u], deg = e - s;
            if (deg <= 0) {
                FillDeadTailUb(UbI64(kM1Out) + static_cast<uint32_t>((cMeta >> 50u) & 0x3FFu), static_cast<int64_t>(cstep + 1u), static_cast<int64_t>(clim), static_cast<int64_t>(cv));
                cMeta = (cMeta & ~0xFF0000ULL) | (static_cast<uint64_t>(clim) << 16u);
                continue;
            }
            const uint32_t rvBits = UbU32(kM1RandF32)[static_cast<uint32_t>((cMeta >> 32u) & 0xFFFFu) + cstep];
            const int32_t nxt = PickTrivialBiasedStep(UbU32(kM1ColOff), s, deg, rvBits);
            if (nxt >= 0) { cMeta = CommitM1Step(cMeta, static_cast<uint32_t>(nxt), cv, cstep + 1u); continue; }
            const int32_t ps = rpUb[prevU32], pe = rpUb[prevU32 + 1u], pdeg = pe - ps;
            const uint64_t g4 = UbU64(kM1Cfg)[4], hPack = UbU64(kM1Cfg)[5], pMask = UbU64(kM1Cfg + 128u)[prevU32 >> 6u];
            const bool isSub = (pdeg > 0) && (ps <= s) && (e <= pe);
            const uint16_t w0H = static_cast<uint16_t>(hPack & 0xFFFFu);
            if ((isSub && w0H == static_cast<uint16_t>((hPack >> 16u) & 0xFFFFu)) || (pdeg <= 0 && w0H == static_cast<uint16_t>((hPack >> 32u) & 0xFFFFu))) {
                const uint32_t uNxt = UbU32(kM1ColOff)[s + static_cast<int32_t>(UniformPickOffsetPos(rvBits, static_cast<uint64_t>(deg)))] >> 1u;
                cMeta = CommitM1Step(cMeta, uNxt, cv, cstep + 1u);
                continue;
            }
            UbU64(kM1Cfg)[12u + curK] = static_cast<uint64_t>(static_cast<uint32_t>(s)) | (static_cast<uint64_t>(static_cast<uint32_t>(deg)) << 16u) | (static_cast<uint64_t>(rvBits) << 32u);
            cMeta |= (1ULL << 49u);
            BuildAndEvalM1Slot(curK, prevU32, ps, pdeg, s, deg, isSub, g4, hPack, pMask);
            break;
        }
        SwapU64(cMeta, aMeta);
        nk ^= 1ULL;
    }
}
static __aicore__ __attribute__((noinline)) int32_t CollectM1Step0(const __gm__ int64_t *seedBase, uint64_t p3) {
    int32_t nSurv = 0, crb = static_cast<int32_t>(p3 & 0xFFFu);
    const int32_t nSim = static_cast<int32_t>((p3 >> 12u) & 0xFFFu), lMyW = static_cast<int32_t>((p3 >> 24u) & 0xFFFu);
    const int32_t lWl = static_cast<int32_t>((p3 >> 36u) & 0xFFFu), lTail = static_cast<int32_t>((p3 >> 48u) & 0xFFu);
    const uint32_t oc = static_cast<uint32_t>(lWl + 1);
    uint32_t crow = static_cast<uint32_t>(p3 >> 56u);
    const __ubuf__ int32_t *rpUb = UbI32(kM1Rowptr);
    const __ubuf__ uint32_t *colUb = UbU32(kM1ColOff), *rndUb = UbU32(kM1RandF32);
    __ubuf__ int64_t *outUb = UbI64(kM1Out);
    #pragma clang loop unroll(disable)
    for (int32_t b = 0; b < nSim; ++b, crow += oc, crb += lWl) {
        const int32_t clim = (b == lMyW) ? (lTail - 1) : lWl, v0 = static_cast<int32_t>(seedBase[b]);
        outUb[crow] = static_cast<int64_t>(v0);
        if (clim <= 0) continue;
        const int32_t s0 = rpUb[v0], d0 = rpUb[v0 + 1] - s0;
        if (d0 <= 0) { FillDeadTailUb(outUb + crow, 1, static_cast<int64_t>(clim), static_cast<int64_t>(v0)); continue; }
        const int32_t v1 = static_cast<int32_t>(colUb[s0 + static_cast<int32_t>(UniformPickOffsetPos(rndUb[crb], static_cast<uint64_t>(d0)))] >> 1u);
        outUb[crow + 1u] = static_cast<int64_t>(v1);
        if (clim <= 1) continue;
        if (rpUb[v1 + 1] <= rpUb[v1]) FillDeadTailUb(outUb + crow, 2, static_cast<int64_t>(clim), static_cast<int64_t>(v1));
        else UbU64(kM1Surv)[nSurv++] = static_cast<uint64_t>(static_cast<uint32_t>(v1)) | (static_cast<uint64_t>(static_cast<uint32_t>(v0)) << 8u) |
                (1ULL << 16u) | (static_cast<uint64_t>(static_cast<uint32_t>(clim)) << 24u) | (static_cast<uint64_t>(static_cast<uint32_t>(crb)) << 32u) |
                (1ULL << 48u) | (static_cast<uint64_t>(crow) << 50u);
    }
    return nSurv;
}
template <typename DT_RAND> static __aicore__ __attribute__((cold, noinline)) void RunMode1ExtraChunksCold() {
    for (UbU64(kM1Cfg)[11] = static_cast<uint32_t>(UbU64(kM1Cfg)[8]);
         static_cast<int64_t>(UbU64(kM1Cfg)[11]) < static_cast<int64_t>(UbU64(kM1Cfg)[8] >> 32u);
         UbU64(kM1Cfg)[11] += static_cast<uint32_t>(UbU64(kM1Cfg)[9])) {
        const __ubuf__ uint64_t *fl = UbU64(kM1Cfg);
        const int64_t bw = static_cast<int64_t>(fl[11]), wEnd = static_cast<int64_t>(fl[8] >> 32u);
        const int64_t cw = static_cast<int64_t>(static_cast<uint32_t>(fl[9])), wl = static_cast<int64_t>((fl[3] >> 36u) & 0xFFFu);
        const int32_t curW = static_cast<int32_t>((bw + cw < wEnd) ? cw : (wEnd - bw));
        SyncPipe<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        if constexpr (sizeof(DT_RAND) == 2) SyncPipe<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        int32_t rRndBlk = 0;
        const uint32_t rDst = (sizeof(DT_RAND) == 2) ? kM1Slot0 : kM1RandF32;
        const int32_t rHead = RawLaunchRandDma<DT_RAND>(reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(fl[7])), bw * wl, curW * static_cast<int32_t>(wl),
                                                        static_cast<int64_t>(fl[9] >> 32u) * wl, rDst, rRndBlk);
        if constexpr (sizeof(DT_RAND) == 2) {
            SyncPipe<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            ConvF16ToF32Ub(kM1RandF32, kM1Slot0, (rRndBlk + 63) & ~63);
            SetMask(~0ULL, ~0ULL);
            SyncPipe<AscendC::HardEvent::V_S>(EVENT_ID2);
        } else {
            SyncPipe<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        }
        const __gm__ int64_t *seedCur = reinterpret_cast<const __gm__ int64_t *>(static_cast<uintptr_t>(fl[10])) + bw;
        PrefetchLine(seedCur);
        const uint64_t p3 = static_cast<uint64_t>(static_cast<uint32_t>(rHead)) |
                            (static_cast<uint64_t>(static_cast<uint32_t>(curW)) << 12u) |
                            (static_cast<uint64_t>(static_cast<uint32_t>(curW)) << 24u) |
                            (static_cast<uint64_t>(static_cast<uint32_t>(wl)) << 36u);
        const int32_t nSurv = CollectM1Step0(seedCur, p3);
        if (nSurv > 0) RunMode1Hot(nSurv);
        const __ubuf__ uint64_t *fl2 = UbU64(kM1Cfg);
        const int64_t oc = static_cast<int64_t>((fl2[3] >> 36u) & 0xFFFu) + 1;
        RawFlushOutI64(reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(fl2[0])), static_cast<int64_t>(fl2[11]) * oc,
                       static_cast<int64_t>(curW) * oc, kM1Out, static_cast<int64_t>(fl2[11]) + curW < static_cast<int64_t>(fl2[8] >> 32u));
    }
}
template <typename DT_RAND> static __aicore__ inline void RunMode1Compact256(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out, GM_ADDR tiling) {
    AscendC::InitSocState();
    {
        const __gm__ RandomWalkTilingData *td = reinterpret_cast<const __gm__ RandomWalkTilingData *>(tiling);
        const int32_t cid = static_cast<int32_t>(AscendC::GetBlockIdx()), numNodes = td->numNodes, numEdges = td->numEdges;
        const int64_t batchSize = static_cast<int64_t>(td->batchSize), wl = static_cast<int64_t>(td->walkLength), outCols = wl + 1;
        int64_t wStart = 0, wEnd = 0, aBeg = 0, aEnd = 0;
        int32_t headSkip = 0, tailExtra = 0;
        if (!SliceWalkersSeam32B(cid, td, batchSize, outCols, wStart, wEnd, headSkip, tailExtra, aBeg, aEnd)) return;
        const bool seamMode = (headSkip > 0 || tailExtra > 0);
        const int64_t myW = wEnd - wStart, cwMax = static_cast<int64_t>(td->chunkWalkers);
        const int32_t cw0 = static_cast<int32_t>((!seamMode && myW > cwMax) ? cwMax : myW);
        const int32_t simB0 = cw0 + ((seamMode && tailExtra > 0) ? 1 : 0);
        const uint32_t rDst = (sizeof(DT_RAND) == 2) ? kM1Slot0 : kM1RandF32;
        int32_t rRndBlk = 0, rHead = 0;
        if ((cid & 1) == 0) {
            rHead = RawLaunchRandDma<DT_RAND>(rand, wStart * wl, simB0 * static_cast<int32_t>(wl), batchSize * wl, rDst, rRndBlk);
            RawCopyGm2UbI64(kM1RpTmp, rowptr, static_cast<int64_t>(numNodes + 1));
            RawCopyGm2UbI64(kM1ColTmp, col, static_cast<int64_t>(numEdges));
        } else {
            RawCopyGm2UbI64(kM1ColTmp, col, static_cast<int64_t>(numEdges));
            rHead = RawLaunchRandDma<DT_RAND>(rand, wStart * wl, simB0 * static_cast<int32_t>(wl), batchSize * wl, rDst, rRndBlk);
            RawCopyGm2UbI64(kM1RpTmp, rowptr, static_cast<int64_t>(numNodes + 1));
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        const __gm__ int64_t *seedBase = reinterpret_cast<const __gm__ int64_t *>(seed) + wStart;
        PrefetchLine(seedBase);
        PrefetchLine(seedBase + 8);
        const uint64_t hPack = td->invPBits;
        const uint32_t w1H = static_cast<uint32_t>((hPack >> 16u) & 0xFFFFu), w2H = static_cast<uint32_t>((hPack >> 32u) & 0xFFFFu);
        const uint32_t alN = (numNodes <= 128) ? 128u : 256u, nBmWords = (alN <= 128u) ? 4u : 8u;
        const int32_t ePad64 = (numEdges + 63) & ~63, nB8 = ePad64 >> 3;
        const uint32_t eStr = static_cast<uint32_t>(ePad64 + 8) * 32u, s8L = static_cast<uint32_t>(nB8 + 8) * 32u;
        const int32_t maxStLvl = (nB8 <= 2) ? 0 : (31 - __builtin_clz(static_cast<uint32_t>(nB8 - 1)));
        const uint64_t g4 = static_cast<uint64_t>(alN) | (static_cast<uint64_t>(eStr >> 5u) << 16u) | (static_cast<uint64_t>(s8L >> 5u) << 32u) |
                            (static_cast<uint64_t>(static_cast<uint32_t>(maxStLvl)) << 48u) | (static_cast<uint64_t>(static_cast<uint32_t>(ePad64 >> 6)) << 56u);
        __ubuf__ uint64_t *fl = UbU64(kM1Cfg);
        Set4U64(fl, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out)), static_cast<uint64_t>(seamMode ? aBeg : (wStart * outCols)),
                static_cast<uint64_t>(seamMode ? (aEnd - aBeg) : (static_cast<int64_t>(cw0) * outCols)) | (static_cast<uint64_t>(kM1Out + (seamMode ? 32u : 0u)) << 32u),
                static_cast<uint64_t>(static_cast<uint32_t>(rHead)) | (static_cast<uint64_t>(static_cast<uint32_t>(simB0)) << 12u) |
                    (static_cast<uint64_t>(static_cast<uint32_t>(cw0)) << 24u) | (static_cast<uint64_t>(static_cast<uint32_t>(wl)) << 36u) |
                    (static_cast<uint64_t>(static_cast<uint32_t>(tailExtra)) << 48u) | (static_cast<uint64_t>(seamMode ? (4u - static_cast<uint32_t>(headSkip)) : 0u) << 56u));
        Set4U64(fl + 4, g4, hPack, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(seedBase)), static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rand)));
        fl[8] = static_cast<uint64_t>(static_cast<uint32_t>(wStart + cw0)) | (static_cast<uint64_t>(static_cast<uint32_t>(wEnd)) << 32u);
        fl[9] = static_cast<uint64_t>(static_cast<uint32_t>(cwMax)) | (static_cast<uint64_t>(static_cast<uint32_t>(batchSize)) << 32u);
        fl[10] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(seed));
        fl[11] = static_cast<uint64_t>(static_cast<uint32_t>(numNodes)) | (static_cast<uint64_t>(static_cast<uint32_t>(numEdges)) << 16u) |
                 (static_cast<uint64_t>(static_cast<uint32_t>(rRndBlk)) << 32u);
        fl[16] = 0ULL;
        fl[17] = 0ULL;
    }
    {
        const __ubuf__ uint64_t *fl = UbU64(kM1Cfg);
        const uint64_t g4 = fl[4], hPack = fl[5], nnPack = fl[11];
        const uint32_t alN = static_cast<uint32_t>(g4 & 0xFFFFu), nBmWords = (alN <= 128u) ? 4u : 8u;
        const uint32_t w1H = static_cast<uint32_t>((hPack >> 16u) & 0xFFFFu), w2H = static_cast<uint32_t>((hPack >> 32u) & 0xFFFFu);
        const int32_t numNodes = static_cast<int32_t>(nnPack & 0xFFFFu), numEdges = static_cast<int32_t>((nnPack >> 16u) & 0xFFFFu);
        SetMaskNormDev();
        RawFill256B(kM1W1Vec, w1H | (w1H << 16u), 1u);
        RawFill256B(kM1W2Vec, w2H | (w2H << 16u), 1u);
        RawFill256B(kM1Lut, 0u, static_cast<uint8_t>((nBmWords * alN) >> 6u));
        SyncPipe<AscendC::HardEvent::V_S>(EVENT_ID1);
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k)
            UbU64(kM1Lut)[k] = static_cast<uint64_t>(1u << (k * 2u)) | (static_cast<uint64_t>(1u << (k * 2u + 1u)) << 32u);
        SyncPipe<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        CompactI64ToU32UbNoBar(kM1Rowptr, kM1RpTmp, numNodes + 1);
        CompactI64ToU32UbNoBar(kM1ColOff, kM1ColTmp, numEdges);
        if constexpr (sizeof(DT_RAND) == 2) ConvF16ToF32Ub(kM1RandF32, kM1Slot0, (static_cast<int32_t>(nnPack >> 32u) + 63) & ~63);
        AscendC::PipeBarrier<PIPE_V>();
        Shl1U32Ub(kM1ColOff, numEdges);
        ZeroTailColOffUb(kM1ColOff, numEdges);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        IssueMode1SparseTablePipeV(g4);
    }
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    const __ubuf__ uint64_t *fl = UbU64(kM1Cfg);
    const int32_t nSurv0 = CollectM1Step0(reinterpret_cast<const __gm__ int64_t *>(static_cast<uintptr_t>(fl[6])), fl[3]);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
    if (nSurv0 > 0) RunMode1Hot(nSurv0);
    const uint64_t wPack = fl[8];
    const bool hasMore = static_cast<uint32_t>(wPack) < static_cast<uint32_t>(wPack >> 32u);
    RawFlushOutI64(reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(fl[0])), static_cast<int64_t>(fl[1]),
                   static_cast<int64_t>(static_cast<uint32_t>(fl[2])), static_cast<uint32_t>(fl[2] >> 32u), hasMore);
    if (__builtin_expect(hasMore, 0)) RunMode1ExtraChunksCold<DT_RAND>();
    RW_KERNEL_EXIT_BARRIER();
}
// Module 02b_mode2_helpers.inl: Zero-Call Inline All-(p,q) Decoupled Mode 2 (v20)
enum Mode2Ub : uint32_t {
    kM2NonOvTile = 4096u,
    kM2Cfg = 0x00000u, kM2Surv = 0x00100u, kM2OvHits = 0x00300u, kM2CmpAddr = 0x00380u,
    kM2W1Vec = 0x00400u, kM2W2Vec = 0x00500u, kM2BmWork = 0x00600u, kM2BmTmp = 0x00700u,
    kM2SeedUb = 0x00800u, kM2RandF32 = 0x00A00u, kM2CoopBm = 0x00800u,
    kM2TrajUb = 0x01400u, kM2NodeWt0 = 0x02000u, kM2NodeWt1 = 0x03000u,
    kM2CoopCol = 0x04000u, kM2EdgeWt0 = 0x04100u, kM2EdgeWt1 = 0x06100u,
    kM2BlkSum0 = 0x08200u, kM2BlkSum1 = 0x08400u, kM2Sub16_0 = 0x08600u, kM2Sub16_1 = 0x09100u,
    kM2OvMask0 = 0x09C00u, kM2OvMask1 = 0x0A600u, kM2Rowptr = 0x0B000u,
    kM2Super16 = 0x0D100u, kM2Super4 = 0x0DB00u, kM2ColOff = 0x10300u, kM2ChunkPool = 0x23F00u,
    kM2End = 0x2DC00u
};
RW_STATIC_ASSERT_UB(kM2End);
static __aicore__ inline uint64_t M2Cfg(uint32_t i) { return UbU64(kM2Cfg)[i]; }
static __aicore__ inline int32_t M2U16(uint32_t i, uint32_t sh) { return static_cast<int32_t>((M2Cfg(i) >> sh) & 0xFFFFu); }
static __aicore__ inline GM_ADDR M2Ptr(uint32_t i) { return reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(M2Cfg(i))); }
static __aicore__ inline uint32_t M2Sl(uint32_t a, uint32_t b, uint32_t sl) { return (sl == 0u) ? a : b; }
static __aicore__ inline void InitMode2MaskNorm() { AscendC::SetMaskNorm(); }
static __aicore__ inline uint8_t SetBmMaskU16V7(uint32_t bmBytes) {
#if RW_ON_DEVICE
    const uint32_t u16 = bmBytes >> 1u;
    if (u16 < 128u) {
        set_vector_mask((u16 > 64u) ? ((1ULL << (u16 - 64u)) - 1ULL) : 0ULL, (u16 >= 64u) ? ~0ULL : ((1ULL << u16) - 1ULL));
        return 1u;
    }
    set_vector_mask(~0ULL, ~0ULL);
    return static_cast<uint8_t>(u16 >> 7u);
#else
    (void)bmBytes;
    return 1u;
#endif
}
static __aicore__ inline void BuildSuperBmLevel(uint32_t dstBase, uint32_t srcBase, int32_t numGroups, uint32_t bmBytes) {
#if RW_ON_DEVICE
    const uint8_t bBlk = static_cast<uint8_t>(bmBytes >> 5u), s4Blk = static_cast<uint8_t>(bBlk << 2u), rep = static_cast<uint8_t>(numGroups);
    vor(UbU16(dstBase), UbU16(srcBase), UbU16(srcBase + bmBytes), rep, 1, 1, 1, bBlk, s4Blk, s4Blk);
    AscendC::PipeBarrier<PIPE_V>();
    vor(UbU16(dstBase), UbU16(dstBase), UbU16(srcBase + 2u * bmBytes), rep, 1, 1, 1, bBlk, bBlk, s4Blk);
    AscendC::PipeBarrier<PIPE_V>();
    vor(UbU16(dstBase), UbU16(dstBase), UbU16(srcBase + 3u * bmBytes), rep, 1, 1, 1, bBlk, bBlk, s4Blk);
    AscendC::PipeBarrier<PIPE_V>();
#else
    for (int32_t k = 1; k < 4; ++k)
        for (int32_t g = 0; g < numGroups; ++g) {
            const uint32_t d = dstBase + static_cast<uint32_t>(g) * bmBytes, s0 = srcBase + static_cast<uint32_t>(g << 2) * bmBytes;
            RawOrU16(d, (k == 1) ? s0 : d, s0 + static_cast<uint32_t>(k) * bmBytes, bmBytes, 1u);
        }
#endif
}
static __aicore__ inline void EmitNonOvBothV16(uint32_t sl, __ubuf__ uint64_t *sc, uint64_t g0, uint64_t g1) {
    const uint32_t nwOff = M2Sl(kM2NodeWt0, kM2NodeWt1, sl), ewOff = M2Sl(kM2EdgeWt0, kM2EdgeWt1, sl);
    const uint32_t bsBase = M2Sl(kM2BlkSum0, kM2BlkSum1, sl), s16Base = M2Sl(kM2Sub16_0, kM2Sub16_1, sl);
    uint64_t meta = g1 & 0xFFFC000000000000ULL;
    int32_t blkPos = 0;
    bool allCached = true;
    #pragma clang loop unroll(disable)
    for (int32_t seg = 0; seg < 2; ++seg) {
        int32_t cur = (seg == 0) ? static_cast<int32_t>(g0 & 0xFFFFu) : static_cast<int32_t>(g0 >> 48u);
        const int32_t end = (seg == 0) ? static_cast<int32_t>((g0 >> 32u) & 0xFFFFu) : static_cast<int32_t>((g0 >> 16u) & 0xFFFFu);
        if (cur >= end) continue;
        const int32_t bStart = blkPos;
        #pragma clang loop unroll(disable)
        while (cur < end) {
            const int32_t sAl = cur & ~15, hPad = cur - sAl, maxLen = static_cast<int32_t>(kM2NonOvTile) - hPad;
            const int32_t len = (end - cur < maxLen) ? (end - cur) : maxLen;
            const int32_t tSpan = hPad + len, cSpan128 = (tSpan + 127) & ~127, reps = cSpan128 >> 7;
            if (blkPos + reps > 32) allCached = false;
            const uint32_t ewDst = allCached ? (ewOff + static_cast<uint32_t>(blkPos) * 256u) : ewOff;
            RawGatherAndMaskF16(ewDst, nwOff, kM2ColOff + static_cast<uint32_t>(sAl) * 4u, cSpan128, reps, hPad, tSpan);
            RawSub16AndBlkReduceF16<false>(ewDst, s16Base + static_cast<uint32_t>(blkPos) * 16u, bsBase + static_cast<uint32_t>(blkPos) * 2u, reps, true);
            blkPos += reps;
            cur += len;
        }
        const uint32_t sh = (seg == 0) ? 0u : 20u;
        meta |= (static_cast<uint64_t>(bStart) << sh) | (static_cast<uint64_t>(blkPos - bStart) << (sh + 10u));
        blkPos = (blkPos + 3) & ~3;
    }
#if RW_ON_DEVICE
    set_vector_mask(~0ULL, ~0ULL);
    if (allCached && blkPos > 0) vconv_f162s16f(UbPtr<int16_t>(ewOff), UbF16(ewOff), static_cast<uint8_t>(blkPos), 1, 1, 8, 8);
    vconv_f162s16f(UbPtr<int16_t>(bsBase), UbF16(bsBase), static_cast<uint8_t>((blkPos + 127) >> 7), 1, 1, 8, 8);
    vconv_f162s16f(UbPtr<int16_t>(s16Base), UbF16(s16Base), static_cast<uint8_t>((blkPos + 15) >> 4), 1, 1, 8, 8);
#else
    if (allCached && blkPos > 0)
        for (int32_t i = 0; i < blkPos * 128; ++i) UbU16(ewOff)[i] = static_cast<uint16_t>(F16ExactIntU64(UbU16(ewOff)[i]));
#endif
    if (allCached) meta |= (1ULL << 60u);
    sc[1] = meta;
}
template <typename DT_RAND, bool DIRECT_F16> static __aicore__ inline void LaunchEvalSlotV16(uint32_t sl, uint32_t prevU) {
    __ubuf__ uint64_t *sc = UbU64(kM2Cfg) + 22u + sl * 4u;
    const uint64_t g0 = sc[0], g1 = sc[1];
    if (((g1 >> 58u) & 1ULL) != 0ULL) {
        if (sl == 0u) SyncPipe<AscendC::HardEvent::S_V>(EVENT_ID2);
        else SyncPipe<AscendC::HardEvent::S_V>(EVENT_ID3);
        const int32_t cmpB = DIRECT_F16 ? static_cast<int32_t>((g0 >> 32u) & 0xFFFFu) : static_cast<int32_t>(g0 & 0xFFFFu);
        const int32_t cmpE = DIRECT_F16 ? static_cast<int32_t>(g0 >> 48u) : static_cast<int32_t>((g0 >> 16u) & 0xFFFFu);
        EmitOvCmpI32PipeV(M2Sl(kM2OvMask0, kM2OvMask1, sl), kM2ColOff, cmpB, cmpE, prevU);
        if (sl == 0u) AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        else AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
    }
    if (((g1 >> 59u) & 1ULL) != 0ULL) {
        SyncSlot<AscendC::HardEvent::S_V>(sl == 0u);
        EmitNonOvBothV16(sl, sc, g0, g1);
        SetSlot<AscendC::HardEvent::V_S>(sl == 0u);
    }
}
template <typename DT_RAND> static __aicore__ __attribute__((noinline)) int32_t PickNonOvUncachedHot(
    uint32_t sl, int32_t blkSAl, int32_t gWin, int32_t lo, int32_t hi, uint64_t rTh, uint64_t acc) {
    const __ubuf__ uint32_t *colOff = UbU32(kM2ColOff);
    const int32_t j0 = ((gWin << 4) > lo) ? (gWin << 4) : lo, j1 = (((gWin + 1) << 4) < hi) ? ((gWin + 1) << 4) : hi;
    const __ubuf__ uint16_t *nw16 = UbU16(M2Sl(kM2NodeWt0, kM2NodeWt1, sl));
    #pragma clang loop unroll(disable)
    for (int32_t j = j0; j < j1; ++j) {
        const uint32_t u = colOff[blkSAl + j] >> 1u;
        acc += F16ExactIntU64(nw16[u]);
        if (acc > rTh) return static_cast<int32_t>(u);
    }
    return static_cast<int32_t>(colOff[blkSAl + j1 - 1] >> 1u);
}
template <typename DT_RAND> static __aicore__ inline int32_t PickNonOvSub16V16(
    uint32_t sl, int32_t beg, int32_t end, int32_t blkBase, int32_t nBlks, bool allCached, uint64_t rTh) {
    const uint32_t bsBase = M2Sl(kM2BlkSum0, kM2BlkSum1, sl), s16Base = M2Sl(kM2Sub16_0, kM2Sub16_1, sl);
    uint64_t acc = 0ULL;
    const int32_t bWin = (nBlks <= 1) ? 0 : AdvanceU16Swar(UbU64(bsBase + static_cast<uint32_t>(blkBase) * 2u), nBlks, rTh, acc);
    const int32_t gWin = AdvanceU16Swar(UbU64(s16Base + static_cast<uint32_t>(blkBase + bWin) * 16u), 8, rTh, acc);
    const int32_t sAl0 = beg & ~15, blkSAl = sAl0 + (bWin << 7);
    const int32_t lo = (bWin == 0) ? (beg - sAl0) : 0, hi = (bWin == nBlks - 1) ? (end - blkSAl) : 128;
    if (__builtin_expect(!allCached, 0)) return PickNonOvUncachedHot<DT_RAND>(sl, blkSAl, gWin, lo, hi, rTh, acc);
    const uint32_t ewAddr = M2Sl(kM2EdgeWt0, kM2EdgeWt1, sl) + static_cast<uint32_t>(((blkBase + bWin) << 7) + (gWin << 4)) * 2u;
    const int32_t j = (gWin << 4) + Advance16U16Fast(UbU64(ewAddr), rTh, acc);
    return static_cast<int32_t>(UbU32(kM2ColOff)[blkSAl + ((j < lo) ? lo : ((j >= hi) ? (hi - 1) : j))] >> 1u);
}
template <typename DT_RAND> static __aicore__ inline int32_t PickSlotV16(uint32_t sl, uint32_t prevU) {
    const __ubuf__ uint64_t *sc = UbU64(kM2Cfg) + 22u + sl * 4u;
    const uint64_t g0 = sc[0], g1 = sc[1], g2 = sc[2];
    const int32_t ob = static_cast<int32_t>((g0 >> 32u) & 0xFFFFu), oe = static_cast<int32_t>(g0 >> 48u);
    uint64_t hitReg = 0ULL;
    uint32_t cPrev = 0u;
    if (((g1 >> 58u) & 1ULL) != 0ULL) {
        if (sl == 0u) AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        else AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        const int32_t ovW64 = ((ob - (ob & ~7)) + (oe - ob) + 63) >> 6;
        cPrev = CountOvMask64Ub(M2Sl(kM2OvMask0, kM2OvMask1, sl), kM2OvHits, ob, oe, ovW64, hitReg);
    }
    uint32_t sw0 = 0u, sw2 = 0u;
    if (((g1 >> 59u) & 1ULL) != 0ULL) {
        WaitSlot<AscendC::HardEvent::V_S>(sl == 0u);
        const uint32_t bsBase = M2Sl(kM2BlkSum0, kM2BlkSum1, sl);
        const int32_t n0 = static_cast<int32_t>((g1 >> 10u) & 0x3FFu), n2 = static_cast<int32_t>((g1 >> 30u) & 0x3FFu);
        if (n0 > 0) sw0 = SumU16Swar(bsBase + static_cast<uint32_t>(g1 & 0x3FFu) * 2u, n0);
        if (n2 > 0) sw2 = SumU16Swar(bsBase + static_cast<uint32_t>((g1 >> 20u) & 0x3FFu) * 2u, n2);
    }
    const uint32_t wbU = static_cast<uint32_t>((g1 >> 50u) & 0xFFu), w0U = static_cast<uint32_t>(M2U16(5, 0));
    const uint32_t ovLen = static_cast<uint32_t>(oe - ob), sw1 = (ovLen - cPrev) * wbU + cPrev * w0U;
    const uint64_t totW = static_cast<uint64_t>(sw0) + static_cast<uint64_t>(sw1) + static_cast<uint64_t>(sw2);
    const uint64_t rTh = ExactThreshFastU24(totW, static_cast<uint32_t>(g2 >> 32u));
    if (rTh >= totW) return static_cast<int32_t>(UbU32(kM2ColOff)[static_cast<int32_t>((g0 >> 16u) & 0xFFFFu) - 1] >> 1u);
    if (rTh >= static_cast<uint64_t>(sw0) && rTh < static_cast<uint64_t>(sw0) + static_cast<uint64_t>(sw1)) {
        const uint64_t rq = M2Cfg(6);
        const uint32_t recip = (((g1 >> 62u) & 1ULL) != 0ULL) ? static_cast<uint32_t>(rq >> 32u) : static_cast<uint32_t>(rq);
        return static_cast<int32_t>(PickOvHitsFast(kM2ColOff, kM2OvHits, ob, oe, cPrev, hitReg, prevU, w0U, wbU, recip, rTh - static_cast<uint64_t>(sw0)));
    }
    const bool isLeft = (rTh < static_cast<uint64_t>(sw0));
    return PickNonOvSub16V16<DT_RAND>(
        sl, isLeft ? static_cast<int32_t>(g0 & 0xFFFFu) : oe, isLeft ? ob : static_cast<int32_t>((g0 >> 16u) & 0xFFFFu),
        isLeft ? static_cast<int32_t>(g1 & 0x3FFu) : static_cast<int32_t>((g1 >> 20u) & 0x3FFu),
        isLeft ? static_cast<int32_t>((g1 >> 10u) & 0x3FFu) : static_cast<int32_t>((g1 >> 30u) & 0x3FFu),
        ((g1 >> 60u) & 1ULL) != 0ULL,
        isLeft ? rTh : (rTh - static_cast<uint64_t>(sw0) - static_cast<uint64_t>(sw1)));
}
static __aicore__ __attribute__((cold, noinline)) int32_t PickMode2ExactF64Cold(
    int32_t s, int32_t e, uint32_t prevU, uint32_t sl, int32_t f64Mode, uint32_t rvBits) {
    const __gm__ RandomWalkTilingData *td = reinterpret_cast<const __gm__ RandomWalkTilingData *>(M2Ptr(10));
    const __ubuf__ uint32_t *colOff = UbU32(kM2ColOff);
    const __ubuf__ uint16_t *nw16 = UbU16(M2Sl(kM2NodeWt0, kM2NodeWt1, sl));
    const uint64_t w0 = td->invPBits, w1 = kF64OneBits, w2 = td->invQBits;
    uint64_t th = 0ULL;
    for (int32_t pass = 0; pass < 2; ++pass) {
        uint64_t acc = 0ULL;
        #pragma clang loop unroll(disable)
        for (int32_t k = s; k < e; ++k) {
            const uint32_t u = colOff[k] >> 1u;
            const uint64_t w = (u == prevU) ? w0 : ((f64Mode == 0) ? ((nw16[u] != 0u) ? w1 : w2) : ((f64Mode == 1) ? w2 : w1));
            acc = F64AddPos(acc, w);
            if (pass == 1 && acc > th) return static_cast<int32_t>(u);
        }
        th = F64MulPos(F32BitsToF64Pos(rvBits), acc);
    }
    return static_cast<int32_t>(colOff[e - 1] >> 1u);
}
static __aicore__ __attribute__((noinline)) int32_t PickNonOvSegGenV20(
    uint32_t sl, int32_t s, int32_t segB, int32_t segE, int32_t blkBase, int32_t nBlks, bool allCached,
    uint32_t prevU, uint32_t hitOff, uint32_t c0Seg, uint64_t remTh, uint64_t margin, bool &nearEdge) {
    const __gm__ RandomWalkTilingData *td = reinterpret_cast<const __gm__ RandomWalkTilingData *>(M2Ptr(10));
    const uint64_t w0 = td->w0Scaled, w1 = td->w1Scaled, w2 = td->w2Scaled;
    const __ubuf__ uint32_t *colOff = UbU32(kM2ColOff);
    const __ubuf__ uint16_t *nw16 = UbU16(M2Sl(kM2NodeWt0, kM2NodeWt1, sl));
    const __ubuf__ uint16_t *hits = UbU16(kM2OvHits) + hitOff;
    const __ubuf__ uint16_t *bs16 = UbU16(M2Sl(kM2BlkSum0, kM2BlkSum1, sl)) + blkBase;
    const __ubuf__ uint16_t *s16 = UbU16(M2Sl(kM2Sub16_0, kM2Sub16_1, sl)) + (blkBase << 3);
    const int32_t sAl0 = segB & ~15;
    uint64_t acc = 0ULL;
    uint32_t hi = 0u, hiBlk = 0u;
    int32_t bWin = nBlks - 1, bStart = segB, bEnd = segE;
    #pragma clang loop unroll(disable)
    for (int32_t b = 0; b < nBlks; ++b) {
        const int32_t bs = (b == 0) ? segB : (sAl0 + (b << 7));
        const int32_t be = (b == nBlks - 1) ? segE : (sAl0 + ((b + 1) << 7));
        const uint32_t hi0 = hi, lim = static_cast<uint32_t>(be - s);
        while (hi < c0Seg && static_cast<uint32_t>(hits[hi]) < lim) ++hi;
        const uint64_t c0b = static_cast<uint64_t>(hi - hi0), c1b = static_cast<uint64_t>(bs16[b]);
        const uint64_t bw = c0b * w0 + c1b * w1 + (static_cast<uint64_t>(be - bs) - c0b - c1b) * w2;
        if (acc + bw > remTh || b == nBlks - 1) { bWin = b; bStart = bs; bEnd = be; hiBlk = hi0; break; }
        acc += bw;
    }
    const int32_t blkSAl = sAl0 + (bWin << 7);
    int32_t gStart = bStart, gEnd = bEnd;
    hi = hiBlk;
    #pragma clang loop unroll(disable)
    for (int32_t g = 0; g < 8; ++g) {
        const int32_t rawS = blkSAl + (g << 4), rawE = rawS + 16;
        if (rawE <= bStart) continue;
        if (rawS >= bEnd) break;
        const int32_t gs = (rawS > bStart) ? rawS : bStart, ge = (rawE < bEnd) ? rawE : bEnd;
        const uint32_t hi0 = hi, lim = static_cast<uint32_t>(ge - s);
        while (hi < c0Seg && static_cast<uint32_t>(hits[hi]) < lim) ++hi;
        const uint64_t c0g = static_cast<uint64_t>(hi - hi0), c1g = static_cast<uint64_t>(s16[(bWin << 3) + g]);
        const uint64_t gw = c0g * w0 + c1g * w1 + (static_cast<uint64_t>(ge - gs) - c0g - c1g) * w2;
        if (acc + gw > remTh || ge >= bEnd) { gStart = gs; gEnd = ge; break; }
        acc += gw;
    }
    const __ubuf__ uint16_t *ew16 = UbU16(M2Sl(kM2EdgeWt0, kM2EdgeWt1, sl)) + ((blkBase + bWin) << 7);
    #pragma clang loop unroll(disable)
    for (int32_t j = gStart; j < gEnd; ++j) {
        const uint32_t u = colOff[j] >> 1u;
        const bool inP = allCached ? (ew16[j - blkSAl] != 0u) : (nw16[u] != 0u);
        const uint64_t w = (u == prevU) ? w0 : (inP ? w1 : w2), pAcc = acc;
        acc += w;
        if (acc > remTh) {
            if (__builtin_expect(margin != 0ULL && ((remTh - pAcc) < margin || (acc - remTh) <= margin), 0)) nearEdge = true;
            return static_cast<int32_t>(u);
        }
    }
    nearEdge = (margin != 0ULL);
    return static_cast<int32_t>(colOff[gEnd - 1] >> 1u);
}
static __aicore__ __attribute__((noinline)) int32_t PickOvSegGenV20(
    int32_t s, int32_t ob, int32_t oe, uint32_t hitOff, uint32_t cPrev, uint32_t prevU,
    uint64_t w0, uint64_t wb, uint64_t oTh, uint64_t margin, bool &nearEdge) {
    const __ubuf__ uint32_t *colOff = UbU32(kM2ColOff);
    const uint32_t ovLen = static_cast<uint32_t>(oe - ob);
    if (w0 == wb) {
        const uint64_t k = oTh / wb;
        if (__builtin_expect(margin != 0ULL && ((oTh - k * wb) < margin || ((k + 1ULL) * wb - oTh) <= margin), 0)) nearEdge = true;
        return static_cast<int32_t>(colOff[ob + static_cast<int32_t>((k < static_cast<uint64_t>(ovLen)) ? k : static_cast<uint64_t>(ovLen - 1u))] >> 1u);
    }
    const __ubuf__ uint16_t *hitUb = UbU16(kM2OvHits) + hitOff;
    const uint32_t obRel = static_cast<uint32_t>(ob - s);
    uint64_t acc = 0ULL;
    uint32_t cur = 0u;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < cPrev; ++i) {
        const uint32_t h = static_cast<uint32_t>(hitUb[i]) - obRel;
        const uint64_t gw = static_cast<uint64_t>(h - cur) * wb;
        if (acc + gw > oTh) {
            const uint64_t rem = oTh - acc, k = rem / wb;
            if (__builtin_expect(margin != 0ULL && ((rem - k * wb) < margin || ((k + 1ULL) * wb - rem) <= margin), 0)) nearEdge = true;
            return static_cast<int32_t>(colOff[ob + static_cast<int32_t>(cur + static_cast<uint32_t>(k))] >> 1u);
        }
        acc += gw;
        if (acc + w0 > oTh) {
            if (__builtin_expect(margin != 0ULL && ((oTh - acc) < margin || (acc + w0 - oTh) <= margin), 0)) nearEdge = true;
            return static_cast<int32_t>(prevU);
        }
        acc += w0;
        cur = h + 1u;
    }
    const uint64_t rem = oTh - acc, k = rem / wb;
    if (__builtin_expect(margin != 0ULL && ((rem - k * wb) < margin || ((k + 1ULL) * wb - rem) <= margin), 0)) nearEdge = true;
    const uint32_t idx = cur + static_cast<uint32_t>(k);
    return static_cast<int32_t>(colOff[ob + static_cast<int32_t>((idx < ovLen) ? idx : (ovLen - 1u))] >> 1u);
}
static __aicore__ __attribute__((noinline)) int32_t PickSlotV16Gen(uint32_t sl, uint32_t prevU) {
    const __ubuf__ uint64_t *sc = UbU64(kM2Cfg) + 22u + sl * 4u;
    const int32_t s = static_cast<int32_t>(sc[0] & 0xFFFFu), e = static_cast<int32_t>((sc[0] >> 16u) & 0xFFFFu);
    const int32_t ob = static_cast<int32_t>((sc[0] >> 32u) & 0xFFFFu), oe = static_cast<int32_t>(sc[0] >> 48u);
    uint64_t hitReg = 0ULL;
    uint32_t cTot = 0u;
    if (((sc[1] >> 58u) & 1ULL) != 0ULL) {
        if (sl == 0u) AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        else AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        const int32_t nW64 = ((s - (s & ~7)) + (e - s) + 63) >> 6;
        cTot = CountOvMask64Ub(M2Sl(kM2OvMask0, kM2OvMask1, sl), kM2OvHits, s, e, nW64, hitReg);
    }
    uint64_t c1L = 0ULL, c1R = 0ULL;
    if (((sc[1] >> 59u) & 1ULL) != 0ULL) {
        WaitSlot<AscendC::HardEvent::V_S>(sl == 0u);
        const uint64_t g1 = sc[1];
        const uint32_t bsBase = M2Sl(kM2BlkSum0, kM2BlkSum1, sl);
        const int32_t n0 = static_cast<int32_t>((g1 >> 10u) & 0x3FFu), n2 = static_cast<int32_t>((g1 >> 30u) & 0x3FFu);
        if (n0 > 0) c1L = static_cast<uint64_t>(SumU16Swar(bsBase + static_cast<uint32_t>(g1 & 0x3FFu) * 2u, n0));
        if (n2 > 0) c1R = static_cast<uint64_t>(SumU16Swar(bsBase + static_cast<uint32_t>((g1 >> 20u) & 0x3FFu) * 2u, n2));
    }
    const int32_t f64Mode = (((sc[1] >> 59u) & 1ULL) != 0ULL) ? 0 : ((((sc[1] >> 62u) & 1ULL) != 0ULL) ? 1 : 2);
    if (__builtin_expect((M2Cfg(1) & (3ULL << 33u)) == 0ULL || cTot > 64u, 0))
        return PickMode2ExactF64Cold(s, e, prevU, sl, f64Mode, static_cast<uint32_t>(sc[2] >> 32u));
    UbU64(kM2OvHits)[0] = hitReg;
    const __ubuf__ uint16_t *hits = UbU16(kM2OvHits);
    const uint32_t obRel = static_cast<uint32_t>(ob - s), oeRel = static_cast<uint32_t>(oe - s);
    uint32_t c0L = 0u, cPrev = 0u;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < cTot; ++i) {
        const uint32_t h = static_cast<uint32_t>(hits[i]);
        if (h < obRel) ++c0L;
        else if (h < oeRel) ++cPrev;
    }
    const uint32_t c0R = cTot - c0L - cPrev;
    const __gm__ RandomWalkTilingData *td = reinterpret_cast<const __gm__ RandomWalkTilingData *>(M2Ptr(10));
    const uint64_t w0 = td->w0Scaled, w1 = td->w1Scaled, w2 = td->w2Scaled;
    const uint64_t wb = (((sc[1] >> 62u) & 1ULL) != 0ULL) ? w2 : w1;
    const uint64_t sw0 = static_cast<uint64_t>(c0L) * w0 + c1L * w1 + (static_cast<uint64_t>(ob - s) - static_cast<uint64_t>(c0L) - c1L) * w2;
    const uint64_t sw1 = static_cast<uint64_t>(cPrev) * w0 + (static_cast<uint64_t>(oe - ob) - static_cast<uint64_t>(cPrev)) * wb;
    const uint64_t totW = sw0 + sw1 + static_cast<uint64_t>(c0R) * w0 + c1R * w1 + (static_cast<uint64_t>(e - oe) - static_cast<uint64_t>(c0R) - c1R) * w2;
    const uint64_t rTh = (totW < (1ULL << 29u)) ? ExactThreshFastU24(totW, static_cast<uint32_t>(sc[2] >> 32u))
                                                : ExactThreshSlowFallback(totW, static_cast<uint32_t>(sc[2] >> 32u));
    const uint64_t udeg = static_cast<uint64_t>(e - s);
    const uint64_t margin = ((M2Cfg(1) & (1ULL << 33u)) != 0ULL) ? 0ULL : (udeg + ((udeg * udeg) >> 12u) + 32ULL);
    if (rTh >= totW) {
        if (__builtin_expect(margin != 0ULL, 0)) return PickMode2ExactF64Cold(s, e, prevU, sl, f64Mode, static_cast<uint32_t>(sc[2] >> 32u));
        return static_cast<int32_t>(UbU32(kM2ColOff)[e - 1] >> 1u);
    }
    bool nearEdge = false;
    int32_t res = 0;
    if (rTh >= sw0 && rTh < sw0 + sw1) {
        res = PickOvSegGenV20(s, ob, oe, c0L, cPrev, prevU, w0, wb, rTh - sw0, margin, nearEdge);
    } else {
        const uint64_t g1 = sc[1];
        const bool isLeft = (rTh < sw0);
        res = PickNonOvSegGenV20(
            sl, s, isLeft ? s : oe, isLeft ? ob : e,
            isLeft ? static_cast<int32_t>(g1 & 0x3FFu) : static_cast<int32_t>((g1 >> 20u) & 0x3FFu),
            isLeft ? static_cast<int32_t>((g1 >> 10u) & 0x3FFu) : static_cast<int32_t>((g1 >> 30u) & 0x3FFu),
            ((g1 >> 60u) & 1ULL) != 0ULL, prevU, isLeft ? 0u : (c0L + cPrev), isLeft ? c0L : c0R,
            isLeft ? rTh : (rTh - sw0 - sw1), margin, nearEdge);
    }
    if (__builtin_expect(nearEdge, 0)) return PickMode2ExactF64Cold(s, e, prevU, sl, f64Mode, static_cast<uint32_t>(sc[2] >> 32u));
    return res;
}
// Module 02c_mode2_coop.inl: Zero-Call Inline Chunk-Filtered All-(p,q) Mode 2 (v19)
template <typename DT_RAND> static __aicore__ __attribute__((noinline)) void BuildCoopChunksPureWrite(int32_t curI, int32_t sh, uint32_t bmBytes) {
    const int32_t alignedN = M2U16(3, 0);
    const uint8_t nwReps = static_cast<uint8_t>(alignedN >> 7);
    RawFill256B(kM2CoopBm, 0u, 4u);
    RawFill256B(kM2NodeWt0, 0u, nwReps);
    if (curI > 1) RawFill256B(kM2NodeWt1, 0u, nwReps);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    if (curI > 1) AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    #pragma clang loop unroll(disable)
    for (int32_t k = 0; k < curI; ++k) {
        const bool is0 = ((k & 1) == 0);
        const uint32_t nwOff = is0 ? kM2NodeWt0 : kM2NodeWt1;
        WaitSlot<AscendC::HardEvent::V_S>(is0);
        ScatterTailNodeWtU16<0u>(UbU32(kM2CoopCol), k << sh, (k + 1) << sh, static_cast<uint16_t>(0x3C00u), UbU16(nwOff));
        SyncSlot<AscendC::HardEvent::S_V>(is0);
#if RW_ON_DEVICE
        set_vector_mask(~0ULL, ~0ULL);
        vcmpvs_gt(UbPtr<uint8_t>(kM2CoopBm + static_cast<uint32_t>(k) * bmBytes),
                  UbF16(nwOff), __builtin_bit_cast(half, static_cast<uint16_t>(0u)), nwReps, 1u, 1u, 8u, 8u);
        AscendC::PipeBarrier<PIPE_V>();
#else
        SyncPipe<AscendC::HardEvent::V_S>(EVENT_ID3);
        for (int32_t j = 0; j < alignedN; ++j)
            if (UbU16(nwOff)[j] != 0u) UbU64(kM2CoopBm + static_cast<uint32_t>(k) * bmBytes)[j >> 6] |= (1ULL << (j & 63));
        SyncPipe<AscendC::HardEvent::S_V>(EVENT_ID3);
#endif
        if (k + 2 < curI) {
            RawFill256B(nwOff, 0u, nwReps);
            SetSlot<AscendC::HardEvent::V_S>(is0);
        }
    }
    SetMask(~0ULL, ~0ULL);
    SyncPipe<AscendC::HardEvent::V_MTE3>();
}
template <typename DT_RAND> static __aicore__ __attribute__((noinline)) void LoadMode2GraphP1(int32_t tCur) {
    GM_ADDR col = M2Ptr(19);
    const int32_t numNodes = M2U16(0, 32), numEdges = M2U16(0, 48), nTiles = (numEdges + 2047) >> 11;
    if (nTiles > 0) {
        constexpr uint32_t kDb0 = kM2ChunkPool, kDb1 = kM2ChunkPool + 16384u;
        int32_t tNxt = tCur;
        const int32_t base0 = tNxt << 11, cur0 = (numEdges - base0 > 2048) ? 2048 : (numEdges - base0);
        SyncPipe<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        RawCopyGm2UbI64(kDb0, col + static_cast<uint64_t>(base0) * 8ULL, static_cast<int64_t>(cur0));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        #pragma clang loop unroll(disable)
        for (int32_t step = 0; step < nTiles; ++step) {
            const bool isEv = ((step & 1) == 0);
            const int32_t base = tNxt << 11, cur = (numEdges - base > 2048) ? 2048 : (numEdges - base), nxtTile = (tNxt + 1 < nTiles) ? (tNxt + 1) : 0;
            if (step + 1 < nTiles) {
                if (step >= 1) WaitSlot<AscendC::HardEvent::V_MTE2>(!isEv);
                const int32_t nBase = nxtTile << 11, nCur = (numEdges - nBase > 2048) ? 2048 : (numEdges - nBase);
                RawCopyGm2UbI64(isEv ? kDb1 : kDb0, col + static_cast<uint64_t>(nBase) * 8ULL, static_cast<int64_t>(nCur));
                SetSlot<AscendC::HardEvent::MTE2_V>(!isEv);
            }
            WaitSlot<AscendC::HardEvent::MTE2_V>(isEv);
            CompactI64ToU32Ub(kM2ColOff + static_cast<uint32_t>(base) * 4u, isEv ? kDb0 : kDb1, cur, true);
            if (step + 2 < nTiles) SetSlot<AscendC::HardEvent::V_MTE2>(isEv);
            tNxt = nxtTile;
        }
        ZeroTailColOffUb(kM2ColOff, numEdges);
    }
    SyncPipe<AscendC::HardEvent::V_MTE2>();
    RawCopyGm2UbI64(kM2ChunkPool, M2Ptr(18), static_cast<int64_t>(numNodes + 1));
    SyncPipe<AscendC::HardEvent::MTE2_V>();
    CompactI64ToU32Ub(kM2Rowptr, kM2ChunkPool, numNodes + 1, false);
    const uint32_t w1H = static_cast<uint32_t>(M2U16(4, 16)), w2H = static_cast<uint32_t>(M2U16(4, 32));
    RawFill256B(kM2W1Vec, w1H | (w1H << 16u), 1u);
    RawFill256B(kM2W2Vec, w2H | (w2H << 16u), 1u);
    SyncPipe<AscendC::HardEvent::V_S>();
}
template <typename DT_RAND> static __aicore__ __attribute__((noinline)) void RunMode2PrologueP1() {
    InitMode2MaskNorm();
    const int32_t myI = M2U16(28, 16), sh = M2U16(7, 0);
    const int32_t maxBatch = (sh <= 8) ? 4 : ((sh == 9) ? 2 : 1);
    const uint32_t bmBytes = static_cast<uint32_t>(M2U16(3, 16));
    #pragma clang loop unroll(disable)
    for (int32_t offI = 0; offI < myI; offI += maxBatch) {
        const int32_t curI = (myI - offI > maxBatch) ? maxBatch : (myI - offI), iOff = M2U16(28, 0) + offI;
        if (offI > 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            SyncPipe<AscendC::HardEvent::V_MTE2>();
        }
        RawCopyGm2UbI64(kM2ChunkPool, M2Ptr(19) + static_cast<uint64_t>(iOff << sh) * 8ULL, static_cast<int64_t>(curI << sh));
        SyncPipe<AscendC::HardEvent::MTE2_V>();
        CompactI64ToU32Ub(kM2CoopCol, kM2ChunkPool, curI << sh, false);
        BuildCoopChunksPureWrite<DT_RAND>(curI, sh, bmBytes);
        RawCopyUb2Gm32(M2Ptr(17) + static_cast<uint64_t>(iOff) * bmBytes, kM2CoopBm, static_cast<uint32_t>(curI) * bmBytes);
        if (offI + maxBatch < myI) AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    }
    LoadMode2GraphP1<DT_RAND>(M2U16(28, 32));
    if (myI > 0) SyncPipe<AscendC::HardEvent::MTE3_S>();
}
template <typename DT_RAND> static __aicore__ __attribute__((noinline)) void RunMode2PrologueP2() {
    GM_ADDR out = M2Ptr(17);
    const int32_t cid = M2U16(0, 0);
    AscendC::SyncAll<true>();
    const int32_t numChunks = M2U16(3, 32);
    const uint32_t bmBytes = static_cast<uint32_t>(M2U16(3, 16));
    if (numChunks > 0) {
        int32_t rot = cid * 3;
        while (rot >= numChunks) rot -= numChunks;
        const uint32_t tailB = static_cast<uint32_t>(numChunks - rot) * bmBytes, headB = static_cast<uint32_t>(rot) * bmBytes;
        SyncPipe<AscendC::HardEvent::S_MTE2>();
        SyncPipe<AscendC::HardEvent::V_MTE2>();
        RawCopyGm2Ub32(kM2ChunkPool + headB, out + headB, tailB);
        if (headB > 0u) RawCopyGm2Ub32(kM2ChunkPool, out, headB);
        SyncPipe<AscendC::HardEvent::MTE2_V>();
        SyncPipe<AscendC::HardEvent::MTE2_S>();
    }
    const int32_t numSuper4 = M2U16(7, 32);
    if (numSuper4 > 0) {
        SetBmMaskU16V7(bmBytes);
        BuildSuperBmLevel(kM2Super4, kM2ChunkPool, numSuper4, bmBytes);
        if (M2U16(7, 16) > 0) BuildSuperBmLevel(kM2Super16, kM2Super4, M2U16(7, 16), bmBytes);
        SetMask(~0ULL, ~0ULL);
        SyncPipe<AscendC::HardEvent::V_S>();
    }
    AscendC::SyncAll<true>();
}
static __aicore__ inline uint64_t CommitM2Step(uint64_t cMeta, uint32_t nxtU, uint32_t prevU, uint32_t nxtStep, int32_t wl, __ubuf__ int64_t *baseOut) {
    const int32_t b = static_cast<int32_t>((cMeta >> 48u) & 0xFFu);
    baseOut[b * (wl + 1) + static_cast<int32_t>(nxtStep)] = static_cast<int64_t>(nxtU);
    return (cMeta & 0x01FFFF0000000000ULL) | static_cast<uint64_t>(nxtU) | (static_cast<uint64_t>(prevU) << 16u) | (static_cast<uint64_t>(nxtStep) << 32u);
}
template <typename DT_RAND> static __aicore__ __attribute__((noinline)) int32_t RunMode2ChunkStep0() {
    const int32_t wl = M2U16(1, 0), curB = M2U16(8, 0), simB = M2U16(8, 16), tailExtra = M2U16(8, 32);
    const int32_t seedHead = static_cast<int32_t>(M2Cfg(9) & 0xFFFFu), rHead = static_cast<int32_t>((M2Cfg(9) >> 16u) & 0xFFFFu);
    const __ubuf__ int32_t *rpUb = UbI32(kM2Rowptr);
    const __ubuf__ int64_t *seedBase = UbI64(kM2SeedUb) + seedHead;
    const __ubuf__ uint32_t *randUb = UbU32(kM2RandF32) + rHead;
    __ubuf__ int64_t *baseOut = UbI64(kM2TrajUb + static_cast<uint32_t>(M2Cfg(8) >> 48u));
    int32_t nSurv = 0;
    #pragma clang loop unroll(disable)
    for (int32_t b = 0; b < simB; ++b) {
        const int32_t clim = (b == curB) ? (tailExtra - 1) : wl, v0 = static_cast<int32_t>(seedBase[b]);
        __ubuf__ int64_t *rowOut = baseOut + b * (wl + 1);
        rowOut[0] = static_cast<int64_t>(v0);
        if (clim <= 0) continue;
        const int32_t s0 = rpUb[v0], d0 = rpUb[v0 + 1] - s0;
        if (d0 <= 0) { FillDeadTailUb(rowOut, 1, static_cast<int64_t>(clim), static_cast<int64_t>(v0)); continue; }
        const int32_t v1 = static_cast<int32_t>(UbU32(kM2ColOff)[s0 + static_cast<int32_t>(UniformPickOffsetPos(randUb[b * wl], static_cast<uint64_t>(d0)))] >> 1u);
        rowOut[1] = static_cast<int64_t>(v1);
        if (clim <= 1) continue;
        if (rpUb[v1 + 1] <= rpUb[v1]) FillDeadTailUb(rowOut, 2, static_cast<int64_t>(clim), static_cast<int64_t>(v1));
        else UbU64(kM2Surv)[nSurv++] = static_cast<uint64_t>(static_cast<uint32_t>(v1)) | (static_cast<uint64_t>(static_cast<uint32_t>(v0)) << 16u) |
                (1ULL << 32u) | (static_cast<uint64_t>(static_cast<uint32_t>(clim)) << 40u) | (static_cast<uint64_t>(static_cast<uint32_t>(b)) << 48u) | (1ULL << 56u);
    }
    return nSurv;
}
template <typename DT_RAND> static __aicore__ inline void BuildMode2NwPipeV(uint32_t sl, int32_t ps, int32_t pe) {
    const uint64_t cfg3 = M2Cfg(3), cfg7 = M2Cfg(7);
    const int32_t alignedN = static_cast<int32_t>(cfg3 & 0xFFFFu), sh = static_cast<int32_t>(cfg7 & 0xFFFFu);
    const uint32_t bmBytes = static_cast<uint32_t>((cfg3 >> 16u) & 0xFFFFu), nwOff = M2Sl(kM2NodeWt0, kM2NodeWt1, sl);
    const int32_t cStart = (ps + (1 << sh) - 1) >> sh, cEnd = pe >> sh;
    SyncSlot<AscendC::HardEvent::S_V>(sl == 0u);
    if (cStart >= cEnd) {
        const uint32_t w2H = static_cast<uint32_t>(M2U16(4, 32));
        RawFill256B(nwOff, w2H | (w2H << 16u), static_cast<uint8_t>(alignedN >> 7));
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        uint32_t srcMaskOff = (cStart + 1 == cEnd) ? (kM2ChunkPool + static_cast<uint32_t>(cStart) * bmBytes) : kM2BmWork;
        if (cStart + 1 < cEnd) {
            const uint8_t nRep = SetBmMaskU16V7(bmBytes);
            const int32_t numSuper16 = static_cast<int32_t>((cfg7 >> 16u) & 0xFFFFu), numSuper4 = static_cast<int32_t>((cfg7 >> 32u) & 0xFFFFu);
            int32_t c = cStart, cnt = 0;
            bool hasTmp = false;
            #pragma clang loop unroll(disable)
            while (c < cEnd) {
                uint32_t sOff;
                if ((c & 15) == 0 && c + 16 <= cEnd && (c >> 4) < numSuper16) { sOff = kM2Super16 + static_cast<uint32_t>(c >> 4) * bmBytes; c += 16; }
                else if ((c & 3) == 0 && c + 4 <= cEnd && (c >> 2) < numSuper4) { sOff = kM2Super4 + static_cast<uint32_t>(c >> 2) * bmBytes; c += 4; }
                else sOff = kM2ChunkPool + static_cast<uint32_t>(c++) * bmBytes;
                if ((cnt & 1) == 0) RawOrU16(kM2BmWork, (cnt == 0) ? sOff : kM2BmWork, sOff, bmBytes, nRep);
                else {
                    RawOrU16(kM2BmTmp, (cnt == 1) ? sOff : kM2BmTmp, sOff, bmBytes, nRep);
                    hasTmp = true;
                    AscendC::PipeBarrier<PIPE_V>();
                }
                ++cnt;
            }
            if ((cnt & 1) != 0) AscendC::PipeBarrier<PIPE_V>();
            if (hasTmp) { RawOrU16(kM2BmWork, kM2BmWork, kM2BmTmp, bmBytes, nRep); AscendC::PipeBarrier<PIPE_V>(); }
        }
        RawSelectNodeWtF16(nwOff, srcMaskOff, kM2CmpAddr, kM2W1Vec, kM2W2Vec, alignedN);
    }
    SetSlot<AscendC::HardEvent::V_S>(sl == 0u);
}
template <typename DT_RAND, bool DIRECT_F16> static __aicore__ inline uint64_t DispatchM2BiasedStep(
    uint32_t sl, uint64_t cMeta, int32_t s, int32_t e, uint32_t rvBits, int32_t wl, __ubuf__ int64_t *baseOut) {
    const uint32_t cv = static_cast<uint32_t>(cMeta & 0xFFFFu), cp = static_cast<uint32_t>((cMeta >> 16u) & 0xFFFFu);
    const uint32_t step = static_cast<uint32_t>((cMeta >> 32u) & 0xFFu);
    const int32_t ps = UbI32(kM2Rowptr)[cp], pe = UbI32(kM2Rowptr)[cp + 1u];
    const uint64_t wp = M2Cfg(5);
    const uint32_t w0U = static_cast<uint32_t>(wp & 0xFFFFu), w1U = static_cast<uint32_t>((wp >> 16u) & 0xFFu), w2U = static_cast<uint32_t>((wp >> 32u) & 0xFFu);
    int32_t ob = s, oe = s;
    uint32_t wbU = w1U;
    bool needNw = false, useW2 = false;
    if (pe <= ps) { oe = e; wbU = w2U; useW2 = true; }
    else if (ps <= s && e <= pe) oe = e;
    else {
        ob = (ps > s) ? ((ps < e) ? ps : e) : s;
        oe = (pe > ob) ? ((pe < e) ? pe : e) : ob;
        needNw = (static_cast<int32_t>(cp) != static_cast<int32_t>(M2Cfg(20u + sl)));
    }
    const bool needNonOv = (s < ob) || (oe < e);
    bool needOvV = false;
    bool uniOk = false;
    if constexpr (DIRECT_F16) {
        needOvV = (ob < oe) && (w0U != wbU);
        uniOk = (!needOvV && !needNonOv);
    } else {
        const uint64_t cfg1 = M2Cfg(1);
        const bool w0EqWb = useW2 ? ((cfg1 & (1ULL << 36u)) != 0ULL) : ((cfg1 & (1ULL << 35u)) != 0ULL);
        const bool exactInt = ((cfg1 & (1ULL << 33u)) != 0ULL);
        needOvV = needNonOv || ((ob < oe) && (!w0EqWb));
        uniOk = (!needOvV && !needNonOv && (exactInt || !useW2));
    }
    if (uniOk) {
        const uint32_t uNxt = UbU32(kM2ColOff)[s + static_cast<int32_t>(UniformPickOffsetPos(rvBits, static_cast<uint64_t>(e - s)))] >> 1u;
        return CommitM2Step(cMeta, uNxt, cv, step + 1u, wl, baseOut);
    }
    Set4U64(UbU64(kM2Cfg) + 22u + sl * 4u, PackU16x4(s, e, ob, oe),
            (static_cast<uint64_t>(wbU & 0xFFu) << 50u) | (needOvV ? (1ULL << 58u) : 0ULL) | (needNonOv ? (1ULL << 59u) : 0ULL) | (useW2 ? (1ULL << 62u) : 0ULL),
            static_cast<uint64_t>(rvBits) << 32u, PackU16x4(ps, pe, 0, 0));
    if (needNw && needNonOv) {
        BuildMode2NwPipeV<DT_RAND>(sl, ps, pe);
        return cMeta | (1ULL << 57u);
    }
    return cMeta | (1ULL << 58u);
}
static __aicore__ inline void FinishNwScatterM2(uint32_t sl, int32_t prev) {
    const uint64_t g3 = M2Cfg(22u + sl * 4u + 3u), cfg4 = M2Cfg(4);
    const int32_t ps = static_cast<int32_t>(g3 & 0xFFFFu), pe = static_cast<int32_t>((g3 >> 16u) & 0xFFFFu);
    const int32_t sh = M2U16(7, 0), cStart = (ps + (1 << sh) - 1) >> sh, cEnd = pe >> sh;
    __ubuf__ uint16_t *nwU16 = UbU16(M2Sl(kM2NodeWt0, kM2NodeWt1, sl));
    const uint16_t w1H = static_cast<uint16_t>(cfg4 >> 16u);
    #pragma clang loop unroll(disable)
    for (int32_t p = 0; p < 2; ++p) {
        if (p == 1 && cStart >= cEnd) break;
        ScatterTailNodeWtU16<1u>(UbU32(kM2ColOff), (p == 0) ? ps : (cEnd << sh), (p == 0) ? ((cStart >= cEnd) ? pe : (cStart << sh)) : pe, w1H, nwU16);
    }
    nwU16[prev] = static_cast<uint16_t>(cfg4);
    UbU64(kM2Cfg)[20u + sl] = static_cast<uint64_t>(static_cast<uint32_t>(prev));
}
template <typename DT_RAND, bool DIRECT_F16> static __aicore__ __attribute__((noinline)) void RunMode2PingPong(int32_t nSurv) {
    const int32_t wl = M2U16(1, 0), rHead = static_cast<int32_t>((M2Cfg(9) >> 16u) & 0xFFFFu);
    __ubuf__ int64_t *const baseOut = UbI64(kM2TrajUb + static_cast<uint32_t>(M2Cfg(8) >> 48u));
    uint64_t cMeta = UbU64(kM2Surv)[0], aMeta = (nSurv > 1) ? UbU64(kM2Surv)[1] : 0ULL;
    uint64_t nk = ((nSurv > 1) ? 4ULL : 2ULL) | (static_cast<uint64_t>(static_cast<uint32_t>(nSurv)) << 16u);
    #pragma clang loop unroll(disable)
    while (((cMeta | aMeta) & (1ULL << 56u)) != 0ULL) {
        const uint32_t sl = static_cast<uint32_t>(nk & 1ULL);
        bool launchEval = false;
        if ((cMeta & (1ULL << 57u)) != 0ULL) {
            WaitSlot<AscendC::HardEvent::V_S>(sl == 0u);
            FinishNwScatterM2(sl, static_cast<int32_t>((cMeta >> 16u) & 0xFFFFu));
            cMeta = (cMeta & ~(1ULL << 57u)) | (1ULL << 58u);
            launchEval = true;
        } else {
            if ((cMeta & (1ULL << 58u)) != 0ULL) {
                const uint32_t prevU = static_cast<uint32_t>((cMeta >> 16u) & 0xFFFFu);
                int32_t nxt = 0;
                if constexpr (DIRECT_F16) nxt = PickSlotV16<DT_RAND>(sl, prevU);
                else nxt = PickSlotV16Gen(sl, prevU);
                cMeta = CommitM2Step(cMeta, static_cast<uint32_t>(nxt), static_cast<uint32_t>(cMeta & 0xFFFFu), static_cast<uint32_t>((cMeta >> 32u) & 0xFFu) + 1u, wl, baseOut);
            }
            #pragma clang loop unroll(disable)
            while ((cMeta & (1ULL << 56u)) != 0ULL) {
                uint32_t step = static_cast<uint32_t>((cMeta >> 32u) & 0xFFu);
                const uint32_t clim = static_cast<uint32_t>((cMeta >> 40u) & 0xFFu);
                if (step >= clim) {
                    if (!PopSurvMeta(nk, kM2Surv, cMeta)) break;
                    step = static_cast<uint32_t>((cMeta >> 32u) & 0xFFu);
                }
                const uint32_t cv = static_cast<uint32_t>(cMeta & 0xFFFFu);
                const int32_t s = UbI32(kM2Rowptr)[cv], e = UbI32(kM2Rowptr)[cv + 1u], deg = e - s, b = static_cast<int32_t>((cMeta >> 48u) & 0xFFu);
                if (deg <= 0) {
                    FillDeadTailUb(baseOut + b * (wl + 1), static_cast<int64_t>(step + 1u), static_cast<int64_t>(clim), static_cast<int64_t>(cv));
                    cMeta = (cMeta & ~0xFF00000000ULL) | (static_cast<uint64_t>(clim) << 32u);
                    continue;
                }
                const uint32_t rvBits = UbU32(kM2RandF32)[rHead + b * wl + static_cast<int32_t>(step)];
                const int32_t triv = PickTrivialBiasedStep(UbU32(kM2ColOff), s, deg, rvBits);
                if (triv >= 0) { cMeta = CommitM2Step(cMeta, static_cast<uint32_t>(triv), cv, step + 1u, wl, baseOut); continue; }
                cMeta = DispatchM2BiasedStep<DT_RAND, DIRECT_F16>(sl, cMeta, s, e, rvBits, wl, baseOut);
                if ((cMeta & (1ULL << 58u)) != 0ULL) { launchEval = true; break; }
                if ((cMeta & (1ULL << 57u)) != 0ULL) break;
            }
        }
        if (launchEval) LaunchEvalSlotV16<DT_RAND, DIRECT_F16>(sl, static_cast<uint32_t>((cMeta >> 16u) & 0xFFFFu));
        SwapU64(cMeta, aMeta);
        nk ^= 1ULL;
    }
}
template <typename DT_RAND> static __aicore__ __attribute__((noinline)) void RunMode2AllChunks() {
    if ((M2Cfg(1) & (1ULL << 48u)) == 0ULL) { RW_KERNEL_EXIT_BARRIER(); return; }
    UbU64(kM2Cfg)[20] = static_cast<uint64_t>(static_cast<int64_t>(-1));
    UbU64(kM2Cfg)[21] = static_cast<uint64_t>(static_cast<int64_t>(-1));
    #pragma clang loop unroll(disable)
    for (UbU64(kM2Cfg)[31] = M2Cfg(11); static_cast<int64_t>(M2Cfg(31)) < static_cast<int64_t>(M2Cfg(12)); UbU64(kM2Cfg)[31] += static_cast<uint64_t>(M2U16(1, 16))) {
        __ubuf__ uint64_t *cfg = UbU64(kM2Cfg);
        const int64_t baseW = static_cast<int64_t>(cfg[31]), wEnd = static_cast<int64_t>(cfg[12]), wl = static_cast<int64_t>(M2U16(1, 0)), cw = static_cast<int64_t>(M2U16(1, 16));
        const int32_t headSkip = static_cast<int32_t>(cfg[30]), tailExtra = static_cast<int32_t>(cfg[30] >> 32u);
        const bool seam = (headSkip > 0 || tailExtra > 0);
        const int64_t curB = (wEnd - baseW > cw) ? cw : (wEnd - baseW), simB = curB + ((seam && tailExtra > 0) ? 1 : 0);
        const int64_t alS = baseW & ~3LL;
        const int32_t seedHead = static_cast<int32_t>(baseW - alS);
        int32_t rRndBlk = 0;
        SyncPipe<AscendC::HardEvent::S_MTE2>(EVENT_ID3);
        if constexpr (sizeof(DT_RAND) == 2) SyncPipe<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        RawCopyGm2UbI64(kM2SeedUb, M2Ptr(15) + static_cast<uint64_t>(alS) * 8ULL, static_cast<int64_t>(seedHead) + simB);
        const int32_t rHead = RawLaunchRandDma<DT_RAND>(M2Ptr(16), baseW * wl, static_cast<int32_t>(simB * wl), static_cast<int64_t>(static_cast<uint32_t>(cfg[2])),
                                                        (sizeof(DT_RAND) == 2) ? kM2EdgeWt0 : kM2RandF32, rRndBlk);
        if constexpr (sizeof(DT_RAND) == 2) {
            SyncPipe<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
            ConvF16ToF32Ub(kM2RandF32, kM2EdgeWt0, (rRndBlk + 63) & ~63);
            SetMask(~0ULL, ~0ULL);
            SyncPipe<AscendC::HardEvent::V_S>(EVENT_ID3);
        } else {
            SyncPipe<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
        }
        cfg[8] = PackU16x4(static_cast<int32_t>(curB), static_cast<int32_t>(simB), tailExtra, seam ? ((4 - headSkip) * 8) : 0);
        cfg[9] = PackU16x4(seedHead, rHead, 0, 0);
        const int32_t nSurv = RunMode2ChunkStep0<DT_RAND>();
        if (nSurv > 0) {
            if (__builtin_expect((M2Cfg(1) & (1ULL << 32u)) != 0ULL, 1)) RunMode2PingPong<DT_RAND, true>(nSurv);
            else RunMode2PingPong<DT_RAND, false>(nSurv);
        }
        const int64_t outCols = wl + 1LL, fBeg = seam ? static_cast<int64_t>(M2Cfg(13)) : (baseW * outCols);
        RawFlushOutI64(M2Ptr(17), fBeg, seam ? (static_cast<int64_t>(M2Cfg(14)) - fBeg) : (curB * outCols), kM2TrajUb + (seam ? 32u : 0u), (baseW + cw) < wEnd);
    }
    RW_KERNEL_EXIT_BARRIER();
}
template <typename DT_RAND> static __aicore__ inline void RunMode1VGatherBiased(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out, GM_ADDR tiling) {
    AscendC::InitSocState();
    {
        const __gm__ RandomWalkTilingData *td = reinterpret_cast<const __gm__ RandomWalkTilingData *>(tiling);
        const int32_t cid = static_cast<int32_t>(AscendC::GetBlockIdx()), usedCores = static_cast<int32_t>(td->usedCores);
        if (cid >= usedCores) {
            AscendC::SyncAll<true>();
            AscendC::SyncAll<true>();
            RW_KERNEL_EXIT_BARRIER();
            return;
        }
        const int32_t numNodes = td->numNodes, numEdges = td->numEdges, alignedN = (numNodes + 127) & ~127;
        const uint32_t bmBytes = static_cast<uint32_t>(((alignedN >> 3) + 31) & ~31);
        const int32_t sh = static_cast<int32_t>((td->coopPrebuild >> 2u) & 0xFu), numChunks = numEdges >> sh, numSuper4 = numChunks >> 2;
        const bool directF16 = ((td->coopPrebuild & 64u) != 0u);
        const bool exactInt = ((td->packedFlags & 4u) != 0u);
        const uint64_t minSc = (td->w0Scaled < td->w1Scaled)
                                   ? ((td->w0Scaled < td->w2Scaled) ? td->w0Scaled : td->w2Scaled)
                                   : ((td->w1Scaled < td->w2Scaled) ? td->w1Scaled : td->w2Scaled);
        const bool approxOk = (minSc >= 256ULL);
        const bool w0EqW1 = (td->w0Scaled == td->w1Scaled), w0EqW2 = (td->w0Scaled == td->w2Scaled);
        const int64_t batchSize = static_cast<int64_t>(td->batchSize), wl = static_cast<int64_t>(td->walkLength), outCols = wl + 1;
        int64_t wStart = 0, wEnd = 0, aBeg = 0, aEnd = 0;
        int32_t headSkip = 0, tailExtra = 0;
        const bool hasW = SliceWalkersSeam32B(cid, td, batchSize, outCols, wStart, wEnd, headSkip, tailExtra, aBeg, aEnd);
        const uint64_t fBits = (directF16 ? (1ULL << 32u) : 0ULL) | (exactInt ? (1ULL << 33u) : 0ULL) |
                               (approxOk ? (1ULL << 34u) : 0ULL) | (w0EqW1 ? (1ULL << 35u) : 0ULL) |
                               (w0EqW2 ? (1ULL << 36u) : 0ULL) | (hasW ? (1ULL << 48u) : 0ULL);
        const uint64_t hPack = directF16 ? td->invPBits : (static_cast<uint64_t>(0x3C00u) << 16u);
        const uint64_t wPack = directF16
                                   ? PackU16x4(static_cast<int32_t>(td->w0Scaled), static_cast<int32_t>(td->w1Scaled), static_cast<int32_t>(td->w2Scaled), 0)
                                   : 0ULL;
        __ubuf__ uint64_t *cfg = UbU64(kM2Cfg);
        Set4U64(cfg, PackU16x4(cid, usedCores, numNodes, numEdges),
                static_cast<uint64_t>(wl) | (static_cast<uint64_t>(td->chunkWalkers) << 16u) | fBits,
                static_cast<uint64_t>(static_cast<uint32_t>(batchSize * wl)), PackU16x4(alignedN, static_cast<int32_t>(bmBytes), numChunks, 0));
        Set4U64(cfg + 4, hPack, wPack, td->invQBits, PackU16x4(sh, numSuper4 >> 2, numSuper4, 0));
        cfg[10] = reinterpret_cast<uintptr_t>(tiling);
        Set4U64(cfg + 11, static_cast<uint64_t>(wStart), static_cast<uint64_t>(wEnd), static_cast<uint64_t>(aBeg), static_cast<uint64_t>(aEnd));
        Set4U64(cfg + 15, reinterpret_cast<uintptr_t>(seed), reinterpret_cast<uintptr_t>(rand), reinterpret_cast<uintptr_t>(out), reinterpret_cast<uintptr_t>(rowptr));
        cfg[19] = reinterpret_cast<uintptr_t>(col);
        const int32_t baseI = numChunks / usedCores, remI = numChunks % usedCores, nTiles = (numEdges + 2047) >> 11;
        int32_t t0 = cid;
        while (nTiles > 0 && t0 >= nTiles) t0 -= nTiles;
        cfg[28] = PackU16x4(cid * baseI + ((cid < remI) ? cid : remI), baseI + ((cid < remI) ? 1 : 0), t0, 0);
        cfg[30] = static_cast<uint64_t>(static_cast<uint32_t>(headSkip)) | (static_cast<uint64_t>(static_cast<uint32_t>(tailExtra)) << 32u);
    }
    RunMode2PrologueP1<DT_RAND>();
    RunMode2PrologueP2<DT_RAND>();
    RunMode2AllChunks<DT_RAND>();
}
// Module 03_mode2_general.inl: Turbo Vector Biased (N<=64K PresentF16 + N<=1M VGather-BM) & General Engine
enum Mode3Ub : uint32_t {
    kM3TileCap = 1020u, kM3TagCap = 256u, kM3OutMax = 1024u, kM3MaxTileW = 1024u,
    kM3Pool = 0x00000u, kM3Tags = 0x20000u, kM3Cfg = 0x20400u, kM3Out = 0x20800u,
    kM3GmBuf0 = 0x22800u, kM3GmBuf1 = 0x24800u, kM3ColTile = 0x26800u,
    kM3AuxTile = 0x27800u, kM3AuxTile2 = 0x28900u, kM3AuxTile3 = 0x29900u,
    kM3EwTile = 0x2A900u, kM3S16Tile = 0x2B100u, kM3BsTile = 0x2B200u,
    kM3OvMask = 0x2B300u, kM3BmZMask = 0x2B380u, kM3OvHits = 0x2B400u,
    kM3BitLut32 = 0x2B600u, kM3Mask31 = 0x2B700u,
    kM3TileW = 0x2B800u, kM3End = kM3TileW + kM3MaxTileW * 8u
};
RW_STATIC_ASSERT_UB(kM3End);
static __aicore__ inline uint64_t M3Cfg(uint32_t i) { return UbU64(kM3Cfg)[i]; }
template <typename T> static __aicore__ inline const __gm__ T *M3Ptr(uint32_t i) { return reinterpret_cast<const __gm__ T *>(static_cast<uintptr_t>(M3Cfg(i))); }
static __aicore__ inline uint64_t M3WeightLookup(uint32_t u, uint32_t p, uint32_t slotOff, bool isF16, uint64_t w0, uint64_t w1, uint64_t w2) {
    if (u == p) return w0;
    const bool hit = isF16 ? (UbU16(slotOff)[u] != 0u) : (((UbU32(slotOff)[u >> 5u] >> (u & 31u)) & 1u) != 0u);
    return hit ? w1 : w2;
}
static __aicore__ inline int32_t M3CopyColAligned32B(uint32_t ubDst, GM_ADDR colGm, int64_t elemIdx, int32_t cur) {
    const int64_t alIdx = elemIdx & ~3LL;
    const int32_t head = static_cast<int32_t>(elemIdx - alIdx);
    RawCopyGm2UbI64(ubDst, colGm + static_cast<uint64_t>(alIdx) * 8ULL, static_cast<int64_t>(head + cur));
    return head;
}
static __aicore__ inline void M3CompactAndPadU32(uint32_t dstU32, uint32_t srcI64, int32_t head, int32_t cur) {
    const int32_t tot = head + cur, pad128 = (tot + 127) & ~127;
    CompactI64ToU32Ub(dstU32, srcI64, tot, false);
    if (head > 0 || tot < pad128) {
#if RW_ON_DEVICE
        if (head > 0) {
            set_vector_mask(0ULL, (1ULL << static_cast<uint32_t>(head)) - 1ULL);
            vector_dup(UbU32(dstU32), 0u, 1, 1, 1, 8, 0);
        }
        const uint32_t rem64 = static_cast<uint32_t>(tot & 63);
        if (rem64 != 0u) {
            set_vector_mask(0ULL, (~0ULL) << rem64);
            vector_dup(UbU32(dstU32 + static_cast<uint32_t>(tot & ~63) * 4u), 0u, 1, 1, 1, 8, 0);
        }
        set_vector_mask(0ULL, ~0ULL);
        const int32_t al64 = (tot + 63) & ~63;
        if (al64 < pad128) RawFill256B(dstU32 + static_cast<uint32_t>(al64) * 4u, 0u, 1u);
        AscendC::PipeBarrier<PIPE_V>();
#else
        for (int32_t i = 0; i < head; ++i) UbU32(dstU32)[i] = 0u;
        for (int32_t i = tot; i < pad128; ++i) UbU32(dstU32)[i] = 0u;
#endif
    }
}
static __aicore__ inline void M3CmpEqTilePipeV(uint32_t maskOff, uint32_t colU32Off, int32_t tot, uint32_t prevU32) {
    const int32_t nW64 = (tot + 63) >> 6;
#if RW_ON_DEVICE
    set_vector_mask(0ULL, ~0ULL);
    vcmpvs_eq(UbPtr<uint8_t>(maskOff), UbI32(colU32Off), static_cast<int32_t>(prevU32), static_cast<uint8_t>(nW64), 1u, 1u, 8u, 8u);
#else
    for (int32_t w = 0; w < nW64; ++w) {
        uint64_t m = 0ULL;
        for (int32_t j = 0; j < 64; ++j)
            if ((w << 6) + j < tot && UbU32(colU32Off)[(w << 6) + j] == prevU32) m |= (1ULL << static_cast<uint32_t>(j));
        UbU64(maskOff)[w] = m;
    }
#endif
}
static __aicore__ inline uint32_t M3CountEqMask(uint32_t maskOff, int32_t head, int32_t cur, int64_t baseOff, uint32_t &totHits, bool saveHits) {
    const int32_t tot = head + cur, nW64 = (tot + 63) >> 6;
    const uint32_t rem = static_cast<uint32_t>(tot & 63);
    const uint64_t headM = (~0ULL) << static_cast<uint32_t>(head);
    const uint64_t tailM = (rem == 0u) ? ~0ULL : ((1ULL << rem) - 1ULL);
    const __ubuf__ uint64_t *bm64 = UbU64(maskOff);
    __ubuf__ int64_t *hits = UbI64(kM3OvHits);
    uint32_t c0 = 0u;
    #pragma clang loop unroll(disable)
    for (int32_t w = 0; w < nW64; w += 4) {
        const int32_t rw = nW64 - w;
        uint64_t a0 = bm64[w], a1 = (rw > 1) ? bm64[w + 1] : 0ULL, a2 = (rw > 2) ? bm64[w + 2] : 0ULL, a3 = (rw > 3) ? bm64[w + 3] : 0ULL;
        if (w == 0) a0 &= headM;
        if (rw <= 4) {
            if (rw == 1) a0 &= tailM;
            else if (rw == 2) a1 &= tailM;
            else if (rw == 3) a2 &= tailM;
            else a3 &= tailM;
        }
        if (__builtin_expect((a0 | a1 | a2 | a3) != 0ULL, 0)) {
            for (int32_t j = 0; j < 4; ++j) {
                uint64_t m = (j == 0) ? a0 : ((j == 1) ? a1 : ((j == 2) ? a2 : a3));
                if (!saveHits) { c0 += static_cast<uint32_t>(__builtin_popcountll(m)); continue; }
                const int64_t bp = baseOff + static_cast<int64_t>(((w + j) << 6) - head);
                for (; m != 0ULL; m &= m - 1ULL) {
                    if (totHits < 64u) hits[totHits] = bp + static_cast<int64_t>(63 - __builtin_clzll(m & (0ULL - m)));
                    ++totHits;
                    ++c0;
                }
            }
        }
    }
    return c0;
}
static __aicore__ inline void M3EvalTilePipeV(uint32_t slotOff, bool isF16, int32_t head, int32_t cur, uint32_t prevU32) {
    const int32_t tot = head + cur, pad128 = (tot + 127) & ~127, nW64 = (tot + 63) >> 6, reps128 = pad128 >> 7;
    M3CmpEqTilePipeV(kM3OvMask, kM3ColTile, tot, prevU32);
    if (isF16) {
#if RW_ON_DEVICE
        set_vector_mask(0ULL, ~0ULL);
        vshl(UbI32(kM3AuxTile), UbI32(kM3ColTile), 1u, static_cast<uint8_t>(pad128 >> 6), 1, 1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        set_vector_mask(~0ULL, ~0ULL);
        vgather(UbU16(kM3EwTile), UbU32(kM3AuxTile), slotOff, 8u, static_cast<uint8_t>(reps128));
        AscendC::PipeBarrier<PIPE_V>();
        const uint32_t vLast = static_cast<uint32_t>(tot & 127);
        if (head > 0 || vLast != 0u) {
            const uint64_t hLo = (head > 0) ? ((1ULL << static_cast<uint32_t>(head)) - 1ULL) : 0ULL;
            const uint64_t tLo = (vLast != 0u && vLast < 64u) ? ((~0ULL) << vLast) : 0ULL;
            const uint64_t tHi = (vLast == 0u) ? 0ULL : ((vLast < 64u) ? ~0ULL : ((~0ULL) << (vLast - 64u)));
            const uint64_t lo0 = (reps128 == 1) ? (hLo | tLo) : hLo, hi0 = (reps128 == 1) ? tHi : 0ULL;
            if ((lo0 | hi0) != 0ULL) {
                set_vector_mask(hi0, lo0);
                vector_dup(UbU16(kM3EwTile), static_cast<uint16_t>(0), 1, 1, 1, 8, 0);
            }
            if (reps128 > 1 && (tLo | tHi) != 0ULL) {
                set_vector_mask(tHi, tLo);
                vector_dup(UbU16(kM3EwTile + static_cast<uint32_t>(pad128 - 128) * 2u), static_cast<uint16_t>(0), 1, 1, 1, 8, 0);
            }
            set_vector_mask(~0ULL, ~0ULL);
            AscendC::PipeBarrier<PIPE_V>();
        }
        vcgadd(UbF16(kM3S16Tile), UbF16(kM3EwTile), reps128, 1, 1, 8);
        vcadd(UbF16(kM3BsTile), UbF16(kM3EwTile), reps128, 1, 1, 8, 0);
        AscendC::PipeBarrier<PIPE_V>();
        vconv_f162s16f(UbPtr<int16_t>(kM3S16Tile), UbF16(kM3S16Tile), 1, 1, 1, 8, 8);
        vconv_f162s16f(UbPtr<int16_t>(kM3BsTile), UbF16(kM3BsTile), 1, 1, 1, 8, 8);
#else
        for (int32_t r = 0; r < reps128; ++r) {
            uint32_t bs = 0u;
            for (int32_t g = 0; g < 8; ++g) {
                uint32_t gs = 0u;
                for (int32_t j = 0; j < 16; ++j) {
                    const int32_t idx = (r << 7) + (g << 4) + j;
                    const uint16_t v = (idx >= head && idx < tot) ? UbU16(slotOff)[UbU32(kM3ColTile)[idx]] : 0u;
                    UbU16(kM3EwTile)[idx] = v;
                    if (v != 0u) ++gs;
                }
                UbU16(kM3S16Tile)[(r << 3) + g] = static_cast<uint16_t>(gs);
                bs += gs;
            }
            UbU16(kM3BsTile)[r] = static_cast<uint16_t>(bs);
        }
#endif
    } else {
#if RW_ON_DEVICE
        set_vector_mask(0ULL, ~0ULL);
        vshr(UbI32(kM3AuxTile), UbI32(kM3ColTile), 5, static_cast<uint8_t>(nW64), 1, 1, 8, 8, false);
        set_vector_mask(~0ULL, ~0ULL);
        vand(UbU16(kM3AuxTile2), UbU16(kM3ColTile), UbU16(kM3Mask31), static_cast<uint8_t>(nW64), 1, 1, 1, 8, 8, 0);
        AscendC::PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, ~0ULL);
        vshl(UbI32(kM3AuxTile), UbI32(kM3AuxTile), 2u, static_cast<uint8_t>(nW64), 1, 1, 8, 8);
        vshl(UbI32(kM3AuxTile2), UbI32(kM3AuxTile2), 2u, static_cast<uint8_t>(nW64), 1, 1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        vgather(UbU32(kM3AuxTile3), UbU32(kM3AuxTile), slotOff, 8u, static_cast<uint8_t>(nW64));
        AscendC::PipeBarrier<PIPE_V>();
        vgather(UbU32(kM3AuxTile), UbU32(kM3AuxTile2), kM3BitLut32, 8u, static_cast<uint8_t>(nW64));
        AscendC::PipeBarrier<PIPE_V>();
        set_vector_mask(~0ULL, ~0ULL);
        vand(UbU16(kM3AuxTile), UbU16(kM3AuxTile3), UbU16(kM3AuxTile), static_cast<uint8_t>(nW64), 1, 1, 1, 8, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, ~0ULL);
        vcmpvs_eq(UbPtr<uint8_t>(kM3BmZMask), UbI32(kM3AuxTile), 0, static_cast<uint8_t>(nW64), 1u, 1u, 8u, 8u);
#else
        for (int32_t w = 0; w < nW64; ++w) {
            uint64_t zm = 0ULL;
            for (int32_t j = 0; j < 64; ++j) {
                const int32_t idx = (w << 6) + j;
                const uint32_t u = (idx >= head && idx < tot) ? UbU32(kM3ColTile)[idx] : 0u;
                if (idx < head || idx >= tot || (((UbU32(slotOff)[u >> 5u] >> (u & 31u)) & 1u) == 0u)) zm |= (1ULL << static_cast<uint32_t>(j));
            }
            UbU64(kM3BmZMask)[w] = zm;
        }
#endif
    }
}
static __aicore__ inline uint64_t M3ReduceTileWeight(bool isF16, int32_t head, int32_t cur, uint64_t w0, uint64_t w1, uint64_t w2) {
    const int32_t tot = head + cur;
    uint32_t c0 = 0u, c1 = 0u;
    if (isF16) {
        uint32_t dummy = 0u;
        c0 = M3CountEqMask(kM3OvMask, head, cur, 0LL, dummy, false);
        c1 = SumU16Swar(kM3BsTile, (tot + 127) >> 7);
    } else {
        const int32_t nW64 = (tot + 63) >> 6;
        const uint32_t rem = static_cast<uint32_t>(tot & 63);
        const uint64_t headM = (~0ULL) << static_cast<uint32_t>(head);
        const uint64_t tailM = (rem == 0u) ? ~0ULL : ((1ULL << rem) - 1ULL);
        const __ubuf__ uint64_t *eqP = UbU64(kM3OvMask), *zmP = UbU64(kM3BmZMask);
        #pragma clang loop unroll(disable)
        for (int32_t w = 0; w < nW64; ++w) {
            uint64_t vm = (w == nW64 - 1) ? tailM : ~0ULL;
            if (w == 0) vm &= headM;
            const uint64_t eqM = eqP[w] & vm, inM = (~zmP[w]) & (~eqM) & vm;
            c0 += static_cast<uint32_t>(__builtin_popcountll(eqM));
            c1 += static_cast<uint32_t>(__builtin_popcountll(inM));
        }
    }
    const uint32_t c2 = static_cast<uint32_t>(cur) - c0 - c1;
    return static_cast<uint64_t>(c0) * w0 + static_cast<uint64_t>(c1) * w1 + static_cast<uint64_t>(c2) * w2;
}
static __aicore__ __attribute__((noinline)) void M3BuildPrevSlot(int32_t prevI32, int64_t ps, int64_t pe, uint32_t slotOff, uint32_t slotBytes, bool isF16) {
    GM_ADDR colGm = reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(M3Cfg(9)));
    SyncPipe<AscendC::HardEvent::S_V>(EVENT_ID2);
    ZeroUbBytes32B(slotOff, slotBytes);
    SyncPipe<AscendC::HardEvent::V_S>(EVENT_ID2);
    const int64_t pdeg = pe - ps, nTiles = (pdeg + static_cast<int64_t>(kM3TileCap) - 1LL) / static_cast<int64_t>(kM3TileCap);
    if (nTiles > 0) {
        const int32_t cur0 = (pdeg > static_cast<int64_t>(kM3TileCap)) ? static_cast<int32_t>(kM3TileCap) : static_cast<int32_t>(pdeg);
        SyncPipe<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        int32_t curHead = M3CopyColAligned32B(kM3GmBuf0, colGm, ps, cur0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        #pragma clang loop unroll(disable)
        for (int64_t t = 0; t < nTiles; ++t) {
            const bool is0 = ((t & 1LL) == 0LL);
            const int64_t off = t * static_cast<int64_t>(kM3TileCap), rem = pdeg - off;
            const int32_t cur = (rem > static_cast<int64_t>(kM3TileCap)) ? static_cast<int32_t>(kM3TileCap) : static_cast<int32_t>(rem);
            int32_t nxtHead = 0;
            if (t + 1 < nTiles) {
                if (t >= 1) WaitSlot<AscendC::HardEvent::V_MTE2>(!is0);
                const int64_t nOff = (t + 1) * static_cast<int64_t>(kM3TileCap), nRem = pdeg - nOff;
                const int32_t nCur = (nRem > static_cast<int64_t>(kM3TileCap)) ? static_cast<int32_t>(kM3TileCap) : static_cast<int32_t>(nRem);
                nxtHead = M3CopyColAligned32B(is0 ? kM3GmBuf1 : kM3GmBuf0, colGm, ps + nOff, nCur);
                SetSlot<AscendC::HardEvent::MTE2_V>(!is0);
            }
            WaitSlot<AscendC::HardEvent::MTE2_V>(is0);
            SyncPipe<AscendC::HardEvent::S_V>(EVENT_ID2);
            CompactI64ToU32Ub(kM3ColTile, is0 ? kM3GmBuf0 : kM3GmBuf1, curHead + cur, false);
            if (t + 2 < nTiles) SetSlot<AscendC::HardEvent::V_MTE2>(is0);
            SyncPipe<AscendC::HardEvent::V_S>(EVENT_ID2);
            const int32_t beg = curHead, end = curHead + cur;
            if (isF16) {
                ScatterTailNodeWtU16<0u>(UbU32(kM3ColTile), beg, end, static_cast<uint16_t>(0x3C00u), UbU16(slotOff));
            } else {
                __ubuf__ uint32_t *bm = UbU32(slotOff);
                int32_t i = beg;
                if (i < end && (i & 1) != 0) { const uint32_t u = UbU32(kM3ColTile)[i++]; bm[u >> 5u] |= (1u << (u & 31u)); }
                const __ubuf__ uint64_t *col64 = UbU64(kM3ColTile);
                #pragma clang loop unroll(disable)
                for (; i + 8 <= end; i += 8) {
                    const uint64_t p0 = col64[i >> 1], p1 = col64[(i >> 1) + 1], p2 = col64[(i >> 1) + 2], p3 = col64[(i >> 1) + 3];
                    const uint32_t u0 = static_cast<uint32_t>(p0), u1 = static_cast<uint32_t>(p0 >> 32u);
                    const uint32_t u2 = static_cast<uint32_t>(p1), u3 = static_cast<uint32_t>(p1 >> 32u);
                    const uint32_t u4 = static_cast<uint32_t>(p2), u5 = static_cast<uint32_t>(p2 >> 32u);
                    const uint32_t u6 = static_cast<uint32_t>(p3), u7 = static_cast<uint32_t>(p3 >> 32u);
                    const uint32_t w0 = u0 >> 5u, w1 = u1 >> 5u, w2 = u2 >> 5u, w3 = u3 >> 5u;
                    const uint32_t w4 = u4 >> 5u, w5 = u5 >> 5u, w6 = u6 >> 5u, w7 = u7 >> 5u;
                    const uint64_t b0 = 1ULL << (w0 & 63u), b1 = 1ULL << (w1 & 63u), b2 = 1ULL << (w2 & 63u), b3 = 1ULL << (w3 & 63u);
                    const uint64_t b4 = 1ULL << (w4 & 63u), b5 = 1ULL << (w5 & 63u), b6 = 1ULL << (w6 & 63u), b7 = 1ULL << (w7 & 63u);
                    const uint64_t m01 = b0 | b1, m23 = b2 | b3, m45 = b4 | b5, m67 = b6 | b7;
                    const uint64_t ov03 = (b0 & b1) | (b2 & b3) | (m01 & m23);
                    const uint64_t ov47 = (b4 & b5) | (b6 & b7) | (m45 & m67);
                    if (__builtin_expect((ov03 | ov47 | ((m01 | m23) & (m45 | m67))) == 0ULL, 1)) {
                        const uint32_t v0 = bm[w0], v1 = bm[w1], v2 = bm[w2], v3 = bm[w3];
                        const uint32_t v4 = bm[w4], v5 = bm[w5], v6 = bm[w6], v7 = bm[w7];
                        bm[w0] = v0 | (1u << (u0 & 31u)); bm[w1] = v1 | (1u << (u1 & 31u));
                        bm[w2] = v2 | (1u << (u2 & 31u)); bm[w3] = v3 | (1u << (u3 & 31u));
                        bm[w4] = v4 | (1u << (u4 & 31u)); bm[w5] = v5 | (1u << (u5 & 31u));
                        bm[w6] = v6 | (1u << (u6 & 31u)); bm[w7] = v7 | (1u << (u7 & 31u));
                    } else {
                        if (__builtin_expect(ov03 == 0ULL, 1)) {
                            const uint32_t v0 = bm[w0], v1 = bm[w1], v2 = bm[w2], v3 = bm[w3];
                            bm[w0] = v0 | (1u << (u0 & 31u)); bm[w1] = v1 | (1u << (u1 & 31u));
                            bm[w2] = v2 | (1u << (u2 & 31u)); bm[w3] = v3 | (1u << (u3 & 31u));
                        } else {
                            bm[w0] |= (1u << (u0 & 31u)); bm[w1] |= (1u << (u1 & 31u));
                            bm[w2] |= (1u << (u2 & 31u)); bm[w3] |= (1u << (u3 & 31u));
                        }
                        if (__builtin_expect(ov47 == 0ULL, 1)) {
                            const uint32_t v4 = bm[w4], v5 = bm[w5], v6 = bm[w6], v7 = bm[w7];
                            bm[w4] = v4 | (1u << (u4 & 31u)); bm[w5] = v5 | (1u << (u5 & 31u));
                            bm[w6] = v6 | (1u << (u6 & 31u)); bm[w7] = v7 | (1u << (u7 & 31u));
                        } else {
                            bm[w4] |= (1u << (u4 & 31u)); bm[w5] |= (1u << (u5 & 31u));
                            bm[w6] |= (1u << (u6 & 31u)); bm[w7] |= (1u << (u7 & 31u));
                        }
                    }
                }
                for (; i < end; ++i) { const uint32_t u = UbU32(kM3ColTile)[i]; bm[u >> 5u] |= (1u << (u & 31u)); }
            }
            curHead = nxtHead;
        }
    }
    if (isF16) UbU16(slotOff)[static_cast<uint32_t>(prevI32)] = 0u;
}
static __aicore__ __attribute__((noinline)) uint32_t M3StreamOvCount(int64_t ob, int64_t oe, uint32_t prevU32) {
    GM_ADDR colGm = reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(M3Cfg(9)));
    const int64_t ovLen = oe - ob, nTiles = (ovLen + static_cast<int64_t>(kM3TileCap) - 1LL) / static_cast<int64_t>(kM3TileCap);
    if (nTiles <= 0) return 0u;
    uint32_t totHits = 0u;
    const int32_t cur0 = (ovLen > static_cast<int64_t>(kM3TileCap)) ? static_cast<int32_t>(kM3TileCap) : static_cast<int32_t>(ovLen);
    SyncPipe<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    int32_t curHead = M3CopyColAligned32B(kM3GmBuf0, colGm, ob, cur0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    #pragma clang loop unroll(disable)
    for (int64_t t = 0; t < nTiles; ++t) {
        const bool is0 = ((t & 1LL) == 0LL);
        const int64_t off = t * static_cast<int64_t>(kM3TileCap), rem = ovLen - off;
        const int32_t cur = (rem > static_cast<int64_t>(kM3TileCap)) ? static_cast<int32_t>(kM3TileCap) : static_cast<int32_t>(rem);
        int32_t nxtHead = 0;
        if (t + 1 < nTiles) {
            if (t >= 1) WaitSlot<AscendC::HardEvent::V_MTE2>(!is0);
            const int64_t nOff = (t + 1) * static_cast<int64_t>(kM3TileCap), nRem = ovLen - nOff;
            const int32_t nCur = (nRem > static_cast<int64_t>(kM3TileCap)) ? static_cast<int32_t>(kM3TileCap) : static_cast<int32_t>(nRem);
            nxtHead = M3CopyColAligned32B(is0 ? kM3GmBuf1 : kM3GmBuf0, colGm, ob + nOff, nCur);
            SetSlot<AscendC::HardEvent::MTE2_V>(!is0);
        }
        WaitSlot<AscendC::HardEvent::MTE2_V>(is0);
        SyncPipe<AscendC::HardEvent::S_V>(EVENT_ID2);
        M3CompactAndPadU32(kM3ColTile, is0 ? kM3GmBuf0 : kM3GmBuf1, curHead, cur);
        if (t + 2 < nTiles) SetSlot<AscendC::HardEvent::V_MTE2>(is0);
        M3CmpEqTilePipeV(kM3OvMask, kM3ColTile, curHead + cur, prevU32);
        SyncPipe<AscendC::HardEvent::V_S>(EVENT_ID2);
        M3CountEqMask(kM3OvMask, curHead, cur, off, totHits, true);
        curHead = nxtHead;
    }
    return totHits;
}
static __aicore__ __attribute__((noinline)) uint64_t M3StreamNonOvSum(
    int64_t segBeg, int64_t segEnd, uint32_t slotOff, bool isF16, uint32_t prevU32, uint32_t &tBaseOut) {
    GM_ADDR colGm = reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(M3Cfg(9)));
    const __gm__ RandomWalkTilingData *td = M3Ptr<RandomWalkTilingData>(13);
    const uint64_t w0 = td->w0Scaled, w1 = td->w1Scaled, w2 = td->w2Scaled;
    const int64_t segLen = segEnd - segBeg, nTiles = (segLen + static_cast<int64_t>(kM3TileCap) - 1LL) / static_cast<int64_t>(kM3TileCap);
    if (nTiles <= 0) return 0ULL;
    uint32_t tIdx = tBaseOut;
    uint64_t sumW = 0ULL;
    const int32_t cur0 = (segLen > static_cast<int64_t>(kM3TileCap)) ? static_cast<int32_t>(kM3TileCap) : static_cast<int32_t>(segLen);
    SyncPipe<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    int32_t curHead = M3CopyColAligned32B(kM3GmBuf0, colGm, segBeg, cur0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    #pragma clang loop unroll(disable)
    for (int64_t t = 0; t < nTiles; ++t) {
        const bool is0 = ((t & 1LL) == 0LL);
        const int64_t off = t * static_cast<int64_t>(kM3TileCap), rem = segLen - off;
        const int32_t cur = (rem > static_cast<int64_t>(kM3TileCap)) ? static_cast<int32_t>(kM3TileCap) : static_cast<int32_t>(rem);
        int32_t nxtHead = 0;
        if (t + 1 < nTiles) {
            if (t >= 1) WaitSlot<AscendC::HardEvent::V_MTE2>(!is0);
            const int64_t nOff = (t + 1) * static_cast<int64_t>(kM3TileCap), nRem = segLen - nOff;
            const int32_t nCur = (nRem > static_cast<int64_t>(kM3TileCap)) ? static_cast<int32_t>(kM3TileCap) : static_cast<int32_t>(nRem);
            nxtHead = M3CopyColAligned32B(is0 ? kM3GmBuf1 : kM3GmBuf0, colGm, segBeg + nOff, nCur);
            SetSlot<AscendC::HardEvent::MTE2_V>(!is0);
        }
        WaitSlot<AscendC::HardEvent::MTE2_V>(is0);
        SyncPipe<AscendC::HardEvent::S_V>(EVENT_ID2);
        M3CompactAndPadU32(kM3ColTile, is0 ? kM3GmBuf0 : kM3GmBuf1, curHead, cur);
        if (t + 2 < nTiles) SetSlot<AscendC::HardEvent::V_MTE2>(is0);
        M3EvalTilePipeV(slotOff, isF16, curHead, cur, prevU32);
        SyncPipe<AscendC::HardEvent::V_S>(EVENT_ID2);
        const uint64_t tw = M3ReduceTileWeight(isF16, curHead, cur, w0, w1, w2);
        if (tIdx < kM3MaxTileW) UbU64(kM3TileW)[tIdx] = tw;
        ++tIdx;
        sumW += tw;
        curHead = nxtHead;
    }
    tBaseOut = tIdx;
    return sumW;
}
static __aicore__ __attribute__((cold, noinline)) int64_t PickMode3ExactF64Cold(
    int64_t s, int64_t deg, uint32_t prevU32, uint32_t slotOff, int32_t lookupMode, uint32_t rvBits) {
    const __gm__ int64_t *colPtr = M3Ptr<int64_t>(9);
    const __gm__ RandomWalkTilingData *td = M3Ptr<RandomWalkTilingData>(13);
    const uint64_t w0 = td->invPBits, w1 = kF64OneBits, w2 = td->invQBits;
    uint64_t th = 0ULL;
    for (int32_t pass = 0; pass < 2; ++pass) {
        uint64_t acc = 0ULL;
        #pragma clang loop unroll(disable)
        for (int64_t k = 0; k < deg; ++k) {
            const uint32_t u = static_cast<uint32_t>(colPtr[s + k]);
            const uint64_t w = (lookupMode >= 2) ? ((u == prevU32) ? w0 : ((lookupMode == 2) ? w2 : w1))
                                                 : M3WeightLookup(u, prevU32, slotOff, lookupMode == 1, w0, w1, w2);
            acc = F64AddPos(acc, w);
            if (pass == 1 && acc > th) return static_cast<int64_t>(u);
        }
        th = F64MulPos(F32BitsToF64Pos(rvBits), acc);
    }
    return colPtr[s + deg - 1];
}
static __aicore__ __attribute__((noinline)) int64_t M3PickInTile(
    int32_t head, int32_t cur, uint32_t prevU32, bool isF16, uint64_t remTh, uint64_t margin, bool &nearEdge) {
    const __gm__ RandomWalkTilingData *td = M3Ptr<RandomWalkTilingData>(13);
    const uint64_t w0 = td->w0Scaled, w1 = td->w1Scaled, w2 = td->w2Scaled;
    const int32_t tot = head + cur;
    uint64_t acc = 0ULL;
    int32_t kBeg = head, kEnd = tot;
    if (isF16) {
        const int32_t nSub = (tot + 15) >> 4;
        #pragma clang loop unroll(disable)
        for (int32_t g = 0; g < nSub; ++g) {
            const int32_t gStart = (g == 0) ? head : (g << 4);
            const int32_t gStop = ((g << 4) + 16 <= tot) ? ((g << 4) + 16) : tot;
            const int32_t gLen = gStop - gStart;
            const uint32_t loB = static_cast<uint32_t>(gStart - (g << 4)), hiB = static_cast<uint32_t>(gStop - (g << 4));
            const uint32_t mask16 = ((1u << hiB) - 1u) & (~0u << loB);
            const uint32_t eq16 = static_cast<uint32_t>((UbU64(kM3OvMask)[g >> 2] >> static_cast<uint32_t>((g & 3) << 4)) & mask16);
            const uint32_t gC0 = static_cast<uint32_t>(__builtin_popcount(eq16));
            const uint32_t gC1 = static_cast<uint32_t>(UbU16(kM3S16Tile)[g]);
            const uint64_t gW = static_cast<uint64_t>(gC0) * w0 + static_cast<uint64_t>(gC1) * w1 + static_cast<uint64_t>(static_cast<uint32_t>(gLen) - gC0 - gC1) * w2;
            if (acc + gW > remTh || g == nSub - 1) { kBeg = gStart; kEnd = gStop; break; }
            acc += gW;
        }
        #pragma clang loop unroll(disable)
        for (int32_t k = kBeg; k < kEnd; ++k) {
            const uint32_t u = UbU32(kM3ColTile)[k];
            const uint64_t w = (u == prevU32) ? w0 : ((UbU16(kM3EwTile)[k] != 0u) ? w1 : w2);
            const uint64_t prevAcc = acc;
            acc += w;
            if (acc > remTh) {
                if (__builtin_expect(margin != 0ULL && ((remTh - prevAcc) < margin || (acc - remTh) <= margin), 0)) nearEdge = true;
                return static_cast<int64_t>(u);
            }
        }
    } else {
        const int32_t nW64 = (tot + 63) >> 6;
        uint64_t winEq = 0ULL, winIn = 0ULL;
        int32_t wBase = 0;
        #pragma clang loop unroll(disable)
        for (int32_t w = 0; w < nW64; ++w) {
            const int32_t wStart = (w == 0) ? head : (w << 6);
            const int32_t wStop = ((w << 6) + 64 <= tot) ? ((w << 6) + 64) : tot;
            const int32_t wLen = wStop - wStart;
            const int32_t localStop = wStop - (w << 6);
            uint64_t vm = (localStop == 64) ? ~0ULL : ((1ULL << static_cast<uint32_t>(localStop)) - 1ULL);
            if (w == 0) vm &= (~0ULL) << static_cast<uint32_t>(head);
            const uint64_t eqM = UbU64(kM3OvMask)[w] & vm, inM = (~UbU64(kM3BmZMask)[w]) & (~eqM) & vm;
            const uint32_t wC0 = static_cast<uint32_t>(__builtin_popcountll(eqM)), wC1 = static_cast<uint32_t>(__builtin_popcountll(inM));
            const uint64_t wW = static_cast<uint64_t>(wC0) * w0 + static_cast<uint64_t>(wC1) * w1 + static_cast<uint64_t>(static_cast<uint32_t>(wLen) - wC0 - wC1) * w2;
            if (acc + wW > remTh || w == nW64 - 1) { kBeg = wStart; kEnd = wStop; wBase = w << 6; winEq = eqM; winIn = inM; break; }
            acc += wW;
        }
        #pragma clang loop unroll(disable)
        for (int32_t k = kBeg; k < kEnd; ++k) {
            const uint32_t b = static_cast<uint32_t>(k - wBase);
            const uint64_t w = (((winEq >> b) & 1ULL) != 0ULL) ? w0 : ((((winIn >> b) & 1ULL) != 0ULL) ? w1 : w2);
            const uint64_t prevAcc = acc;
            acc += w;
            if (acc > remTh) {
                if (__builtin_expect(margin != 0ULL && ((remTh - prevAcc) < margin || (acc - remTh) <= margin), 0)) nearEdge = true;
                return static_cast<int64_t>(UbU32(kM3ColTile)[k]);
            }
        }
    }
    nearEdge = (margin != 0ULL);
    return static_cast<int64_t>(UbU32(kM3ColTile)[tot - 1]);
}
static __aicore__ __attribute__((noinline)) int64_t M3PickNonOvSeg(
    int64_t segBeg, int64_t segEnd, uint32_t tStart, uint32_t tEnd, bool hotInUb,
    uint32_t slotOff, bool isF16, uint32_t prevU32, uint64_t remTh, uint64_t margin, bool &nearEdge) {
    GM_ADDR colGm = reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(M3Cfg(9)));
    const int64_t segLen = segEnd - segBeg;
    int64_t winOff = 0;
    int32_t winCur = (segLen > static_cast<int64_t>(kM3TileCap)) ? static_cast<int32_t>(kM3TileCap) : static_cast<int32_t>(segLen);
    int32_t winHead = static_cast<int32_t>(segBeg & 3LL);
    bool needReload = true;
    if (tEnd <= kM3MaxTileW && tStart < tEnd) {
        uint64_t acc = 0ULL;
        uint32_t wt = tEnd - 1u;
        #pragma clang loop unroll(disable)
        for (uint32_t t = tStart; t < tEnd; ++t) {
            const uint64_t tw = UbU64(kM3TileW)[t];
            if (acc + tw > remTh || t + 1u == tEnd) { wt = t; break; }
            acc += tw;
        }
        remTh -= acc;
        winOff = static_cast<int64_t>(wt - tStart) * static_cast<int64_t>(kM3TileCap);
        winCur = (segLen - winOff > static_cast<int64_t>(kM3TileCap)) ? static_cast<int32_t>(kM3TileCap) : static_cast<int32_t>(segLen - winOff);
        winHead = static_cast<int32_t>((segBeg + winOff) & 3LL);
        if (hotInUb && wt + 1u == tEnd) needReload = false;
    } else if (tEnd > kM3MaxTileW) {
        const __gm__ RandomWalkTilingData *td = M3Ptr<RandomWalkTilingData>(13);
        const uint64_t w0 = td->w0Scaled, w1 = td->w1Scaled, w2 = td->w2Scaled;
        uint64_t acc = 0ULL;
        #pragma clang loop unroll(disable)
        for (int64_t off = 0; off < segLen; off += static_cast<int64_t>(kM3TileCap)) {
            const int32_t cur = (segLen - off > static_cast<int64_t>(kM3TileCap)) ? static_cast<int32_t>(kM3TileCap) : static_cast<int32_t>(segLen - off);
            SyncPipe<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            const int32_t hd = M3CopyColAligned32B(kM3GmBuf0, colGm, segBeg + off, cur);
            SyncPipe<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            SyncPipe<AscendC::HardEvent::S_V>(EVENT_ID2);
            M3CompactAndPadU32(kM3ColTile, kM3GmBuf0, hd, cur);
            M3EvalTilePipeV(slotOff, isF16, hd, cur, prevU32);
            SyncPipe<AscendC::HardEvent::V_S>(EVENT_ID2);
            const uint64_t tw = M3ReduceTileWeight(isF16, hd, cur, w0, w1, w2);
            if (acc + tw > remTh || off + static_cast<int64_t>(kM3TileCap) >= segLen) { remTh -= acc; winCur = cur; winHead = hd; needReload = false; break; }
            acc += tw;
        }
    }
    if (needReload) {
        SyncPipe<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        winHead = M3CopyColAligned32B(kM3GmBuf0, colGm, segBeg + winOff, winCur);
        SyncPipe<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        SyncPipe<AscendC::HardEvent::S_V>(EVENT_ID2);
        M3CompactAndPadU32(kM3ColTile, kM3GmBuf0, winHead, winCur);
        M3EvalTilePipeV(slotOff, isF16, winHead, winCur, prevU32);
        SyncPipe<AscendC::HardEvent::V_S>(EVENT_ID2);
    }
    return M3PickInTile(winHead, winCur, prevU32, isF16, remTh, margin, nearEdge);
}
static __aicore__ __attribute__((noinline)) int64_t M3PickOvSpan(
    int64_t ob, int64_t oe, uint32_t cPrev, uint32_t prevU32, uint64_t w0, uint64_t wb, uint64_t oTh, uint64_t margin, bool &nearEdge) {
    const __gm__ int64_t *colPtr = M3Ptr<int64_t>(9);
    const int64_t ovLen = oe - ob;
    if (cPrev <= 64u) {
        const __ubuf__ int64_t *hits = UbI64(kM3OvHits);
        uint64_t acc = 0ULL;
        int64_t cur = 0;
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0u; i < cPrev; ++i) {
            const int64_t h = hits[i];
            const uint64_t gw = static_cast<uint64_t>(h - cur) * wb;
            if (acc + gw > oTh) {
                const uint64_t rem = oTh - acc;
                const uint64_t k = rem / wb;
                if (__builtin_expect(margin != 0ULL && ((rem - k * wb) < margin || ((k + 1ULL) * wb - rem) <= margin), 0)) nearEdge = true;
                return colPtr[ob + cur + static_cast<int64_t>(k)];
            }
            acc += gw;
            if (acc + w0 > oTh) {
                if (__builtin_expect(margin != 0ULL && ((oTh - acc) < margin || (acc + w0 - oTh) <= margin), 0)) nearEdge = true;
                return static_cast<int64_t>(prevU32);
            }
            acc += w0;
            cur = h + 1;
        }
        const uint64_t rem = oTh - acc, k = rem / wb;
        if (__builtin_expect(margin != 0ULL && ((rem - k * wb) < margin || ((k + 1ULL) * wb - rem) <= margin), 0)) nearEdge = true;
        const int64_t idx = cur + static_cast<int64_t>(k);
        return colPtr[ob + ((idx < ovLen) ? idx : (ovLen - 1))];
    }
    GM_ADDR colGm = reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(M3Cfg(9)));
    uint64_t acc = 0ULL;
    #pragma clang loop unroll(disable)
    for (int64_t off = 0; off < ovLen; off += static_cast<int64_t>(kM3TileCap)) {
        const int32_t cur = (ovLen - off > static_cast<int64_t>(kM3TileCap)) ? static_cast<int32_t>(kM3TileCap) : static_cast<int32_t>(ovLen - off);
        SyncPipe<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        const int32_t hd = M3CopyColAligned32B(kM3GmBuf0, colGm, ob + off, cur);
        SyncPipe<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        SyncPipe<AscendC::HardEvent::S_V>(EVENT_ID2);
        M3CompactAndPadU32(kM3ColTile, kM3GmBuf0, hd, cur);
        M3CmpEqTilePipeV(kM3OvMask, kM3ColTile, hd + cur, prevU32);
        SyncPipe<AscendC::HardEvent::V_S>(EVENT_ID2);
        uint32_t dummy = 0u;
        const uint32_t tc0 = M3CountEqMask(kM3OvMask, hd, cur, 0LL, dummy, false);
        const uint64_t tw = static_cast<uint64_t>(tc0) * w0 + static_cast<uint64_t>(static_cast<uint32_t>(cur) - tc0) * wb;
        if (acc + tw > oTh || off + static_cast<int64_t>(kM3TileCap) >= ovLen) {
            #pragma clang loop unroll(disable)
            for (int32_t k = hd; k < hd + cur; ++k) {
                const uint32_t u = UbU32(kM3ColTile)[k];
                const uint64_t w = (u == prevU32) ? w0 : wb, pAcc = acc;
                acc += w;
                if (acc > oTh) {
                    if (__builtin_expect(margin != 0ULL && ((oTh - pAcc) < margin || (acc - oTh) <= margin), 0)) nearEdge = true;
                    return static_cast<int64_t>(u);
                }
            }
            break;
        }
        acc += tw;
    }
    nearEdge = (margin != 0ULL);
    return colPtr[oe - 1];
}
static __aicore__ __attribute__((noinline)) int64_t PickMode3UbBm(int64_t s, int64_t deg, int32_t prevI32, uint32_t rvBits) {
    const __gm__ int64_t *rpPtr = M3Ptr<int64_t>(8), *colPtr = M3Ptr<int64_t>(9);
    const __gm__ RandomWalkTilingData *td = M3Ptr<RandomWalkTilingData>(13);
    const uint64_t cfg7 = M3Cfg(7);
    const int32_t numSlots = static_cast<int32_t>(cfg7 & 0xFFFFu);
    const uint32_t slotBytes = static_cast<uint32_t>((cfg7 >> 16u) & 0xFFFFFFFFu);
    const uint32_t exactIntSum = static_cast<uint32_t>((cfg7 >> 49u) & 1u), approxOk = static_cast<uint32_t>((cfg7 >> 52u) & 1u);
    const bool isF16 = ((cfg7 & (1ULL << 53u)) != 0ULL);
    const uint32_t prevU32 = static_cast<uint32_t>(prevI32);
    const int64_t e = s + deg, ps = rpPtr[prevI32], pe = rpPtr[prevI32 + 1];
    int64_t ob = s, oe = s;
    uint64_t wb = td->w1Scaled;
    if (pe <= ps) { oe = e; wb = td->w2Scaled; }
    else if (ps <= s && e <= pe) oe = e;
    else { ob = (ps > s) ? ((ps < e) ? ps : e) : s; oe = (pe > ob) ? ((pe < e) ? pe : e) : ob; }
    const bool needNonOv = (s < ob) || (oe < e);
    const uint64_t w0 = td->w0Scaled;
    if (!needNonOv && w0 == wb && exactIntSum != 0u) return colPtr[s + UniformPickOffsetPos(rvBits, static_cast<uint64_t>(deg))];
    uint32_t slotOff = kM3Pool;
    if (needNonOv) {
        if (static_cast<int32_t>(M3Cfg(14)) != prevI32) {
            const int32_t slotIdx = static_cast<int32_t>((((prevU32 * 2654435761u) >> 16u) * static_cast<uint32_t>(numSlots)) >> 16u);
            slotOff = kM3Pool + static_cast<uint32_t>(slotIdx) * slotBytes;
            if (UbI32(kM3Tags)[slotIdx] != prevI32) {
                M3BuildPrevSlot(prevI32, ps, pe, slotOff, slotBytes, isF16);
                UbI32(kM3Tags)[slotIdx] = prevI32;
            }
            UbU64(kM3Cfg)[14] = static_cast<uint64_t>(static_cast<int64_t>(prevI32));
            UbU64(kM3Cfg)[15] = static_cast<uint64_t>(slotOff);
        } else {
            slotOff = static_cast<uint32_t>(M3Cfg(15));
        }
    }
    const int32_t f64Mode = needNonOv ? (isF16 ? 1 : 0) : ((pe <= ps) ? 2 : 3);
    if (__builtin_expect(exactIntSum == 0u && (approxOk == 0u || deg >= 65536), 0))
        return PickMode3ExactF64Cold(s, deg, prevU32, slotOff, f64Mode, rvBits);
    uint32_t tEnd0 = 0u, tEnd2 = 0u, cPrev = 0u;
    uint64_t sw0 = 0ULL, sw1 = 0ULL, sw2 = 0ULL;
    if (s < ob) sw0 = M3StreamNonOvSum(s, ob, slotOff, isF16, prevU32, tEnd0);
    tEnd2 = tEnd0;
    if (oe < e) sw2 = M3StreamNonOvSum(oe, e, slotOff, isF16, prevU32, tEnd2);
    if (ob < oe) {
        cPrev = (w0 != wb) ? M3StreamOvCount(ob, oe, prevU32) : 0u;
        sw1 = static_cast<uint64_t>(oe - ob - static_cast<int64_t>(cPrev)) * wb + static_cast<uint64_t>(cPrev) * w0;
    }
    const uint64_t totW = sw0 + sw1 + sw2;
    const uint64_t rTh = (totW < (1ULL << 29u)) ? ExactThreshFastU24(totW, rvBits) : ExactThreshSlowFallback(totW, rvBits);
    const uint64_t udeg = static_cast<uint64_t>(deg), margin = (exactIntSum != 0u) ? 0ULL : (udeg + ((udeg * udeg) >> 12u) + 32ULL);
    if (rTh >= totW) {
        if (__builtin_expect(margin != 0ULL, 0)) return PickMode3ExactF64Cold(s, deg, prevU32, slotOff, f64Mode, rvBits);
        return colPtr[e - 1];
    }
    bool nearEdge = false;
    int64_t res = colPtr[e - 1];
    if (rTh < sw0) {
        const bool hot = (oe >= e && ob >= oe && tEnd0 > 0u);
        res = M3PickNonOvSeg(s, ob, 0u, tEnd0, hot, slotOff, isF16, prevU32, rTh, margin, nearEdge);
    } else if (rTh < sw0 + sw1) {
        if (w0 == wb) {
            const uint64_t rem = rTh - sw0, k = rem / wb;
            res = colPtr[ob + static_cast<int64_t>((static_cast<int64_t>(k) < oe - ob) ? k : static_cast<uint64_t>(oe - ob - 1))];
        } else {
            res = M3PickOvSpan(ob, oe, cPrev, prevU32, w0, wb, rTh - sw0, margin, nearEdge);
        }
    } else {
        const bool hot = (ob >= oe && tEnd2 > tEnd0);
        res = M3PickNonOvSeg(oe, e, tEnd0, tEnd2, hot, slotOff, isF16, prevU32, rTh - sw0 - sw1, margin, nearEdge);
    }
    if (__builtin_expect(nearEdge, 0)) return PickMode3ExactF64Cold(s, deg, prevU32, slotOff, f64Mode, rvBits);
    return res;
}
static __aicore__ __attribute__((cold, noinline)) uint64_t HugeEdgeWt(int64_t u) {
    if (u == static_cast<int64_t>(M3Cfg(20))) return M3Ptr<RandomWalkTilingData>(13)->invPBits;
    if (M3Cfg(24) != 0ULL) {
        const uint32_t st = static_cast<uint32_t>(M3Cfg(24));
        const __ubuf__ int64_t *htK = UbI64(kM3Pool);
        const __ubuf__ uint32_t *htS = UbU32(kM3Pool + 65536u);
        uint32_t h = (static_cast<uint32_t>(u) * 2654435761u) >> 19u;
        for (uint32_t pr = 0u; pr < 8192u; ++pr, h = (h + 1u) & 8191u) {
            if (htS[h] != st) return M3Ptr<RandomWalkTilingData>(13)->invQBits;
            if (htK[h] == u) return kF64OneBits;
        }
        return M3Ptr<RandomWalkTilingData>(13)->invQBits;
    }
    for (int64_t j = static_cast<int64_t>(M3Cfg(22)); j < static_cast<int64_t>(M3Cfg(23)); ++j)
        if (M3Ptr<int64_t>(9)[j] == u) return kF64OneBits;
    return M3Ptr<RandomWalkTilingData>(13)->invQBits;
}
static __aicore__ __attribute__((cold, noinline)) int64_t PickMode3HugeHt(int64_t s, int64_t deg, int64_t prev, uint32_t rvBits) {
    const int64_t ps = M3Ptr<int64_t>(8)[prev], pe = M3Ptr<int64_t>(8)[prev + 1], pdeg = pe - ps;
    if (ps <= s && s + deg <= pe && M3Ptr<RandomWalkTilingData>(13)->invPBits == kF64OneBits)
        return M3Ptr<int64_t>(9)[s + UniformPickOffsetPos(rvBits, static_cast<uint64_t>(deg))];
    Set4U64(UbU64(kM3Cfg) + 18, static_cast<uint64_t>(s), static_cast<uint64_t>(deg), static_cast<uint64_t>(prev), static_cast<uint64_t>(rvBits));
    UbU64(kM3Cfg)[22] = static_cast<uint64_t>(ps);
    UbU64(kM3Cfg)[23] = static_cast<uint64_t>(pe);
    if (pdeg > 0 && pdeg <= 4096) {
        uint32_t st = static_cast<uint32_t>(M3Cfg(25)) + 1u;
        if (st == 0u) { SyncPipe<AscendC::HardEvent::S_V>(EVENT_ID2); ZeroUbBytes32B(kM3Pool + 65536u, 32768u); SyncPipe<AscendC::HardEvent::V_S>(EVENT_ID2); st = 1u; }
        UbU64(kM3Cfg)[25] = static_cast<uint64_t>(st);
        UbU64(kM3Cfg)[24] = static_cast<uint64_t>(st);
        __ubuf__ int64_t *htK = UbI64(kM3Pool);
        __ubuf__ uint32_t *htS = UbU32(kM3Pool + 65536u);
        for (int64_t j = ps; j < pe; ++j) {
            const int64_t u = M3Ptr<int64_t>(9)[j];
            uint32_t h = (static_cast<uint32_t>(u) * 2654435761u) >> 19u;
            for (; htS[h] == st && htK[h] != u; h = (h + 1u) & 8191u) {}
            htS[h] = st;
            htK[h] = u;
        }
    } else {
        UbU64(kM3Cfg)[24] = 0ULL;
    }
    uint64_t th = 0ULL;
    for (int32_t p = 0; p < 2; ++p) {
        uint64_t acc = 0ULL;
        for (int64_t k = 0; k < static_cast<int64_t>(M3Cfg(19)); ++k) {
            const int64_t u = M3Ptr<int64_t>(9)[static_cast<int64_t>(M3Cfg(18)) + k];
            acc = F64AddPos(acc, HugeEdgeWt(u));
            if (p == 1 && acc > th) return u;
        }
        th = F64MulPos(F32BitsToF64Pos(static_cast<uint32_t>(M3Cfg(21))), acc);
    }
    return M3Ptr<int64_t>(9)[static_cast<int64_t>(M3Cfg(18)) + static_cast<int64_t>(M3Cfg(19)) - 1];
}
template <typename DT_RAND> static __aicore__ __attribute__((noinline)) void RunMode3Loop() {
    const __gm__ int64_t *rp = M3Ptr<int64_t>(8), *cp = M3Ptr<int64_t>(9);
    const bool uniFb = ((M3Cfg(7) & (1ULL << 50u)) != 0ULL), hasEdges = ((M3Cfg(7) & (1ULL << 51u)) != 0ULL);
    int64_t outIdx = 0;
    if (!hasEdges) {
        const __gm__ int64_t *sp = M3Ptr<int64_t>(10);
        const int64_t wStart = static_cast<int64_t>(M3Cfg(0)), wLim = static_cast<int64_t>(M3Cfg(2));
        const int64_t wEnd = static_cast<int64_t>(M3Cfg(1)), wl = static_cast<int64_t>(M3Cfg(3));
        const int64_t headSkip = static_cast<int64_t>(static_cast<int32_t>(M3Cfg(6)));
        const int64_t tailExtra = static_cast<int64_t>(static_cast<int32_t>(M3Cfg(6) >> 32u));
        #pragma clang loop unroll(disable)
        for (int64_t w = wStart; w < wLim; ++w) {
            const int64_t sLim = (w == wEnd) ? (tailExtra - 1) : wl;
            const int64_t emitBeg = (w == wStart) ? headSkip : 0LL;
            const int64_t cnt = sLim - emitBeg + 1;
            if (cnt <= 0) continue;
            const int64_t v = sp[w];
            for (int64_t rem = cnt; rem > 0; ) {
                const int64_t spc = static_cast<int64_t>(kM3OutMax) - outIdx;
                if (spc <= 0) {
                    __ubuf__ uint64_t *m3w = UbU64(kM3Cfg);
                    RawFlushOutI64(reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(m3w[12])), static_cast<int64_t>(m3w[5]), outIdx, kM3Out, true);
                    m3w[5] += static_cast<uint64_t>(outIdx);
                    outIdx = 0;
                    continue;
                }
                const int64_t take = (rem < spc) ? rem : spc;
                FillDeadTailUb(UbI64(kM3Out) + outIdx, 0, take - 1, v);
                outIdx += take;
                rem -= take;
            }
        }
        if (outIdx > 0) RawFlushOutI64(reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(M3Cfg(12))), static_cast<int64_t>(M3Cfg(5)), outIdx, kM3Out, false);
        RW_KERNEL_EXIT_BARRIER();
        return;
    }
    #pragma clang loop unroll(disable)
    for (int64_t w = static_cast<int64_t>(M3Cfg(0)); w < static_cast<int64_t>(M3Cfg(2)); ++w) {
        const int64_t sLim = (w == static_cast<int64_t>(M3Cfg(1))) ? static_cast<int64_t>(static_cast<int32_t>(M3Cfg(6) >> 32u) - 1) : static_cast<int64_t>(M3Cfg(3));
        const int64_t emitBeg = (w == static_cast<int64_t>(M3Cfg(0))) ? static_cast<int64_t>(static_cast<int32_t>(M3Cfg(6))) : 0LL;
        int64_t v = M3Ptr<int64_t>(10)[w], prev = -1;
        #pragma clang loop unroll(disable)
        for (int64_t pos = 0; pos <= sLim; ++pos) {
            if (pos > 0) {
                const int64_t s = rp[v], deg = rp[v + 1] - s;
                if (deg > 0) {
                    const uint32_t rvBits = ReadRandF32Bits<DT_RAND>(M3Ptr<DT_RAND>(11), w * static_cast<int64_t>(M3Cfg(3)) + pos - 1);
                    int64_t nxt = v;
                    if (uniFb || pos == 1 || prev < 0) nxt = cp[s + UniformPickOffsetPos(rvBits, static_cast<uint64_t>(deg))];
                    else if (deg == 1 || rvBits == 0u || (rvBits >> 31u) != 0u || (deg == 2 && cp[s] == cp[s + 1])) nxt = cp[s];
                    else if (((rvBits >> 23u) & 0xFFu) >= 127u) nxt = cp[s + deg - 1];
                    else if ((M3Cfg(7) & (1ULL << 48u)) != 0ULL) nxt = PickMode3UbBm(s, deg, static_cast<int32_t>(prev), rvBits);
                    else nxt = PickMode3HugeHt(s, deg, prev, rvBits);
                    prev = v;
                    v = nxt;
                }
            }
            if (pos >= emitBeg) {
                UbI64(kM3Out)[outIdx++] = v;
                if (outIdx == static_cast<int64_t>(kM3OutMax)) {
                    __ubuf__ uint64_t *m3w = UbU64(kM3Cfg);
                    RawFlushOutI64(reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(m3w[12])), static_cast<int64_t>(m3w[5]),
                                   outIdx, kM3Out, (w + 1 < static_cast<int64_t>(m3w[2]) || pos < sLim));
                    m3w[5] += static_cast<uint64_t>(outIdx);
                    outIdx = 0;
                }
            }
        }
    }
    if (outIdx > 0) RawFlushOutI64(reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(M3Cfg(12))), static_cast<int64_t>(M3Cfg(5)), outIdx, kM3Out, false);
    RW_KERNEL_EXIT_BARRIER();
}
template <typename DT_RAND> static __aicore__ inline void RunMode2GeneralBiased(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out, GM_ADDR tiling) {
    AscendC::InitSocState();
    SetMaskNormDev();
    {
        const __gm__ RandomWalkTilingData *td = reinterpret_cast<const __gm__ RandomWalkTilingData *>(tiling);
        const int64_t numNodes = static_cast<int64_t>(td->numNodes), batchSize = static_cast<int64_t>(td->batchSize);
        const int64_t wl = static_cast<int64_t>(td->walkLength), outCols = wl + 1;
        int64_t wStart = 0, wEnd = 0, aBeg = 0, aEnd = 0;
        int32_t headSkip = 0, tailExtra = 0;
        if (!SliceWalkersSeam32B(static_cast<int32_t>(AscendC::GetBlockIdx()), td, batchSize, outCols, wStart, wEnd, headSkip, tailExtra, aBeg, aEnd)) return;
        const bool uniFb = ((td->packedFlags & 32u) != 0u), useUbBm = (!uniFb) && (numNodes <= 1048576);
        const bool isF16 = useUbBm && (numNodes <= 65536);
        const uint32_t slotBytes = useUbBm
            ? (isF16 ? static_cast<uint32_t>(((numNodes > 0) ? ((numNodes + 127) & ~127) : 128) * 2)
                     : static_cast<uint32_t>(((numNodes > 0) ? ((numNodes + 255) & ~255) : 256) >> 3))
            : 256u;
        int32_t numSlots = useUbBm ? static_cast<int32_t>(kM3Tags / slotBytes) : 1;
        numSlots = (numSlots > static_cast<int32_t>(kM3TagCap)) ? static_cast<int32_t>(kM3TagCap) : ((numSlots < 1) ? 1 : numSlots);
        if (useUbBm) {
            RawFill256B(kM3Tags, 0xFFFFFFFFu, 4u);
            if (!isF16) {
                RawFill256B(kM3Mask31, 31u, 1u);
                SyncPipe<AscendC::HardEvent::V_S>(EVENT_ID1);
                #pragma unroll
                for (uint32_t b = 0u; b < 16u; ++b)
                    UbU64(kM3BitLut32)[b] = static_cast<uint64_t>(1u << (b * 2u)) | (static_cast<uint64_t>(1u << (b * 2u + 1u)) << 32u);
                SyncPipe<AscendC::HardEvent::S_V>(EVENT_ID1);
            } else {
                SyncPipe<AscendC::HardEvent::V_S>(EVENT_ID1);
            }
        } else if (!uniFb) {
            ZeroUbBytes32B(kM3Pool + 65536u, 32768u);
            SyncPipe<AscendC::HardEvent::V_S>(EVENT_ID1);
        }
        const uint64_t minScaled = (td->w0Scaled < td->w1Scaled)
                                       ? ((td->w0Scaled < td->w2Scaled) ? td->w0Scaled : td->w2Scaled)
                                       : ((td->w1Scaled < td->w2Scaled) ? td->w1Scaled : td->w2Scaled);
        const bool approxOk = (minScaled >= 256ULL);
        __ubuf__ uint64_t *m3 = UbU64(kM3Cfg);
        Set4U64(m3, static_cast<uint64_t>(wStart), static_cast<uint64_t>(wEnd), static_cast<uint64_t>(wEnd + ((tailExtra > 0) ? 1 : 0)), static_cast<uint64_t>(wl));
        Set4U64(m3 + 4, static_cast<uint64_t>(batchSize * outCols), static_cast<uint64_t>(aBeg),
                static_cast<uint64_t>(static_cast<uint32_t>(headSkip)) | (static_cast<uint64_t>(static_cast<uint32_t>(tailExtra)) << 32u),
                static_cast<uint64_t>(static_cast<uint32_t>(numSlots)) | (static_cast<uint64_t>(slotBytes) << 16u) |
                    (useUbBm ? (1ULL << 48u) : 0ULL) | (static_cast<uint64_t>((td->packedFlags >> 2u) & 1u) << 49u) |
                    (uniFb ? (1ULL << 50u) : 0ULL) | ((td->numEdges > 0) ? (1ULL << 51u) : 0ULL) |
                    (approxOk ? (1ULL << 52u) : 0ULL) | (isF16 ? (1ULL << 53u) : 0ULL));
        Set4U64(m3 + 8, reinterpret_cast<uintptr_t>(rowptr), reinterpret_cast<uintptr_t>(col), reinterpret_cast<uintptr_t>(seed), reinterpret_cast<uintptr_t>(rand));
        Set4U64(m3 + 12, reinterpret_cast<uintptr_t>(out), reinterpret_cast<uintptr_t>(tiling), static_cast<uint64_t>(static_cast<int64_t>(-1)), kM3Pool);
        m3[24] = 0ULL;
        m3[25] = 0ULL;
    }
    RunMode3Loop<DT_RAND>();
}
// Module 04_entry.inl: Pure AIV_ONLY 7-Mode Kernel Entry (Zero FFTS+ Tax)
#endif  // !defined(__DAV_C220_CUBE__)
#ifndef KERNEL_TASK_TYPE_DEFAULT
#define KERNEL_TASK_TYPE_DEFAULT(val) ((void)0)
#endif
template <typename DT_RAND, uint32_t MODE> __global__ __aicore__ void random_walk(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
    __attribute__((aligned(512)));
template <typename DT_RAND, uint32_t MODE> __global__ __aicore__ __attribute__((aligned(512))) void random_walk(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    REGISTER_TILING_DEFAULT(RandomWalkTilingData);
    (void)workspace;
#if !defined(__DAV_C220_CUBE__)
#if defined(__CCE_AICORE__)
    AscendC::ICachePreLoad((MODE == 4u) ? 1 : ((MODE == 0u || MODE == 5u || MODE == 6u) ? 2 : ((MODE == 1u) ? 6 : 8)));
#endif
    if constexpr (MODE == 4u) RunMode4TinyLeaf<DT_RAND>(rowptr, col, seed, rand, out, tiling);
    else if constexpr (MODE == 0u) RunMode0Core4<DT_RAND, true>(rowptr, col, seed, rand, out, tiling);
    else if constexpr (MODE == 5u) RunMode0Core4<DT_RAND, false>(rowptr, col, seed, rand, out, tiling);
    else if constexpr (MODE == 6u) RunMode0VecUbCsr<DT_RAND>(rowptr, col, seed, rand, out, tiling);
    else if constexpr (MODE == 1u) RunMode1Compact256<DT_RAND>(rowptr, col, seed, rand, out, tiling);
    else if constexpr (MODE == 2u) RunMode1VGatherBiased<DT_RAND>(rowptr, col, seed, rand, out, tiling);
    else RunMode2GeneralBiased<DT_RAND>(rowptr, col, seed, rand, out, tiling);
#else
    (void)rowptr; (void)col; (void)seed; (void)rand; (void)out; (void)tiling;
#endif
}
