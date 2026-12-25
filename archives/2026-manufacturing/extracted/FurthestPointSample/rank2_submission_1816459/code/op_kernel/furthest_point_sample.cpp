// FurthestPointSample AscendC Kernel - Hardware-Aligned Flat Regimes
#include "kernel_operator.h"

#include "furthest_point_sample_tiling.h"
#include "tiling_key_furthest_point_sample.h"

namespace fps_common {
using namespace AscendC;

__aicore__ constexpr uint32_t FpsAlignUp(uint32_t n, uint32_t a) { return (n + a - 1u) / a * a; }
__aicore__ constexpr uint32_t AlignBG0(uint32_t n) { uint32_t a = FpsAlignUp(n, 256u); return ((a & 256u) != 0u) ? (a + 256u) : a; }
__aicore__ constexpr uint32_t AlignBG1(uint32_t n) { uint32_t a = FpsAlignUp(n, 256u); return ((a & 256u) == 0u) ? (a + 256u) : a; }

template <typename T, uint32_t OFF>
__aicore__ __attribute__((always_inline)) inline __ubuf__ T *UBC() {
    return reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(OFF));
}
template <typename T>
__aicore__ __attribute__((always_inline)) inline __ubuf__ T *UBDyn(uint32_t byteOffset) {
    return reinterpret_cast<__ubuf__ T *>(LocalTensor<T>(TPosition::VECCALC, byteOffset, 1).GetPhyAddr());
}
template <HardEvent E>
__aicore__ __attribute__((always_inline)) inline void Fence() { SetFlag<E>(EVENT_ID0); WaitFlag<E>(EVENT_ID0); }

__aicore__ __attribute__((always_inline)) inline float ClampF(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}
template <bool C, typename A, typename B> struct FpsCond { using type = A; };
template <typename A, typename B> struct FpsCond<false, A, B> { using type = B; };
__aicore__ __attribute__((always_inline)) inline float    U32ToF32(uint32_t u) { float f = 0.0f; __builtin_memcpy(&f, &u, 4); return f; }
__aicore__ __attribute__((always_inline)) inline uint32_t F32ToU32(float f)    { uint32_t u = 0u; __builtin_memcpy(&u, &f, 4); return u; }
__aicore__ __attribute__((always_inline)) inline half     U16ToF16(uint16_t u) { half h = static_cast<half>(0.0f); __builtin_memcpy(&h, &u, 2); return h; }
__aicore__ __attribute__((always_inline)) inline uint16_t F16ToU16(half h)     { uint16_t u = 0u; __builtin_memcpy(&u, &h, 2); return u; }
__aicore__ __attribute__((always_inline)) inline void UnpackBLoc4(uint64_t q, uint32_t &l0, uint32_t &l1, uint32_t &l2, uint32_t &l3) {
    l0 = uint32_t(q & 0xFFFFu); l1 = uint32_t((q >> 16) & 0xFFFFu); l2 = uint32_t((q >> 32) & 0xFFFFu); l3 = uint32_t(q >> 48);
}

__aicore__ __attribute__((always_inline)) inline uint64_t Leaf8CMOV_Off(uint32_t offMd, uint64_t blk8, uint32_t mBits) {
    auto *p64 = reinterpret_cast<__ubuf__ const uint64_t *>(static_cast<uintptr_t>(offMd) + (blk8 << 5));
    uint64_t w0 = p64[0], w1 = p64[1], w2 = p64[2], w3 = p64[3];
    uint64_t idx = 7ULL;
    if (uint32_t(w3) == mBits)       idx = 6ULL;
    if (uint32_t(w2 >> 32) == mBits) idx = 5ULL;
    if (uint32_t(w2) == mBits)       idx = 4ULL;
    if (uint32_t(w1 >> 32) == mBits) idx = 3ULL;
    if (uint32_t(w1) == mBits)       idx = 2ULL;
    if (uint32_t(w0 >> 32) == mBits) idx = 1ULL;
    if (uint32_t(w0) == mBits)       idx = 0ULL;
    return (blk8 << 3) + idx;
}

template <typename T, uint32_t OFF, uint32_t N>
__aicore__ __attribute__((always_inline)) inline void InitIdentityFast() {
    auto *u64 = UBC<uint64_t, OFF>();
    if constexpr (sizeof(T) == 4) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) u64[i] = (uint64_t(2u * i + 1u) << 32) | uint64_t(2u * i);
        Fence<HardEvent::S_V>();
        auto *p = UBC<int32_t, OFF>();
        set_vector_mask(0ULL, 0xFFFFULL);     vadds(p + 16, p, int32_t(16), 1, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0xFFFFFFFFULL); vadds(p + 32, p, int32_t(32), 1, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, ~0ULL);
        #pragma unroll
        for (uint32_t o = 64u; o < 512u; o += 64u) vadds(p + o, p, int32_t(o), 1, 1, 1, 8, 8);
        if constexpr (N >= 1024u) {
            PipeBarrier<PIPE_V>();
            vadds(p + 512, p, int32_t(512), 8, 1, 1, 8, 8);
            if constexpr (N >= 2048u) {
                vadds(p + 1024, p, int32_t(1024), 8, 1, 1, 8, 8);
                vadds(p + 1536, p, int32_t(1536), 8, 1, 1, 8, 8);
            }
        }
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint64_t b = uint64_t(4u * i);
            u64[i] = b | ((b + 1ULL) << 16) | ((b + 2ULL) << 32) | ((b + 3ULL) << 48);
        }
        Fence<HardEvent::S_V>();
        auto *p = UBC<int16_t, OFF>();
        set_vector_mask(0ULL, 0xFFFFFFFFULL); vadds(p + 32, p, int16_t(32), 1, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, ~0ULL);         vadds(p + 64, p, int16_t(64), 1, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        set_vector_mask(~0ULL, ~0ULL);
        vadds(p + 128, p, int16_t(128), 1, 1, 1, 8, 8);
        if constexpr (N >= 512u) { vadds(p + 256, p, int16_t(256), 1, 1, 1, 8, 8); vadds(p + 384, p, int16_t(384), 1, 1, 1, 8, 8); }
        if constexpr (N >= 1024u) {
            PipeBarrier<PIPE_V>();
            vadds(p + 512, p, int16_t(512), 4, 1, 1, 8, 8);
            if constexpr (N >= 2048u) {
                vadds(p + 1024, p, int16_t(1024), 4, 1, 1, 8, 8);
                vadds(p + 1536, p, int16_t(1536), 4, 1, 1, 8, 8);
            }
        }
    }
    PipeBarrier<PIPE_V>();
}
template <uint32_t OFF, uint32_t N> __aicore__ __attribute__((always_inline)) inline void InitIdentityU32Fast() { InitIdentityFast<int32_t, OFF, N>(); }
template <uint32_t OFF, uint32_t N> __aicore__ __attribute__((always_inline)) inline void InitIdentityU16Fast() { InitIdentityFast<int16_t, OFF, N>(); }

__aicore__ __attribute__((always_inline)) inline void BuildPatDyn(__ubuf__ int32_t *patI32, uint8_t reps) {
    constexpr uint32_t kW[3] = {0x49249249u, 0x92492492u, 0x24924924u};
    #pragma unroll
    for (uint32_t ph = 0u; ph < 3u; ++ph) {
        set_vector_mask(0ULL, uint64_t(0x249249ULL) << ph);
        vector_dup(patI32, int32_t(kW[ph]), reps, 1, 1, 3, 0);
    }
}
template <uint32_t OFF_PAT, uint8_t PAT_R>
__aicore__ __attribute__((always_inline)) inline void BuildPatF32() { BuildPatDyn(UBC<int32_t, OFF_PAT>(), PAT_R); }
template <uint32_t OFF_PAT, uint32_t HALF_N>
__aicore__ __attribute__((always_inline)) inline void BuildPatF16Half() { BuildPatF32<OFF_PAT, uint8_t((3u * HALF_N) / 768u + 1u)>(); }

template <typename T>
__aicore__ __attribute__((always_inline)) inline void DeinterleavePtr(
        __ubuf__ T *px, __ubuf__ T *py, __ubuf__ T *pz, __ubuf__ T *raw, __ubuf__ int32_t *patI32) {
    using U = typename FpsCond<sizeof(T) == 2, uint16_t, uint32_t>::type;
    constexpr uint32_t pyOff = (sizeof(T) == 2) ? 32u : 16u, pzOff = (sizeof(T) == 2) ? 16u : 8u;
    auto *p = reinterpret_cast<__ubuf__ U *>(patI32); auto *r = reinterpret_cast<__ubuf__ U *>(raw);
    vreducev2(reinterpret_cast<__ubuf__ U *>(px), r, p,         1, 1, 0, 8, 1);
    vreducev2(reinterpret_cast<__ubuf__ U *>(py), r, p + pyOff, 1, 1, 0, 8, 1);
    vreducev2(reinterpret_cast<__ubuf__ U *>(pz), r, p + pzOff, 1, 1, 0, 8, 1);
}
template <typename T, uint32_t OFF_PX, uint32_t OFF_PY, uint32_t OFF_PZ, uint32_t OFF_RAW, uint32_t OFF_PAT>
__aicore__ __attribute__((always_inline)) inline void DeinterleaveXYZ(uint32_t dstOff = 0u, uint32_t rawByteOff = 0u) {
    DeinterleavePtr<T>(UBC<T, OFF_PX>() + dstOff, UBC<T, OFF_PY>() + dstOff, UBC<T, OFF_PZ>() + dstOff,
                       reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(OFF_RAW + rawByteOff)), UBC<int32_t, OFF_PAT>());
}
template <typename T>
__aicore__ __attribute__((always_inline)) inline void DeinterleaveChunks(
        __ubuf__ T *px, __ubuf__ T *py, __ubuf__ T *pz, __ubuf__ T *raw, __ubuf__ int32_t *patI32, uint32_t nAct) {
    for (uint32_t off = 0u; off < nAct; off += 512u) {
        const uint32_t ch = (nAct - off > 512u) ? 512u : (nAct - off);
        SetMaskCount(); set_vector_mask(0ULL, uint64_t(ch * 3u));
        DeinterleavePtr<T>(px + off, py + off, pz + off, raw + off * 3u, patI32);
    }
    SetMaskNorm();
}
template <typename T, typename TIdx, uint32_t SRC_MD, uint32_t DST_MD, uint32_t OFF_MAT, uint32_t OFF_TMP2,
          uint8_t D_REP, bool HAS_TIDX, bool HAS_BLOC, uint32_t SHIFT = ((sizeof(T) == 2) ? 7u : 6u)>
__aicore__ __attribute__((always_inline)) inline uint64_t PickStepP3(
        uint64_t loc, __ubuf__ int32_t *outI, uint32_t t, __ubuf__ const TIdx *tIdx, __ubuf__ uint16_t *bLoc, uint32_t nBatch) {
    vmin(UBC<T, DST_MD>(), UBC<T, SRC_MD>(), UBC<T, OFF_MAT>() + (loc << SHIFT), 13, 1, 1, 1, D_REP, 0, 0);
    vcmax(UBC<T, OFF_TMP2>(), UBC<T, DST_MD>(), 1, 1, 1, 8, Order_t::VALUE_INDEX);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    if constexpr (HAS_TIDX) outI[t] = int32_t(tIdx[loc]);
    else                    outI[t] = int32_t(loc);
    if constexpr (HAS_BLOC) bLoc[nBatch] = uint16_t(loc);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return static_cast<uint64_t>(get_max_min_cnt());
}

template <uint32_t OFF_MD, uint32_t OFF_PX, uint32_t OFF_PY, uint32_t OFF_PZ>
__aicore__ __attribute__((always_inline)) inline void PadTailMaskF16(uint32_t tail, uint32_t elemOff = 0u) {
    uint64_t loM = (tail < 64u) ? ~((1ULL << tail) - 1ULL) : 0ULL;
    uint64_t hiM = (tail < 64u) ? ~0ULL : ~((1ULL << (tail - 64u)) - 1ULL);
    set_vector_mask(hiM, loM);
    vector_dup(UBC<half, OFF_MD>() + elemOff, static_cast<half>(-1.0f), 1, 1, 1, 8, 0);
    vector_dup(UBC<half, OFF_PX>() + elemOff, static_cast<half>(0.0f),  1, 1, 1, 8, 0);
    vector_dup(UBC<half, OFF_PY>() + elemOff, static_cast<half>(0.0f),  1, 1, 1, 8, 0);
    vector_dup(UBC<half, OFF_PZ>() + elemOff, static_cast<half>(0.0f),  1, 1, 1, 8, 0);
    set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ __attribute__((always_inline)) inline void ChkNonNegPairF16(
        uint64_t w, uint64_t base, uint32_t &bv, uint64_t &loc) {
    uint32_t v0 = uint32_t(w & 0xFFFFu);
    if ((v0 & 0x8000u) == 0u && v0 > bv) { bv = v0; loc = base + ((w >> 16) & 0xFFFFULL); }
    uint32_t v1 = uint32_t((w >> 32) & 0xFFFFu);
    if ((v1 & 0x8000u) == 0u && v1 > bv) { bv = v1; loc = base + 128ULL + (w >> 48); }
}
template <uint32_t R_C>
__aicore__ __attribute__((always_inline)) inline void ReduceNonNegVcmaxF16(
        __ubuf__ const uint64_t *t64, uint32_t &bv, uint64_t &loc) {
    bv = 0u; loc = 0ULL;
    if constexpr (R_C == 4u) {
        uint64_t w0 = t64[0], w1 = t64[1];
        ChkNonNegPairF16(w0, 0ULL, bv, loc); ChkNonNegPairF16(w1, 256ULL, bv, loc);
    } else if constexpr (R_C == 8u) {
        uint64_t w0 = t64[0], w1 = t64[1], w2 = t64[2], w3 = t64[3];
        ChkNonNegPairF16(w0, 0ULL, bv, loc); ChkNonNegPairF16(w1, 256ULL, bv, loc);
        ChkNonNegPairF16(w2, 512ULL, bv, loc); ChkNonNegPairF16(w3, 768ULL, bv, loc);
    } else {
        #pragma unroll
        for (uint32_t q = 0u; q < (R_C >> 1); ++q) ChkNonNegPairF16(t64[q], uint64_t(q * 2u) << 7, bv, loc);
        if constexpr ((R_C & 1u) != 0u) {
            uint32_t wL = reinterpret_cast<__ubuf__ const uint32_t *>(t64)[R_C - 1u];
            uint32_t vL = wL & 0xFFFFu;
            if ((vL & 0x8000u) == 0u && vL > bv) { bv = vL; loc = (uint64_t(R_C - 1u) << 7) + (wL >> 16); }
        }
    }
}

template <uint32_t R_C>
__aicore__ __attribute__((always_inline)) inline uint32_t PopcountMask64(__ubuf__ const uint64_t *m64) {
    if constexpr (R_C == 4u) {
        uint64_t a0 = m64[0], a1 = m64[1], a2 = m64[2], a3 = m64[3];
        return static_cast<uint32_t>((bcnt1(a0) + bcnt1(a1)) + (bcnt1(a2) + bcnt1(a3)));
    } else if constexpr (R_C == 8u) {
        uint64_t a0 = m64[0], a1 = m64[1], a2 = m64[2], a3 = m64[3];
        int64_t s0 = (bcnt1(a0) + bcnt1(a1)) + (bcnt1(a2) + bcnt1(a3));
        uint64_t a4 = m64[4], a5 = m64[5], a6 = m64[6], a7 = m64[7];
        int64_t s1 = (bcnt1(a4) + bcnt1(a5)) + (bcnt1(a6) + bcnt1(a7));
        return static_cast<uint32_t>(s0 + s1);
    } else {
        int64_t c = 0;
        #pragma unroll
        for (uint32_t i = 0u; i < R_C; ++i) c += bcnt1(m64[i]);
        return static_cast<uint32_t>(c);
    }
}

template <uint32_t S2R>
__aicore__ __attribute__((always_inline)) inline void ReduceVcmaxF32(
        __ubuf__ const uint64_t *t64, int32_t &bvI, uint64_t &blk8) {
    if constexpr (S2R == 1u) {
        uint64_t mm = static_cast<uint64_t>(get_max_min_cnt());
        bvI = int32_t(uint32_t(mm)); blk8 = mm >> 32;
    } else if constexpr (S2R == 2u) {
        uint64_t p0 = t64[0], p1 = t64[1];
        int32_t v0 = int32_t(uint32_t(p0)), v1 = int32_t(uint32_t(p1));
        bvI = (v1 > v0) ? v1 : v0;
        blk8 = (v1 > v0) ? (64ULL + (p1 >> 32)) : (p0 >> 32);
    } else {
        uint64_t p0 = t64[0], p1 = t64[1], p2 = t64[2], p3 = t64[3];
        int32_t v0 = int32_t(uint32_t(p0)), v1 = int32_t(uint32_t(p1));
        int32_t v2 = int32_t(uint32_t(p2)), v3 = int32_t(uint32_t(p3));
        int32_t m01 = (v1 > v0) ? v1 : v0; uint64_t b01 = (v1 > v0) ? (64ULL + (p1 >> 32)) : (p0 >> 32);
        int32_t m23 = (v3 > v2) ? v3 : v2; uint64_t b23 = (v3 > v2) ? (192ULL + (p3 >> 32)) : (128ULL + (p2 >> 32));
        bvI = (m23 > m01) ? m23 : m01; blk8 = (m23 > m01) ? b23 : b01;
    }
}

__aicore__ __attribute__((always_inline)) inline void MaxPair64(
        uint32_t a, uint64_t ia, uint32_t b, uint64_t ib, uint32_t &mo, uint64_t &io) {
    mo = (b > a) ? b : a; io = (b > a) ? ib : ia;
}
template <uint32_t R>
__aicore__ __attribute__((always_inline)) inline void ReduceVcmaxF16(
        __ubuf__ const uint64_t *t64, uint32_t &bv, uint64_t &bi) {
    if constexpr (R == 4u) {
        uint64_t w0 = t64[0], w1 = t64[1];
        uint32_t m0, m1; uint64_t j0, j1;
        MaxPair64(uint32_t(w0 & 0xFFFFu), (w0 >> 16) & 0xFFFFULL, uint32_t((w0 >> 32) & 0xFFFFu), 128ULL + (w0 >> 48), m0, j0);
        MaxPair64(uint32_t(w1 & 0xFFFFu), 256ULL + ((w1 >> 16) & 0xFFFFULL), uint32_t((w1 >> 32) & 0xFFFFu), 384ULL + (w1 >> 48), m1, j1);
        MaxPair64(m0, j0, m1, j1, bv, bi);
    } else if constexpr (R == 8u) {
        uint64_t w0 = t64[0], w1 = t64[1], w2 = t64[2], w3 = t64[3];
        uint32_t m0, m1, m2, m3, m01, m23; uint64_t j0, j1, j2, j3, j01, j23;
        MaxPair64(uint32_t(w0 & 0xFFFFu), (w0 >> 16) & 0xFFFFULL, uint32_t((w0 >> 32) & 0xFFFFu), 128ULL + (w0 >> 48), m0, j0);
        MaxPair64(uint32_t(w1 & 0xFFFFu), 256ULL + ((w1 >> 16) & 0xFFFFULL), uint32_t((w1 >> 32) & 0xFFFFu), 384ULL + (w1 >> 48), m1, j1);
        MaxPair64(uint32_t(w2 & 0xFFFFu), 512ULL + ((w2 >> 16) & 0xFFFFULL), uint32_t((w2 >> 32) & 0xFFFFu), 640ULL + (w2 >> 48), m2, j2);
        MaxPair64(uint32_t(w3 & 0xFFFFu), 768ULL + ((w3 >> 16) & 0xFFFFULL), uint32_t((w3 >> 32) & 0xFFFFu), 896ULL + (w3 >> 48), m3, j3);
        MaxPair64(m0, j0, m1, j1, m01, j01); MaxPair64(m2, j2, m3, j3, m23, j23);
        MaxPair64(m01, j01, m23, j23, bv, bi);
    } else {
        uint64_t w0=t64[0], w1=t64[1], w2=t64[2], w3=t64[3];
        uint32_t m0,m1,m2,m3,m01,m23,m03; uint64_t j0,j1,j2,j3,j01,j23,j03;
        MaxPair64(uint32_t(w0&0xFFFFu),(w0>>16)&0xFFFFULL, uint32_t((w0>>32)&0xFFFFu),128ULL+(w0>>48), m0,j0);
        MaxPair64(uint32_t(w1&0xFFFFu),256ULL+((w1>>16)&0xFFFFULL), uint32_t((w1>>32)&0xFFFFu),384ULL+(w1>>48), m1,j1);
        MaxPair64(uint32_t(w2&0xFFFFu),512ULL+((w2>>16)&0xFFFFULL), uint32_t((w2>>32)&0xFFFFu),640ULL+(w2>>48), m2,j2);
        MaxPair64(uint32_t(w3&0xFFFFu),768ULL+((w3>>16)&0xFFFFULL), uint32_t((w3>>32)&0xFFFFu),896ULL+(w3>>48), m3,j3);
        MaxPair64(m0,j0,m1,j1,m01,j01); MaxPair64(m2,j2,m3,j3,m23,j23); MaxPair64(m01,j01,m23,j23,m03,j03);
        uint64_t w4=t64[4], w5=t64[5], w6=t64[6], w7=t64[7];
        uint32_t m4,m5,m6,m7,m45,m67,m47; uint64_t j4,j5,j6,j7,j45,j67,j47;
        MaxPair64(uint32_t(w4&0xFFFFu),1024ULL+((w4>>16)&0xFFFFULL), uint32_t((w4>>32)&0xFFFFu),1152ULL+(w4>>48), m4,j4);
        MaxPair64(uint32_t(w5&0xFFFFu),1280ULL+((w5>>16)&0xFFFFULL), uint32_t((w5>>32)&0xFFFFu),1408ULL+(w5>>48), m5,j5);
        MaxPair64(uint32_t(w6&0xFFFFu),1536ULL+((w6>>16)&0xFFFFULL), uint32_t((w6>>32)&0xFFFFu),1664ULL+(w6>>48), m6,j6);
        MaxPair64(uint32_t(w7&0xFFFFu),1792ULL+((w7>>16)&0xFFFFULL), uint32_t((w7>>32)&0xFFFFu),1920ULL+(w7>>48), m7,j7);
        MaxPair64(m4,j4,m5,j5,m45,j45); MaxPair64(m6,j6,m7,j7,m67,j67); MaxPair64(m45,j45,m67,j67,m47,j47);
        MaxPair64(m03,j03,m47,j47,bv,bi);
    }
}

template <uint32_t DST_MD, uint32_t OFF_F32, uint32_t OFF_B1, uint32_t OFF_TMP2, bool READ_BV>
__aicore__ __attribute__((always_inline)) inline void ArgmaxF16ViaF32_2048(
        uint32_t t, uint64_t &sel, uint32_t &bv, __ubuf__ int32_t *outI, __ubuf__ const uint64_t *t64) {
    set_vector_mask(0ULL, ~0ULL);
    vconv_f162f32(UBC<float, OFF_F32>(), UBC<half, DST_MD>(), 32, 1, 1, 8, 4);
    vcgmax(UBC<float, OFF_B1>(), UBC<float, OFF_F32>(), 32, 1, 1, 8);
    vcmax(UBC<float, OFF_TMP2>(), UBC<float, OFF_B1>(), 4, 1, 1, 8, Order_t::VALUE_INDEX);
    set_vector_mask(~0ULL, ~0ULL);
    SetFlag<HardEvent::V_S>(EVENT_ID0); outI[t] = int32_t(sel); WaitFlag<HardEvent::V_S>(EVENT_ID0);
    int32_t bvI = 0; uint64_t blk8 = 0ULL;
    ReduceVcmaxF32<4u>(t64, bvI, blk8);
    if (__builtin_expect(bvI <= 0, 0)) {
        if constexpr (READ_BV) bv = 0u;
        sel = 0ULL;
    } else {
        sel = Leaf8CMOV_Off(OFF_F32, blk8, uint32_t(bvI));
        if constexpr (READ_BV) bv = uint32_t(UBC<uint16_t, DST_MD>()[sel]);
    }
}


template <uint32_t R_C, uint32_t OFF_MD, uint32_t OFF_B1, uint32_t OFF_TMP2>
__aicore__ __attribute__((always_inline)) inline void ReduceStageMaxF32(int32_t &bv, uint64_t &loc, bool needLoc) {
    if constexpr (R_C < 8u) {
        vcmax(UBC<float, OFF_TMP2>(), UBC<float, OFF_MD>(), uint8_t(R_C), 1, 1, 8, Order_t::VALUE_INDEX);
        Fence<HardEvent::V_S>();
        auto *t64 = UBC<uint64_t, OFF_TMP2>();
        uint64_t p0 = t64[0]; bv = int32_t(uint32_t(p0)); loc = p0 >> 32;
        #pragma unroll
        for (uint32_t r = 1u; r < R_C; ++r) {
            uint64_t pr = t64[r]; int32_t vr = int32_t(uint32_t(pr));
            if (vr > bv) { bv = vr; loc = (uint64_t(r) << 6) + (pr >> 32); }
        }
    } else {
        constexpr uint32_t s2R = R_C / 8u;
        constexpr uint8_t vg8 = (R_C == 8u) ? 22u : ((R_C == 16u) ? 28u : static_cast<uint8_t>(R_C));
        vcgmax(UBC<float, OFF_B1>(), UBC<float, OFF_MD>(), vg8, 1, 1, 8);
        vcmax(UBC<float, OFF_TMP2>(), UBC<float, OFF_B1>(), uint8_t(s2R), 1, 1, 8, Order_t::VALUE_INDEX);
        Fence<HardEvent::V_S>();
        uint64_t blk8 = 0ULL;
        ReduceVcmaxF32<s2R>(UBC<uint64_t, OFF_TMP2>(), bv, blk8);
        if (needLoc && bv > 0) loc = Leaf8CMOV_Off(OFF_MD, blk8, uint32_t(bv));
    }
}
template <typename T, typename L, uint32_t R_C>
__aicore__ __attribute__((always_inline)) inline uint32_t ProbeMask(T th, uint32_t curN, bool resetMask) {
    constexpr uint32_t kPopLim = (sizeof(T) == 2) ? 6u : 8u;
    constexpr uint64_t kFullHi = (sizeof(T) == 2) ? ~0ULL : 0ULL;
    using UIdx = typename FpsCond<sizeof(T) == 2, uint16_t, uint32_t>::type;
    if constexpr (R_C > kPopLim) { if (resetMask) SetMaskNorm(); set_vector_mask(kFullHi, ~0ULL); }
    vcmpvs_ge(UBC<uint8_t, L::offMask>(), UBC<T, L::offMd>(), th, uint8_t(R_C), 1, 1, 8, 8);
    if constexpr (R_C <= kPopLim) {
        Fence<HardEvent::V_S>();
        return PopcountMask64<(sizeof(T) == 2) ? (R_C * 2u) : R_C>(UBC<uint64_t, L::offMask>());
    } else {
        PipeBarrier<PIPE_V>();
        SetMaskCount(); set_vector_mask(0ULL, uint64_t(curN));
        vreducev2(UBC<UIdx, L::offTmpIdx>(), UBC<UIdx, L::offIdxCur>(), UBC<UIdx, L::offMask>(), 1, 1, 0, 8, 0);
        Fence<HardEvent::V_S>();
        return static_cast<uint32_t>(get_rsvd_cnt());
    }
}
template <uint32_t OFF_DX, uint32_t OFF_DY, uint32_t OFF_DZ, uint32_t OFF_PX, uint32_t OFF_PY, uint32_t OFF_PZ, uint32_t OFF_MD>
__aicore__ __attribute__((always_inline)) inline void DistUpdateSingleF16(half cx, half cy, half cz, uint8_t r8, bool doMin = true) {
    vadds(UBC<half, OFF_DX>(), UBC<half, OFF_PX>(), cx, r8, 1, 1, 8, 8);
    vadds(UBC<half, OFF_DY>(), UBC<half, OFF_PY>(), cy, r8, 1, 1, 8, 8);
    vadds(UBC<half, OFF_DZ>(), UBC<half, OFF_PZ>(), cz, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
    vmul(UBC<half, OFF_DX>(), UBC<half, OFF_DX>(), UBC<half, OFF_DX>(), r8, 1, 1, 1, 8, 8, 8);
    vmul(UBC<half, OFF_DY>(), UBC<half, OFF_DY>(), UBC<half, OFF_DY>(), r8, 1, 1, 1, 8, 8, 8);
    vmul(UBC<half, OFF_DZ>(), UBC<half, OFF_DZ>(), UBC<half, OFF_DZ>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vadd(UBC<half, OFF_DX>(), UBC<half, OFF_DX>(), UBC<half, OFF_DY>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    if (doMin) {
        vadd(UBC<half, OFF_DX>(), UBC<half, OFF_DX>(), UBC<half, OFF_DZ>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vmin(UBC<half, OFF_MD>(), UBC<half, OFF_MD>(), UBC<half, OFF_DX>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    } else {
        vadd(UBC<half, OFF_MD>(), UBC<half, OFF_DX>(), UBC<half, OFF_DZ>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    }
}


template <typename T, typename L> struct ShrinkScr {
    static constexpr uint32_t S0 = L::offMatDx, S1 = S0 + 4096u, S2 = S0 + 8192u, S3 = S0 + 12288u, SM = L::offT2;
};
template <typename L> struct ShrinkScr<half, L> {
    static constexpr uint32_t S0 = L::offMatDx, S1 = L::offMatDy, S2 = L::offMatDz, S3 = 0u, SM = L::offMatDx + L::vecB;
};
template <typename T, typename UIdx, typename L>
__aicore__ __attribute__((always_inline)) inline uint32_t ProbeShrinkCount(T th, uint32_t rC, uint32_t curN) {
    constexpr uint64_t kFullHi = (sizeof(T) == 2) ? ~0ULL : 0ULL;
    set_vector_mask(kFullHi, ~0ULL);
    vcmpvs_ge(UBC<uint8_t, L::offMask>(), UBC<T, L::offMd>(), th, uint8_t(rC), 1, 1, 8, 8); PipeBarrier<PIPE_V>();
    SetMaskCount(); set_vector_mask(0ULL, uint64_t(curN));
    vreducev2(UBC<UIdx, L::offTmpIdx>(), UBC<UIdx, L::offIdxCur>(), UBC<UIdx, L::offMask>(), 1, 1, 0, 8, 0);
    Fence<HardEvent::V_S>();
    return static_cast<uint32_t>(get_rsvd_cnt());
}
template <typename T, typename L, uint32_t R_C = 0u>
static __aicore__ __attribute__((noinline)) uint32_t ShrinkCandidateSet(uint32_t rCDyn = 0u, uint32_t dstRDyn = 0u) {
    icache_preload(2);
    using UIdx = typename FpsCond<sizeof(T) == 2, uint16_t, uint32_t>::type;
    constexpr uint32_t kElem = (sizeof(T) == 2) ? 128u : 64u, kShift = (sizeof(T) == 2) ? 7u : 6u;
    constexpr uint64_t kFullHi = (sizeof(T) == 2) ? ~0ULL : 0ULL;
    const uint32_t rC = (R_C != 0u) ? R_C : rCDyn;
    const uint32_t halfR = (dstRDyn != 0u) ? dstRDyn : (rC >> 1), maxK = halfR * kElem;
    const uint32_t minK = (sizeof(T) == 2) ? ((halfR <= 2u) ? 72u : 120u) : ((halfR <= 4u) ? 64u : 110u);
    using Sc = ShrinkScr<T, L>;
    auto *meta = UBC<uint32_t, L::offMeta>();
    float r = *UBC<float, L::offMeta + 32u>();
    uint32_t curN = meta[1], tFloor = meta[4], curMaxB = meta[5];
    T tFloorT = static_cast<T>(0.0f); float curMax = 0.0f;
    if constexpr (sizeof(T) == 2) {
        if (curMaxB >= 0x7C00u || curMaxB == 0u) return 0u;
        if (tFloor > 0u) tFloorT = U16ToF16(uint16_t(tFloor));
        curMax = float(U16ToF16(uint16_t(curMaxB)));
    } else {
        if (tFloor > 0u) tFloorT = U32ToF32(tFloor);
        curMax = U32ToF32(curMaxB);
    }
    float tFloorF = float(tFloorT);
    const uint32_t packLo = (sizeof(T) == 2 && halfR != 5u) ? ((maxK * 7u) >> 3) : ((maxK * 15u) >> 4);
    float loR = 0.0f, hiR = 1.0f;
    uint32_t bestK = 0u, bestTb = 0u, maskDirty = 0u, inCountMode = 0u;
    T bestT = static_cast<T>(0.0f);
    #pragma clang loop unroll(disable)
    for (uint32_t it = 0u; it < 5u; ++it) {
        bool isFl = (tFloor > 0u && r <= 0.0f);
        T tTry = isFl ? tFloorT : static_cast<T>((tFloor > 0u) ? (tFloorF + (curMax - tFloorF) * r) : (curMax * r));
        uint32_t tbTry = 0u;
        if (isFl) tbTry = tFloor;
        else if constexpr (sizeof(T) == 2) tbTry = uint32_t(F16ToU16(tTry));
        else tbTry = F32ToU32(tTry);
        if (tbTry == 0u || tbTry >= curMaxB || (tFloor > 0u && tbTry < tFloor)) break;
        if (inCountMode != 0u) SetMaskNorm();
        uint32_t k = ProbeShrinkCount<T, UIdx, L>(tTry, rC, curN);
        inCountMode = 1u;
        if (k <= maxK) {
            if (isFl) {
                if (k >= 1u) { bestK = k; bestTb = tbTry; bestT = tTry; maskDirty = 0u; }
                break;
            }
            if (k >= minK && k > bestK) { bestK = k; bestTb = tbTry; bestT = tTry; maskDirty = 0u; }
            else { maskDirty = 1u; }
            if (bestK >= packLo) break;
            hiR = r;
            if (loR > 0.0f || tFloor > 0u) r = 0.5f * (loR + hiR);
            else r = hiR * ClampF(0.45f + 0.48f * float(int32_t(k)) / float(int32_t(maxK)), 0.46f, 0.88f);
            if (hiR - r < 0.004f) break;
        } else {
            maskDirty = 1u;
            loR = r;
            if (hiR < 1.0f) r = 0.5f * (loR + hiR);
            else r = loR + ClampF((float(int32_t(k)) / float(int32_t(maxK)) - 0.96f) * 0.13f, 0.015f, 0.20f);
            if (r >= 0.98f) break;
        }
    }
    if (bestK == 0u) { if (inCountMode != 0u) SetMaskNorm(); set_vector_mask(kFullHi, ~0ULL); return 0u; }
    if (maskDirty != 0u) { SetMaskNorm(); (void)ProbeShrinkCount<T, UIdx, L>(bestT, rC, curN); }
    uint32_t kNew = bestK, tb = bestTb;
    auto *mU = UBC<UIdx, L::offMask>();
    vreducev2(UBC<UIdx, Sc::S0>(), UBC<UIdx, L::offPx>(), mU, 1, 1, 0, 8, 1);
    vreducev2(UBC<UIdx, Sc::S1>(), UBC<UIdx, L::offPy>(), mU, 1, 1, 0, 8, 1);
    vreducev2(UBC<UIdx, Sc::S2>(), UBC<UIdx, L::offPz>(), mU, 1, 1, 0, 8, 1);
    if constexpr (sizeof(T) == 4) vreducev2(UBC<UIdx, Sc::S3>(), UBC<UIdx, L::offN2>(), mU, 1, 1, 0, 8, 1);
    vreducev2(UBC<UIdx, Sc::SM>(), UBC<UIdx, L::offMd>(), mU, 1, 1, 0, 8, 1);
    SetMaskNorm(); set_vector_mask(~0ULL, ~0ULL); PipeBarrier<PIPE_V>();
    const uint8_t hr8 = static_cast<uint8_t>(halfR);
    vor(UBC<uint16_t, L::offPx>(),     UBC<uint16_t, Sc::S0>(),      UBC<uint16_t, Sc::S0>(),      hr8, 1, 1, 1, 8, 8, 8);
    vor(UBC<uint16_t, L::offPy>(),     UBC<uint16_t, Sc::S1>(),      UBC<uint16_t, Sc::S1>(),      hr8, 1, 1, 1, 8, 8, 8);
    vor(UBC<uint16_t, L::offPz>(),     UBC<uint16_t, Sc::S2>(),      UBC<uint16_t, Sc::S2>(),      hr8, 1, 1, 1, 8, 8, 8);
    if constexpr (sizeof(T) == 4) vor(UBC<uint16_t, L::offN2>(), UBC<uint16_t, Sc::S3>(), UBC<uint16_t, Sc::S3>(), hr8, 1, 1, 1, 8, 8, 8);
    vor(UBC<uint16_t, L::offMd>(),     UBC<uint16_t, Sc::SM>(),      UBC<uint16_t, Sc::SM>(),      hr8, 1, 1, 1, 8, 8, 8);
    vor(UBC<uint16_t, L::offIdxCur>(), UBC<uint16_t, L::offTmpIdx>(), UBC<uint16_t, L::offTmpIdx>(), hr8, 1, 1, 1, 8, 8, 8);
    if constexpr (sizeof(T) == 4) set_vector_mask(0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();
    uint32_t rawR = (kNew + kElem - 1u) >> kShift, tail = kNew & (kElem - 1u);
    if (tail != 0u) {
        if constexpr (sizeof(T) == 2) PadTailMaskF16<L::offMd, L::offPx, L::offPy, L::offPz>(tail, (rawR - 1u) << 7);
        else { set_vector_mask(0ULL, ~((1ULL << tail) - 1ULL)); vector_dup(UBC<float, L::offMd>() + ((rawR - 1u) << 6), -1.0f, 1, 1, 1, 8, 0); set_vector_mask(0ULL, ~0ULL); }
    }
    if (halfR > rawR) vector_dup(UBC<T, L::offMd>() + (rawR << kShift), static_cast<T>(-1.0f), uint8_t(halfR - rawR), 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    meta[1] = kNew; meta[4] = tb;
    return 1u;
}
} // namespace fps_common

namespace fps_cold {
using namespace AscendC;
using namespace fps_common;

template <typename T>
inline __aicore__ __attribute__((noinline, cold)) void LoadPartial_Cold(
        __gm__ T *bPts, uint32_t N, uint32_t maxN,
        uint32_t offRaw, uint32_t offPat, uint32_t offPx, uint32_t offPy, uint32_t offPz) {
    constexpr uint32_t kShift = (sizeof(T) == 2) ? 7u : 6u;
    constexpr uint64_t kFullHi = (sizeof(T) == 2) ? ~0ULL : 0ULL;
    auto *ubRaw = reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(offRaw));
    auto *ubPat = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uintptr_t>(offPat));
    auto *ubPx  = reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(offPx));
    auto *ubPy  = reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(offPy));
    auto *ubPz  = reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(offPz));
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(ubRaw), reinterpret_cast<__gm__ void *>(bPts),
                    0, 1, (N * 3u * uint32_t(sizeof(T))) >> 5, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
    BuildPatDyn(ubPat, 4u);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DeinterleaveChunks<T>(ubPx, ubPy, ubPz, ubRaw, ubPat, N);
    set_vector_mask(kFullHi, ~0ULL);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
    T p0x = ubRaw[0], p0y = ubRaw[1], p0z = ubRaw[2];
    PipeBarrier<PIPE_V>();
    const uint8_t padR = static_cast<uint8_t>((maxN - N) >> kShift);
    vector_dup(ubPx + N, p0x, padR, 1, 1, 8, 0);
    vector_dup(ubPy + N, p0y, padR, 1, 1, 8, 0);
    vector_dup(ubPz + N, p0z, padR, 1, 1, 8, 0);
}



template <typename T>
__aicore__ __attribute__((always_inline)) inline void RedeinterleavePadDyn(
        __ubuf__ T *px, __ubuf__ T *py, __ubuf__ T *pz, __ubuf__ T *raw, __ubuf__ int32_t *pat, uint32_t nAct, uint32_t maxN) {
    constexpr uint32_t kShift = (sizeof(T) == 2) ? 7u : 6u;
    constexpr uint64_t kFullHi = (sizeof(T) == 2) ? ~0ULL : 0ULL;
    BuildPatDyn(pat, 4u); PipeBarrier<PIPE_V>();
    DeinterleaveChunks<T>(px, py, pz, raw, pat, nAct);
    set_vector_mask(kFullHi, ~0ULL); PipeBarrier<PIPE_V>();
    if (nAct < maxN) {
        T p0x = raw[0], p0y = raw[1], p0z = raw[2];
        const uint8_t padR = static_cast<uint8_t>((maxN - nAct) >> kShift);
        vector_dup(px + nAct, p0x, padR, 1, 1, 8, 0);
        vector_dup(py + nAct, p0y, padR, 1, 1, 8, 0);
        vector_dup(pz + nAct, p0z, padR, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
    }
}
__aicore__ __attribute__((always_inline)) inline void ReduceArgmaxF16Dyn(
        __ubuf__ const uint32_t *t32, uint32_t R, uint32_t &bv, uint64_t &sel) {
    bv = 0u; sel = 0ULL;
    for (uint32_t r = 0u; r < R; ++r) {
        uint32_t w = t32[r], v = w & 0xFFFFu;
        if ((v & 0x8000u) == 0u && v > bv) { bv = v; sel = (uint64_t(r) << 7) + uint64_t(w >> 16); }
    }
}
__aicore__ __attribute__((always_inline)) inline void Dist1F16Dyn(
        __ubuf__ half *dx, __ubuf__ half *dy, __ubuf__ half *dz,
        __ubuf__ half *px, __ubuf__ half *py, __ubuf__ half *pz, __ubuf__ half *md,
        half cx, half cy, half cz, uint8_t r8, bool doMin) {
    vadds(dx, px, cx, r8, 1, 1, 8, 8); vadds(dy, py, cy, r8, 1, 1, 8, 8); vadds(dz, pz, cz, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
    vmul(dx, dx, dx, r8, 1, 1, 1, 8, 8, 8); vmul(dy, dy, dy, r8, 1, 1, 1, 8, 8, 8); vmul(dz, dz, dz, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vadd(dx, dx, dy, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    if (doMin) { vadd(dx, dx, dz, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>(); vmin(md, md, dx, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>(); }
    else       { vadd(md, dx, dz, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>(); }
}

// Unified cold exact-recovery & floor-resume solvers (runtime UB offsets -> 1 ELF copy each instead of 17!)
inline __aicore__ __attribute__((noinline, cold)) void ExactRecoveryF32_Cold(
        uint32_t nAct, uint32_t K, uint32_t maxN, uint32_t doRedeint,
        uint32_t offMd, uint32_t offPx, uint32_t offPy, uint32_t offPz,
        uint32_t offT0, uint32_t offT1, uint32_t offT2, uint32_t offB1,
        uint32_t offTmp2, uint32_t offOut, uint32_t offRaw, uint32_t offPat) {
    const uint32_t R = maxN >> 6, s2R = R >> 3;
    const uint8_t r8 = static_cast<uint8_t>(R);
    auto *md   = UBDyn<float>(offMd);
    auto *px   = UBDyn<float>(offPx), *py = UBDyn<float>(offPy), *pz = UBDyn<float>(offPz);
    auto *t0   = UBDyn<float>(offT0), *t1 = UBDyn<float>(offT1), *t2 = UBDyn<float>(offT2);
    auto *b1   = UBDyn<float>(offB1), *tmp2 = UBDyn<float>(offTmp2);
    auto *t64  = UBDyn<uint64_t>(offTmp2);
    auto *outI = UBDyn<int32_t>(offOut);
    set_vector_mask(0ULL, ~0ULL);
    if (doRedeint != 0u) {
        RedeinterleavePadDyn<float>(px, py, pz, UBDyn<float>(offRaw), UBDyn<int32_t>(offPat), nAct, maxN);
    }
    vector_dup(md, 3.402823466e38f, r8, 1, 1, 8, 0); PipeBarrier<PIPE_V>();
    if (nAct < maxN) {
        vector_dup(md + nAct, -1.0f, static_cast<uint8_t>((maxN - nAct) >> 6), 1, 1, 8, 0); PipeBarrier<PIPE_V>();
    }
    Fence<HardEvent::V_S>();
    outI[0] = 0; uint64_t curSel = 0ULL;
    #pragma clang loop unroll(disable)
    for (uint32_t t = 0u; t + 1u < K; ++t) {
        float ncx = -px[curSel], ncy = -py[curSel], ncz = -pz[curSel];
        vadds(t0, px, ncx, r8, 1, 1, 8, 8);
        vadds(t1, py, ncy, r8, 1, 1, 8, 8);
        vadds(t2, pz, ncz, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        vmul(t0, t0, t0, r8, 1, 1, 1, 8, 8, 8);
        vmul(t1, t1, t1, r8, 1, 1, 1, 8, 8, 8);
        vmul(t2, t2, t2, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vadd(t0, t0, t1, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vadd(t0, t0, t2, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vmin(md, md, t0, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vcgmax(b1, md, r8, 1, 1, 8); PipeBarrier<PIPE_V>();
        vcmax(tmp2, b1, static_cast<uint8_t>(s2R), 1, 1, 8, Order_t::VALUE_INDEX);
        Fence<HardEvent::V_S>();
        int32_t bvI = 0; uint64_t blk8 = 0ULL;
        if (s2R == 1u)      ReduceVcmaxF32<1u>(t64, bvI, blk8);
        else if (s2R == 2u) ReduceVcmaxF32<2u>(t64, bvI, blk8);
        else                ReduceVcmaxF32<4u>(t64, bvI, blk8);
        curSel = (bvI <= 0) ? 0ULL : Leaf8CMOV_Off(offMd, blk8, uint32_t(bvI));
        outI[t + 1u] = int32_t(curSel);
    }
}

inline __aicore__ __attribute__((noinline, cold)) uint32_t ResumeAndFinishF32_Cold(
        uint32_t nAct, uint32_t K, uint32_t maxN, uint32_t tStart, uint32_t tDone, uint32_t epsBits, uint32_t doRebuild,
        uint32_t offMd, uint32_t offPx, uint32_t offPy, uint32_t offPz, uint32_t offN2,
        uint32_t offT0, uint32_t offT2, uint32_t offB1, uint32_t offTmp2, uint32_t offOut, uint32_t offRaw, uint32_t offPat) {
    if (__builtin_expect(tDone == 0u || tDone >= K, 0)) return 1u;
    const uint32_t R = maxN >> 6, s2R = R >> 3, stB = R * 256u;
    const uint8_t r8 = static_cast<uint8_t>(R);
    auto *md   = UBDyn<float>(offMd);
    auto *px   = UBDyn<float>(offPx), *py = UBDyn<float>(offPy), *pz = UBDyn<float>(offPz), *n2 = UBDyn<float>(offN2);
    auto *b0   = UBDyn<float>(offT0), *b1w = UBDyn<float>(offT0 + stB);
    auto *b2   = UBDyn<float>(offT2), *b3  = UBDyn<float>(offT2 + stB);
    auto *b1   = UBDyn<float>(offB1), *tmp2 = UBDyn<float>(offTmp2);
    auto *t64  = UBDyn<uint64_t>(offTmp2);
    auto *outI = UBDyn<int32_t>(offOut);
    set_vector_mask(0ULL, ~0ULL);
    if (doRebuild != 0u) {
        RedeinterleavePadDyn<float>(px, py, pz, UBDyn<float>(offRaw), UBDyn<int32_t>(offPat), nAct, maxN);
        vmul(b0, px, px, r8, 1, 1, 1, 8, 8, 8);
        vmul(b1w, py, py, r8, 1, 1, 1, 8, 8, 8);
        vmul(b2, pz, pz, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vadd(b0, b0, b1w, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vadd(n2, b0, b2, r8, 1, 1, 1, 8, 8, 8);
        Fence<HardEvent::V_S>();
        float p0x = px[0], p0y = py[0], p0z = pz[0], n20 = p0x * p0x + p0y * p0y + p0z * p0z;
        vadds(md, n2, n20, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        vaxpy(md, px, -2.0f * p0x, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        vaxpy(md, py, -2.0f * p0y, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        vaxpy(md, pz, -2.0f * p0z, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        if (nAct < maxN) {
            vector_dup(md + nAct, -1.0f, static_cast<uint8_t>((maxN - nAct) >> 6), 1, 1, 8, 0); PipeBarrier<PIPE_V>();
        }
    }
    // 4-way vectorized replay of outI[tStart .. tDone-1]
    uint32_t j = tStart;
    #pragma clang loop unroll(disable)
    for (; j + 4u <= tDone; j += 4u) {
        uint32_t i0 = uint32_t(outI[j]), i1 = uint32_t(outI[j+1]), i2 = uint32_t(outI[j+2]), i3 = uint32_t(outI[j+3]);
        float c0=n2[i0], c1=n2[i1], c2=n2[i2], c3=n2[i3];
        vadds(b0, n2, c0, r8, 1, 1, 8, 8); vadds(b1w, n2, c1, r8, 1, 1, 8, 8);
        vadds(b2, n2, c2, r8, 1, 1, 8, 8); vadds(b3,  n2, c3, r8, 1, 1, 8, 8);
        float x0=-2.0f*px[i0], x1=-2.0f*px[i1], x2=-2.0f*px[i2], x3=-2.0f*px[i3];
        vaxpy(b0, px, x0, r8, 1, 1, 8, 8); vaxpy(b1w, px, x1, r8, 1, 1, 8, 8);
        vaxpy(b2, px, x2, r8, 1, 1, 8, 8); vaxpy(b3,  px, x3, r8, 1, 1, 8, 8);
        float y0=-2.0f*py[i0], y1=-2.0f*py[i1], y2=-2.0f*py[i2], y3=-2.0f*py[i3];
        vaxpy(b0, py, y0, r8, 1, 1, 8, 8); vaxpy(b1w, py, y1, r8, 1, 1, 8, 8);
        vaxpy(b2, py, y2, r8, 1, 1, 8, 8); vaxpy(b3,  py, y3, r8, 1, 1, 8, 8);
        float z0=-2.0f*pz[i0], z1=-2.0f*pz[i1], z2=-2.0f*pz[i2], z3=-2.0f*pz[i3];
        vaxpy(b0, pz, z0, r8, 1, 1, 8, 8); vaxpy(b1w, pz, z1, r8, 1, 1, 8, 8);
        vaxpy(b2, pz, z2, r8, 1, 1, 8, 8); vaxpy(b3,  pz, z3, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        vmin(b0, b0, b2, r8, 1, 1, 1, 8, 8, 8); vmin(b1w, b1w, b3, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vmin(b0, b0, b1w, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vmin(md, md, b0, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    }
    for (; j < tDone; ++j) {
        uint32_t ij = uint32_t(outI[j]);
        float cj = n2[ij], xj = -2.0f * px[ij], yj = -2.0f * py[ij], zj = -2.0f * pz[ij];
        vadds(b0, n2, cj, r8, 1, 1, 8, 8); vmuls(b2, px, xj, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        vaxpy(b0, py, yj, r8, 1, 1, 8, 8); vaxpy(b2, pz, zj, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        vadd(b0, b0, b2, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vmin(md, md, b0, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    }
    vcgmax(b1, md, r8, 1, 1, 8); PipeBarrier<PIPE_V>();
    vcmax(tmp2, b1, static_cast<uint8_t>(s2R), 1, 1, 8, Order_t::VALUE_INDEX);
    Fence<HardEvent::V_S>();
    int32_t bvI = 0; uint64_t blk8 = 0ULL;
    if (s2R == 1u)      ReduceVcmaxF32<1u>(t64, bvI, blk8);
    else if (s2R == 2u) ReduceVcmaxF32<2u>(t64, bvI, blk8);
    else                ReduceVcmaxF32<4u>(t64, bvI, blk8);
    if (__builtin_expect(bvI <= 0 || uint32_t(bvI) <= epsBits, 0)) return 1u;
    uint64_t sel = Leaf8CMOV_Off(offMd, blk8, uint32_t(bvI));
    #pragma clang loop unroll(disable)
    for (uint32_t t = tDone; t + 1u < K; ++t) {
        outI[t] = int32_t(sel);
        float cn = n2[sel], xj = -2.0f * px[sel], yj = -2.0f * py[sel], zj = -2.0f * pz[sel];
        vadds(b0, n2, cn, r8, 1, 1, 8, 8); vmuls(b2, px, xj, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        vaxpy(b0, py, yj, r8, 1, 1, 8, 8); vaxpy(b2, pz, zj, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        vadd(b0, b0, b2, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vmin(md, md, b0, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vcgmax(b1, md, r8, 1, 1, 8); PipeBarrier<PIPE_V>();
        vcmax(tmp2, b1, static_cast<uint8_t>(s2R), 1, 1, 8, Order_t::VALUE_INDEX);
        Fence<HardEvent::V_S>();
        if (s2R == 1u)      ReduceVcmaxF32<1u>(t64, bvI, blk8);
        else if (s2R == 2u) ReduceVcmaxF32<2u>(t64, bvI, blk8);
        else                ReduceVcmaxF32<4u>(t64, bvI, blk8);
        if (__builtin_expect(bvI <= 0 || uint32_t(bvI) <= epsBits, 0)) return 1u;
        sel = Leaf8CMOV_Off(offMd, blk8, uint32_t(bvI));
    }
    outI[K - 1u] = int32_t(sel);
    return 0u;
}

inline __aicore__ __attribute__((noinline, cold)) void ExactRecoveryF16_Cold(
        uint32_t nAct, uint32_t K, uint32_t maxN,
        uint32_t offMd, uint32_t offPx, uint32_t offPy, uint32_t offPz,
        uint32_t offDx, uint32_t offDy, uint32_t offDz,
        uint32_t offTmp2, uint32_t offOut, uint32_t offRaw, uint32_t offPat) {
    const uint32_t R = maxN >> 7;
    const uint8_t r8 = static_cast<uint8_t>(R);
    auto *md = UBDyn<half>(offMd), *px = UBDyn<half>(offPx), *py = UBDyn<half>(offPy), *pz = UBDyn<half>(offPz);
    auto *dx = UBDyn<half>(offDx), *dy = UBDyn<half>(offDy), *dz = UBDyn<half>(offDz);
    auto *raw = UBDyn<half>(offRaw), *tmp2 = UBDyn<half>(offTmp2);
    auto *t32 = UBDyn<uint32_t>(offTmp2);
    auto *outI = UBDyn<int32_t>(offOut);
    set_vector_mask(~0ULL, ~0ULL);
    RedeinterleavePadDyn<half>(px, py, pz, raw, UBDyn<int32_t>(offPat), nAct, maxN);
    half neg1 = static_cast<half>(-1.0f);
    vmuls(px, px, neg1, r8, 1, 1, 8, 8);
    vmuls(py, py, neg1, r8, 1, 1, 8, 8);
    vmuls(pz, pz, neg1, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
    outI[0] = 0; uint64_t sel = 0ULL;
    #pragma clang loop unroll(disable)
    for (uint32_t t = 0u; t + 1u < K; ++t) {
        uint64_t o = sel * 3ULL;
        half cx = raw[o], cy = raw[o + 1ULL], cz = raw[o + 2ULL];
        vadds(dx, px, cx, r8, 1, 1, 8, 8); vadds(dy, py, cy, r8, 1, 1, 8, 8); vadds(dz, pz, cz, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        vmul(dx, dx, dx, r8, 1, 1, 1, 8, 8, 8); vmul(dy, dy, dy, r8, 1, 1, 1, 8, 8, 8); vmul(dz, dz, dz, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vadd(dx, dx, dy, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        if (t == 0u) {
            vadd(md, dx, dz, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
            if (nAct < maxN) { vector_dup(md + nAct, static_cast<half>(0.0f), static_cast<uint8_t>((maxN - nAct) >> 7), 1, 1, 8, 0); PipeBarrier<PIPE_V>(); }
        } else {
            vadd(dx, dx, dz, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
            vmin(md, md, dx, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        }
        vcmax(tmp2, md, r8, 1, 1, 8, Order_t::VALUE_INDEX);
        Fence<HardEvent::V_S>();
        uint32_t bv = 0u; uint64_t bi = 0ULL; ReduceArgmaxF16Dyn(t32, R, bv, bi);
        sel = (bv == 0u) ? 0ULL : bi;
        outI[t + 1u] = int32_t(sel);
    }
}

inline __aicore__ __attribute__((noinline, cold)) uint32_t ResumeAndFinishF16_Cold(
        uint32_t nAct, uint32_t K, uint32_t maxN, uint32_t tStart, uint32_t tDone, uint32_t doRebuild,
        uint32_t offMd, uint32_t offPx, uint32_t offPy, uint32_t offPz,
        uint32_t offMatDx, uint32_t offMatDy, uint32_t offMatDz,
        uint32_t offTmp2, uint32_t offOut, uint32_t offRaw, uint32_t offPat) {
    if (__builtin_expect(tDone == 0u || tDone >= K, 0)) return 1u;
    const uint32_t R = maxN >> 7, stB = R * 256u;
    const uint8_t r8 = static_cast<uint8_t>(R);
    auto *md = UBDyn<half>(offMd), *px = UBDyn<half>(offPx), *py = UBDyn<half>(offPy), *pz = UBDyn<half>(offPz);
    auto *x0 = UBDyn<half>(offMatDx), *x1 = UBDyn<half>(offMatDx + stB), *x2 = UBDyn<half>(offMatDx + 2u*stB), *x3 = UBDyn<half>(offMatDx + 3u*stB);
    auto *y0 = UBDyn<half>(offMatDy), *y1 = UBDyn<half>(offMatDy + stB), *y2 = UBDyn<half>(offMatDy + 2u*stB), *y3 = UBDyn<half>(offMatDy + 3u*stB);
    auto *z0 = UBDyn<half>(offMatDz), *z1 = UBDyn<half>(offMatDz + stB), *z2 = UBDyn<half>(offMatDz + 2u*stB), *z3 = UBDyn<half>(offMatDz + 3u*stB);
    auto *raw = UBDyn<half>(offRaw), *tmp2 = UBDyn<half>(offTmp2);
    auto *t32 = UBDyn<uint32_t>(offTmp2);
    auto *outI = UBDyn<int32_t>(offOut);
    set_vector_mask(~0ULL, ~0ULL);
    if (doRebuild != 0u) {
        RedeinterleavePadDyn<half>(px, py, pz, raw, UBDyn<int32_t>(offPat), nAct, maxN);
        half neg1 = static_cast<half>(-1.0f);
        vmuls(px, px, neg1, r8, 1, 1, 8, 8);
        vmuls(py, py, neg1, r8, 1, 1, 8, 8);
        vmuls(pz, pz, neg1, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        half c0x = raw[0], c0y = raw[1], c0z = raw[2];
        vadds(x0, px, c0x, r8, 1, 1, 8, 8); vadds(y0, py, c0y, r8, 1, 1, 8, 8); vadds(z0, pz, c0z, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        vmul(x0, x0, x0, r8, 1, 1, 1, 8, 8, 8); vmul(y0, y0, y0, r8, 1, 1, 1, 8, 8, 8); vmul(z0, z0, z0, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vadd(x0, x0, y0, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vadd(md, x0, z0, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        if (nAct < maxN) { vector_dup(md + nAct, static_cast<half>(0.0f), static_cast<uint8_t>((maxN - nAct) >> 7), 1, 1, 8, 0); PipeBarrier<PIPE_V>(); }
    }
    uint32_t j = tStart;
    #pragma clang loop unroll(disable)
    for (; j + 4u <= tDone; j += 4u) {
        uint64_t o0 = uint64_t(uint32_t(outI[j]))*3ULL, o1 = uint64_t(uint32_t(outI[j+1]))*3ULL;
        uint64_t o2 = uint64_t(uint32_t(outI[j+2]))*3ULL, o3 = uint64_t(uint32_t(outI[j+3]))*3ULL;
        half ax0=raw[o0], ax1=raw[o1], ax2=raw[o2], ax3=raw[o3];
        vadds(x0, px, ax0, r8, 1, 1, 8, 8); vadds(x1, px, ax1, r8, 1, 1, 8, 8);
        vadds(x2, px, ax2, r8, 1, 1, 8, 8); vadds(x3, px, ax3, r8, 1, 1, 8, 8);
        half ay0=raw[o0+1], ay1=raw[o1+1], ay2=raw[o2+1], ay3=raw[o3+1];
        vadds(y0, py, ay0, r8, 1, 1, 8, 8); vadds(y1, py, ay1, r8, 1, 1, 8, 8);
        vadds(y2, py, ay2, r8, 1, 1, 8, 8); vadds(y3, py, ay3, r8, 1, 1, 8, 8);
        half az0=raw[o0+2], az1=raw[o1+2], az2=raw[o2+2], az3=raw[o3+2];
        vadds(z0, pz, az0, r8, 1, 1, 8, 8); vadds(z1, pz, az1, r8, 1, 1, 8, 8);
        vadds(z2, pz, az2, r8, 1, 1, 8, 8); vadds(z3, pz, az3, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        vmul(x0,x0,x0,r8,1,1,1,8,8,8); vmul(x1,x1,x1,r8,1,1,1,8,8,8); vmul(x2,x2,x2,r8,1,1,1,8,8,8); vmul(x3,x3,x3,r8,1,1,1,8,8,8);
        vmul(y0,y0,y0,r8,1,1,1,8,8,8); vmul(y1,y1,y1,r8,1,1,1,8,8,8); vmul(y2,y2,y2,r8,1,1,1,8,8,8); vmul(y3,y3,y3,r8,1,1,1,8,8,8);
        vmul(z0,z0,z0,r8,1,1,1,8,8,8); vmul(z1,z1,z1,r8,1,1,1,8,8,8); vmul(z2,z2,z2,r8,1,1,1,8,8,8); vmul(z3,z3,z3,r8,1,1,1,8,8,8); PipeBarrier<PIPE_V>();
        vadd(x0,x0,y0,r8,1,1,1,8,8,8); vadd(x1,x1,y1,r8,1,1,1,8,8,8); vadd(x2,x2,y2,r8,1,1,1,8,8,8); vadd(x3,x3,y3,r8,1,1,1,8,8,8); PipeBarrier<PIPE_V>();
        vadd(x0,x0,z0,r8,1,1,1,8,8,8); vadd(x1,x1,z1,r8,1,1,1,8,8,8); vadd(x2,x2,z2,r8,1,1,1,8,8,8); vadd(x3,x3,z3,r8,1,1,1,8,8,8); PipeBarrier<PIPE_V>();
        vmin(x0,x0,x2,r8,1,1,1,8,8,8); vmin(x1,x1,x3,r8,1,1,1,8,8,8); PipeBarrier<PIPE_V>();
        vmin(x0,x0,x1,r8,1,1,1,8,8,8); PipeBarrier<PIPE_V>();
        vmin(md,md,x0,r8,1,1,1,8,8,8); PipeBarrier<PIPE_V>();
    }
    for (; j < tDone; ++j) {
        uint64_t oj = uint64_t(uint32_t(outI[j])) * 3ULL;
        half cx = raw[oj], cy = raw[oj+1], cz = raw[oj+2];
        Dist1F16Dyn(x0, y0, z0, px, py, pz, md, cx, cy, cz, r8, true);
    }
    vcmax(tmp2, md, r8, 1, 1, 8, Order_t::VALUE_INDEX);
    Fence<HardEvent::V_S>();
    uint32_t bv = 0u; uint64_t sel = 0ULL; ReduceArgmaxF16Dyn(t32, R, bv, sel);
    if (bv == 0u || bv >= 0x7C00u) return 1u;
    #pragma clang loop unroll(disable)
    for (uint32_t t = tDone; t + 1u < K; ++t) {
        outI[t] = int32_t(sel);
        uint64_t o = sel * 3ULL;
        half cx = raw[o], cy = raw[o + 1ULL], cz = raw[o + 2ULL];
        Dist1F16Dyn(x0, y0, z0, px, py, pz, md, cx, cy, cz, r8, true);
        vcmax(tmp2, md, r8, 1, 1, 8, Order_t::VALUE_INDEX);
        Fence<HardEvent::V_S>();
        ReduceArgmaxF16Dyn(t32, R, bv, sel);
        if (bv == 0u || bv >= 0x7C00u) return 1u;
    }
    outI[K - 1u] = int32_t(sel);
    return 0u;
}

} // namespace fps_cold

namespace fps_prol {
using namespace AscendC;
using namespace fps_common;
template <typename L, uint32_t N, bool DO_INIT_ID, uint32_t R_PAD, uint32_t OFF_MD, uint32_t OFF_MDB>
__aicore__ __attribute__((always_inline)) inline void PadTailF32() {
    set_vector_mask(0ULL, ~0ULL);
    if constexpr (R_PAD > L::R) {
        vector_dup(UBC<float, L::offN2>() + N, 0.0f, static_cast<uint8_t>(R_PAD - L::R), 1, 1, 8, 0);
        vector_dup(UBC<float, OFF_MD>() + N, -1.0f, static_cast<uint8_t>(DO_INIT_ID ? 16u : (R_PAD - L::R)), 1, 1, 8, 0);
        if constexpr (DO_INIT_ID && N == 512u) vector_dup(UBC<float, OFF_MDB>() + 512u, -1.0f, 16, 1, 1, 8, 0);
    }
}
template <typename L, uint32_t OFF_MD, uint32_t OFF_T0, uint32_t OFF_T1, uint32_t OFF_T2>
__aicore__ __attribute__((always_inline)) inline void ComputeN2HalfF32(uint32_t eOff, uint8_t mR, uint8_t aR) {
    vmul(UBC<float, OFF_T0>(), UBC<float, L::offPx>() + eOff, UBC<float, L::offPx>() + eOff, mR, 1, 1, 1, 8, 8, 8);
    vmul(UBC<float, OFF_MD>(), UBC<float, L::offPy>() + eOff, UBC<float, L::offPy>() + eOff, mR, 1, 1, 1, 8, 8, 8);
    vmul(UBC<float, OFF_T2>(), UBC<float, L::offPz>() + eOff, UBC<float, L::offPz>() + eOff, mR, 1, 1, 1, 8, 8, 8);
    vadd(UBC<float, OFF_T1>(), UBC<float, OFF_T0>(), UBC<float, OFF_MD>(), aR, 1, 1, 1, 8, 8, 8);
    vadd(UBC<float, L::offN2>() + eOff, UBC<float, OFF_T1>(), UBC<float, OFF_T2>(), aR, 1, 1, 1, 8, 8, 8);
}
template <typename L, uint32_t N, uint32_t INIT_ID_OFF, uint32_t R_PAD, uint32_t OFF_MD, uint32_t OFF_MDB,
          uint32_t OFF_T0, uint32_t OFF_T1, uint32_t OFF_T2, uint32_t OFF_T3, uint32_t META_IDX_SLOT, bool B0_LIKELY>
__aicore__ __attribute__((always_inline)) inline __gm__ int32_t *LoadDeinterleaveN2F32(
        GM_ADDR points, GM_ADDR idx, GM_ADDR tiling, uint32_t &nAct, uint32_t &K, float &p0x, float &p0y, float &p0z, float &n2_0) {
    constexpr bool DO_INIT_ID = (INIT_ID_OFF != 0u);
    const uint64_t b = uint64_t(GetBlockIdx());
    {
        constexpr uint32_t EARLY_P = (N == 2048u) ? 512u : ((N == 1024u) ? 512u : 128u);
        if (__builtin_expect(b == 0ULL, B0_LIKELY ? 1 : 0)) {
            copy_gm_to_ubuf(UBC<void, L::offRaw>(), reinterpret_cast<__gm__ void *>(points), 0, 1, (EARLY_P * 12u) >> 5, 0, 0);
        }
        const uint64_t nk = *reinterpret_cast<__gm__ const uint64_t *>(tiling);
        nAct = static_cast<uint32_t>(nk); K = static_cast<uint32_t>(nk >> 32);
    }
    __gm__ float *bPts = reinterpret_cast<__gm__ float *>(points) + b * (uint64_t(nAct) * 3ULL);
    __gm__ int32_t *bIdx = reinterpret_cast<__gm__ int32_t *>(idx) + b * uint64_t(K);
    if constexpr (META_IDX_SLOT != 0xFFFFFFFFu) UBC<uint64_t, L::offMeta>()[META_IDX_SLOT] = reinterpret_cast<uintptr_t>(bIdx);

    if (__builtin_expect(nAct == N, 1)) {
        if constexpr (N == 2048u) {
            if (__builtin_expect(b != 0ULL, B0_LIKELY ? 0 : 1)) {
                copy_gm_to_ubuf(UBC<void, L::offRaw>(), reinterpret_cast<__gm__ void *>(bPts), 0, 1, 192, 0, 0);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0); SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            copy_gm_to_ubuf(UBC<void, L::offRaw + 6144u>(),  reinterpret_cast<__gm__ void *>(bPts + 1536u), 0, 1, 192, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            copy_gm_to_ubuf(UBC<void, L::offRaw + 12288u>(), reinterpret_cast<__gm__ void *>(bPts + 3072u), 0, 1, 384, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            BuildPatF32<L::offPat, 5u>();
            if constexpr (DO_INIT_ID) InitIdentityU32Fast<INIT_ID_OFF, N>();
            PadTailF32<L, N, DO_INIT_ID, R_PAD, OFF_MD, OFF_MDB>();
            if constexpr (!DO_INIT_ID || (R_PAD > L::R)) PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetMaskCount(); set_vector_mask(0ULL, 1536ULL);
            DeinterleaveXYZ<float, L::offPx, L::offPy, L::offPz, L::offRaw, L::offPat>(0u, 0u);
            SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
            ComputeN2HalfF32<L, OFF_MD, OFF_T0, OFF_T1, OFF_T2>(0u, 8u, 15u);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            SetMaskCount(); set_vector_mask(0ULL, 1536ULL);
            DeinterleaveXYZ<float, L::offPx, L::offPy, L::offPz, L::offRaw, L::offPat>(512u, 6144u);
            SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
            ComputeN2HalfF32<L, OFF_MD, OFF_T0, OFF_T1, OFF_T2>(512u, 8u, 15u);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            SetMaskCount(); set_vector_mask(0ULL, 3072ULL);
            DeinterleaveXYZ<float, L::offPx, L::offPy, L::offPz, L::offRaw, L::offPat>(1024u, 12288u);
            SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
            ComputeN2HalfF32<L, OFF_MD, OFF_T0, OFF_T1, OFF_T2>(1024u, 16u, 16u);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        } else {
            if constexpr (N == 512u) {
                if (__builtin_expect(b == 0ULL, B0_LIKELY ? 1 : 0)) {
                    copy_gm_to_ubuf(UBC<void, L::offRaw + 1536u>(), reinterpret_cast<__gm__ void *>(bPts + 384u), 0, 1, 48, 0, 0);
                } else {
                    copy_gm_to_ubuf(UBC<void, L::offRaw>(), reinterpret_cast<__gm__ void *>(bPts), 0, 1, 96, 0, 0);
                }
            } else {
                if (__builtin_expect(b != 0ULL, B0_LIKELY ? 0 : 1)) {
                    copy_gm_to_ubuf(UBC<void, L::offRaw>(), reinterpret_cast<__gm__ void *>(bPts), 0, 1, (N * 6u) >> 5, 0, 0);
                }
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0); SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            copy_gm_to_ubuf(UBC<void, L::offRaw + (N * 6u)>(), reinterpret_cast<__gm__ void *>(bPts + ((N * 3u) >> 1)), 0, 1, (N * 6u) >> 5, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            BuildPatF32<L::offPat, (DO_INIT_ID && N == 512u) ? 2u : 3u>();
            if constexpr (DO_INIT_ID) InitIdentityU32Fast<INIT_ID_OFF, N>();
            PadTailF32<L, N, DO_INIT_ID, R_PAD, OFF_MD, OFF_MDB>();
            if constexpr (!DO_INIT_ID || (R_PAD > L::R)) PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetMaskCount(); set_vector_mask(0ULL, uint64_t((N * 3u) >> 1));
            DeinterleaveXYZ<float, L::offPx, L::offPy, L::offPz, L::offRaw, L::offPat>(0u, 0u);
            if constexpr (N == 1024u) {
                SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
                ComputeN2HalfF32<L, OFF_MD, OFF_T0, OFF_T1, OFF_T2>(0u, 8u, 15u);
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            if constexpr (N == 1024u) { SetMaskCount(); set_vector_mask(0ULL, uint64_t((N * 3u) >> 1)); }
            DeinterleaveXYZ<float, L::offPx, L::offPy, L::offPz, L::offRaw, L::offPat>(N >> 1, N * 6u);
            SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
            if constexpr (N == 1024u) {
                vmul(UBC<float, OFF_T0>(), UBC<float, L::offPx>() + 512u, UBC<float, L::offPx>() + 512u, 8, 1, 1, 1, 8, 8, 8);
                vmul(UBC<float, OFF_MD>(), UBC<float, L::offPy>() + 512u, UBC<float, L::offPy>() + 512u, 8, 1, 1, 1, 8, 8, 8);
                vmul(UBC<float, OFF_T2>(), UBC<float, L::offPz>() + 512u, UBC<float, L::offPz>() + 512u, 8, 1, 1, 1, 8, 8, 8);
                vadd(UBC<float, OFF_T1>(), UBC<float, OFF_T0>(), UBC<float, OFF_MD>(), 15, 1, 1, 1, 8, 8, 8);
                vadd(UBC<float, L::offN2>() + 512u, UBC<float, OFF_T1>(), UBC<float, OFF_T2>(), 8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
            } else {
                ComputeN2HalfF32<L, OFF_MD, OFF_T0, OFF_T1, OFF_T2>(0u, uint8_t(L::R), 16u);
            }
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
    } else {
        fps_cold::LoadPartial_Cold<float>(bPts, nAct, N, L::offRaw, L::offPat, L::offPx, L::offPy, L::offPz);
        if constexpr (DO_INIT_ID) InitIdentityU32Fast<INIT_ID_OFF, N>();
        PadTailF32<L, N, DO_INIT_ID, R_PAD, OFF_MD, OFF_MDB>();
        PipeBarrier<PIPE_V>(); set_vector_mask(0ULL, ~0ULL);
        if constexpr (N == 2048u) ComputeN2HalfF32<L, OFF_MD, OFF_T0, OFF_T1, OFF_T3>(0u, uint8_t(L::R), uint8_t(R_PAD));
        else                      ComputeN2HalfF32<L, OFF_MD, OFF_T0, OFF_T1, OFF_T2>(0u, uint8_t(L::R), 16u);
    }
    auto *r0 = UBC<float, L::offRaw>(); p0x = r0[0]; p0y = r0[1]; p0z = r0[2];
    n2_0 = p0x * p0x + p0y * p0y + p0z * p0z;
    return bIdx;
}

template <typename L, uint32_t N, bool PAD512>
__aicore__ __attribute__((always_inline)) inline void Pad512F16() {
    if constexpr (PAD512 && N == 512u) {
        vector_dup(UBC<half, L::offPx>() + 512u, static_cast<half>(0.0f), 4, 1, 1, 8, 0);
        vector_dup(UBC<half, L::offPy>() + 512u, static_cast<half>(0.0f), 4, 1, 1, 8, 0);
        vector_dup(UBC<half, L::offPz>() + 512u, static_cast<half>(0.0f), 5, 1, 1, 8, 0);
    }
}
template <typename L, uint32_t N, uint32_t EARLY_PTS, uint32_t INIT_ID_OFF, bool PAD512, bool B0_LIKELY, uint32_t META_IDX_SLOT>
__aicore__ __attribute__((always_inline)) inline __gm__ int32_t *LoadAndNegateF16(
        GM_ADDR points, GM_ADDR idx, GM_ADDR tiling, uint32_t &nAct, uint32_t &K) {
    constexpr uint8_t r8 = static_cast<uint8_t>(N / 128u);
    constexpr uint8_t hr8 = static_cast<uint8_t>(N / 256u);
    constexpr uint32_t halfN = N >> 1;
    const uint64_t b = uint64_t(GetBlockIdx());
    if (__builtin_expect(b == 0ULL, B0_LIKELY ? 1 : 0)) {
        copy_gm_to_ubuf(UBC<void, L::offRaw>(), reinterpret_cast<__gm__ void *>(points), 0, 1, (EARLY_PTS * 6u) >> 5, 0, 0);
    }
    const uint64_t nk = *reinterpret_cast<__gm__ const uint64_t *>(tiling);
    nAct = static_cast<uint32_t>(nk); K = static_cast<uint32_t>(nk >> 32);
    __gm__ half *bPts = reinterpret_cast<__gm__ half *>(points) + b * (uint64_t(nAct) * 3ULL);
    __gm__ int32_t *bIdx = reinterpret_cast<__gm__ int32_t *>(idx) + b * uint64_t(K);
    if constexpr (META_IDX_SLOT != 0xFFFFFFFFu) UBC<uint64_t, L::offMeta>()[META_IDX_SLOT] = reinterpret_cast<uintptr_t>(bIdx);
    half neg1 = static_cast<half>(-1.0f);
    if (__builtin_expect(nAct == N, 1)) {
        if constexpr (N == 2048u) {
            if (__builtin_expect(b != 0ULL, B0_LIKELY ? 0 : 1)) {
                copy_gm_to_ubuf(UBC<void, L::offRaw>(), reinterpret_cast<__gm__ void *>(bPts), 0, 1, 96, 0, 0);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0); SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            copy_gm_to_ubuf(UBC<void, L::offRaw + 3072u>(), reinterpret_cast<__gm__ void *>(bPts + 1536u), 0, 1, 96, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            copy_gm_to_ubuf(UBC<void, L::offRaw + 6144u>(), reinterpret_cast<__gm__ void *>(bPts + 3072u), 0, 1, 192, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            BuildPatF16Half<L::offPat, 1024u>();
            if constexpr (INIT_ID_OFF != 0u) InitIdentityU16Fast<INIT_ID_OFF, N>();
            set_vector_mask(~0ULL, ~0ULL);
            if constexpr (INIT_ID_OFF == 0u) PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetMaskCount(); set_vector_mask(0ULL, 1536ULL);
            DeinterleaveXYZ<half, L::offPx, L::offPy, L::offPz, L::offRaw, L::offPat>(0u, 0u);
            SetMaskNorm(); set_vector_mask(~0ULL, ~0ULL); PipeBarrier<PIPE_V>();
            vmuls(UBC<half, L::offPx>(), UBC<half, L::offPx>(), neg1, 4, 1, 1, 8, 8);
            vmuls(UBC<half, L::offPy>(), UBC<half, L::offPy>(), neg1, 4, 1, 1, 8, 8);
            vmuls(UBC<half, L::offPz>(), UBC<half, L::offPz>(), neg1, 4, 1, 1, 8, 8);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            SetMaskCount(); set_vector_mask(0ULL, 1536ULL);
            DeinterleaveXYZ<half, L::offPx, L::offPy, L::offPz, L::offRaw, L::offPat>(512u, 3072u);
            SetMaskNorm(); set_vector_mask(~0ULL, ~0ULL); PipeBarrier<PIPE_V>();
            vmuls(UBC<half, L::offPx>() + 512u, UBC<half, L::offPx>() + 512u, neg1, 4, 1, 1, 8, 8);
            vmuls(UBC<half, L::offPy>() + 512u, UBC<half, L::offPy>() + 512u, neg1, 4, 1, 1, 8, 8);
            vmuls(UBC<half, L::offPz>() + 512u, UBC<half, L::offPz>() + 512u, neg1, 4, 1, 1, 8, 8);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            SetMaskCount(); set_vector_mask(0ULL, 3072ULL);
            DeinterleaveXYZ<half, L::offPx, L::offPy, L::offPz, L::offRaw, L::offPat>(1024u, 6144u);
            SetMaskNorm(); set_vector_mask(~0ULL, ~0ULL);
            vmuls(UBC<half, L::offPx>() + 1024u, UBC<half, L::offPx>() + 1024u, neg1, 8, 1, 1, 8, 8);
            vmuls(UBC<half, L::offPy>() + 1024u, UBC<half, L::offPy>() + 1024u, neg1, 8, 1, 1, 8, 8);
            vmuls(UBC<half, L::offPz>() + 1024u, UBC<half, L::offPz>() + 1024u, neg1, 8, 1, 1, 8, 8);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        } else {
            if (__builtin_expect(b == 0ULL, B0_LIKELY ? 1 : 0)) {
                if constexpr (EARLY_PTS < halfN) {
                    copy_gm_to_ubuf(UBC<void, L::offRaw + EARLY_PTS * 6u>(), reinterpret_cast<__gm__ void *>(bPts + EARLY_PTS * 3u),
                                    0, 1, ((halfN - EARLY_PTS) * 6u) >> 5, 0, 0);
                }
            } else {
                copy_gm_to_ubuf(UBC<void, L::offRaw>(), reinterpret_cast<__gm__ void *>(bPts), 0, 1, (halfN * 6u) >> 5, 0, 0);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0); SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            copy_gm_to_ubuf(UBC<void, L::offRaw + halfN * 6u>(), reinterpret_cast<__gm__ void *>(bPts + halfN * 3u), 0, 1, (halfN * 6u) >> 5, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            BuildPatF16Half<L::offPat, halfN>();
            if constexpr (INIT_ID_OFF != 0u) InitIdentityU16Fast<INIT_ID_OFF, N>();
            set_vector_mask(~0ULL, ~0ULL);
            Pad512F16<L, N, PAD512>();
            if constexpr (INIT_ID_OFF == 0u || (PAD512 && N == 512u)) PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetMaskCount(); set_vector_mask(0ULL, uint64_t(halfN * 3u));
            DeinterleaveXYZ<half, L::offPx, L::offPy, L::offPz, L::offRaw, L::offPat>(0u, 0u);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            DeinterleaveXYZ<half, L::offPx, L::offPy, L::offPz, L::offRaw, L::offPat>(halfN, halfN * 6u);
            SetMaskNorm(); set_vector_mask(~0ULL, ~0ULL);
            if constexpr (N == 512u) PipeBarrier<PIPE_V>();
            vmuls(UBC<half, L::offPx>(), UBC<half, L::offPx>(), neg1, r8, 1, 1, 8, 8);
            vmuls(UBC<half, L::offPy>(), UBC<half, L::offPy>(), neg1, r8, 1, 1, 8, 8);
            vmuls(UBC<half, L::offPz>(), UBC<half, L::offPz>(), neg1, r8, 1, 1, 8, 8);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
    } else {
        fps_cold::LoadPartial_Cold<half>(bPts, nAct, N, L::offRaw, L::offPat, L::offPx, L::offPy, L::offPz);
        PipeBarrier<PIPE_V>();
        if constexpr (INIT_ID_OFF != 0u) InitIdentityU16Fast<INIT_ID_OFF, N>();
        Pad512F16<L, N, PAD512>();
        vmuls(UBC<half, L::offPx>(), UBC<half, L::offPx>(), neg1, r8, 1, 1, 8, 8);
        vmuls(UBC<half, L::offPy>(), UBC<half, L::offPy>(), neg1, r8, 1, 1, 8, 8);
        vmuls(UBC<half, L::offPz>(), UBC<half, L::offPz>(), neg1, r8, 1, 1, 8, 8);
    }
    return bIdx;
}

template <uint32_t N, uint32_t OFF_PX, uint32_t OFF_PY, uint32_t OFF_PZ,
          uint32_t OFF_DX, uint32_t OFF_DY, uint32_t OFF_DZ, uint32_t OFF_SUM,
          uint32_t OFF_MD, uint32_t OFF_TMP2, uint32_t OFF_OUT, uint32_t OFF_RAW>
__aicore__ __attribute__((always_inline)) inline void Step0DistF16(uint32_t nAct, uint32_t &bv, uint64_t &sel) {
    constexpr uint32_t R = N / 128u;
    constexpr uint8_t r8 = static_cast<uint8_t>(R);
    constexpr uint8_t vxy = (N == 512u) ? 4u : r8, vz = (N == 512u) ? 9u : r8;
    constexpr uint8_t mxy = (N == 512u) ? 4u : r8, mz = (N == 512u) ? 13u : r8;
    auto *raw = UBC<half, OFF_RAW>();
    half c0x = raw[0], c0y = raw[1], c0z = raw[2];
    if constexpr (N == 512u) PipeBarrier<PIPE_V>();
    vadds(UBC<half, OFF_DX>(), UBC<half, OFF_PX>(), c0x, vxy, 1, 1, 8, 8);
    vadds(UBC<half, OFF_DY>(), UBC<half, OFF_PY>(), c0y, vxy, 1, 1, 8, 8);
    vadds(UBC<half, OFF_DZ>(), UBC<half, OFF_PZ>(), c0z, vz,  1, 1, 8, 8);
    vmul(UBC<half, OFF_DX>(), UBC<half, OFF_DX>(), UBC<half, OFF_DX>(), mxy, 1, 1, 1, 8, 8, 8);
    vmul(UBC<half, OFF_DY>(), UBC<half, OFF_DY>(), UBC<half, OFF_DY>(), mxy, 1, 1, 1, 8, 8, 8);
    vmul(UBC<half, OFF_DZ>(), UBC<half, OFF_DZ>(), UBC<half, OFF_DZ>(), mz,  1, 1, 1, 8, 8, 8);
    vadd(UBC<half, OFF_SUM>(), UBC<half, OFF_DX>(),  UBC<half, OFF_DY>(), 16, 1, 1, 1, 8, 8, 8);
    vadd(UBC<half, OFF_MD>(),  UBC<half, OFF_SUM>(), UBC<half, OFF_DZ>(), 16, 1, 1, 1, 8, 8, 8);
    if (__builtin_expect(nAct < N, 0)) {
        PipeBarrier<PIPE_V>();
        vector_dup(UBC<half, OFF_MD>() + nAct, static_cast<half>(0.0f), static_cast<uint8_t>((N - nAct) >> 7), 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
    }
    if constexpr (N == 2048u) {
        uint64_t zero0 = 0ULL;
        ArgmaxF16ViaF32_2048<OFF_MD, OFF_DX, OFF_DZ, OFF_TMP2, true>(0u, zero0, bv, UBC<int32_t, OFF_OUT>(), UBC<uint64_t, OFF_TMP2>());
        sel = zero0;
    } else {
        vcmax(UBC<half, OFF_TMP2>(), UBC<half, OFF_MD>(), r8, 1, 1, 8, Order_t::VALUE_INDEX);
        SetFlag<HardEvent::V_S>(EVENT_ID0); UBC<int32_t, OFF_OUT>()[0] = 0; WaitFlag<HardEvent::V_S>(EVENT_ID0);
        ReduceVcmaxF16<R>(UBC<uint64_t, OFF_TMP2>(), bv, sel);
        if ((bv & 0x8000u) != 0u || (bv & 0x7FFFu) == 0u) sel = 0ULL;
    }
}

template <typename L, uint32_t N, uint32_t R_PAD, uint32_t VCG_R, uint32_t OFF_MD>
__aicore__ __attribute__((always_inline)) inline void Step0DistF32(
        uint32_t nAct, float p0x, float p0y, float p0z, float n2_0, int32_t &bvI, uint64_t &blk8) {
    constexpr uint8_t pv8 = static_cast<uint8_t>((N <= 1024u) ? 16u : R_PAD);
    constexpr uint8_t rp8 = static_cast<uint8_t>(R_PAD);
    vadds(UBC<float, OFF_MD>(), UBC<float, L::offN2>(), n2_0,        pv8, 1, 1, 8, 8);
    vaxpy(UBC<float, OFF_MD>(), UBC<float, L::offPx>(), -2.0f * p0x, rp8, 1, 1, 8, 8);
    vaxpy(UBC<float, OFF_MD>(), UBC<float, L::offPy>(), -2.0f * p0y, rp8, 1, 1, 8, 8);
    vaxpy(UBC<float, OFF_MD>(), UBC<float, L::offPz>(), -2.0f * p0z, rp8, 1, 1, 8, 8);
    if (__builtin_expect(nAct < N, 0)) {
        PipeBarrier<PIPE_V>();
        vector_dup(UBC<float, OFF_MD>() + nAct, -1.0f, static_cast<uint8_t>((N - nAct) >> 6), 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
    }
    vcgmax(UBC<float, L::offB1>(), UBC<float, OFF_MD>(), static_cast<uint8_t>(VCG_R), 1, 1, 8);
    vcmax(UBC<float, L::offTmp2>(), UBC<float, L::offB1>(), static_cast<uint8_t>(L::s2R), 1, 1, 8, Order_t::VALUE_INDEX);
    SetFlag<HardEvent::V_S>(EVENT_ID0); UBC<int32_t, L::offOut>()[0] = 0; WaitFlag<HardEvent::V_S>(EVENT_ID0);
    ReduceVcmaxF32<L::s2R>(UBC<uint64_t, L::offTmp2>(), bvI, blk8);
}

template <typename L, uint32_t N, uint32_t R_PAD, uint32_t VCG_R, uint32_t OFF_T0, uint32_t SRC_MD, uint32_t DST_MD>
__aicore__ __attribute__((always_inline)) inline void StepDistN2F32PP(
        uint32_t t, uint64_t &sel, int32_t &bvI, __ubuf__ int32_t *outI, __ubuf__ const uint64_t *t64) {
    constexpr uint8_t va8 = static_cast<uint8_t>((N <= 1024u) ? 16u : R_PAD);
    constexpr uint8_t rp8 = static_cast<uint8_t>(R_PAD);
    constexpr uint8_t vm8 = static_cast<uint8_t>((N == 512u) ? 13u : ((N == 1024u) ? 16u : R_PAD));
    float cn = UBC<float, L::offN2>()[sel];
    float mx = -2.0f * UBC<float, L::offPx>()[sel];
    float my = -2.0f * UBC<float, L::offPy>()[sel];
    float mz = -2.0f * UBC<float, L::offPz>()[sel];
    vadds(UBC<float, OFF_T0>(), UBC<float, L::offN2>(), cn, va8, 1, 1, 8, 8);
    vaxpy(UBC<float, OFF_T0>(), UBC<float, L::offPx>(), mx, rp8, 1, 1, 8, 8);
    vaxpy(UBC<float, OFF_T0>(), UBC<float, L::offPy>(), my, rp8, 1, 1, 8, 8);
    vaxpy(UBC<float, OFF_T0>(), UBC<float, L::offPz>(), mz, rp8, 1, 1, 8, 8);
    vmin(UBC<float, DST_MD>(), UBC<float, SRC_MD>(), UBC<float, OFF_T0>(), vm8, 1, 1, 1, 8, 8, 8);
    vcgmax(UBC<float, L::offB1>(), UBC<float, DST_MD>(), static_cast<uint8_t>(VCG_R), 1, 1, 8);
    vcmax(UBC<float, L::offTmp2>(), UBC<float, L::offB1>(), static_cast<uint8_t>(L::s2R), 1, 1, 8, Order_t::VALUE_INDEX);
    SetFlag<HardEvent::V_S>(EVENT_ID0); outI[t] = int32_t(sel); WaitFlag<HardEvent::V_S>(EVENT_ID0);
    uint64_t blk8 = 0ULL; ReduceVcmaxF32<L::s2R>(t64, bvI, blk8);
    sel = Leaf8CMOV_Off(DST_MD, blk8, uint32_t(bvI));
}

template <typename L, uint32_t N, uint32_t OFF_DX, uint32_t OFF_DY, uint32_t OFF_DZ, uint32_t OFF_SUM,
          uint32_t SRC_MD, uint32_t DST_MD, bool READ_BV>
__aicore__ __attribute__((always_inline)) inline void StepDistF16PP(
        uint32_t t, uint64_t &sel, uint32_t &bv, __ubuf__ const half *raw, __ubuf__ int32_t *outI, __ubuf__ const uint64_t *t64) {
    constexpr uint32_t R = N / 128u;
    constexpr uint8_t r8 = static_cast<uint8_t>(R);
    constexpr uint8_t vxy = (R == 4u) ? 4u : r8, vz = (R == 4u) ? 8u : r8;
    constexpr uint8_t mxy = (R == 4u) ? 4u : r8, mz = (R == 4u) ? 12u : r8;
    constexpr uint8_t va8 = (R <= 8u) ? 15u : 16u;
    constexpr uint8_t vm8 = (R <= 8u) ? 13u : 16u;
    uint64_t o = sel * 3ULL;
    half cx = raw[o], cy = raw[o + 1ULL], cz = raw[o + 2ULL];
    vadds(UBC<half, OFF_DX>(), UBC<half, L::offPx>(), cx, vxy, 1, 1, 8, 8);
    vadds(UBC<half, OFF_DY>(), UBC<half, L::offPy>(), cy, vxy, 1, 1, 8, 8);
    vadds(UBC<half, OFF_DZ>(), UBC<half, L::offPz>(), cz, vz,  1, 1, 8, 8);
    vmul(UBC<half, OFF_DX>(), UBC<half, OFF_DX>(), UBC<half, OFF_DX>(), mxy, 1, 1, 1, 8, 8, 8);
    vmul(UBC<half, OFF_DY>(), UBC<half, OFF_DY>(), UBC<half, OFF_DY>(), mxy, 1, 1, 1, 8, 8, 8);
    vmul(UBC<half, OFF_DZ>(), UBC<half, OFF_DZ>(), UBC<half, OFF_DZ>(), mz,  1, 1, 1, 8, 8, 8);
    vadd(UBC<half, OFF_SUM>(), UBC<half, OFF_DX>(),  UBC<half, OFF_DY>(), va8, 1, 1, 1, 8, 8, 8);
    vadd(UBC<half, OFF_DX>(),  UBC<half, OFF_SUM>(), UBC<half, OFF_DZ>(), va8, 1, 1, 1, 8, 8, 8);
    vmin(UBC<half, DST_MD>(), UBC<half, SRC_MD>(), UBC<half, OFF_DX>(), vm8, 1, 1, 1, 8, 8, 8);
    if constexpr (N == 2048u) {
        ArgmaxF16ViaF32_2048<DST_MD, OFF_DX, OFF_DZ, L::offTmp2, READ_BV>(t, sel, bv, outI, t64);
    } else {
        vcmax(UBC<half, L::offTmp2>(), UBC<half, DST_MD>(), r8, 1, 1, 8, Order_t::VALUE_INDEX);
        SetFlag<HardEvent::V_S>(EVENT_ID0); outI[t] = int32_t(sel); WaitFlag<HardEvent::V_S>(EVENT_ID0);
        uint64_t bi = 0ULL; ReduceVcmaxF16<R>(t64, bv, bi);
        sel = ((bv & 0x8000u) != 0u || (bv & 0x7FFFu) == 0u) ? 0ULL : bi;
    }
}
} // namespace fps_prol

namespace fps_small_matrix {
using namespace AscendC;
using namespace fps_common;

template <typename T>
__aicore__ __attribute__((always_inline)) inline void RunSmallNFullTile(
        GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    // 3-Bank Zero-Conflict UB Layout (FP32 & FP16, N=64 hardware-aligned Regime 1):
    //   Bank 0: Tmp2(512), Pat(1024), Px(1536), Pz(2048), MdA(3072..7168), Dy(8192..24576)
    //   Bank 1: Raw/Dx(65792..82176), Py(82432), Bz(82944..85504)
    //   Bank 2: Bx(131072), By(133632), Out(136192), MdB(137216..141312), Dz(141824..158208)
    constexpr uint32_t offMeta = 0u, offTmp2 = 512u, offPat = 1024u, offPx = 1536u, offMdA = 3072u, offDy = 8192u, offSum16 = 16640u;
    constexpr uint32_t offDx = 65792u, offRaw = offDx, offDzS0 = 70400u, offPy = 82432u, offBz = 82944u;
    constexpr uint32_t offBx = 131328u, offBy = 133888u, offOut = 136192u, offPz = 136960u, offMdB = 137216u, offDz = 141824u;

    // 1) Launch MTE2 for points AND tiling IMMEDIATELY (Regime 1 guarantees N == 64).
    //    Async 32B tiling DMA overlaps 100% behind bPts DMA + Deinterleave + Step-0 (zero cold GM scalar stall!).
    icache_preload((sizeof(T) == 2) ? 2 : 1);
    const uint32_t b = GetBlockIdx();
    __gm__ T *bPts = reinterpret_cast<__gm__ T *>(points) + uint64_t(b) * 192ULL;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(UBC<T, offRaw>()), reinterpret_cast<__gm__ void *>(bPts),
                    0, 1, (192u * uint32_t(sizeof(T))) >> 5, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);

    set_vector_mask(0ULL, ~0ULL);
    vector_dup(UBC<int32_t, offOut>(), int32_t(0), 1, 1, 1, 8, 0);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);

    BuildPatF32<offPat, 1u>();
    PipeBarrier<PIPE_V>();
    const uint32_t K = static_cast<uint32_t>((*reinterpret_cast<__gm__ const uint64_t *>(tiling)) >> 32);
    __gm__ int32_t *bIdx = reinterpret_cast<__gm__ int32_t *>(idx) + uint64_t(b) * uint64_t(K);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    SetMaskCount(); set_vector_mask(0ULL, 192ULL);
    DeinterleaveXYZ<T, offPx, offPy, offPz, offRaw, offPat>(0u, 0u);
    SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
    PipeBarrier<PIPE_V>();

    // Unified critical-path Step-0 (17-cyc safe margin on every RAW!)
    auto *rawP = UBC<T, offRaw>(); T r0 = rawP[0], r1 = rawP[1], r2 = rawP[2];
    T np0x = static_cast<T>(-static_cast<float>(r0)), np0y = static_cast<T>(-static_cast<float>(r1)), np0z = static_cast<T>(-static_cast<float>(r2));
    vadds(UBC<T, offDx>(),   UBC<T, offPx>(), np0x, 1,  1, 1, 8, 0);
    vadds(UBC<T, offDy>(),   UBC<T, offPy>(), np0y, 1,  1, 1, 8, 0);
    vadds(UBC<T, offDzS0>(), UBC<T, offPz>(), np0z, 15, 1, 1, 8, 0);
    vmul(UBC<T, offDx>(),   UBC<T, offDx>(),   UBC<T, offDx>(),   1,  1, 1, 1, 8, 0, 0);
    vmul(UBC<T, offDy>(),   UBC<T, offDy>(),   UBC<T, offDy>(),   1,  1, 1, 1, 8, 0, 0);
    vmul(UBC<T, offDzS0>(), UBC<T, offDzS0>(), UBC<T, offDzS0>(), 16, 1, 1, 1, 8, 0, 0);
    vadd(UBC<T, offMdB>(), UBC<T, offDx>(),  UBC<T, offDy>(),   16, 1, 1, 1, 8, 0, 0);
    vadd(UBC<T, offMdA>(), UBC<T, offMdB>(), UBC<T, offDzS0>(), 16, 1, 1, 1, 8, 0, 0);
    vcmax(UBC<T, offTmp2>(), UBC<T, offMdA>(), 1, 1, 1, 8, Order_t::VALUE_INDEX);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    uint64_t mm0 = static_cast<uint64_t>(get_max_min_cnt());
    uint32_t maxBits0 = (sizeof(T) == 2) ? (uint32_t(mm0) & 0x7FFFu) : (uint32_t(mm0) & 0x7FFFFFFFu);
    uint64_t sel = mm0 >> 32;
    if (__builtin_expect(maxBits0 == 0u, 0)) goto emit_full64;

    using U = typename FpsCond<sizeof(T) == 2, uint16_t, uint32_t>::type;
    vbrcb(UBC<U, offBx>(), UBC<U, offPx>(), 1, 8, 8);
    vbrcb(UBC<U, offBy>(), UBC<U, offPy>(), 1, 8, 8);
    vbrcb(UBC<U, offBz>(), UBC<U, offPz>(), 1, 8, 8);
    if constexpr (sizeof(T) == 2) {
        vsub(UBC<half, offDx>(), UBC<half, offPx>(), UBC<half, offBx>(), 64, 1, 1, 0, 4, 0, 1);
        vsub(UBC<half, offDy>(), UBC<half, offPy>(), UBC<half, offBy>(), 64, 1, 1, 0, 4, 0, 1);
        vsub(UBC<half, offDz>(), UBC<half, offPz>(), UBC<half, offBz>(), 64, 1, 1, 0, 4, 0, 1);
        set_vector_mask(~0ULL, ~0ULL);
        vmul(UBC<half, offDx>(), UBC<half, offDx>(), UBC<half, offDx>(), 32, 1, 1, 1, 8, 8, 8);
        vmul(UBC<half, offDy>(), UBC<half, offDy>(), UBC<half, offDy>(), 32, 1, 1, 1, 8, 8, 8);
        vmul(UBC<half, offDz>(), UBC<half, offDz>(), UBC<half, offDz>(), 32, 1, 1, 1, 8, 8, 8);
        vadd(UBC<half, offSum16>(), UBC<half, offDx>(),    UBC<half, offDy>(), 32, 1, 1, 1, 8, 8, 8);
        vadd(UBC<half, offDx>(),    UBC<half, offSum16>(), UBC<half, offDz>(), 32, 1, 1, 1, 8, 8, 8);
        if ((sel >> 1) + 18ULL >= 32ULL) PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, ~0ULL);
    } else {
        // Row 0 already exact in offMdA[0..63] -> 100% 3-Bank + Dual-BG rows 1..63! (vbrcb Bx already retired!)
        vsub(UBC<float, offDx>() + 64u, UBC<float, offPx>(), UBC<float, offBx>() + 8u, 63, 1, 1, 0, 8, 0, 1);
        vsub(UBC<float, offDy>() + 64u, UBC<float, offPy>(), UBC<float, offBy>() + 8u, 63, 1, 1, 0, 8, 0, 1);
        vmul(UBC<float, offDx>() + 64u, UBC<float, offDx>() + 64u, UBC<float, offDx>() + 64u, 63, 1, 1, 1, 8, 8, 8);
        vmul(UBC<float, offDy>() + 64u, UBC<float, offDy>() + 64u, UBC<float, offDy>() + 64u, 63, 1, 1, 1, 8, 8, 8);
        vadd(UBC<float, offDz>() + 64u, UBC<float, offDx>() + 64u, UBC<float, offDy>() + 64u, 63, 1, 1, 1, 8, 8, 8);
        vsub(UBC<float, offDy>(),       UBC<float, offPz>(), UBC<float, offBz>() + 8u, 63, 1, 1, 0, 8, 0, 1);
        vmul(UBC<float, offDy>(),       UBC<float, offDy>(), UBC<float, offDy>(), 63, 1, 1, 1, 8, 8, 8);
        vadd(UBC<float, offDx>() + 64u, UBC<float, offDz>() + 64u, UBC<float, offDy>(), 63, 1, 1, 1, 8, 8, 8);
        if (sel + 18ULL >= 64ULL) PipeBarrier<PIPE_V>();
    }
    {
        // Zero-RW-Conflict Compact 2x Ping-Pong vmin(13): MdA(B0) <-> MdB(B2) vs offDx(B1)!
        constexpr uint8_t dRep = (sizeof(T) == 4) ? 8u : 4u;
        auto *outI32 = UBC<int32_t, offOut>();
        const uint32_t kLast = K - 1u;
        sel = PickStepP3<T, uint16_t, offMdA, offMdB, offDx, offTmp2, dRep, false, false, 6u>(sel, outI32, 1u, nullptr, nullptr, 0u) >> 32;
        uint32_t t = 2u;
        #pragma clang loop unroll(disable)
        for (; t + 1u < kLast; t += 2u) {
            sel = PickStepP3<T, uint16_t, offMdB, offMdA, offDx, offTmp2, dRep, false, false, 6u>(sel, outI32, t,      nullptr, nullptr, 0u) >> 32;
            sel = PickStepP3<T, uint16_t, offMdA, offMdB, offDx, offTmp2, dRep, false, false, 6u>(sel, outI32, t + 1u, nullptr, nullptr, 0u) >> 32;
        }
        if (t < kLast) sel = PickStepP3<T, uint16_t, offMdB, offMdA, offDx, offTmp2, dRep, false, false, 6u>(sel, outI32, t, nullptr, nullptr, 0u) >> 32;
        outI32[kLast] = int32_t(sel);
        Fence<HardEvent::S_MTE3>();
    }
emit_full64:
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(bIdx), UBC<void, offOut>(), 0, 1, (K * 4u) >> 5, 0, 0);
}
} // namespace fps_small_matrix

namespace fps_stream_f32 {
using namespace AscendC;
using namespace fps_common;

template <uint32_t MAX_N, uint32_t R_PAD>
struct LBucket {
    static constexpr uint32_t R        = MAX_N / 64u;
    static constexpr uint32_t s2R      = R / 8u;
    static constexpr uint32_t vecBytes = MAX_N * 4u;
    static constexpr uint32_t padBytes = AlignBG0(R_PAD * 256u);

    static constexpr uint32_t offOut   = 0u;
    static constexpr uint32_t offTmp2  = 256u;
    static constexpr uint32_t offMeta  = 512u;
    static constexpr uint32_t offMdA   = 1024u;
    static constexpr uint32_t mdABytes = (MAX_N == 512u) ? 6144u : 8192u;
    static constexpr uint32_t offPx    = offMdA + mdABytes;
    static constexpr uint32_t offPy    = offPx + vecBytes;
    static constexpr uint32_t offPz    = offPy + vecBytes;
    static constexpr uint32_t offN2    = offPz + vecBytes;
    static constexpr uint32_t offPat   = AlignBG0(offN2 + padBytes);

    static constexpr uint32_t offT0    = 65792u;
    static constexpr uint32_t offB1    = AlignBG1(offT0 + padBytes);
    static constexpr uint32_t offRaw   = AlignBG0(offB1 + 1024u);

    static constexpr uint32_t offMdB   = 131072u;
    static constexpr uint32_t offT1    = 131584u;
    static constexpr uint32_t offT2    = AlignBG1(offT1 + padBytes);

    static_assert(offPat + 1024u <= 65536u,        "LBucket B0");
    static_assert(offRaw + MAX_N * 12u <= 131072u, "LBucket B1");
    static_assert(offT2 + padBytes <= 196608u,     "LBucket B2");
    static_assert(offMdB + 8192u <= 196608u,        "B2 MdB");
};


template <uint32_t MAX_N, uint32_t R_PAD>
__aicore__ __attribute__((always_inline)) inline void ExactRecoveryBucket_Cold(uint32_t N, uint32_t K) {
    using L = LBucket<MAX_N, R_PAD>;
    fps_cold::ExactRecoveryF32_Cold(N, K, MAX_N, 0u, L::offMdA, L::offPx, L::offPy, L::offPz,
        L::offT0, L::offT1, L::offT2, L::offB1, L::offTmp2, L::offOut, L::offRaw, L::offPat);
}

template <uint32_t MAX_N, uint32_t R_PAD, uint32_t VCG_R, uint32_t SRC_MD, uint32_t DST_MD>
__aicore__ __attribute__((always_inline)) inline void StepBucketPP(
        uint32_t t, uint64_t &sel, int32_t &bvI, __ubuf__ int32_t *outI, __ubuf__ const uint64_t *t64) {
    using L = LBucket<MAX_N, R_PAD>;
    fps_prol::StepDistN2F32PP<L, MAX_N, R_PAD, VCG_R, L::offT0, SRC_MD, DST_MD>(t, sel, bvI, outI, t64);
}

// PURE LEAF Full-Tile Fast Path (ZERO DataCopyPad, ZERO hot-path noinline calls, ZERO spills!)
// Handles ANY aligned K in [8, 32] (multiples of 8) on full tile width MAX_N; partial/unaligned tail-calls RunStreamPartial_Cold!
template <uint32_t MAX_N, uint32_t R_PAD, uint32_t VCG_R>
__aicore__ __attribute__((always_inline)) inline void RunStreamFullTile(
        GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    icache_preload((MAX_N == 2048u) ? 4 : 3);
    using L = LBucket<MAX_N, R_PAD>;
    uint32_t N = 0u, K = 0u; float p0x, p0y, p0z, n2_0;
    __gm__ int32_t *bIdxOut = fps_prol::LoadDeinterleaveN2F32<L, MAX_N, 0u, R_PAD, L::offMdA, L::offMdB, L::offT0, L::offT1, L::offT2, L::offT2, 0xFFFFFFFFu, true>(
        points, idx, tiling, N, K, p0x, p0y, p0z, n2_0);
    int32_t bvI = 0; uint64_t blk8 = 0ULL;
    fps_prol::Step0DistF32<L, MAX_N, R_PAD, VCG_R, L::offMdA>(N, p0x, p0y, p0z, n2_0, bvI, blk8);
    auto *t64 = UBC<uint64_t, L::offTmp2>(); auto *outI = UBC<int32_t, L::offOut>();
    if (__builtin_expect(bvI <= 0, 0)) {
        for (uint32_t q = 0u; q < K; ++q) outI[q] = 0;
        goto emit_ft;
    }
    {
        uint32_t bvU = uint32_t(bvI), n2_0_bits = F32ToU32(n2_0);
        if (__builtin_expect(bvU >= 0x7149F2CAu || bvU <= (21u << 23) || n2_0_bits > bvU + (4u << 23), 0)) {
            ExactRecoveryBucket_Cold<MAX_N, R_PAD>(N, K);
            goto emit_ft;
        }
        uint32_t epsBits = bvU - (19u << 23);
        uint64_t sel = Leaf8CMOV_Off(L::offMdA, blk8, bvU);

        const uint32_t kStop = K - 1u;
        #pragma clang loop unroll(disable)
        for (uint32_t t = 1u; t < kStop; t += 2u) {
            StepBucketPP<MAX_N, R_PAD, VCG_R, L::offMdA, L::offMdB>(t,      sel, bvI, outI, t64);
            StepBucketPP<MAX_N, R_PAD, VCG_R, L::offMdB, L::offMdA>(t + 1u, sel, bvI, outI, t64);
        }
        if (__builtin_expect(bvI <= 0 || uint32_t(bvI) <= epsBits, 0)) {
            ExactRecoveryBucket_Cold<MAX_N, R_PAD>(N, K);
            goto emit_ft;
        }
        outI[kStop] = int32_t(sel);
    }
emit_ft:
    Fence<HardEvent::S_MTE3>();
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(bIdxOut), UBC<void, L::offOut>(), 0, 1, K >> 3, 0, 0);
}

} // namespace fps_stream_f32

namespace fps_prune_f32 {
using namespace AscendC;
using namespace fps_common;

template <bool IS_AXPY, uint32_t DST, uint32_t SRC, uint8_t R8>
__aicore__ __attribute__((always_inline)) inline void Vop1F32(float v) {
    if constexpr (IS_AXPY) vaxpy(UBC<float, DST>(), UBC<float, SRC>(), v, R8, 1, 1, 8, 8);
    else                   vadds(UBC<float, DST>(), UBC<float, SRC>(), v, R8, 1, 1, 8, 8);
}
template <typename L, uint32_t R_C, uint32_t T0, uint32_t T2>
__aicore__ __attribute__((always_inline)) inline void DistUpdateSingleF32(float c0, float m2x, float m2y, float m2z) {
    constexpr uint8_t r8 = static_cast<uint8_t>(R_C);
    vadds(UBC<float, T0>(), UBC<float, L::offN2>(), c0,  r8, 1, 1, 8, 8);
    vmuls(UBC<float, T2>(), UBC<float, L::offPx>(), m2x, r8, 1, 1, 8, 8);
    if constexpr (R_C < 16u) PipeBarrier<PIPE_V>();
    vaxpy(UBC<float, T0>(), UBC<float, L::offPy>(), m2y, r8, 1, 1, 8, 8);
    vaxpy(UBC<float, T2>(), UBC<float, L::offPz>(), m2z, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
    vadd(UBC<float, T0>(), UBC<float, T0>(), UBC<float, T2>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vmin(UBC<float, L::offMd>(), UBC<float, L::offMd>(), UBC<float, T0>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
}
template <bool IS_AXPY, uint32_t BA, uint32_t BB, uint32_t ST, uint32_t SRC, uint8_t R8>
__aicore__ __attribute__((always_inline)) inline void Vop8F32(
        __ubuf__ const float *tp, uint32_t l0, uint32_t l1, uint32_t l2, uint32_t l3,
        uint32_t l4, uint32_t l5, uint32_t l6, uint32_t l7) {
    float v0=tp[l0], v1=tp[l1], v2=tp[l2], v3=tp[l3], v4=tp[l4], v5=tp[l5], v6=tp[l6], v7=tp[l7];
    Vop1F32<IS_AXPY, BA+0u*ST, SRC, R8>(v0); Vop1F32<IS_AXPY, BA+1u*ST, SRC, R8>(v1);
    Vop1F32<IS_AXPY, BA+2u*ST, SRC, R8>(v2); Vop1F32<IS_AXPY, BA+3u*ST, SRC, R8>(v3);
    Vop1F32<IS_AXPY, BB+0u*ST, SRC, R8>(v4); Vop1F32<IS_AXPY, BB+1u*ST, SRC, R8>(v5);
    Vop1F32<IS_AXPY, BB+2u*ST, SRC, R8>(v6); Vop1F32<IS_AXPY, BB+3u*ST, SRC, R8>(v7);
}
template <bool IS_AXPY, uint32_t BA, uint32_t BB, uint32_t ST, uint32_t SRC, uint8_t R8>
__aicore__ __attribute__((always_inline)) inline void Vop4F32(
        __ubuf__ const float *tp, uint32_t l0, uint32_t l1, uint32_t l2, uint32_t l3) {
    float v0=tp[l0], v1=tp[l1], v2=tp[l2], v3=tp[l3];
    Vop1F32<IS_AXPY, BA, SRC, R8>(v0); Vop1F32<IS_AXPY, BA+ST, SRC, R8>(v1);
    Vop1F32<IS_AXPY, BB, SRC, R8>(v2); Vop1F32<IS_AXPY, BB+ST, SRC, R8>(v3);
}
template <bool IS_AXPY, uint32_t BA, uint32_t BB, uint32_t ST, uint32_t SRC, uint8_t R8>
__aicore__ __attribute__((always_inline)) inline void Vop3F32(
        __ubuf__ const float *tp, uint32_t l0, uint32_t l1, uint32_t l2) {
    float v0=tp[l0], v1=tp[l1], v2=tp[l2];
    Vop1F32<IS_AXPY, BA, SRC, R8>(v0); Vop1F32<IS_AXPY, BA+ST, SRC, R8>(v1); Vop1F32<IS_AXPY, BB, SRC, R8>(v2);
}

template <typename L, uint32_t OFF_N2SUM>
__aicore__ __attribute__((always_inline)) inline void ComputeMat64F32(uint32_t cnt) {
    const uint8_t c8 = static_cast<uint8_t>(cnt);
    vmuls(UBC<float, L::offTopMx>(), UBC<float, L::offTopPx>(), -2.0f, 1, 1, 1, 8, 8);
    vmuls(UBC<float, L::offTopMy>(), UBC<float, L::offTopPy>(), -2.0f, 1, 1, 1, 8, 8);
    vmuls(UBC<float, L::offTopMz>(), UBC<float, L::offTopPz>(), -2.0f, 1, 1, 1, 8, 8);
    vbrcb(UBC<uint32_t, L::offMatBn2>(), UBC<uint32_t, L::offTopN2>(), 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vbrcb(UBC<uint32_t, L::offMatBx>(), UBC<uint32_t, L::offTopMx>(), 1, 8, 8);
    vbrcb(UBC<uint32_t, L::offMatBy>(), UBC<uint32_t, L::offTopMy>(), 1, 8, 8);
    vbrcb(UBC<uint32_t, L::offMatBz>(), UBC<uint32_t, L::offTopMz>(), 1, 8, 8);
    vmul(UBC<float, L::offMatDx>(), UBC<float, L::offTopPx>(), UBC<float, L::offMatBx>(), c8, 1, 1, 0, 8, 0, 1);
    vmul(UBC<float, L::offMatDy>(), UBC<float, L::offTopPy>(), UBC<float, L::offMatBy>(), c8, 1, 1, 0, 8, 0, 1);
    if (__builtin_expect(cnt < 20u, 0)) PipeBarrier<PIPE_V>();
    vadd(UBC<float, L::offMatDz>(), UBC<float, L::offMatDx>(), UBC<float, L::offMatDy>(), c8, 1, 1, 1, 8, 8, 8);
    vmul(UBC<float, L::offMatDx>(), UBC<float, L::offTopPz>(), UBC<float, L::offMatBz>(), c8, 1, 1, 0, 8, 0, 1);
    if (__builtin_expect(cnt < 20u, 0)) PipeBarrier<PIPE_V>();
    vadd(UBC<float, L::offMatDy>(), UBC<float, L::offMatDz>(), UBC<float, L::offMatDx>(), c8, 1, 1, 1, 8, 8, 8);
    vadd(UBC<float, OFF_N2SUM>(),   UBC<float, L::offTopN2>(), UBC<float, L::offMatBn2>(), c8, 1, 1, 0, 8, 0, 1);
    if (__builtin_expect(cnt < 20u, 0)) PipeBarrier<PIPE_V>();
    vadd(UBC<float, L::offMatDx>(), UBC<float, L::offMatDy>(), UBC<float, OFF_N2SUM>(),   c8, 1, 1, 1, 8, 8, 8);
}

template <uint32_t TILE_N>
struct PruneCfgF32 {
    static constexpr uint32_t WARM_T_LARGE = (TILE_N == 512u) ? 45u : ((TILE_N == 1024u) ? 49u : 41u);
    static constexpr float    INIT_ALPHA   = (TILE_N == 512u) ? 0.68f : ((TILE_N == 1024u) ? 0.58f : 0.68f);
    static constexpr uint32_t MIN_CNT      = (TILE_N == 512u) ? 48u : ((TILE_N == 1024u) ? 56u : 40u);
    static constexpr uint32_t TGT_CNT      = 58u;
    static constexpr uint32_t MID2_T       = 62u;
    static constexpr bool     TWO_STAGE    = (TILE_N > 1024u);
    static constexpr float    SHR0_INIT    = (TILE_N <= 1024u) ? 0.355f : 0.34f;
};

template <uint32_t N>
struct LPruneBigF32 {
    static constexpr uint32_t R        = N / 64u;
    static constexpr uint32_t R_WARM   = (N <= 1024u) ? 20u : R;
    static constexpr uint32_t s2R      = R / 8u;
    static constexpr uint32_t vecBytes = N * 4u;
    static constexpr uint32_t padBytes = AlignBG0(R_WARM * 256u);
    static constexpr uint32_t idxBytes = FpsAlignUp(N * 4u, 512u);

    // BANK 0 [0..64KB) — offMd = 1024 (BG0, aligned for Leaf8CMOV)
    static constexpr uint32_t offTmp2   = 0u;
    static constexpr uint32_t offMeta   = 256u;
    static constexpr uint32_t offPat    = 512u;
    static constexpr uint32_t offMd     = 1024u;                      // 0x400 BG0!
    static constexpr uint32_t offPx     = offMd + 8192u;              // BG0
    static constexpr uint32_t offPy     = offPx + vecBytes;           // BG0
    static constexpr uint32_t offPz     = offPy + vecBytes;           // BG0
    static constexpr uint32_t offN2     = offPz + vecBytes;           // BG0
    static constexpr uint32_t offMatDy  = AlignBG0(offN2 + padBytes); // BG0 16KB
    static constexpr uint32_t offTopPx  = offMatDy + 16384u;          // BG0 256B
    static constexpr uint32_t offMask   = offTopPx + 256u;            // 512B
    static constexpr uint32_t offTopPz  = AlignBG0(offMask + 512u);   // BG0 256B
    static constexpr uint32_t offTopMdB = AlignBG0(offTopPz + 256u);  // BG0 4KB Ping-Pong P3!
    static constexpr uint32_t offTopN2  = AlignBG0(offTopMdB + 4096u);// BG0 256B
    static constexpr uint32_t offB0End  = offTopN2 + 256u;

    // BANK 1 [64KB..128KB)
    static constexpr uint32_t offMatDx  = 65792u;                     // BG1 16KB
    static constexpr uint32_t offB1     = 82176u;                     // BG1 1KB
    static constexpr uint32_t offTopPy  = AlignBG0(offB1 + 1024u);    // BG0 256B!
    static constexpr uint32_t offMatBn2 = AlignBG1(offTopPy + 256u);  // 2560B Bank 1 BG1!
    static constexpr uint32_t offTmpIdx = AlignBG0(offMatBn2 + 2560u);// N*4B
    static constexpr uint32_t offRaw    = AlignBG0(offTmpIdx + idxBytes); // N*12B
    static constexpr uint32_t offTopMx  = AlignBG0(offRaw + N * 12u); // B1 contiguous Mx/My/Mz (IDLE at start of Vop8F32!)
    static constexpr uint32_t offTopMy  = offTopMx + 256u;
    static constexpr uint32_t offTopMz  = offTopMy + 256u;

    // BANK 2 [128KB..192KB)
    static constexpr uint32_t offOut    = 131072u;                    // 512B
    static constexpr uint32_t offBLoc   = 131584u;                    // 512B
    static constexpr uint32_t offMatDz  = 132096u;                    // BG0 16KB (aliases Tmp3)
    static constexpr uint32_t offMdB    = 132096u;                    // BG0 8KB warmup ping-pong!
    static constexpr uint32_t offTmp3   = offMatDz;
    static constexpr uint32_t offT2     = offMatDz + 256u;            // BG1 16KB
    static constexpr uint32_t offMatBx  = AlignBG1((offTmp3 + 3u * vecBytes > offT2 + 16384u) ? (offTmp3 + 3u * vecBytes) : (offT2 + 16384u));
    static constexpr uint32_t offMatBy  = AlignBG1(offMatBx + 2560u);
    static constexpr uint32_t offMatBz  = AlignBG1(offMatBy + 2560u); // 2560B Bank 2 BG1!
    static constexpr uint32_t offTopMd  = AlignBG0(offMatBz + 2560u); // BG0 4KB for P3_RMIN=13!
    static constexpr uint32_t offIdxCur = AlignBG0(offTopMd + 4096u); // BG0 N*4B homogeneous uint32!

    static_assert(offB0End <= 65536u,              "LPruneBigF32 B0");
    static_assert(offTopMz + 256u <= 131072u,      "LPruneBigF32 B1");
    static_assert(offIdxCur + idxBytes <= 196608u, "LPruneBigF32 B2");
};

template <uint32_t N, uint32_t R_C, uint32_t MIN_CNT, uint32_t TGT_CNT = 58u>
__aicore__ __attribute__((always_inline)) inline uint32_t RunPruneStageF32_Body(uint32_t K, uint32_t stopT) {
    using L = LPruneBigF32<N>;
    constexpr uint8_t r8 = static_cast<uint8_t>(R_C);
    const uint32_t kEnd = K - 1u;
    auto *meta   = UBC<uint32_t, L::offMeta>();
    uint32_t epsBits = meta[0], curN = meta[1], tFloor = meta[4], curMaxB = meta[5], t = meta[6];
    uint32_t minOk = (tFloor > epsBits) ? tFloor : epsBits;
    float alpha  = *UBC<float, L::offMeta + 8u>();
    auto *outI32 = UBC<int32_t,  L::offOut>();
    auto *tIdx   = UBC<uint32_t, L::offTmpIdx>();
    auto *bLoc   = UBC<uint16_t, L::offBLoc>();

    #pragma clang loop unroll(disable)
    while (t < stopT) {
        if (__builtin_expect(curMaxB <= minOk, 0)) {
            if (tFloor > epsBits && curMaxB > epsBits) { meta[3] = 2u; meta[6] = t; return 2u; }
            meta[3] = 1u; return 1u;
        }
        // DIRECT-TAIL-FINISH: skip Probe+Mat64 when <= kTailF32 picks remain!
        constexpr uint32_t kTailF32 = (R_C <= 8u) ? 5u : 2u;
        if (stopT == K && t + kTailF32 >= K) {
            #pragma clang loop unroll(disable)
            for (;;) {
                int32_t vt = 0; uint64_t loct = 0ULL;
                ReduceStageMaxF32<R_C, L::offMd, L::offB1, L::offTmp2>(vt, loct, true);
                if (__builtin_expect(vt <= 0 || uint32_t(vt) <= minOk, 0)) {
                    if (tFloor > epsBits && vt > 0 && uint32_t(vt) > epsBits) { meta[3] = 2u; meta[6] = t; return 2u; }
                    meta[3] = 1u; return 1u;
                }
                outI32[t] = int32_t(UBC<uint32_t, L::offIdxCur>()[loct]);
                if (++t >= K) { meta[6] = K; return 0u; }
                float cn = UBC<float, L::offN2>()[loct], x1 = UBC<float, L::offPx>()[loct];
                float y1 = UBC<float, L::offPy>()[loct], z1 = UBC<float, L::offPz>()[loct];
                DistUpdateSingleF32<L, R_C, L::offMatDx, L::offT2>(cn, -2.0f * x1, -2.0f * y1, -2.0f * z1);
            }
        }

        // Phase 1: Hybrid Probe (PopcountMask64<8u> + zero-waste SetMaskCount carry-over for R_C>8!)
        float curMax = U32ToF32(curMaxB);
        float lo = 0.0f, hi = curMax, tCut = curMax * alpha;
        float bestHi = curMax; uint32_t bestHiOk = 0u, cnt = 0u;
        set_vector_mask(0ULL, ~0ULL);
        #pragma clang loop unroll(disable)
        for (uint32_t iter = 0u; iter < 6u; ++iter) {
            cnt = ProbeMask<float, L, R_C>(tCut, curN, iter > 0u);
            if (cnt >= MIN_CNT && cnt <= 64u) { bestHi = tCut; bestHiOk = 1u; break; }
            if (cnt > 64u) {
                lo = tCut;
                if (iter == 5u || tCut >= curMax) break;
                float frac = ClampF(1.0f - float(int32_t(TGT_CNT)) / float(static_cast<int32_t>(cnt)), 0.20f, 0.74f);
                float nxt = tCut + (hi - tCut) * frac;
                tCut = (nxt > tCut) ? nxt : curMax;
            } else {
                if (cnt > 0u) { bestHi = tCut; bestHiOk = 1u; }
                if (cnt >= (MIN_CNT - 12u) && iter >= 1u) break;
                if (cnt >= 20u && iter >= 2u) break;
                hi = tCut;
                if (lo > 0.0f) tCut = 0.5f * (lo + tCut);
                else tCut = tCut * ClampF(0.80f + 0.14f * (float(static_cast<int32_t>(cnt)) * 0.02083f), 0.80f, 0.94f);
                if (tCut <= 0.0f) { if constexpr (R_C > 8u) { SetMaskNorm(); set_vector_mask(0ULL, ~0ULL); } meta[3] = 1u; return 1u; }
            }
        }
        if (cnt > 64u && bestHiOk != 0u) { tCut = bestHi; cnt = ProbeMask<float, L, R_C>(tCut, curN, true); }
        if (cnt == 0u || cnt > 64u) { if constexpr (R_C > 8u) { SetMaskNorm(); set_vector_mask(0ULL, ~0ULL); } meta[3] = 1u; return 1u; }
        uint32_t tCutB = F32ToU32(tCut);
        if (tCutB < tFloor) tCutB = tFloor;
        float newAlpha = tCut / (curMax > 1e-20f ? curMax : 1.0f);
        if (cnt < MIN_CNT) newAlpha *= 0.945f;
        else if (cnt > 60u) newAlpha *= 1.018f;
        alpha = ClampF(newAlpha, 0.20f, 0.95f);

        // Phase 2: Gather (SetMaskCount already active for R_C > 8u!)
        auto *m32 = UBC<uint32_t, L::offMask>();
        if constexpr (R_C <= 8u) {
            SetMaskCount(); set_vector_mask(0ULL, uint64_t(curN));
            vreducev2(UBC<uint32_t, L::offTmpIdx>(), UBC<uint32_t, L::offIdxCur>(), m32, 1, 1, 0, 8, 1);
        }
        vreducev2(UBC<uint32_t, L::offTopPx>(), UBC<uint32_t, L::offPx>(), m32, 1, 1, 0, 8, 1);
        vreducev2(UBC<uint32_t, L::offTopPy>(), UBC<uint32_t, L::offPy>(), m32, 1, 1, 0, 8, 1);
        vreducev2(UBC<uint32_t, L::offTopPz>(), UBC<uint32_t, L::offPz>(), m32, 1, 1, 0, 8, 1);
        vreducev2(UBC<uint32_t, L::offTopN2>(), UBC<uint32_t, L::offN2>(), m32, 1, 1, 0, 8, 1);
        vreducev2(UBC<uint32_t, L::offTopMd>(), UBC<uint32_t, L::offMd>(), m32, 1, 1, 0, 8, 1);
        SetMaskNorm(); set_vector_mask(0ULL, ~0ULL); PipeBarrier<PIPE_V>();
        if (cnt < 64u) {
            set_vector_mask(0ULL, ~((1ULL << cnt) - 1ULL));
            vector_dup(UBC<float, L::offTopMd>(), -1.0f, 1, 1, 1, 8, 0);
            vector_dup(UBC<float, L::offTopPx>(),  0.0f, 1, 1, 1, 8, 0);
            vector_dup(UBC<float, L::offTopPy>(),  0.0f, 1, 1, 1, 8, 0);
            vector_dup(UBC<float, L::offTopPz>(),  0.0f, 1, 1, 1, 8, 0);
            vector_dup(UBC<float, L::offTopN2>(),  0.0f, 1, 1, 1, 8, 0);
            set_vector_mask(0ULL, ~0ULL); PipeBarrier<PIPE_V>();
        }
        vcmax(UBC<float, L::offTmp2>(), UBC<float, L::offTopMd>(), 1, 1, 1, 8, Order_t::VALUE_INDEX);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        ComputeMat64F32<L, L::offT2>(cnt);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        // Phase 3: Pick loop
        uint64_t mm = UBC<uint64_t, L::offTmp2>()[0];
        int32_t bvI = int32_t(uint32_t(mm)); uint64_t loc = mm >> 32;
        if (__builtin_expect(bvI <= 0 || uint32_t(bvI) <= minOk, 0)) {
            if (tFloor > epsBits && bvI > 0 && uint32_t(bvI) > epsBits) { meta[3] = 2u; meta[6] = t; return 2u; }
            meta[3] = 1u; return 1u;
        }
        int32_t stopI = int32_t((tCutB > minOk) ? tCutB : (minOk + 1u));
        uint32_t nBatch = 0u;
        if (t >= kEnd) { outI32[t] = int32_t(tIdx[loc]); meta[6] = K; return 0u; }
        PipeBarrier<PIPE_V>();
        mm = PickStepP3<float, uint32_t, L::offTopMd, L::offTopMdB, L::offMatDx, L::offTmp2, 8u, true, true>(loc, outI32, t, tIdx, bLoc, 0u);
        nBatch = 1u; ++t; bvI = int32_t(uint32_t(mm)); loc = mm >> 32;
        #pragma clang loop unroll(disable)
        while (bvI >= stopI) {
            if (t >= kEnd) { outI32[t] = int32_t(tIdx[loc]); meta[6] = K; return 0u; }
            mm = PickStepP3<float, uint32_t, L::offTopMdB, L::offTopMd, L::offMatDx, L::offTmp2, 8u, true, true>(loc, outI32, t, tIdx, bLoc, nBatch);
            ++nBatch; ++t; bvI = int32_t(uint32_t(mm)); loc = mm >> 32;
            if (bvI < stopI) break;
            if (t >= kEnd) { outI32[t] = int32_t(tIdx[loc]); meta[6] = K; return 0u; }
            mm = PickStepP3<float, uint32_t, L::offTopMd, L::offTopMdB, L::offMatDx, L::offTmp2, 8u, true, true>(loc, outI32, t, tIdx, bLoc, nBatch);
            ++nBatch; ++t; bvI = int32_t(uint32_t(mm)); loc = mm >> 32;
        }
        if (bvI >= int32_t(tCutB) && uint32_t(bvI) <= minOk) {
            if (tFloor > epsBits && bvI > 0 && uint32_t(bvI) > epsBits) { meta[3] = 2u; meta[6] = t; return 2u; }
            meta[3] = 1u; return 1u;
        }

        // Phase 4: 8-way + Reordered 4-way BatchUpdate (ZERO-BARRIER vmin at R_C>=8!)
        auto *tpN2 = UBC<float, L::offTopN2>();
        auto *tpM  = UBC<float, L::offTopMx>();
        uint32_t i = 0u;
        if constexpr (R_C <= 16u) {
            constexpr uint32_t stB = R_C * 256u;
            constexpr uint32_t T0 = L::offMatDx, T1 = T0+stB, T2 = T0+2u*stB, T3 = T0+3u*stB;
            constexpr uint32_t T4 = L::offT2,    T5 = T4+stB, T6 = T4+2u*stB, T7 = T4+3u*stB;
            constexpr uint32_t D0 = L::offMatDy, D2 = D0 + 2u*stB, R0 = L::offMatDx + 8192u, R1 = L::offT2 + 8192u;
            constexpr uint32_t D1 = (R_C <= 8u) ? (D0 + 8448u) : (D0 + stB);
            constexpr uint32_t D3 = (R_C <= 8u) ? (D0 + 8448u + stB) : (D0 + 3u*stB);
            static_assert(R_C > 8u || (R0 + stB <= L::offB1 && R1 + stB <= L::offMatBx), "P4 F32 R<=8");
            #pragma clang loop unroll(disable)
            for (; i + 8u <= nBatch; i += 8u) {
                auto *b64 = UBC<uint64_t, L::offBLoc>();
                uint64_t q0 = b64[i >> 2], q1 = b64[(i >> 2) + 1u];
                uint32_t l0, l1, l2, l3, l4, l5, l6, l7;
                UnpackBLoc4(q0, l0, l1, l2, l3); UnpackBLoc4(q1, l4, l5, l6, l7);
                Vop8F32<false, L::offMatDx, L::offT2, stB, L::offN2, r8>(tpN2,        l0, l1, l2, l3, l4, l5, l6, l7);
                if constexpr (R_C <= 8u) { if (i > 0u) vmin(UBC<float, L::offMd>(), UBC<float, L::offMd>(), UBC<float, R0>(), r8, 1, 1, 1, 8, 8, 8); }
                Vop8F32<true, L::offMatDx, L::offT2, stB, L::offPx, r8>(tpM,         l0, l1, l2, l3, l4, l5, l6, l7);
                if constexpr (R_C <= 8u) { if (i > 0u) vmin(UBC<float, L::offMd>(), UBC<float, L::offMd>(), UBC<float, R1>(), r8, 1, 1, 1, 8, 8, 8); }
                Vop8F32<true, L::offMatDx, L::offT2, stB, L::offPy, r8>(tpM + 64u,   l0, l1, l2, l3, l4, l5, l6, l7);
                Vop8F32<true, L::offMatDx, L::offT2, stB, L::offPz, r8>(tpM + 128u,  l0, l1, l2, l3, l4, l5, l6, l7);
                vmin(UBC<float, D0>(), UBC<float, T0>(), UBC<float, T4>(), r8, 1, 1, 1, 8, 8, 8);
                vmin(UBC<float, D1>(), UBC<float, T1>(), UBC<float, T5>(), r8, 1, 1, 1, 8, 8, 8);
                vmin(UBC<float, D2>(), UBC<float, T2>(), UBC<float, T6>(), r8, 1, 1, 1, 8, 8, 8);
                vmin(UBC<float, D3>(), UBC<float, T3>(), UBC<float, T7>(), r8, 1, 1, 1, 8, 8, 8);
                if constexpr (R_C <= 8u) {
                    vmin(UBC<float, R0>(), UBC<float, D0>(), UBC<float, D1>(), r8, 1, 1, 1, 8, 8, 8);
                    vmin(UBC<float, R1>(), UBC<float, D2>(), UBC<float, D3>(), r8, 1, 1, 1, 8, 8, 8);
                } else {
                    vmin(UBC<float, T0>(), UBC<float, D0>(), UBC<float, D1>(), r8, 1, 1, 1, 8, 8, 8);
                    vmin(UBC<float, T4>(), UBC<float, D2>(), UBC<float, D3>(), r8, 1, 1, 1, 8, 8, 8);
                    vmin(UBC<float, L::offMd>(), UBC<float, L::offMd>(), UBC<float, T0>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
                    vmin(UBC<float, L::offMd>(), UBC<float, L::offMd>(), UBC<float, T4>(), r8, 1, 1, 1, 8, 8, 8);
                }
            }
            if (i > 0u) {
                PipeBarrier<PIPE_V>();
                if constexpr (R_C <= 8u) {
                    vmin(UBC<float, L::offMd>(), UBC<float, L::offMd>(), UBC<float, R0>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
                    vmin(UBC<float, L::offMd>(), UBC<float, L::offMd>(), UBC<float, R1>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
                }
            }
        }
        {
            constexpr uint32_t st4 = R_C * 256u;
            constexpr uint32_t T0 = L::offMatDx, T1 = L::offMatDx + st4;
            constexpr uint32_t T2 = L::offT2,    T3 = L::offT2    + st4;
            #pragma clang loop unroll(disable)
            for (; i + 4u <= nBatch; i += 4u) {
                uint32_t l0, l1, l2, l3; UnpackBLoc4(UBC<uint64_t, L::offBLoc>()[i >> 2], l0, l1, l2, l3);
                Vop4F32<false, L::offMatDx, L::offT2, st4, L::offN2, r8>(tpN2,        l0, l1, l2, l3);
                Vop4F32<true,  L::offMatDx, L::offT2, st4, L::offPx, r8>(tpM,         l0, l1, l2, l3);
                Vop4F32<true,  L::offMatDx, L::offT2, st4, L::offPy, r8>(tpM + 64u,   l0, l1, l2, l3);
                Vop4F32<true,  L::offMatDx, L::offT2, st4, L::offPz, r8>(tpM + 128u,  l0, l1, l2, l3);
                if constexpr (R_C <= 16u) {
                    vmin(UBC<float, L::offMd>(), UBC<float, L::offMd>(), UBC<float, T0>(), r8, 1, 1, 1, 8, 8, 8);
                    vmin(UBC<float, T1>(), UBC<float, T1>(), UBC<float, T2>(), r8, 1, 1, 1, 8, 8, 8);
                    vmin(UBC<float, L::offMd>(), UBC<float, L::offMd>(), UBC<float, T3>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
                    vmin(UBC<float, L::offMd>(), UBC<float, L::offMd>(), UBC<float, T1>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
                } else {
                    vmin(UBC<float, T0>(), UBC<float, T0>(), UBC<float, T2>(), r8, 1, 1, 1, 8, 8, 8);
                    vmin(UBC<float, T1>(), UBC<float, T1>(), UBC<float, T3>(), r8, 1, 1, 1, 8, 8, 8);
                    vmin(UBC<float, T0>(), UBC<float, T0>(), UBC<float, T1>(), r8, 1, 1, 1, 8, 8, 8);
                    vmin(UBC<float, L::offMd>(), UBC<float, L::offMd>(), UBC<float, T0>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
                }
            }
            uint32_t rem = nBatch - i;
            if (rem == 3u) {
                uint32_t l0=bLoc[i], l1=bLoc[i+1], l2=bLoc[i+2];
                Vop3F32<false, L::offMatDx, L::offT2, st4, L::offN2, r8>(tpN2,        l0, l1, l2);
                Vop3F32<true,  L::offMatDx, L::offT2, st4, L::offPx, r8>(tpM,         l0, l1, l2);
                Vop3F32<true,  L::offMatDx, L::offT2, st4, L::offPy, r8>(tpM + 64u,   l0, l1, l2);
                Vop3F32<true,  L::offMatDx, L::offT2, st4, L::offPz, r8>(tpM + 128u,  l0, l1, l2); PipeBarrier<PIPE_V>();
                vmin(UBC<float, T0>(), UBC<float, T0>(), UBC<float, T2>(), r8, 1, 1, 1, 8, 8, 8);
                vmin(UBC<float, L::offMd>(), UBC<float, L::offMd>(), UBC<float, T1>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
                vmin(UBC<float, L::offMd>(), UBC<float, L::offMd>(), UBC<float, T0>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
            } else if (rem == 2u) {
                uint32_t l0=bLoc[i], l1=bLoc[i+1];
                constexpr uint8_t r2 = (R_C == 8u) ? 11u : r8;
                float c0=tpN2[l0], c1=tpN2[l1], x0=tpM[l0], x1=tpM[l1];
                vadds(UBC<float, T0>(), UBC<float, L::offN2>(), c0, r2, 1, 1, 8, 8);
                vadds(UBC<float, T2>(), UBC<float, L::offN2>(), c1, r2, 1, 1, 8, 8);
                vaxpy(UBC<float, T0>(), UBC<float, L::offPx>(), x0, r2, 1, 1, 8, 8);
                vaxpy(UBC<float, T2>(), UBC<float, L::offPx>(), x1, r2, 1, 1, 8, 8);
                float y0=tpM[64u+l0], y1=tpM[64u+l1], z0=tpM[128u+l0], z1=tpM[128u+l1];
                vaxpy(UBC<float, T0>(), UBC<float, L::offPy>(), y0, r2, 1, 1, 8, 8);
                vaxpy(UBC<float, T2>(), UBC<float, L::offPy>(), y1, r2, 1, 1, 8, 8);
                vaxpy(UBC<float, T0>(), UBC<float, L::offPz>(), z0, r2, 1, 1, 8, 8);
                vaxpy(UBC<float, T2>(), UBC<float, L::offPz>(), z1, r2, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
                vmin(UBC<float, T0>(), UBC<float, T0>(), UBC<float, T2>(), (R_C == 8u) ? uint8_t(13u) : r8, 1, 1, 1, 8, 8, 8);
                if constexpr (R_C != 8u) PipeBarrier<PIPE_V>();
                vmin(UBC<float, L::offMd>(), UBC<float, L::offMd>(), UBC<float, T0>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
            } else if (rem == 1u) {
                uint32_t l0 = bLoc[i];
                float c0 = tpN2[l0], x0 = tpM[l0], y0 = tpM[64u+l0], z0 = tpM[128u+l0];
                DistUpdateSingleF32<L, R_C, T0, T2>(c0, x0, y0, z0);
            }
        }

        int32_t mv = 0; uint64_t dummyLoc = 0ULL; ReduceStageMaxF32<R_C, L::offMd, L::offB1, L::offTmp2>(mv, dummyLoc, false);
        curMaxB = (mv <= 0) ? 0u : uint32_t(mv);
    }
    meta[5] = curMaxB; meta[6] = t; *UBC<float, L::offMeta + 8u>() = alpha;
    return 0u;
}

template <uint32_t N, uint32_t R_C, uint32_t MIN_CNT, uint32_t TGT_CNT = 58u>
static __aicore__ __attribute__((noinline)) uint32_t RunPruneStageF32(uint32_t K, uint32_t stopT) {
    icache_preload(6);
    return RunPruneStageF32_Body<N, R_C, MIN_CNT, TGT_CNT>(K, stopT);
}


template <uint32_t N>
__aicore__ __attribute__((always_inline)) inline void ExactRecoveryBig_Cold(uint32_t nAct, uint32_t K) {
    using L = LPruneBigF32<N>;
    fps_cold::ExactRecoveryF32_Cold(nAct, K, N, 1u, L::offMd, L::offPx, L::offPy, L::offPz,
        L::offMatDx, L::offMatDx + L::vecBytes, L::offT2, L::offB1, L::offTmp2, L::offOut, L::offRaw, L::offPat);
}

template <uint32_t N, uint32_t SRC_MD, uint32_t DST_MD>
__aicore__ __attribute__((always_inline)) inline void StepWarmPP_F32(
        uint32_t t, uint64_t &sel, int32_t &bvI, __ubuf__ const uint64_t *t64) {
    using L = LPruneBigF32<N>;
    constexpr uint32_t vg = (N == 512u) ? 22u : ((N == 1024u) ? 28u : 32u);
    fps_prol::StepDistN2F32PP<L, N, L::R_WARM, vg, L::offMatDx, SRC_MD, DST_MD>(t, sel, bvI, UBC<int32_t, L::offOut>(), t64);
}

template <uint32_t N>
__aicore__ __attribute__((always_inline)) inline uint32_t FinishStream_Cold(uint32_t tStart, uint32_t tDone, uint32_t K, uint32_t epsBits) {
    using L = LPruneBigF32<N>;
    return fps_cold::ResumeAndFinishF32_Cold(N, K, N, tStart, tDone, epsBits, 0u,
        L::offMd, L::offPx, L::offPy, L::offPz, L::offN2, L::offMatDx, L::offT2, L::offB1, L::offTmp2, L::offOut, L::offRaw, L::offPat);
}

template <uint32_t N>
__aicore__ __attribute__((always_inline)) inline uint32_t ResumeFromFloor_Cold(uint32_t nAct, uint32_t K, uint32_t epsBits) {
    using L = LPruneBigF32<N>;
    const uint32_t tDone = UBC<uint32_t, L::offMeta>()[6];
    return fps_cold::ResumeAndFinishF32_Cold(nAct, K, N, 1u, tDone, epsBits, 1u,
        L::offMd, L::offPx, L::offPy, L::offPz, L::offN2, L::offMatDx, L::offT2, L::offB1, L::offTmp2, L::offOut, L::offRaw, L::offPat);
}

template <uint32_t N>
__aicore__ __attribute__((always_inline)) inline void RunPruneFullTile(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    icache_preload((N == 512u) ? 6 : ((N == 1024u) ? 6 : 9));
    using L = LPruneBigF32<N>;
    constexpr uint32_t vg = (N == 512u) ? 22u : ((N == 1024u) ? 28u : 32u);
    constexpr uint32_t T0 = L::offMatDx, T3 = L::offT2 + L::padBytes;
    uint32_t nAct = 0u, K = 0u; float p0x, p0y, p0z, n2_0;
    (void)fps_prol::LoadDeinterleaveN2F32<L, N, L::offIdxCur, L::R_WARM, L::offMd, L::offMdB, T0, L::offMatDz, L::offMatDy + 256u, T3, 6u, false>(
        points, idx, tiling, nAct, K, p0x, p0y, p0z, n2_0);
    int32_t bvI = 0; uint64_t blk8 = 0ULL;
    fps_prol::Step0DistF32<L, N, L::R_WARM, vg, L::offMd>(nAct, p0x, p0y, p0z, n2_0, bvI, blk8);
    auto *t64 = UBC<uint64_t, L::offTmp2>();
    if (__builtin_expect(bvI <= 0, 0)) { for (uint32_t q = 0u; q < (K >> 1); ++q) UBC<uint64_t, L::offOut>()[q] = 0ULL; goto emit_prunebig; }
    {
        uint32_t bvU = uint32_t(bvI), n2_0_bits = F32ToU32(n2_0);
        if (__builtin_expect(bvU >= 0x7149F2CAu || bvU <= (21u << 23) || n2_0_bits > bvU + (4u << 23), 0)) { ExactRecoveryBig_Cold<N>(nAct, K); goto emit_prunebig; }
        uint32_t epsBits = bvU - (19u << 23);
        uint64_t sel = Leaf8CMOV_Off(L::offMd, blk8, bvU);

        using Cfg = PruneCfgF32<N>;
        const uint32_t warmT = (N == 512u)
            ? ((K > 21u) ? ((K - 19u) | 1u) : 1u)
            : ((K > 64u) ? Cfg::WARM_T_LARGE : ((K - 19u) | 1u));
        #pragma clang loop unroll(disable)
        for (uint32_t t = 1u; t < warmT; t += 2u) {
            StepWarmPP_F32<N, L::offMd, L::offMdB>(t,      sel, bvI, t64);
            StepWarmPP_F32<N, L::offMdB, L::offMd>(t + 1u, sel, bvI, t64);
        }
        if (__builtin_expect(bvI <= 0 || uint32_t(bvI) <= epsBits, 0)) { ExactRecoveryBig_Cold<N>(nAct, K); goto emit_prunebig; }
        if constexpr (N == 512u) {
            // Ultra-lean ONE-SHOT Mat64 for N=512 (warmT=(K-19)|1, initAlpha=0.62, minCnt=54, ZERO Phase 4!)
            float curMax = U32ToF32(uint32_t(bvI));
            float lo = 0.0f, hi = curMax, tCut = curMax * 0.70f;
            float bestHi = curMax; uint32_t bestHiOk = 0u, cnt = 0u;
            set_vector_mask(0ULL, ~0ULL);
            #pragma clang loop unroll(disable)
            for (uint32_t iter = 0u; iter < 5u; ++iter) {
                cnt = ProbeMask<float, L, 8u>(tCut, 512u, false);
                if (cnt >= 54u && cnt <= 64u) { bestHi = tCut; bestHiOk = 1u; break; }
                if (cnt > 64u) {
                    lo = tCut;
                    if (iter == 4u || tCut >= curMax) break;
                    float frac = ClampF(1.0f - 60.0f / float(static_cast<int32_t>(cnt)), 0.20f, 0.72f);
                    float nxt = tCut + (hi - tCut) * frac;
                    tCut = (nxt > tCut) ? nxt : curMax;
                } else {
                    if (cnt > 0u) { bestHi = tCut; bestHiOk = 1u; }
                    if (cnt >= 46u && iter >= 1u) break;
                    if (cnt >= 24u && iter >= 2u) break;
                    hi = tCut;
                    if (lo > 0.0f) tCut = 0.5f * (lo + tCut);
                    else tCut = tCut * ClampF(0.80f + 0.14f * (float(static_cast<int32_t>(cnt)) * 0.020833f), 0.80f, 0.94f);
                    if (tCut <= 0.0f) { tCut = 0.0f; break; }
                }
            }
            if (cnt > 64u && bestHiOk != 0u) { tCut = bestHi; cnt = ProbeMask<float, L, 8u>(tCut, 512u, false); }
            if (__builtin_expect(cnt == 0u || cnt > 64u, 0)) { ExactRecoveryBig_Cold<512u>(nAct, K); goto emit_prunebig; }
            uint32_t tCutB = F32ToU32(tCut);

            SetMaskCount(); set_vector_mask(0ULL, 512ULL);
            auto *m32 = UBC<uint32_t, L::offMask>();
            vreducev2(UBC<uint32_t, L::offTmpIdx>(), UBC<uint32_t, L::offIdxCur>(), m32, 1, 1, 0, 8, 0);
            vreducev2(UBC<uint32_t, L::offTopPx>(),  UBC<uint32_t, L::offPx>(),     m32, 1, 1, 0, 8, 1);
            vreducev2(UBC<uint32_t, L::offTopPy>(),  UBC<uint32_t, L::offPy>(),     m32, 1, 1, 0, 8, 1);
            vreducev2(UBC<uint32_t, L::offTopPz>(),  UBC<uint32_t, L::offPz>(),     m32, 1, 1, 0, 8, 1);
            vreducev2(UBC<uint32_t, L::offTopN2>(),  UBC<uint32_t, L::offN2>(),     m32, 1, 1, 0, 8, 1);
            vreducev2(UBC<uint32_t, L::offTopMd>(),  UBC<uint32_t, L::offMd>(),     m32, 1, 1, 0, 8, 1);
            SetMaskNorm(); set_vector_mask(0ULL, ~0ULL); PipeBarrier<PIPE_V>();
            if (cnt < 64u) {
                set_vector_mask(0ULL, ~((1ULL << cnt) - 1ULL));
                vector_dup(UBC<float, L::offTopMd>(), -1.0f, 1, 1, 1, 8, 0);
                vector_dup(UBC<float, L::offTopPx>(),  0.0f, 1, 1, 1, 8, 0);
                vector_dup(UBC<float, L::offTopPy>(),  0.0f, 1, 1, 1, 8, 0);
                vector_dup(UBC<float, L::offTopPz>(),  0.0f, 1, 1, 1, 8, 0);
                vector_dup(UBC<float, L::offTopN2>(),  0.0f, 1, 1, 1, 8, 0);
                set_vector_mask(0ULL, ~0ULL); PipeBarrier<PIPE_V>();
            }
            vcmax(UBC<float, L::offTmp2>(), UBC<float, L::offTopMd>(), 1, 1, 1, 8, Order_t::VALUE_INDEX);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            ComputeMat64F32<L, L::offT2>(cnt);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            auto *outI32 = UBC<int32_t, L::offOut>();
            auto *tIdx = UBC<uint32_t, L::offTmpIdx>();
            uint64_t m0 = UBC<uint64_t, L::offTmp2>()[0];
            int32_t bv = int32_t(uint32_t(m0)); uint64_t loc = m0 >> 32;
            if (__builtin_expect(bv <= 0 || uint32_t(bv) <= epsBits, 0)) { ExactRecoveryBig_Cold<512u>(nAct, K); goto emit_prunebig; }
            int32_t stopI = int32_t((tCutB > epsBits) ? tCutB : (epsBits + 1u));
            uint32_t t = warmT;
            if (t + 1u >= K) { outI32[K - 1u] = int32_t(tIdx[loc]); goto emit_prunebig; }
            PipeBarrier<PIPE_V>();
            m0 = PickStepP3<float, uint32_t, L::offTopMd, L::offTopMdB, L::offMatDx, L::offTmp2, 8u, true, false>(loc, outI32, t, tIdx, nullptr, 0u);
            ++t; bv = int32_t(uint32_t(m0)); loc = m0 >> 32;
            #pragma clang loop unroll(disable)
            while (bv >= stopI) {
                if (t + 1u >= K) { outI32[K - 1u] = int32_t(tIdx[loc]); goto emit_prunebig; }
                m0 = PickStepP3<float, uint32_t, L::offTopMdB, L::offTopMd, L::offMatDx, L::offTmp2, 8u, true, false>(loc, outI32, t, tIdx, nullptr, 0u);
                ++t; bv = int32_t(uint32_t(m0)); loc = m0 >> 32;
                if (bv < stopI) break;
                if (t + 1u >= K) { outI32[K - 1u] = int32_t(tIdx[loc]); goto emit_prunebig; }
                m0 = PickStepP3<float, uint32_t, L::offTopMd, L::offTopMdB, L::offMatDx, L::offTmp2, 8u, true, false>(loc, outI32, t, tIdx, nullptr, 0u);
                ++t; bv = int32_t(uint32_t(m0)); loc = m0 >> 32;
            }
            if (__builtin_expect(bv >= int32_t(tCutB) && uint32_t(bv) <= epsBits, 0)) { ExactRecoveryBig_Cold<512u>(nAct, K); goto emit_prunebig; }
            if (FinishStream_Cold<512u>(warmT, t, K, epsBits) != 0u) { ExactRecoveryBig_Cold<512u>(nAct, K); goto emit_prunebig; }
        } else {
        auto *meta = UBC<uint32_t, L::offMeta>();
        meta[0] = epsBits; meta[1] = N; meta[3] = 0u; meta[4] = 0u; meta[5] = uint32_t(bvI); meta[6] = warmT; meta[7] = 0u;
        *UBC<float, L::offMeta + 8u>()  = Cfg::INIT_ALPHA;
        *UBC<float, L::offMeta + 32u>() = Cfg::SHR0_INIT;
        if (ShrinkCandidateSet<float, L, 0u>(L::R) != 0u) {
            uint32_t rc = 0u;
            if constexpr (!Cfg::TWO_STAGE) {
                rc = RunPruneStageF32_Body<N, (L::R >> 1), Cfg::MIN_CNT, Cfg::TGT_CNT>(K, K);
            } else {
                const uint32_t mid2 = (K > 88u) ? Cfg::MID2_T : K;
                rc = RunPruneStageF32<N, (L::R >> 1), Cfg::MIN_CNT, Cfg::TGT_CNT>(K, mid2);
                if (rc == 0u && meta[6] < K) {
                    *UBC<float, L::offMeta + 32u>() = 0.0f;
                    if (ShrinkCandidateSet<float, L, 0u>(L::R >> 1) != 0u) {
                        rc = RunPruneStageF32<N, (L::R >> 2), Cfg::MIN_CNT, Cfg::TGT_CNT>(K, K);
                    } else {
                        rc = RunPruneStageF32<N, (L::R >> 1), Cfg::MIN_CNT, Cfg::TGT_CNT>(K, K);
                    }
                }
            }
            if (__builtin_expect(rc != 0u, 0)) {
                if (rc != 2u || ResumeFromFloor_Cold<N>(nAct, K, epsBits) != 0u) { ExactRecoveryBig_Cold<N>(nAct, K); }
                goto emit_prunebig;
            }
        } else {
            if (FinishStream_Cold<N>(warmT, warmT, K, epsBits) != 0u) { ExactRecoveryBig_Cold<N>(nAct, K); goto emit_prunebig; }
        }
        }
    }
emit_prunebig:
    Fence<HardEvent::S_MTE3>();
    auto *bIdxOut = reinterpret_cast<__gm__ int32_t *>(static_cast<uintptr_t>(UBC<uint64_t, L::offMeta>()[6]));
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(bIdxOut), UBC<void, L::offOut>(), 0, 1, (K * 4u) >> 5, 0, 0);
}

} // namespace fps_prune_f32

namespace fps_stream_f16 {
using namespace AscendC;
using namespace fps_common;

template <uint32_t N>
struct LStreamF16 {
    static constexpr uint32_t R     = N / 128u;
    static constexpr uint32_t halfN = N >> 1;
    // Bank 0 [0..64KB)
    static constexpr uint32_t offOut  = 0u;
    static constexpr uint32_t offTmp2 = 512u;
    static constexpr uint32_t offMeta = 768u;
    static constexpr uint32_t offMdA  = 1024u;  // 6KB BG0
    static constexpr uint32_t offPx   = 8192u;  // 4KB B0 BG0
    static constexpr uint32_t offPy   = 12544u; // 4KB B0 BG1!
    static constexpr uint32_t offPz   = 16640u; // 4KB B0 BG1!
    static constexpr uint32_t offPat  = 20736u; // 2KB
    static constexpr uint32_t offSum  = 22784u; // 4KB B0 BG1!
    // Bank 1 [64KB..128KB)
    static constexpr uint32_t offDx   = 65792u; // 4KB B1 BG1
    static constexpr uint32_t offB1   = 74496u; // 1KB
    static constexpr uint32_t offRaw  = 75776u; // 6KB
    // Bank 2 [128KB..192KB)
    static constexpr uint32_t offMdB  = 131072u;// 6KB B2 BG0
    static constexpr uint32_t offDy   = 137216u;// 4KB B2 BG0
    static constexpr uint32_t offDz   = 141312u;// 4KB B2 BG0!
};

template <uint32_t N, uint32_t SRC_MD, uint32_t DST_MD>
__aicore__ __attribute__((always_inline)) inline void StepStreamSmallF16PP(
        uint32_t t, uint64_t &sel, __ubuf__ const half *raw, __ubuf__ int32_t *outI, __ubuf__ const uint64_t *t64) {
    using L = LStreamF16<N>; uint32_t bv = 0u;
    fps_prol::StepDistF16PP<L, N, L::offDx, L::offDy, L::offDz, L::offSum, SRC_MD, DST_MD, false>(t, sel, bv, raw, outI, t64);
}

template <uint32_t N>
__aicore__ __attribute__((always_inline)) inline void RunStreamSmallF16(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    icache_preload(3);
    using L = LStreamF16<N>;
    constexpr uint32_t EARLY_PTS = (N == 512u) ? 128u : 512u;
    uint32_t nAct = 0u, K = 0u;
    __gm__ int32_t *bIdx = fps_prol::LoadAndNegateF16<L, N, EARLY_PTS, 0u, true, true, 0xFFFFFFFFu>(points, idx, tiling, nAct, K);
    uint32_t bv = 0u; uint64_t sel64 = 0ULL;
    fps_prol::Step0DistF16<N, L::offPx, L::offPy, L::offPz, L::offDx, L::offDy, L::offDz, L::offSum, L::offMdA, L::offTmp2, L::offOut, L::offRaw>(nAct, bv, sel64);
    auto *raw = UBC<half, L::offRaw>(); auto *outI = UBC<int32_t, L::offOut>(); auto *t64 = UBC<uint64_t, L::offTmp2>();
    uint64_t sel = sel64;
    if (__builtin_expect((bv & 0x8000u) != 0u || (bv & 0x7FFFu) == 0u, 0)) {
        for (uint32_t q = 0u; q < (K >> 1); ++q) UBC<uint64_t, L::offOut>()[q] = 0ULL;
        Fence<HardEvent::S_MTE3>();
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(bIdx), UBC<void, L::offOut>(), 0, 1, (K * 4u) >> 5, 0, 0);
        return;
    }
    const uint32_t kEnd = K - 1u;
    #pragma clang loop unroll(disable)
    for (uint32_t t = 1u; t < kEnd; t += 2u) {
        StepStreamSmallF16PP<N, L::offMdA, L::offMdB>(t,      sel, raw, outI, t64);
        StepStreamSmallF16PP<N, L::offMdB, L::offMdA>(t + 1u, sel, raw, outI, t64);
    }
    outI[kEnd] = int32_t(sel);
    Fence<HardEvent::S_MTE3>();
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(bIdx), UBC<void, L::offOut>(), 0, 1, (K * 4u) >> 5, 0, 0);
}

struct LStreamTile2048F16 {
    static constexpr uint32_t offOut     = 0u;
    static constexpr uint32_t offTmp2    = 256u;
    static constexpr uint32_t offMeta    = 512u;
    static constexpr uint32_t offMdA     = 1024u;  // 6KB BG0
    static constexpr uint32_t offPx      = 8192u;  // 4KB BG0
    static constexpr uint32_t offPy      = 12544u; // 4KB BG1
    static constexpr uint32_t offPz      = 16896u; // 4KB BG0! (fixes BG1+BG1 with offT2=B2 BG1!)
    static constexpr uint32_t offMask    = 20992u; // 512B
    static constexpr uint32_t offIdxId   = 21504u; // 4KB
    static constexpr uint32_t offTopIdx  = 25600u; // 4KB
    static constexpr uint32_t offTopMdA  = 29696u; // 4KB BG0
    static constexpr uint32_t offTopPx   = 33792u; // 2KB BG0
    static constexpr uint32_t offTopPy   = 36096u; // 2KB BG1
    static constexpr uint32_t offTopPz   = 38400u; // 2KB BG0! (38400+2048 == 40448 == offPat!)
    static constexpr uint32_t offPat     = 40448u; // 1KB
    static constexpr uint32_t offSum     = 41472u; // 4KB Bank 0 BG0

    static constexpr uint32_t offT0      = 65792u; // Bank 1 4KB BG1
    static constexpr uint32_t offB1      = 74496u; // Bank 1 1KB
    static constexpr uint32_t offRaw     = 75776u; // Bank 1 12KB

    static constexpr uint32_t offMdB     = 131072u;// Bank 2 6KB BG0
    static constexpr uint32_t offT1      = 137216u;// Bank 2 4KB BG0
    static constexpr uint32_t offTopMdB  = 141312u;// Bank 2 4KB BG0
    static constexpr uint32_t offT2      = 145664u;// Bank 2 4KB BG1
    static constexpr uint32_t offTopCx   = 150016u;// Bank 2 2KB (+x 1-hop)
    static constexpr uint32_t offTopCy   = 152064u;// Bank 2 2KB
    static constexpr uint32_t offTopCz   = 154112u;// Bank 2 2KB
};

template <uint32_t SRC_MD, uint32_t DST_MD>
__aicore__ __attribute__((always_inline)) inline void Step2048F16PP(
        uint32_t t, uint64_t &sel, uint32_t &bv, __ubuf__ const half *raw, __ubuf__ int32_t *outI, __ubuf__ const uint64_t *t64) {
    using L = LStreamTile2048F16;
    fps_prol::StepDistF16PP<L, 2048u, L::offT0, L::offT1, L::offT2, L::offSum, SRC_MD, DST_MD, true>(t, sel, bv, raw, outI, t64);
}

template <uint32_t SHRINK_T>
__aicore__ __attribute__((always_inline)) inline void RunStreamTile2048F16(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    (void)SHRINK_T;
    icache_preload(4);
    using L = LStreamTile2048F16;
    uint32_t nAct = 0u, K = 0u;
    __gm__ int32_t *bIdxOut = fps_prol::LoadAndNegateF16<L, 2048u, 512u, 0u, false, true, 0xFFFFFFFFu>(points, idx, tiling, nAct, K);
    uint32_t bv = 0u; uint64_t sel = 0ULL;
    fps_prol::Step0DistF16<2048u, L::offPx, L::offPy, L::offPz, L::offT0, L::offT1, L::offT2, L::offSum, L::offMdA, L::offTmp2, L::offOut, L::offRaw>(nAct, bv, sel);
    auto *raw = UBC<half, L::offRaw>(); auto *outI = UBC<int32_t, L::offOut>(); auto *t64 = UBC<uint64_t, L::offTmp2>();
    if (__builtin_expect((bv & 0x8000u) != 0u || (bv & 0x7FFFu) == 0u, 0)) {
        for (uint32_t q = 0u; q < (K >> 1); ++q) UBC<uint64_t, L::offOut>()[q] = 0ULL;
        goto emit_s2048f16;
    }
    {
        const uint32_t kEnd = K - 1u;
        uint32_t t = 1u;
        #pragma clang loop unroll(disable)
        for (; t + 1u < kEnd; t += 2u) {
            Step2048F16PP<L::offMdA, L::offMdB>(t,      sel, bv, raw, outI, t64);
            Step2048F16PP<L::offMdB, L::offMdA>(t + 1u, sel, bv, raw, outI, t64);
        }
        if (t < kEnd) Step2048F16PP<L::offMdA, L::offMdB>(t, sel, bv, raw, outI, t64);
        outI[kEnd] = int32_t(sel);
    }
emit_s2048f16:
    Fence<HardEvent::S_MTE3>();
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(bIdxOut), UBC<void, L::offOut>(), 0, 1, (K * 4u) >> 5, 0, 0);
}

} // namespace fps_stream_f16

namespace fps_prune_f16 {
using namespace AscendC;
using namespace fps_common;

template <uint32_t R_C>
__aicore__ __attribute__((always_inline)) inline uint32_t PopcountMaskF16(__ubuf__ const uint64_t *m64) {
    return PopcountMask64<R_C * 2u>(m64);
}

template <uint32_t TILE_N>
struct PruneCfgF16 {
    static constexpr uint32_t WARM_T_LARGE = (TILE_N <= 1024u) ? 43u : 43u;
    static constexpr uint32_t DST_R1       = (TILE_N <= 1024u) ? 5u  : 8u;
    static constexpr uint32_t DST_R2       = 4u;
    static constexpr uint32_t MIN_CNT      = (TILE_N <= 1024u) ? 96u : 92u;
    static constexpr uint32_t TGT_CNT      = (TILE_N <= 1024u) ? 118u : 116u;
    static constexpr float    INIT_ALPHA   = (TILE_N <= 1024u) ? 0.62f : 0.68f;
    static constexpr float    SHR0_INIT    = (TILE_N <= 1024u) ? 0.305f : 0.34f;
    static constexpr bool     TWO_STAGE    = (TILE_N > 1024u);
    static constexpr uint32_t MID2_T       = 64u;
};

template <uint32_t DST, uint32_t ST, uint32_t SRC, uint8_t R8>
__aicore__ __attribute__((always_inline)) inline void VaddsNF16(__ubuf__ const half *tp, uint32_t l0, uint32_t l1, uint32_t l2) {
    half v0=tp[l0], v1=tp[l1], v2=tp[l2];
    vadds(UBC<half, DST+0u*ST>(), UBC<half, SRC>(), v0, R8, 1, 1, 8, 8); vadds(UBC<half, DST+1u*ST>(), UBC<half, SRC>(), v1, R8, 1, 1, 8, 8);
    vadds(UBC<half, DST+2u*ST>(), UBC<half, SRC>(), v2, R8, 1, 1, 8, 8);
}
template <uint32_t DST, uint32_t ST, uint32_t SRC, uint8_t R8>
__aicore__ __attribute__((always_inline)) inline void VaddsNF16(__ubuf__ const half *tp, uint32_t l0, uint32_t l1, uint32_t l2, uint32_t l3) {
    half v0=tp[l0], v1=tp[l1], v2=tp[l2], v3=tp[l3];
    vadds(UBC<half, DST+0u*ST>(), UBC<half, SRC>(), v0, R8, 1, 1, 8, 8); vadds(UBC<half, DST+1u*ST>(), UBC<half, SRC>(), v1, R8, 1, 1, 8, 8);
    vadds(UBC<half, DST+2u*ST>(), UBC<half, SRC>(), v2, R8, 1, 1, 8, 8); vadds(UBC<half, DST+3u*ST>(), UBC<half, SRC>(), v3, R8, 1, 1, 8, 8);
}
template <uint32_t DST, uint32_t ST, uint32_t SRC, uint8_t R8>
__aicore__ __attribute__((always_inline)) inline void VaddsNF16(__ubuf__ const half *tp, uint32_t l0, uint32_t l1, uint32_t l2, uint32_t l3, uint32_t l4, uint32_t l5, uint32_t l6, uint32_t l7) {
    half v0=tp[l0], v1=tp[l1], v2=tp[l2], v3=tp[l3], v4=tp[l4], v5=tp[l5], v6=tp[l6], v7=tp[l7];
    vadds(UBC<half, DST+0u*ST>(), UBC<half, SRC>(), v0, R8, 1, 1, 8, 8); vadds(UBC<half, DST+1u*ST>(), UBC<half, SRC>(), v1, R8, 1, 1, 8, 8);
    vadds(UBC<half, DST+2u*ST>(), UBC<half, SRC>(), v2, R8, 1, 1, 8, 8); vadds(UBC<half, DST+3u*ST>(), UBC<half, SRC>(), v3, R8, 1, 1, 8, 8);
    vadds(UBC<half, DST+4u*ST>(), UBC<half, SRC>(), v4, R8, 1, 1, 8, 8); vadds(UBC<half, DST+5u*ST>(), UBC<half, SRC>(), v5, R8, 1, 1, 8, 8);
    vadds(UBC<half, DST+6u*ST>(), UBC<half, SRC>(), v6, R8, 1, 1, 8, 8); vadds(UBC<half, DST+7u*ST>(), UBC<half, SRC>(), v7, R8, 1, 1, 8, 8);
}
template <uint32_t WAYS, uint32_t DST, uint32_t ST, uint8_t R8>
__aicore__ __attribute__((always_inline)) inline void VsqNF16() {
    #pragma unroll
    for (uint32_t k = 0u; k < WAYS; ++k) { auto *p = UBC<half, DST>() + k * (ST >> 1); vmul(p, p, p, R8, 1, 1, 1, 8, 8, 8); }
}
template <uint32_t WAYS, uint32_t DST, uint32_t S0, uint32_t S1, uint32_t ST, uint8_t R8>
__aicore__ __attribute__((always_inline)) inline void VaddNF16() {
    #pragma unroll
    for (uint32_t k = 0u; k < WAYS; ++k) {
        const uint32_t o = k * (ST >> 1);
        vadd(UBC<half, DST>() + o, UBC<half, S0>() + o, UBC<half, S1>() + o, R8, 1, 1, 1, 8, 8, 8);
    }
}

template <typename L>
__aicore__ __attribute__((always_inline)) inline void ComputeMat128F16(uint32_t cnt) {
    const uint8_t brRep = static_cast<uint8_t>((cnt + 7u) >> 3), c8 = static_cast<uint8_t>(cnt);
    vbrcb(UBC<uint16_t, L::offMatBx>(), UBC<uint16_t, L::offTopPx>(), 1, 8, brRep);
    vbrcb(UBC<uint16_t, L::offMatBy>(), UBC<uint16_t, L::offTopPy>(), 1, 8, brRep);
    vbrcb(UBC<uint16_t, L::offMatBz>(), UBC<uint16_t, L::offTopPz>(), 1, 8, brRep); if (__builtin_expect(cnt < 64u, 0)) PipeBarrier<PIPE_V>();
    vsub(UBC<half, L::offMatDx>(), UBC<half, L::offTopPx>(), UBC<half, L::offMatBx>(), c8, 1, 1, 0, 8, 0, 1);
    vsub(UBC<half, L::offMatDy>(), UBC<half, L::offTopPy>(), UBC<half, L::offMatBy>(), c8, 1, 1, 0, 8, 0, 1);
    if (__builtin_expect(cnt < 20u, 0)) PipeBarrier<PIPE_V>();
    vmul(UBC<half, L::offMatDx>(), UBC<half, L::offMatDx>(), UBC<half, L::offMatDx>(), c8, 1, 1, 1, 8, 8, 8);
    vmul(UBC<half, L::offMatDy>(), UBC<half, L::offMatDy>(), UBC<half, L::offMatDy>(), c8, 1, 1, 1, 8, 8, 8);
    if (__builtin_expect(cnt < 20u, 0)) PipeBarrier<PIPE_V>();
    vadd(UBC<half, L::offMatDz>(), UBC<half, L::offMatDx>(), UBC<half, L::offMatDy>(), c8, 1, 1, 1, 8, 8, 8);
    vsub(UBC<half, L::offMatDy + 256u>(), UBC<half, L::offTopPz>(), UBC<half, L::offMatBz>(), c8, 1, 1, 0, 8, 0, 1);
    if (__builtin_expect(cnt < 20u, 0)) PipeBarrier<PIPE_V>();
    vmul(UBC<half, L::offMatDy + 256u>(), UBC<half, L::offMatDy + 256u>(), UBC<half, L::offMatDy + 256u>(), c8, 1, 1, 1, 8, 8, 8);
    if (__builtin_expect(cnt < 20u, 0)) PipeBarrier<PIPE_V>();
    vadd(UBC<half, L::offMatDx>(), UBC<half, L::offMatDz>(), UBC<half, L::offMatDy + 256u>(), c8, 1, 1, 1, 8, 8, 8);
}

template <uint32_t N>
struct LM128F16 {
    static constexpr uint32_t R = N / 128u, vecB = N * 2u;
    static constexpr uint32_t padVecB = (vecB < 2048u) ? 2048u : vecB;
    static constexpr uint32_t mdB     = 6144u;
    static constexpr uint32_t offOut    = 0u;
    static constexpr uint32_t offTmp2   = 512u;
    static constexpr uint32_t offMeta   = 768u;
    static constexpr uint32_t offMd     = 1024u;
    static constexpr uint32_t offPx     = offMd + mdB;
    static constexpr uint32_t offPz     = offPx + padVecB + 256u;
    static constexpr uint32_t offIdxCur = offPz + padVecB + 256u;
    static constexpr uint32_t offTmpIdx = offIdxCur + vecB;
    static constexpr uint32_t offTopPx  = offTmpIdx + vecB;          // B0 BG0
    static constexpr uint32_t offMask   = offTopPx + 256u;
    static constexpr uint32_t offPat    = offMask  + 512u;
    static constexpr uint32_t offMatDy  = (offPat + 1024u + 511u) & ~511u; // B0 BG0
    static constexpr uint32_t offTopMdB = offMatDy;
    static constexpr uint32_t offSumW   = offMatDy + 256u;           // B0 BG1!

    static constexpr uint32_t offMatDx  = 65792u;                    // B1 BG1
    static constexpr uint32_t offB1     = 65792u + 32768u + 256u;
    static constexpr uint32_t offRaw    = offB1 + 512u;
    static constexpr uint32_t offTopPy  = ((offRaw + N * 6u + 255u) & ~511u) + 256u; // B1 BG1!
    static constexpr uint32_t offTopPz  = offTopPy + 256u;           // B1 BG0!
    static constexpr uint32_t offPy     = AlignBG1(offTopPz + 256u); // B1 BG1 -> 3-Bank Phase 4 VaddsNF16!

    static constexpr uint32_t offMatDz  = 131072u;                   // B2 BG0
    static constexpr uint32_t offMdB    = 131072u;
    static constexpr uint32_t offDzW    = 139264u;                   // B2 BG0
    static constexpr uint32_t offMatBx  = 164096u;                   // B2 BG1
    static constexpr uint32_t offMatBy  = 168192u;                   // B2 BG0
    static constexpr uint32_t offMatBz  = 172544u;                   // B2 BG1!
    static constexpr uint32_t offT1bg0  = 176640u;                   // B2 BG0
    static constexpr uint32_t offTopMd  = (offT1bg0 + 4096u + 511u) & ~511u;
    static constexpr uint32_t offTopCx  = offTopMd + 4096u;          // B2 contiguous Cx/Cy/Cz (IDLE during P4 VaddsNF16!)
    static constexpr uint32_t offTopCy  = offTopCx + 256u;
    static constexpr uint32_t offTopCz  = offTopCy + 256u;
    static constexpr uint32_t offBLoc   = offTopCz + 256u;
    static_assert(offMatDy + 256u + 32768u <= 65536u, "LM128 B0");
    static_assert(offPy + padVecB <= 131072u,         "LM128 B1");
    static_assert(offBLoc + 256u <= 196608u,          "LM128 B2");
};

template <uint32_t N>
__aicore__ __attribute__((always_inline)) inline void ExactRecoveryF16_Cold(uint32_t nAct, uint32_t K) {
    using L = LM128F16<N>;
    fps_cold::ExactRecoveryF16_Cold(nAct, K, N, L::offMd, L::offPx, L::offPy, L::offPz,
        L::offMatDx, L::offT1bg0, L::offMatDz, L::offTmp2, L::offOut, L::offRaw, L::offPat);
}

template <uint32_t N, uint32_t SRC_MD, uint32_t DST_MD>
__aicore__ __attribute__((always_inline)) inline void StepWarmPP_F16(
        uint32_t t, uint64_t &sel, uint32_t &bv, __ubuf__ const half *raw, __ubuf__ int32_t *outI, __ubuf__ const uint64_t *t64) {
    using L = LM128F16<N>;
    fps_prol::StepDistF16PP<L, N, L::offMatDx, L::offT1bg0, L::offDzW, L::offSumW, SRC_MD, DST_MD, false>(t, sel, bv, raw, outI, t64);
}

__aicore__ __attribute__((always_inline)) inline uint32_t FinishTail512F16_Cold(uint32_t wt, uint32_t t, uint32_t K) {
    using L = LM128F16<512u>;
    return fps_cold::ResumeAndFinishF16_Cold(512u, K, 512u, wt, t, 0u,
        L::offMd, L::offPx, L::offPy, L::offPz, L::offMatDx, L::offMatDy, L::offMatDz, L::offTmp2, L::offOut, L::offRaw, L::offPat);
}

__aicore__ __attribute__((always_inline)) inline void RunPrune512FullTile_F16(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    icache_preload(6);
    using L = LM128F16<512u>;
    static_assert(L::offPz + 512u * 2u + 5u * 256u <= L::offIdxCur, "p512 Pz pad5");
    uint32_t nAct = 0u, K = 0u;
    __gm__ int32_t *bIdxOut = fps_prol::LoadAndNegateF16<L, 512u, 128u, L::offIdxCur, true, false, 0xFFFFFFFFu>(points, idx, tiling, nAct, K);
    uint32_t bv = 0u; uint64_t sel = 0ULL;
    fps_prol::Step0DistF16<512u, L::offPx, L::offPy, L::offPz, L::offMatDx, L::offT1bg0, L::offDzW, L::offSumW, L::offMd, L::offTmp2, L::offOut, L::offRaw>(nAct, bv, sel);
    auto *raw = UBC<half, L::offRaw>(); auto *outI = UBC<int32_t, L::offOut>(); auto *t64 = UBC<uint64_t, L::offTmp2>();
    if (__builtin_expect((bv & 0x8000u) != 0u || (bv & 0x7FFFu) == 0u, 0)) {
        for (uint32_t q = 0u; q < (K >> 1); ++q) UBC<uint64_t, L::offOut>()[q] = 0ULL;
        goto emit_p512f16;
    }
    if (__builtin_expect(bv >= 0x7C00u, 0)) { ExactRecoveryF16_Cold<512u>(nAct, K); goto emit_p512f16; }
    {
        const uint32_t warmT = (K > 48u) ? ((K - 27u) | 1u) : ((K - 19u) | 1u);
        #pragma clang loop unroll(disable)
        for (uint32_t tw = 1u; tw < warmT; tw += 2u) {
            StepWarmPP_F16<512u, L::offMd, L::offMdB>(tw,      sel, bv, raw, outI, t64);
            StepWarmPP_F16<512u, L::offMdB, L::offMd>(tw + 1u, sel, bv, raw, outI, t64);
        }
        if (__builtin_expect((bv & 0x8000u) != 0u || (bv & 0x7FFFu) == 0u || bv >= 0x7C00u, 0)) { ExactRecoveryF16_Cold<512u>(nAct, K); goto emit_p512f16; }
        float curMax = float(U16ToF16(uint16_t(bv)));
        float lo = 0.0f, hi = curMax, tCut = curMax * 0.54f;
        float bestHi = curMax; uint32_t bestHiOk = 0u;
        half tCutH = static_cast<half>(tCut);
        uint32_t cnt = 0u;
        set_vector_mask(~0ULL, ~0ULL);
        #pragma clang loop unroll(disable)
        for (uint32_t iter = 0u; iter < 5u; ++iter) {
            tCutH = static_cast<half>(tCut);
            vcmpvs_ge(UBC<uint8_t, L::offMask>(), UBC<half, L::offMd>(), tCutH, 4, 1, 1, 8, 8);
            Fence<HardEvent::V_S>();
            cnt = PopcountMaskF16<4u>(UBC<uint64_t, L::offMask>());
            if (cnt >= 112u && cnt <= 128u) { bestHi = tCut; bestHiOk = 1u; break; }
            if (cnt > 128u) {
                lo = tCut;
                if (iter == 4u || tCut >= curMax) break;
                float frac = ClampF(1.0f - 122.0f / float(static_cast<int32_t>(cnt)), 0.22f, 0.74f);
                float nxt = tCut + (hi - tCut) * frac;
                tCut = (nxt > tCut) ? nxt : curMax;
            } else {
                if (cnt > 0u) { bestHi = tCut; bestHiOk = 1u; }
                if (cnt >= 104u && iter >= 1u) break;
                if (cnt >= 60u && iter >= 2u) break;
                hi = tCut;
                tCut = (lo > 0.0f) ? (0.5f * (lo + tCut)) : (tCut * 0.86f);
                if (tCut <= 0.0f) { tCut = 0.0f; break; }
            }
        }
        if (cnt > 128u && bestHiOk != 0u) {
            tCut = bestHi; tCutH = static_cast<half>(tCut);
            vcmpvs_ge(UBC<uint8_t, L::offMask>(), UBC<half, L::offMd>(), tCutH, 4, 1, 1, 8, 8);
            Fence<HardEvent::V_S>();
            cnt = PopcountMaskF16<4u>(UBC<uint64_t, L::offMask>());
        }
        if (__builtin_expect(cnt == 0u || cnt > 128u, 0)) { ExactRecoveryF16_Cold<512u>(nAct, K); goto emit_p512f16; }
        uint32_t tCutB = uint32_t(F16ToU16(tCutH));

        SetMaskCount(); set_vector_mask(0ULL, 512ULL);
        auto *m16 = UBC<uint16_t, L::offMask>();
        vreducev2(UBC<uint16_t, L::offTmpIdx>(), UBC<uint16_t, L::offIdxCur>(), m16, 1, 1, 0, 8, 1);
        vreducev2(UBC<uint16_t, L::offTopPx>(),  UBC<uint16_t, L::offPx>(),     m16, 1, 1, 0, 8, 1);
        vreducev2(UBC<uint16_t, L::offTopPy>(),  UBC<uint16_t, L::offPy>(),     m16, 1, 1, 0, 8, 1);
        vreducev2(UBC<uint16_t, L::offTopPz>(),  UBC<uint16_t, L::offPz>(),     m16, 1, 1, 0, 8, 1);
        vreducev2(UBC<uint16_t, L::offTopMd>(),  UBC<uint16_t, L::offMd>(),     m16, 1, 1, 0, 8, 1);
        SetMaskNorm(); set_vector_mask(~0ULL, ~0ULL); PipeBarrier<PIPE_V>();
        if (cnt < 128u) { PadTailMaskF16<L::offTopMd, L::offTopPx, L::offTopPy, L::offTopPz>(cnt); PipeBarrier<PIPE_V>(); }
        vcmax(UBC<half, L::offTmp2>(), UBC<half, L::offTopMd>(), 1, 1, 1, 8, Order_t::VALUE_INDEX);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        ComputeMat128F16<L>(cnt);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        auto *tIdx = UBC<uint16_t, L::offTmpIdx>();
        uint32_t mm0 = UBC<uint32_t, L::offTmp2>()[0];
        int32_t bk = int32_t(int16_t(uint16_t(mm0))); uint64_t loc = uint64_t(mm0 >> 16);
        uint64_t mm = 0ULL;
        if (__builtin_expect(bk <= 0 || bk >= 0x7C00, 0)) { ExactRecoveryF16_Cold<512u>(nAct, K); goto emit_p512f16; }
        int32_t stopK = int32_t(tCutB > 0u ? tCutB : 1u);
        uint32_t t = warmT;
        PipeBarrier<PIPE_V>();
        mm = PickStepP3<half, uint16_t, L::offTopMd, L::offTopMdB, L::offMatDx, L::offTmp2, 8u, true, false>(loc, outI, t, tIdx, nullptr, 0u);
        ++t; bk = int32_t(int16_t(uint16_t(mm))); loc = mm >> 32;
        #pragma clang loop unroll(disable)
        while (bk >= stopK) {
            if (t + 1u >= K) { outI[K - 1u] = int32_t(tIdx[loc]); goto emit_p512f16; }
            mm = PickStepP3<half, uint16_t, L::offTopMdB, L::offTopMd, L::offMatDx, L::offTmp2, 8u, true, false>(loc, outI, t, tIdx, nullptr, 0u);
            ++t; bk = int32_t(int16_t(uint16_t(mm))); loc = mm >> 32;
            if (bk < stopK) break;
            if (t + 1u >= K) { outI[K - 1u] = int32_t(tIdx[loc]); goto emit_p512f16; }
            mm = PickStepP3<half, uint16_t, L::offTopMd, L::offTopMdB, L::offMatDx, L::offTmp2, 8u, true, false>(loc, outI, t, tIdx, nullptr, 0u);
            ++t; bk = int32_t(int16_t(uint16_t(mm))); loc = mm >> 32;
        }
        if (FinishTail512F16_Cold(warmT, t, K) != 0u) { ExactRecoveryF16_Cold<512u>(nAct, K); goto emit_p512f16; }
    }
emit_p512f16:
    Fence<HardEvent::S_MTE3>();
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(bIdxOut), UBC<void, L::offOut>(), 0, 1, (K * 4u) >> 5, 0, 0);
}

template <uint32_t N, uint32_t R_C, uint32_t MIN_CNT, uint32_t TGT_CNT>
static __aicore__ __attribute__((noinline)) uint32_t RunPruneStageF16(uint32_t K, uint32_t stopT) {
    icache_preload(7);
    using L = LM128F16<N>;
    constexpr uint8_t r8 = static_cast<uint8_t>(R_C);
    const uint32_t kEnd = K - 1u;
    auto *meta = UBC<uint32_t, L::offMeta>();
    uint32_t curN = meta[1], tFloor = meta[4], curMaxB = meta[5], t = meta[6];
    half  tFloorH = (tFloor > 0u) ? U16ToF16(uint16_t(tFloor)) : static_cast<half>(0.0f);
    float tFloorF = float(tFloorH);
    float alpha = *UBC<float, L::offMeta + 8u>();
    auto *outI32 = UBC<int32_t, L::offOut>();
    auto *tIdx   = UBC<uint16_t, L::offTmpIdx>();
    auto *bLoc   = UBC<uint16_t, L::offBLoc>();
    uint32_t specOk = 0u, specCnt = 0u;
    float specCut = 0.0f;
    half specCutH = static_cast<half>(0.0f);

    #pragma clang loop unroll(disable)
    while (t < stopT) {
        if (__builtin_expect(int32_t(int16_t(uint16_t(curMaxB))) <= 0 || curMaxB >= 0x7C00u || (tFloor > 0u && curMaxB <= tFloor), 0)) {
            if constexpr (R_C > 6u) { if (specOk != 0u) { SetMaskNorm(); set_vector_mask(~0ULL, ~0ULL); } }
            if (tFloor > 0u && int32_t(int16_t(uint16_t(curMaxB))) > 0 && curMaxB < 0x7C00u) { meta[3] = 2u; meta[6] = t; return 2u; }
            meta[3] = 1u; return 1u;
        }
        constexpr uint32_t kTailF16 = (R_C <= 5u) ? 7u : 3u;
        if (stopT == K && t + kTailF16 >= K) {
            if constexpr (R_C > 6u) { if (specOk != 0u) { SetMaskNorm(); set_vector_mask(~0ULL, ~0ULL); } }
            auto *t64 = UBC<uint64_t, L::offTmp2>();
            auto *raw = UBC<half, L::offRaw>();
            #pragma clang loop unroll(disable)
            for (;;) {
                vcmax(UBC<half, L::offTmp2>(), UBC<half, L::offMd>(), r8, 1, 1, 8, Order_t::VALUE_INDEX);
                Fence<HardEvent::V_S>();
                uint32_t bvt = 0u; uint64_t loct = 0ULL; ReduceNonNegVcmaxF16<R_C>(t64, bvt, loct);
                if (__builtin_expect(int32_t(int16_t(uint16_t(bvt))) <= 0 || bvt >= 0x7C00u || (tFloor > 0u && bvt <= tFloor), 0)) {
                    if (tFloor > 0u && int32_t(int16_t(uint16_t(bvt))) > 0 && bvt < 0x7C00u) { meta[3] = 2u; meta[6] = t; return 2u; }
                    meta[3] = 1u; return 1u;
                }
                uint64_t g1 = uint64_t(UBC<uint16_t, L::offIdxCur>()[loct]);
                outI32[t] = int32_t(g1);
                if (++t >= K) { meta[6] = K; return 0u; }
                half cx = raw[g1 * 3ULL], cy = raw[g1 * 3ULL + 1ULL], cz = raw[g1 * 3ULL + 2ULL];
                DistUpdateSingleF16<L::offMatDx, L::offMatDy, L::offMatDz, L::offPx, L::offPy, L::offPz, L::offMd>(cx, cy, cz, r8);
            }
        }

        float curMax = float(U16ToF16(uint16_t(curMaxB)));
        uint32_t minC = MIN_CNT, tgtC = TGT_CNT;
        if (stopT == K && (K - t) <= 12u) {
            uint32_t want = (K - t) * 4u + 12u;
            if (want < minC) { minC = (want < 28u) ? 28u : want; tgtC = minC + 10u; if (tgtC > 118u) tgtC = 118u; }
        }
        float lo = tFloorF, hi = curMax, tCut = curMax * alpha;
        if (tCut < tFloorF) tCut = tFloorF;
        float bestHi = curMax; uint32_t bestHiOk = 0u, cnt = 0u, iter0 = 0u;
        uint32_t maskIsCount = 0u;
        half tCutH = static_cast<half>(tCut);
        if (specOk != 0u) {
            specOk = 0u;
            if constexpr (R_C > 6u) maskIsCount = 1u;
            if (specCnt <= 128u && (specCnt >= minC || (tFloor > 0u && specCut <= tFloorF))) {
                tCut = specCut; tCutH = specCutH; bestHi = specCut; bestHiOk = 1u; cnt = specCnt; iter0 = 6u;
            } else if (specCnt > 128u) {
                lo = specCut; cnt = specCnt;
                float frac = ClampF(1.0f - float(int32_t(tgtC)) / float(static_cast<int32_t>(specCnt)), 0.22f, 0.74f);
                float nxt = specCut + (hi - specCut) * frac;
                tCut = (nxt > specCut) ? nxt : curMax;
                iter0 = 1u;
            } else if (specCnt > 0u) {
                bestHi = specCut; bestHiOk = 1u; hi = specCut; cnt = specCnt;
                if (specCnt >= (minC > 24u ? minC - 24u : 16u)) { tCut = specCut; tCutH = specCutH; iter0 = 6u; }
                else {
                    float nxt = (lo > tFloorF) ? (0.5f * (lo + specCut)) : (specCut * 0.84f);
                    tCut = (nxt > tFloorF) ? nxt : tFloorF;
                    iter0 = 1u;
                }
            }
        }
        if constexpr (R_C <= 6u) { set_vector_mask(~0ULL, ~0ULL); }
        #pragma clang loop unroll(disable)
        for (uint32_t iter = iter0; iter < 6u; ++iter) {
            tCutH = (tFloor > 0u && tCut <= tFloorF) ? tFloorH : static_cast<half>(tCut);
            cnt = ProbeMask<half, L, R_C>(tCutH, curN, maskIsCount != 0u); if constexpr (R_C > 6u) maskIsCount = 1u;
            if (cnt <= 128u && (cnt >= minC || (tFloor > 0u && tCut <= tFloorF))) { bestHi = tCut; bestHiOk = 1u; break; }
            if (cnt > 128u) {
                lo = tCut;
                if (iter == 5u || tCut >= curMax) break;
                float frac = ClampF(1.0f - float(int32_t(tgtC)) / float(static_cast<int32_t>(cnt)), 0.22f, 0.74f);
                float nxt = tCut + (hi - tCut) * frac;
                tCut = (nxt > tCut) ? nxt : curMax;
            } else {
                if (cnt > 0u) { bestHi = tCut; bestHiOk = 1u; }
                if (cnt >= (minC > 24u ? minC - 24u : 16u) && iter >= 1u) break;
                if (cnt >= 32u && iter >= 2u) break;
                hi = tCut;
                float nxt = (lo > tFloorF) ? (0.5f * (lo + tCut)) : (tCut * 0.84f);
                tCut = (nxt > tFloorF) ? nxt : tFloorF;
                if (tCut <= 0.0f) { if (maskIsCount != 0u) { SetMaskNorm(); set_vector_mask(~0ULL, ~0ULL); } meta[3] = 1u; return 1u; }
            }
        }
        if (cnt > 128u && bestHiOk != 0u) {
            tCut = bestHi; tCutH = (tFloor > 0u && tCut <= tFloorF) ? tFloorH : static_cast<half>(tCut);
            cnt = ProbeMask<half, L, R_C>(tCutH, curN, maskIsCount != 0u); if constexpr (R_C > 6u) maskIsCount = 1u;
        }
        if (cnt == 0u || cnt > 128u) { if (maskIsCount != 0u) { SetMaskNorm(); set_vector_mask(~0ULL, ~0ULL); } meta[3] = 1u; return 1u; }
        uint32_t tCutB = uint32_t(F16ToU16(tCutH));
        if (tCutB < tFloor) tCutB = tFloor;
        float newAlpha = float(tCutH) / (curMax > 1e-6f ? curMax : 1.0f);
        if (cnt < minC) newAlpha *= 0.945f;
        else if (cnt > 118u) newAlpha *= 1.02f;
        alpha = ClampF(newAlpha, 0.16f, 0.95f);

        auto *m16 = UBC<uint16_t, L::offMask>();
        if constexpr (R_C <= 6u) {
            SetMaskCount(); set_vector_mask(0ULL, uint64_t(curN));
            vreducev2(UBC<uint16_t, L::offTmpIdx>(), UBC<uint16_t, L::offIdxCur>(), m16, 1, 1, 0, 8, 1);
        } else {
            if (maskIsCount == 0u) { SetMaskCount(); set_vector_mask(0ULL, uint64_t(curN)); }
        }
        vreducev2(UBC<uint16_t, L::offTopPx>(),  UBC<uint16_t, L::offPx>(), m16, 1, 1, 0, 8, 1);
        vreducev2(UBC<uint16_t, L::offTopPy>(),  UBC<uint16_t, L::offPy>(), m16, 1, 1, 0, 8, 1);
        vreducev2(UBC<uint16_t, L::offTopPz>(),  UBC<uint16_t, L::offPz>(), m16, 1, 1, 0, 8, 1);
        vreducev2(UBC<uint16_t, L::offTopMd>(),  UBC<uint16_t, L::offMd>(), m16, 1, 1, 0, 8, 1);
        SetMaskNorm(); set_vector_mask(~0ULL, ~0ULL); PipeBarrier<PIPE_V>();
        if (cnt < 128u) { PadTailMaskF16<L::offTopMd, L::offTopPx, L::offTopPy, L::offTopPz>(cnt); PipeBarrier<PIPE_V>(); }
        vcmax(UBC<half, L::offTmp2>(), UBC<half, L::offTopMd>(), 1, 1, 1, 8, Order_t::VALUE_INDEX);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        vmuls(UBC<half, L::offTopCx>(), UBC<half, L::offTopPx>(), static_cast<half>(-1.0f), 1, 1, 1, 8, 8);
        vmuls(UBC<half, L::offTopCy>(), UBC<half, L::offTopPy>(), static_cast<half>(-1.0f), 1, 1, 1, 8, 8);
        vmuls(UBC<half, L::offTopCz>(), UBC<half, L::offTopPz>(), static_cast<half>(-1.0f), 1, 1, 1, 8, 8);
        ComputeMat128F16<L>(cnt);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        uint32_t mm0 = UBC<uint32_t, L::offTmp2>()[0];
        int32_t bk = int32_t(int16_t(uint16_t(mm0))); uint64_t loc = uint64_t(mm0 >> 16);
        uint64_t mm = 0ULL;
        if (__builtin_expect(bk <= 0 || (tFloor > 0u && uint32_t(bk) <= tFloor), 0)) {
            if (tFloor > 0u && bk > 0 && bk < 0x7C00) { meta[3] = 2u; meta[6] = t; return 2u; }
            meta[3] = 1u; return 1u;
        }
        int32_t stopK = int32_t((tCutB > tFloor) ? tCutB : (tFloor + 1u));
        uint32_t nBatch = 0u;
        if (t >= kEnd) { outI32[t] = int32_t(tIdx[loc]); meta[6] = K; return 0u; }
        PipeBarrier<PIPE_V>();
        mm = PickStepP3<half, uint16_t, L::offTopMd, L::offTopMdB, L::offMatDx, L::offTmp2, 8u, true, true>(loc, outI32, t, tIdx, bLoc, 0u);
        nBatch = 1u; ++t; bk = int32_t(int16_t(uint16_t(mm))); loc = mm >> 32;
        #pragma clang loop unroll(disable)
        while (bk >= stopK) {
            if (t >= kEnd) { outI32[t] = int32_t(tIdx[loc]); meta[6] = K; return 0u; }
            mm = PickStepP3<half, uint16_t, L::offTopMdB, L::offTopMd, L::offMatDx, L::offTmp2, 8u, true, true>(loc, outI32, t, tIdx, bLoc, nBatch);
            ++nBatch; ++t; bk = int32_t(int16_t(uint16_t(mm))); loc = mm >> 32;
            if (bk < stopK) break;
            if (t >= kEnd) { outI32[t] = int32_t(tIdx[loc]); meta[6] = K; return 0u; }
            mm = PickStepP3<half, uint16_t, L::offTopMd, L::offTopMdB, L::offMatDx, L::offTmp2, 8u, true, true>(loc, outI32, t, tIdx, bLoc, nBatch);
            ++nBatch; ++t; bk = int32_t(int16_t(uint16_t(mm))); loc = mm >> 32;
        }
        if (tFloor > 0u && bk >= int32_t(tCutB) && uint32_t(bk) <= tFloor) {
            if (bk > 0 && bk < 0x7C00) { meta[3] = 2u; meta[6] = t; return 2u; }
            meta[3] = 1u; return 1u;
        }

        // Phase 4: REAL 8-WAY (for ALL R_C <= 16!) + 4-WAY ZERO-CONFLICT BatchUpdate!
        constexpr uint32_t stB = R_C * 256u;
        auto *tpC = UBC<half, L::offTopCx>();
        uint32_t i = 0u;
        constexpr uint32_t X0 = L::offMatDx, X1 = X0+stB, X2 = X0+2u*stB, X3 = X0+3u*stB, X4 = X0+4u*stB, X5 = X0+5u*stB, X6 = X0+6u*stB, X7 = X0+7u*stB;
        constexpr uint32_t Y0 = L::offMatDy, Y1 = Y0+stB, Y2 = Y0+2u*stB, Y3 = Y0+3u*stB, Z0 = L::offMatDz;
        if constexpr (R_C <= 8u) {
            // Software-Pipelined 100% Dual-BG + 3-Bank 8-Way Phase 4 (ZERO inner barriers for R_C==8!)
            constexpr uint32_t ZBO = 82432u, ZB0 = ZBO, ZB1 = ZBO + stB, ZB2 = ZBO + 2u*stB, ZB3 = ZBO + 3u*stB;
            constexpr uint32_t ZB4 = ZBO + 4u*stB, ZB5 = ZBO + 5u*stB, ZB6 = ZBO + 6u*stB, ZB7 = ZBO + 7u*stB;
            constexpr uint32_t SO = L::offMatDz + 256u, S0 = SO, S1 = SO + stB, S2 = SO + 2u*stB, S3 = SO + 3u*stB;
            constexpr uint32_t S4 = SO + 4u*stB, S5 = SO + 5u*stB, S6 = SO + 6u*stB, S7 = SO + 7u*stB;
            constexpr uint32_t D4 = L::offMatDy + 16640u, D5 = D4 + stB, D6 = D4 + 2u*stB, D7 = D4 + 3u*stB;
            constexpr uint32_t R0 = 148224u, R1 = 150272u;
            static_assert(R0 >= SO + 8u * stB && R1 + stB <= L::offMatBx, "P4 F16 R0/R1");
            #pragma clang loop unroll(disable)
            for (; i + 8u <= nBatch; i += 8u) {
                auto *b64 = UBC<uint64_t, L::offBLoc>();
                uint64_t q0 = b64[i >> 2], q1 = b64[(i >> 2) + 1u];
                uint32_t l0=uint32_t(q0&0xFFFFu), l1=uint32_t((q0>>16)&0xFFFFu), l2=uint32_t((q0>>32)&0xFFFFu), l3=uint32_t(q0>>48);
                uint32_t l4=uint32_t(q1&0xFFFFu), l5=uint32_t((q1>>16)&0xFFFFu), l6=uint32_t((q1>>32)&0xFFFFu), l7=uint32_t(q1>>48);
                VaddsNF16<L::offMatDy, stB, L::offPy, r8>(tpC + 128u, l0, l1, l2, l3, l4, l5, l6, l7);
                if (i > 0u) vmin(UBC<half, L::offMd>(), UBC<half, L::offMd>(), UBC<half, R0>(), r8, 1, 1, 1, 8, 8, 8);
                VaddsNF16<L::offMatDx, stB, L::offPx, r8>(tpC,        l0, l1, l2, l3, l4, l5, l6, l7);
                if (i > 0u) vmin(UBC<half, L::offMd>(), UBC<half, L::offMd>(), UBC<half, R1>(), r8, 1, 1, 1, 8, 8, 8);
                VaddsNF16<ZBO,         stB, L::offPz, r8>(tpC + 256u, l0, l1, l2, l3, l4, l5, l6, l7);
                VsqNF16<8u, L::offMatDy, stB, r8>();
                VsqNF16<8u, L::offMatDx, stB, r8>();
                VsqNF16<8u, ZBO,         stB, r8>();
                VaddNF16<8u, SO, L::offMatDx, L::offMatDy, stB, r8>();
                vadd(UBC<half, Y0>(), UBC<half, S0>(), UBC<half, ZB0>(), r8, 1, 1, 1, 8, 8, 8);
                vadd(UBC<half, Y1>(), UBC<half, S1>(), UBC<half, ZB1>(), r8, 1, 1, 1, 8, 8, 8);
                vadd(UBC<half, Y2>(), UBC<half, S2>(), UBC<half, ZB2>(), r8, 1, 1, 1, 8, 8, 8);
                vadd(UBC<half, Y3>(), UBC<half, S3>(), UBC<half, ZB3>(), r8, 1, 1, 1, 8, 8, 8);
                vadd(UBC<half, D4>(), UBC<half, S4>(), UBC<half, ZB4>(), r8, 1, 1, 1, 8, 8, 8);
                vadd(UBC<half, D5>(), UBC<half, S5>(), UBC<half, ZB5>(), r8, 1, 1, 1, 8, 8, 8);
                vadd(UBC<half, D6>(), UBC<half, S6>(), UBC<half, ZB6>(), r8, 1, 1, 1, 8, 8, 8);
                vadd(UBC<half, D7>(), UBC<half, S7>(), UBC<half, ZB7>(), r8, 1, 1, 1, 8, 8, 8);
                vmin(UBC<half, X0>(),  UBC<half, Y0>(), UBC<half, D4>(), r8, 1, 1, 1, 8, 8, 8);
                vmin(UBC<half, ZB0>(), UBC<half, Y1>(), UBC<half, D5>(), r8, 1, 1, 1, 8, 8, 8);
                vmin(UBC<half, X2>(),  UBC<half, Y2>(), UBC<half, D6>(), r8, 1, 1, 1, 8, 8, 8);
                vmin(UBC<half, ZB2>(), UBC<half, Y3>(), UBC<half, D7>(), r8, 1, 1, 1, 8, 8, 8);
                if constexpr (R_C < 5u) PipeBarrier<PIPE_V>();
                vmin(UBC<half, R0>(),  UBC<half, X0>(), UBC<half, ZB0>(), r8, 1, 1, 1, 8, 8, 8);
                vmin(UBC<half, R1>(),  UBC<half, X2>(), UBC<half, ZB2>(), r8, 1, 1, 1, 8, 8, 8);
            }
            if (i > 0u) {
                PipeBarrier<PIPE_V>();
                vmin(UBC<half, L::offMd>(), UBC<half, L::offMd>(), UBC<half, R0>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
                vmin(UBC<half, L::offMd>(), UBC<half, L::offMd>(), UBC<half, R1>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
            }
            #pragma clang loop unroll(disable)
            for (; i + 4u <= nBatch; i += 4u) {
                uint32_t l0 = bLoc[i], l1 = bLoc[i+1], l2 = bLoc[i+2], l3 = bLoc[i+3];
                VaddsNF16<L::offMatDx, stB, L::offPx, r8>(tpC,        l0, l1, l2, l3);
                VaddsNF16<L::offMatDy, stB, L::offPy, r8>(tpC + 128u, l0, l1, l2, l3);
                VaddsNF16<ZBO,         stB, L::offPz, r8>(tpC + 256u, l0, l1, l2, l3);
                VsqNF16<4u, L::offMatDx, stB, r8>();
                VsqNF16<4u, L::offMatDy, stB, r8>();
                VsqNF16<4u, ZBO,         stB, r8>();
                VaddNF16<4u, SO, L::offMatDx, L::offMatDy, stB, r8>();
                if constexpr (R_C < 5u) PipeBarrier<PIPE_V>();
                vadd(UBC<half, Y0>(), UBC<half, S0>(), UBC<half, ZB0>(), r8, 1, 1, 1, 8, 8, 8);
                vadd(UBC<half, D4>(), UBC<half, S1>(), UBC<half, ZB1>(), r8, 1, 1, 1, 8, 8, 8);
                vadd(UBC<half, Y2>(), UBC<half, S2>(), UBC<half, ZB2>(), r8, 1, 1, 1, 8, 8, 8);
                vadd(UBC<half, D6>(), UBC<half, S3>(), UBC<half, ZB3>(), r8, 1, 1, 1, 8, 8, 8);
                if constexpr (R_C < 8u) PipeBarrier<PIPE_V>();
                vmin(UBC<half, X0>(), UBC<half, Y0>(), UBC<half, D4>(), (R_C <= 4u) ? uint8_t(10u) : uint8_t(9u), 1, 1, 1, 8, 8, 8);
                vmin(UBC<half, R1>(), UBC<half, Y2>(), UBC<half, D6>(), r8, 1, 1, 1, 8, 8, 8);
                vmin(UBC<half, L::offMd>(), UBC<half, L::offMd>(), UBC<half, X0>(), 14, 1, 1, 1, 8, 8, 8);
                vmin(UBC<half, L::offMd>(), UBC<half, L::offMd>(), UBC<half, R1>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
            }
        }
        uint32_t rem = nBatch - i;
        if (rem == 3u) {
            uint32_t l0 = bLoc[i], l1 = bLoc[i+1], l2 = bLoc[i+2];
            VaddsNF16<L::offMatDx, stB, L::offPx, r8>(tpC,        l0, l1, l2);
            VaddsNF16<L::offMatDy, stB, L::offPy, r8>(tpC + 128u, l0, l1, l2);
            VaddsNF16<L::offMatDz, stB, L::offPz, r8>(tpC + 256u, l0, l1, l2);
            VsqNF16<3u, L::offMatDx, stB, r8>();
            VsqNF16<3u, L::offMatDy, stB, r8>();
            VsqNF16<3u, L::offMatDz, stB, r8>();
            VaddNF16<3u, L::offMatDx, L::offMatDx, L::offMatDy, stB, r8>();
            if constexpr (R_C < 8u) PipeBarrier<PIPE_V>();
            VaddNF16<3u, L::offMatDx, L::offMatDx, L::offMatDz, stB, r8>();
            if constexpr (R_C < 8u) PipeBarrier<PIPE_V>();
            vmin(UBC<half, X0>(), UBC<half, X0>(), UBC<half, X1>(), r8, 1, 1, 1, 8, 8, 8);
            vmin(UBC<half, L::offMd>(), UBC<half, L::offMd>(), UBC<half, X2>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
            vmin(UBC<half, L::offMd>(), UBC<half, L::offMd>(), UBC<half, X0>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        } else if (rem == 2u) {
            constexpr uint32_t X2D = L::offMatDx + 4096u, Y2D = L::offMatDy + 4096u, Z2D = L::offMatDz + 4096u;
            uint32_t l0 = bLoc[i], l1 = bLoc[i+1];
            { half x0=tpC[l0], x1=tpC[l1]; vadds(UBC<half, X0>(), UBC<half, L::offPx>(), x0, r8, 1, 1, 8, 8); vadds(UBC<half, X2D>(), UBC<half, L::offPx>(), x1, r8, 1, 1, 8, 8); }
            { half y0=tpC[128u+l0], y1=tpC[128u+l1]; vadds(UBC<half, Y0>(), UBC<half, L::offPy>(), y0, r8, 1, 1, 8, 8); vadds(UBC<half, Y2D>(), UBC<half, L::offPy>(), y1, r8, 1, 1, 8, 8); }
            { half z0=tpC[256u+l0], z1=tpC[256u+l1]; vadds(UBC<half, Z0>(), UBC<half, L::offPz>(), z0, r8, 1, 1, 8, 8); vadds(UBC<half, Z2D>(), UBC<half, L::offPz>(), z1, r8, 1, 1, 8, 8); }
            constexpr uint8_t rm2 = (R_C == 4u) ? 5u : r8;
            VsqNF16<2u, X0, 4096u, rm2>(); VsqNF16<2u, Y0, 4096u, rm2>(); VsqNF16<2u, Z0, 4096u, rm2>();
            constexpr uint8_t va2 = (R_C <= 8u) ? 9u : r8;
            vadd(UBC<half, X0>(),  UBC<half, X0>(),  UBC<half, Y0>(),  va2, 1, 1, 1, 8, 8, 8);
            vadd(UBC<half, X2D>(), UBC<half, X2D>(), UBC<half, Y2D>(), va2, 1, 1, 1, 8, 8, 8);
            vadd(UBC<half, X0>(),  UBC<half, X0>(),  UBC<half, Z0>(),  r8, 1, 1, 1, 8, 8, 8);
            vadd(UBC<half, X2D>(), UBC<half, X2D>(), UBC<half, Z2D>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
            vmin(UBC<half, X0>(),  UBC<half, X0>(),  UBC<half, X2D>(), (R_C <= 8u) ? uint8_t(13u) : r8, 1, 1, 1, 8, 8, 8);
            if constexpr (R_C > 8u) PipeBarrier<PIPE_V>();
            vmin(UBC<half, L::offMd>(), UBC<half, L::offMd>(), UBC<half, X0>(), r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        } else {
            if (i < nBatch) {
                uint32_t l0 = bLoc[i]; half x0 = tpC[l0], y0 = tpC[128u+l0], z0 = tpC[256u+l0];
                DistUpdateSingleF16<X0, Y0, Z0, L::offPx, L::offPy, L::offPz, L::offMd>(x0, y0, z0, r8);
            }
        }
        vcmax(UBC<half, L::offTmp2>(), UBC<half, L::offMd>(), r8, 1, 1, 8, Order_t::VALUE_INDEX);
        if (t < stopT && !(stopT == K && t + kTailF16 >= K)) {
            specCut = float(tCutH) * ((N == 2048u) ? (alpha * 0.95f) : alpha);
            if (specCut < tFloorF) specCut = tFloorF;
            specCutH = (tFloor > 0u && specCut <= tFloorF) ? tFloorH : static_cast<half>(specCut);
            vcmpvs_ge(UBC<uint8_t, L::offMask>(), UBC<half, L::offMd>(), specCutH, r8, 1, 1, 8, 8);
            if constexpr (R_C <= 6u) {
                Fence<HardEvent::V_S>();
                specCnt = PopcountMaskF16<R_C>(UBC<uint64_t, L::offMask>());
            } else {
                PipeBarrier<PIPE_V>();
                SetMaskCount(); set_vector_mask(0ULL, uint64_t(curN));
                vreducev2(UBC<uint16_t, L::offTmpIdx>(), UBC<uint16_t, L::offIdxCur>(), UBC<uint16_t, L::offMask>(), 1, 1, 0, 8, 0);
                Fence<HardEvent::V_S>();
                specCnt = static_cast<uint32_t>(get_rsvd_cnt());
            }
            specOk = 1u;
        } else {
            Fence<HardEvent::V_S>();
        }
        uint32_t mv = 0u; uint64_t dummyLoc = 0ULL; ReduceNonNegVcmaxF16<R_C>(UBC<uint64_t, L::offTmp2>(), mv, dummyLoc);
        curMaxB = mv;
    }
    meta[5] = curMaxB; meta[6] = t; *UBC<float, L::offMeta + 8u>() = alpha;
    return 0u;
}


template <uint32_t N>
__aicore__ __attribute__((always_inline)) inline uint32_t ResumeFromFloorF16_Cold(uint32_t nAct, uint32_t K) {
    using L = LM128F16<N>;
    const uint32_t tDone = UBC<uint32_t, L::offMeta>()[6];
    return fps_cold::ResumeAndFinishF16_Cold(nAct, K, N, 1u, tDone, 1u,
        L::offMd, L::offPx, L::offPy, L::offPz, L::offMatDx, L::offMatDy, L::offMatDz, L::offTmp2, L::offOut, L::offRaw, L::offPat);
}

template <uint32_t N>
__aicore__ __attribute__((always_inline)) inline void RunPruneBigFullTile_F16(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    if constexpr (N == 512u) { RunPrune512FullTile_F16(points, idx, tiling); return; }
    icache_preload((N == 1024u) ? 8 : 8);
    using L = LM128F16<N>;
    uint32_t nAct = 0u, K = 0u;
    (void)fps_prol::LoadAndNegateF16<L, N, (N == 2048u) ? 512u : (N >> 1), L::offIdxCur, false, false, 6u>(points, idx, tiling, nAct, K);
    uint32_t bv = 0u; uint64_t sel = 0ULL;
    fps_prol::Step0DistF16<N, L::offPx, L::offPy, L::offPz, L::offMatDx, L::offT1bg0, L::offDzW, L::offSumW, L::offMd, L::offTmp2, L::offOut, L::offRaw>(nAct, bv, sel);
    auto *raw = UBC<half, L::offRaw>(); auto *outI = UBC<int32_t, L::offOut>(); auto *t64 = UBC<uint64_t, L::offTmp2>();
    if (__builtin_expect((bv & 0x8000u) != 0u || (bv & 0x7FFFu) == 0u, 0)) {
        for (uint32_t q = 0u; q < (K >> 1); ++q) UBC<uint64_t, L::offOut>()[q] = 0ULL;
        goto emit_bigf16;
    }
    if (__builtin_expect(bv >= 0x7C00u, 0)) { ExactRecoveryF16_Cold<N>(nAct, K); goto emit_bigf16; }
    {
        using Cfg = PruneCfgF16<N>;
        const uint32_t warmT = (K > 64u) ? Cfg::WARM_T_LARGE : ((K - 19u) | 1u);
        #pragma clang loop unroll(disable)
        for (uint32_t t = 1u; t < warmT; t += 2u) {
            StepWarmPP_F16<N, L::offMd, L::offMdB>(t,      sel, bv, raw, outI, t64);
            StepWarmPP_F16<N, L::offMdB, L::offMd>(t + 1u, sel, bv, raw, outI, t64);
        }
        if constexpr (N == 2048u) bv = uint32_t(UBC<uint16_t, L::offMd>()[sel]);
        if (__builtin_expect((bv & 0x8000u) != 0u || (bv & 0x7FFFu) == 0u || bv >= 0x7C00u, 0)) { ExactRecoveryF16_Cold<N>(nAct, K); goto emit_bigf16; }
        auto *meta = UBC<uint32_t, L::offMeta>();
        meta[1] = N; meta[3] = 0u; meta[4] = 0u; meta[5] = bv; meta[6] = warmT;
        *UBC<float, L::offMeta + 8u>()  = Cfg::INIT_ALPHA;
        *UBC<float, L::offMeta + 32u>() = Cfg::SHR0_INIT;
        if (ShrinkCandidateSet<half, L, 0u>(L::R, Cfg::DST_R1) != 0u) {
            uint32_t rc = 0u;
            if constexpr (Cfg::TWO_STAGE) {
                const uint32_t mid2 = (K > 84u) ? Cfg::MID2_T : K;
                rc = RunPruneStageF16<N, Cfg::DST_R1, Cfg::MIN_CNT, Cfg::TGT_CNT>(K, mid2);
                if (rc == 0u && meta[6] < K) {
                    *UBC<float, L::offMeta + 32u>() = 0.0f;
                    if (ShrinkCandidateSet<half, L, 0u>(Cfg::DST_R1, Cfg::DST_R2) != 0u) {
                        rc = RunPruneStageF16<N, Cfg::DST_R2, Cfg::MIN_CNT, Cfg::TGT_CNT>(K, K);
                    } else {
                        rc = RunPruneStageF16<N, Cfg::DST_R1, Cfg::MIN_CNT, Cfg::TGT_CNT>(K, K);
                    }
                }
            } else {
                rc = RunPruneStageF16<N, Cfg::DST_R1, Cfg::MIN_CNT, Cfg::TGT_CNT>(K, K);
            }
            if (__builtin_expect(rc != 0u, 0)) {
                if (rc != 2u || ResumeFromFloorF16_Cold<N>(nAct, K) != 0u) { ExactRecoveryF16_Cold<N>(nAct, K); }
                goto emit_bigf16;
            }
        } else {
            if (fps_cold::ResumeAndFinishF16_Cold(nAct, K, N, warmT, warmT, 0u,
                    L::offMd, L::offPx, L::offPy, L::offPz, L::offMatDx, L::offMatDy, L::offMatDz, L::offTmp2, L::offOut, L::offRaw, L::offPat) != 0u) {
                ExactRecoveryF16_Cold<N>(nAct, K); goto emit_bigf16;
            }
        }
    }
emit_bigf16:
    Fence<HardEvent::S_MTE3>();
    auto *bIdxOut = reinterpret_cast<__gm__ int32_t *>(static_cast<uintptr_t>(UBC<uint64_t, L::offMeta>()[6]));
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(bIdxOut), UBC<void, L::offOut>(), 0, 1, (K * 4u) >> 5, 0, 0);
}

} // namespace fps_prune_f16

namespace fps_general {
using namespace AscendC;
using namespace fps_common;

template <typename T> __aicore__ inline T NegScalar(T v) {
    if constexpr (sizeof(T) == 2) return U16ToF16(F16ToU16(v) ^ 0x8000u);
    else return -v;
}
template <typename T> __aicore__ inline bool IsZeroDist(T v) {
    if constexpr (sizeof(T) == 2) return (F16ToU16(v) & 0x7FFFu) == 0u;
    else return v == 0.0f;
}
template <typename T> __aicore__ inline T MakeConst(uint16_t f16Bits, uint32_t f32Bits) {
    if constexpr (sizeof(T) == 2) return U16ToF16(f16Bits);
    else return U32ToF32(f32Bits);
}
template <typename T, bool TO_GM>
inline __aicore__ __attribute__((noinline, cold)) void CopyUbGm(uint32_t ubOff, __ubuf__ T *ub, __gm__ T *gm, uint32_t elems) {
    const uint32_t bytes = elems * uint32_t(sizeof(T));
    if ((bytes & 31u) == 0u) {
        if constexpr (TO_GM) copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(gm), reinterpret_cast<__ubuf__ void *>(ub), 0, 1, bytes >> 5, 0, 0);
        else                 copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(ub), reinterpret_cast<__gm__ void *>(gm), 0, 1, bytes >> 5, 0, 0);
    } else {
        LocalTensor<T> lt(TPosition::VECCALC, ubOff, FpsAlignUp(elems, 32u / uint32_t(sizeof(T))));
        GlobalTensor<T> gt; gt.SetGlobalBuffer(gm, elems);
        if constexpr (TO_GM) DataCopyPad(gt, lt, {1, bytes, 0, 0, 0});
        else                 DataCopyPad(lt, gt, {1, bytes, 0, 0, 0}, DataCopyPadExtParams<T>{false, 0, 0, 0});
    }
}
__aicore__ inline void MakeEvenMask(uint32_t R, uint64_t &hi, uint64_t &lo) {
    hi = 0ULL; lo = 0ULL;
    if (R <= 32u) { for (uint32_t i = 0u; i < R; ++i) lo |= (1ULL << (2u * i)); }
    else { lo = 0x5555555555555555ULL; for (uint32_t i = 0u; i < R - 32u; ++i) hi |= (1ULL << (2u * i)); }
}
template <typename T>
__aicore__ inline void SetTailMaskGen(uint32_t validTail) {
    uint64_t tHi = 0ULL, tLo = 0ULL;
    if constexpr (sizeof(T) == 4) tLo = ~((1ULL << validTail) - 1ULL);
    else if (validTail < 64u) { tLo = ~((1ULL << validTail) - 1ULL); tHi = ~0ULL; }
    else tHi = ~((1ULL << (validTail - 64u)) - 1ULL);
    set_vector_mask(tHi, tLo);
}
template <typename T>
__aicore__ inline void ComputeDistSq(__ubuf__ T *dx, __ubuf__ T *dy, __ubuf__ T *dz,
                                     __ubuf__ T *px, __ubuf__ T *py, __ubuf__ T *pz,
                                     T negCx, T negCy, T negCz, uint8_t r8) {
    vadds(dx, px, negCx, r8, 1, 1, 8, 8); vadds(dy, py, negCy, r8, 1, 1, 8, 8); vadds(dz, pz, negCz, r8, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
    vmul(dx, dx, dx, r8, 1, 1, 1, 8, 8, 8); vmul(dy, dy, dy, r8, 1, 1, 1, 8, 8, 8); vmul(dz, dz, dz, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vadd(dx, dx, dy, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vadd(dx, dx, dz, r8, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
}
template <typename T> __aicore__ inline uint32_t ReadPairIdx(__ubuf__ T *p) {
    if constexpr (sizeof(T) == 2) return uint32_t(*reinterpret_cast<__ubuf__ uint16_t *>(p));
    else return *reinterpret_cast<__ubuf__ uint32_t *>(p);
}
template <typename T>
inline __aicore__ __attribute__((noinline, cold)) void ReduceVcmaxGen(__ubuf__ T *tmp, uint32_t R, uint64_t s2Hi, uint64_t s2Lo, T &maxVal, uint32_t &sel) {
    constexpr uint32_t kElemPerRep = 256u / uint32_t(sizeof(T)), kShift = (sizeof(T) == 2) ? 6u : 5u;
    if (R == 1u) {
        Fence<HardEvent::V_S>(); maxVal = tmp[0]; sel = ReadPairIdx<T>(tmp + 1);
    } else if (R <= (kElemPerRep / 2u)) {
        PipeBarrier<PIPE_V>(); set_vector_mask(s2Hi, s2Lo);
        vcmax(tmp + kElemPerRep, tmp, 1, 1, 1, 8, Order_t::VALUE_INDEX);
        Fence<HardEvent::V_S>(); maxVal = tmp[kElemPerRep];
        const uint32_t win2 = ReadPairIdx<T>(tmp + kElemPerRep + 1);
        sel = (win2 << kShift) | ReadPairIdx<T>(tmp + win2 + 1);
    } else {
        PipeBarrier<PIPE_V>(); set_vector_mask(0ULL, 0x5555555555555555ULL);
        vcmax(tmp + 128, tmp, 1, 1, 1, 8, Order_t::VALUE_INDEX);
        uint64_t rHi = 0ULL, rLo = 0ULL; MakeEvenMask(R - 32u, rHi, rLo);
        set_vector_mask(rHi, rLo); vcmax(tmp + 130, tmp + 64, 1, 1, 1, 8, Order_t::VALUE_INDEX);
        Fence<HardEvent::V_S>();
        const T v0 = tmp[128], v1 = tmp[130];
        if (float(v1) > float(v0)) {
            maxVal = v1; const uint32_t w = *reinterpret_cast<__ubuf__ uint32_t *>(tmp + 131);
            sel = (32u * 64u) + ((w << 5) | *reinterpret_cast<__ubuf__ uint32_t *>(tmp + 64 + w + 1));
        } else {
            maxVal = v0; const uint32_t w = *reinterpret_cast<__ubuf__ uint32_t *>(tmp + 129);
            sel = (w << 5) | *reinterpret_cast<__ubuf__ uint32_t *>(tmp + w + 1);
        }
    }
}
template <typename T>
inline __aicore__ __attribute__((noinline, cold)) void RunUbResident(__gm__ T *ptsGm, __gm__ int32_t *idxGm, uint32_t bStart, uint32_t bEnd, uint32_t N, uint32_t K) {
    constexpr uint32_t kElemPerRep = 256u / uint32_t(sizeof(T));
    constexpr uint64_t kFullHi = (sizeof(T) == 2) ? ~0ULL : 0ULL;
    const uint32_t P = FpsAlignUp(N, kElemPerRep), R = P / kElemPerRep, vecB = P * uint32_t(sizeof(T));
    const uint32_t offPx = 0u, offPy = AlignBG1(vecB), offPz = AlignBG0(offPy + vecB);
    const uint32_t offMin = AlignBG1(offPz + vecB), offDx = AlignBG0(offMin + vecB);
    const uint32_t offDy = AlignBG1(offDx + vecB), offDz = AlignBG0(offDy + vecB);
    const uint32_t rawB = FpsAlignUp(3u * N * uint32_t(sizeof(T)), 32u);
    const uint32_t offTmp = AlignBG1((offDz + vecB > offDx + rawB) ? (offDz + vecB) : (offDx + rawB));
    const uint32_t offPat = AlignBG0(offTmp + 512u), offOut = AlignBG1(offPat + FpsAlignUp(((3u * N + 7u) >> 3) + 64u, 96u));
    auto *px = UBDyn<T>(offPx), *py = UBDyn<T>(offPy), *pz = UBDyn<T>(offPz), *minDist = UBDyn<T>(offMin);
    auto *dx = UBDyn<T>(offDx), *dy = UBDyn<T>(offDy), *dz = UBDyn<T>(offDz), *tmp = UBDyn<T>(offTmp);
    auto *patI32 = UBDyn<int32_t>(offPat), *outBuf = UBDyn<int32_t>(offOut);
    uint64_t s2Hi = 0ULL, s2Lo = 0ULL;
    if (R > 1u && R <= (kElemPerRep / 2u)) MakeEvenMask(R, s2Hi, s2Lo);
    set_mask_norm(); BuildPatDyn(patI32, uint8_t(((((3u * N + 7u) >> 3) + 64u) + 95u) / 96u)); PipeBarrier<PIPE_V>();
    for (uint32_t b = bStart; b < bEnd; ++b) {
        __gm__ T *bPts = ptsGm + uint64_t(b) * uint64_t(N) * 3u;
        __gm__ int32_t *bIdx = idxGm + uint64_t(b) * uint64_t(K);
        if (b > bStart) Fence<HardEvent::V_MTE2>();
        CopyUbGm<T, false>(offDx, dx, bPts, 3u * N); Fence<HardEvent::MTE2_V>();
        SetMaskCount(); set_vector_mask(0ULL, uint64_t(3u * N)); DeinterleavePtr<T>(px, py, pz, dx, patI32); SetMaskNorm();
        PipeBarrier<PIPE_V>(); Fence<HardEvent::V_S>(); outBuf[0] = 0;
        if (K == 1u) {
            Fence<HardEvent::S_MTE3>(); CopyUbGm<int32_t, true>(offOut, outBuf, bIdx, 1u);
            if (b + 1u < bEnd) Fence<HardEvent::MTE3_S>();
            continue;
        }
        T negCx = NegScalar<T>(px[0]), negCy = NegScalar<T>(py[0]), negCz = NegScalar<T>(pz[0]);
        set_mask_norm(); set_vector_mask(kFullHi, ~0ULL);
        vector_dup(minDist, MakeConst<T>(0x7C00u, 0x7F800000u), uint8_t(R), 1, 1, 8, 0);
        if (N < P) {
            const uint32_t tailOff = (R - 1u) * kElemPerRep;
            PipeBarrier<PIPE_V>(); SetTailMaskGen<T>(N - tailOff);
            vector_dup(minDist + tailOff, MakeConst<T>(0xBC00u, 0xBF800000u), 1, 1, 1, 8, 0);
            vector_dup(px + tailOff, T(0), 1, 1, 1, 8, 0); vector_dup(py + tailOff, T(0), 1, 1, 1, 8, 0); vector_dup(pz + tailOff, T(0), 1, 1, 1, 8, 0);
            set_vector_mask(kFullHi, ~0ULL);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t t = 1u; t < K; ++t) {
            set_vector_mask(kFullHi, ~0ULL);
            ComputeDistSq<T>(dx, dy, dz, px, py, pz, negCx, negCy, negCz, uint8_t(R));
            vmin(minDist, minDist, dx, uint8_t(R), 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
            vcmax(tmp, minDist, uint8_t(R), 1, 1, 8, Order_t::VALUE_INDEX);
            uint32_t sel = 0u; T maxVal = T(0); ReduceVcmaxGen<T>(tmp, R, s2Hi, s2Lo, maxVal, sel);
            outBuf[t] = int32_t(sel);
            if (IsZeroDist<T>(maxVal)) { for (uint32_t rem = t; rem < K; ++rem) outBuf[rem] = 0; break; }
            if (t + 1u < K) { negCx = NegScalar<T>(px[sel]); negCy = NegScalar<T>(py[sel]); negCz = NegScalar<T>(pz[sel]); }
        }
        Fence<HardEvent::S_MTE3>(); CopyUbGm<int32_t, true>(offOut, outBuf, bIdx, K);
        if (b + 1u < bEnd) Fence<HardEvent::MTE3_S>();
    }
}
template <typename T>
inline __aicore__ __attribute__((noinline, cold)) void RunTiledFallback(__gm__ T *ptsGm, __gm__ int32_t *idxGm, __gm__ T *wsGm, uint32_t bStart, uint32_t bEnd, uint32_t N, uint32_t K) {
    constexpr uint32_t kTileN = 2048u, kElemPerRep = 256u / uint32_t(sizeof(T)), kTileB = kTileN * uint32_t(sizeof(T));
    constexpr uint64_t kFullHi = (sizeof(T) == 2) ? ~0ULL : 0ULL;
    const uint32_t offPx = 0u, offPy = AlignBG1(kTileB), offPz = AlignBG0(offPy + kTileB);
    const uint32_t offMin = AlignBG1(offPz + kTileB), offDx = AlignBG0(offMin + kTileB);
    const uint32_t offDy = AlignBG1(offDx + kTileB), offDz = AlignBG0(offDy + kTileB);
    const uint32_t offTmp = AlignBG1(offDz + kTileB), offPat = AlignBG0(offTmp + 512u), offPt = AlignBG1(offPat + 1024u), offOut = AlignBG0(offPt + 64u);
    auto *px = UBDyn<T>(offPx), *py = UBDyn<T>(offPy), *pz = UBDyn<T>(offPz), *minDist = UBDyn<T>(offMin);
    auto *dx = UBDyn<T>(offDx), *dy = UBDyn<T>(offDy), *dz = UBDyn<T>(offDz), *tmp = UBDyn<T>(offTmp), *ptBuf = UBDyn<T>(offPt);
    auto *patI32 = UBDyn<int32_t>(offPat), *outBuf = UBDyn<int32_t>(offOut);
    set_mask_norm(); BuildPatDyn(patI32, uint8_t(((((3u * kTileN + 7u) >> 3) + 64u) + 95u) / 96u)); PipeBarrier<PIPE_V>();
    for (uint32_t b = bStart; b < bEnd; ++b) {
        __gm__ T *bPts = ptsGm + uint64_t(b) * uint64_t(N) * 3u, *bMin = wsGm + uint64_t(b) * uint64_t(N);
        __gm__ int32_t *bIdx = idxGm + uint64_t(b) * uint64_t(K);
        uint32_t sel = 0u, outChunkStart = 0u; outBuf[0] = 0;
        for (uint32_t t = 1u; t < K; ++t) {
            const uint64_t ptOff = uint64_t(sel) * 3u, maxOff = uint64_t(N) * 3u - 16u;
            const uint64_t baseOff = (ptOff <= maxOff) ? ptOff : maxOff;
            const uint32_t rel = static_cast<uint32_t>(ptOff - baseOff);
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(ptBuf), reinterpret_cast<__gm__ void *>(bPts + baseOff), 0, 1, (16u * uint32_t(sizeof(T))) >> 5, 0, 0);
            Fence<HardEvent::MTE2_S>();
            T negCx = NegScalar<T>(ptBuf[rel]), negCy = NegScalar<T>(ptBuf[rel + 1u]), negCz = NegScalar<T>(ptBuf[rel + 2u]);
            float bestVal = -1.0f; uint32_t bestIdx = 0u;
            for (uint32_t base = 0u; base < N; base += kTileN) {
                const uint32_t cur = (N - base < kTileN) ? (N - base) : kTileN, P = FpsAlignUp(cur, kElemPerRep), R = P / kElemPerRep;
                Fence<HardEvent::V_MTE2>();
                CopyUbGm<T, false>(offDx, dx, bPts + uint64_t(base) * 3u, 3u * cur);
                if (t > 1u) CopyUbGm<T, false>(offMin, minDist, bMin + base, cur);
                Fence<HardEvent::MTE2_V>();
                SetMaskCount(); set_vector_mask(0ULL, uint64_t(3u * cur)); DeinterleavePtr<T>(px, py, pz, dx, patI32); SetMaskNorm(); PipeBarrier<PIPE_V>();
                if (cur < P) {
                    const uint32_t tailOff = (R - 1u) * kElemPerRep;
                    set_mask_norm(); SetTailMaskGen<T>(cur - tailOff);
                    vector_dup(px + tailOff, T(0), 1, 1, 1, 8, 0); vector_dup(py + tailOff, T(0), 1, 1, 1, 8, 0); vector_dup(pz + tailOff, T(0), 1, 1, 1, 8, 0); PipeBarrier<PIPE_V>();
                }
                set_mask_norm(); set_vector_mask(kFullHi, ~0ULL);
                ComputeDistSq<T>(dx, dy, dz, px, py, pz, negCx, negCy, negCz, uint8_t(R));
                if (t == 1u) vadds(minDist, dx, T(0), uint8_t(R), 1, 1, 8, 8);
                else         vmin(minDist, minDist, dx, uint8_t(R), 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                if (cur < P) {
                    SetTailMaskGen<T>(cur - (R - 1u) * kElemPerRep);
                    vector_dup(minDist + (R - 1u) * kElemPerRep, MakeConst<T>(0xBC00u, 0xBF800000u), 1, 1, 1, 8, 0);
                    PipeBarrier<PIPE_V>(); set_vector_mask(kFullHi, ~0ULL);
                }
                if (t + 1u < K) { Fence<HardEvent::V_MTE3>(); CopyUbGm<T, true>(offMin, minDist, bMin + base, cur); Fence<HardEvent::MTE3_V>(); }
                vcmax(tmp, minDist, uint8_t(R), 1, 1, 8, Order_t::VALUE_INDEX);
                uint64_t s2Hi = 0ULL, s2Lo = 0ULL; if (R > 1u) MakeEvenMask(R, s2Hi, s2Lo);
                uint32_t tileIdx = 0u; T tileValT = T(0); ReduceVcmaxGen<T>(tmp, R, s2Hi, s2Lo, tileValT, tileIdx);
                if (float(tileValT) > bestVal) { bestVal = float(tileValT); bestIdx = base + tileIdx; }
            }
            sel = bestIdx;
            if (t - outChunkStart == 1024u) {
                Fence<HardEvent::S_MTE3>(); CopyUbGm<int32_t, true>(offOut, outBuf, bIdx + outChunkStart, 1024u);
                Fence<HardEvent::MTE3_S>(); outChunkStart = t;
            }
            outBuf[t - outChunkStart] = int32_t(sel);
        }
        Fence<HardEvent::S_MTE3>(); CopyUbGm<int32_t, true>(offOut, outBuf, bIdx + outChunkStart, K - outChunkStart);
        if (b + 1u < bEnd) Fence<HardEvent::MTE3_S>();
    }
}
} // namespace fps_general

template <typename DT_POINTS, uint32_t REGIME>
__global__ __aicore__ void furthest_point_sample(GM_ADDR points, GM_ADDR idx, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    set_atomic_none();
    set_mask_norm();

    if constexpr (REGIME == 0u) {
        auto *tdUb = reinterpret_cast<__ubuf__ uint32_t *>(static_cast<uintptr_t>(196096u));
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(tdUb), reinterpret_cast<__gm__ void *>(tiling), 0, 1, 1, 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        const uint32_t N        = tdUb[0];
        const uint32_t K        = tdUb[1];
        const uint32_t B        = tdUb[2];
        const uint32_t useTiled = tdUb[3];
        const uint32_t blkIdx = AscendC::GetBlockIdx();
        const uint32_t blkNum = AscendC::GetBlockNum();
        const uint32_t basePerCore = B / blkNum;
        const uint32_t rem = B % blkNum;
        const uint32_t bStart = blkIdx * basePerCore + (blkIdx < rem ? blkIdx : rem);
        const uint32_t bCount = basePerCore + (blkIdx < rem ? 1u : 0u);
        if (bCount == 0u) return;
        auto *ptsGm = reinterpret_cast<__gm__ DT_POINTS *>(points);
        auto *idxGm = reinterpret_cast<__gm__ int32_t *>(idx);
        if (useTiled != 0u) {
            auto *wsGm = reinterpret_cast<__gm__ DT_POINTS *>(workspace);
            fps_general::RunTiledFallback<DT_POINTS>(ptsGm, idxGm, wsGm, bStart, bStart + bCount, N, K);
        } else {
            fps_general::RunUbResident<DT_POINTS>(ptsGm, idxGm, bStart, bStart + bCount, N, K);
        }
        return;
    }

    if constexpr (REGIME == 1u) {
        fps_small_matrix::RunSmallNFullTile<DT_POINTS>(points, idx, tiling);
        return;
    }
    if constexpr (sizeof(DT_POINTS) == 4) {
        if constexpr (REGIME == 2u)      fps_stream_f32::RunStreamFullTile<512u, 20u, 22u>(points, idx, tiling);
        else if constexpr (REGIME == 3u) fps_prune_f32::RunPruneFullTile<512u>(points, idx, tiling);
        else if constexpr (REGIME == 4u) fps_stream_f32::RunStreamFullTile<1024u, 20u, 28u>(points, idx, tiling);
        else if constexpr (REGIME == 5u) fps_prune_f32::RunPruneFullTile<1024u>(points, idx, tiling);
        else if constexpr (REGIME == 6u) fps_stream_f32::RunStreamFullTile<2048u, 32u, 32u>(points, idx, tiling);
        else                             fps_prune_f32::RunPruneFullTile<2048u>(points, idx, tiling);
        return;
    }
    if constexpr (REGIME == 2u)      fps_stream_f16::RunStreamSmallF16<512u>(points, idx, tiling);
    else if constexpr (REGIME == 3u) fps_prune_f16::RunPruneBigFullTile_F16<512u>(points, idx, tiling);
    else if constexpr (REGIME == 4u) fps_stream_f16::RunStreamSmallF16<1024u>(points, idx, tiling);
    else if constexpr (REGIME == 5u) fps_prune_f16::RunPruneBigFullTile_F16<1024u>(points, idx, tiling);
    else if constexpr (REGIME == 6u) fps_stream_f16::RunStreamTile2048F16<9u>(points, idx, tiling);
    else                             fps_prune_f16::RunPruneBigFullTile_F16<2048u>(points, idx, tiling);
}
