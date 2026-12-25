#include "kernel_operator.h"

namespace matmul {
__aicore__ inline void clearWorkspace(GM_ADDR) {}
}

#include "grid_cluster_tiling.h"
#include "tiling_key_grid_cluster.h"

using namespace AscendC;

#ifdef __DAV_C220_VEC__

// ============================================================================
// Constants & Basic Helpers (ZERO vmuls.s32, ZERO vdiv, ZERO vmla, ZERO f322f16; native VMUL.s32 for 28-bit)
// ============================================================================
__aicore__ inline void FillD3Patterns(__ubuf__ uint32_t *pat, uint32_t numGroupsOf6) {
    __ubuf__ uint64_t *p64 = reinterpret_cast<__ubuf__ uint64_t *>(pat);
    constexpr uint64_t Q0 = (0x92492492ULL << 32) | 0x49249249ULL;
    constexpr uint64_t Q1 = (0x49249249ULL << 32) | 0x24924924ULL;
    constexpr uint64_t Q2 = (0x24924924ULL << 32) | 0x92492492ULL;
    for (uint32_t i = 0U; i < numGroupsOf6; ++i) {
        p64[3U * i]      = Q0;
        p64[3U * i + 1U] = Q1;
        p64[3U * i + 2U] = Q2;
    }
}

__aicore__ inline void FillPairVec(__ubuf__ float *dst, float a0, float a1) {
    reinterpret_cast<volatile __ubuf__ float *>(dst)[0] = a0;
    reinterpret_cast<volatile __ubuf__ float *>(dst)[1] = a1;
    const uint64_t pair = reinterpret_cast<volatile __ubuf__ uint64_t *>(dst)[0];
    __ubuf__ uint64_t *d64 = reinterpret_cast<__ubuf__ uint64_t *>(dst);
#pragma unroll
    for (uint32_t i = 1U; i < 32U; ++i) {
        d64[i] = pair;
    }
}

__aicore__ inline void VmulSplitBg(__ubuf__ float *dst, __ubuf__ float *src0,
                                   __ubuf__ float *cBg0, __ubuf__ float *cBg1,
                                   uint8_t rep, bool src0IsBg1) {
    const uint8_t repEven = static_cast<uint8_t>((static_cast<uint32_t>(rep) + 1U) >> 1);
    const uint8_t repOdd  = static_cast<uint8_t>(static_cast<uint32_t>(rep) >> 1);
    __ubuf__ float *sEven = src0IsBg1 ? cBg0 : cBg1;
    __ubuf__ float *sOdd  = src0IsBg1 ? cBg1 : cBg0;
    vmul(dst, src0, sEven, repEven, 1, 1, 1, 16, 16, 0);
    if (repOdd > 0U) {
        vmul(dst + 64U, src0 + 64U, sOdd, repOdd, 1, 1, 1, 16, 16, 0);
    }
}

__aicore__ inline void VmulSplitBgS32(__ubuf__ int32_t *dst, __ubuf__ int32_t *src0,
                                      __ubuf__ int32_t *cBg0, __ubuf__ int32_t *cBg1,
                                      uint8_t rep, bool src0IsBg1) {
    const uint8_t repEven = static_cast<uint8_t>((static_cast<uint32_t>(rep) + 1U) >> 1);
    const uint8_t repOdd  = static_cast<uint8_t>(static_cast<uint32_t>(rep) >> 1);
    __ubuf__ int32_t *sEven = src0IsBg1 ? cBg0 : cBg1;
    __ubuf__ int32_t *sOdd  = src0IsBg1 ? cBg1 : cBg0;
    vmul(dst, src0, sEven, repEven, 1, 1, 1, 16, 16, 0);
    if (repOdd > 0U) {
        vmul(dst + 64U, src0 + 64U, sOdd, repOdd, 1, 1, 1, 16, 16, 0);
    }
}

__aicore__ inline void VaddSplitBg(__ubuf__ float *dst, __ubuf__ float *src0,
                                   __ubuf__ float *cBg0, __ubuf__ float *cBg1,
                                   uint8_t rep, bool src0IsBg1) {
    const uint8_t repEven = static_cast<uint8_t>((static_cast<uint32_t>(rep) + 1U) >> 1);
    const uint8_t repOdd  = static_cast<uint8_t>(static_cast<uint32_t>(rep) >> 1);
    __ubuf__ float *sEven = src0IsBg1 ? cBg0 : cBg1;
    __ubuf__ float *sOdd  = src0IsBg1 ? cBg1 : cBg0;
    vadd(dst, src0, sEven, repEven, 1, 1, 1, 16, 16, 0);
    if (repOdd > 0U) {
        vadd(dst + 64U, src0 + 64U, sOdd, repOdd, 1, 1, 1, 16, 16, 0);
    }
}

struct AxisDivParams {
    float negStart;
    float scale;
    float inv;
    bool needScale;
};

__aicore__ inline AxisDivParams MakeAxisDivParams(float start, float sz, uint32_t rawBits) {
    AxisDivParams p;
    p.negStart = -start;
    const uint32_t rawExp = (rawBits >> 23) & 0xFFU;
    if (__builtin_expect((rawExp - 27U) <= 200U, 1)) {
        p.scale = 1.0f;
        p.needScale = false;
        p.inv = 1.0f / sz;
        return p;
    }
    p.scale = (rawExp < 27U) ? 18446744073709551616.0f : 5.421010862427522e-20f;
    p.needScale = true;
    p.inv = 1.0f / (sz * p.scale);
    return p;
}

// ============================================================================
// LEAF-PRESERVING INLINE HELPERS (ZERO CALL -> ZERO GM [X30] STACK PROLOGUE/SPILLS!)
// ============================================================================
__aicore__ inline void ComputeD3GridParams(
    const __ubuf__ float *stUb, const __ubuf__ float *szUb, const __ubuf__ float *enUb,
    AxisDivParams &p0, AxisDivParams &p1, AxisDivParams &p2,
    int32_t &stride1, int32_t &stride2, bool &anySub, bool &anyScale, bool &floatAsm) {
    const float st0 = stUb[0], st1 = stUb[1], st2 = stUb[2];
    const float sz0 = szUb[0], sz1 = szUb[1], sz2 = szUb[2];
    const float en0 = enUb[0], en1 = enUb[1], en2 = enUb[2];
    volatile const __ubuf__ uint32_t *szBits = reinterpret_cast<volatile const __ubuf__ uint32_t *>(szUb);
    p0 = MakeAxisDivParams(st0, sz0, szBits[0]);
    if (__builtin_expect(sz1 == sz0, 1)) {
        p1.negStart = -st1; p1.scale = p0.scale; p1.inv = p0.inv; p1.needScale = p0.needScale;
    } else {
        p1 = MakeAxisDivParams(st1, sz1, szBits[1]);
    }
    if (__builtin_expect(sz2 == sz0, 1)) {
        p2.negStart = -st2; p2.scale = p0.scale; p2.inv = p0.inv; p2.needScale = p0.needScale;
    } else if (sz2 == sz1) {
        p2.negStart = -st2; p2.scale = p1.scale; p2.inv = p1.inv; p2.needScale = p1.needScale;
    } else {
        p2 = MakeAxisDivParams(st2, sz2, szBits[2]);
    }
    const float span0 = en0 - st0;
    const float span1 = en1 - st1;
    const int32_t nv0 = static_cast<int32_t>(span0 / sz0) + 1;
    const int32_t nv1 = __builtin_expect((span1 == span0) && (sz1 == sz0), 1)
                        ? nv0
                        : (static_cast<int32_t>(span1 / sz1) + 1);
    const int64_t nv2 = static_cast<int64_t>((en2 - st2) * p2.scale * p2.inv) + 2LL;
    stride1 = nv0;
    stride2 = nv0 * nv1;
    anySub = (st0 != 0.0f) || (st1 != 0.0f) || (st2 != 0.0f);
    anyScale = p0.needScale || p1.needScale || p2.needScale;
    floatAsm = (static_cast<int64_t>(nv0) * static_cast<int64_t>(nv1) * nv2 <= (1LL << 24));
}

__aicore__ inline void ComputeD2GridParams(
    const __ubuf__ float *stUb, const __ubuf__ float *szUb, const __ubuf__ float *enUb,
    float &st0, float &st1, float &sz0, float &sz1,
    AxisDivParams &p0, AxisDivParams &p1, int32_t &nv0,
    bool &anySub, bool &sameSt, bool &sameSz, bool &anyScale, bool &floatAsm) {
    st0 = stUb[0]; st1 = stUb[1];
    sz0 = szUb[0]; sz1 = szUb[1];
    const float en0 = enUb[0], en1 = enUb[1];
    volatile const __ubuf__ uint32_t *szBits = reinterpret_cast<volatile const __ubuf__ uint32_t *>(szUb);
    p0 = MakeAxisDivParams(st0, sz0, szBits[0]);
    sameSz = (sz0 == sz1);
    if (__builtin_expect(sameSz, 1)) {
        p1.negStart = -st1; p1.scale = p0.scale; p1.inv = p0.inv; p1.needScale = p0.needScale;
    } else {
        p1 = MakeAxisDivParams(st1, sz1, szBits[1]);
    }
    nv0 = static_cast<int32_t>((en0 - st0) / sz0) + 1;
    const int64_t nv1 = static_cast<int64_t>((en1 - st1) * p1.scale * p1.inv) + 2LL;
    anySub = (st0 != 0.0f) || (st1 != 0.0f);
    sameSt = (st0 == st1);
    anyScale = p0.needScale || p1.needScale;
    floatAsm = (static_cast<int64_t>(nv0) * nv1 <= (1LL << 24));
}

__aicore__ inline void ScaleD3AxesFromUb(
    __ubuf__ float *a, __ubuf__ float *b, __ubuf__ float *c, uint8_t rep) {
    volatile __ubuf__ uint32_t *szBits = reinterpret_cast<volatile __ubuf__ uint32_t *>(0U);
    const uint32_t e0 = (szBits[0] >> 23) & 0xFFU;
    const uint32_t e1 = (szBits[1] >> 23) & 0xFFU;
    const uint32_t e2 = (szBits[2] >> 23) & 0xFFU;
    if ((e0 - 27U) > 200U) { float s = (e0 < 27U) ? 18446744073709551616.0f : 5.421010862427522e-20f; vmuls(a, a, s, rep, 1, 1, 8, 8); }
    if ((e1 - 27U) > 200U) { float s = (e1 < 27U) ? 18446744073709551616.0f : 5.421010862427522e-20f; vmuls(b, b, s, rep, 1, 1, 8, 8); }
    if ((e2 - 27U) > 200U) { float s = (e2 < 27U) ? 18446744073709551616.0f : 5.421010862427522e-20f; vmuls(c, c, s, rep, 1, 1, 8, 8); }
    pipe_barrier(PIPE_V);
}

// Native hardware VMUL.s32 exact 28-bit D=3 linearization (ZERO software split, ZERO read bank conflicts):
//   Inputs:  rx (BG_B), ry (BG_A), rz (BG_A) holding float32 quotients BEFORE truncation.
//   Scratch: wx (BG_A), wy (BG_B), wz (BG_B); wyIsBg1 == (wy is BG1) == anySub.
//   Stride vectors sit at fixed UB offsets 1024/1280/1536/1792 (0 live pointer regs!).
//   Output:  int32_t linear index in wx (BG_A).
__aicore__ inline void LinearizeD3S32(
    __ubuf__ float *wx, __ubuf__ float *wy, __ubuf__ float *wz,
    __ubuf__ float *rx, __ubuf__ float *ry, __ubuf__ float *rz,
    uint8_t rep, bool wyIsBg1) {
    __ubuf__ int32_t *wxI = reinterpret_cast<__ubuf__ int32_t *>(wx);
    __ubuf__ int32_t *wyI = reinterpret_cast<__ubuf__ int32_t *>(wy);
    __ubuf__ int32_t *wzI = reinterpret_cast<__ubuf__ int32_t *>(wz);
    __ubuf__ int32_t *rxI = reinterpret_cast<__ubuf__ int32_t *>(rx);
    __ubuf__ int32_t *rzI = reinterpret_cast<__ubuf__ int32_t *>(rz);
    __ubuf__ int32_t *s1Bg0 = reinterpret_cast<__ubuf__ int32_t *>(1024U);
    __ubuf__ int32_t *s1Bg1 = reinterpret_cast<__ubuf__ int32_t *>(1280U);
    __ubuf__ int32_t *s2Bg0 = reinterpret_cast<__ubuf__ int32_t *>(1536U);
    __ubuf__ int32_t *s2Bg1 = reinterpret_cast<__ubuf__ int32_t *>(1792U);
    vconv_f322s32z(wxI, rx, rep, 1, 1, 8, 8);
    vconv_f322s32z(wyI, ry, rep, 1, 1, 8, 8);
    vconv_f322s32z(wzI, rz, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    VmulSplitBgS32(rxI, wyI, s1Bg0, s1Bg1, rep, wyIsBg1);
    VmulSplitBgS32(rzI, wzI, s2Bg0, s2Bg1, rep, wyIsBg1);
    pipe_barrier(PIPE_V);
    vadd(wyI, wxI, rxI, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(wxI, wyI, rzI, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

// Native hardware VMUL.s32 exact 28-bit Flat AoS D=2 linearization:
//   Inputs:  qFlatI (BG_A) = interleaved int32 [q0, q1, ...], otherFlatI (BG_B) scratch.
//   Output:  int32_t linear index in otherFlatI (BG_B).
__aicore__ inline void LinearizeFlatD2S32(
    __ubuf__ int32_t *qFlatI, __ubuf__ int32_t *otherFlatI,
    __ubuf__ int32_t *strBg0I, __ubuf__ int32_t *strBg1I,
    uint32_t curPts, uint32_t a512Bytes, bool otherIsBg1) {
    const uint8_t rep = static_cast<uint8_t>((curPts + 63U) / 64U);
    __ubuf__ int32_t *rxI = otherFlatI;
    __ubuf__ int32_t *ryI = reinterpret_cast<__ubuf__ int32_t *>(reinterpret_cast<uintptr_t>(otherFlatI) + a512Bytes);
    SetMaskCount();
    set_vector_mask(0ULL, static_cast<uint64_t>(2U * curPts));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(rxI), reinterpret_cast<__ubuf__ uint32_t *>(qFlatI),
              reinterpret_cast<__ubuf__ uint32_t *>(qFlatI), 1, 1, 1, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(ryI), reinterpret_cast<__ubuf__ uint32_t *>(qFlatI),
              reinterpret_cast<__ubuf__ uint32_t *>(qFlatI), 1, 1, 2, 8, 0);
    SetMaskNorm();
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    pipe_barrier(PIPE_V);

    VmulSplitBgS32(qFlatI, ryI, strBg0I, strBg1I, rep, otherIsBg1);
    pipe_barrier(PIPE_V);
    vadd(rxI, rxI, qFlatI, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <uint32_t D>
__aicore__ inline void DeinterleaveF32(__ubuf__ float *posSlot,
                                       __ubuf__ float *px, __ubuf__ float *py, __ubuf__ float *pz,
                                       __ubuf__ uint32_t *pat3, uint32_t curPts) {
    SetMaskCount();
    set_vector_mask(0ULL, static_cast<uint64_t>(D * curPts));
    if constexpr (D == 2U) {
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(px),
                  reinterpret_cast<__ubuf__ uint32_t *>(posSlot), pat3, 1, 1, 1, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(py),
                  reinterpret_cast<__ubuf__ uint32_t *>(posSlot), pat3, 1, 1, 2, 8, 0);
    } else {
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(px),
                  reinterpret_cast<__ubuf__ uint32_t *>(posSlot), pat3, 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(py),
                  reinterpret_cast<__ubuf__ uint32_t *>(posSlot), pat3 + 16U, 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(pz),
                  reinterpret_cast<__ubuf__ uint32_t *>(posSlot), pat3 + 8U, 1, 1, 0, 8, 0);
    }
    SetMaskNorm();
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
}

// ============================================================================
// ZERO-CONFLICT, RACE-FREE D=3 VNCHWCONV WITH vld_va_reg
// ============================================================================
__aicore__ inline constexpr uint64_t PackVa4(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
    return (static_cast<uint64_t>((a0 >> 5) & 0x1FFFU)) |
           (static_cast<uint64_t>((a1 >> 5) & 0x1FFFU) << 16) |
           (static_cast<uint64_t>((a2 >> 5) & 0x1FFFU) << 32) |
           (static_cast<uint64_t>((a3 >> 5) & 0x1FFFU) << 48);
}

__aicore__ inline void VnchwconvB32Vld(__ubuf__ uint64_t *dstTab, __ubuf__ uint64_t *srcTab,
                                       uint8_t repeat, uint16_t dstRep, uint16_t srcRep) {
    vld_va_reg(VA0, dstTab, L128);
    vld_va_reg(VA1, dstTab, H128);
    vld_va_reg(VA2, srcTab, L128);
    vld_va_reg(VA3, srcTab, H128);
    scatter_vnchwconv_b32(VA0, VA2, repeat, dstRep, srcRep);
}

__aicore__ inline void VnchwconvB32Vld4(__ubuf__ uint64_t *dstTab, __ubuf__ uint64_t *srcTab,
                                        uint8_t repeat, uint16_t dstRep, uint16_t srcRep) {
    vld_va_reg(VA4, dstTab, L128);
    vld_va_reg(VA5, dstTab, H128);
    vld_va_reg(VA6, srcTab, L128);
    vld_va_reg(VA7, srcTab, H128);
    scatter_vnchwconv_b32(VA4, VA6, repeat, dstRep, srcRep);
}

__aicore__ inline void StoreD3FwdDstTabs(__ubuf__ uint64_t *t0, __ubuf__ uint64_t *t1, __ubuf__ uint64_t *t2,
                                         uint32_t x, uint32_t y, uint32_t z) {
    constexpr uint64_t INC4  = 0x0004000400040004ULL;
    constexpr uint64_t INC8  = 0x0008000800080008ULL;
    constexpr uint64_t INC12 = 0x000C000C000C000CULL;
    const uint64_t a = PackVa4(x + 0U * 32U, x + 1U * 32U, y + 0U * 32U, y + 1U * 32U);
    const uint64_t b = PackVa4(z + 0U * 32U, z + 1U * 32U, x + 2U * 32U, x + 3U * 32U);
    const uint64_t c = PackVa4(y + 2U * 32U, y + 3U * 32U, z + 2U * 32U, z + 3U * 32U);
    t0[0] = a;         t0[3] = a + INC4; t1[2] = a + INC8; t2[1] = a + INC12;
    t0[1] = b;         t1[0] = b + INC4; t1[3] = b + INC8; t2[2] = b + INC12;
    t0[2] = c;         t1[1] = c + INC4; t2[0] = c + INC8; t2[3] = c + INC12;
}

__aicore__ inline void StoreD3FwdSrcTabs(__ubuf__ uint64_t *t0, __ubuf__ uint64_t *t1, __ubuf__ uint64_t *t2,
                                         uint32_t base) {
    constexpr uint64_t INC1  = 0x0001000100010001ULL;
    constexpr uint64_t INC2  = 0x0002000200020002ULL;
    constexpr uint64_t INC12 = 0x000C000C000C000CULL;
    uint64_t q = PackVa4(base, base + 96U, base + 192U, base + 288U);
#pragma unroll
    for (uint32_t g = 0U; g < 4U; ++g) {
        t0[g] = q;
        t1[g] = q + INC1;
        t2[g] = q + INC2;
        q += INC12;
    }
}

__aicore__ inline void VnchwconvB16Vld(__ubuf__ uint64_t *dstTab, __ubuf__ uint64_t *srcTab,
                                       uint8_t repeat, uint16_t dstRep, uint16_t srcRep) {
    vld_va_reg(VA0, dstTab, L128);
    vld_va_reg(VA1, dstTab, H128);
    vld_va_reg(VA2, srcTab, L128);
    vld_va_reg(VA3, srcTab, H128);
    scatter_vnchwconv_b16(VA0, VA2, repeat, dstRep, srcRep);
}

__aicore__ inline void StoreF16D3FwdDstTabs(__ubuf__ uint64_t *t0, __ubuf__ uint64_t *t1, __ubuf__ uint64_t *t2,
                                            uint32_t hx, uint32_t hy, uint32_t hz) {
    t0[0] = PackVa4(hx + 0U * 32U,  hy + 0U * 32U,  hz + 0U * 32U,  hx + 1U * 32U);
    t0[1] = PackVa4(hy + 1U * 32U,  hz + 1U * 32U,  hx + 2U * 32U,  hy + 2U * 32U);
    t0[2] = PackVa4(hz + 2U * 32U,  hx + 3U * 32U,  hy + 3U * 32U,  hz + 3U * 32U);
    t0[3] = PackVa4(hx + 4U * 32U,  hy + 4U * 32U,  hz + 4U * 32U,  hx + 5U * 32U);
    t1[0] = PackVa4(hy + 5U * 32U,  hz + 5U * 32U,  hx + 6U * 32U,  hy + 6U * 32U);
    t1[1] = PackVa4(hz + 6U * 32U,  hx + 7U * 32U,  hy + 7U * 32U,  hz + 7U * 32U);
    t1[2] = PackVa4(hx + 8U * 32U,  hy + 8U * 32U,  hz + 8U * 32U,  hx + 9U * 32U);
    t1[3] = PackVa4(hy + 9U * 32U,  hz + 9U * 32U,  hx + 10U * 32U, hy + 10U * 32U);
    t2[0] = PackVa4(hz + 10U * 32U, hx + 11U * 32U, hy + 11U * 32U, hz + 11U * 32U);
    t2[1] = PackVa4(hx + 12U * 32U, hy + 12U * 32U, hz + 12U * 32U, hx + 13U * 32U);
    t2[2] = PackVa4(hy + 13U * 32U, hz + 13U * 32U, hx + 14U * 32U, hy + 14U * 32U);
    t2[3] = PackVa4(hz + 14U * 32U, hx + 15U * 32U, hy + 15U * 32U, hz + 15U * 32U);
}

__aicore__ inline void StoreF16D3InvTabs(__ubuf__ uint64_t *tDstA, __ubuf__ uint64_t *tSrcA,
                                         __ubuf__ uint64_t *tDstB, __ubuf__ uint64_t *tSrcB,
                                         uint32_t linOff, uint32_t permOff) {
    constexpr uint64_t INC1  = 0x0001000100010001ULL;
    constexpr uint64_t INC4  = 0x0004000400040004ULL;
    constexpr uint64_t INC8  = 0x0008000800080008ULL;
    constexpr uint64_t INC16 = 0x0010001000100010ULL;
    const uint64_t s0 = PackVa4(permOff + 0U * 32U, permOff + 2U * 32U, permOff + 4U * 32U, permOff + 6U * 32U);
    tSrcA[0] = s0;
    tSrcA[1] = s0 + INC8;
    tSrcA[2] = s0 + INC16;
    tSrcA[3] = s0 + INC16 + INC8;
    tSrcB[0] = tSrcA[0] + INC1;
    tSrcB[1] = tSrcA[1] + INC1;
    tSrcB[2] = tSrcA[2] + INC1;
    tSrcB[3] = tSrcA[3] + INC1;
    const uint64_t d0 = PackVa4(linOff + 0U * 32U, linOff + 1U * 32U, linOff + 2U * 32U, linOff + 3U * 32U);
    tDstA[0] = d0;
    tDstA[1] = d0 + INC4;
    tDstA[2] = d0 + INC8;
    tDstA[3] = d0 + INC8 + INC4;
    tDstB[0] = tDstA[0] + INC16;
    tDstB[1] = tDstA[1] + INC16;
    tDstB[2] = tDstA[2] + INC16;
    tDstB[3] = tDstA[3] + INC16;
}

__aicore__ inline void StoreF16D2FwdDstTabs(__ubuf__ uint64_t *tDst, uint32_t hx, uint32_t hy) {
    constexpr uint64_t INC2 = 0x0002000200020002ULL;
    const uint64_t d0 = PackVa4(hx + 0U * 32U, hy + 0U * 32U, hx + 1U * 32U, hy + 1U * 32U);
    tDst[0] = d0;
    tDst[1] = d0 + INC2;
    tDst[2] = d0 + INC2 + INC2;
    tDst[3] = d0 + INC2 + INC2 + INC2;
}

__aicore__ inline void StoreF16D2FwdSrcTabs(__ubuf__ uint64_t *tSrc, uint32_t base) {
    constexpr uint64_t INC4 = 0x0004000400040004ULL;
    const uint64_t s0 = PackVa4(base + 0U * 32U, base + 1U * 32U, base + 2U * 32U, base + 3U * 32U);
    tSrc[0] = s0;
    tSrc[1] = s0 + INC4;
    tSrc[2] = s0 + INC4 + INC4;
    tSrc[3] = s0 + INC4 + INC4 + INC4;
}

__aicore__ inline void StoreF32D2FwdDstTabs(__ubuf__ uint64_t *tDst0, __ubuf__ uint64_t *tDst1,
                                            uint32_t px, uint32_t py) {
    constexpr uint64_t INC1 = 0x0001000100010001ULL;
    constexpr uint64_t INC4 = 0x0004000400040004ULL;
    uint64_t d = PackVa4(px + 0U * 32U, px + 8U * 32U, py + 0U * 32U, py + 8U * 32U);
#pragma unroll
    for (uint32_t g = 0U; g < 4U; ++g) {
        tDst0[g] = d;
        tDst1[g] = d + INC4;
        d += INC1;
    }
}

__aicore__ inline void StoreF32D2FwdSrcTabs(__ubuf__ uint64_t *tSrc0, __ubuf__ uint64_t *tSrc1,
                                            uint32_t base) {
    constexpr uint64_t INC1 = 0x0001000100010001ULL;
    constexpr uint64_t INC8 = 0x0008000800080008ULL;
    uint64_t q = PackVa4(base + 0U * 32U, base + 2U * 32U, base + 4U * 32U, base + 6U * 32U);
#pragma unroll
    for (uint32_t g = 0U; g < 4U; ++g) {
        tSrc0[g] = q;
        tSrc1[g] = q + INC1;
        q += INC8;
    }
}

__aicore__ inline void StoreF32D2InvTabs(__ubuf__ uint64_t *tDst, __ubuf__ uint64_t *tSrc,
                                         uint32_t linOff, uint32_t permOff) {
    constexpr uint64_t INC2 = 0x0002000200020002ULL;
    constexpr uint64_t INC4 = 0x0004000400040004ULL;
    const uint64_t s0 = PackVa4(permOff + 0U * 32U, permOff + 1U * 32U, permOff + 2U * 32U, permOff + 3U * 32U);
    tSrc[0] = s0;
    tSrc[1] = s0 + INC4;
    tSrc[2] = s0 + INC4 + INC4;
    tSrc[3] = s0 + INC4 + INC4 + INC4;
    const uint64_t d0 = PackVa4(linOff + 0U * 32U, linOff + 8U * 32U, linOff + 1U * 32U, linOff + 9U * 32U);
    tDst[0] = d0;
    tDst[1] = d0 + INC2;
    tDst[2] = d0 + INC2 + INC2;
    tDst[3] = d0 + INC2 + INC2 + INC2;
}

__aicore__ inline void StoreInvTabs(__ubuf__ uint64_t *tDst, __ubuf__ uint64_t *tSrc,
                                    uint32_t linOff, uint32_t permOff) {
    const uint64_t s0 = PackVa4(permOff + 0U * 32U, permOff + 2U * 32U, permOff + 4U * 32U, permOff + 6U * 32U);
    tSrc[0] = s0;
    tSrc[1] = s0 + 0x0008000800080008ULL;
    tSrc[2] = s0 + 0x0001000100010001ULL;
    tSrc[3] = s0 + 0x0009000900090009ULL;
    const uint64_t d0 = PackVa4(linOff + 0U * 32U, linOff + 8U * 32U, linOff + 1U * 32U, linOff + 9U * 32U);
    tDst[0] = d0;
    tDst[1] = d0 + 0x0002000200020002ULL;
    tDst[2] = d0 + 0x0004000400040004ULL;
    tDst[3] = d0 + 0x0006000600060006ULL;
}

// ============================================================================
// Direct DMA Load/Store Helpers + 910B4 96 MiB L2 Pos-Only Bypass Law (AscendC::L2CacheAlter)
// ============================================================================
// Empirically verified on Ascend 910B4 (96 MiB = 100.66 MB L2) across Fresh-H2D and True Dirty-L2:
//   - totalIo < 101 MB: both pos & out fit cleanly in 96 MiB L2 -> cache both.
//   - totalIo >= 101 MB: bypass ONLY streaming input pos (NEVER bypass out; uncached MTE3 stores
//     cap write bandwidth at ~650 GB/s vs 1,150-1,472 GB/s with write-allocate L2 coalescing!).
// ============================================================================
template <typename T, bool ENABLE_L2_BYPASS>
__aicore__ inline void ApplyL2Knapsack(__gm__ T *&posPtr, __gm__ int64_t *&outPtr,
                                       uint64_t posBytes, uint64_t outBytes) {
#if defined(L2_CACHE_HINT) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    if constexpr (ENABLE_L2_BYPASS) {
        if (__builtin_expect(posBytes + outBytes >= 101000000ULL, 0)) {
            posPtr = AscendC::L2CacheAlter<T>(posPtr, AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
    }
    (void)outPtr;
#else
    (void)posPtr; (void)outPtr; (void)posBytes; (void)outBytes;
#endif
}

__aicore__ inline void LoadPosAlignF32(
    __ubuf__ float *dstUb, __gm__ float *srcGm, uint32_t inBytes) {
    copy_gm_to_ubuf_align_b32(dstUb, srcGm, 0, 1, inBytes, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
}

__aicore__ inline void LoadPosAlignF16(
    __ubuf__ half *dstUb, __gm__ half *srcGm, uint32_t inBytes) {
    copy_gm_to_ubuf_align_b16(dstUb, srcGm, 0, 1, inBytes, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
}

__aicore__ inline void StoreOutAlignI64(
    __gm__ int64_t *dstGm, __ubuf__ int64_t *srcUb, uint32_t outBytes) {
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t *>(dstGm),
                              reinterpret_cast<__ubuf__ uint32_t *>(srcUb),
                              0, 1, outBytes, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
}

template <typename T>
__aicore__ inline void LoadPosGen(__ubuf__ T *dstUb, __gm__ T *posBaseGm,
                                  uint32_t off, uint32_t curPts, uint32_t D) {
    const uint32_t inBytes = curPts * D * static_cast<uint32_t>(sizeof(T));
    __gm__ T *srcGm = posBaseGm + static_cast<uint64_t>(off) * D;
    if (__builtin_expect((inBytes & 31U) == 0U, 1)) {
        copy_gm_to_ubuf(dstUb, srcGm, 0, 1, static_cast<uint16_t>(inBytes / 32U), 0, 0);
    } else if constexpr (sizeof(T) == 2U) {
        LoadPosAlignF16(dstUb, srcGm, inBytes);
    } else {
        LoadPosAlignF32(dstUb, srcGm, inBytes);
    }
}

__aicore__ inline void StoreOutGen(__gm__ int64_t *outBaseGm, uint32_t off,
                                   __ubuf__ int64_t *srcUb, uint32_t curPts) {
    const uint32_t outBytes = curPts * 8U;
    if (__builtin_expect((outBytes & 31U) == 0U, 1)) {
        copy_ubuf_to_gm(outBaseGm + off, srcUb, 0, 1, static_cast<uint16_t>(outBytes / 32U), 0, 0);
    } else {
        StoreOutAlignI64(outBaseGm + off, srcUb, outBytes);
    }
}

// ============================================================================

__aicore__ inline void FillTripleVec6Base(__ubuf__ float *dst, float a, float b, float c) {
    volatile __ubuf__ float *df = reinterpret_cast<volatile __ubuf__ float *>(dst);
    df[0] = a; df[1] = b; df[2] = c;
    df[3] = a; df[4] = b; df[5] = c;
    volatile __ubuf__ uint64_t *d64v = reinterpret_cast<volatile __ubuf__ uint64_t *>(dst);
    const uint64_t p0 = d64v[0];
    const uint64_t p1 = d64v[1];
    const uint64_t p2 = d64v[2];
    __ubuf__ uint64_t *d64 = reinterpret_cast<__ubuf__ uint64_t *>(dst);
    d64[3]  = p0; d64[4]  = p1; d64[5]  = p2;
    d64[6]  = p0; d64[7]  = p1; d64[8]  = p2;
    d64[9]  = p0; d64[10] = p1; d64[11] = p2;
}

__aicore__ inline void VaddTripleBg(__ubuf__ float *dst, __ubuf__ float *src0,
                                    __ubuf__ float *vec6, uint8_t rep6) {
    vadd(dst +   0U, src0 +   0U, vec6 +   0U, rep6, 1, 1, 1, 48, 48, 0);
    vadd(dst +  64U, src0 +  64U, vec6 +  64U, rep6, 1, 1, 1, 48, 48, 0);
    vadd(dst + 128U, src0 + 128U, vec6 + 128U, rep6, 1, 1, 1, 48, 48, 0);
    vadd(dst + 192U, src0 + 192U, vec6 + 192U, rep6, 1, 1, 1, 48, 48, 0);
    vadd(dst + 256U, src0 + 256U, vec6 + 256U, rep6, 1, 1, 1, 48, 48, 0);
    vadd(dst + 320U, src0 + 320U, vec6 + 320U, rep6, 1, 1, 1, 48, 48, 0);
}

__aicore__ inline void VmulTripleBg(__ubuf__ float *dst, __ubuf__ float *src0,
                                    __ubuf__ float *vec6, uint8_t rep6) {
    vmul(dst +   0U, src0 +   0U, vec6 +   0U, rep6, 1, 1, 1, 48, 48, 0);
    vmul(dst +  64U, src0 +  64U, vec6 +  64U, rep6, 1, 1, 1, 48, 48, 0);
    vmul(dst + 128U, src0 + 128U, vec6 + 128U, rep6, 1, 1, 1, 48, 48, 0);
    vmul(dst + 192U, src0 + 192U, vec6 + 192U, rep6, 1, 1, 1, 48, 48, 0);
    vmul(dst + 256U, src0 + 256U, vec6 + 256U, rep6, 1, 1, 1, 48, 48, 0);
    vmul(dst + 320U, src0 + 320U, vec6 + 320U, rep6, 1, 1, 1, 48, 48, 0);
}

// ============================================================================
// UNIVERSAL FLAT-FIRST D=3 TILE COMPUTE (ISOTROPIC + ANISOTROPIC + SCALE + 28-BIT)
//   Executes flat (pos - start) * inv -> vconv_f322f32z/s32z BEFORE 3x fwd VnchwconvB32,
//   freeing curPos immediately for early MTE2 prefetch and cutting 9x vector ops to 3x!
//   flags bits: 1=anySub, 2=sameSt, 4=sameSz, 8=anyScale, 16=floatAsm
// ============================================================================
template <uint32_t ARR_512, uint32_t FLAT_A_OFF, uint32_t PY_OFF, uint32_t PZ_OFF, uint32_t FLAT_B_OFF,
          uint32_t NEG_ST6_OFF, uint32_t INV6_OFF, uint32_t SCL6_OFF,
          bool HAS_PREFETCH, bool ALIGNED_PREFETCH, bool LATE_WAIT_OUT>
__aicore__ inline void ComputeFlatD3Tile(
    __ubuf__ float *curPos, __ubuf__ int64_t *curOut,
    uint32_t curPts, float ns0, float inv0, float fs1, float fs2, uint32_t flags,
    bool doPrefetch = false, __gm__ float *posGm = nullptr, uint32_t pOff = 0U, uint32_t nPts = 0U,
    event_t curEv = EVENT_ID0, bool waitOut = false) {
    const uint8_t vnRep = static_cast<uint8_t>((curPts + 127U) >> 7);
    const uint8_t rep   = static_cast<uint8_t>(static_cast<uint32_t>(vnRep) << 1);
    const uint8_t rep3  = static_cast<uint8_t>((3U * curPts + 63U) / 64U);
    const uint8_t rep64 = static_cast<uint8_t>((curPts + 31U) / 32U);
    const uint16_t fwdDstRep = (vnRep > 1U) ? 16U : 0U;
    const uint16_t fwdSrcRep = (vnRep > 1U) ? 48U : 0U;
    const uint16_t invStride = (vnRep > 1U) ? 16U : 0U;

    __ubuf__ float *flatA = reinterpret_cast<__ubuf__ float *>(FLAT_A_OFF);
    __ubuf__ float *flatB = reinterpret_cast<__ubuf__ float *>(FLAT_B_OFF);
    __ubuf__ float *pyF   = reinterpret_cast<__ubuf__ float *>(PY_OFF);
    __ubuf__ float *pzF   = reinterpret_cast<__ubuf__ float *>(PZ_OFF);

    if (__builtin_expect((flags & 15U) == 7U, 1)) {
        // Opposite-BG ping-pong: curPos(BG0) -> flatB(BG1) -> flatA(BG0) -> flatB(BG1)
        vadds(flatB, curPos, ns0, rep3, 1, 1, 8, 8);
        if constexpr (HAS_PREFETCH) {
            if (doPrefetch) {
                set_flag(PIPE_V, PIPE_MTE2, curEv);
                wait_flag(PIPE_V, PIPE_MTE2, curEv);
                if constexpr (ALIGNED_PREFETCH) {
                    copy_gm_to_ubuf(curPos, posGm + static_cast<uint64_t>(pOff) * 3U, 0, 1,
                                    static_cast<uint16_t>((nPts * 12U + 31U) / 32U), 0, 0);
                } else {
                    LoadPosGen<float>(curPos, posGm, pOff, nPts, 3U);
                }
                set_flag(PIPE_MTE2, PIPE_V, curEv);
            }
        }
        pipe_barrier(PIPE_V);
        vmuls(flatA, flatB, inv0, rep3, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        const bool anySub   = (flags & 1U) != 0U;
        const bool sameSt   = (flags & 2U) != 0U;
        const bool sameSz   = (flags & 4U) != 0U;
        const bool anyScale = (flags & 8U) != 0U;
        __ubuf__ float *src = curPos;
        if (anySub) {
            if (sameSt) vadds(flatA, curPos, ns0, rep3, 1, 1, 8, 8);
            else        VaddTripleBg(flatA, curPos, reinterpret_cast<__ubuf__ float *>(NEG_ST6_OFF), vnRep);
            if constexpr (HAS_PREFETCH) {
                if (doPrefetch) {
                    set_flag(PIPE_V, PIPE_MTE2, curEv);
                    wait_flag(PIPE_V, PIPE_MTE2, curEv);
                    if constexpr (ALIGNED_PREFETCH) {
                        copy_gm_to_ubuf(curPos, posGm + static_cast<uint64_t>(pOff) * 3U, 0, 1,
                                        static_cast<uint16_t>((nPts * 12U + 31U) / 32U), 0, 0);
                    } else {
                        LoadPosGen<float>(curPos, posGm, pOff, nPts, 3U);
                    }
                    set_flag(PIPE_MTE2, PIPE_V, curEv);
                }
            }
            src = flatA;
            pipe_barrier(PIPE_V);
        }
        if (__builtin_expect(anyScale, 0)) {
            VmulTripleBg(flatA, src, reinterpret_cast<__ubuf__ float *>(SCL6_OFF), vnRep);
            if constexpr (HAS_PREFETCH) {
                if (doPrefetch && !anySub) {
                    set_flag(PIPE_V, PIPE_MTE2, curEv);
                    wait_flag(PIPE_V, PIPE_MTE2, curEv);
                    if constexpr (ALIGNED_PREFETCH) {
                        copy_gm_to_ubuf(curPos, posGm + static_cast<uint64_t>(pOff) * 3U, 0, 1,
                                        static_cast<uint16_t>((nPts * 12U + 31U) / 32U), 0, 0);
                    } else {
                        LoadPosGen<float>(curPos, posGm, pOff, nPts, 3U);
                    }
                    set_flag(PIPE_MTE2, PIPE_V, curEv);
                }
            }
            src = flatA;
            pipe_barrier(PIPE_V);
        }
        if (sameSz) vmuls(flatA, src, inv0, rep3, 1, 1, 8, 8);
        else        VmulTripleBg(flatA, src, reinterpret_cast<__ubuf__ float *>(INV6_OFF), vnRep);
        if constexpr (HAS_PREFETCH) {
            if (doPrefetch && !anySub && !anyScale) {
                set_flag(PIPE_V, PIPE_MTE2, curEv);
                wait_flag(PIPE_V, PIPE_MTE2, curEv);
                if constexpr (ALIGNED_PREFETCH) {
                    copy_gm_to_ubuf(curPos, posGm + static_cast<uint64_t>(pOff) * 3U, 0, 1,
                                    static_cast<uint16_t>((nPts * 12U + 31U) / 32U), 0, 0);
                } else {
                    LoadPosGen<float>(curPos, posGm, pOff, nPts, 3U);
                }
                set_flag(PIPE_MTE2, PIPE_V, curEv);
            }
        }
        pipe_barrier(PIPE_V);
    }

    const bool floatAsm = (flags & 16U) != 0U;
    if (__builtin_expect(floatAsm, 1)) {
        vconv_f322f32z(flatB, flatA, rep3, 1, 1, 8, 8);
    } else {
        vconv_f322s32z(reinterpret_cast<__ubuf__ int32_t *>(flatB), flatA, rep3, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);

    VnchwconvB32Vld(reinterpret_cast<__ubuf__ uint64_t *>(128U),
                    reinterpret_cast<__ubuf__ uint64_t *>(224U), vnRep, fwdDstRep, fwdSrcRep);
    scatter_vnchwconv_b32(VA4, VA6, vnRep, fwdDstRep, fwdSrcRep);
    pipe_barrier(PIPE_V);
    VnchwconvB32Vld(reinterpret_cast<__ubuf__ uint64_t *>(192U),
                    reinterpret_cast<__ubuf__ uint64_t *>(288U), vnRep, fwdDstRep, fwdSrcRep);
    pipe_barrier(PIPE_V);

    if (__builtin_expect(floatAsm, 1)) {
        vaxpy(flatA, pyF, fs1, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vaxpy(flatA, pzF, fs2, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        __ubuf__ int32_t *pxI   = reinterpret_cast<__ubuf__ int32_t *>(flatA);
        __ubuf__ int32_t *tmpYI = reinterpret_cast<__ubuf__ int32_t *>(flatB);
        __ubuf__ int32_t *tmpZI = reinterpret_cast<__ubuf__ int32_t *>(FLAT_B_OFF + ARR_512);
        __ubuf__ int32_t *s1Bg0 = reinterpret_cast<__ubuf__ int32_t *>(1024U);
        __ubuf__ int32_t *s1Bg1 = reinterpret_cast<__ubuf__ int32_t *>(1280U);
        __ubuf__ int32_t *s2Bg0 = reinterpret_cast<__ubuf__ int32_t *>(1536U);
        __ubuf__ int32_t *s2Bg1 = reinterpret_cast<__ubuf__ int32_t *>(1792U);
        VmulSplitBgS32(tmpYI, reinterpret_cast<__ubuf__ int32_t *>(pyF), s1Bg0, s1Bg1, rep, true);
        VmulSplitBgS32(tmpZI, reinterpret_cast<__ubuf__ int32_t *>(pzF), s2Bg0, s2Bg1, rep, true);
        pipe_barrier(PIPE_V);
        vadd(pxI, pxI, tmpYI, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(pxI, pxI, tmpZI, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    VnchwconvB32Vld(reinterpret_cast<__ubuf__ uint64_t *>(320U),
                    reinterpret_cast<__ubuf__ uint64_t *>(352U), vnRep, invStride, invStride);
    pipe_barrier(PIPE_V);
    if constexpr (LATE_WAIT_OUT) {
        if (waitOut) wait_flag(PIPE_MTE3, PIPE_V, curEv);
    }

    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    if (__builtin_expect(floatAsm, 1)) {
        vconv_f322s64z(curOut, flatB, rep64, 1, 1, 8, 4);
    } else {
        vconv_s322s64(curOut, reinterpret_cast<__ubuf__ int32_t *>(flatB), rep64, 1, 1, 8, 4);
    }
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
}

// // COMPACT ZERO-BG-CONFLICT 6-SCRATCH D=3 VNCHWCONV COMPUTE (ZERO GM [X30] SPILLS!)
//   BG0 (0 mod 512):   py, pz, qx, outSlot
//   BG1 (256 mod 512): px, qy, qz
//   flags bits: 1=anySub, 2=anyScale, 4=floatAsm (1 reg instead of 9!)
// ============================================================================
template <bool WAIT_INV_EV2 = false, bool LATE_WAIT_OUT = false>
__aicore__ inline void ComputeVmulsD3Vnchwconv0Cflt(
    __ubuf__ float *px, __ubuf__ float *py, __ubuf__ float *pz,
    __ubuf__ float *qx, __ubuf__ float *qy, __ubuf__ float *qz,
    __ubuf__ int64_t *outSlot,
    __ubuf__ uint64_t *tInvDstS, __ubuf__ uint64_t *tInvSrcS,
    __ubuf__ uint64_t *tInvDstN, __ubuf__ uint64_t *tInvSrcN,
    uint32_t curPts, uint8_t vnRep,
    float ns0, float ns1, float ns2,
    float inv0, float inv1, float inv2,
    float fs1, float fs2,
    bool anySub, bool anyScale, bool floatAsm,
    bool waitOut = false, event_t outEv = EVENT_ID0) {
    const uint8_t rep = static_cast<uint8_t>(static_cast<uint32_t>(vnRep) << 1);
    const uint8_t rep64 = static_cast<uint8_t>((curPts + 31U) / 32U);
    const uint16_t invStride = (vnRep > 1U) ? 16U : 0U;

    __ubuf__ float *rx, *ry, *rz, *wx, *wy, *wz, *linOut;
    __ubuf__ uint64_t *invDstTab, *invSrcTab;

    if (anySub) {
        vadds(qx, px, ns0, rep, 1, 1, 8, 8);
        vadds(qy, py, ns1, rep, 1, 1, 8, 8);
        vadds(qz, pz, ns2, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (__builtin_expect(anyScale, 0)) {
        ScaleD3AxesFromUb(anySub ? qx : px, anySub ? qy : py, anySub ? qz : pz, rep);
    }
    if (anySub) {
        vmuls(px, qx, inv0, rep, 1, 1, 8, 8);
        vmuls(py, qy, inv1, rep, 1, 1, 8, 8);
        vmuls(pz, qz, inv2, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        rx = px; ry = py; rz = pz;
        wx = qx; wy = qy; wz = qz;
        linOut = px;
        invDstTab = tInvDstS;
        invSrcTab = tInvSrcS;
    } else {
        vmuls(qx, px, inv0, rep, 1, 1, 8, 8);
        vmuls(qy, py, inv1, rep, 1, 1, 8, 8);
        vmuls(qz, pz, inv2, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        rx = qx; ry = qy; rz = qz;
        wx = px; wy = py; wz = pz;
        linOut = qy;
        invDstTab = tInvDstN;
        invSrcTab = tInvSrcN;
    }

    if (__builtin_expect(floatAsm, 1)) {
        vconv_f322f32z(wx, rx, rep, 1, 1, 8, 8);
        vconv_f322f32z(wy, ry, rep, 1, 1, 8, 8);
        vconv_f322f32z(wz, rz, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vaxpy(wx, wy, fs1, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vaxpy(wx, wz, fs2, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        LinearizeD3S32(wx, wy, wz, rx, ry, rz, rep, anySub);
    }

    if constexpr (WAIT_INV_EV2) wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    VnchwconvB32Vld(invDstTab, invSrcTab, vnRep, invStride, invStride);
    pipe_barrier(PIPE_V);
    if constexpr (LATE_WAIT_OUT) {
        if (waitOut) wait_flag(PIPE_MTE3, PIPE_V, outEv);
    }

    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    if (__builtin_expect(floatAsm, 1)) {
        vconv_f322s64z(outSlot, linOut, rep64, 1, 1, 8, 4);
    } else {
        vconv_s322s64(outSlot, reinterpret_cast<__ubuf__ int32_t *>(linOut), rep64, 1, 1, 8, 4);
    }
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
}

// ============================================================================
// COMPACT ZERO-BG-CONFLICT SoA D=3 COMPUTE (Single-Core Tiny Class)
//   BG0: qx, py, pz   |   BG1: px, qy, qz
// ============================================================================
template <bool LATE_WAIT_OUT = false>
__aicore__ inline void ComputeVmulsSoAD3ZeroCflt(
    __ubuf__ float *px, __ubuf__ float *py, __ubuf__ float *pz,
    __ubuf__ float *qx, __ubuf__ float *qy, __ubuf__ float *qz,
    __ubuf__ int64_t *outSlot, uint32_t curPts,
    float ns0, float ns1, float ns2,
    float inv0, float inv1, float inv2,
    float fs1, float fs2,
    bool anySub, bool anyScale, bool floatAsm,
    bool waitOut = false, event_t outEv = EVENT_ID0) {
    const uint8_t rep = static_cast<uint8_t>((curPts + 63U) / 64U);
    const uint8_t rep64 = static_cast<uint8_t>((curPts + 31U) / 32U);
    __ubuf__ float *rx, *ry, *rz, *wx, *wy, *wz;

    if (anySub) {
        vadds(qx, px, ns0, rep, 1, 1, 8, 8);
        vadds(qy, py, ns1, rep, 1, 1, 8, 8);
        vadds(qz, pz, ns2, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if (__builtin_expect(anyScale, 0)) ScaleD3AxesFromUb(qx, qy, qz, rep);
        vmuls(px, qx, inv0, rep, 1, 1, 8, 8);
        vmuls(py, qy, inv1, rep, 1, 1, 8, 8);
        vmuls(pz, qz, inv2, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        rx = px; ry = py; rz = pz;
        wx = qx; wy = qy; wz = qz;
    } else {
        if (__builtin_expect(anyScale, 0)) ScaleD3AxesFromUb(px, py, pz, rep);
        vmuls(qx, px, inv0, rep, 1, 1, 8, 8);
        vmuls(qy, py, inv1, rep, 1, 1, 8, 8);
        vmuls(qz, pz, inv2, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        rx = qx; ry = qy; rz = qz;
        wx = px; wy = py; wz = pz;
    }

    if (__builtin_expect(floatAsm, 1)) {
        vconv_f322f32z(wx, rx, rep, 1, 1, 8, 8);
        vconv_f322f32z(wy, ry, rep, 1, 1, 8, 8);
        vconv_f322f32z(wz, rz, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vaxpy(wx, wy, fs1, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vaxpy(wx, wz, fs2, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if constexpr (LATE_WAIT_OUT) {
            if (waitOut) wait_flag(PIPE_MTE3, PIPE_V, outEv);
        }
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_f322s64z(outSlot, wx, rep64, 1, 1, 8, 4);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    } else {
        LinearizeD3S32(wx, wy, wz, rx, ry, rz, rep, anySub);
        if constexpr (LATE_WAIT_OUT) {
            if (waitOut) wait_flag(PIPE_MTE3, PIPE_V, outEv);
        }
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_s322s64(outSlot, reinterpret_cast<__ubuf__ int32_t *>(wx), rep64, 1, 1, 8, 4);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    }
}

// ============================================================================
// COMPACT ZERO-DUPLICATION FLAT AoS D=2 COMPUTE + LINEARIZE (ZERO GM [X30] SPILLS!)
//   Fixed constant-vector UB offsets: negSt(256/512), inv(768/1024), str(1280/1536), scl(1792/2048).
//   flags bits: 1=anySub, 2=sameSt, 4=sameSz, 8=anyScale, 16=floatAsm (1 reg instead of 13!).
// ============================================================================
template <bool LATE_WAIT_OUT = false, bool ALLOW_S32 = true>
__aicore__ inline void LinearizeFlatD2FromCur(
    __ubuf__ float *curFlat, __ubuf__ float *qFlat, __ubuf__ int64_t *outDst,
    uint32_t curPts, uint32_t a512Bytes,
    bool curIsBg1, bool floatAsm,
    bool waitOut = false, event_t outEv = EVENT_ID0) {
    const uint8_t rep2  = static_cast<uint8_t>((2U * curPts + 63U) / 64U);
    const uint8_t rep64 = static_cast<uint8_t>((curPts + 31U) / 32U);
    __ubuf__ float *strBg1 = reinterpret_cast<__ubuf__ float *>(1280U);
    __ubuf__ float *strBg0 = reinterpret_cast<__ubuf__ float *>(1536U);

    if (!ALLOW_S32 || __builtin_expect(floatAsm, 1)) {
        vconv_f322f32z(qFlat, curFlat, rep2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        VmulSplitBg(curFlat, qFlat, strBg0, strBg1, rep2, !curIsBg1);
        pipe_barrier(PIPE_V);
        vcpadd(qFlat, curFlat, rep64, 1, 1, 8);
        pipe_barrier(PIPE_V);
        if constexpr (LATE_WAIT_OUT) {
            if (waitOut) wait_flag(PIPE_MTE3, PIPE_V, outEv);
        }
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_f322s64z(outDst, qFlat, rep64, 1, 1, 8, 4);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    } else if constexpr (ALLOW_S32) {
        __ubuf__ int32_t *qFlatI   = reinterpret_cast<__ubuf__ int32_t *>(qFlat);
        __ubuf__ int32_t *curFlatI = reinterpret_cast<__ubuf__ int32_t *>(curFlat);
        vconv_f322s32z(qFlatI, curFlat, rep2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        LinearizeFlatD2S32(qFlatI, curFlatI,
                           reinterpret_cast<__ubuf__ int32_t *>(strBg0),
                           reinterpret_cast<__ubuf__ int32_t *>(strBg1),
                           curPts, a512Bytes, curIsBg1);
        if constexpr (LATE_WAIT_OUT) {
            if (waitOut) wait_flag(PIPE_MTE3, PIPE_V, outEv);
        }
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_s322s64(outDst, curFlatI, rep64, 1, 1, 8, 4);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    }
}

template <bool HAS_PREFETCH, bool ALIGNED_PREFETCH, bool LATE_WAIT_OUT, bool ALLOW_S32 = true>
__aicore__ inline void ComputeFlatD2Tile(
    __ubuf__ float *posSrc, __ubuf__ float *tmpUb, __ubuf__ float *midUb, __ubuf__ int64_t *outDst,
    float negStScalar, float invScalar,
    uint32_t curPts, uint32_t a512Bytes, uint32_t flags,
    bool doPrefetch = false, __gm__ float *posGm = nullptr, uint32_t nOff = 0U, uint32_t nPts = 0U,
    event_t inEv = EVENT_ID0, bool waitOut = false, event_t outEv = EVENT_ID0) {
    const uint8_t rep2 = static_cast<uint8_t>((2U * curPts + 63U) / 64U);
    __ubuf__ float *negStBg1 = reinterpret_cast<__ubuf__ float *>(256U);
    __ubuf__ float *negStBg0 = reinterpret_cast<__ubuf__ float *>(512U);
    __ubuf__ float *invBg1   = reinterpret_cast<__ubuf__ float *>(768U);
    __ubuf__ float *invBg0   = reinterpret_cast<__ubuf__ float *>(1024U);
    __ubuf__ float *sclBg1   = reinterpret_cast<__ubuf__ float *>(1792U);
    __ubuf__ float *sclBg0   = reinterpret_cast<__ubuf__ float *>(2048U);
    const bool anySub   = (flags & 1U) != 0U;
    const bool sameSt   = (flags & 2U) != 0U;
    const bool sameSz   = (flags & 4U) != 0U;
    const bool anyScale = (flags & 8U) != 0U;
    const bool floatAsm = (flags & 16U) != 0U;
    __ubuf__ float *cur = posSrc; // Always BG0
    bool curIsBg1 = false;

    if (anySub) {
        if (sameSt) vadds(tmpUb, cur, negStScalar, rep2, 1, 1, 8, 8);
        else        VaddSplitBg(tmpUb, cur, negStBg0, negStBg1, rep2, false);
        if constexpr (HAS_PREFETCH) {
            if (doPrefetch) {
                set_flag(PIPE_V, PIPE_MTE2, inEv);
                wait_flag(PIPE_V, PIPE_MTE2, inEv);
                if constexpr (ALIGNED_PREFETCH) {
                    copy_gm_to_ubuf(posSrc, posGm + static_cast<uint64_t>(nOff) * 2U, 0, 1,
                                    static_cast<uint16_t>((nPts * 8U + 31U) / 32U), 0, 0);
                } else {
                    LoadPosGen<float>(posSrc, posGm, nOff, nPts, 2U);
                }
                set_flag(PIPE_MTE2, PIPE_V, inEv);
            }
        }
        cur = tmpUb;
        curIsBg1 = true;
        pipe_barrier(PIPE_V);
    }
    if (__builtin_expect(anyScale, 0)) {
        __ubuf__ float *dst = curIsBg1 ? midUb : tmpUb;
        VmulSplitBg(dst, cur, sclBg0, sclBg1, rep2, curIsBg1);
        if constexpr (HAS_PREFETCH) {
            if (doPrefetch && !anySub) {
                set_flag(PIPE_V, PIPE_MTE2, inEv);
                wait_flag(PIPE_V, PIPE_MTE2, inEv);
                if constexpr (ALIGNED_PREFETCH) {
                    copy_gm_to_ubuf(posSrc, posGm + static_cast<uint64_t>(nOff) * 2U, 0, 1,
                                    static_cast<uint16_t>((nPts * 8U + 31U) / 32U), 0, 0);
                } else {
                    LoadPosGen<float>(posSrc, posGm, nOff, nPts, 2U);
                }
                set_flag(PIPE_MTE2, PIPE_V, inEv);
            }
        }
        cur = dst;
        curIsBg1 = !curIsBg1;
        pipe_barrier(PIPE_V);
    }
    {
        __ubuf__ float *dst = curIsBg1 ? midUb : tmpUb;
        if (sameSz) vmuls(dst, cur, invScalar, rep2, 1, 1, 8, 8);
        else        VmulSplitBg(dst, cur, invBg0, invBg1, rep2, curIsBg1);
        if constexpr (HAS_PREFETCH) {
            if (doPrefetch && !anySub && !anyScale) {
                set_flag(PIPE_V, PIPE_MTE2, inEv);
                wait_flag(PIPE_V, PIPE_MTE2, inEv);
                if constexpr (ALIGNED_PREFETCH) {
                    copy_gm_to_ubuf(posSrc, posGm + static_cast<uint64_t>(nOff) * 2U, 0, 1,
                                    static_cast<uint16_t>((nPts * 8U + 31U) / 32U), 0, 0);
                } else {
                    LoadPosGen<float>(posSrc, posGm, nOff, nPts, 2U);
                }
                set_flag(PIPE_MTE2, PIPE_V, inEv);
            }
        }
        cur = dst;
        curIsBg1 = !curIsBg1;
        pipe_barrier(PIPE_V);
    }

    __ubuf__ float *qFlat = curIsBg1 ? midUb : tmpUb;
    LinearizeFlatD2FromCur<LATE_WAIT_OUT, ALLOW_S32>(cur, qFlat, outDst, curPts, a512Bytes,
                                                     curIsBg1, floatAsm, waitOut, outEv);
}

// ============================================================================
// PATH 1 (SCALAR_F32_D2): N == 1, D == 2 fp32 — Exact Scalar IEEE / + int64
// ============================================================================
__aicore__ inline void RunScalarF32D2(GM_ADDR pos, GM_ADDR size, GM_ADDR start, GM_ADDR end, GM_ADDR out) {
    __ubuf__ float *pUb  = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *szUb = reinterpret_cast<__ubuf__ float *>(32U);
    __ubuf__ float *stUb = reinterpret_cast<__ubuf__ float *>(64U);
    __ubuf__ float *enUb = reinterpret_cast<__ubuf__ float *>(96U);
    __ubuf__ int64_t *oUb = reinterpret_cast<__ubuf__ int64_t *>(128U);

    copy_gm_to_ubuf(pUb,  reinterpret_cast<__gm__ float *>(pos),   0, 1, 1, 0, 0);
    copy_gm_to_ubuf(szUb, reinterpret_cast<__gm__ float *>(size),  0, 1, 1, 0, 0);
    copy_gm_to_ubuf(stUb, reinterpret_cast<__gm__ float *>(start), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(enUb, reinterpret_cast<__gm__ float *>(end),   0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    const float s0 = stUb[0], s1 = stUb[1];
    const float z0 = szUb[0], z1 = szUb[1];
    const int64_t nv0 = static_cast<int64_t>((enUb[0] - s0) / z0) + 1LL;
    const int64_t q0 = static_cast<int64_t>((pUb[0] - s0) / z0);
    const int64_t q1 = static_cast<int64_t>((pUb[1] - s1) / z1);
    oUb[0] = q0 + q1 * nv0;

    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t *>(out),
                              reinterpret_cast<__ubuf__ uint32_t *>(oUb),
                              0, 1, 8U, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
}

struct GenTilingInfo {
    uint32_t points;
    uint32_t dims;
    uint32_t blockDim;
    uint32_t alignGroup;
};

__aicore__ inline GenTilingInfo ReadCoreTiling(GM_ADDR tiling) {
    const __gm__ GridClusterTilingData *td = reinterpret_cast<const __gm__ GridClusterTilingData *>(tiling);
    const uint32_t ba = td->blkAlign;
    GenTilingInfo data;
    data.points     = td->points;
    data.dims       = td->dims;
    data.blockDim   = ba & 0xFFFFU;
    data.alignGroup = ba >> 16;
    return data;
}

// ============================================================================
// PATH 0 (TINY_F32_D3_1C): N in [9, 1024], D == 3 fp32 — Single-Shot Zero-Conflict SoA
// ============================================================================
template <uint32_t MAX_PTS_PER_CORE>
__aicore__ inline void RunSingleShotSoAD3Mul(GM_ADDR pos, GM_ADDR size, GM_ADDR start, GM_ADDR end, GM_ADDR out,
                                             GM_ADDR tiling) {
    constexpr uint32_t STRIDE_PTS = (MAX_PTS_PER_CORE + 63U) & ~63U;
    constexpr uint32_t ARR_512 = (STRIDE_PTS * 4U + 511U) & ~511U;
    constexpr uint32_t POS_OFF = 2048U;
    constexpr uint32_t POS_BYTES = (STRIDE_PTS * 12U + 511U) & ~511U;
    constexpr uint32_t OUT_OFF = POS_OFF + POS_BYTES + 256U;
    constexpr uint32_t OUT_BYTES = (STRIDE_PTS * 8U + 511U) & ~511U;
    constexpr uint32_t SCR_512 = ((OUT_OFF + OUT_BYTES + 511U) & ~511U);
    static_assert(SCR_512 + 6U * ARR_512 + 256U <= 196608U, "UB overflow TinyD3");
    static_assert(256U + ((16U + (3U * MAX_PTS_PER_CORE + 31U) / 32U + 5U) / 6U) * 24U <= 1024U, "pat3 overflow");

    __ubuf__ float *szUb = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *stUb = reinterpret_cast<__ubuf__ float *>(32U);
    __ubuf__ float *enUb = reinterpret_cast<__ubuf__ float *>(64U);
    __ubuf__ uint32_t *pat3 = reinterpret_cast<__ubuf__ uint32_t *>(256U);
    __ubuf__ int32_t *s1Bg0 = reinterpret_cast<__ubuf__ int32_t *>(1024U);
    __ubuf__ int32_t *s1Bg1 = reinterpret_cast<__ubuf__ int32_t *>(1280U);
    __ubuf__ int32_t *s2Bg0 = reinterpret_cast<__ubuf__ int32_t *>(1536U);
    __ubuf__ int32_t *s2Bg1 = reinterpret_cast<__ubuf__ int32_t *>(1792U);
    __ubuf__ float *posUb = reinterpret_cast<__ubuf__ float *>(POS_OFF);
    __ubuf__ int64_t *outUb = reinterpret_cast<__ubuf__ int64_t *>(OUT_OFF);

    __ubuf__ float *qx = reinterpret_cast<__ubuf__ float *>(SCR_512 + 0U * ARR_512);
    __ubuf__ float *py = reinterpret_cast<__ubuf__ float *>(SCR_512 + 1U * ARR_512);
    __ubuf__ float *pz = reinterpret_cast<__ubuf__ float *>(SCR_512 + 2U * ARR_512);
    __ubuf__ float *px = reinterpret_cast<__ubuf__ float *>(SCR_512 + 3U * ARR_512 + 256U);
    __ubuf__ float *qy = reinterpret_cast<__ubuf__ float *>(SCR_512 + 4U * ARR_512 + 256U);
    __ubuf__ float *qz = reinterpret_cast<__ubuf__ float *>(SCR_512 + 5U * ARR_512 + 256U);

    // Issue sz/st/en + early posUb DMA, then hide dynamic FillD3Patterns behind posUb DMA
    copy_gm_to_ubuf(szUb, reinterpret_cast<__gm__ float *>(size),  0, 1, 1, 0, 0);
    copy_gm_to_ubuf(stUb, reinterpret_cast<__gm__ float *>(start), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(enUb, reinterpret_cast<__gm__ float *>(end),   0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    const uint32_t curPts = reinterpret_cast<const __gm__ GridClusterTilingData *>(tiling)->points;
    copy_gm_to_ubuf(posUb, reinterpret_cast<__gm__ float *>(pos), 0, 1,
                    static_cast<uint16_t>((curPts * 12U + 31U) / 32U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const uint32_t patGroups = (16U + (3U * curPts + 31U) / 32U + 5U) / 6U;
    FillD3Patterns(pat3, patGroups);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);

    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    DeinterleaveF32<3U>(posUb, px, py, pz, pat3, curPts);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    AxisDivParams p0, p1, p2;
    int32_t stride1, stride2;
    bool anySub, anyScale, floatAsm;
    ComputeD3GridParams(stUb, szUb, enUb, p0, p1, p2, stride1, stride2, anySub, anyScale, floatAsm);
    if (!floatAsm) {
        vector_dup(s1Bg0, stride1, 1, 1, 1, 8, 8);
        vector_dup(s1Bg1, stride1, 1, 1, 1, 8, 8);
        vector_dup(s2Bg0, stride2, 1, 1, 1, 8, 8);
        vector_dup(s2Bg1, stride2, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

    ComputeVmulsSoAD3ZeroCflt(px, py, pz, qx, qy, qz, outUb, curPts,
                              p0.negStart, p1.negStart, p2.negStart,
                              p0.inv, p1.inv, p2.inv,
                              static_cast<float>(stride1), static_cast<float>(stride2),
                              anySub, anyScale, floatAsm);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreOutGen(reinterpret_cast<__gm__ int64_t *>(out), 0U, outUb, curPts);
}

// ============================================================================
// PATH 2 (CHUNK1280_F32_D2): N in (256, 5120], D == 2 fp32 — Fixed-Chunk Cycle-0 FLAT AoS (ZERO tiling read on full cores!)
// ============================================================================
template <uint32_t CHUNK_PTS>
__aicore__ inline void RunChunkFlatD2Mul(GM_ADDR pos, GM_ADDR size, GM_ADDR start, GM_ADDR end, GM_ADDR out,
                                         GM_ADDR tiling) {
    ICachePreLoad(2);
    static_assert((CHUNK_PTS % 64U) == 0U, "Chunk align");
    constexpr uint32_t STRIDE_PTS = (CHUNK_PTS + 63U) & ~63U;
    constexpr uint32_t FLAT_BYTES = (STRIDE_PTS * 8U + 511U) & ~511U;
    constexpr uint32_t A512_BYTES = (STRIDE_PTS * 4U + 511U) & ~511U;
    constexpr uint32_t POS_OFF = 2560U;                                   // BG0
    constexpr uint32_t TMP_OFF = POS_OFF + FLAT_BYTES + 256U;             // BG1
    constexpr uint32_t MID_OFF = TMP_OFF + FLAT_BYTES + 256U;             // BG0
    constexpr uint32_t OUT_OFF = MID_OFF + FLAT_BYTES;                    // BG0
    static_assert(OUT_OFF + FLAT_BYTES <= 196608U, "UB overflow ChunkD2");

    __ubuf__ float *szUb = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *stUb = reinterpret_cast<__ubuf__ float *>(32U);
    __ubuf__ float *enUb = reinterpret_cast<__ubuf__ float *>(64U);
    __ubuf__ float *negStBg1 = reinterpret_cast<__ubuf__ float *>(256U);
    __ubuf__ float *negStBg0 = reinterpret_cast<__ubuf__ float *>(512U);
    __ubuf__ float *invBg1   = reinterpret_cast<__ubuf__ float *>(768U);
    __ubuf__ float *invBg0   = reinterpret_cast<__ubuf__ float *>(1024U);
    __ubuf__ float *strBg1   = reinterpret_cast<__ubuf__ float *>(1280U);
    __ubuf__ float *strBg0   = reinterpret_cast<__ubuf__ float *>(1536U);
    __ubuf__ float *sclBg1   = reinterpret_cast<__ubuf__ float *>(1792U);
    __ubuf__ float *sclBg0   = reinterpret_cast<__ubuf__ float *>(2048U);

    __ubuf__ float *posUb = reinterpret_cast<__ubuf__ float *>(POS_OFF);
    __ubuf__ float *tmpUb = reinterpret_cast<__ubuf__ float *>(TMP_OFF);
    __ubuf__ float *midUb = reinterpret_cast<__ubuf__ float *>(MID_OFF);
    __ubuf__ int64_t *outUb = reinterpret_cast<__ubuf__ int64_t *>(OUT_OFF);

    // Cycle 0: full cores (0..nBlk-2) NEVER read tiling — launch sz/st/en + posUb immediately like v49a!
    copy_gm_to_ubuf(szUb, reinterpret_cast<__gm__ float *>(size),  0, 1, 1, 0, 0);
    copy_gm_to_ubuf(stUb, reinterpret_cast<__gm__ float *>(start), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(enUb, reinterpret_cast<__gm__ float *>(end),   0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t nBlk = static_cast<uint32_t>(GetBlockNum());
    const uint32_t ptStart = core * CHUNK_PTS;
    uint32_t curPts = CHUNK_PTS;
    if (__builtin_expect(core + 1U == nBlk, 0)) {
        curPts = reinterpret_cast<const __gm__ GridClusterTilingData *>(tiling)->points - ptStart;
    }

    copy_gm_to_ubuf(posUb, reinterpret_cast<__gm__ float *>(pos) + static_cast<uint64_t>(ptStart) * 2U,
                    0, 1, static_cast<uint16_t>((curPts * 8U + 31U) / 32U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    float st0, st1, sz0, sz1;
    AxisDivParams p0, p1;
    int32_t nv0;
    bool anySub, sameSt, sameSz, anyScale, floatAsm;
    ComputeD2GridParams(stUb, szUb, enUb, st0, st1, sz0, sz1, p0, p1, nv0, anySub, sameSt, sameSz, anyScale, floatAsm);

    if (anySub && !sameSt) FillPairVec(negStBg0, -st0, -st1);
    if (!sameSz) FillPairVec(invBg0, p0.inv, p1.inv);
    if (floatAsm) FillPairVec(strBg0, 1.0f, static_cast<float>(nv0));
    if (anyScale) FillPairVec(sclBg0, p0.scale, p1.scale);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    if (anySub && !sameSt) vadds(negStBg1, negStBg0, 0.0f, 1, 1, 1, 8, 8);
    if (!sameSz) vadds(invBg1, invBg0, 0.0f, 1, 1, 1, 8, 8);
    if (floatAsm) {
        vadds(strBg1, strBg0, 0.0f, 1, 1, 1, 8, 8);
    } else {
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(strBg0), nv0, 1, 1, 1, 8, 8);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(strBg1), nv0, 1, 1, 1, 8, 8);
    }
    const uint32_t flags = (anySub ? 1U : 0U) | (sameSt ? 2U : 0U) | (sameSz ? 4U : 0U) |
                           (anyScale ? 8U : 0U) | (floatAsm ? 16U : 0U);
    if (anyScale) vadds(sclBg1, sclBg0, 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    ComputeFlatD2Tile<false, false, false>(
        posUb, tmpUb, midUb, outUb,
        -st0, p0.inv, curPts, A512_BYTES, flags);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreOutGen(reinterpret_cast<__gm__ int64_t *>(out) + ptStart, 0U, outUb, curPts);
}

// ============================================================================
// PATH 6 (CHUNK10K_F32_D2): N in (163840, 204800], D == 2 fp32 — Fixed-Chunk Cycle-0 Contiguous EarlyPriv FLAT AoS
//   Full cores (0..nBlk-2) do 10240 contiguous pts with ZERO tiling read & ZERO Wave-0/1 cross-core scatter!
// ============================================================================
template <uint32_t CHUNK_PTS, uint32_t LEAD0_PTS, uint32_t LEAD1_PTS, uint32_t MID_PTS>
__aicore__ inline void RunChunkEarlyPrivFlatD2Mul(GM_ADDR pos, GM_ADDR size, GM_ADDR start, GM_ADDR end, GM_ADDR out,
                                                  GM_ADDR tiling) {
    ICachePreLoad(4);
    static_assert((CHUNK_PTS % 64U) == 0U && (LEAD0_PTS % 64U) == 0U && (LEAD1_PTS % 64U) == 0U && (MID_PTS % 64U) == 0U &&
                  LEAD0_PTS <= MID_PTS && LEAD1_PTS <= MID_PTS, "Align");

    constexpr uint32_t FLAT_BYTES = (MID_PTS * 8U + 511U) & ~511U;
    constexpr uint32_t A512_BYTES = (MID_PTS * 4U + 511U) & ~511U;
    constexpr uint32_t POS0_OFF = 2560U;                                 // BG0
    constexpr uint32_t POS1_OFF = POS0_OFF + FLAT_BYTES;                 // BG0
    constexpr uint32_t TMP_OFF  = POS1_OFF + FLAT_BYTES + 256U;          // BG1
    constexpr uint32_t MID_OFF  = TMP_OFF + FLAT_BYTES + 256U;           // BG0
    constexpr uint32_t OUT_PRIV_OFF = MID_OFF + FLAT_BYTES;              // BG0
    static_assert(OUT_PRIV_OFF + CHUNK_PTS * 8U <= 196608U, "UB overflow Chunk10kD2");

    __ubuf__ float *szUb = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *stUb = reinterpret_cast<__ubuf__ float *>(32U);
    __ubuf__ float *enUb = reinterpret_cast<__ubuf__ float *>(64U);
    __ubuf__ float *negStBg1 = reinterpret_cast<__ubuf__ float *>(256U);
    __ubuf__ float *negStBg0 = reinterpret_cast<__ubuf__ float *>(512U);
    __ubuf__ float *invBg1   = reinterpret_cast<__ubuf__ float *>(768U);
    __ubuf__ float *invBg0   = reinterpret_cast<__ubuf__ float *>(1024U);
    __ubuf__ float *strBg1   = reinterpret_cast<__ubuf__ float *>(1280U);
    __ubuf__ float *strBg0   = reinterpret_cast<__ubuf__ float *>(1536U);
    __ubuf__ float *sclBg1   = reinterpret_cast<__ubuf__ float *>(1792U);
    __ubuf__ float *sclBg0   = reinterpret_cast<__ubuf__ float *>(2048U);

    __ubuf__ float *posSlot0 = reinterpret_cast<__ubuf__ float *>(POS0_OFF);
    __ubuf__ float *posSlot1 = reinterpret_cast<__ubuf__ float *>(POS1_OFF);

    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t nBlk = static_cast<uint32_t>(GetBlockNum());
    const uint32_t ptStart = core * CHUNK_PTS;
    uint32_t numPts = CHUNK_PTS;
    if (__builtin_expect(core + 1U == nBlk, 0)) {
        numPts = reinterpret_cast<const __gm__ GridClusterTilingData *>(tiling)->points - ptStart;
    }

    __gm__ float *posGm = reinterpret_cast<__gm__ float *>(pos) + static_cast<uint64_t>(ptStart) * 2U;
    __gm__ int64_t *outGm = reinterpret_cast<__gm__ int64_t *>(out) + ptStart;

    const uint32_t t0Pts = (numPts < LEAD0_PTS) ? numPts : LEAD0_PTS;
    const uint32_t rem1  = numPts - t0Pts;
    const uint32_t t1Pts = (rem1 < LEAD1_PTS) ? rem1 : LEAD1_PTS;
    const uint32_t rem2  = rem1 - t1Pts;
    const uint32_t totalTiles = 1U + ((t1Pts > 0U) ? 1U : 0U) + ((rem2 + MID_PTS - 1U) / MID_PTS);

    copy_gm_to_ubuf(posSlot0, posGm, 0, 1, static_cast<uint16_t>((t0Pts * 8U + 31U) / 32U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(szUb, reinterpret_cast<__gm__ float *>(size),  0, 1, 1, 0, 0);
    copy_gm_to_ubuf(stUb, reinterpret_cast<__gm__ float *>(start), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(enUb, reinterpret_cast<__gm__ float *>(end),   0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    if (__builtin_expect(t1Pts > 0U, 1)) {
        copy_gm_to_ubuf(posSlot1, posGm + static_cast<uint64_t>(t0Pts) * 2U, 0, 1,
                        static_cast<uint16_t>((t1Pts * 8U + 31U) / 32U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    float st0, st1, sz0, sz1;
    AxisDivParams p0, p1;
    int32_t nv0;
    bool anySub, sameSt, sameSz, anyScale, floatAsm;
    ComputeD2GridParams(stUb, szUb, enUb, st0, st1, sz0, sz1, p0, p1, nv0, anySub, sameSt, sameSz, anyScale, floatAsm);

    if (anySub && !sameSt) FillPairVec(negStBg0, -st0, -st1);
    if (!sameSz) FillPairVec(invBg0, p0.inv, p1.inv);
    if (floatAsm) FillPairVec(strBg0, 1.0f, static_cast<float>(nv0));
    if (anyScale) FillPairVec(sclBg0, p0.scale, p1.scale);
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    if (anySub && !sameSt) vadds(negStBg1, negStBg0, 0.0f, 1, 1, 1, 8, 8);
    if (!sameSz) vadds(invBg1, invBg0, 0.0f, 1, 1, 1, 8, 8);
    if (floatAsm) {
        vadds(strBg1, strBg0, 0.0f, 1, 1, 1, 8, 8);
    } else {
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(strBg0), nv0, 1, 1, 1, 8, 8);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(strBg1), nv0, 1, 1, 1, 8, 8);
    }
    if (anyScale) vadds(sclBg1, sclBg0, 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    const uint32_t flags = (anySub ? 1U : 0U) | (sameSt ? 2U : 0U) | (sameSz ? 4U : 0U) |
                           (anyScale ? 8U : 0U) | (floatAsm ? 16U : 0U);
    volatile __ubuf__ float *pUbF = reinterpret_cast<volatile __ubuf__ float *>(224U);
    pUbF[0] = -st0;
    pUbF[1] = p0.inv;
    const uint32_t leadSum = t0Pts + t1Pts;

#pragma clang loop unroll(disable)
    for (uint32_t ti = 0U, off = 0U; ti < totalTiles; ++ti) {
        const uint32_t s = ti & 1U;
        const uint32_t curPts = (ti == 0U) ? t0Pts
                              : ((ti == 1U) ? t1Pts
                                            : (((numPts - off) < MID_PTS) ? (numPts - off) : MID_PTS));
        const bool doPrefetch = (ti + 2U < totalTiles);
        const uint32_t pOff = leadSum + ti * MID_PTS;
        const uint32_t nPts = doPrefetch ? (((numPts - pOff) < MID_PTS) ? (numPts - pOff) : MID_PTS) : 0U;
        const event_t curEv = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
        __ubuf__ float *curPos = reinterpret_cast<__ubuf__ float *>(POS0_OFF + s * FLAT_BYTES);
        __ubuf__ int64_t *curOut = reinterpret_cast<__ubuf__ int64_t *>(OUT_PRIV_OFF) + off;
        const uint32_t fl = flags ^ ((curPts == 0U) ? 31U : 0U);
        const __ubuf__ float *pf = reinterpret_cast<const __ubuf__ float *>(224U);

        wait_flag(PIPE_MTE2, PIPE_V, curEv);
        ComputeFlatD2Tile<true, true, false>(
            curPos, reinterpret_cast<__ubuf__ float *>(TMP_OFF),
            reinterpret_cast<__ubuf__ float *>(MID_OFF), curOut,
            pf[0], pf[1], curPts, A512_BYTES, fl,
            doPrefetch, posGm, pOff, nPts, curEv);

        set_flag(PIPE_V, PIPE_MTE3, curEv);
        wait_flag(PIPE_V, PIPE_MTE3, curEv);
        if (__builtin_expect(ti + 1U < totalTiles || ((curPts & 3U) == 0U), 1)) {
            copy_ubuf_to_gm(outGm + off, curOut, 0, 1, static_cast<uint16_t>((curPts * 8U) / 32U), 0, 0);
        } else {
            StoreOutAlignI64(outGm + off, curOut, curPts * 8U);
        }
        off += curPts;
    }
}

// ============================================================================
// PATH 3/4 (CHUNK1K_F32_D3 / CHUNK2K_F32_D3): Fixed-Chunk Cycle-0 Single-Shot D=3 VNCHWCONV (X30=0!)
//   Full cores (0..nBlk-2) NEVER read tiling — launch posUb at Cycle 0 + early Vnchwconv before 5x FDIV!
// ============================================================================
template <uint32_t CHUNK_PTS, bool PRELOAD = false>
__aicore__ inline void RunChunkD3Vnchwconv0Cflt(GM_ADDR pos, GM_ADDR size, GM_ADDR start, GM_ADDR end, GM_ADDR out,
                                                GM_ADDR tiling) {
    if constexpr (PRELOAD) ICachePreLoad(4);
    static_assert((CHUNK_PTS % 128U) == 0U, "Chunk 128-pt align");

    constexpr uint32_t STRIDE_PTS = CHUNK_PTS;
    constexpr uint32_t ARR_512 = (STRIDE_PTS * 4U + 511U) & ~511U;
    constexpr uint32_t POS_OFF = 2048U;                                     // Layer 0, BG0
    constexpr uint32_t POS_BYTES = (STRIDE_PTS * 12U + 511U) & ~511U;
    constexpr uint32_t OUT_OFF = POS_OFF + POS_BYTES;                       // Layer 0, BG0
    constexpr uint32_t OUT_BYTES = (STRIDE_PTS * 8U + 511U) & ~511U;
    static_assert(OUT_OFF + OUT_BYTES <= 65536U, "ChunkD3 Layer 0 overflow");
    constexpr uint32_t PY_OFF = 65536U;                                     // Layer 1, BG0
    constexpr uint32_t PZ_OFF = 65536U + ARR_512 + 128U;                    // Layer 1, BG0 (bank +4 vs PY)
    constexpr uint32_t PX_OFF = 65536U + 2U * ARR_512 + 256U;               // Layer 1, BG1
    static_assert(PX_OFF + ARR_512 <= 131072U, "ChunkD3 Layer 1 overflow");
    constexpr uint32_t QX_OFF = 131072U;                                    // Layer 2, BG0
    constexpr uint32_t QY_OFF = 131072U + ARR_512 + 256U;                   // Layer 2, BG1
    constexpr uint32_t QZ_OFF = 131072U + 2U * ARR_512 + 256U;              // Layer 2, BG1
    static_assert(QZ_OFF + ARR_512 <= 196608U, "ChunkD3 Layer 2 overflow");

    __ubuf__ float *szUb = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *stUb = reinterpret_cast<__ubuf__ float *>(32U);
    __ubuf__ float *enUb = reinterpret_cast<__ubuf__ float *>(64U);
    __ubuf__ int32_t *s1Bg0 = reinterpret_cast<__ubuf__ int32_t *>(1024U);
    __ubuf__ int32_t *s1Bg1 = reinterpret_cast<__ubuf__ int32_t *>(1280U);
    __ubuf__ int32_t *s2Bg0 = reinterpret_cast<__ubuf__ int32_t *>(1536U);
    __ubuf__ int32_t *s2Bg1 = reinterpret_cast<__ubuf__ int32_t *>(1792U);
    __ubuf__ float *posUb = reinterpret_cast<__ubuf__ float *>(POS_OFF);
    __ubuf__ int64_t *outUb = reinterpret_cast<__ubuf__ int64_t *>(OUT_OFF);
    __ubuf__ float *py = reinterpret_cast<__ubuf__ float *>(PY_OFF);
    __ubuf__ float *pz = reinterpret_cast<__ubuf__ float *>(PZ_OFF);
    __ubuf__ float *qx = reinterpret_cast<__ubuf__ float *>(QX_OFF);
    __ubuf__ float *px = reinterpret_cast<__ubuf__ float *>(PX_OFF);
    __ubuf__ float *qy = reinterpret_cast<__ubuf__ float *>(QY_OFF);
    __ubuf__ float *qz = reinterpret_cast<__ubuf__ float *>(QZ_OFF);

    __ubuf__ uint64_t *tDst0    = reinterpret_cast<__ubuf__ uint64_t *>(128U);
    __ubuf__ uint64_t *tDst1    = reinterpret_cast<__ubuf__ uint64_t *>(160U);
    __ubuf__ uint64_t *tDst2    = reinterpret_cast<__ubuf__ uint64_t *>(192U);
    __ubuf__ uint64_t *tSrc0    = reinterpret_cast<__ubuf__ uint64_t *>(224U);
    __ubuf__ uint64_t *tSrc1    = reinterpret_cast<__ubuf__ uint64_t *>(256U);
    __ubuf__ uint64_t *tSrc2    = reinterpret_cast<__ubuf__ uint64_t *>(288U);
    __ubuf__ uint64_t *tInvDstS = reinterpret_cast<__ubuf__ uint64_t *>(320U);
    __ubuf__ uint64_t *tInvSrcS = reinterpret_cast<__ubuf__ uint64_t *>(352U);
    __ubuf__ uint64_t *tInvDstN = reinterpret_cast<__ubuf__ uint64_t *>(384U);
    __ubuf__ uint64_t *tInvSrcN = reinterpret_cast<__ubuf__ uint64_t *>(416U);

    // Cycle 0: Launch sz/st/en + IMMEDIATELY launch posUb (0 tiling read on full cores 0..nBlk-2!)
    copy_gm_to_ubuf(szUb, reinterpret_cast<__gm__ float *>(size),  0, 1, 1, 0, 0);
    copy_gm_to_ubuf(stUb, reinterpret_cast<__gm__ float *>(start), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(enUb, reinterpret_cast<__gm__ float *>(end),   0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t nBlk = static_cast<uint32_t>(GetBlockNum());
    const uint32_t ptStart = core * CHUNK_PTS;
    uint32_t curPts = CHUNK_PTS;
    if (__builtin_expect(core + 1U == nBlk, 0)) {
        curPts = reinterpret_cast<const __gm__ GridClusterTilingData *>(tiling)->points - ptStart;
    }
    const uint8_t vnRep = static_cast<uint8_t>((curPts + 127U) >> 7);

    copy_gm_to_ubuf(posUb, reinterpret_cast<__gm__ float *>(pos) + static_cast<uint64_t>(ptStart) * 3U,
                    0, 1, static_cast<uint16_t>((curPts * 12U + 31U) / 32U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    // Overlap forward StoreTabs behind posUb DMA + IMMEDIATELY enqueue forward Vnchwconv before FDIV!
    StoreD3FwdDstTabs(tDst0, tDst1, tDst2, PX_OFF, PY_OFF, PZ_OFF);
    StoreD3FwdSrcTabs(tSrc0, tSrc1, tSrc2, POS_OFF);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);

    const uint16_t fwdDstRep = (vnRep > 1U) ? 16U : 0U;
    const uint16_t fwdSrcRep = (vnRep > 1U) ? 48U : 0U;
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    VnchwconvB32Vld(tDst0, tSrc0, vnRep, fwdDstRep, fwdSrcRep);
    VnchwconvB32Vld4(tDst1, tSrc1, vnRep, fwdDstRep, fwdSrcRep);
    pipe_barrier(PIPE_V);
    VnchwconvB32Vld(tDst2, tSrc2, vnRep, fwdDstRep, fwdSrcRep);
    pipe_barrier(PIPE_V);

    // Overlap inverse StoreTabs behind forward Vnchwconv!
    StoreInvTabs(tInvDstS, tInvSrcS, PX_OFF, QX_OFF);
    StoreInvTabs(tInvDstN, tInvSrcN, QY_OFF, PX_OFF);
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    AxisDivParams p0, p1, p2;
    int32_t stride1, stride2;
    bool anySub, anyScale, floatAsm;
    ComputeD3GridParams(stUb, szUb, enUb, p0, p1, p2, stride1, stride2, anySub, anyScale, floatAsm);

    if (!floatAsm) {
        vector_dup(s1Bg0, stride1, 1, 1, 1, 8, 8);
        vector_dup(s1Bg1, stride1, 1, 1, 1, 8, 8);
        vector_dup(s2Bg0, stride2, 1, 1, 1, 8, 8);
        vector_dup(s2Bg1, stride2, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

    ComputeVmulsD3Vnchwconv0Cflt<true, false>(
        px, py, pz, qx, qy, qz, outUb,
        tInvDstS, tInvSrcS, tInvDstN, tInvSrcN,
        curPts, vnRep, p0.negStart, p1.negStart, p2.negStart,
        p0.inv, p1.inv, p2.inv,
        static_cast<float>(stride1), static_cast<float>(stride2),
        anySub, anyScale, floatAsm);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreOutGen(reinterpret_cast<__gm__ int64_t *>(out) + ptStart, 0U, outUb, curPts);
}

// ============================================================================
// PATH 5 (CHUNK25K_F32_D3): N in (401408, 501760], D == 3 fp32 — Fixed-Chunk Cycle-0 Contiguous Double-Buf VNCHWCONV
//   Full cores (0..nBlk-2) do 25088 contiguous pts with ZERO tiling read & ZERO Wave-0/1 cross-core scatter!
// ============================================================================
template <uint32_t CHUNK_PTS, uint32_t LEAD0_PTS, uint32_t LEAD1_PTS, uint32_t MID_PTS>
__aicore__ inline void RunChunkDoubleBufD3Vnchwconv6(GM_ADDR pos, GM_ADDR size, GM_ADDR start, GM_ADDR end, GM_ADDR out,
                                                     GM_ADDR tiling) {
    ICachePreLoad(4);
    static_assert((CHUNK_PTS % 128U) == 0U && (LEAD0_PTS % 128U) == 0U && (LEAD1_PTS % 128U) == 0U &&
                  (MID_PTS % 128U) == 0U && LEAD0_PTS <= MID_PTS && LEAD1_PTS <= MID_PTS, "Tile 128-pt check");

    constexpr uint32_t POS_SLOT_BYTES = (MID_PTS * 12U + 511U) & ~511U;
    constexpr uint32_t OUT_SLOT_BYTES = (MID_PTS * 8U + 511U) & ~511U;
    constexpr uint32_t ARR_512  = (MID_PTS * 4U + 511U) & ~511U;
    constexpr uint32_t POS0_OFF = 2048U;                                   // BG0
    constexpr uint32_t POS1_OFF = POS0_OFF + POS_SLOT_BYTES;               // BG0
    constexpr uint32_t OUT0_OFF = POS1_OFF + POS_SLOT_BYTES;               // BG0
    constexpr uint32_t OUT1_OFF = OUT0_OFF + OUT_SLOT_BYTES;               // BG0
    constexpr uint32_t SCR_512  = OUT1_OFF + OUT_SLOT_BYTES;               // BG0
    constexpr uint32_t FLAT_A   = SCR_512;                                 // BG0 (also PX_F)
    constexpr uint32_t PY_F     = SCR_512 + ARR_512 + 256U;                // BG1
    constexpr uint32_t PZ_F     = SCR_512 + 2U * ARR_512 + 256U;           // BG1
    constexpr uint32_t FLAT_B   = SCR_512 + 3U * ARR_512 + 1280U;          // BG1 (also LIN_F)
    constexpr uint32_t NEG_ST6  = FLAT_B + POS_SLOT_BYTES;                 // BG1
    constexpr uint32_t INV6     = NEG_ST6 + 1536U;                         // BG1
    constexpr uint32_t SCL6     = INV6 + 1536U;                            // BG1
    static_assert(SCL6 + 1536U <= 196608U, "UB overflow Chunk25kFlatD3");

    __ubuf__ float *szUb = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *stUb = reinterpret_cast<__ubuf__ float *>(32U);
    __ubuf__ float *enUb = reinterpret_cast<__ubuf__ float *>(64U);
    __ubuf__ float *posSlot0 = reinterpret_cast<__ubuf__ float *>(POS0_OFF);
    __ubuf__ float *posSlot1 = reinterpret_cast<__ubuf__ float *>(POS1_OFF);

    // Cycle 0: contiguous posSlot0 FIRST -> sz/st/en -> posSlot1 (ZERO tiling read on full cores 0..nBlk-2!)
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t nBlk = static_cast<uint32_t>(GetBlockNum());
    const uint32_t ptStart = core * CHUNK_PTS;
    uint32_t numPts = CHUNK_PTS;
    if (__builtin_expect(core + 1U == nBlk, 0)) {
        numPts = reinterpret_cast<const __gm__ GridClusterTilingData *>(tiling)->points - ptStart;
    }

    __gm__ float *posGm = reinterpret_cast<__gm__ float *>(pos) + static_cast<uint64_t>(ptStart) * 3U;
    __gm__ int64_t *outGm = reinterpret_cast<__gm__ int64_t *>(out) + ptStart;

    const uint32_t t0Pts = (numPts < LEAD0_PTS) ? numPts : LEAD0_PTS;
    const uint32_t rem1  = numPts - t0Pts;
    const uint32_t t1Pts = (rem1 < LEAD1_PTS) ? rem1 : LEAD1_PTS;
    const uint32_t rem2  = rem1 - t1Pts;
    const uint32_t totalTiles = 1U + ((t1Pts > 0U) ? 1U : 0U) + ((rem2 + MID_PTS - 1U) / MID_PTS);
    const uint32_t leadSum = t0Pts + t1Pts;

    copy_gm_to_ubuf(posSlot0, posGm, 0, 1, static_cast<uint16_t>((t0Pts * 12U + 31U) / 32U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(szUb, reinterpret_cast<__gm__ float *>(size),  0, 1, 1, 0, 0);
    copy_gm_to_ubuf(stUb, reinterpret_cast<__gm__ float *>(start), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(enUb, reinterpret_cast<__gm__ float *>(end),   0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    if (__builtin_expect(t1Pts > 0U, 1)) {
        copy_gm_to_ubuf(posSlot1, posGm + static_cast<uint64_t>(t0Pts) * 3U, 0, 1,
                        static_cast<uint16_t>((t1Pts * 12U + 31U) / 32U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    StoreD3FwdDstTabs(reinterpret_cast<__ubuf__ uint64_t *>(128U),
                      reinterpret_cast<__ubuf__ uint64_t *>(160U),
                      reinterpret_cast<__ubuf__ uint64_t *>(192U), FLAT_A, PY_F, PZ_F);
    StoreD3FwdSrcTabs(reinterpret_cast<__ubuf__ uint64_t *>(224U),
                      reinterpret_cast<__ubuf__ uint64_t *>(256U),
                      reinterpret_cast<__ubuf__ uint64_t *>(288U), FLAT_B);
    StoreInvTabs(reinterpret_cast<__ubuf__ uint64_t *>(320U),
                 reinterpret_cast<__ubuf__ uint64_t *>(352U), FLAT_B, FLAT_A);
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    AxisDivParams p0, p1, p2;
    int32_t stride1, stride2;
    bool anySub, anyScale, floatAsm;
    ComputeD3GridParams(stUb, szUb, enUb, p0, p1, p2, stride1, stride2, anySub, anyScale, floatAsm);
    const bool sameSt = (p0.negStart == p1.negStart) && (p1.negStart == p2.negStart);
    const bool sameSz = (p0.inv == p1.inv) && (p1.inv == p2.inv);
    const uint32_t packedFlags = (anySub ? 1U : 0U) | (sameSt ? 2U : 0U) | (sameSz ? 4U : 0U) |
                                 (anyScale ? 8U : 0U) | (floatAsm ? 16U : 0U);

    volatile __ubuf__ float *pUbF = reinterpret_cast<volatile __ubuf__ float *>(544U);
    pUbF[0] = p0.negStart;
    pUbF[1] = p0.inv;
    pUbF[2] = static_cast<float>(stride1);
    pUbF[3] = static_cast<float>(stride2);

    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    vld_va_reg(VA4, reinterpret_cast<__ubuf__ uint64_t *>(160U), L128);
    vld_va_reg(VA5, reinterpret_cast<__ubuf__ uint64_t *>(160U), H128);
    vld_va_reg(VA6, reinterpret_cast<__ubuf__ uint64_t *>(256U), L128);
    vld_va_reg(VA7, reinterpret_cast<__ubuf__ uint64_t *>(256U), H128);

    const bool needNegSt6 = anySub && !sameSt;
    const bool needInv6   = !sameSz;
    if (__builtin_expect(needNegSt6 || needInv6 || anyScale, 0)) {
        __ubuf__ float *n6 = reinterpret_cast<__ubuf__ float *>(NEG_ST6);
        __ubuf__ float *i6 = reinterpret_cast<__ubuf__ float *>(INV6);
        __ubuf__ float *s6 = reinterpret_cast<__ubuf__ float *>(SCL6);
        if (needNegSt6) FillTripleVec6Base(n6, p0.negStart, p1.negStart, p2.negStart);
        if (needInv6)   FillTripleVec6Base(i6, p0.inv, p1.inv, p2.inv);
        if (anyScale)   FillTripleVec6Base(s6, p0.scale, p1.scale, p2.scale);
        set_flag(PIPE_S, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
        set_vector_mask(0ULL, 0x00FFFFFFULL);
        if (needNegSt6) vadds(n6 + 24U, n6, 0.0f, 15, 1, 1, 3, 0);
        if (needInv6)   vadds(i6 + 24U, i6, 0.0f, 15, 1, 1, 3, 0);
        if (anyScale)   vadds(s6 + 24U, s6, 0.0f, 15, 1, 1, 3, 0);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        pipe_barrier(PIPE_V);
    }
    if (__builtin_expect(!floatAsm, 0)) {
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(1024U), stride1, 1, 1, 1, 8, 8);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(1280U), stride1, 1, 1, 1, 8, 8);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(1536U), stride2, 1, 1, 1, 8, 8);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(1792U), stride2, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

#pragma clang loop unroll(disable)
    for (uint32_t ti = 0U, off = 0U; ti < totalTiles; ++ti) {
        const uint32_t s = ti & 1U;
        const uint32_t curPts = (ti == 0U) ? t0Pts
                              : ((ti == 1U) ? t1Pts
                                            : (((numPts - off) < MID_PTS) ? (numPts - off) : MID_PTS));
        const event_t curEv = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
        __ubuf__ float *curPos = reinterpret_cast<__ubuf__ float *>(POS0_OFF + s * POS_SLOT_BYTES);
        __ubuf__ int64_t *curOut = reinterpret_cast<__ubuf__ int64_t *>(OUT0_OFF + s * OUT_SLOT_BYTES);
        const bool doPrefetch = (ti + 2U < totalTiles);
        const uint32_t pOff = leadSum + ti * MID_PTS;
        const uint32_t nPts = doPrefetch ? (((numPts - pOff) < MID_PTS) ? (numPts - pOff) : MID_PTS) : 0U;
        const uint32_t fl = packedFlags ^ ((curPts == 0U) ? 31U : 0U);
        const __ubuf__ float *pf = reinterpret_cast<const __ubuf__ float *>(544U);

        wait_flag(PIPE_MTE2, PIPE_V, curEv);
        ComputeFlatD3Tile<ARR_512, FLAT_A, PY_F, PZ_F, FLAT_B, NEG_ST6, INV6, SCL6, true, true, true>(
            curPos, curOut, curPts, pf[0], pf[1], pf[2], pf[3], fl,
            doPrefetch, posGm, pOff, nPts, curEv, (ti >= 2U));

        set_flag(PIPE_V, PIPE_MTE3, curEv);
        wait_flag(PIPE_V, PIPE_MTE3, curEv);
        if (__builtin_expect(ti + 1U < totalTiles || ((curPts & 3U) == 0U), 1)) {
            copy_ubuf_to_gm(outGm + off, curOut, 0, 1, static_cast<uint16_t>((curPts * 8U) / 32U), 0, 0);
        } else {
            StoreOutAlignI64(outGm + off, curOut, curPts * 8U);
        }
        if (ti + 2U < totalTiles) set_flag(PIPE_MTE3, PIPE_V, curEv);
        off += curPts;
    }
}

// ============================================================================
// GENERAL MICRO SCALAR PATHS (N <= 16, 1 core, MIX_AIV_1_0)
// ============================================================================
__aicore__ inline void RunMicroF32(GM_ADDR pos, GM_ADDR size, GM_ADDR start, GM_ADDR end, GM_ADDR out,
                                   const GenTilingInfo &tiling) {
    const uint32_t N = tiling.points;
    const uint32_t D = tiling.dims;
    __ubuf__ float *pUb  = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *szUb = reinterpret_cast<__ubuf__ float *>(256U);
    __ubuf__ float *stUb = reinterpret_cast<__ubuf__ float *>(288U);
    __ubuf__ float *enUb = reinterpret_cast<__ubuf__ float *>(320U);
    __ubuf__ int64_t *oUb = reinterpret_cast<__ubuf__ int64_t *>(512U);

    const uint16_t posBlks = static_cast<uint16_t>((N * D * 4U + 31U) / 32U);
    copy_gm_to_ubuf(pUb,  reinterpret_cast<__gm__ float *>(pos),   0, 1, posBlks, 0, 0);
    copy_gm_to_ubuf(szUb, reinterpret_cast<__gm__ float *>(size),  0, 1, 1, 0, 0);
    copy_gm_to_ubuf(stUb, reinterpret_cast<__gm__ float *>(start), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(enUb, reinterpret_cast<__gm__ float *>(end),   0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    const float st0 = stUb[0], st1 = stUb[1];
    const float sz0 = szUb[0], sz1 = szUb[1];
    const int64_t nv0 = static_cast<int64_t>((enUb[0] - st0) / sz0) + 1LL;
    if (D == 2U) {
        for (uint32_t i = 0U; i < N; ++i) {
            const int64_t q0 = static_cast<int64_t>((pUb[2U * i]     - st0) / sz0);
            const int64_t q1 = static_cast<int64_t>((pUb[2U * i + 1U] - st1) / sz1);
            oUb[i] = q0 + q1 * nv0;
        }
    } else {
        const float st2 = stUb[2], sz2 = szUb[2];
        const int64_t nv1 = static_cast<int64_t>((enUb[1] - st1) / sz1) + 1LL;
        const int64_t s2 = nv0 * nv1;
        for (uint32_t i = 0U; i < N; ++i) {
            const int64_t q0 = static_cast<int64_t>((pUb[3U * i]     - st0) / sz0);
            const int64_t q1 = static_cast<int64_t>((pUb[3U * i + 1U] - st1) / sz1);
            const int64_t q2 = static_cast<int64_t>((pUb[3U * i + 2U] - st2) / sz2);
            oUb[i] = q0 + q1 * nv0 + q2 * s2;
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    StoreOutGen(reinterpret_cast<__gm__ int64_t *>(out), 0U, oUb, N);
}

__aicore__ inline void RunMicroF16(GM_ADDR pos, GM_ADDR size, GM_ADDR start, GM_ADDR end, GM_ADDR out,
                                   const GenTilingInfo &tiling) {
    const uint32_t N = tiling.points;
    const uint32_t D = tiling.dims;
    __ubuf__ half *pUb  = reinterpret_cast<__ubuf__ half *>(0U);
    __ubuf__ half *szUb = reinterpret_cast<__ubuf__ half *>(256U);
    __ubuf__ half *stUb = reinterpret_cast<__ubuf__ half *>(288U);
    __ubuf__ half *enUb = reinterpret_cast<__ubuf__ half *>(320U);
    __ubuf__ int64_t *oUb = reinterpret_cast<__ubuf__ int64_t *>(512U);

    const uint16_t posBlks = static_cast<uint16_t>((N * D * 2U + 31U) / 32U);
    copy_gm_to_ubuf(pUb,  reinterpret_cast<__gm__ half *>(pos),   0, 1, posBlks, 0, 0);
    copy_gm_to_ubuf(szUb, reinterpret_cast<__gm__ half *>(size),  0, 1, 1, 0, 0);
    copy_gm_to_ubuf(stUb, reinterpret_cast<__gm__ half *>(start), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(enUb, reinterpret_cast<__gm__ half *>(end),   0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    const float st0 = static_cast<float>(stUb[0]), st1 = static_cast<float>(stUb[1]);
    const float sz0 = static_cast<float>(szUb[0]), sz1 = static_cast<float>(szUb[1]);
    const float en0 = static_cast<float>(enUb[0]), en1 = static_cast<float>(enUb[1]);
    const int64_t nv0 = static_cast<int64_t>((en0 - st0) / sz0) + 1LL;
    if (D == 2U) {
        for (uint32_t i = 0U; i < N; ++i) {
            const int64_t q0 = static_cast<int64_t>((static_cast<float>(pUb[2U * i])     - st0) / sz0);
            const int64_t q1 = static_cast<int64_t>((static_cast<float>(pUb[2U * i + 1U]) - st1) / sz1);
            oUb[i] = q0 + q1 * nv0;
        }
    } else {
        const float st2 = static_cast<float>(stUb[2]), sz2 = static_cast<float>(szUb[2]);
        const int64_t nv1 = static_cast<int64_t>((en1 - st1) / sz1) + 1LL;
        const int64_t s2 = nv0 * nv1;
        for (uint32_t i = 0U; i < N; ++i) {
            const int64_t q0 = static_cast<int64_t>((static_cast<float>(pUb[3U * i])     - st0) / sz0);
            const int64_t q1 = static_cast<int64_t>((static_cast<float>(pUb[3U * i + 1U]) - st1) / sz1);
            const int64_t q2 = static_cast<int64_t>((static_cast<float>(pUb[3U * i + 2U]) - st2) / sz2);
            oUb[i] = q0 + q1 * nv0 + q2 * s2;
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    StoreOutGen(reinterpret_cast<__gm__ int64_t *>(out), 0U, oUb, N);
}

// ============================================================================
// INLINE 28-BIT FP32 D=2 SoA (2x scatter_vnchwconv_b32 + VMUL.s32 + 1x Inv)
//   - Leaf-preserving (ZERO CALL -> ZERO GM [X30] prologue/epilogue spills on RunGenF32D2!)
// ============================================================================
__aicore__ inline void ScaleD2AxesFromUb(__ubuf__ float *a, __ubuf__ float *b, uint8_t rep) {
    volatile __ubuf__ uint32_t *szBits = reinterpret_cast<volatile __ubuf__ uint32_t *>(0U);
    const uint32_t e0 = (szBits[0] >> 23) & 0xFFU;
    const uint32_t e1 = (szBits[1] >> 23) & 0xFFU;
    if ((e0 - 27U) > 200U) { float s = (e0 < 27U) ? 18446744073709551616.0f : 5.421010862427522e-20f; vmuls(a, a, s, rep, 1, 1, 8, 8); }
    if ((e1 - 27U) > 200U) { float s = (e1 < 27U) ? 18446744073709551616.0f : 5.421010862427522e-20f; vmuls(b, b, s, rep, 1, 1, 8, 8); }
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RunGenF32D2S32Vnchwconv(
    __gm__ float *posGm, __gm__ int64_t *outGm,
    uint32_t numPts, bool single, uint32_t totalTiles,
    float ns0, float ns1, float inv0, float inv1,
    int32_t nv0, bool anySub, bool anyScale) {
    constexpr uint32_t LEAD_PTS = 512U;
    constexpr uint32_t MID_PTS  = 3072U;
    constexpr uint32_t FLAT_B   = MID_PTS * 8U;
    constexpr uint32_t ARR_B    = MID_PTS * 4U;
    constexpr uint32_t POS0_OFF = 2560U;                       // BG0 (matches RunGenF32D2)
    constexpr uint32_t POS1_OFF = POS0_OFF + FLAT_B;           // BG0
    constexpr uint32_t POS2_OFF = POS1_OFF + FLAT_B;           // BG0
    constexpr uint32_t OUT0_OFF = POS2_OFF + FLAT_B;           // BG0
    constexpr uint32_t OUT1_OFF = OUT0_OFF + FLAT_B;           // BG0
    constexpr uint32_t PY_OFF   = OUT1_OFF + FLAT_B;           // BG0
    constexpr uint32_t QX_OFF   = PY_OFF + ARR_B;              // BG0
    constexpr uint32_t PX_OFF   = QX_OFF + ARR_B + 256U;       // BG1
    constexpr uint32_t QY_OFF   = PX_OFF + ARR_B;              // BG1
    static_assert(QY_OFF + ARR_B <= 196608U, "UB F32 D2 S32");

    __ubuf__ uint64_t *tDst0    = reinterpret_cast<__ubuf__ uint64_t *>(256U);
    __ubuf__ uint64_t *tDst1    = reinterpret_cast<__ubuf__ uint64_t *>(288U);
    __ubuf__ uint64_t *tInvDst  = reinterpret_cast<__ubuf__ uint64_t *>(512U);
    __ubuf__ uint64_t *tInvSrc  = reinterpret_cast<__ubuf__ uint64_t *>(544U);
    __ubuf__ int32_t *s1Bg0     = reinterpret_cast<__ubuf__ int32_t *>(1024U);
    __ubuf__ int32_t *s1Bg1     = reinterpret_cast<__ubuf__ int32_t *>(1280U);

    __ubuf__ float *py = reinterpret_cast<__ubuf__ float *>(PY_OFF);
    __ubuf__ float *qx = reinterpret_cast<__ubuf__ float *>(QX_OFF);
    __ubuf__ float *px = reinterpret_cast<__ubuf__ float *>(PX_OFF);
    __ubuf__ float *qy = reinterpret_cast<__ubuf__ float *>(QY_OFF);

    StoreF32D2FwdDstTabs(tDst0, tDst1, PX_OFF, PY_OFF);
    StoreF32D2FwdSrcTabs(reinterpret_cast<__ubuf__ uint64_t *>(320U), reinterpret_cast<__ubuf__ uint64_t *>(352U), POS0_OFF);
    if (!single) {
        StoreF32D2FwdSrcTabs(reinterpret_cast<__ubuf__ uint64_t *>(384U), reinterpret_cast<__ubuf__ uint64_t *>(416U), POS1_OFF);
        if (totalTiles > 2U) {
            StoreF32D2FwdSrcTabs(reinterpret_cast<__ubuf__ uint64_t *>(448U), reinterpret_cast<__ubuf__ uint64_t *>(480U), POS2_OFF);
        }
    }
    if (anySub) StoreF32D2InvTabs(tInvDst, tInvSrc, PX_OFF, QX_OFF);
    else        StoreF32D2InvTabs(tInvDst, tInvSrc, QY_OFF, PX_OFF);
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);

    vector_dup(s1Bg0, nv0, 1, 1, 1, 8, 8);
    vector_dup(s1Bg1, nv0, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vld_va_reg(VA4, tDst1, L128);
    vld_va_reg(VA5, tDst1, H128);

    __ubuf__ int32_t *linOutI = reinterpret_cast<__ubuf__ int32_t *>(anySub ? px : qy);

    for (uint32_t ti = 0U, sIn = 0U; ti < totalTiles; ++ti) {
        const uint32_t sOut = ti & 1U;
        const uint32_t off = single ? 0U : ((ti == 0U) ? 0U : (LEAD_PTS + (ti - 1U) * MID_PTS));
        const uint32_t maxP = single ? MID_PTS : ((ti == 0U) ? LEAD_PTS : MID_PTS);
        const uint32_t curPts = (numPts - off < maxP) ? (numPts - off) : maxP;
        const uint8_t vnRep = static_cast<uint8_t>((curPts + 127U) >> 7);
        const uint8_t rep = static_cast<uint8_t>(static_cast<uint32_t>(vnRep) << 1);
        const uint8_t rep64 = static_cast<uint8_t>((curPts + 31U) / 32U);
        const uint16_t dstRep = (vnRep > 1U) ? 16U : 0U;
        const uint16_t srcRep = (vnRep > 1U) ? 32U : 0U;
        const uint16_t invStride = (vnRep > 1U) ? 16U : 0U;

        const event_t curInEv = (sIn == 0U) ? EVENT_ID0 : ((sIn == 1U) ? EVENT_ID1 : EVENT_ID2);
        const event_t curOutEv = (sOut == 0U) ? EVENT_ID4 : EVENT_ID5;
        __ubuf__ uint64_t *curTSrc0 = reinterpret_cast<__ubuf__ uint64_t *>(320U + sIn * 64U);
        __ubuf__ uint64_t *curTSrc1 = reinterpret_cast<__ubuf__ uint64_t *>(352U + sIn * 64U);
        __ubuf__ float *curPos = reinterpret_cast<__ubuf__ float *>(POS0_OFF + sIn * FLAT_B);
        __ubuf__ int64_t *curOut = reinterpret_cast<__ubuf__ int64_t *>(OUT0_OFF + sOut * FLAT_B);

        if (ti > 0U) pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_V, curInEv);
        VnchwconvB32Vld(tDst0, curTSrc0, vnRep, dstRep, srcRep);
        vld_va_reg(VA6, curTSrc1, L128);
        vld_va_reg(VA7, curTSrc1, H128);
        scatter_vnchwconv_b32(VA4, VA6, vnRep, dstRep, srcRep);
        if (ti + 3U < totalTiles) {
            set_flag(PIPE_V, PIPE_MTE2, curInEv);
            wait_flag(PIPE_V, PIPE_MTE2, curInEv);
            const uint32_t nOff = LEAD_PTS + (ti + 2U) * MID_PTS;
            const uint32_t nPts = (numPts - nOff < MID_PTS) ? (numPts - nOff) : MID_PTS;
            LoadPosGen<float>(curPos, posGm, nOff, nPts, 2U);
            set_flag(PIPE_MTE2, PIPE_V, curInEv);
        }
        pipe_barrier(PIPE_V);

        __ubuf__ float *rx, *ry, *wx, *wy;
        if (anySub) {
            vadds(qx, px, ns0, rep, 1, 1, 8, 8);
            vadds(qy, py, ns1, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            if (__builtin_expect(anyScale, 0)) ScaleD2AxesFromUb(qx, qy, rep);
            vmuls(px, qx, inv0, rep, 1, 1, 8, 8);
            vmuls(py, qy, inv1, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            rx = px; ry = py; wx = qx; wy = qy;
        } else {
            if (__builtin_expect(anyScale, 0)) ScaleD2AxesFromUb(px, py, rep);
            vmuls(qx, px, inv0, rep, 1, 1, 8, 8);
            vmuls(qy, py, inv1, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            rx = qx; ry = qy; wx = px; wy = py;
        }

        __ubuf__ int32_t *wxI = reinterpret_cast<__ubuf__ int32_t *>(wx);
        __ubuf__ int32_t *wyI = reinterpret_cast<__ubuf__ int32_t *>(wy);
        __ubuf__ int32_t *rxI = reinterpret_cast<__ubuf__ int32_t *>(rx);
        vconv_f322s32z(wxI, rx, rep, 1, 1, 8, 8);
        vconv_f322s32z(wyI, ry, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        VmulSplitBgS32(rxI, wyI, s1Bg0, s1Bg1, rep, anySub);
        pipe_barrier(PIPE_V);
        vadd(wxI, wxI, rxI, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        VnchwconvB32Vld(tInvDst, tInvSrc, vnRep, invStride, invStride);
        pipe_barrier(PIPE_V);
        if (ti >= 2U) wait_flag(PIPE_MTE3, PIPE_V, curOutEv);

        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_s322s64(curOut, linOutI, rep64, 1, 1, 8, 4);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);

        set_flag(PIPE_V, PIPE_MTE3, curOutEv);
        wait_flag(PIPE_V, PIPE_MTE3, curOutEv);
        StoreOutGen(outGm, off, curOut, curPts);
        if (ti + 2U < totalTiles) set_flag(PIPE_MTE3, PIPE_V, curOutEv);
        sIn = (sIn == 2U) ? 0U : (sIn + 1U);
    }
}

// ============================================================================
// GENERAL FP32 D=2: UNIFIED COMPACT SINGLE-LOOP FLAT AoS (24b) + Vnchwconv SoA (28b) + L2CacheAlter(posGm)
// ============================================================================
template <bool ENABLE_L2_BYPASS>
__aicore__ inline void RunGenF32D2(GM_ADDR pos, GM_ADDR size, GM_ADDR start, GM_ADDR end, GM_ADDR out,
                                   const GenTilingInfo &tiling) {
    ICachePreLoad(4);
    SetMaskNorm();
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    const uint32_t N = tiling.points;
    const uint32_t cores = tiling.blockDim;
    const uint32_t alignG = tiling.alignGroup;
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    if (core >= cores) return;

    const uint32_t fullG = N / alignG;
    const uint32_t tailPts = N % alignG;
    const uint32_t baseG = fullG / cores;
    const uint32_t remG = fullG % cores;
    const uint32_t gStart = (core < remG) ? (core * (baseG + 1U)) : (remG * (baseG + 1U) + (core - remG) * baseG);
    const uint32_t gCnt = (core < remG) ? (baseG + 1U) : baseG;
    const uint32_t ptStart = gStart * alignG;
    const uint32_t numPts = gCnt * alignG + ((core + 1U == cores) ? tailPts : 0U);
    if (numPts == 0U) return;

    constexpr uint32_t LEAD_PTS = 512U;
    constexpr uint32_t MID_PTS  = 3072U;
    constexpr uint32_t FLAT_B   = MID_PTS * 8U;
    constexpr uint32_t A512_B   = MID_PTS * 4U;
    constexpr uint32_t POS0_OFF = 2560U;                       // BG0
    constexpr uint32_t POS1_OFF = POS0_OFF + FLAT_B;           // BG0
    constexpr uint32_t POS2_OFF = POS1_OFF + FLAT_B;           // BG0
    constexpr uint32_t TMP_OFF  = POS2_OFF + FLAT_B + 256U;    // BG1
    constexpr uint32_t MID_OFF  = TMP_OFF  + FLAT_B + 256U;    // BG0
    constexpr uint32_t OUT0_OFF = MID_OFF  + FLAT_B;           // BG0
    constexpr uint32_t OUT1_OFF = OUT0_OFF + FLAT_B;           // BG0
    static_assert(OUT1_OFF + FLAT_B <= 196608U, "UB F32 D2");

    __ubuf__ float *szUb = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *stUb = reinterpret_cast<__ubuf__ float *>(32U);
    __ubuf__ float *enUb = reinterpret_cast<__ubuf__ float *>(64U);
    __ubuf__ float *negStBg1 = reinterpret_cast<__ubuf__ float *>(256U);
    __ubuf__ float *negStBg0 = reinterpret_cast<__ubuf__ float *>(512U);
    __ubuf__ float *invBg1   = reinterpret_cast<__ubuf__ float *>(768U);
    __ubuf__ float *invBg0   = reinterpret_cast<__ubuf__ float *>(1024U);
    __ubuf__ float *strBg1   = reinterpret_cast<__ubuf__ float *>(1280U);
    __ubuf__ float *strBg0   = reinterpret_cast<__ubuf__ float *>(1536U);
    __ubuf__ float *sclBg1   = reinterpret_cast<__ubuf__ float *>(1792U);
    __ubuf__ float *sclBg0   = reinterpret_cast<__ubuf__ float *>(2048U);

    __ubuf__ float *tmpUb = reinterpret_cast<__ubuf__ float *>(TMP_OFF);
    __ubuf__ float *midUb = reinterpret_cast<__ubuf__ float *>(MID_OFF);

    __gm__ float *posGm = reinterpret_cast<__gm__ float *>(pos) + static_cast<uint64_t>(ptStart) * 2U;
    __gm__ int64_t *outGm = reinterpret_cast<__gm__ int64_t *>(out) + ptStart;
    ApplyL2Knapsack<float, ENABLE_L2_BYPASS>(posGm, outGm, static_cast<uint64_t>(N) * 8ULL, static_cast<uint64_t>(N) * 8ULL);

    copy_gm_to_ubuf(szUb, reinterpret_cast<__gm__ float *>(size),  0, 1, 1, 0, 0);
    copy_gm_to_ubuf(stUb, reinterpret_cast<__gm__ float *>(start), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(enUb, reinterpret_cast<__gm__ float *>(end),   0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);

    const bool single = (numPts <= MID_PTS);
    const uint32_t totalTiles = single ? 1U : (1U + (numPts - LEAD_PTS + MID_PTS - 1U) / MID_PTS);
    const uint32_t t0Pts = single ? numPts : LEAD_PTS;
    LoadPosGen<float>(reinterpret_cast<__ubuf__ float *>(POS0_OFF), posGm, 0U, t0Pts, 2U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (!single) {
        const uint32_t t1Pts = (numPts - LEAD_PTS < MID_PTS) ? (numPts - LEAD_PTS) : MID_PTS;
        LoadPosGen<float>(reinterpret_cast<__ubuf__ float *>(POS1_OFF), posGm, LEAD_PTS, t1Pts, 2U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        if (totalTiles > 2U) {
            const uint32_t t2Off = LEAD_PTS + MID_PTS;
            const uint32_t t2Pts = (numPts - t2Off < MID_PTS) ? (numPts - t2Off) : MID_PTS;
            LoadPosGen<float>(reinterpret_cast<__ubuf__ float *>(POS2_OFF), posGm, t2Off, t2Pts, 2U);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        }
    }

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    float st0, st1, sz0, sz1;
    AxisDivParams p0, p1;
    int32_t nv0;
    bool anySub, sameSt, sameSz, anyScale, floatAsm;
    ComputeD2GridParams(stUb, szUb, enUb, st0, st1, sz0, sz1, p0, p1, nv0, anySub, sameSt, sameSz, anyScale, floatAsm);
    if (!floatAsm) {
        RunGenF32D2S32Vnchwconv(posGm, outGm, numPts, single, totalTiles,
                                p0.negStart, p1.negStart, p0.inv, p1.inv, nv0, anySub, anyScale);
        return;
    }

    if (anySub && !sameSt) FillPairVec(negStBg0, -st0, -st1);
    if (!sameSz) FillPairVec(invBg0, p0.inv, p1.inv);
    FillPairVec(strBg0, 1.0f, static_cast<float>(nv0));
    if (anyScale) FillPairVec(sclBg0, p0.scale, p1.scale);
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    if (anySub && !sameSt) vadds(negStBg1, negStBg0, 0.0f, 1, 1, 1, 8, 8);
    if (!sameSz) vadds(invBg1, invBg0, 0.0f, 1, 1, 1, 8, 8);
    vadds(strBg1, strBg0, 0.0f, 1, 1, 1, 8, 8);
    if (anyScale) vadds(sclBg1, sclBg0, 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    const uint32_t flags = (anySub ? 1U : 0U) | (sameSt ? 2U : 0U) | (sameSz ? 4U : 0U) |
                           (anyScale ? 8U : 0U) | 16U;
    volatile __ubuf__ float *pUbF = reinterpret_cast<volatile __ubuf__ float *>(224U);
    pUbF[0] = -st0;
    pUbF[1] = p0.inv;

#pragma clang loop unroll(disable)
    for (uint32_t ti = 0U, sIn = 0U, off = 0U; ti < totalTiles; ++ti) {
        const uint32_t sOut = ti & 1U;
        const uint32_t maxP = single ? MID_PTS : ((ti == 0U) ? LEAD_PTS : MID_PTS);
        const uint32_t curPts = (numPts - off < maxP) ? (numPts - off) : maxP;
        const bool doPrefetch = (ti + 3U < totalTiles);
        const uint32_t nOff = doPrefetch ? (LEAD_PTS + (ti + 2U) * MID_PTS) : 0U;
        const uint32_t nPts = doPrefetch ? ((numPts - nOff < MID_PTS) ? (numPts - nOff) : MID_PTS) : 0U;

        const event_t curInEv = (sIn == 0U) ? EVENT_ID0 : ((sIn == 1U) ? EVENT_ID1 : EVENT_ID2);
        const event_t curOutEv = (sOut == 0U) ? EVENT_ID0 : EVENT_ID1;
        __ubuf__ float *curPos = reinterpret_cast<__ubuf__ float *>(POS0_OFF + sIn * FLAT_B);
        __ubuf__ int64_t *curOut = reinterpret_cast<__ubuf__ int64_t *>(OUT0_OFF + sOut * FLAT_B);
        const __ubuf__ float *pf = reinterpret_cast<const __ubuf__ float *>(224U);
        const uint32_t fl = flags ^ ((curPts == 0U) ? 31U : 0U);

        wait_flag(PIPE_MTE2, PIPE_V, curInEv);

        ComputeFlatD2Tile<true, false, true, false>(
            curPos, tmpUb, midUb, curOut,
            pf[0], pf[1], curPts, A512_B, fl,
            doPrefetch, posGm, nOff, nPts, curInEv, (ti >= 2U), curOutEv);

        set_flag(PIPE_V, PIPE_MTE3, curOutEv);
        wait_flag(PIPE_V, PIPE_MTE3, curOutEv);
        if (__builtin_expect(ti + 1U < totalTiles || ((curPts & 3U) == 0U), 1)) {
            copy_ubuf_to_gm(outGm + off, curOut, 0, 1, static_cast<uint16_t>((curPts * 8U) / 32U), 0, 0);
        } else {
            StoreOutAlignI64(outGm + off, curOut, curPts * 8U);
        }
        if (ti + 2U < totalTiles) set_flag(PIPE_MTE3, PIPE_V, curOutEv);
        sIn = (sIn == 2U) ? 0U : (sIn + 1U);
        off += curPts;
    }
}

// ============================================================================
// GENERAL FP32 D=3: UNIFIED COMPACT SINGLE-LOOP VNCHWCONV + L2CacheAlter(posGm)
// ============================================================================
template <bool ENABLE_L2_BYPASS>
__aicore__ inline void RunGenF32D3(GM_ADDR pos, GM_ADDR size, GM_ADDR start, GM_ADDR end, GM_ADDR out,
                                   const GenTilingInfo &tiling) {
    ICachePreLoad(4);
    SetMaskNorm();
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    const uint32_t N = tiling.points;
    const uint32_t cores = tiling.blockDim;
    const uint32_t alignG = tiling.alignGroup;
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    if (core >= cores) return;

    const uint32_t fullG = N / alignG;
    const uint32_t tailPts = N % alignG;
    const uint32_t baseG = fullG / cores;
    const uint32_t remG = fullG % cores;
    const uint32_t gStart = (core < remG) ? (core * (baseG + 1U)) : (remG * (baseG + 1U) + (core - remG) * baseG);
    const uint32_t gCnt = (core < remG) ? (baseG + 1U) : baseG;
    const uint32_t ptStart = gStart * alignG;
    const uint32_t numPts = gCnt * alignG + ((core + 1U == cores) ? tailPts : 0U);
    if (numPts == 0U) return;

    constexpr uint32_t LEAD0_PTS  = 512U;
    constexpr uint32_t LEAD1_PTS  = 2944U;
    constexpr uint32_t MID_PTS    = 2944U;
    constexpr uint32_t POS_SLOT_B = (MID_PTS * 12U + 511U) & ~511U;
    constexpr uint32_t OUT_SLOT_B = (MID_PTS * 8U + 511U) & ~511U;
    constexpr uint32_t ARR_512    = (MID_PTS * 4U + 511U) & ~511U;
    constexpr uint32_t POS0_OFF   = 2048U;
    constexpr uint32_t POS1_OFF   = POS0_OFF + POS_SLOT_B;
    constexpr uint32_t OUT0_OFF   = POS1_OFF + POS_SLOT_B;
    constexpr uint32_t OUT1_OFF   = OUT0_OFF + OUT_SLOT_B;
    constexpr uint32_t SCR_512    = OUT1_OFF + OUT_SLOT_B;
    constexpr uint32_t FLAT_A     = SCR_512;
    constexpr uint32_t PY_F       = SCR_512 + ARR_512 + 256U;
    constexpr uint32_t PZ_F       = SCR_512 + 2U * ARR_512 + 256U;
    constexpr uint32_t FLAT_B     = SCR_512 + 3U * ARR_512 + 1280U;
    constexpr uint32_t NEG_ST6    = FLAT_B + POS_SLOT_B;
    constexpr uint32_t INV6       = NEG_ST6 + 1536U;
    constexpr uint32_t SCL6       = INV6 + 1536U;
    static_assert(SCL6 + 1536U <= 196608U, "UB Gen F32 D3 Flat");

    __ubuf__ float *szUb = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *stUb = reinterpret_cast<__ubuf__ float *>(32U);
    __ubuf__ float *enUb = reinterpret_cast<__ubuf__ float *>(64U);

    __gm__ float *posGm = reinterpret_cast<__gm__ float *>(pos) + static_cast<uint64_t>(ptStart) * 3U;
    __gm__ int64_t *outGm = reinterpret_cast<__gm__ int64_t *>(out) + ptStart;
    ApplyL2Knapsack<float, ENABLE_L2_BYPASS>(posGm, outGm, static_cast<uint64_t>(N) * 12ULL, static_cast<uint64_t>(N) * 8ULL);

    const bool single = (numPts <= MID_PTS);
    const uint32_t t0Pts = single ? numPts : LEAD0_PTS;
    const uint32_t rem1  = numPts - t0Pts;
    const uint32_t t1Pts = (rem1 < LEAD1_PTS) ? rem1 : LEAD1_PTS;
    const uint32_t rem2  = rem1 - t1Pts;
    const uint32_t totalTiles = 1U + ((t1Pts > 0U) ? 1U : 0U) + ((rem2 + MID_PTS - 1U) / MID_PTS);
    const uint32_t leadSum = t0Pts + t1Pts;

    LoadPosGen<float>(reinterpret_cast<__ubuf__ float *>(POS0_OFF), posGm, 0U, t0Pts, 3U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(szUb, reinterpret_cast<__gm__ float *>(size),  0, 1, 1, 0, 0);
    copy_gm_to_ubuf(stUb, reinterpret_cast<__gm__ float *>(start), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(enUb, reinterpret_cast<__gm__ float *>(end),   0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    if (t1Pts > 0U) {
        LoadPosGen<float>(reinterpret_cast<__ubuf__ float *>(POS1_OFF), posGm, t0Pts, t1Pts, 3U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    StoreD3FwdDstTabs(reinterpret_cast<__ubuf__ uint64_t *>(128U),
                      reinterpret_cast<__ubuf__ uint64_t *>(160U),
                      reinterpret_cast<__ubuf__ uint64_t *>(192U), FLAT_A, PY_F, PZ_F);
    StoreD3FwdSrcTabs(reinterpret_cast<__ubuf__ uint64_t *>(224U),
                      reinterpret_cast<__ubuf__ uint64_t *>(256U),
                      reinterpret_cast<__ubuf__ uint64_t *>(288U), FLAT_B);
    StoreInvTabs(reinterpret_cast<__ubuf__ uint64_t *>(320U),
                 reinterpret_cast<__ubuf__ uint64_t *>(352U), FLAT_B, FLAT_A);
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    AxisDivParams p0, p1, p2;
    int32_t stride1, stride2;
    bool anySub, anyScale, floatAsm;
    ComputeD3GridParams(stUb, szUb, enUb, p0, p1, p2, stride1, stride2, anySub, anyScale, floatAsm);
    const bool sameSt = (p0.negStart == p1.negStart) && (p1.negStart == p2.negStart);
    const bool sameSz = (p0.inv == p1.inv) && (p1.inv == p2.inv);
    const uint32_t packedFlags = (anySub ? 1U : 0U) | (sameSt ? 2U : 0U) | (sameSz ? 4U : 0U) |
                                 (anyScale ? 8U : 0U) | (floatAsm ? 16U : 0U);

    volatile __ubuf__ float *pUbF = reinterpret_cast<volatile __ubuf__ float *>(544U);
    pUbF[0] = p0.negStart;
    pUbF[1] = p0.inv;
    pUbF[2] = static_cast<float>(stride1);
    pUbF[3] = static_cast<float>(stride2);

    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    vld_va_reg(VA4, reinterpret_cast<__ubuf__ uint64_t *>(160U), L128);
    vld_va_reg(VA5, reinterpret_cast<__ubuf__ uint64_t *>(160U), H128);
    vld_va_reg(VA6, reinterpret_cast<__ubuf__ uint64_t *>(256U), L128);
    vld_va_reg(VA7, reinterpret_cast<__ubuf__ uint64_t *>(256U), H128);

    const bool needNegSt6 = anySub && !sameSt;
    const bool needInv6   = !sameSz;
    if (needNegSt6 || needInv6 || anyScale) {
        __ubuf__ float *n6 = reinterpret_cast<__ubuf__ float *>(NEG_ST6);
        __ubuf__ float *i6 = reinterpret_cast<__ubuf__ float *>(INV6);
        __ubuf__ float *s6 = reinterpret_cast<__ubuf__ float *>(SCL6);
        if (needNegSt6) FillTripleVec6Base(n6, p0.negStart, p1.negStart, p2.negStart);
        if (needInv6)   FillTripleVec6Base(i6, p0.inv, p1.inv, p2.inv);
        if (anyScale)   FillTripleVec6Base(s6, p0.scale, p1.scale, p2.scale);
        set_flag(PIPE_S, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
        set_vector_mask(0ULL, 0x00FFFFFFULL);
        if (needNegSt6) vadds(n6 + 24U, n6, 0.0f, 15, 1, 1, 3, 0);
        if (needInv6)   vadds(i6 + 24U, i6, 0.0f, 15, 1, 1, 3, 0);
        if (anyScale)   vadds(s6 + 24U, s6, 0.0f, 15, 1, 1, 3, 0);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        pipe_barrier(PIPE_V);
    }
    if (!floatAsm) {
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(1024U), stride1, 1, 1, 1, 8, 8);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(1280U), stride1, 1, 1, 1, 8, 8);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(1536U), stride2, 1, 1, 1, 8, 8);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(1792U), stride2, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

#pragma clang loop unroll(disable)
    for (uint32_t ti = 0U, off = 0U; ti < totalTiles; ++ti) {
        const uint32_t s = ti & 1U;
        const uint32_t curPts = (ti == 0U) ? t0Pts
                              : ((ti == 1U) ? t1Pts
                                            : (((numPts - off) < MID_PTS) ? (numPts - off) : MID_PTS));
        const event_t curEv = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
        __ubuf__ float *curPos = reinterpret_cast<__ubuf__ float *>(POS0_OFF + s * POS_SLOT_B);
        __ubuf__ int64_t *curOut = reinterpret_cast<__ubuf__ int64_t *>(OUT0_OFF + s * OUT_SLOT_B);
        const bool doPrefetch = (ti + 2U < totalTiles);
        const uint32_t pOff = leadSum + ti * MID_PTS;
        const uint32_t nPts = doPrefetch ? (((numPts - pOff) < MID_PTS) ? (numPts - pOff) : MID_PTS) : 0U;
        const uint32_t fl = packedFlags ^ ((curPts == 0U) ? 31U : 0U);
        const __ubuf__ float *pf = reinterpret_cast<const __ubuf__ float *>(544U);

        wait_flag(PIPE_MTE2, PIPE_V, curEv);
        ComputeFlatD3Tile<ARR_512, FLAT_A, PY_F, PZ_F, FLAT_B, NEG_ST6, INV6, SCL6, true, false, true>(
            curPos, curOut, curPts, pf[0], pf[1], pf[2], pf[3], fl,
            doPrefetch, posGm, pOff, nPts, curEv, (ti >= 2U));

        set_flag(PIPE_V, PIPE_MTE3, curEv);
        wait_flag(PIPE_V, PIPE_MTE3, curEv);
        if (__builtin_expect(ti + 1U < totalTiles || ((curPts & 3U) == 0U), 1)) {
            copy_ubuf_to_gm(outGm + off, curOut, 0, 1, static_cast<uint16_t>((curPts * 8U) / 32U), 0, 0);
        } else {
            StoreOutAlignI64(outGm + off, curOut, curPts * 8U);
        }
        if (ti + 2U < totalTiles) set_flag(PIPE_MTE3, PIPE_V, curEv);
        off += curPts;
    }
}

// ============================================================================
// GENERAL FP16 D=2: 1x scatter_vnchwconv_b16 -> vconv_f162f32 -> vaxpy -> 1x InvVnchwconvB32 + Single outSlot (5120 pts)
// ============================================================================
template <bool ENABLE_L2_BYPASS>
__aicore__ inline void RunGenF16D2(GM_ADDR pos, GM_ADDR size, GM_ADDR start, GM_ADDR end, GM_ADDR out,
                                   const GenTilingInfo &tiling) {
    ICachePreLoad(4);
    SetMaskNorm();
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    const uint32_t N = tiling.points;
    const uint32_t cores = tiling.blockDim;
    const uint32_t alignG = tiling.alignGroup;
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    if (core >= cores) return;

    const uint32_t fullG = N / alignG;
    const uint32_t tailPts = N % alignG;
    const uint32_t baseG = fullG / cores;
    const uint32_t remG = fullG % cores;
    const uint32_t gStart = (core < remG) ? (core * (baseG + 1U)) : (remG * (baseG + 1U) + (core - remG) * baseG);
    const uint32_t gCnt = (core < remG) ? (baseG + 1U) : baseG;
    const uint32_t ptStart = gStart * alignG;
    const uint32_t numPts = gCnt * alignG + ((core + 1U == cores) ? tailPts : 0U);
    if (numPts == 0U) return;

    constexpr uint32_t LEAD_PTS = 512U;
    constexpr uint32_t TILE_PTS = 5120U;
    constexpr uint32_t POS_B    = TILE_PTS * 4U;
    constexpr uint32_t OUT_B    = TILE_PTS * 8U;
    constexpr uint32_t ARR_B    = TILE_PTS * 4U;

    constexpr uint32_t POS0_OFF = 2048U;                       // BG0
    constexpr uint32_t POS1_OFF = POS0_OFF + POS_B;            // BG0
    constexpr uint32_t POS2_OFF = POS1_OFF + POS_B;            // BG0
    constexpr uint32_t OUT0_OFF = POS2_OFF + POS_B;            // BG0
    constexpr uint32_t PY_OFF   = OUT0_OFF + OUT_B;            // BG0
    constexpr uint32_t QX_OFF   = PY_OFF + ARR_B;              // BG0 (also hx)
    constexpr uint32_t PX_OFF   = QX_OFF + ARR_B + 256U;       // BG1
    constexpr uint32_t QY_OFF   = PX_OFF + ARR_B;              // BG1 (also hy)
    static_assert(QY_OFF + ARR_B <= 196608U, "UB F16 D2 Vnchwconv");

    __ubuf__ half *szUb = reinterpret_cast<__ubuf__ half *>(0U);
    __ubuf__ half *stUb = reinterpret_cast<__ubuf__ half *>(32U);
    __ubuf__ half *enUb = reinterpret_cast<__ubuf__ half *>(64U);
    __ubuf__ uint64_t *tFwdDst  = reinterpret_cast<__ubuf__ uint64_t *>(128U);
    __ubuf__ uint64_t *tInvDst  = reinterpret_cast<__ubuf__ uint64_t *>(256U);
    __ubuf__ uint64_t *tInvSrc  = reinterpret_cast<__ubuf__ uint64_t *>(288U);
    __ubuf__ int32_t *s1Bg0 = reinterpret_cast<__ubuf__ int32_t *>(1024U);
    __ubuf__ int32_t *s1Bg1 = reinterpret_cast<__ubuf__ int32_t *>(1280U);

    __ubuf__ int64_t *outSlot = reinterpret_cast<__ubuf__ int64_t *>(OUT0_OFF);
    __ubuf__ float *py = reinterpret_cast<__ubuf__ float *>(PY_OFF);
    __ubuf__ float *qx = reinterpret_cast<__ubuf__ float *>(QX_OFF);
    __ubuf__ float *px = reinterpret_cast<__ubuf__ float *>(PX_OFF);
    __ubuf__ float *qy = reinterpret_cast<__ubuf__ float *>(QY_OFF);
    __ubuf__ half *hx = reinterpret_cast<__ubuf__ half *>(QX_OFF);
    __ubuf__ half *hy = reinterpret_cast<__ubuf__ half *>(QY_OFF);

    __gm__ half *posGm = reinterpret_cast<__gm__ half *>(pos) + static_cast<uint64_t>(ptStart) * 2U;
    __gm__ int64_t *outGm = reinterpret_cast<__gm__ int64_t *>(out) + ptStart;
    ApplyL2Knapsack<half, ENABLE_L2_BYPASS>(posGm, outGm, static_cast<uint64_t>(N) * 4ULL, static_cast<uint64_t>(N) * 8ULL);

    const bool single = (numPts <= TILE_PTS);
    const uint32_t totalTiles = single ? 1U : (1U + (numPts - LEAD_PTS + TILE_PTS - 1U) / TILE_PTS);
    const uint32_t t0Pts = single ? numPts : LEAD_PTS;

    // Issue Tile-0 pos FIRST so PIPE_V overlaps 1x VnchwconvB16 + 2x vconv_f162f32 behind sz/st/en DMA + scalar FDIV!
    LoadPosGen<half>(reinterpret_cast<__ubuf__ half *>(POS0_OFF), posGm, 0U, t0Pts, 2U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    copy_gm_to_ubuf(szUb, reinterpret_cast<__gm__ half *>(size),  0, 1, 1, 0, 0);
    copy_gm_to_ubuf(stUb, reinterpret_cast<__gm__ half *>(start), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(enUb, reinterpret_cast<__gm__ half *>(end),   0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);

    if (!single) {
        const uint32_t t1Pts = (numPts - LEAD_PTS < TILE_PTS) ? (numPts - LEAD_PTS) : TILE_PTS;
        LoadPosGen<half>(reinterpret_cast<__ubuf__ half *>(POS1_OFF), posGm, LEAD_PTS, t1Pts, 2U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        if (totalTiles > 2U) {
            const uint32_t t2Off = LEAD_PTS + TILE_PTS;
            const uint32_t t2Pts = (numPts - t2Off < TILE_PTS) ? (numPts - t2Off) : TILE_PTS;
            LoadPosGen<half>(reinterpret_cast<__ubuf__ half *>(POS2_OFF), posGm, t2Off, t2Pts, 2U);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        }
    }

    StoreF16D2FwdDstTabs(tFwdDst, QX_OFF, QY_OFF);
    StoreF16D2FwdSrcTabs(reinterpret_cast<__ubuf__ uint64_t *>(160U), POS0_OFF);
    if (!single) {
        StoreF16D2FwdSrcTabs(reinterpret_cast<__ubuf__ uint64_t *>(192U), POS1_OFF);
        StoreF16D2FwdSrcTabs(reinterpret_cast<__ubuf__ uint64_t *>(224U), POS2_OFF);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID6);

    {
        const uint8_t vnRep0 = static_cast<uint8_t>((t0Pts + 127U) >> 7);
        const uint16_t dstRep0 = (vnRep0 > 1U) ? 8U : 0U;
        const uint16_t srcRep0 = (vnRep0 > 1U) ? 16U : 0U;
        const uint8_t rep0 = static_cast<uint8_t>(static_cast<uint32_t>(vnRep0) << 1);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        VnchwconvB16Vld(tFwdDst, reinterpret_cast<__ubuf__ uint64_t *>(160U), vnRep0, dstRep0, srcRep0);
        if (totalTiles > 3U) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            const uint32_t nOff = LEAD_PTS + 2U * TILE_PTS;
            const uint32_t nPts = (numPts - nOff < TILE_PTS) ? (numPts - nOff) : TILE_PTS;
            LoadPosGen<half>(reinterpret_cast<__ubuf__ half *>(POS0_OFF), posGm, nOff, nPts, 2U);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        pipe_barrier(PIPE_V);
        vconv_f162f32(px, hx, rep0, 1, 1, 8, 4);
        vconv_f162f32(py, hy, rep0, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
    }

    // All positive finite FP16 values have FP32 exponent in [103..142] (well inside [27..227]) -> needScale is always false!
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    const float st0 = static_cast<float>(stUb[0]), st1 = static_cast<float>(stUb[1]);
    const float sz0 = static_cast<float>(szUb[0]), sz1 = static_cast<float>(szUb[1]);
    const float en0 = static_cast<float>(enUb[0]), en1 = static_cast<float>(enUb[1]);
    float ns0 = -st0, ns1 = -st1;
    float inv0 = 1.0f / sz0;
    float inv1 = __builtin_expect(sz1 == sz0, 1) ? inv0 : (1.0f / sz1);
    const int32_t nv0 = static_cast<int32_t>((en0 - st0) / sz0) + 1;
    const int64_t nv1 = static_cast<int64_t>((en1 - st1) * inv1) + 2LL;
    const bool anySub = (st0 != 0.0f) || (st1 != 0.0f);
    const bool floatAsm = (static_cast<int64_t>(nv0) * nv1 <= (1LL << 24));
    if (anySub) {
        StoreInvTabs(tInvDst, tInvSrc, PX_OFF, QX_OFF);
    } else {
        StoreInvTabs(tInvDst, tInvSrc, QY_OFF, PX_OFF);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    if (!floatAsm) {
        vector_dup(s1Bg0, nv0, 1, 1, 1, 8, 8);
        vector_dup(s1Bg1, nv0, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

    float fs1 = static_cast<float>(nv0);
    __ubuf__ float *linOut = anySub ? px : qy;

    for (uint32_t ti = 0U, sIn = 0U; ti < totalTiles; ++ti) {
        const uint32_t off = single ? 0U : ((ti == 0U) ? 0U : (LEAD_PTS + (ti - 1U) * TILE_PTS));
        const uint32_t maxP = single ? TILE_PTS : ((ti == 0U) ? LEAD_PTS : TILE_PTS);
        const uint32_t curPts = (numPts - off < maxP) ? (numPts - off) : maxP;
        const uint8_t vnRep = static_cast<uint8_t>((curPts + 127U) >> 7);
        const uint8_t rep = static_cast<uint8_t>(static_cast<uint32_t>(vnRep) << 1);
        const uint8_t rep64 = static_cast<uint8_t>((curPts + 31U) / 32U);
        const uint16_t invStride = (vnRep > 1U) ? 16U : 0U;

        if (ti > 0U) {
            const uint16_t dstRep = (vnRep > 1U) ? 8U : 0U;
            const uint16_t srcRep = (vnRep > 1U) ? 16U : 0U;
            const event_t curInEv = (sIn == 0U) ? EVENT_ID0 : ((sIn == 1U) ? EVENT_ID1 : EVENT_ID2);
            __ubuf__ uint64_t *curTFwdSrc = reinterpret_cast<__ubuf__ uint64_t *>(160U + sIn * 32U);
            __ubuf__ half *curPos = reinterpret_cast<__ubuf__ half *>(POS0_OFF + sIn * POS_B);
            pipe_barrier(PIPE_V);
            wait_flag(PIPE_MTE2, PIPE_V, curInEv);
            VnchwconvB16Vld(tFwdDst, curTFwdSrc, vnRep, dstRep, srcRep);
            if (ti + 3U < totalTiles) {
                set_flag(PIPE_V, PIPE_MTE2, curInEv);
                wait_flag(PIPE_V, PIPE_MTE2, curInEv);
                const uint32_t nOff = LEAD_PTS + (ti + 2U) * TILE_PTS;
                const uint32_t nPts = (numPts - nOff < TILE_PTS) ? (numPts - nOff) : TILE_PTS;
                LoadPosGen<half>(curPos, posGm, nOff, nPts, 2U);
                set_flag(PIPE_MTE2, PIPE_V, curInEv);
            }
            pipe_barrier(PIPE_V);
            vconv_f162f32(px, hx, rep, 1, 1, 8, 4);
            vconv_f162f32(py, hy, rep, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
        }

        __ubuf__ float *rx, *ry, *wx, *wy;
        if (anySub) {
            vadds(qx, px, ns0, rep, 1, 1, 8, 8);
            vadds(qy, py, ns1, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmuls(px, qx, inv0, rep, 1, 1, 8, 8);
            vmuls(py, qy, inv1, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            rx = px; ry = py; wx = qx; wy = qy;
        } else {
            vmuls(qx, px, inv0, rep, 1, 1, 8, 8);
            vmuls(qy, py, inv1, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            rx = qx; ry = qy; wx = px; wy = py;
        }

        if (floatAsm) {
            vconv_f322f32z(wx, rx, rep, 1, 1, 8, 8);
            vconv_f322f32z(wy, ry, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vaxpy(wx, wy, fs1, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            __ubuf__ int32_t *wxI = reinterpret_cast<__ubuf__ int32_t *>(wx);
            __ubuf__ int32_t *wyI = reinterpret_cast<__ubuf__ int32_t *>(wy);
            __ubuf__ int32_t *rxI = reinterpret_cast<__ubuf__ int32_t *>(rx);
            vconv_f322s32z(wxI, rx, rep, 1, 1, 8, 8);
            vconv_f322s32z(wyI, ry, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            VmulSplitBgS32(rxI, wyI, s1Bg0, s1Bg1, rep, anySub);
            pipe_barrier(PIPE_V);
            vadd(wxI, wxI, rxI, rep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }

        VnchwconvB32Vld(tInvDst, tInvSrc, vnRep, invStride, invStride);
        pipe_barrier(PIPE_V);
        if (ti >= 1U) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);

        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        if (floatAsm) {
            vconv_f322s64z(outSlot, linOut, rep64, 1, 1, 8, 4);
        } else {
            vconv_s322s64(outSlot, reinterpret_cast<__ubuf__ int32_t *>(linOut), rep64, 1, 1, 8, 4);
        }
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        StoreOutGen(outGm, off, outSlot, curPts);
        if (ti + 1U < totalTiles) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        sIn = (sIn == 2U) ? 0U : (sIn + 1U);
    }
}

// ============================================================================
// GENERAL FP16 D=3: 2x-WIDTH scatter_vnchwconv_b16 -> vconv_f162f32 -> INV_B32
//   - Cuts forward transpose repeats in HALF (3 b16 reps/256pt vs 6 b32 reps/256pt)
//   - Eliminates 34 KB FPOS buffer -> TILE_PTS = 3584 (14 x 256)
// ============================================================================
template <bool ENABLE_L2_BYPASS>
__aicore__ inline void RunGenF16D3(GM_ADDR pos, GM_ADDR size, GM_ADDR start, GM_ADDR end, GM_ADDR out,
                                   const GenTilingInfo &tiling) {
    ICachePreLoad(4);
    SetMaskNorm();
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    const uint32_t N = tiling.points;
    const uint32_t cores = tiling.blockDim;
    const uint32_t alignG = tiling.alignGroup;
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    if (core >= cores) return;

    const uint32_t fullG = N / alignG;
    const uint32_t tailPts = N % alignG;
    const uint32_t baseG = fullG / cores;
    const uint32_t remG = fullG % cores;
    const uint32_t gStart = (core < remG) ? (core * (baseG + 1U)) : (remG * (baseG + 1U) + (core - remG) * baseG);
    const uint32_t gCnt = (core < remG) ? (baseG + 1U) : baseG;
    const uint32_t ptStart = gStart * alignG;
    const uint32_t numPts = gCnt * alignG + ((core + 1U == cores) ? tailPts : 0U);
    if (numPts == 0U) return;

    constexpr uint32_t LEAD_PTS = 512U;
    constexpr uint32_t TILE_PTS = 3840U;
    constexpr uint32_t POS_H_B  = TILE_PTS * 6U;
    constexpr uint32_t OUT_B    = TILE_PTS * 8U;
    constexpr uint32_t ARR_512  = TILE_PTS * 4U;

    constexpr uint32_t POS0_OFF = 2048U;                         // BG0
    constexpr uint32_t POS1_OFF = POS0_OFF + POS_H_B;            // BG0
    constexpr uint32_t POS2_OFF = POS1_OFF + POS_H_B;            // BG0
    constexpr uint32_t OUT0_OFF = POS2_OFF + POS_H_B;            // BG0
    constexpr uint32_t SCR_512  = OUT0_OFF + OUT_B;              // BG0
    constexpr uint32_t PY_OFF   = SCR_512 + 0U * ARR_512;        // BG0
    constexpr uint32_t PZ_OFF   = SCR_512 + 1U * ARR_512;        // BG0
    constexpr uint32_t QX_OFF   = SCR_512 + 2U * ARR_512;        // BG0 (also hx)
    constexpr uint32_t PX_OFF   = SCR_512 + 3U * ARR_512 + 256U; // BG1
    constexpr uint32_t QY_OFF   = SCR_512 + 4U * ARR_512 + 256U; // BG1 (also hy)
    constexpr uint32_t QZ_OFF   = SCR_512 + 5U * ARR_512 + 256U; // BG1 (hz = QZ_OFF + 128U eliminates b16 BG/bank cflt)
    static_assert(SCR_512 + 6U * ARR_512 + 256U <= 196608U, "UB F16 D3");

    __ubuf__ half *szUb = reinterpret_cast<__ubuf__ half *>(0U);
    __ubuf__ half *stUb = reinterpret_cast<__ubuf__ half *>(32U);
    __ubuf__ half *enUb = reinterpret_cast<__ubuf__ half *>(64U);
    __ubuf__ int32_t *s1Bg0 = reinterpret_cast<__ubuf__ int32_t *>(1024U);
    __ubuf__ int32_t *s1Bg1 = reinterpret_cast<__ubuf__ int32_t *>(1280U);
    __ubuf__ int32_t *s2Bg0 = reinterpret_cast<__ubuf__ int32_t *>(1536U);
    __ubuf__ int32_t *s2Bg1 = reinterpret_cast<__ubuf__ int32_t *>(1792U);
    __ubuf__ uint64_t *tDst0    = reinterpret_cast<__ubuf__ uint64_t *>(128U);
    __ubuf__ uint64_t *tDst1    = reinterpret_cast<__ubuf__ uint64_t *>(160U);
    __ubuf__ uint64_t *tDst2    = reinterpret_cast<__ubuf__ uint64_t *>(192U);
    __ubuf__ uint64_t *tInvDstA = reinterpret_cast<__ubuf__ uint64_t *>(512U);
    __ubuf__ uint64_t *tInvSrcA = reinterpret_cast<__ubuf__ uint64_t *>(544U);
    __ubuf__ uint64_t *tInvDstB = reinterpret_cast<__ubuf__ uint64_t *>(576U);
    __ubuf__ uint64_t *tInvSrcB = reinterpret_cast<__ubuf__ uint64_t *>(608U);

    __ubuf__ int64_t *outSlot = reinterpret_cast<__ubuf__ int64_t *>(OUT0_OFF);
    __ubuf__ float *py = reinterpret_cast<__ubuf__ float *>(PY_OFF);
    __ubuf__ float *pz = reinterpret_cast<__ubuf__ float *>(PZ_OFF);
    __ubuf__ float *qx = reinterpret_cast<__ubuf__ float *>(QX_OFF);
    __ubuf__ float *px = reinterpret_cast<__ubuf__ float *>(PX_OFF);
    __ubuf__ float *qy = reinterpret_cast<__ubuf__ float *>(QY_OFF);
    __ubuf__ float *qz = reinterpret_cast<__ubuf__ float *>(QZ_OFF);
    __ubuf__ half *hx = reinterpret_cast<__ubuf__ half *>(QX_OFF);
    __ubuf__ half *hy = reinterpret_cast<__ubuf__ half *>(QY_OFF);
    __ubuf__ half *hz = reinterpret_cast<__ubuf__ half *>(QZ_OFF + 128U);

    __gm__ half *posGm = reinterpret_cast<__gm__ half *>(pos) + static_cast<uint64_t>(ptStart) * 3U;
    __gm__ int64_t *outGm = reinterpret_cast<__gm__ int64_t *>(out) + ptStart;
    ApplyL2Knapsack<half, ENABLE_L2_BYPASS>(posGm, outGm, static_cast<uint64_t>(N) * 6ULL, static_cast<uint64_t>(N) * 8ULL);

    const bool single = (numPts <= TILE_PTS);
    const uint32_t totalTiles = single ? 1U : (1U + (numPts - LEAD_PTS + TILE_PTS - 1U) / TILE_PTS);
    const uint32_t t0Pts = single ? numPts : LEAD_PTS;

    // Issue Tile-0 pos FIRST so PIPE_V overlaps Tile-0 b16 Vnchwconv + 3x vconv_f162f32 (+ Tile-3 prefetch) behind sz/st/en DMA + 5x FDIV!
    LoadPosGen<half>(reinterpret_cast<__ubuf__ half *>(POS0_OFF), posGm, 0U, t0Pts, 3U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    copy_gm_to_ubuf(szUb, reinterpret_cast<__gm__ half *>(size),  0, 1, 1, 0, 0);
    copy_gm_to_ubuf(stUb, reinterpret_cast<__gm__ half *>(start), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(enUb, reinterpret_cast<__gm__ half *>(end),   0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);

    if (!single) {
        const uint32_t t1Pts = (numPts - LEAD_PTS < TILE_PTS) ? (numPts - LEAD_PTS) : TILE_PTS;
        LoadPosGen<half>(reinterpret_cast<__ubuf__ half *>(POS1_OFF), posGm, LEAD_PTS, t1Pts, 3U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        if (totalTiles > 2U) {
            const uint32_t t2Off = LEAD_PTS + TILE_PTS;
            const uint32_t t2Pts = (numPts - t2Off < TILE_PTS) ? (numPts - t2Off) : TILE_PTS;
            LoadPosGen<half>(reinterpret_cast<__ubuf__ half *>(POS2_OFF), posGm, t2Off, t2Pts, 3U);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        }
    }

    StoreF16D3FwdDstTabs(tDst0, tDst1, tDst2, QX_OFF, QY_OFF, QZ_OFF + 128U);
    StoreD3FwdSrcTabs(reinterpret_cast<__ubuf__ uint64_t *>(224U),
                      reinterpret_cast<__ubuf__ uint64_t *>(256U),
                      reinterpret_cast<__ubuf__ uint64_t *>(288U), POS0_OFF);
    if (!single) {
        StoreD3FwdSrcTabs(reinterpret_cast<__ubuf__ uint64_t *>(320U),
                          reinterpret_cast<__ubuf__ uint64_t *>(352U),
                          reinterpret_cast<__ubuf__ uint64_t *>(384U), POS1_OFF);
        StoreD3FwdSrcTabs(reinterpret_cast<__ubuf__ uint64_t *>(416U),
                          reinterpret_cast<__ubuf__ uint64_t *>(448U),
                          reinterpret_cast<__ubuf__ uint64_t *>(480U), POS2_OFF);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID6);

    {
        const uint8_t vnRep16_0 = static_cast<uint8_t>((t0Pts + 255U) >> 8);
        const uint16_t fwdDstRep0 = (vnRep16_0 > 1U) ? 16U : 0U;
        const uint16_t fwdSrcRep0 = (vnRep16_0 > 1U) ? 48U : 0U;
        const uint8_t rep0 = static_cast<uint8_t>(static_cast<uint32_t>(vnRep16_0) << 2);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        VnchwconvB16Vld(tDst0, reinterpret_cast<__ubuf__ uint64_t *>(224U), vnRep16_0, fwdDstRep0, fwdSrcRep0);
        vld_va_reg(VA4, tDst1, L128);
        vld_va_reg(VA5, tDst1, H128);
        vld_va_reg(VA6, reinterpret_cast<__ubuf__ uint64_t *>(256U), L128);
        vld_va_reg(VA7, reinterpret_cast<__ubuf__ uint64_t *>(256U), H128);
        scatter_vnchwconv_b16(VA4, VA6, vnRep16_0, fwdDstRep0, fwdSrcRep0);
        pipe_barrier(PIPE_V);
        VnchwconvB16Vld(tDst2, reinterpret_cast<__ubuf__ uint64_t *>(288U), vnRep16_0, fwdDstRep0, fwdSrcRep0);
        if (totalTiles > 3U) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            const uint32_t nOff = LEAD_PTS + 2U * TILE_PTS;
            const uint32_t nPts = (numPts - nOff < TILE_PTS) ? (numPts - nOff) : TILE_PTS;
            LoadPosGen<half>(reinterpret_cast<__ubuf__ half *>(POS0_OFF), posGm, nOff, nPts, 3U);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        pipe_barrier(PIPE_V);
        vconv_f162f32(px, hx, rep0, 1, 1, 8, 4);
        vconv_f162f32(py, hy, rep0, 1, 1, 8, 4);
        vconv_f162f32(pz, hz, rep0, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
    }

    // All positive finite FP16 values have FP32 exponent in [103..142] -> needScale is always false!
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    const float st0 = static_cast<float>(stUb[0]), st1 = static_cast<float>(stUb[1]), st2 = static_cast<float>(stUb[2]);
    const float sz0 = static_cast<float>(szUb[0]), sz1 = static_cast<float>(szUb[1]), sz2 = static_cast<float>(szUb[2]);
    const float en0 = static_cast<float>(enUb[0]), en1 = static_cast<float>(enUb[1]), en2 = static_cast<float>(enUb[2]);
    float ns0 = -st0, ns1 = -st1, ns2 = -st2;
    float inv0 = 1.0f / sz0;
    float inv1 = __builtin_expect(sz1 == sz0, 1) ? inv0 : (1.0f / sz1);
    float inv2 = __builtin_expect(sz2 == sz0, 1) ? inv0 : ((sz2 == sz1) ? inv1 : (1.0f / sz2));
    const float span0 = en0 - st0, span1 = en1 - st1;
    const int32_t nv0 = static_cast<int32_t>(span0 / sz0) + 1;
    const int32_t nv1 = __builtin_expect((span1 == span0) && (sz1 == sz0), 1) ? nv0 : (static_cast<int32_t>(span1 / sz1) + 1);
    const int64_t nv2 = static_cast<int64_t>((en2 - st2) * inv2) + 2LL;
    const int32_t stride1 = nv0;
    const int32_t stride2 = nv0 * nv1;
    const bool anySub = (st0 != 0.0f) || (st1 != 0.0f) || (st2 != 0.0f);
    const bool floatAsm = (static_cast<int64_t>(nv0) * static_cast<int64_t>(nv1) * nv2 <= (1LL << 24));

    if (anySub) {
        StoreF16D3InvTabs(tInvDstA, tInvSrcA, tInvDstB, tInvSrcB, PX_OFF, QX_OFF);
    } else {
        StoreF16D3InvTabs(tInvDstA, tInvSrcA, tInvDstB, tInvSrcB, QY_OFF, PX_OFF);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    if (!floatAsm) {
        vector_dup(s1Bg0, stride1, 1, 1, 1, 8, 8);
        vector_dup(s1Bg1, stride1, 1, 1, 1, 8, 8);
        vector_dup(s2Bg0, stride2, 1, 1, 1, 8, 8);
        vector_dup(s2Bg1, stride2, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

    float fs1 = static_cast<float>(stride1);
    float fs2 = static_cast<float>(stride2);
    __ubuf__ float *linOut = anySub ? px : qy;
    for (uint32_t ti = 0U, sIn = 0U; ti < totalTiles; ++ti) {
        const uint32_t off = single ? 0U : ((ti == 0U) ? 0U : (LEAD_PTS + (ti - 1U) * TILE_PTS));
        const uint32_t limP = single ? TILE_PTS : ((ti == 0U) ? LEAD_PTS : TILE_PTS);
        const uint32_t curPts = (numPts - off < limP) ? (numPts - off) : limP;
        const uint8_t vnRep16 = static_cast<uint8_t>((curPts + 255U) >> 8);
        const uint16_t invStride = (vnRep16 > 1U) ? 32U : 0U;
        const uint8_t rep = static_cast<uint8_t>(static_cast<uint32_t>(vnRep16) << 2);
        const uint8_t rep64 = static_cast<uint8_t>((curPts + 31U) / 32U);

        if (ti > 0U) {
            const uint16_t fwdDstRep = (vnRep16 > 1U) ? 16U : 0U;
            const uint16_t fwdSrcRep = (vnRep16 > 1U) ? 48U : 0U;
            const event_t curInEv = (sIn == 0U) ? EVENT_ID0 : ((sIn == 1U) ? EVENT_ID1 : EVENT_ID2);
            __ubuf__ uint64_t *curTSrc0 = reinterpret_cast<__ubuf__ uint64_t *>(224U + sIn * 96U);
            __ubuf__ uint64_t *curTSrc1 = reinterpret_cast<__ubuf__ uint64_t *>(256U + sIn * 96U);
            __ubuf__ uint64_t *curTSrc2 = reinterpret_cast<__ubuf__ uint64_t *>(288U + sIn * 96U);
            __ubuf__ half *curPos = reinterpret_cast<__ubuf__ half *>(POS0_OFF + sIn * POS_H_B);
            wait_flag(PIPE_MTE2, PIPE_V, curInEv);
            VnchwconvB16Vld(tDst0, curTSrc0, vnRep16, fwdDstRep, fwdSrcRep);
            vld_va_reg(VA4, tDst1, L128);
            vld_va_reg(VA5, tDst1, H128);
            vld_va_reg(VA6, curTSrc1, L128);
            vld_va_reg(VA7, curTSrc1, H128);
            scatter_vnchwconv_b16(VA4, VA6, vnRep16, fwdDstRep, fwdSrcRep);
            pipe_barrier(PIPE_V);
            VnchwconvB16Vld(tDst2, curTSrc2, vnRep16, fwdDstRep, fwdSrcRep);

            if (ti + 3U < totalTiles) {
                set_flag(PIPE_V, PIPE_MTE2, curInEv);
                wait_flag(PIPE_V, PIPE_MTE2, curInEv);
                const uint32_t nOff = LEAD_PTS + (ti + 2U) * TILE_PTS;
                const uint32_t nPts = (numPts - nOff < TILE_PTS) ? (numPts - nOff) : TILE_PTS;
                LoadPosGen<half>(curPos, posGm, nOff, nPts, 3U);
                set_flag(PIPE_MTE2, PIPE_V, curInEv);
            }
            pipe_barrier(PIPE_V);

            vconv_f162f32(px, hx, rep, 1, 1, 8, 4);
            vconv_f162f32(py, hy, rep, 1, 1, 8, 4);
            vconv_f162f32(pz, hz, rep, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
        }

        __ubuf__ float *rx, *ry, *rz, *wx, *wy, *wz;
        if (anySub) {
            vadds(qx, px, ns0, rep, 1, 1, 8, 8);
            vadds(qy, py, ns1, rep, 1, 1, 8, 8);
            vadds(qz, pz, ns2, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmuls(px, qx, inv0, rep, 1, 1, 8, 8);
            vmuls(py, qy, inv1, rep, 1, 1, 8, 8);
            vmuls(pz, qz, inv2, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            rx = px; ry = py; rz = pz;
            wx = qx; wy = qy; wz = qz;
        } else {
            vmuls(qx, px, inv0, rep, 1, 1, 8, 8);
            vmuls(qy, py, inv1, rep, 1, 1, 8, 8);
            vmuls(qz, pz, inv2, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            rx = qx; ry = qy; rz = qz;
            wx = px; wy = py; wz = pz;
        }
        if (floatAsm) {
            vconv_f322f32z(wx, rx, rep, 1, 1, 8, 8);
            vconv_f322f32z(wy, ry, rep, 1, 1, 8, 8);
            vconv_f322f32z(wz, rz, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vaxpy(wx, wy, fs1, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vaxpy(wx, wz, fs2, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            LinearizeD3S32(wx, wy, wz, rx, ry, rz, rep, anySub);
        }

        VnchwconvB32Vld(tInvDstA, tInvSrcA, vnRep16, invStride, invStride);
        VnchwconvB32Vld4(tInvDstB, tInvSrcB, vnRep16, invStride, invStride);
        pipe_barrier(PIPE_V);
        if (ti >= 1U) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);

        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        if (floatAsm) {
            vconv_f322s64z(outSlot, linOut, rep64, 1, 1, 8, 4);
        } else {
            vconv_s322s64(outSlot, reinterpret_cast<__ubuf__ int32_t *>(linOut), rep64, 1, 1, 8, 4);
        }
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        StoreOutGen(outGm, off, outSlot, curPts);
        if (ti + 1U < totalTiles) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        sIn = (sIn == 2U) ? 0U : (sIn + 1U);
    }
}

#endif

template <uint32_t GRD_PATH>
__global__ __aicore__ void grid_cluster(GM_ADDR pos, GM_ADDR size, GM_ADDR start, GM_ADDR end,
                                        GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    REGISTER_TILING_DEFAULT(GridClusterTilingData);
#ifdef __DAV_C220_VEC__
#ifdef DTYPE_POS
    constexpr bool COMPILE_F16 = (sizeof(DTYPE_POS) == 2U);
    constexpr bool COMPILE_F32 = !COMPILE_F16;
#else
    constexpr bool COMPILE_F16 = true;
    constexpr bool COMPILE_F32 = true;
#endif
    if constexpr (GRD_PATH == GRD_PATH_TINY_F32_D3_1C) {
        if constexpr (COMPILE_F32) RunSingleShotSoAD3Mul<1024U>(pos, size, start, end, out, tiling);
    } else if constexpr (GRD_PATH == GRD_PATH_SCALAR_F32_D2) {
        if constexpr (COMPILE_F32) RunScalarF32D2(pos, size, start, end, out);
    } else if constexpr (GRD_PATH == GRD_PATH_CHUNK1280_F32_D2) {
        if constexpr (COMPILE_F32) RunChunkFlatD2Mul<1280U>(pos, size, start, end, out, tiling);
    } else if constexpr (GRD_PATH == GRD_PATH_CHUNK1K_F32_D3) {
        if constexpr (COMPILE_F32) RunChunkD3Vnchwconv0Cflt<1024U, true>(pos, size, start, end, out, tiling);
    } else if constexpr (GRD_PATH == GRD_PATH_CHUNK2K_F32_D3) {
        if constexpr (COMPILE_F32) RunChunkD3Vnchwconv0Cflt<2048U, true>(pos, size, start, end, out, tiling);
    } else if constexpr (GRD_PATH == GRD_PATH_CHUNK25K_F32_D3) {
        if constexpr (COMPILE_F32) RunChunkDoubleBufD3Vnchwconv6<25088U, 512U, 2944U, 2944U>(pos, size, start, end, out, tiling);
    } else if constexpr (GRD_PATH == GRD_PATH_CHUNK10K_F32_D2) {
        if constexpr (COMPILE_F32) RunChunkEarlyPrivFlatD2Mul<10240U, 512U, 2560U, 3072U>(pos, size, start, end, out, tiling);
    } else if constexpr (GRD_PATH == GRD_PATH_MICRO_F32) {
        if constexpr (COMPILE_F32) {
            GenTilingInfo tilingData = ReadCoreTiling(tiling);
            RunMicroF32(pos, size, start, end, out, tilingData);
        }
    } else if constexpr (GRD_PATH == GRD_PATH_MICRO_F16) {
        if constexpr (COMPILE_F16) {
            GenTilingInfo tilingData = ReadCoreTiling(tiling);
            RunMicroF16(pos, size, start, end, out, tilingData);
        }
    } else if constexpr (GRD_PATH == GRD_PATH_GEN_F32_D2_MIX || GRD_PATH == GRD_PATH_GEN_F32_D2_AIV) {
        if constexpr (COMPILE_F32) {
            GenTilingInfo tilingData = ReadCoreTiling(tiling);
            RunGenF32D2<GRD_PATH == GRD_PATH_GEN_F32_D2_MIX>(pos, size, start, end, out, tilingData);
        }
    } else if constexpr (GRD_PATH == GRD_PATH_GEN_F32_D3_MIX || GRD_PATH == GRD_PATH_GEN_F32_D3_AIV) {
        if constexpr (COMPILE_F32) {
            GenTilingInfo tilingData = ReadCoreTiling(tiling);
            RunGenF32D3<GRD_PATH == GRD_PATH_GEN_F32_D3_MIX>(pos, size, start, end, out, tilingData);
        }
    } else if constexpr (GRD_PATH == GRD_PATH_GEN_F16_D2_MIX || GRD_PATH == GRD_PATH_GEN_F16_D2_AIV) {
        if constexpr (COMPILE_F16) {
            GenTilingInfo tilingData = ReadCoreTiling(tiling);
            RunGenF16D2<true>(pos, size, start, end, out, tilingData);
        }
    } else {
        if constexpr (COMPILE_F16) {
            GenTilingInfo tilingData = ReadCoreTiling(tiling);
            RunGenF16D3<true>(pos, size, start, end, out, tilingData);
        }
    }
#else
    (void)pos; (void)size; (void)start; (void)end; (void)out; (void)tiling;
#endif
}
