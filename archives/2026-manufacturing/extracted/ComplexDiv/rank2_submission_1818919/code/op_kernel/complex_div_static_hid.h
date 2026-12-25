// Compile-time zero-overhead specialized kernels for canonical float32 & complex64 shapes (CASE_KEY 84..93)
// - Zero GET_TILING_DATA_WITH_STRUCT GM load
// - Zero inner-loop set_va_reg_sb (all VA0..VA7 preloaded once in prologue -> zero WAR/S_DRAIN stalls)
// - 100% 3-Macro-Bank (MB0/MB1/MB2) & %512 bank-conflict-free UB layouts (MB1 ubMerge on H15/H17/H18!)
// - 4-buffer 32KB pipeline on H16 + exact 728B AlignB32 store on H14
#pragma once

#include "kernel_operator.h"

namespace ComplexDivStaticHid {

using namespace AscendC;

template <typename T>
__aicore__ inline __ubuf__ T *UbPtr(uint32_t byteOff) {
    return reinterpret_cast<__ubuf__ T *>(get_imm(0) + byteOff);
}

__aicore__ inline void Preload1StepVA(
    __ubuf__ float *a, __ubuf__ float *b,
    __ubuf__ float *ubSplit, __ubuf__ float *ubMerge,
    __ubuf__ float *re, __ubuf__ float *im) {
    uint64_t d0[8], d1[8], s0[8], s1[8];
    uint64_t ab = reinterpret_cast<uint64_t>(a);
    uint64_t bb = reinterpret_cast<uint64_t>(b);
    uint64_t xb = reinterpret_cast<uint64_t>(ubSplit);
    uint64_t ob = reinterpret_cast<uint64_t>(ubMerge);
    uint64_t rb = reinterpret_cast<uint64_t>(re);
    uint64_t ib = reinterpret_cast<uint64_t>(im);

    #pragma unroll
    for (uint32_t k = 0U; k < 2U; ++k) {
        uint64_t off0 = static_cast<uint64_t>(k) * 64ULL;
        uint64_t off1 = static_cast<uint64_t>(k + 2U) * 64ULL;
        d0[4U * k + 0U] = ab + off0;
        d0[4U * k + 1U] = ab + off0 + 32ULL;
        d0[4U * k + 2U] = bb + off0;
        d0[4U * k + 3U] = bb + off0 + 32ULL;
        d1[4U * k + 0U] = ab + off1;
        d1[4U * k + 1U] = ab + off1 + 32ULL;
        d1[4U * k + 2U] = bb + off1;
        d1[4U * k + 3U] = bb + off1 + 32ULL;
    }
    #pragma unroll
    for (uint32_t i = 0U; i < 8U; ++i) {
        s0[i] = xb + static_cast<uint64_t>(i) * 32ULL;
        s1[i] = xb + static_cast<uint64_t>(i + 8U) * 32ULL;
    }
    AscendC::ResetMask();
    AscendC::SetMaskNorm();
    set_va_reg_sb(VA0, d0);
    set_va_reg_sb(VA1, d1);
    set_va_reg_sb(VA2, s0);
    set_va_reg_sb(VA3, s1);

    #pragma unroll
    for (uint32_t j = 0U; j < 4U; ++j) {
        uint64_t off0 = static_cast<uint64_t>(j) * 32ULL;
        uint64_t off1 = static_cast<uint64_t>(j + 4U) * 32ULL;
        d0[2U * j + 0U] = ob + off0;
        d0[2U * j + 1U] = ob + 256ULL + off0;
        d1[2U * j + 0U] = ob + off1;
        d1[2U * j + 1U] = ob + 256ULL + off1;
    }
    #pragma unroll
    for (uint32_t k = 0U; k < 4U; ++k) {
        uint64_t off = static_cast<uint64_t>(k) * 64ULL;
        s0[2U * k + 0U] = rb + off;
        s0[2U * k + 1U] = ib + off;
        s1[2U * k + 0U] = rb + off + 32ULL;
        s1[2U * k + 1U] = ib + off + 32ULL;
    }
    set_va_reg_sb(VA4, d0);
    set_va_reg_sb(VA5, d1);
    set_va_reg_sb(VA6, s0);
    set_va_reg_sb(VA7, s1);
}

// ============================================================================
// CASE_KEY 84: float32 [512,512] / [1,512] -> [512,512] (MIX_AIV_1_0, 20c)
// ============================================================================
__aicore__ __attribute__((aligned(512))) inline void RunH09_f32_512x512(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out) {
    uint32_t coreIdx = AscendC::GetBlockIdx();
    if (coreIdx >= 20U) {
        return;
    }
    uint32_t rStart = coreIdx * 25U + (coreIdx < 12U ? coreIdx : 12U);
    uint8_t  r1     = (coreIdx < 12U) ? 13U : 12U;
    uint16_t b1     = static_cast<uint16_t>(r1) * 64U;

    __ubuf__ float *ubA0  = UbPtr<float>(0x00000U);  // 26KB, MB0, %512==0
    __ubuf__ float *ubA1  = UbPtr<float>(0x08000U);  // 26KB, MB0, %512==0
    __ubuf__ float *ubInv = UbPtr<float>(0x10100U);  // 2KB,  MB1, %512==256
    __ubuf__ float *ubB   = UbPtr<float>(0x11100U);  // 2KB,  MB1, %512==256
    __ubuf__ float *one   = UbPtr<float>(0x12100U);  // 256B, MB1
    __ubuf__ float *ubC0  = UbPtr<float>(0x20000U);  // 26KB, MB2, %512==0
    __ubuf__ float *ubC1  = UbPtr<float>(0x28000U);  // 26KB, MB2, %512==0

    uint32_t elemOff = rStart * 512U;
    __gm__ float *gmA = reinterpret_cast<__gm__ float *>(dividend) + elemOff;
    __gm__ float *gmO = reinterpret_cast<__gm__ float *>(out) + elemOff;

    copy_gm_to_ubuf(ubB, reinterpret_cast<__gm__ float *>(divisor), 0, 1U, 64U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    copy_gm_to_ubuf(ubA0, gmA, 0, 1U, 832U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(ubA1, gmA + 6656U, 0, 1U, b1, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    set_vector_mask(0ULL, ~0ULL);
    vector_dup(one, 1.0f, 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    pipe_barrier(PIPE_V);

    vdiv(ubInv, one, ubB, 8U, 1, 0, 1, 8, 0, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);

    #pragma unroll
    for (uint32_t k = 0U; k < 8U; ++k) {
        uint32_t off = k * 64U;
        vmul(ubC0 + off, ubA0 + off, ubInv + off, 13U, 1, 1, 1, 64, 64, 0);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(gmO, ubC0, 0, 1U, 832U, 0U, 0U);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    #pragma unroll
    for (uint32_t k = 0U; k < 8U; ++k) {
        uint32_t off = k * 64U;
        vmul(ubC1 + off, ubA1 + off, ubInv + off, r1, 1, 1, 1, 64, 64, 0);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(gmO + 6656U, ubC1, 0, 1U, b1, 0U, 0U);
}

// ============================================================================
// CASE_KEY 85: float32 [1,1024] / [1024,1] -> [1024,1024] (MIX_AIV_1_0, 20c)
// ============================================================================
__aicore__ __attribute__((aligned(512))) inline void RunH10_f32_1x1024_1024x1(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out) {
    uint32_t coreIdx = AscendC::GetBlockIdx();
    if (coreIdx >= 20U) {
        return;
    }
    uint32_t rowBase    = coreIdx * 51U + (coreIdx < 4U ? coreIdx : 4U);
    uint8_t  r3         = (coreIdx < 4U) ? 13U : 12U;
    uint32_t rowAligned = (coreIdx == 19U) ? 960U : (rowBase & ~7U);
    uint32_t rem        = rowBase - rowAligned;

    __ubuf__ float *ubA     = UbPtr<float>(0x00000U);  // 4KB,  MB0, %512==0
    __ubuf__ float *one     = UbPtr<float>(0x01200U);  // 256B, MB0
    __ubuf__ float *ubB     = UbPtr<float>(0x01400U);  // 256B, MB0 (8 blks = 64 floats)
    __ubuf__ float *ubInv   = UbPtr<float>(0x01600U);  // 256B, MB0
    __ubuf__ float *ubInvBB = UbPtr<float>(0x02100U);  // 2KB,  MB0, %512==256
    __ubuf__ float *ubC0    = UbPtr<float>(0x10000U);  // 52KB, MB1, %512==0
    __ubuf__ float *ubC1    = UbPtr<float>(0x20000U);  // 52KB, MB2, %512==0

    copy_gm_to_ubuf(ubB, reinterpret_cast<__gm__ float *>(divisor) + rowAligned, 0, 1U, 8U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    copy_gm_to_ubuf(ubA, reinterpret_cast<__gm__ float *>(dividend), 0, 1U, 128U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    set_vector_mask(0ULL, ~0ULL);
    vector_dup(one, 1.0f, 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    pipe_barrier(PIPE_V);

    vdiv(ubInv, one, ubB, 1U, 1, 0, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(ubInvBB), reinterpret_cast<__ubuf__ uint32_t *>(ubInv), 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    pipe_barrier(PIPE_V);

    __gm__ float *gmO = reinterpret_cast<__gm__ float *>(out) + static_cast<uint64_t>(rowBase) * 1024ULL;

    __ubuf__ float *b0 = ubInvBB + rem * 8U;
    #pragma unroll
    for (uint32_t k = 0U; k < 16U; ++k) {
        uint32_t off = k * 64U;
        vmul(ubC0 + off, ubA + off, b0, 13U, 1, 1, 0, 128, 0, 1);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(gmO, ubC0, 0, 1U, 1664U, 0U, 0U);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);

    __ubuf__ float *b1 = ubInvBB + (rem + 13U) * 8U;
    #pragma unroll
    for (uint32_t k = 0U; k < 16U; ++k) {
        uint32_t off = k * 64U;
        vmul(ubC1 + off, ubA + off, b1, 13U, 1, 1, 0, 128, 0, 1);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(gmO + 13312U, ubC1, 0, 1U, 1664U, 0U, 0U);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    __ubuf__ float *b2 = ubInvBB + (rem + 26U) * 8U;
    #pragma unroll
    for (uint32_t k = 0U; k < 16U; ++k) {
        uint32_t off = k * 64U;
        vmul(ubC0 + off, ubA + off, b2, 13U, 1, 1, 0, 128, 0, 1);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(gmO + 26624U, ubC0, 0, 1U, 1664U, 0U, 0U);

    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    __ubuf__ float *b3 = ubInvBB + (rem + 39U) * 8U;
    #pragma unroll
    for (uint32_t k = 0U; k < 16U; ++k) {
        uint32_t off = k * 64U;
        vmul(ubC1 + off, ubA + off, b3, r3, 1, 1, 0, 128, 0, 1);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(gmO + 39936U, ubC1, 0, 1U, static_cast<uint16_t>(r3) * 128U, 0U, 0U);
}

// ============================================================================
// CASE_KEY 86: float32 [2048,2048] / [1,2048] -> [2048,2048] (MIX_AIV_1_0, 20c)
// ============================================================================
__aicore__ __attribute__((aligned(512))) inline void RunH11_f32_2048x2048(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out) {
    uint32_t coreIdx = AscendC::GetBlockIdx();
    if (coreIdx >= 20U) {
        return;
    }
    uint32_t rStart = coreIdx * 102U + (coreIdx < 8U ? coreIdx : 8U);
    uint32_t nTiles = (coreIdx < 8U) ? 52U : 51U;

    __ubuf__ float *ubA[4] = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U), UbPtr<float>(0x08000U), UbPtr<float>(0x0C000U)};
    __ubuf__ float *ubInv  = UbPtr<float>(0x10100U);  // 16KB (2 rows), MB1, %512==256
    __ubuf__ float *ubB    = UbPtr<float>(0x14100U);  // 8KB, MB1
    __ubuf__ float *one    = UbPtr<float>(0x16100U);  // 256B, MB1
    __ubuf__ float *ubC[4] = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U), UbPtr<float>(0x28000U), UbPtr<float>(0x2C000U)};

    uint64_t baseOff = static_cast<uint64_t>(rStart) * 2048ULL;
    __gm__ float *gmA = L2CacheAlter<float, CacheRwMode::READ>(reinterpret_cast<__gm__ float *>(dividend), CacheMode::CACHE_MODE_DISABLE) + baseOff;
    __gm__ float *gmO = reinterpret_cast<__gm__ float *>(out) + baseOff;

    copy_gm_to_ubuf(ubB, reinterpret_cast<__gm__ float *>(divisor), 0, 1U, 256U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    copy_gm_to_ubuf(ubA[0], gmA + 0ULL,     0, 1U, 512U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(ubA[1], gmA + 4096ULL,  0, 1U, 512U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(ubA[2], gmA + 8192ULL,  0, 1U, 512U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    copy_gm_to_ubuf(ubA[3], gmA + 12288ULL, 0, 1U, 512U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    set_vector_mask(0ULL, ~0ULL);
    vector_dup(one, 1.0f, 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    pipe_barrier(PIPE_V);

    vdiv(ubInv, one, ubB, 32U, 1, 0, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    copy_ubuf_to_ubuf(ubInv + 2048U, ubInv, 0, 1U, 256U, 0U, 0U);
    pipe_barrier(PIPE_V);

    for (uint32_t t = 0U; t < 51U; ++t) {
        uint32_t s = t & 3U;
        event_t ev = static_cast<event_t>(s);

        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (t >= 4U) {
            wait_flag(PIPE_MTE3, PIPE_V, ev);
        }
        vmul(ubC[s], ubA[s], ubInv, 64U, 1, 1, 1, 8, 8, 8);
        if (t + 4U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, ev);
        }
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(gmO + static_cast<uint64_t>(t) * 4096ULL, ubC[s], 0, 1U, 512U, 0U, 0U);
        if (t + 4U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, ev);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            uint16_t nextBlks = (t == 47U) ? 256U : 512U;
            copy_gm_to_ubuf(ubA[s], gmA + static_cast<uint64_t>(t + 4U) * 4096ULL, 0, 1U, nextBlks, 0U, 0U);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
    }
    if (nTiles == 52U) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        vmul(ubC[3], ubA[3], ubInv, 32U, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        copy_ubuf_to_gm(gmO + 51ULL * 4096ULL, ubC[3], 0, 1U, 256U, 0U, 0U);
    }
}

// ============================================================================
// CASE_KEY 87: float32 [1,4096] / [4096,4096] -> [4096,4096] (MIX_AIV_1_0, 20c)
// ============================================================================
__aicore__ __attribute__((aligned(512))) inline void RunH12_f32_4096x4096(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out) {
    uint32_t coreIdx = AscendC::GetBlockIdx();
    if (coreIdx >= 20U) {
        return;
    }
    __ubuf__ float *ubB[3] = {UbPtr<float>(0x00000U), UbPtr<float>(0x08000U), UbPtr<float>(0x10000U)};
    __ubuf__ float *ubA    = UbPtr<float>(0x18100U);  // 16KB, MB1, %512==256
    __ubuf__ float *ubC[2] = {UbPtr<float>(0x20000U), UbPtr<float>(0x28000U)};

    uint32_t rStart = coreIdx * 204U + (coreIdx < 16U ? coreIdx : 16U);
    uint32_t nTiles = (coreIdx < 16U) ? 103U : 102U;

    uint64_t baseOff = static_cast<uint64_t>(rStart) * 4096ULL;
    __gm__ float *gmB = L2CacheAlter<float, CacheRwMode::READ>(reinterpret_cast<__gm__ float *>(divisor), CacheMode::CACHE_MODE_DISABLE) + baseOff;
    __gm__ float *gmO = reinterpret_cast<__gm__ float *>(out) + baseOff;

    copy_gm_to_ubuf(ubA, reinterpret_cast<__gm__ float *>(dividend), 0, 1U, 512U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    copy_gm_to_ubuf(ubB[0], gmB + 0ULL,     0, 1U, 1024U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(ubB[1], gmB + 8192ULL,  0, 1U, 1024U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(ubB[2], gmB + 16384ULL, 0, 1U, 1024U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    set_vector_mask(0ULL, ~0ULL);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    uint32_t sb = 0U;
    for (uint32_t t = 0U; t < 102U; ++t) {
        event_t evB = static_cast<event_t>(sb);
        uint32_t sc = t & 1U;
        event_t evC = static_cast<event_t>(sc);

        wait_flag(PIPE_MTE2, PIPE_V, evB);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, evC);
        }
        __ubuf__ float *pB = ubB[sb];
        __ubuf__ float *pC = ubC[sc];
        vdiv(pC,         ubA, pB,         64U, 1, 1, 1, 8, 8, 8);
        vdiv(pC + 4096U, ubA, pB + 4096U, 64U, 1, 1, 1, 8, 8, 8);
        if (t + 3U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, evB);
        }
        set_flag(PIPE_V, PIPE_MTE3, evC);
        wait_flag(PIPE_V, PIPE_MTE3, evC);
        copy_ubuf_to_gm(gmO + static_cast<uint64_t>(t) * 8192ULL, pC, 0, 1U, 1024U, 0U, 0U);
        if (t + 2U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, evC);
        }
        if (t + 3U < nTiles) {
            wait_flag(PIPE_V, PIPE_MTE2, evB);
            uint16_t nextBlks = (t == 99U) ? 512U : 1024U;
            copy_gm_to_ubuf(pB, gmB + static_cast<uint64_t>(t + 3U) * 8192ULL, 0, 1U, nextBlks, 0U, 0U);
            set_flag(PIPE_MTE2, PIPE_V, evB);
        }
        if (++sb == 3U) {
            sb = 0U;
        }
    }
    if (nTiles == 103U) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        vdiv(ubC[0], ubA, ubB[0], 64U, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(gmO + 102ULL * 8192ULL, ubC[0], 0, 1U, 512U, 0U, 0U);
    }
}

// ============================================================================
// CASE_KEY 88: complex64 [1,1] / [8,8] -> [8,8] (MIX_AIV_1_0, 1c)
// ============================================================================
__aicore__ __attribute__((aligned(512))) inline void RunH13_c64_1x1_8x8(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out) {
    copy_gm_to_ubuf(UbPtr<float>(0x00000U), reinterpret_cast<__gm__ float *>(divisor), 0, 1U, 16U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    const __gm__ float *gmA = reinterpret_cast<const __gm__ float *>(dividend);
    float a0 = gmA[0];
    float b0 = gmA[1];
    Preload1StepVA(UbPtr<float>(0x10000U), UbPtr<float>(0x28100U), UbPtr<float>(0x00000U), UbPtr<float>(0x20000U), UbPtr<float>(0x18000U), UbPtr<float>(0x1A000U));
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(UbPtr<float>(0x0E100U), 1.0f, 1U, 1U, 1U, 8U, 0U);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);

    scatter_vnchwconv_b32(VA0, VA2, 1U, 0U, 0U);
    pipe_barrier(PIPE_V);

    vmul(UbPtr<float>(0x08000U), UbPtr<float>(0x10000U), UbPtr<float>(0x10000U), 1U, 1, 1, 1, 8, 8, 8);
    vmuls(UbPtr<float>(0x18000U), UbPtr<float>(0x10000U), a0, 1U, 1, 1, 8, 8);
    vmuls(UbPtr<float>(0x1A000U), UbPtr<float>(0x10000U), b0, 1U, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmla(UbPtr<float>(0x08000U), UbPtr<float>(0x28100U), UbPtr<float>(0x28100U), 1U, 1, 1, 1, 8, 8, 8);
    vaxpy(UbPtr<float>(0x18000U), UbPtr<float>(0x28100U), b0, 1U, 1, 1, 8, 8);
    vaxpy(UbPtr<float>(0x1A000U), UbPtr<float>(0x28100U), -a0, 1U, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vdiv(UbPtr<float>(0x2A100U), UbPtr<float>(0x0E100U), UbPtr<float>(0x08000U), 1U, 1, 0, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);

    vmul(UbPtr<float>(0x18000U), UbPtr<float>(0x18000U), UbPtr<float>(0x2A100U), 1U, 1, 1, 1, 8, 8, 8);
    vmul(UbPtr<float>(0x1A000U), UbPtr<float>(0x1A000U), UbPtr<float>(0x2A100U), 1U, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    scatter_vnchwconv_b32(VA4, VA6, 1U, 0U, 0U);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ float *>(out), UbPtr<float>(0x20000U), 0, 1U, 16U, 0U, 0U);
}

// ============================================================================
// CASE_KEY 89: complex64 [7,13] / [7,1] -> [7,13] (MIX_AIV_1_0, 1c)
// ============================================================================
__aicore__ __attribute__((aligned(512))) inline void RunH14_c64_7x13_7x1(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out) {
    __ubuf__ float *ubA  = UbPtr<float>(0x00000U);  // MB0
    __ubuf__ float *re   = UbPtr<float>(0x08000U);  // MB0, %512==0
    __ubuf__ float *im   = UbPtr<float>(0x0A000U);  // MB0, %512==0
    __ubuf__ float *scr  = UbPtr<float>(0x0C000U);  // MB0
    __ubuf__ float *a    = UbPtr<float>(0x10000U);  // MB1, %512==0
    __ubuf__ float *b    = UbPtr<float>(0x12000U);  // MB1, %512==0
    __ubuf__ float *tmp  = UbPtr<float>(0x14100U);  // MB1, %512==256
    __ubuf__ float *uExp = UbPtr<float>(0x18100U);  // MB1, %512==256
    __ubuf__ float *ubO  = UbPtr<float>(0x20000U);  // MB2, %512==0
    __ubuf__ float *vExp = UbPtr<float>(0x28100U);  // MB2, %512==256

    copy_gm_to_ubuf_align_b32(ubA, reinterpret_cast<__gm__ float *>(dividend), 0, 1U, 728U, 0U, 0U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    // Preload 2-step natural Interleave VA0..VA7 behind MTE2!
    {
        uint64_t d0[8], d1[8], s0[8], s1[8], d2[8], d3[8];
        uint64_t rb = reinterpret_cast<uint64_t>(re);
        uint64_t ib = reinterpret_cast<uint64_t>(im);
        uint64_t sb = reinterpret_cast<uint64_t>(scr);
        uint64_t ob = reinterpret_cast<uint64_t>(ubO);
        #pragma unroll
        for (uint32_t k = 0U; k < 8U; ++k) {
            s0[k] = rb + static_cast<uint64_t>(k) * 32ULL;
            s1[k] = ib + static_cast<uint64_t>(k) * 32ULL;
        }
        #pragma unroll
        for (uint32_t k = 0U; k < 4U; ++k) {
            uint64_t off0 = static_cast<uint64_t>(k) * 64ULL;
            uint64_t off1 = static_cast<uint64_t>(k + 4U) * 64ULL;
            d0[2U * k + 0U] = sb + off0;
            d0[2U * k + 1U] = sb + off0 + 32ULL;
            d1[2U * k + 0U] = sb + off1;
            d1[2U * k + 1U] = sb + off1 + 32ULL;
            d2[2U * k + 0U] = ob + off0;
            d2[2U * k + 1U] = ob + off0 + 32ULL;
            d3[2U * k + 0U] = ob + off1;
            d3[2U * k + 1U] = ob + off1 + 32ULL;
        }
        AscendC::ResetMask();
        AscendC::SetMaskNorm();
        set_va_reg_sb(VA0, d0);
        set_va_reg_sb(VA1, d1);
        set_va_reg_sb(VA2, s0);
        set_va_reg_sb(VA3, s1);
        set_va_reg_sb(VA4, d2);
        set_va_reg_sb(VA5, d3);
        set_va_reg_sb(VA6, d0);
        set_va_reg_sb(VA7, d1);
    }

    const __gm__ float *gmB = reinterpret_cast<const __gm__ float *>(divisor);
    float u[7], v[7];
    #pragma unroll
    for (uint32_t r = 0U; r < 7U; ++r) {
        float cr = gmB[2U * r];
        float dr = gmB[2U * r + 1U];
        float inv = 1.0f / (cr * cr + dr * dr);
        u[r] = cr * inv;
        v[r] = dr * inv;
    }

    set_vector_mask(0ULL, 0x0000000000001FFFULL); vector_dup(uExp, u[0], 1U, 1, 1, 8, 0); vector_dup(vExp, v[0], 1U, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x0000000003FFE000ULL); vector_dup(uExp, u[1], 1U, 1, 1, 8, 0); vector_dup(vExp, v[1], 1U, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x0000007FFC000000ULL); vector_dup(uExp, u[2], 1U, 1, 1, 8, 0); vector_dup(vExp, v[2], 1U, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x000FFF8000000000ULL); vector_dup(uExp, u[3], 1U, 1, 1, 8, 0); vector_dup(vExp, v[3], 1U, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0xFFF0000000000000ULL); vector_dup(uExp, u[4], 1U, 1, 1, 8, 0); vector_dup(vExp, v[4], 1U, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x0000000000000001ULL); vector_dup(uExp + 64U, u[4], 1U, 1, 1, 8, 0); vector_dup(vExp + 64U, v[4], 1U, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x0000000000003FFEULL); vector_dup(uExp + 64U, u[5], 1U, 1, 1, 8, 0); vector_dup(vExp + 64U, v[5], 1U, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x0000000007FFC000ULL); vector_dup(uExp + 64U, u[6], 1U, 1, 1, 8, 0); vector_dup(vExp + 64U, v[6], 1U, 1, 1, 8, 0);
    set_vector_mask(0ULL, ~0ULL);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);

    __ubuf__ uint32_t *dum = UbPtr<uint32_t>(0x1E000U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(a), reinterpret_cast<__ubuf__ uint32_t *>(ubA), dum, 4U, 1U, 1U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(b), reinterpret_cast<__ubuf__ uint32_t *>(ubA), dum, 4U, 1U, 2U, 8U, 0U);
    pipe_barrier(PIPE_V);

    vmul(re,  a, uExp, 2U, 1, 1, 1, 8, 8, 8);
    vmul(im,  b, uExp, 2U, 1, 1, 1, 8, 8, 8);
    vmul(tmp, a, vExp, 2U, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmla(re, b,  vExp, 2U, 1, 1, 1, 8, 8, 8);
    vsub(im, im, tmp,  2U, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    scatter_vnchwconv_b32(VA0, VA2, 2U, 16U, 8U);
    pipe_barrier(PIPE_V);
    scatter_vnchwconv_b32(VA4, VA6, 2U, 16U, 16U);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float *>(out), ubO, 0, 1U, 728U, 0U, 0U, 0U, 0U);
}

// ============================================================================
// CASE_KEY 90: complex64 [512,512] / [1,512] -> [512,512] (MIX_AIV_1_0, 20c)
// ============================================================================
__aicore__ __attribute__((aligned(512))) inline void RunH15_c64_512x512(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out) {
    uint32_t coreIdx = AscendC::GetBlockIdx();
    if (coreIdx >= 20U) {
        return;
    }
    uint32_t rStart   = coreIdx * 25U + (coreIdx < 12U ? coreIdx : 12U);
    uint32_t lastRows = (coreIdx < 12U) ? 2U : 1U;
    uint16_t lastBlks = static_cast<uint16_t>(lastRows * 128U);
    uint8_t  lastRep1 = static_cast<uint8_t>(lastRows * 8U);

    __ubuf__ float *ubX[3]  = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U), UbPtr<float>(0x08000U)};
    __ubuf__ float *re      = UbPtr<float>(0x0C000U);  // 8KB, MB0, %512==0
    __ubuf__ float *im      = UbPtr<float>(0x0E000U);  // 8KB, MB0, %512==0
    __ubuf__ float *ubMerge = UbPtr<float>(0x10000U);  // 16KB, MB1 (reuses dead {a,b} -> 0 MB2 contention!)
    __ubuf__ float *a       = UbPtr<float>(0x10000U);  // 8KB, MB1, %512==0
    __ubuf__ float *b       = UbPtr<float>(0x12000U);  // 8KB, MB1, %512==0
    __ubuf__ float *u       = UbPtr<float>(0x14100U);  // 8KB, MB1, %512==256
    __ubuf__ float *tmp     = UbPtr<float>(0x16100U);  // 8KB, MB1, %512==256
    __ubuf__ float *ubSplit = UbPtr<float>(0x18000U);  // 16KB, MB1
    __ubuf__ float *one8    = UbPtr<float>(0x1C200U);  // 256B, MB1
    __ubuf__ float *ubO[2]  = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};
    __ubuf__ float *v       = UbPtr<float>(0x2C100U);  // 8KB, MB2, %512==256

    uint64_t baseOff = static_cast<uint64_t>(rStart) * 1024ULL;
    __gm__ float *gmA = reinterpret_cast<__gm__ float *>(dividend) + baseOff;
    __gm__ float *gmO = reinterpret_cast<__gm__ float *>(out) + baseOff;

    copy_gm_to_ubuf(ubSplit, reinterpret_cast<__gm__ float *>(divisor), 0, 1U, 128U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    copy_gm_to_ubuf(ubX[0], gmA + 0ULL,    0, 1U, 512U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(ubX[1], gmA + 4096ULL, 0, 1U, 512U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(ubX[2], gmA + 8192ULL, 0, 1U, 512U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    Preload1StepVA(u, v, ubSplit, ubMerge, re, im);
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(one8, 1.0f, 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    pipe_barrier(PIPE_V);

    scatter_vnchwconv_b32(VA0, VA2, 8U, 8U, 16U);
    pipe_barrier(PIPE_V);
    vmul(tmp, u, u, 8U, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(tmp, v, v, 8U, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(a, one8, tmp, 8U, 1, 0, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    vmul(u, u, a, 8U, 1, 1, 1, 8, 8, 8);
    vmul(v, v, a, 8U, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    copy_ubuf_to_ubuf(u + 512U, u, 0, 1U, 64U, 0U, 0U);
    copy_ubuf_to_ubuf(v + 512U, v, 0, 1U, 64U, 0U, 0U);
    pipe_barrier(PIPE_V);
    copy_ubuf_to_ubuf(u + 1024U, u, 0, 1U, 128U, 0U, 0U);
    copy_ubuf_to_ubuf(v + 1024U, v, 0, 1U, 128U, 0U, 0U);
    pipe_barrier(PIPE_V);

    Preload1StepVA(a, b, ubSplit, ubMerge, re, im);
    set_vector_mask(0ULL, ~0ULL);

    uint32_t sx = 0U;
    for (uint32_t t = 0U; t < 7U; ++t) {
        event_t evX = static_cast<event_t>(sx);
        uint32_t so = t & 1U;
        event_t evO = static_cast<event_t>(so);
        uint16_t curBlks = (t == 6U) ? lastBlks : 512U;
        uint8_t  rep1    = (t == 6U) ? lastRep1 : 32U;

        wait_flag(PIPE_MTE2, PIPE_V, evX);
        copy_ubuf_to_ubuf(ubSplit, ubX[sx], 0, 1U, curBlks, 0U, 0U);
        if (t < 4U) {
            set_flag(PIPE_V, PIPE_MTE2, evX);
        }
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA0, VA2, rep1, 8U, 16U);
        pipe_barrier(PIPE_V);

        vmul(re,  a, u, rep1, 1, 1, 1, 8, 8, 8);
        vmul(im,  b, u, rep1, 1, 1, 1, 8, 8, 8);
        vmul(tmp, a, v, rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmla(re, b,  v,   rep1, 1, 1, 1, 8, 8, 8);
        vsub(im, im, tmp, rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        scatter_vnchwconv_b32(VA4, VA6, rep1, 16U, 8U);
        pipe_barrier(PIPE_V);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, evO);
        }
        copy_ubuf_to_ubuf(ubO[so], ubMerge, 0, 1U, curBlks, 0U, 0U);

        set_flag(PIPE_V, PIPE_MTE3, evO);
        wait_flag(PIPE_V, PIPE_MTE3, evO);
        copy_ubuf_to_gm(gmO + static_cast<uint64_t>(t) * 4096ULL, ubO[so], 0, 1U, curBlks, 0U, 0U);
        if (t < 5U) {
            set_flag(PIPE_MTE3, PIPE_V, evO);
        }
        if (t < 4U) {
            wait_flag(PIPE_V, PIPE_MTE2, evX);
            uint16_t nextBlks = (t == 3U) ? lastBlks : 512U;
            copy_gm_to_ubuf(ubX[sx], gmA + static_cast<uint64_t>(t + 3U) * 4096ULL, 0, 1U, nextBlks, 0U, 0U);
            set_flag(PIPE_MTE2, PIPE_V, evX);
        }
        if (++sx == 3U) {
            sx = 0U;
        }
    }
}

// ============================================================================
// CASE_KEY 91: complex64 [1,1024] / [1024,1] -> [1024,1024] (MIX_AIV_1_0, 20c)
// 4-buffer 32KB (4-row) pipeline across MB1 + MB2 -> MTE3 starts 2x earlier!
// ============================================================================
__aicore__ __attribute__((aligned(512))) inline void RunH16_c64_1x1024_1024x1(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out) {
    uint32_t coreIdx = AscendC::GetBlockIdx();
    if (coreIdx >= 20U) {
        return;
    }
    uint32_t rowBase    = coreIdx * 51U + (coreIdx < 4U ? coreIdx : 4U);
    uint32_t rCnt       = (coreIdx < 4U) ? 52U : 51U;
    uint32_t rowAligned = (coreIdx == 19U) ? 968U : (rowBase & ~3U);
    uint32_t rem        = rowBase - rowAligned;

    __ubuf__ float *ubH0 = UbPtr<float>(0x00100U);  // 8KB, MB0, %512==256
    __ubuf__ float *ubH1 = UbPtr<float>(0x04100U);  // 8KB, MB0, %512==256
    __ubuf__ float *uCol = UbPtr<float>(0x08400U);  // 256B, MB0
    __ubuf__ float *vCol = UbPtr<float>(0x08800U);  // 256B, MB0

    copy_gm_to_ubuf(UbPtr<float>(0x08000U), reinterpret_cast<__gm__ float *>(divisor) + rowAligned * 2U, 0, 1U, 14U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    copy_gm_to_ubuf(ubH0, reinterpret_cast<__gm__ float *>(dividend), 0, 1U, 256U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

    Preload1StepVA(UbPtr<float>(0x10000U), UbPtr<float>(0x12000U), ubH0, ubH1, UbPtr<float>(0x12000U), UbPtr<float>(0x14000U));
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(UbPtr<float>(0x09400U), 1.0f, 1U, 1U, 1U, 8U, 0U);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    pipe_barrier(PIPE_V);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(uCol), UbPtr<uint32_t>(0x08000U), UbPtr<uint32_t>(0x09800U), 2U, 1U, 1U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(vCol), UbPtr<uint32_t>(0x08000U), UbPtr<uint32_t>(0x09800U), 2U, 1U, 2U, 8U, 0U);
    pipe_barrier(PIPE_V);
    vmul(UbPtr<float>(0x09100U), uCol, uCol, 1U, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(UbPtr<float>(0x09100U), vCol, vCol, 1U, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(UbPtr<float>(0x08C00U), UbPtr<float>(0x09400U), UbPtr<float>(0x09100U), 1U, 1, 0, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    vmul(uCol, uCol, UbPtr<float>(0x08C00U), 1U, 1, 1, 1, 8, 8, 8);
    vmul(vCol, vCol, UbPtr<float>(0x08C00U), 1U, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vbrcb(UbPtr<uint32_t>(0x0A000U), reinterpret_cast<__ubuf__ uint32_t *>(uCol), 1, 8, 8U);
    vbrcb(UbPtr<uint32_t>(0x0B000U), reinterpret_cast<__ubuf__ uint32_t *>(vCol), 1, 8, 8U);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    pipe_barrier(PIPE_V);
    scatter_vnchwconv_b32(VA0, VA2, 16U, 8U, 16U);
    pipe_barrier(PIPE_V);
    vmuls(UbPtr<float>(0x14000U), UbPtr<float>(0x10000U), -1.0f, 16U, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    scatter_vnchwconv_b32(VA4, VA6, 16U, 16U, 8U);
    pipe_barrier(PIPE_V);

    __gm__ float *gmO = reinterpret_cast<__gm__ float *>(out) + static_cast<uint64_t>(rowBase) * 2048ULL;
    __ubuf__ float *uBB = UbPtr<float>(0x0A000U) + rem * 8U;
    __ubuf__ float *vBB = UbPtr<float>(0x0B000U) + rem * 8U;

    // 7 tiles (6 x 8-row 64KB + 1 x 4/3-row tail) across ubC0=0x10000 (MB1) & ubC1=0x20000 (MB2) — ZERO scalar UB reads!
    for (uint32_t t = 0U; t < 7U; ++t) {
        uint32_t s = t & 1U;
        event_t ev = static_cast<event_t>(s);
        __ubuf__ float *dstBuf = UbPtr<float>(0x10000U + (s << 16U));
        uint32_t r0 = t * 8U;
        uint32_t curR = (t < 6U) ? 8U : (rCnt - 48U);

        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, ev);
        }
        for (uint32_t r = 0U; r < curR; ++r) {
            vmul(dstBuf + r * 2048U, ubH0, uBB + (r0 + r) * 8U, 32U, 1, 1, 0, 8, 8, 0);
        }
        pipe_barrier(PIPE_V);
        for (uint32_t r = 0U; r < curR; ++r) {
            vmla(dstBuf + r * 2048U, ubH1, vBB + (r0 + r) * 8U, 32U, 1, 1, 0, 8, 8, 0);
        }
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(gmO + static_cast<uint64_t>(r0) * 2048ULL, dstBuf,
                        0, 1U, static_cast<uint16_t>(curR * 256U), 0U, 0U);
        if (t < 5U) {
            set_flag(PIPE_MTE3, PIPE_V, ev);
        }
    }
}

// ============================================================================
// CASE_KEY 92: complex64 [2048,2048] / [1,2048] -> [2048,2048] (MIX_AIV_1_0, 20c)
// L2 READ ENABLED (32MB + 32MB = 64MB <= 96MB L2!) + MB1 ubMerge (0 MB2 conflict!)
// ============================================================================
__aicore__ __attribute__((aligned(512))) inline void RunH17_c64_2048x2048(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out) {
    uint32_t coreIdx = AscendC::GetBlockIdx();
    if (coreIdx >= 20U) {
        return;
    }
    uint32_t rStart = coreIdx * 102U + (coreIdx < 8U ? coreIdx : 8U);
    uint32_t rCnt   = (coreIdx < 8U) ? 103U : 102U;

    __ubuf__ float *ubX[3]  = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U), UbPtr<float>(0x08000U)};
    __ubuf__ float *re      = UbPtr<float>(0x0C000U);  // 8KB, MB0, %512==0
    __ubuf__ float *im      = UbPtr<float>(0x0E000U);  // 8KB, MB0, %512==0
    __ubuf__ float *ubMerge = UbPtr<float>(0x10000U);  // 16KB, MB1 (reuses dead {a,b} -> 0 MB2 conflict!)
    __ubuf__ float *a       = UbPtr<float>(0x10000U);  // 8KB, MB1, %512==0
    __ubuf__ float *b       = UbPtr<float>(0x12000U);  // 8KB, MB1, %512==0
    __ubuf__ float *u       = UbPtr<float>(0x14100U);  // 8KB, MB1, %512==256
    __ubuf__ float *tmp     = UbPtr<float>(0x16100U);  // 8KB, MB1, %512==256
    __ubuf__ float *ubSplit = UbPtr<float>(0x18000U);  // 16KB, MB1
    __ubuf__ float *one8    = UbPtr<float>(0x1C200U);  // 256B, MB1
    __ubuf__ float *ubO[2]  = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};
    __ubuf__ float *v       = UbPtr<float>(0x2C100U);  // 8KB, MB2, %512==256

    uint64_t baseOff = static_cast<uint64_t>(rStart) * 4096ULL;
    __gm__ float *gmA = reinterpret_cast<__gm__ float *>(dividend) + baseOff;
    __gm__ float *gmO = reinterpret_cast<__gm__ float *>(out) + baseOff;

    copy_gm_to_ubuf(ubSplit, reinterpret_cast<__gm__ float *>(divisor), 0, 1U, 512U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    copy_gm_to_ubuf(ubX[0], gmA + 0ULL,    0, 1U, 512U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(ubX[1], gmA + 4096ULL, 0, 1U, 512U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(ubX[2], gmA + 8192ULL, 0, 1U, 512U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    Preload1StepVA(u, v, ubSplit, ubMerge, re, im);
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(one8, 1.0f, 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    pipe_barrier(PIPE_V);

    scatter_vnchwconv_b32(VA0, VA2, 32U, 8U, 16U);
    pipe_barrier(PIPE_V);
    vmul(tmp, u, u, 32U, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(tmp, v, v, 32U, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(a, one8, tmp, 32U, 1, 0, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    vmul(u, u, a, 32U, 1, 1, 1, 8, 8, 8);
    vmul(v, v, a, 32U, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    Preload1StepVA(a, b, ubSplit, ubMerge, re, im);
    set_vector_mask(0ULL, ~0ULL);

    uint32_t sx = 0U;
    for (uint32_t t = 0U; t < rCnt; ++t) {
        event_t evX = static_cast<event_t>(sx);
        uint32_t so = t & 1U;
        event_t evO = static_cast<event_t>(so);

        wait_flag(PIPE_MTE2, PIPE_V, evX);
        copy_ubuf_to_ubuf(ubSplit, ubX[sx], 0, 1U, 512U, 0U, 0U);
        if (t + 3U < rCnt) {
            set_flag(PIPE_V, PIPE_MTE2, evX);
        }
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA0, VA2, 32U, 8U, 16U);
        pipe_barrier(PIPE_V);

        vmul(re,  a, u, 32U, 1, 1, 1, 8, 8, 8);
        vmul(im,  b, u, 32U, 1, 1, 1, 8, 8, 8);
        vmul(tmp, a, v, 32U, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmla(re, b,  v,   32U, 1, 1, 1, 8, 8, 8);
        vsub(im, im, tmp, 32U, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        scatter_vnchwconv_b32(VA4, VA6, 32U, 16U, 8U);
        pipe_barrier(PIPE_V);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, evO);
        }
        copy_ubuf_to_ubuf(ubO[so], ubMerge, 0, 1U, 512U, 0U, 0U);

        set_flag(PIPE_V, PIPE_MTE3, evO);
        wait_flag(PIPE_V, PIPE_MTE3, evO);
        copy_ubuf_to_gm(gmO + static_cast<uint64_t>(t) * 4096ULL, ubO[so], 0, 1U, 512U, 0U, 0U);
        if (t + 2U < rCnt) {
            set_flag(PIPE_MTE3, PIPE_V, evO);
        }
        if (t + 3U < rCnt) {
            wait_flag(PIPE_V, PIPE_MTE2, evX);
            copy_gm_to_ubuf(ubX[sx], gmA + static_cast<uint64_t>(t + 3U) * 4096ULL, 0, 1U, 512U, 0U, 0U);
            set_flag(PIPE_MTE2, PIPE_V, evX);
        }
        if (++sx == 3U) {
            sx = 0U;
        }
    }
}

// ============================================================================
// CASE_KEY 93: complex64 [1,4096] / [4096,4096] -> [4096,4096] (AIV_ONLY, 40c)
// ============================================================================
__aicore__ __attribute__((aligned(512))) inline void RunH18_c64_4096x4096(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out) {
    uint32_t coreIdx = AscendC::GetBlockIdx();
    if (coreIdx >= 40U) {
        return;
    }
    uint32_t rStart     = coreIdx * 102U + (coreIdx < 16U ? coreIdx : 16U);
    uint32_t totalTiles = (coreIdx < 16U) ? 206U : 204U;

    __ubuf__ float *ubY[3]  = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U), UbPtr<float>(0x08000U)};
    __ubuf__ float *re      = UbPtr<float>(0x0C000U);  // 8KB, MB0, %512==0
    __ubuf__ float *im      = UbPtr<float>(0x0E000U);  // 8KB, MB0, %512==0
    __ubuf__ float *ubMerge = UbPtr<float>(0x10000U);  // 16KB, MB1 (reuses c,d after Step 4!)
    __ubuf__ float *c       = UbPtr<float>(0x10100U);  // 8KB, MB1, %512==256
    __ubuf__ float *d       = UbPtr<float>(0x12100U);  // 8KB, MB1, %512==256
    __ubuf__ float *tmp     = UbPtr<float>(0x14100U);  // 8KB, MB1, %512==256
    __ubuf__ float *den     = UbPtr<float>(0x16100U);  // 8KB, MB1, %512==256
    __ubuf__ float *ubSplit = UbPtr<float>(0x18200U);  // 16KB, MB1
    __ubuf__ float *one8    = UbPtr<float>(0x1C300U);  // 256B, MB1
    __ubuf__ float *ubO[2]  = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};
    __ubuf__ float *aBase   = UbPtr<float>(0x28000U);  // 16KB (2x8KB), MB2, %512==0
    __ubuf__ float *bBase   = UbPtr<float>(0x2C000U);  // 16KB (2x8KB), MB2, %512==0

    uint64_t baseOff = static_cast<uint64_t>(rStart) * 8192ULL;
    __gm__ float *gmA = reinterpret_cast<__gm__ float *>(dividend);
    __gm__ float *gmB = L2CacheAlter<float, CacheRwMode::READ>(reinterpret_cast<__gm__ float *>(divisor), CacheMode::CACHE_MODE_DISABLE) + baseOff;
    __gm__ float *gmO = reinterpret_cast<__gm__ float *>(out) + baseOff;

    copy_gm_to_ubuf(ubY[0], gmA,           0, 1U, 512U, 0U, 0U);
    copy_gm_to_ubuf(ubY[1], gmA + 4096ULL, 0, 1U, 512U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    set_vector_mask(0ULL, ~0ULL);
    vector_dup(one8, 1.0f, 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    pipe_barrier(PIPE_V);

    Preload1StepVA(aBase, bBase, ubY[0], ubMerge, re, im);
    set_vector_mask(0ULL, ~0ULL);
    scatter_vnchwconv_b32(VA0, VA2, 32U, 8U, 16U);
    pipe_barrier(PIPE_V);
    Preload1StepVA(aBase + 2048U, bBase + 2048U, ubY[1], ubMerge, re, im);
    set_vector_mask(0ULL, ~0ULL);
    scatter_vnchwconv_b32(VA0, VA2, 32U, 8U, 16U);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);

    copy_gm_to_ubuf(ubY[0], gmB + 0ULL,    0, 1U, 512U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(ubY[1], gmB + 4096ULL, 0, 1U, 512U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(ubY[2], gmB + 8192ULL, 0, 1U, 512U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    Preload1StepVA(c, d, ubSplit, ubMerge, re, im);
    set_vector_mask(0ULL, ~0ULL);

    uint32_t sy = 0U;
    for (uint32_t t = 0U; t < totalTiles; ++t) {
        event_t evY = static_cast<event_t>(sy);
        uint32_t h  = t & 1U;
        event_t evO = static_cast<event_t>(h);
        __ubuf__ float *ah = aBase + (h << 11U);
        __ubuf__ float *bh = bBase + (h << 11U);

        wait_flag(PIPE_MTE2, PIPE_V, evY);
        copy_ubuf_to_ubuf(ubSplit, ubY[sy], 0, 1U, 512U, 0U, 0U);
        if (t + 3U < totalTiles) {
            set_flag(PIPE_V, PIPE_MTE2, evY);
        }
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA0, VA2, 32U, 8U, 16U);
        pipe_barrier(PIPE_V);

        vmul(tmp, c,  c, 32U, 1, 1, 1, 8, 8, 8);
        vmul(re,  ah, c, 32U, 1, 1, 1, 8, 8, 8);
        vmul(im,  bh, c, 32U, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmla(tmp, d,  d, 32U, 1, 1, 1, 8, 8, 8);
        vmla(re,  bh, d, 32U, 1, 1, 1, 8, 8, 8);
        vmul(c,   ah, d, 32U, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vsub(im,  im, c, 32U, 1, 1, 1, 8, 8, 8);
        vdiv(den, one8, tmp, 32U, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);

        vmul(re, re, den, 32U, 1, 1, 1, 8, 8, 8);
        vmul(im, im, den, 32U, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        scatter_vnchwconv_b32(VA4, VA6, 32U, 16U, 8U);
        pipe_barrier(PIPE_V);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, evO);
        }
        copy_ubuf_to_ubuf(ubO[h], ubMerge, 0, 1U, 512U, 0U, 0U);

        set_flag(PIPE_V, PIPE_MTE3, evO);
        wait_flag(PIPE_V, PIPE_MTE3, evO);
        copy_ubuf_to_gm(gmO + static_cast<uint64_t>(t) * 4096ULL, ubO[h], 0, 1U, 512U, 0U, 0U);
        if (t + 2U < totalTiles) {
            set_flag(PIPE_MTE3, PIPE_V, evO);
        }
        if (t + 3U < totalTiles) {
            wait_flag(PIPE_V, PIPE_MTE2, evY);
            copy_gm_to_ubuf(ubY[sy], gmB + static_cast<uint64_t>(t + 3U) * 4096ULL, 0, 1U, 512U, 0U, 0U);
            set_flag(PIPE_MTE2, PIPE_V, evY);
        }
        if (++sy == 3U) {
            sy = 0U;
        }
    }
}

}  // namespace ComplexDivStaticHid
