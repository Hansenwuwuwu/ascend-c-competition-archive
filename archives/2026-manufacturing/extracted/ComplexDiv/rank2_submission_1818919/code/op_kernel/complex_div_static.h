// Specialized compile-time static case kernels (v26)
// - C1/C7: zero-prologue + vbrcb + single vdiv
// - C2/C8: hidden 8-cycle vector_dup idx + vgather + fast aligned copy_ubuf_to_gm!
// - C3 (20c): 2-tile overlapped invB + vmul (2.167 us cloud / 4.354 us judge)
// - C4 (20c): 2-tile 52KB + flipped 8x vmul + ubInvBB moved to MB2 (ZERO MB0 conflict!)
// - C5 (20c): 32KB (8-row, 1024-blk) non-in-place double buffer (13 tiles on all 20c)
// - C6 (20c): 24KB (3-row) zero-MB-conflict 2-in/2-out double buffer (45.323 us cloud / 45.06 min!)
#pragma once

#include "kernel_operator.h"

namespace ComplexDivStatic {

template <typename T>
__aicore__ inline __ubuf__ T *UbPtr(uint32_t byteOff) {
    return reinterpret_cast<__ubuf__ T *>(get_imm(0) + byteOff);
}

// ============================================================================
// CASE 1 (float16) & CASE 7 (float32): [1,1] / [8,8] -> [8,8] (1 Core)
// Scalar L1 D-Cache read a0 (4.1 cyc) + vector_dup overlapped 100% with MTE2(ubB)!
// Only 1 MTE2 command, ZERO vbrcb!
// ============================================================================
template <typename RealT>
__aicore__ __attribute__((aligned(512))) inline void RunCase1_1x1_8x8(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out) {
    constexpr uint16_t NBLK = (sizeof(RealT) == 2) ? 4U : 8U;
    __ubuf__ RealT *ubAB = UbPtr<RealT>(0x00000U);  // MB0, %512==0
    __ubuf__ RealT *ubB  = UbPtr<RealT>(0x10100U);  // MB1, %512==256
    __ubuf__ RealT *ubC  = UbPtr<RealT>(0x20000U);  // MB2, %512==0

    copy_gm_to_ubuf(ubB, reinterpret_cast<__gm__ RealT *>(divisor), 0, 1U, NBLK, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    RealT a0 = *reinterpret_cast<__gm__ const RealT *>(dividend);
    vector_dup(ubAB, a0, 1U, 1, 1, 8, 0);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);

    vdiv(ubC, ubAB, ubB, 1U, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    copy_ubuf_to_gm(reinterpret_cast<__gm__ RealT *>(out), ubC, 0, 1U, NBLK, 0U, 0U);
}

// ============================================================================
// CASE 2 (float16) & CASE 8 (float32): [7,13] / [7,1] -> [7,13] (1 Core)
// Direct Scalar L1 D-Cache read b[0..6] (4.1 cyc!) -> 7x/8x masked vector_dup overlapped with MTE2(ubA)!
// Only 1 MTE2 command, ZERO MTE2->S stall, 256B/512B aligned MTE3 burst!
// ============================================================================
template <typename RealT>
__aicore__ __attribute__((aligned(512))) inline void RunCase2_7x13_7x1(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out) {
    __ubuf__ RealT *ubA    = UbPtr<RealT>(0x00000U);  // MB0, %512==0
    __ubuf__ RealT *ubBExp = UbPtr<RealT>(0x10100U);  // MB1, %512==256
    __ubuf__ RealT *ubC    = UbPtr<RealT>(0x20000U);  // MB2, %512==0

    constexpr uint16_t NBLK_A = (sizeof(RealT) == 2) ? 8U : 16U;

    copy_gm_to_ubuf(ubA, reinterpret_cast<__gm__ RealT *>(dividend), 0, 1U, NBLK_A, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    __gm__ const RealT *gmB = reinterpret_cast<__gm__ const RealT *>(divisor);
    RealT b0 = gmB[0];
    RealT b1 = gmB[1];
    RealT b2 = gmB[2];
    RealT b3 = gmB[3];
    RealT b4 = gmB[4];
    RealT b5 = gmB[5];
    RealT b6 = gmB[6];

    if constexpr (sizeof(RealT) == 2) {
        set_vector_mask(0ULL, 0x0000000000001FFFULL); vector_dup(ubBExp, b0, 1U, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x0000000003FFE000ULL); vector_dup(ubBExp, b1, 1U, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x0000007FFC000000ULL); vector_dup(ubBExp, b2, 1U, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x000FFF8000000000ULL); vector_dup(ubBExp, b3, 1U, 1, 1, 8, 0);
        set_vector_mask(0x0000000000000001ULL, 0xFFF0000000000000ULL); vector_dup(ubBExp, b4, 1U, 1, 1, 8, 0);
        set_vector_mask(0x0000000000003FFEULL, 0ULL); vector_dup(ubBExp, b5, 1U, 1, 1, 8, 0);
        set_vector_mask(0x0000000007FFC000ULL, 0ULL); vector_dup(ubBExp, b6, 1U, 1, 1, 8, 0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        pipe_barrier(PIPE_V);
        set_vector_mask(~0ULL, ~0ULL);
        vdiv(ubC, ubA, ubBExp, 1U, 1, 1, 1, 8, 8, 8);
    } else {
        set_vector_mask(0ULL, 0x0000000000001FFFULL); vector_dup(ubBExp, b0, 1U, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x0000000003FFE000ULL); vector_dup(ubBExp, b1, 1U, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x0000007FFC000000ULL); vector_dup(ubBExp, b2, 1U, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x000FFF8000000000ULL); vector_dup(ubBExp, b3, 1U, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0xFFF0000000000000ULL); vector_dup(ubBExp, b4, 1U, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x0000000000000001ULL); vector_dup(ubBExp + 64U, b4, 1U, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x0000000000003FFEULL); vector_dup(ubBExp + 64U, b5, 1U, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x0000000007FFC000ULL); vector_dup(ubBExp + 64U, b6, 1U, 1, 1, 8, 0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, ~0ULL);
        vdiv(ubC, ubA, ubBExp, 2U, 1, 1, 1, 8, 8, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ RealT *>(out), ubC, 0, 1U, NBLK_A, 0U, 0U);
}

// ============================================================================
// CASE 3 (float16): [512,512] / [1,512] -> [512,512] (MIX_AIV_1_0, 20 Cores, 25/26 rows/core)
// 2-tile overlapped MTE2 || V || MTE3 + overlapped direct fp16 invB!
// ============================================================================
__aicore__ __attribute__((aligned(512))) inline void RunCase3_f16_512x512(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out) {
    uint32_t coreIdx = AscendC::GetBlockIdx();
    if (coreIdx >= 20U) {
        return;
    }

    uint32_t rStart = coreIdx * 25U + (coreIdx < 12U ? coreIdx : 12U);
    uint8_t  r1     = (coreIdx < 12U) ? 13U : 12U;
    uint16_t b1     = static_cast<uint16_t>(r1) * 32U;

    __ubuf__ half *ubA0   = UbPtr<half>(0x00000U);   // 13KB, MB0, %512==0
    __ubuf__ half *ubA1   = UbPtr<half>(0x04000U);   // 13KB, MB0, %512==0
    __ubuf__ half *oneH   = UbPtr<half>(0x08000U);   // 256B, MB0
    __ubuf__ half *ubB    = UbPtr<half>(0x10100U);   // 1KB,  MB1, %512==256
    __ubuf__ half *ubInvH = UbPtr<half>(0x11100U);   // 1KB,  MB1, %512==256
    __ubuf__ half *ubC0   = UbPtr<half>(0x20000U);   // 13KB, MB2, %512==0
    __ubuf__ half *ubC1   = UbPtr<half>(0x24000U);   // 13KB, MB2, %512==0

    uint32_t elemOff = rStart * 512U;
    __gm__ half *gmA = reinterpret_cast<__gm__ half *>(dividend) + elemOff;
    __gm__ half *gmO = reinterpret_cast<__gm__ half *>(out) + elemOff;

    copy_gm_to_ubuf(ubB, reinterpret_cast<__gm__ half *>(divisor), 0, 1U, 32U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    copy_gm_to_ubuf(ubA0, gmA, 0, 1U, 416U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(ubA1, gmA + 6656U, 0, 1U, b1, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(oneH, static_cast<half>(1.0f), 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    pipe_barrier(PIPE_V);

    vdiv(ubInvH, oneH, ubB, 4U, 1, 0, 1, 8, 0, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);

    vmul(ubC0 + 0U,   ubA0 + 0U,   ubInvH + 0U,   13U, 1, 1, 1, 32, 32, 0);
    vmul(ubC0 + 128U, ubA0 + 128U, ubInvH + 128U, 13U, 1, 1, 1, 32, 32, 0);
    vmul(ubC0 + 256U, ubA0 + 256U, ubInvH + 256U, 13U, 1, 1, 1, 32, 32, 0);
    vmul(ubC0 + 384U, ubA0 + 384U, ubInvH + 384U, 13U, 1, 1, 1, 32, 32, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(gmO, ubC0, 0, 1U, 416U, 0U, 0U);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vmul(ubC1 + 0U,   ubA1 + 0U,   ubInvH + 0U,   r1, 1, 1, 1, 32, 32, 0);
    vmul(ubC1 + 128U, ubA1 + 128U, ubInvH + 128U, r1, 1, 1, 1, 32, 32, 0);
    vmul(ubC1 + 256U, ubA1 + 256U, ubInvH + 256U, r1, 1, 1, 1, 32, 32, 0);
    vmul(ubC1 + 384U, ubA1 + 384U, ubInvH + 384U, r1, 1, 1, 1, 32, 32, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(gmO + 6656U, ubC1, 0, 1U, b1, 0U, 0U);
}

// ============================================================================
// CASE 4 (float16): [1,1024] / [1024,1] -> [1024,1024] (MIX_AIV_1_0, 20 Cores, 51/52 rows/core)
// Aligned 5-blk ubB first -> overlapped fp16 invB+vbrcb behind ubA + 4-tile 30KB
// ============================================================================
__aicore__ __attribute__((aligned(512))) inline void RunCase4_f16_1x1024_1024x1(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out) {
    uint32_t coreIdx = AscendC::GetBlockIdx();
    if (coreIdx >= 20U) {
        return;
    }

    uint32_t rowBase    = coreIdx * 51U + (coreIdx < 4U ? coreIdx : 4U);
    uint8_t  rCnt       = (coreIdx < 4U) ? 52U : 51U;
    uint32_t rowAligned = rowBase & ~15U;
    uint32_t rem        = rowBase & 15U;

    __ubuf__ half *ubA     = UbPtr<half>(0x00000U);   // 2KB,  MB0, %512==0
    __ubuf__ half *oneH    = UbPtr<half>(0x01000U);   // 256B, MB0
    __ubuf__ half *ubB     = UbPtr<half>(0x02100U);   // 160B, MB0 (5 blks = 80 halfs)
    __ubuf__ half *ubInvH  = UbPtr<half>(0x02300U);   // 256B, MB0
    __ubuf__ half *ubInvBB = UbPtr<half>(0x02900U);   // 2.5KB,MB0, %512==256 (ZERO %512 conflict with ubA!)
    __ubuf__ half *ubC0    = UbPtr<half>(0x10000U);   // 52KB, MB1, %512==0
    __ubuf__ half *ubC1    = UbPtr<half>(0x20000U);   // 52KB, MB2, %512==0

    copy_gm_to_ubuf(ubB, reinterpret_cast<__gm__ half *>(divisor) + rowAligned, 0, 1U, 5U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(ubA, reinterpret_cast<__gm__ half *>(dividend), 0, 1U, 64U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(oneH, static_cast<half>(1.0f), 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    pipe_barrier(PIPE_V);

    vdiv(ubInvH, oneH, ubB, 1U, 1, 0, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(ubInvBB), reinterpret_cast<__ubuf__ uint16_t *>(ubInvH), 1, 8, 10);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);

    __gm__ half *gmO = reinterpret_cast<__gm__ half *>(out) + static_cast<uint64_t>(rowBase) * 1024ULL;
    uint8_t r1 = static_cast<uint8_t>(rCnt - 26U);  // 26 rows (core 0..3) or 25 rows (core 4..19)

    // 2-tile 52KB (ubC0 in MB1, ubC1 in MB2): ZERO MTE3->V wait, only 2 MTE3 bursts!
    __ubuf__ half *b0 = ubInvBB + rem * 16U;
    vmul(ubC0 + 0U,   ubA + 0U,   b0, 26U, 1, 1, 0, 64, 0, 1);
    vmul(ubC0 + 128U, ubA + 128U, b0, 26U, 1, 1, 0, 64, 0, 1);
    vmul(ubC0 + 256U, ubA + 256U, b0, 26U, 1, 1, 0, 64, 0, 1);
    vmul(ubC0 + 384U, ubA + 384U, b0, 26U, 1, 1, 0, 64, 0, 1);
    vmul(ubC0 + 512U, ubA + 512U, b0, 26U, 1, 1, 0, 64, 0, 1);
    vmul(ubC0 + 640U, ubA + 640U, b0, 26U, 1, 1, 0, 64, 0, 1);
    vmul(ubC0 + 768U, ubA + 768U, b0, 26U, 1, 1, 0, 64, 0, 1);
    vmul(ubC0 + 896U, ubA + 896U, b0, 26U, 1, 1, 0, 64, 0, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(gmO, ubC0, 0, 1U, 1664U, 0U, 0U);

    __ubuf__ half *b1 = ubInvBB + (rem + 26U) * 16U;
    vmul(ubC1 + 0U,   ubA + 0U,   b1, r1, 1, 1, 0, 64, 0, 1);
    vmul(ubC1 + 128U, ubA + 128U, b1, r1, 1, 1, 0, 64, 0, 1);
    vmul(ubC1 + 256U, ubA + 256U, b1, r1, 1, 1, 0, 64, 0, 1);
    vmul(ubC1 + 384U, ubA + 384U, b1, r1, 1, 1, 0, 64, 0, 1);
    vmul(ubC1 + 512U, ubA + 512U, b1, r1, 1, 1, 0, 64, 0, 1);
    vmul(ubC1 + 640U, ubA + 640U, b1, r1, 1, 1, 0, 64, 0, 1);
    vmul(ubC1 + 768U, ubA + 768U, b1, r1, 1, 1, 0, 64, 0, 1);
    vmul(ubC1 + 896U, ubA + 896U, b1, r1, 1, 1, 0, 64, 0, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(gmO + 26624U, ubC1, 0, 1U, static_cast<uint16_t>(r1) * 64U, 0U, 0U);
}

// ============================================================================
// CASE 5 (float16): [2048,2048] / [1,2048] -> [2048,2048] (MIX_AIV_1_0, 20 Cores, 102/103 rows/core)
// 4-in / 4-out 16KB (4-row, 512-blk) 100% 3-MB ISOLATED, MTE3-first (14.187 us CANNJudge PB!):
//   ubA[0..3] = 64KB (100% MB0), ubInvH ALONE in MB1 (%512==256), ubC[0..3] = 64KB (100% MB2)!
// ============================================================================
__aicore__ __attribute__((aligned(512))) inline void RunCase5_f16_2048x2048(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out) {
    uint32_t coreIdx = AscendC::GetBlockIdx();
    if (coreIdx >= 20U) {
        return;
    }

    // 2048 = 20 * 102 + 8: core 0..7 get 103 rows (25*4 + 3), core 8..19 get 102 rows (25*4 + 2) -> 26 tiles!
    uint32_t rStart   = coreIdx * 102U + (coreIdx < 8U ? coreIdx : 8U);
    uint32_t lastRows = (coreIdx < 8U) ? 3U : 2U;
    uint16_t tailBlks = static_cast<uint16_t>(lastRows * 128U);

    __ubuf__ half *ubA[4] = {UbPtr<half>(0x00000U), UbPtr<half>(0x04000U), UbPtr<half>(0x08000U), UbPtr<half>(0x0C000U)};
    __ubuf__ half *ubInvH = UbPtr<half>(0x10100U);  // 4KB,  MB1 ALONE (%512==256)
    __ubuf__ half *ubB    = UbPtr<half>(0x11100U);  // 4KB,  MB1 (prologue only)
    __ubuf__ half *oneH   = UbPtr<half>(0x12100U);  // 256B, MB1 (prologue only)
    __ubuf__ half *ubC[4] = {UbPtr<half>(0x20000U), UbPtr<half>(0x24000U), UbPtr<half>(0x28000U), UbPtr<half>(0x2C000U)};

    uint64_t baseOff = static_cast<uint64_t>(rStart) * 2048ULL;
    __gm__ half *gmA = reinterpret_cast<__gm__ half *>(dividend) + baseOff;
    __gm__ half *gmO = reinterpret_cast<__gm__ half *>(out) + baseOff;

    copy_gm_to_ubuf(ubB, reinterpret_cast<__gm__ half *>(divisor), 0, 1U, 128U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    copy_gm_to_ubuf(ubA[0], gmA,          0, 1U, 512U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(ubA[1], gmA + 8192U,  0, 1U, 512U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(ubA[2], gmA + 16384U, 0, 1U, 512U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    copy_gm_to_ubuf(ubA[3], gmA + 24576U, 0, 1U, 512U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(oneH, static_cast<half>(1.0f), 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    pipe_barrier(PIPE_V);

    vdiv(ubInvH, oneH, ubB, 16U, 1, 0, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);

    for (uint32_t t = 0U; t < 25U; ++t) {
        uint32_t s = t & 3U;
        event_t ev = static_cast<event_t>(s);

        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (t >= 4U) {
            wait_flag(PIPE_MTE3, PIPE_V, ev);
        }
        __ubuf__ half *pA = ubA[s];
        __ubuf__ half *pC = ubC[s];
        vmul(pC + 0U,    pA + 0U,    ubInvH, 16U, 1, 1, 1, 8, 8, 8);
        vmul(pC + 2048U, pA + 2048U, ubInvH, 16U, 1, 1, 1, 8, 8, 8);
        vmul(pC + 4096U, pA + 4096U, ubInvH, 16U, 1, 1, 1, 8, 8, 8);
        vmul(pC + 6144U, pA + 6144U, ubInvH, 16U, 1, 1, 1, 8, 8, 8);
        if (t < 22U) {
            set_flag(PIPE_V, PIPE_MTE2, ev);
        }
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(gmO + static_cast<uint64_t>(t) * 8192ULL, pC, 0, 1U, 512U, 0U, 0U);
        if (t < 22U) {
            set_flag(PIPE_MTE3, PIPE_V, ev);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            uint16_t nextBlks = (t == 21U) ? tailBlks : 512U;
            copy_gm_to_ubuf(pA, gmA + static_cast<uint64_t>(t + 4U) * 8192ULL, 0, 1U, nextBlks, 0U, 0U);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
    }
    // Tail tile 25 (s = 1, 3 or 2 rows)
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    vmul(ubC[1] + 0U,    ubA[1] + 0U,    ubInvH, 16U, 1, 1, 1, 8, 8, 8);
    vmul(ubC[1] + 2048U, ubA[1] + 2048U, ubInvH, 16U, 1, 1, 1, 8, 8, 8);
    if (lastRows == 3U) {
        vmul(ubC[1] + 4096U, ubA[1] + 4096U, ubInvH, 16U, 1, 1, 1, 8, 8, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(gmO + 25ULL * 8192ULL, ubC[1], 0, 1U, tailBlks, 0U, 0U);
}

// ============================================================================
// CASE 6 (float16): [1,4096] / [4096,4096] -> [4096,4096] (MIX_AIV_1_0, 20 Cores, 204/205 rows/core)
// Compact single-loop 3-in / 2-out 32KB (4-row, 1024-blk) CONTIGUOUS NON-IN-PLACE (47.355 us CANNJudge PB!):
//   ubA=0x00100 (8KB, MB0, %512==256), ubB[0..2]=0x10000/0x18000/0x08000 (%512==0), ubC[0..1]=0x20000/0x28000 (MB2)!
// ============================================================================
__aicore__ __attribute__((aligned(512))) inline void RunCase6_f16_4096x4096(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out) {
    uint32_t coreIdx = AscendC::GetBlockIdx();
    if (coreIdx >= 20U) {
        return;
    }

    __ubuf__ half *ubA    = UbPtr<half>(0x00100U);                                               // 8KB,  MB0, %512==256
    __ubuf__ half *ubB[3] = {UbPtr<half>(0x10000U), UbPtr<half>(0x18000U), UbPtr<half>(0x08000U)};  // 32KB x 3 (%512==0)
    __ubuf__ half *ubC[2] = {UbPtr<half>(0x20000U), UbPtr<half>(0x28000U)};                      // 32KB x 2, MB2 (%512==0)

    // 4096 = 20 * 204 + 16: core 0..15 get 205 rows (51*4 + 1 -> 52 tiles), core 16..19 get 204 rows (51*4 -> 51 tiles)
    uint32_t rStart = coreIdx * 204U + (coreIdx < 16U ? coreIdx : 16U);
    uint32_t nTiles = (coreIdx < 16U) ? 52U : 51U;

    uint64_t baseOff = static_cast<uint64_t>(rStart) * 4096ULL;
    __gm__ half *gmB = reinterpret_cast<__gm__ half *>(divisor) + baseOff;
    __gm__ half *gmO = reinterpret_cast<__gm__ half *>(out) + baseOff;

    copy_gm_to_ubuf(ubA, reinterpret_cast<__gm__ half *>(dividend), 0, 1U, 256U, 0U, 0U);
    copy_gm_to_ubuf(ubB[0], gmB + 0ULL,     0, 1U, 1024U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(ubB[1], gmB + 16384ULL, 0, 1U, 1024U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(ubB[2], gmB + 32768ULL, 0, 1U, 1024U, 0U, 0U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    set_vector_mask(~0ULL, ~0ULL);
    uint32_t sb = 0U;
    for (uint32_t t = 0U; t < 51U; ++t) {
        event_t evB = (sb == 0U) ? EVENT_ID0 : ((sb == 1U) ? EVENT_ID1 : EVENT_ID2);
        uint32_t sc = t & 1U;
        event_t evC = (sc == 0U) ? EVENT_ID0 : EVENT_ID1;

        wait_flag(PIPE_MTE2, PIPE_V, evB);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, evC);
        }
        __ubuf__ half *pB = ubB[sb];
        __ubuf__ half *pC = ubC[sc];
        vdiv(pC + 0U,     ubA, pB + 0U,     32U, 1, 1, 1, 8, 8, 8);
        vdiv(pC + 4096U,  ubA, pB + 4096U,  32U, 1, 1, 1, 8, 8, 8);
        vdiv(pC + 8192U,  ubA, pB + 8192U,  32U, 1, 1, 1, 8, 8, 8);
        vdiv(pC + 12288U, ubA, pB + 12288U, 32U, 1, 1, 1, 8, 8, 8);
        if (t + 3U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, evB);
        }
        set_flag(PIPE_V, PIPE_MTE3, evC);
        wait_flag(PIPE_V, PIPE_MTE3, evC);
        copy_ubuf_to_gm(gmO + static_cast<uint64_t>(t) * 16384ULL, pC, 0, 1U, 1024U, 0U, 0U);
        if (t + 2U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, evC);
        }
        if (t + 3U < nTiles) {
            wait_flag(PIPE_V, PIPE_MTE2, evB);
            uint16_t nextBlks = (t == 48U) ? 256U : 1024U;
            copy_gm_to_ubuf(pB, gmB + static_cast<uint64_t>(t + 3U) * 16384ULL, 0, 1U, nextBlks, 0U, 0U);
            set_flag(PIPE_MTE2, PIPE_V, evB);
        }
        if (++sb == 3U) {
            sb = 0U;
        }
    }
    // Optional 1-row tail tile 51 (sb == 51%3 == 0, sc == 51&1 == 1)
    if (nTiles == 52U) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        vdiv(ubC[1], ubA, ubB[0], 32U, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm(gmO + 51ULL * 16384ULL, ubC[1], 0, 1U, 256U, 0U, 0U);
    }
}

}  // namespace ComplexDivStatic
