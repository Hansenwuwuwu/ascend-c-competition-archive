// Generic large-stream GatherCoo kernels (100% AIV_ONLY, zero workspace, power-of-two aligned row regimes):
//   1) RunWideVmmVgather0BankGeneric (MODE 24/25): Branchless 0.50 cmd/row VecMinMaxPair + zero-bank-conflict
//      vbrcb+vgatherb(dstBlk=1) unpermute + HYBRID Direct-GM + 4-in/2-out ring + wakeup-cliff waterfill.
//   2) RunNarrowVmmVgatherGeneric (MODE 26/27): Branchless 0.50 cmd/row VecMinMaxPair + compact 2/4-call vgatherb
//      unpermute + HYBRID Direct-GM + 4-in/2-out 16KB ring + wakeup-cliff waterfill for 32B / 64B streams.
//   3) RunVmm0Bank256Compact (MODE 28): Branchless 0.50 cmd/row native copy_gm_to_ubuf(nBurst=2) +
//      Single-vbrcb 0-bank vgatherb(dstBlk=1) + 4-in/2-out 16KB ring + 16-way L2-slice coprime (src <= 2 MiB).
#pragma once

#include "kernel_operator.h"
#include "gather_coo_tiling.h"

namespace gather_large_stream {

template <uint32_t ROW_B, bool USE_NATIVE = false>
__aicore__ inline void EmitVmmFallback4(__ubuf__ uint8_t *dp, __gm__ uint8_t *srcBase,
                                        uint32_t a0, uint32_t d0, uint32_t a1, uint32_t d1,
                                        uint32_t a2, uint32_t d2, uint32_t a3, uint32_t d3) {
    constexpr uint16_t R_BLK = static_cast<uint16_t>(ROW_B >> 5);
    if constexpr (USE_NATIVE) {
        if (static_cast<int32_t>(d0) >= 0) copy_gm_to_ubuf(dp,              srcBase + a0, 0, 2, R_BLK, static_cast<uint16_t>(d0), 0);
        else { copy_gm_to_ubuf(dp,              srcBase + a0, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp + ROW_B,      srcBase + a0, 0, 1, R_BLK, 0, 0); }
        if (static_cast<int32_t>(d1) >= 0) copy_gm_to_ubuf(dp + ROW_B * 2U, srcBase + a1, 0, 2, R_BLK, static_cast<uint16_t>(d1), 0);
        else { copy_gm_to_ubuf(dp + ROW_B * 2U, srcBase + a1, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp + ROW_B * 3U, srcBase + a1, 0, 1, R_BLK, 0, 0); }
        if (static_cast<int32_t>(d2) >= 0) copy_gm_to_ubuf(dp + ROW_B * 4U, srcBase + a2, 0, 2, R_BLK, static_cast<uint16_t>(d2), 0);
        else { copy_gm_to_ubuf(dp + ROW_B * 4U, srcBase + a2, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp + ROW_B * 5U, srcBase + a2, 0, 1, R_BLK, 0, 0); }
        if (static_cast<int32_t>(d3) >= 0) copy_gm_to_ubuf(dp + ROW_B * 6U, srcBase + a3, 0, 2, R_BLK, static_cast<uint16_t>(d3), 0);
        else { copy_gm_to_ubuf(dp + ROW_B * 6U, srcBase + a3, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp + ROW_B * 7U, srcBase + a3, 0, 1, R_BLK, 0, 0); }
    } else {
        if (static_cast<int32_t>(d0) >= 0) copy_gm_to_ubuf_align_b8(dp,              srcBase + a0, 0, 2, ROW_B, 0, 0, d0, 0);
        else { copy_gm_to_ubuf(dp,              srcBase + a0, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp + ROW_B,      srcBase + a0, 0, 1, R_BLK, 0, 0); }
        if (static_cast<int32_t>(d1) >= 0) copy_gm_to_ubuf_align_b8(dp + ROW_B * 2U, srcBase + a1, 0, 2, ROW_B, 0, 0, d1, 0);
        else { copy_gm_to_ubuf(dp + ROW_B * 2U, srcBase + a1, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp + ROW_B * 3U, srcBase + a1, 0, 1, R_BLK, 0, 0); }
        if (static_cast<int32_t>(d2) >= 0) copy_gm_to_ubuf_align_b8(dp + ROW_B * 4U, srcBase + a2, 0, 2, ROW_B, 0, 0, d2, 0);
        else { copy_gm_to_ubuf(dp + ROW_B * 4U, srcBase + a2, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp + ROW_B * 5U, srcBase + a2, 0, 1, R_BLK, 0, 0); }
        if (static_cast<int32_t>(d3) >= 0) copy_gm_to_ubuf_align_b8(dp + ROW_B * 6U, srcBase + a3, 0, 2, ROW_B, 0, 0, d3, 0);
        else { copy_gm_to_ubuf(dp + ROW_B * 6U, srcBase + a3, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp + ROW_B * 7U, srcBase + a3, 0, 1, R_BLK, 0, 0); }
    }
}

// =========================================================================
// 1) Generic 256B / 512B Branchless 0.50 cmd/row VecMinMaxPair + 0-Bank vbrcb+vgatherb
//    4-in / 2-out decoupled ring + generic 32-AIV wakeup-cliff waterfill (MODE 24 / 25)
// =========================================================================
template <uint32_t ROW_B, uint32_t ROW_SH, uint32_t BATCH, uint32_t HROWS, bool USE_NATIVE = false>
__aicore__ inline void RunWideVmmVgather0BankGeneric(GM_ADDR src, GM_ADDR index, GM_ADDR out, const __gm__ GatherCooTilingData *tp) {
    icache_preload(5);
    static_assert(ROW_B == 256U || ROW_B == 512U);
    static_assert((BATCH & 15U) == 0U);
    constexpr uint16_t R_BLK = static_cast<uint16_t>(ROW_B >> 5);
    constexpr uint32_t PAIRS_B = BATCH >> 1;
    static_assert(PAIRS_B <= 64U);
    constexpr uint32_t N_IN = 4U;
    constexpr uint32_t N_OUT = 2U;
    constexpr uint32_t SLOT_STRIDE = (BATCH << ROW_SH) + 160U;
    constexpr uint32_t EXP_BYTES = ((((PAIRS_B + 7U) >> 3) * 256U + 255U) >> 8) << 8;

    const uint32_t meta = tp->packedMeta;
    const uint32_t used = meta & 0xFFU;
    uint64_t startRow = 0ULL;
    uint64_t coreRows = 0ULL;
    ComputeCoreRangeFast(tp, used, startRow, coreRows);
    if (coreRows == 0ULL) {
        return;
    }

    __gm__ uint8_t *const srcBase = reinterpret_cast<__gm__ uint8_t *>(src);
    __gm__ int32_t *const idxBaseGm = reinterpret_cast<__gm__ int32_t *>(index);
    __gm__ uint8_t *const outBase = reinterpret_cast<__gm__ uint8_t *>(out);

    const uint32_t eCount = static_cast<uint32_t>(coreRows);
    if (eCount < HROWS + 16U) {
        __ubuf__ uint8_t *tmpUb = reinterpret_cast<__ubuf__ uint8_t *>(0U);
        __gm__ int32_t *pIdx = idxBaseGm + startRow;
        for (uint32_t i = 0U; i < eCount; ++i) {
            uint64_t r = static_cast<uint32_t>(pIdx[i]);
            copy_gm_to_ubuf(tmpUb, srcBase + (r << ROW_SH), 0, 1, R_BLK, 0, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(outBase + ((startRow + static_cast<uint64_t>(i)) << ROW_SH), tmpUb, 0, 1, R_BLK, 0, 0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
        return;
    }

    const uint32_t remRows = eCount - HROWS;
    const uint32_t nPairs = remRows >> 1;
    const uint32_t pairRows = nPairs << 1;
    const bool hasOddTail = ((remRows & 1U) != 0U);
    const uint8_t pRpts = static_cast<uint8_t>((nPairs + 63U) >> 6);
    const uint32_t metaBytes = static_cast<uint32_t>(pRpts) * 256U;

    __ubuf__ uint32_t *const minOff = reinterpret_cast<__ubuf__ uint32_t *>(0U);
    __ubuf__ uint32_t *const gapM   = reinterpret_cast<__ubuf__ uint32_t *>(metaBytes);
    __ubuf__ uint32_t *const deltaB = reinterpret_cast<__ubuf__ uint32_t *>(metaBytes * 2U);

    const uint32_t tblBase = metaBytes * 3U;
    __ubuf__ int32_t  *const baseEven = reinterpret_cast<__ubuf__ int32_t  *>(tblBase);
    __ubuf__ int32_t  *const baseOdd  = reinterpret_cast<__ubuf__ int32_t  *>(tblBase + 256U);
    __ubuf__ int32_t  *const perm0    = reinterpret_cast<__ubuf__ int32_t  *>(tblBase + 512U);
    __ubuf__ int32_t  *const perm1    = reinterpret_cast<__ubuf__ int32_t  *>(tblBase + 512U + PAIRS_B * 4U);
    __ubuf__ int32_t  *const ramp256  = reinterpret_cast<__ubuf__ int32_t  *>(tblBase + 1024U);
    __ubuf__ uint32_t *const exp0     = reinterpret_cast<__ubuf__ uint32_t *>(tblBase + 1280U);
    __ubuf__ uint32_t *const exp1     = exp0 + PAIRS_B * 8U;
    const uint32_t ringBase = ((tblBase + 1280U + EXP_BYTES * 2U + 255U) >> 8) << 8;

    __ubuf__ uint8_t *const inBase    = reinterpret_cast<__ubuf__ uint8_t *>(ringBase);
    __ubuf__ uint8_t *const outBaseUb = inBase + N_IN * SLOT_STRIDE;
    __ubuf__ uint8_t *const hUb       = outBaseUb + N_OUT * SLOT_STRIDE;

    const uint32_t rawBytes = ((pairRows * 4U + 255U) >> 8) << 8;
    __ubuf__ uint32_t *const rawIdx  = reinterpret_cast<__ubuf__ uint32_t *>(ringBase);
    __ubuf__ int32_t  *const evenBuf = reinterpret_cast<__ubuf__ int32_t  *>(ringBase + rawBytes);
    __ubuf__ int32_t  *const oddBuf  = reinterpret_cast<__ubuf__ int32_t  *>(ringBase + rawBytes + metaBytes);

    const event_t inEv[4]  = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
    const event_t outEv[2] = {EVENT_ID4, EVENT_ID5};
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);

    __gm__ int32_t *const p0Idx = idxBaseGm + startRow;
    __gm__ uint64_t *const pPre = reinterpret_cast<__gm__ uint64_t *>(reinterpret_cast<uint64_t>(p0Idx) & ~63ULL);
    for (uint32_t d = 0U; d < HROWS * 4U; d += 64U) {
        dc_preload(pPre, d);
    }
    __gm__ int32_t *const loadGm = p0Idx + HROWS;
    if ((reinterpret_cast<uint64_t>(loadGm) & 31ULL) == 0ULL && ((pairRows & 7U) == 0U)) {
        copy_gm_to_ubuf(rawIdx, loadGm, 0, 1, static_cast<uint16_t>(pairRows >> 3), 0, 0);
    } else {
        CopyIdxGmToUb(reinterpret_cast<__ubuf__ int32_t *>(rawIdx), loadGm, pairRows);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

    constexpr uint32_t PAIR_B = ROW_B * 2U;
    *reinterpret_cast<__ubuf__ uint64_t *>(ramp256 + 0) = 0x0000002000000000ULL;
    *reinterpret_cast<__ubuf__ uint64_t *>(ramp256 + 2) = 0x0000006000000040ULL;
    *reinterpret_cast<__ubuf__ uint64_t *>(ramp256 + 4) = 0x000000A000000080ULL;
    *reinterpret_cast<__ubuf__ uint64_t *>(ramp256 + 6) = 0x000000E0000000C0ULL;

    *reinterpret_cast<__ubuf__ uint64_t *>(baseEven + 0) = (static_cast<uint64_t>(PAIR_B * 1U) << 32) | static_cast<uint64_t>(PAIR_B * 0U);
    *reinterpret_cast<__ubuf__ uint64_t *>(baseEven + 2) = (static_cast<uint64_t>(PAIR_B * 3U) << 32) | static_cast<uint64_t>(PAIR_B * 2U);
    *reinterpret_cast<__ubuf__ uint64_t *>(baseEven + 4) = (static_cast<uint64_t>(PAIR_B * 5U) << 32) | static_cast<uint64_t>(PAIR_B * 4U);
    *reinterpret_cast<__ubuf__ uint64_t *>(baseEven + 6) = (static_cast<uint64_t>(PAIR_B * 7U) << 32) | static_cast<uint64_t>(PAIR_B * 6U);
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFULL);
    vadds(baseEven + 8,  baseEven, static_cast<int32_t>(PAIR_B * 8U),  1, 1, 1, 8, 8);
    if constexpr (PAIRS_B > 16U) {
        vadds(baseEven + 16, baseEven, static_cast<int32_t>(PAIR_B * 16U), 1, 1, 1, 8, 8);
    }
    if constexpr (PAIRS_B > 24U) {
        vadds(baseEven + 24, baseEven, static_cast<int32_t>(PAIR_B * 24U), 1, 1, 1, 8, 8);
    }
    if constexpr (PAIRS_B > 32U) {
        vadds(baseEven + 32, baseEven, static_cast<int32_t>(PAIR_B * 32U), 1, 1, 1, 8, 8);
    }
    if constexpr (PAIRS_B > 40U) {
        vadds(baseEven + 40, baseEven, static_cast<int32_t>(PAIR_B * 40U), 1, 1, 1, 8, 8);
    }
    if constexpr (PAIRS_B > 48U) {
        vadds(baseEven + 48, baseEven, static_cast<int32_t>(PAIR_B * 48U), 1, 1, 1, 8, 8);
    }
    if constexpr (PAIRS_B > 56U) {
        vadds(baseEven + 56, baseEven, static_cast<int32_t>(PAIR_B * 56U), 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vadds(baseOdd, baseEven, static_cast<int32_t>(ROW_B), 1, 1, 1, 8, 8);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(pairRows));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(evenBuf), rawIdx, rawIdx, 1, 1, 1, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(oddBuf),  rawIdx, rawIdx, 1, 1, 2, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vmin(reinterpret_cast<__ubuf__ int32_t *>(minOff), evenBuf, oddBuf, pRpts, 1, 1, 1, 8, 8, 8);
    vmax(reinterpret_cast<__ubuf__ int32_t *>(gapM),   evenBuf, oddBuf, pRpts, 1, 1, 1, 8, 8, 8);
    vsub(reinterpret_cast<__ubuf__ int32_t *>(deltaB), oddBuf,  evenBuf, pRpts, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(reinterpret_cast<__ubuf__ int32_t *>(gapM), reinterpret_cast<__ubuf__ int32_t *>(gapM),
         reinterpret_cast<__ubuf__ int32_t *>(minOff), pRpts, 1, 1, 1, 8, 8, 8);
    vshr(deltaB, deltaB, 31U, pRpts, 1, 1, 8, 8, false);
    pipe_barrier(PIPE_V);
    vshl(minOff, minOff, ROW_SH, pRpts, 1, 1, 8, 8);
    if constexpr (USE_NATIVE) {
        vshl(gapM, gapM, ROW_SH - 5U, pRpts, 1, 1, 8, 8);
    } else {
        vshl(gapM, gapM, ROW_SH, pRpts, 1, 1, 8, 8);
    }
    vshl(deltaB, deltaB, ROW_SH, pRpts, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if constexpr (USE_NATIVE) {
        vadds(reinterpret_cast<__ubuf__ int32_t *>(gapM), reinterpret_cast<__ubuf__ int32_t *>(gapM),
              -static_cast<int32_t>(R_BLK), pRpts, 1, 1, 8, 8);
    } else {
        vadds(reinterpret_cast<__ubuf__ int32_t *>(gapM), reinterpret_cast<__ubuf__ int32_t *>(gapM),
              -static_cast<int32_t>(ROW_B), pRpts, 1, 1, 8, 8);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

    __ubuf__ uint8_t *dp0 = hUb;
    #pragma clang loop unroll(disable)
    for (uint32_t j = 0U; j < HROWS; j += 4U) {
        uint32_t a0 = static_cast<uint32_t>(p0Idx[j]) << ROW_SH;
        uint32_t b0 = static_cast<uint32_t>(p0Idx[j + 1U]) << ROW_SH;
        uint32_t a1 = static_cast<uint32_t>(p0Idx[j + 2U]) << ROW_SH;
        uint32_t b1 = static_cast<uint32_t>(p0Idx[j + 3U]) << ROW_SH;
        if constexpr (USE_NATIVE) {
            if (b0 > a0) copy_gm_to_ubuf(dp0, srcBase + a0, 0, 2, R_BLK, static_cast<uint16_t>((b0 - a0 - ROW_B) >> 5), 0);
            else { copy_gm_to_ubuf(dp0, srcBase + a0, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp0 + ROW_B, srcBase + b0, 0, 1, R_BLK, 0, 0); }
            if (b1 > a1) copy_gm_to_ubuf(dp0 + ROW_B * 2U, srcBase + a1, 0, 2, R_BLK, static_cast<uint16_t>((b1 - a1 - ROW_B) >> 5), 0);
            else { copy_gm_to_ubuf(dp0 + ROW_B * 2U, srcBase + a1, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp0 + ROW_B * 3U, srcBase + b1, 0, 1, R_BLK, 0, 0); }
        } else {
            if (b0 > a0) copy_gm_to_ubuf_align_b8(dp0, srcBase + a0, 0, 2, ROW_B, 0, 0, b0 - a0 - ROW_B, 0);
            else { copy_gm_to_ubuf(dp0, srcBase + a0, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp0 + ROW_B, srcBase + b0, 0, 1, R_BLK, 0, 0); }
            if (b1 > a1) copy_gm_to_ubuf_align_b8(dp0 + ROW_B * 2U, srcBase + a1, 0, 2, ROW_B, 0, 0, b1 - a1 - ROW_B, 0);
            else { copy_gm_to_ubuf(dp0 + ROW_B * 2U, srcBase + a1, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp0 + ROW_B * 3U, srcBase + b1, 0, 1, R_BLK, 0, 0); }
        }
        dp0 += ROW_B * 4U;
    }
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
    copy_ubuf_to_gm(outBase + (startRow << ROW_SH), hUb, 0, 1, static_cast<uint16_t>(HROWS * R_BLK), 0, 0);

    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

    uint32_t inS = 0U;
    uint32_t outS = 0U;
    for (uint32_t subOff = 0U; subOff < pairRows; subOff += BATCH) {
        uint32_t curB = pairRows - subOff;
        if (curB > BATCH) {
            curB = BATCH;
        }
        uint32_t curPairs = curB >> 1;
        __ubuf__ uint8_t *inBuf  = inBase + inS * SLOT_STRIDE;
        __ubuf__ uint8_t *outBuf = outBaseUb + outS * SLOT_STRIDE;
        event_t iev = inEv[inS];
        event_t oev = outEv[outS];

        wait_flag(PIPE_V, PIPE_MTE2, iev);
        __ubuf__ uint8_t  *dp = inBuf;
        __ubuf__ uint32_t *pm = minOff + (subOff >> 1);
        __ubuf__ uint32_t *pg = gapM + (subOff >> 1);

        uint32_t p = 0U;
        for (; p + 4U <= curPairs; p += 4U) {
            uint64_t m01 = *reinterpret_cast<__ubuf__ uint64_t *>(pm + p);
            uint64_t g01 = *reinterpret_cast<__ubuf__ uint64_t *>(pg + p);
            uint64_t m23 = *reinterpret_cast<__ubuf__ uint64_t *>(pm + p + 2U);
            uint64_t g23 = *reinterpret_cast<__ubuf__ uint64_t *>(pg + p + 2U);
            uint32_t a0 = static_cast<uint32_t>(m01), a1 = static_cast<uint32_t>(m01 >> 32);
            uint32_t d0 = static_cast<uint32_t>(g01), d1 = static_cast<uint32_t>(g01 >> 32);
            uint32_t a2 = static_cast<uint32_t>(m23), a3 = static_cast<uint32_t>(m23 >> 32);
            uint32_t d2 = static_cast<uint32_t>(g23), d3 = static_cast<uint32_t>(g23 >> 32);
            if (__builtin_expect(static_cast<int32_t>(d0 | d1 | d2 | d3) >= 0, 1)) {
                if constexpr (USE_NATIVE) {
                    copy_gm_to_ubuf(dp,              srcBase + a0, 0, 2, R_BLK, static_cast<uint16_t>(d0), 0);
                    copy_gm_to_ubuf(dp + ROW_B * 2U, srcBase + a1, 0, 2, R_BLK, static_cast<uint16_t>(d1), 0);
                    copy_gm_to_ubuf(dp + ROW_B * 4U, srcBase + a2, 0, 2, R_BLK, static_cast<uint16_t>(d2), 0);
                    copy_gm_to_ubuf(dp + ROW_B * 6U, srcBase + a3, 0, 2, R_BLK, static_cast<uint16_t>(d3), 0);
                } else {
                    copy_gm_to_ubuf_align_b8(dp,              srcBase + a0, 0, 2, ROW_B, 0, 0, d0, 0);
                    copy_gm_to_ubuf_align_b8(dp + ROW_B * 2U, srcBase + a1, 0, 2, ROW_B, 0, 0, d1, 0);
                    copy_gm_to_ubuf_align_b8(dp + ROW_B * 4U, srcBase + a2, 0, 2, ROW_B, 0, 0, d2, 0);
                    copy_gm_to_ubuf_align_b8(dp + ROW_B * 6U, srcBase + a3, 0, 2, ROW_B, 0, 0, d3, 0);
                }
            } else {
                EmitVmmFallback4<ROW_B, USE_NATIVE>(dp, srcBase, a0, d0, a1, d1, a2, d2, a3, d3);
            }
            dp += ROW_B * 8U;
        }
        for (; p < curPairs; ++p) {
            uint32_t a0 = pm[p], d0 = pg[p];
            if (__builtin_expect(static_cast<int32_t>(d0) >= 0, 1)) {
                if constexpr (USE_NATIVE) {
                    copy_gm_to_ubuf(dp, srcBase + a0, 0, 2, R_BLK, static_cast<uint16_t>(d0), 0);
                } else {
                    copy_gm_to_ubuf_align_b8(dp, srcBase + a0, 0, 2, ROW_B, 0, 0, d0, 0);
                }
            } else {
                copy_gm_to_ubuf(dp, srcBase + a0, 0, 1, R_BLK, 0, 0);
                copy_gm_to_ubuf(dp + ROW_B, srcBase + a0, 0, 1, R_BLK, 0, 0);
            }
            dp += ROW_B * 2U;
        }
        set_flag(PIPE_MTE2, PIPE_V, iev);

        __ubuf__ int32_t *pDelta = reinterpret_cast<__ubuf__ int32_t *>(deltaB + (subOff >> 1));
        constexpr uint64_t P_MASK = (PAIRS_B == 64U) ? static_cast<uint64_t>(-1) : ((1ULL << PAIRS_B) - 1ULL);
        constexpr uint8_t BRCB_TOT = static_cast<uint8_t>((PAIRS_B * 2U + 7U) >> 3);
        set_vector_mask(0ULL, P_MASK);
        vadd(perm0, baseEven, pDelta, 1, 1, 1, 1, 8, 8, 8);
        vsub(perm1, baseOdd,  pDelta, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vbrcb(exp0, reinterpret_cast<__ubuf__ uint32_t *>(perm0), 1, 8, BRCB_TOT);
        pipe_barrier(PIPE_V);
        vadd(reinterpret_cast<__ubuf__ int32_t *>(exp0), reinterpret_cast<__ubuf__ int32_t *>(exp0), ramp256, BRCB_TOT, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);

        wait_flag(PIPE_MTE2, PIPE_V, iev);
        wait_flag(PIPE_MTE3, PIPE_V, oev);

        uint32_t srcAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(inBuf));
        const uint8_t vgRpt = static_cast<uint8_t>(curPairs);
        if constexpr (ROW_B == 256U) {
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 0U),   exp0, srcAddr, 16, 1, vgRpt);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 256U), exp1, srcAddr, 16, 1, vgRpt);
        } else {
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 0U),   exp0, srcAddr + 0U,   32, 1, vgRpt);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 256U), exp0, srcAddr + 256U, 32, 1, vgRpt);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 512U), exp1, srcAddr + 0U,   32, 1, vgRpt);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 768U), exp1, srcAddr + 256U, 32, 1, vgRpt);
        }
        set_flag(PIPE_V, PIPE_MTE2, iev);
        set_flag(PIPE_V, PIPE_MTE3, oev);
        wait_flag(PIPE_V, PIPE_MTE3, oev);
        copy_ubuf_to_gm(outBase + ((startRow + static_cast<uint64_t>(HROWS + subOff)) << ROW_SH),
                        outBuf, 0, 1, static_cast<uint16_t>(curB * R_BLK), 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, oev);
        inS = (inS + 1U) & 3U;
        outS ^= 1U;
    }

    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);

    if (hasOddTail) {
        uint64_t lastOutRow = startRow + static_cast<uint64_t>(eCount - 1U);
        uint64_t lastSrcRow = static_cast<uint32_t>(idxBaseGm[lastOutRow]);
        copy_gm_to_ubuf(inBase, srcBase + (lastSrcRow << ROW_SH), 0, 1, R_BLK, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(outBase + (lastOutRow << ROW_SH), inBase, 0, 1, R_BLK, 0, 0);
    }
}

// =========================================================================
// 2) Generic 32B / 64B Narrow-Row Branchless 0.50 cmd/row VecMinMaxPair + vgatherb
//    4-in / 2-out ring (16KB/slot, branchless XOR) + 32-AIV wakeup-cliff waterfill (MODE 26 / 27)
// =========================================================================
template <uint32_t ROW_B, uint32_t ROW_SH, uint32_t BATCH, uint32_t HROWS>
__aicore__ inline void RunNarrowVmmVgatherGeneric(GM_ADDR src, GM_ADDR index, GM_ADDR out, const __gm__ GatherCooTilingData *tp) {
    icache_preload(3);
    static_assert(ROW_B == 32U || ROW_B == 64U);
    static_assert(BATCH == 512U || BATCH == 256U);
    constexpr uint16_t R_BLK = static_cast<uint16_t>(ROW_B >> 5);
    constexpr uint32_t PAIRS_B = BATCH >> 1;
    constexpr uint8_t  PERM_RPT = static_cast<uint8_t>(PAIRS_B >> 6);
    constexpr uint32_t VEC_TBL_BYTES = PAIRS_B * 4U;
    constexpr uint32_t N_IN = 4U;
    constexpr uint32_t N_OUT = 2U;
    constexpr uint32_t SLOT_STRIDE = (BATCH << ROW_SH) + 160U;

    const uint32_t meta = tp->packedMeta;
    const uint32_t used = meta & 0xFFU;
    uint64_t startRow = 0ULL;
    uint64_t coreRows = 0ULL;
    ComputeCoreRangeFast(tp, used, startRow, coreRows);
    if (coreRows == 0ULL) {
        return;
    }

    __gm__ uint8_t *const srcBase = reinterpret_cast<__gm__ uint8_t *>(src);
    __gm__ int32_t *const idxBaseGm = reinterpret_cast<__gm__ int32_t *>(index);
    __gm__ uint8_t *const outBase = reinterpret_cast<__gm__ uint8_t *>(out);

    const uint32_t eCount = static_cast<uint32_t>(coreRows);
    if (eCount < HROWS + 16U) {
        __ubuf__ uint8_t *tmpUb = reinterpret_cast<__ubuf__ uint8_t *>(0U);
        __gm__ int32_t *pIdx = idxBaseGm + startRow;
        for (uint32_t i = 0U; i < eCount; ++i) {
            uint64_t r = static_cast<uint32_t>(pIdx[i]);
            copy_gm_to_ubuf(tmpUb, srcBase + (r << ROW_SH), 0, 1, R_BLK, 0, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(outBase + ((startRow + static_cast<uint64_t>(i)) << ROW_SH), tmpUb, 0, 1, R_BLK, 0, 0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
        return;
    }

    const uint32_t remRows = eCount - HROWS;
    const uint32_t nPairs = remRows >> 1;
    const uint32_t pairRows = nPairs << 1;
    const bool hasOddTail = ((remRows & 1U) != 0U);
    const uint8_t pRpts = static_cast<uint8_t>((nPairs + 63U) >> 6);
    const uint32_t metaBytes = static_cast<uint32_t>(pRpts) * 256U;

    __ubuf__ uint32_t *const minOff = reinterpret_cast<__ubuf__ uint32_t *>(0U);
    __ubuf__ uint32_t *const gapM   = reinterpret_cast<__ubuf__ uint32_t *>(metaBytes);
    __ubuf__ uint32_t *const deltaB = reinterpret_cast<__ubuf__ uint32_t *>(metaBytes * 2U);
    const uint32_t vecTblBase = metaBytes * 3U;
    __ubuf__ int32_t *const baseEven = reinterpret_cast<__ubuf__ int32_t *>(vecTblBase);
    __ubuf__ int32_t *const baseOdd  = reinterpret_cast<__ubuf__ int32_t *>(vecTblBase + VEC_TBL_BYTES);
    __ubuf__ int32_t *const perm0    = reinterpret_cast<__ubuf__ int32_t *>(vecTblBase + VEC_TBL_BYTES * 2U);
    __ubuf__ int32_t *const perm1    = reinterpret_cast<__ubuf__ int32_t *>(vecTblBase + VEC_TBL_BYTES * 3U);
    const uint32_t ringBase = ((vecTblBase + VEC_TBL_BYTES * 4U + 255U) >> 8) << 8;

    __ubuf__ uint8_t *const inBase    = reinterpret_cast<__ubuf__ uint8_t *>(ringBase);
    __ubuf__ uint8_t *const outBaseUb = inBase + N_IN * SLOT_STRIDE;
    __ubuf__ uint8_t *const hUb       = outBaseUb + N_OUT * SLOT_STRIDE;

    const uint32_t rawBytes = ((pairRows * 4U + 255U) >> 8) << 8;
    __ubuf__ uint32_t *const rawIdx  = reinterpret_cast<__ubuf__ uint32_t *>(ringBase);
    __ubuf__ int32_t  *const evenBuf = reinterpret_cast<__ubuf__ int32_t  *>(ringBase + rawBytes);
    __ubuf__ int32_t  *const oddBuf  = reinterpret_cast<__ubuf__ int32_t  *>(ringBase + rawBytes + metaBytes);

    const event_t inEv[4]  = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
    const event_t outEv[2] = {EVENT_ID4, EVENT_ID5};
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);

    __gm__ int32_t *const p0Idx = idxBaseGm + startRow;
    __gm__ uint64_t *const pPre = reinterpret_cast<__gm__ uint64_t *>(reinterpret_cast<uint64_t>(p0Idx) & ~63ULL);
    for (uint32_t d = 0U; d < HROWS * 4U; d += 64U) {
        dc_preload(pPre, d);
    }
    __gm__ int32_t *const loadGm = p0Idx + HROWS;
    if ((reinterpret_cast<uint64_t>(loadGm) & 31ULL) == 0ULL && ((pairRows & 7U) == 0U)) {
        copy_gm_to_ubuf(rawIdx, loadGm, 0, 1, static_cast<uint16_t>(pairRows >> 3), 0, 0);
    } else {
        CopyIdxGmToUb(reinterpret_cast<__ubuf__ int32_t *>(rawIdx), loadGm, pairRows);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

    constexpr uint32_t PAIR_B = ROW_B * 2U;
    *reinterpret_cast<__ubuf__ uint64_t *>(baseEven + 0) = (static_cast<uint64_t>(PAIR_B * 1U) << 32) | static_cast<uint64_t>(PAIR_B * 0U);
    *reinterpret_cast<__ubuf__ uint64_t *>(baseEven + 2) = (static_cast<uint64_t>(PAIR_B * 3U) << 32) | static_cast<uint64_t>(PAIR_B * 2U);
    *reinterpret_cast<__ubuf__ uint64_t *>(baseEven + 4) = (static_cast<uint64_t>(PAIR_B * 5U) << 32) | static_cast<uint64_t>(PAIR_B * 4U);
    *reinterpret_cast<__ubuf__ uint64_t *>(baseEven + 6) = (static_cast<uint64_t>(PAIR_B * 7U) << 32) | static_cast<uint64_t>(PAIR_B * 6U);
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFULL);
    vadds(baseEven + 8,  baseEven, static_cast<int32_t>(PAIR_B * 8U),  1, 1, 1, 8, 8);
    vadds(baseEven + 16, baseEven, static_cast<int32_t>(PAIR_B * 16U), 1, 1, 1, 8, 8);
    vadds(baseEven + 24, baseEven, static_cast<int32_t>(PAIR_B * 24U), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(baseEven + 32, baseEven, static_cast<int32_t>(PAIR_B * 32U), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vadds(baseEven + 64, baseEven, static_cast<int32_t>(PAIR_B * 64U), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if constexpr (PAIRS_B == 256U) {
        vadds(baseEven + 128, baseEven, static_cast<int32_t>(PAIR_B * 128U), 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vadds(baseOdd, baseEven, static_cast<int32_t>(ROW_B), PERM_RPT, 1, 1, 8, 8);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(pairRows));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(evenBuf), rawIdx, rawIdx, 1, 1, 1, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(oddBuf),  rawIdx, rawIdx, 1, 1, 2, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vmin(reinterpret_cast<__ubuf__ int32_t *>(minOff), evenBuf, oddBuf, pRpts, 1, 1, 1, 8, 8, 8);
    vmax(reinterpret_cast<__ubuf__ int32_t *>(gapM),   evenBuf, oddBuf, pRpts, 1, 1, 1, 8, 8, 8);
    vsub(reinterpret_cast<__ubuf__ int32_t *>(deltaB), oddBuf,  evenBuf, pRpts, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(reinterpret_cast<__ubuf__ int32_t *>(gapM), reinterpret_cast<__ubuf__ int32_t *>(gapM),
         reinterpret_cast<__ubuf__ int32_t *>(minOff), pRpts, 1, 1, 1, 8, 8, 8);
    vshr(deltaB, deltaB, 31U, pRpts, 1, 1, 8, 8, false);
    pipe_barrier(PIPE_V);
    vshl(minOff, minOff, ROW_SH, pRpts, 1, 1, 8, 8);
    vshl(gapM, gapM, ROW_SH, pRpts, 1, 1, 8, 8);
    vshl(deltaB, deltaB, ROW_SH, pRpts, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(gapM), reinterpret_cast<__ubuf__ int32_t *>(gapM),
          -static_cast<int32_t>(ROW_B), pRpts, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

    __ubuf__ uint8_t *dp0 = hUb;
    #pragma clang loop unroll(disable)
    for (uint32_t j = 0U; j < HROWS; j += 4U) {
        uint32_t a0 = static_cast<uint32_t>(p0Idx[j]) << ROW_SH;
        uint32_t b0 = static_cast<uint32_t>(p0Idx[j + 1U]) << ROW_SH;
        uint32_t a1 = static_cast<uint32_t>(p0Idx[j + 2U]) << ROW_SH;
        uint32_t b1 = static_cast<uint32_t>(p0Idx[j + 3U]) << ROW_SH;
        if (b0 > a0) copy_gm_to_ubuf_align_b8(dp0, srcBase + a0, 0, 2, ROW_B, 0, 0, b0 - a0 - ROW_B, 0);
        else { copy_gm_to_ubuf(dp0, srcBase + a0, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp0 + ROW_B, srcBase + b0, 0, 1, R_BLK, 0, 0); }
        if (b1 > a1) copy_gm_to_ubuf_align_b8(dp0 + ROW_B * 2U, srcBase + a1, 0, 2, ROW_B, 0, 0, b1 - a1 - ROW_B, 0);
        else { copy_gm_to_ubuf(dp0 + ROW_B * 2U, srcBase + a1, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp0 + ROW_B * 3U, srcBase + b1, 0, 1, R_BLK, 0, 0); }
        dp0 += ROW_B * 4U;
    }
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
    copy_ubuf_to_gm(outBase + (startRow << ROW_SH), hUb, 0, 1, static_cast<uint16_t>(HROWS * R_BLK), 0, 0);

    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

    uint32_t inS = 0U;
    uint32_t outS = 0U;
    for (uint32_t subOff = 0U; subOff < pairRows; subOff += BATCH) {
        uint32_t curB = pairRows - subOff;
        if (curB > BATCH) {
            curB = BATCH;
        }
        uint32_t curPairs = curB >> 1;
        __ubuf__ uint8_t *inBuf  = inBase + inS * SLOT_STRIDE;
        __ubuf__ uint8_t *outBuf = outBaseUb + outS * SLOT_STRIDE;
        event_t iev = inEv[inS];
        event_t oev = outEv[outS];

        wait_flag(PIPE_V, PIPE_MTE2, iev);
        __ubuf__ uint8_t  *dp = inBuf;
        __ubuf__ uint32_t *pm = minOff + (subOff >> 1);
        __ubuf__ uint32_t *pg = gapM + (subOff >> 1);

        uint32_t p = 0U;
        for (; p + 4U <= curPairs; p += 4U) {
            uint64_t m01 = *reinterpret_cast<__ubuf__ uint64_t *>(pm + p);
            uint64_t g01 = *reinterpret_cast<__ubuf__ uint64_t *>(pg + p);
            uint64_t m23 = *reinterpret_cast<__ubuf__ uint64_t *>(pm + p + 2U);
            uint64_t g23 = *reinterpret_cast<__ubuf__ uint64_t *>(pg + p + 2U);
            uint32_t a0 = static_cast<uint32_t>(m01), a1 = static_cast<uint32_t>(m01 >> 32);
            uint32_t d0 = static_cast<uint32_t>(g01), d1 = static_cast<uint32_t>(g01 >> 32);
            uint32_t a2 = static_cast<uint32_t>(m23), a3 = static_cast<uint32_t>(m23 >> 32);
            uint32_t d2 = static_cast<uint32_t>(g23), d3 = static_cast<uint32_t>(g23 >> 32);
            if (__builtin_expect(static_cast<int32_t>(d0 | d1 | d2 | d3) >= 0, 1)) {
                copy_gm_to_ubuf_align_b8(dp,              srcBase + a0, 0, 2, ROW_B, 0, 0, d0, 0);
                copy_gm_to_ubuf_align_b8(dp + ROW_B * 2U, srcBase + a1, 0, 2, ROW_B, 0, 0, d1, 0);
                copy_gm_to_ubuf_align_b8(dp + ROW_B * 4U, srcBase + a2, 0, 2, ROW_B, 0, 0, d2, 0);
                copy_gm_to_ubuf_align_b8(dp + ROW_B * 6U, srcBase + a3, 0, 2, ROW_B, 0, 0, d3, 0);
            } else {
                EmitVmmFallback4<ROW_B, false>(dp, srcBase, a0, d0, a1, d1, a2, d2, a3, d3);
            }
            dp += ROW_B * 8U;
        }
        for (; p < curPairs; ++p) {
            uint32_t a0 = pm[p], d0 = pg[p];
            if (__builtin_expect(static_cast<int32_t>(d0) >= 0, 1)) {
                copy_gm_to_ubuf_align_b8(dp, srcBase + a0, 0, 2, ROW_B, 0, 0, d0, 0);
            } else {
                copy_gm_to_ubuf(dp, srcBase + a0, 0, 1, R_BLK, 0, 0);
                copy_gm_to_ubuf(dp + ROW_B, srcBase + a0, 0, 1, R_BLK, 0, 0);
            }
            dp += ROW_B * 2U;
        }
        set_flag(PIPE_MTE2, PIPE_V, iev);

        __ubuf__ int32_t *pDelta = reinterpret_cast<__ubuf__ int32_t *>(deltaB + (subOff >> 1));
        vadd(perm0, baseEven, pDelta, PERM_RPT, 1, 1, 1, 8, 8, 8);
        vsub(perm1, baseOdd,  pDelta, PERM_RPT, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_V, iev);
        wait_flag(PIPE_MTE3, PIPE_V, oev);

        uint32_t srcAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(inBuf));
        uint8_t vgRpt = static_cast<uint8_t>((curPairs + 7U) >> 3);
        if constexpr (ROW_B == 32U) {
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 0U),  reinterpret_cast<__ubuf__ uint32_t *>(perm0), srcAddr + 0U, 16, 2, vgRpt);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 32U), reinterpret_cast<__ubuf__ uint32_t *>(perm1), srcAddr + 0U, 16, 2, vgRpt);
        } else {
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 0U),  reinterpret_cast<__ubuf__ uint32_t *>(perm0), srcAddr + 0U,  32, 4, vgRpt);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 32U), reinterpret_cast<__ubuf__ uint32_t *>(perm0), srcAddr + 32U, 32, 4, vgRpt);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 64U), reinterpret_cast<__ubuf__ uint32_t *>(perm1), srcAddr + 0U,  32, 4, vgRpt);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 96U), reinterpret_cast<__ubuf__ uint32_t *>(perm1), srcAddr + 32U, 32, 4, vgRpt);
        }
        set_flag(PIPE_V, PIPE_MTE2, iev);
        set_flag(PIPE_V, PIPE_MTE3, oev);
        wait_flag(PIPE_V, PIPE_MTE3, oev);
        copy_ubuf_to_gm(outBase + ((startRow + static_cast<uint64_t>(HROWS + subOff)) << ROW_SH),
                        outBuf, 0, 1, static_cast<uint16_t>(curB * R_BLK), 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, oev);
        inS = (inS + 1U) & 3U;
        outS ^= 1U;
    }

    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);

    if (hasOddTail) {
        uint64_t lastOutRow = startRow + static_cast<uint64_t>(eCount - 1U);
        uint64_t lastSrcRow = static_cast<uint32_t>(idxBaseGm[lastOutRow]);
        copy_gm_to_ubuf(inBase, srcBase + (lastSrcRow << ROW_SH), 0, 1, R_BLK, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(outBase + (lastOutRow << ROW_SH), inBase, 0, 1, R_BLK, 0, 0);
    }
}

// =========================================================================
// 3) Generic 256B Compact 0.50 cmd/row Native VMM + Single-vbrcb 0-Bank vgatherb (MODE 28, src <= 2 MiB)
//    Uniform bd=24 with ru=2 (16-way L2-slice coprime), 4-in/2-out 16KB ring!
// =========================================================================
__aicore__ inline void EmitNat256DupCold4(__ubuf__ uint8_t *dp, __gm__ uint8_t *srcBase,
                                          uint32_t a0, uint32_t d0, uint32_t a1, uint32_t d1,
                                          uint32_t a2, uint32_t d2, uint32_t a3, uint32_t d3) {
    uint32_t as[4] = {a0, a1, a2, a3};
    uint32_t ds[4] = {d0, d1, d2, d3};
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < 4U; ++i) {
        uint32_t a = as[i], d = ds[i];
        __ubuf__ uint8_t *dst = dp + (i << 9);
        if (static_cast<int32_t>(d) >= 0) {
            copy_gm_to_ubuf(dst, srcBase + a, 0, 2, 8, static_cast<uint16_t>(d), 0);
        } else {
            copy_gm_to_ubuf(dst,        srcBase + a, 0, 1, 8, 0, 0);
            copy_gm_to_ubuf(dst + 256U, srcBase + a, 0, 1, 8, 0, 0);
        }
    }
}

__aicore__ inline void RunVmm0Bank256Compact(GM_ADDR src, GM_ADDR index, GM_ADDR out, const __gm__ GatherCooTilingData *tp) {
    icache_preload(5);
    const uint64_t pk = tp->packedSmall;
    const uint32_t upc  = static_cast<uint32_t>(pk & 0xFFFULL);
    const uint32_t rem  = static_cast<uint32_t>((pk >> 12) & 0xFFULL);
    const uint32_t ru   = static_cast<uint32_t>((pk >> 20) & 0xFFULL);
    const uint32_t E    = static_cast<uint32_t>((pk >> 28) & 0xFFFFFULL);
    const uint32_t used = static_cast<uint32_t>((pk >> 48) & 0xFFULL);

    const uint32_t cid = static_cast<uint32_t>(get_block_idx());
    if (cid >= used || E == 0U) {
        return;
    }
    const uint32_t su = cid * upc + (cid < rem ? cid : rem);
    const uint32_t mu = upc + (cid < rem ? 1U : 0U);
    const uint64_t startRow = static_cast<uint64_t>(su) * static_cast<uint64_t>(ru);
    uint64_t endRow = startRow + static_cast<uint64_t>(mu) * static_cast<uint64_t>(ru);
    if (endRow > static_cast<uint64_t>(E)) endRow = static_cast<uint64_t>(E);
    if (endRow <= startRow) return;
    const uint32_t eCount = static_cast<uint32_t>(endRow - startRow);

    __gm__ uint8_t *const srcBase = reinterpret_cast<__gm__ uint8_t *>(src);
    __gm__ int32_t *const idxBaseGm = reinterpret_cast<__gm__ int32_t *>(index);
    __gm__ uint8_t *const outBase = reinterpret_cast<__gm__ uint8_t *>(out);

    constexpr uint32_t BATCH = 64U;
    constexpr uint32_t HROWS = 64U;
    constexpr uint32_t SLOT_STRIDE = (BATCH << 8) + 160U;  // 16,544 B

    if (eCount < HROWS + 16U) {
        __ubuf__ uint8_t *tmpUb = reinterpret_cast<__ubuf__ uint8_t *>(0U);
        __gm__ int32_t *pIdx = idxBaseGm + startRow;
        for (uint32_t i = 0U; i < eCount; ++i) {
            uint64_t r = static_cast<uint32_t>(pIdx[i]);
            copy_gm_to_ubuf(tmpUb, srcBase + (r << 8), 0, 1, 8, 0, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(outBase + ((startRow + static_cast<uint64_t>(i)) << 8), tmpUb, 0, 1, 8, 0, 0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
        return;
    }

    const uint32_t remRows = eCount - HROWS;
    const uint32_t nPairs = remRows >> 1;
    const uint32_t pairRows = nPairs << 1;
    const bool hasOddTail = ((remRows & 1U) != 0U);
    const uint8_t pRpts = static_cast<uint8_t>((nPairs + 63U) >> 6);
    const uint32_t metaBytes = static_cast<uint32_t>(pRpts) * 256U;

    __ubuf__ uint32_t *const minOff = reinterpret_cast<__ubuf__ uint32_t *>(0U);
    __ubuf__ uint32_t *const gapM   = reinterpret_cast<__ubuf__ uint32_t *>(metaBytes);
    __ubuf__ uint32_t *const deltaB = reinterpret_cast<__ubuf__ uint32_t *>(metaBytes * 2U);
    const uint32_t tblBase = metaBytes * 3U;
    __ubuf__ int32_t  *const baseEven = reinterpret_cast<__ubuf__ int32_t  *>(tblBase);
    __ubuf__ int32_t  *const baseOdd  = reinterpret_cast<__ubuf__ int32_t  *>(tblBase + 256U);
    __ubuf__ int32_t  *const perm0    = reinterpret_cast<__ubuf__ int32_t  *>(tblBase + 512U);
    __ubuf__ int32_t  *const perm1    = reinterpret_cast<__ubuf__ int32_t  *>(tblBase + 640U);  // contiguous: perm0 + 32
    __ubuf__ int32_t  *const ramp256  = reinterpret_cast<__ubuf__ int32_t  *>(tblBase + 1024U);
    __ubuf__ uint32_t *const exp0     = reinterpret_cast<__ubuf__ uint32_t *>(tblBase + 1280U);
    __ubuf__ uint32_t *const exp1     = exp0 + 256U;
    const uint32_t ringBase = ((tblBase + 3328U + 255U) >> 8) << 8;

    __ubuf__ uint8_t *const inBase    = reinterpret_cast<__ubuf__ uint8_t *>(ringBase);
    __ubuf__ uint8_t *const outBaseUb = inBase + 4U * SLOT_STRIDE;
    __ubuf__ uint8_t *const hUb       = outBaseUb + 2U * SLOT_STRIDE;

    const uint32_t rawBytes = ((pairRows * 4U + 255U) >> 8) << 8;
    __ubuf__ uint32_t *const rawIdx  = reinterpret_cast<__ubuf__ uint32_t *>(ringBase);
    __ubuf__ int32_t  *const evenBuf = reinterpret_cast<__ubuf__ int32_t  *>(ringBase + rawBytes);
    __ubuf__ int32_t  *const oddBuf  = reinterpret_cast<__ubuf__ int32_t  *>(ringBase + rawBytes + metaBytes);

    const event_t inEv[4]  = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
    const event_t outEv[2] = {EVENT_ID4, EVENT_ID5};
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);

    __gm__ int32_t *const p0Idx = idxBaseGm + startRow;
    __gm__ uint64_t *const pPre = reinterpret_cast<__gm__ uint64_t *>(reinterpret_cast<uint64_t>(p0Idx) & ~63ULL);
    dc_preload(pPre, 0U);
    dc_preload(pPre, 64U);
    dc_preload(pPre, 128U);
    dc_preload(pPre, 192U);

    __gm__ int32_t *const loadGm = p0Idx + HROWS;
    if ((reinterpret_cast<uint64_t>(loadGm) & 31ULL) == 0ULL && ((pairRows & 7U) == 0U)) {
        copy_gm_to_ubuf(rawIdx, loadGm, 0, 1, static_cast<uint16_t>(pairRows >> 3), 0, 0);
    } else {
        CopyIdxGmToUb(reinterpret_cast<__ubuf__ int32_t *>(rawIdx), loadGm, pairRows);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

    *reinterpret_cast<__ubuf__ uint64_t *>(ramp256 + 0)  = 0x0000002000000000ULL;
    *reinterpret_cast<__ubuf__ uint64_t *>(ramp256 + 2)  = 0x0000006000000040ULL;
    *reinterpret_cast<__ubuf__ uint64_t *>(ramp256 + 4)  = 0x000000A000000080ULL;
    *reinterpret_cast<__ubuf__ uint64_t *>(ramp256 + 6)  = 0x000000E0000000C0ULL;
    *reinterpret_cast<__ubuf__ uint64_t *>(baseEven + 0) = 0x0000020000000000ULL;
    *reinterpret_cast<__ubuf__ uint64_t *>(baseEven + 2) = 0x0000060000000400ULL;
    *reinterpret_cast<__ubuf__ uint64_t *>(baseEven + 4) = 0x00000A0000000800ULL;
    *reinterpret_cast<__ubuf__ uint64_t *>(baseEven + 6) = 0x00000E0000000C00ULL;
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFULL);
    vadds(baseEven + 8,  baseEven, 4096,  1, 1, 1, 8, 8);
    vadds(baseEven + 16, baseEven, 8192,  1, 1, 1, 8, 8);
    vadds(baseEven + 24, baseEven, 12288, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(baseOdd, baseEven, 256, 1, 1, 1, 8, 8);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(pairRows));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(evenBuf), rawIdx, rawIdx, 1, 1, 1, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(oddBuf),  rawIdx, rawIdx, 1, 1, 2, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vmin(reinterpret_cast<__ubuf__ int32_t *>(minOff), evenBuf, oddBuf, pRpts, 1, 1, 1, 8, 8, 8);
    vmax(reinterpret_cast<__ubuf__ int32_t *>(gapM),   evenBuf, oddBuf, pRpts, 1, 1, 1, 8, 8, 8);
    vsub(reinterpret_cast<__ubuf__ int32_t *>(deltaB), oddBuf,  evenBuf, pRpts, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(reinterpret_cast<__ubuf__ int32_t *>(gapM), reinterpret_cast<__ubuf__ int32_t *>(gapM),
         reinterpret_cast<__ubuf__ int32_t *>(minOff), pRpts, 1, 1, 1, 8, 8, 8);
    vshr(deltaB, deltaB, 31U, pRpts, 1, 1, 8, 8, false);
    pipe_barrier(PIPE_V);
    vshl(minOff, minOff, 8U, pRpts, 1, 1, 8, 8);
    vshl(gapM,   gapM,   3U, pRpts, 1, 1, 8, 8);
    vshl(deltaB, deltaB, 8U, pRpts, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(gapM), reinterpret_cast<__ubuf__ int32_t *>(gapM), -8, pRpts, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

    // Stage-0 direct-GM native forward-pair while PIPE_V preps!
    __ubuf__ uint8_t *dp0 = hUb;
    #pragma clang loop unroll(disable)
    for (uint32_t j = 0U; j < HROWS; j += 2U) {
        uint32_t x = static_cast<uint32_t>(p0Idx[j]);
        uint32_t y = static_cast<uint32_t>(p0Idx[j + 1U]);
        uint32_t d = ((y - x) << 3) - 8U;
        if (d <= 65535U) {
            copy_gm_to_ubuf(dp0, srcBase + (x << 8), 0, 2, 8, static_cast<uint16_t>(d), 0);
        } else {
            copy_gm_to_ubuf(dp0,        srcBase + (x << 8), 0, 1, 8, 0, 0);
            copy_gm_to_ubuf(dp0 + 256U, srcBase + (y << 8), 0, 1, 8, 0, 0);
        }
        dp0 += 512U;
    }
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
    copy_ubuf_to_gm(outBase + (startRow << 8), hUb, 0, 1, static_cast<uint16_t>(HROWS << 3), 0, 0);

    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

    uint32_t inS = 0U, outS = 0U;
    #pragma clang loop unroll(disable)
    for (uint32_t subOff = 0U; subOff < pairRows; subOff += BATCH) {
        uint32_t curB = pairRows - subOff;
        if (curB > BATCH) curB = BATCH;
        uint32_t curPairs = curB >> 1;
        __ubuf__ uint8_t *inBuf  = inBase + inS * SLOT_STRIDE;
        __ubuf__ uint8_t *outBuf = outBaseUb + outS * SLOT_STRIDE;
        event_t iev = inEv[inS], oev = outEv[outS];

        wait_flag(PIPE_V, PIPE_MTE2, iev);
        __ubuf__ uint8_t  *dp = inBuf;
        __ubuf__ uint32_t *pm = minOff + (subOff >> 1);
        __ubuf__ uint32_t *pg = gapM + (subOff >> 1);
        uint32_t p = 0U;
        #pragma clang loop unroll(disable)
        for (; p + 4U <= curPairs; p += 4U) {
            uint64_t m01 = *reinterpret_cast<__ubuf__ uint64_t *>(pm + p);
            uint64_t g01 = *reinterpret_cast<__ubuf__ uint64_t *>(pg + p);
            uint64_t m23 = *reinterpret_cast<__ubuf__ uint64_t *>(pm + p + 2U);
            uint64_t g23 = *reinterpret_cast<__ubuf__ uint64_t *>(pg + p + 2U);
            uint32_t a0 = static_cast<uint32_t>(m01), a1 = static_cast<uint32_t>(m01 >> 32);
            uint32_t d0 = static_cast<uint32_t>(g01), d1 = static_cast<uint32_t>(g01 >> 32);
            uint32_t a2 = static_cast<uint32_t>(m23), a3 = static_cast<uint32_t>(m23 >> 32);
            uint32_t d2 = static_cast<uint32_t>(g23), d3 = static_cast<uint32_t>(g23 >> 32);
            if (__builtin_expect(static_cast<int32_t>(d0 | d1 | d2 | d3) >= 0, 1)) {
                copy_gm_to_ubuf(dp,         srcBase + a0, 0, 2, 8, static_cast<uint16_t>(d0), 0);
                copy_gm_to_ubuf(dp + 512U,  srcBase + a1, 0, 2, 8, static_cast<uint16_t>(d1), 0);
                copy_gm_to_ubuf(dp + 1024U, srcBase + a2, 0, 2, 8, static_cast<uint16_t>(d2), 0);
                copy_gm_to_ubuf(dp + 1536U, srcBase + a3, 0, 2, 8, static_cast<uint16_t>(d3), 0);
            } else {
                EmitNat256DupCold4(dp, srcBase, a0, d0, a1, d1, a2, d2, a3, d3);
            }
            dp += 2048U;
        }
        for (; p < curPairs; ++p) {
            uint32_t a0 = pm[p], d0 = pg[p];
            if (static_cast<int32_t>(d0) >= 0) copy_gm_to_ubuf(dp, srcBase + a0, 0, 2, 8, static_cast<uint16_t>(d0), 0);
            else { copy_gm_to_ubuf(dp, srcBase + a0, 0, 1, 8, 0, 0); copy_gm_to_ubuf(dp + 256U, srcBase + a0, 0, 1, 8, 0, 0); }
            dp += 512U;
        }
        set_flag(PIPE_MTE2, PIPE_V, iev);

        __ubuf__ int32_t *pDelta = reinterpret_cast<__ubuf__ int32_t *>(deltaB + (subOff >> 1));
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadd(perm0, baseEven, pDelta, 1, 1, 1, 1, 8, 8, 8);
        vsub(perm1, baseOdd,  pDelta, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vbrcb(exp0, reinterpret_cast<__ubuf__ uint32_t *>(perm0), 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(reinterpret_cast<__ubuf__ int32_t *>(exp0), reinterpret_cast<__ubuf__ int32_t *>(exp0), ramp256, 8, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);

        wait_flag(PIPE_MTE2, PIPE_V, iev);
        wait_flag(PIPE_MTE3, PIPE_V, oev);
        uint32_t srcAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(inBuf));
        uint8_t vgRpt = static_cast<uint8_t>(curPairs);
        vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 0U),   exp0, srcAddr, 16, 1, vgRpt);
        vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 256U), exp1, srcAddr, 16, 1, vgRpt);
        set_flag(PIPE_V, PIPE_MTE2, iev);
        set_flag(PIPE_V, PIPE_MTE3, oev);
        wait_flag(PIPE_V, PIPE_MTE3, oev);
        copy_ubuf_to_gm(outBase + ((startRow + static_cast<uint64_t>(HROWS + subOff)) << 8),
                        outBuf, 0, 1, static_cast<uint16_t>(curB << 3), 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, oev);
        inS = (inS + 1U) & 3U;
        outS ^= 1U;
    }

    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);

    if (hasOddTail) {
        uint64_t lastOutRow = startRow + static_cast<uint64_t>(eCount - 1U);
        uint64_t lastSrcRow = static_cast<uint32_t>(idxBaseGm[lastOutRow]);
        copy_gm_to_ubuf(inBase, srcBase + (lastSrcRow << 8), 0, 1, 8, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(outBase + (lastOutRow << 8), inBase, 0, 1, 8, 0, 0);
    }
}

}  // namespace gather_large_stream
