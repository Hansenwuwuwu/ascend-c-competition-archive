#pragma once

// Generic narrow-row UB-resident (8B) and small-medium L2 flat native-pair VMM (32B/64B/128B) kernels.
// Uses pure hardware-alignment, 16-bit stride-limit, and UB capacity boundaries with zero case lookup tables.

__aicore__ inline void CopyBytesGmToUbCompact(__ubuf__ uint8_t *dst, __gm__ uint8_t *src, uint32_t bytes) {
    if ((bytes & 31U) == 0U && (reinterpret_cast<uint64_t>(src) & 31ULL) == 0ULL) {
        copy_gm_to_ubuf((__ubuf__ void *)dst, (__gm__ void *)src, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b8(dst, src, 0, 1, bytes, 0, 0, 0, 0);
    }
}

__aicore__ inline void CopyBytesUbToGmCompact(__gm__ uint8_t *dst, __ubuf__ uint8_t *src, uint32_t bytes) {
    if ((bytes & 31U) == 0U && (reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL) {
        copy_ubuf_to_gm((__gm__ void *)dst, (__ubuf__ void *)src, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8(dst, src, 0, 1, bytes, 0, 0, 0, 0);
    }
}

// Generic single-load packed core range unpacker:
//   packedSmall: [11:0]=upc, [19:12]=rem, [27:20]=ru, [47:28]=E, [55:48]=usedCores
// Optional generic 3-wave wakeup waterfill for 24-AIV (12-group) launches when upc >= 32:
//   groups 0..3 (+1 unit = +8 rows), groups 4..7 (+0), groups 8..11 (-1 unit = -8 rows) -> exact sum conserved!
template <bool WAVE24_WATERFILL>
__aicore__ inline bool UnpackCoreRangeSmall(const __gm__ GatherCooTilingData *tp, uint64_t &startRow, uint32_t &eCount) {
    const uint64_t pk = tp->packedSmall;
    const uint32_t upc  = static_cast<uint32_t>(pk & 0xFFFULL);
    const uint32_t rem  = static_cast<uint32_t>((pk >> 12) & 0xFFULL);
    const uint32_t ru   = static_cast<uint32_t>((pk >> 20) & 0xFFULL);
    const uint32_t E    = static_cast<uint32_t>((pk >> 28) & 0xFFFFFULL);
    const uint32_t used = static_cast<uint32_t>((pk >> 48) & 0xFFULL);

    const uint32_t cid = static_cast<uint32_t>(get_block_idx());
    if (cid >= used || E == 0U) return false;

    uint32_t su = cid * upc + (cid < rem ? cid : rem);
    uint32_t mu = upc + (cid < rem ? 1U : 0U);
    if constexpr (WAVE24_WATERFILL) {
        if (used == 24U && upc >= 32U) {
            constexpr uint32_t D = 1U;
            const uint32_t g = cid >> 3;
            if (g == 0U) {
                su += cid * D;
                mu += D;
            } else if (g == 1U) {
                su += 8U * D;
            } else {
                su += (24U - cid) * D;
                mu -= D;
            }
        }
    }
    startRow = static_cast<uint64_t>(su) * static_cast<uint64_t>(ru);
    uint64_t endRow = startRow + static_cast<uint64_t>(mu) * static_cast<uint64_t>(ru);
    if (endRow > static_cast<uint64_t>(E)) endRow = static_cast<uint64_t>(E);
    if (endRow <= startRow) return false;
    eCount = static_cast<uint32_t>(endRow - startRow);
    return true;
}

// =========================================================================
// MODE 18: Ultra-Compact Zero-Loop 8B/row UB-Resident uint16 vgather (src_bytes <= 128KB, E % 64 == 0, bd <= 2)
//   - Replaces 1124B (3 blks, 6-stage dupRamp, icache_preload(3)) with ~450B (1-2 blks, 0 icache_preload).
//   - Single-shot bd=2: vshl(3) -> vbrcb(8x) -> vreducev2(even, 4x) -> vadd({0,2,4,6}) -> vgather<u16> -> MTE3.
// =========================================================================
__aicore__ inline void RunUb8BVgatherU32(GM_ADDR src, GM_ADDR index, GM_ADDR out, const __gm__ GatherCooTilingData *tp) {
    const uint64_t pk       = tp->packedSmall;
    const uint32_t M        = static_cast<uint32_t>(pk & 0xFFFFULL);
    const uint32_t eCount   = static_cast<uint32_t>((pk >> 16) & 0xFFFFULL);
    const uint64_t startRow = static_cast<uint64_t>(get_block_idx()) * static_cast<uint64_t>(eCount);

    constexpr uint32_t RAMP_ADDR = 0U;
    constexpr uint32_t IDX_ADDR  = 64U;
    constexpr uint32_t EXP_ADDR  = 1280U;
    constexpr uint32_t TMP_ADDR  = 5632U;
    constexpr uint32_t OUT_ADDR  = 14080U;
    constexpr uint32_t SRC_ADDR  = 16480U;

    __ubuf__ int32_t  *const rampPtr = reinterpret_cast<__ubuf__ int32_t  *>(RAMP_ADDR);
    __ubuf__ uint32_t *const idxPtr  = reinterpret_cast<__ubuf__ uint32_t *>(IDX_ADDR);
    __ubuf__ uint32_t *const expPtr  = reinterpret_cast<__ubuf__ uint32_t *>(EXP_ADDR);
    __ubuf__ uint32_t *const tmpPtr  = reinterpret_cast<__ubuf__ uint32_t *>(TMP_ADDR);
    __ubuf__ uint16_t *const outU16  = reinterpret_cast<__ubuf__ uint16_t *>(OUT_ADDR);
    __ubuf__ uint8_t  *const srcUb   = reinterpret_cast<__ubuf__ uint8_t  *>(SRC_ADDR);

    copy_gm_to_ubuf(idxPtr, reinterpret_cast<__gm__ int32_t *>(index) + startRow, 0, 1, static_cast<uint16_t>(eCount >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(srcUb, src, 0, 1, static_cast<uint16_t>(M >> 2), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    *reinterpret_cast<__ubuf__ uint64_t *>(rampPtr + 0) = 0x0000000200000000ULL;
    *reinterpret_cast<__ubuf__ uint64_t *>(rampPtr + 2) = 0x0000000600000004ULL;
    *reinterpret_cast<__ubuf__ uint64_t *>(rampPtr + 4) = 0x0000000200000000ULL;
    *reinterpret_cast<__ubuf__ uint64_t *>(rampPtr + 6) = 0x0000000600000004ULL;
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vshl(idxPtr, idxPtr, 3U, static_cast<uint8_t>((eCount + 63U) >> 6), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vbrcb(tmpPtr, idxPtr, 1, 8, static_cast<uint8_t>(eCount >> 3));
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(eCount << 3));
    vreducev2(expPtr, tmpPtr, tmpPtr, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    vadd(reinterpret_cast<__ubuf__ int32_t *>(expPtr),
         reinterpret_cast<__ubuf__ int32_t *>(expPtr),
         rampPtr, static_cast<uint8_t>(eCount >> 4), 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vgather(outU16, expPtr, SRC_ADDR, 8, static_cast<uint8_t>(eCount >> 5));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint8_t *>(out) + (startRow << 3), outU16, 0, 1, static_cast<uint16_t>(eCount >> 2), 0, 0);
}

// =========================================================================
// MODE 22: Ultra-Compact Zero-Loop 64B/row UB-Resident 2-Pass vgatherb (src_bytes <= 128KB, E <= 512, bd <= 2)
//   - Replaces 2180B (6 I-Cache blocks) generic MODE 3 fallback with ~300B (1 I-Cache block, 0 icache_preload).
//   - Single-shot bd=2: contiguous idx+src DMA -> vshl(6) -> 2x vgatherb(16, 2) -> 4KB-aligned MTE3 burst.
// =========================================================================
__aicore__ inline void RunUb64BCompact(GM_ADDR src, GM_ADDR index, GM_ADDR out, const __gm__ GatherCooTilingData *tp) {
    const uint64_t pk       = tp->packedSmall;
    const uint32_t M        = static_cast<uint32_t>(pk & 0xFFFFULL);
    const uint32_t eCount   = static_cast<uint32_t>((pk >> 16) & 0xFFFFULL);
    const uint64_t startRow = static_cast<uint64_t>(get_block_idx()) * static_cast<uint64_t>(eCount);

    constexpr uint32_t IDX_ADDR = 0U;
    constexpr uint32_t SRC_ADDR = 1120U;
    constexpr uint32_t OUT_ADDR = 132512U;

    __ubuf__ uint32_t *const idxPtr = reinterpret_cast<__ubuf__ uint32_t *>(IDX_ADDR);
    __ubuf__ uint8_t  *const srcUb  = reinterpret_cast<__ubuf__ uint8_t  *>(SRC_ADDR);
    __ubuf__ uint8_t  *const outUb  = reinterpret_cast<__ubuf__ uint8_t  *>(OUT_ADDR);

    copy_gm_to_ubuf(idxPtr, reinterpret_cast<__gm__ int32_t *>(index) + startRow, 0, 1, static_cast<uint16_t>(eCount >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(srcUb, src, 0, 1, static_cast<uint16_t>(M << 1), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vshl(idxPtr, idxPtr, 6U, static_cast<uint8_t>((eCount + 63U) >> 6), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    const uint8_t rpt = static_cast<uint8_t>(eCount >> 3);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outUb),       idxPtr, SRC_ADDR,       16, 2, rpt);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outUb + 32U), idxPtr, SRC_ADDR + 32U, 16, 2, rpt);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint8_t *>(out) + (startRow << 6), outUb, 0, 1, static_cast<uint16_t>(eCount << 1), 0, 0);
}

// =========================================================================
// Shared Compact Cold Duplicate-Pair Fallbacks (a == b) for Small-Medium L2 VMM
// =========================================================================
template <uint32_t ROW_B, uint16_t R_BLK, bool USE_ALIGN>
__aicore__ inline void EmitPair2Cold(__ubuf__ uint8_t *dp, __gm__ uint8_t *srcBase,
                                     uint32_t a0, uint32_t g0, uint32_t a1, uint32_t g1) {
    constexpr uint32_t P = ROW_B << 1;
    if constexpr (USE_ALIGN) {
        if (static_cast<int32_t>(g0) >= 0) copy_gm_to_ubuf_align_b8(dp, srcBase + a0, 0, 2, ROW_B, 0, 0, g0, 0);
        else { copy_gm_to_ubuf(dp, srcBase + a0, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp + ROW_B, srcBase + a0, 0, 1, R_BLK, 0, 0); }
        if (static_cast<int32_t>(g1) >= 0) copy_gm_to_ubuf_align_b8(dp + P, srcBase + a1, 0, 2, ROW_B, 0, 0, g1, 0);
        else { copy_gm_to_ubuf(dp + P, srcBase + a1, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp + P + ROW_B, srcBase + a1, 0, 1, R_BLK, 0, 0); }
    } else {
        if (static_cast<int32_t>(g0) >= 0) copy_gm_to_ubuf(dp, srcBase + a0, 0, 2, R_BLK, static_cast<uint16_t>(g0), 0);
        else { copy_gm_to_ubuf(dp, srcBase + a0, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp + ROW_B, srcBase + a0, 0, 1, R_BLK, 0, 0); }
        if (static_cast<int32_t>(g1) >= 0) copy_gm_to_ubuf(dp + P, srcBase + a1, 0, 2, R_BLK, static_cast<uint16_t>(g1), 0);
        else { copy_gm_to_ubuf(dp + P, srcBase + a1, 0, 1, R_BLK, 0, 0); copy_gm_to_ubuf(dp + P + ROW_B, srcBase + a1, 0, 1, R_BLK, 0, 0); }
    }
}

template <uint32_t ROW_B, uint16_t R_BLK, bool USE_ALIGN>
__aicore__ inline void EmitPair4Cold(__ubuf__ uint8_t *dp, __gm__ uint8_t *srcBase,
                                     uint32_t a0, uint32_t g0, uint32_t a1, uint32_t g1,
                                     uint32_t a2, uint32_t g2, uint32_t a3, uint32_t g3) {
    constexpr uint32_t P = ROW_B << 1;
    uint32_t as[4] = {a0, a1, a2, a3};
    uint32_t gs[4] = {g0, g1, g2, g3};
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < 4U; ++i) {
        if (static_cast<int32_t>(gs[i]) >= 0) {
            if constexpr (USE_ALIGN) copy_gm_to_ubuf_align_b8(dp + i * P, srcBase + as[i], 0, 2, ROW_B, 0, 0, gs[i], 0);
            else copy_gm_to_ubuf(dp + i * P, srcBase + as[i], 0, 2, R_BLK, static_cast<uint16_t>(gs[i]), 0);
        } else {
            copy_gm_to_ubuf(dp + i * P,         srcBase + as[i], 0, 1, R_BLK, 0, 0);
            copy_gm_to_ubuf(dp + i * P + ROW_B, srcBase + as[i], 0, 1, R_BLK, 0, 0);
        }
    }
}

// =========================================================================
// MODE 19 (32B): Contiguous True-ZB Flat Tapered align_b8 Pair VMM @ bd=24
//   - Uniform bd=24 split (86 cmds/core vs 120 baseline), branchless 0.50 cmd/row Stage 0
//     (HROWS=48) + tapered 4x48 flat no-reuse pipeline + contiguous MTE3 output bursts.
// =========================================================================
template <uint32_t ROW_B, uint32_t ROW_SH, uint16_t R_BLK, bool USE_ALIGN, uint32_t HROWS_DEF, uint32_t BATCH, uint32_t FLAT_STAGES>
__aicore__ inline void RunMedFlatTzbVmm(GM_ADDR src, GM_ADDR index, GM_ADDR out, const __gm__ GatherCooTilingData *tp) {
    icache_preload(4);
    uint64_t startRow = 0ULL;
    uint32_t eCount = 0U;
    if (!UnpackCoreRangeSmall<false>(tp, startRow, eCount)) return;

    __gm__ uint8_t *const srcBase   = reinterpret_cast<__gm__ uint8_t *>(src);
    __gm__ int32_t *const idxBaseGm = reinterpret_cast<__gm__ int32_t *>(index);
    __gm__ uint8_t *const outBase   = reinterpret_cast<__gm__ uint8_t *>(out);

    const uint32_t evenRows   = eCount & ~1U;
    const bool     hasTailRow = ((eCount & 1U) != 0U);
    const uint32_t hRows      = (evenRows >= (HROWS_DEF + 16U)) ? HROWS_DEF : 0U;
    const uint32_t remRows    = evenRows - hRows;

    constexpr uint32_t PAIR_B     = ROW_B << 1;
    constexpr uint16_t VG_RPT     = static_cast<uint16_t>(16U * R_BLK);
    constexpr uint8_t  VG_BLK     = static_cast<uint8_t>(2U * R_BLK);
    constexpr uint32_t MAX_PAIRS  = FLAT_STAGES * (BATCH >> 1);
    constexpr uint32_t META_BYTES = (((MAX_PAIRS + 63U) >> 6) << 8);
    constexpr uint32_t VEC_BASE   = META_BYTES * 3U;
    constexpr uint32_t IN_BASE    = VEC_BASE + 1280U;
    constexpr uint32_t SSTR       = BATCH * ROW_B + 160U;
    constexpr uint32_t SSTR0      = HROWS_DEF * ROW_B + 160U;
    constexpr uint32_t RAW_BYTES  = (((FLAT_STAGES * BATCH * 4U) + 255U) >> 8) << 8;

    __ubuf__ uint32_t *const minOff    = reinterpret_cast<__ubuf__ uint32_t *>(0U);
    __ubuf__ uint32_t *const gapArr    = reinterpret_cast<__ubuf__ uint32_t *>(META_BYTES);
    __ubuf__ uint32_t *const deltaB    = reinterpret_cast<__ubuf__ uint32_t *>(META_BYTES * 2U);
    __ubuf__ int32_t  *const baseE     = reinterpret_cast<__ubuf__ int32_t  *>(VEC_BASE);
    __ubuf__ int32_t  *const baseO     = reinterpret_cast<__ubuf__ int32_t  *>(VEC_BASE + 256U);
    __ubuf__ int32_t  *const perm0     = reinterpret_cast<__ubuf__ int32_t  *>(VEC_BASE + 512U);
    __ubuf__ int32_t  *const perm1     = reinterpret_cast<__ubuf__ int32_t  *>(VEC_BASE + 768U);
    __ubuf__ uint32_t *const delta0    = reinterpret_cast<__ubuf__ uint32_t *>(VEC_BASE + 1024U);
    __ubuf__ uint8_t  *const inBase    = reinterpret_cast<__ubuf__ uint8_t  *>(IN_BASE);
    __ubuf__ uint8_t  *const outBaseUb = inBase + FLAT_STAGES * SSTR;
    __ubuf__ uint8_t  *const hIn       = outBaseUb + FLAT_STAGES * SSTR;
    __ubuf__ uint8_t  *const hOut      = hIn + SSTR0;

    __ubuf__ uint32_t *const rawIdx    = reinterpret_cast<__ubuf__ uint32_t *>(IN_BASE);
    __ubuf__ int32_t  *const evenBuf   = reinterpret_cast<__ubuf__ int32_t  *>(IN_BASE + RAW_BYTES);
    __ubuf__ int32_t  *const oddBuf    = reinterpret_cast<__ubuf__ int32_t  *>(IN_BASE + RAW_BYTES + META_BYTES);

    if (remRows > 0U) {
        const uint32_t nPairs = remRows >> 1;
        const uint8_t  pRpts  = static_cast<uint8_t>((nPairs + 63U) >> 6);
        __gm__ int32_t *const p0 = idxBaseGm + startRow;

        if (hRows > 0U) {
            __gm__ uint64_t *const pPre = reinterpret_cast<__gm__ uint64_t *>(reinterpret_cast<uint64_t>(p0) & ~63ULL);
            for (uint32_t d = 0U; d < hRows * 4U; d += 64U) dc_preload(pPre, d);
        }

        __gm__ int32_t *const loadGm = p0 + hRows;
        if ((reinterpret_cast<uint64_t>(loadGm) & 31ULL) == 0ULL && ((remRows & 7U) == 0U)) {
            copy_gm_to_ubuf(rawIdx, loadGm, 0, 1, static_cast<uint16_t>(remRows >> 3), 0, 0);
        } else {
            CopyIdxGmToUb(reinterpret_cast<__ubuf__ int32_t *>(rawIdx), loadGm, remRows);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

        *reinterpret_cast<__ubuf__ uint64_t *>(baseE + 0) = (static_cast<uint64_t>(PAIR_B * 1U) << 32) | static_cast<uint64_t>(PAIR_B * 0U);
        *reinterpret_cast<__ubuf__ uint64_t *>(baseE + 2) = (static_cast<uint64_t>(PAIR_B * 3U) << 32) | static_cast<uint64_t>(PAIR_B * 2U);
        *reinterpret_cast<__ubuf__ uint64_t *>(baseE + 4) = (static_cast<uint64_t>(PAIR_B * 5U) << 32) | static_cast<uint64_t>(PAIR_B * 4U);
        *reinterpret_cast<__ubuf__ uint64_t *>(baseE + 6) = (static_cast<uint64_t>(PAIR_B * 7U) << 32) | static_cast<uint64_t>(PAIR_B * 6U);
        set_flag(PIPE_S, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
        set_mask_norm();
        set_vector_mask(0ULL, 0xFFULL);
        vadds(baseE + 8,  baseE, static_cast<int32_t>(PAIR_B * 8U),  1, 1, 1, 8, 8);
        vadds(baseE + 16, baseE, static_cast<int32_t>(PAIR_B * 16U), 1, 1, 1, 8, 8);
        vadds(baseE + 24, baseE, static_cast<int32_t>(PAIR_B * 24U), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(baseO, baseE, static_cast<int32_t>(ROW_B), 1, 1, 1, 8, 8);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(remRows));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(evenBuf), rawIdx, rawIdx, 1, 1, 1, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(oddBuf),  rawIdx, rawIdx, 1, 1, 2, 8, 8);
        pipe_barrier(PIPE_V);
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vmin(reinterpret_cast<__ubuf__ int32_t *>(minOff), evenBuf, oddBuf, pRpts, 1, 1, 1, 8, 8, 8);
        vmax(reinterpret_cast<__ubuf__ int32_t *>(gapArr), evenBuf, oddBuf, pRpts, 1, 1, 1, 8, 8, 8);
        vsub(reinterpret_cast<__ubuf__ int32_t *>(deltaB), oddBuf,  evenBuf, pRpts, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(reinterpret_cast<__ubuf__ int32_t *>(gapArr), reinterpret_cast<__ubuf__ int32_t *>(gapArr),
             reinterpret_cast<__ubuf__ int32_t *>(minOff), pRpts, 1, 1, 1, 8, 8, 8);
        vshr(deltaB, deltaB, 31U, pRpts, 1, 1, 8, 8, false);
        pipe_barrier(PIPE_V);
        vshl(minOff, minOff, ROW_SH, pRpts, 1, 1, 8, 8);
        if constexpr (USE_ALIGN) {
            vshl(gapArr, gapArr, ROW_SH, pRpts, 1, 1, 8, 8);
        } else if constexpr (ROW_SH > 5U) {
            vshl(gapArr, gapArr, ROW_SH - 5U, pRpts, 1, 1, 8, 8);
        }
        vshl(deltaB, deltaB, ROW_SH, pRpts, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(gapArr), reinterpret_cast<__ubuf__ int32_t *>(gapArr),
              USE_ALIGN ? -static_cast<int32_t>(ROW_B) : -static_cast<int32_t>(R_BLK), pRpts, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

        if (hRows > 0U) {
            __ubuf__ uint8_t  *dp0   = hIn;
            __ubuf__ uint64_t *d0u64 = reinterpret_cast<__ubuf__ uint64_t *>(delta0);
            constexpr uint32_t H_Q = HROWS_DEF >> 2;
            #pragma clang loop unroll(disable)
            for (uint32_t k = 0U; k < H_Q; ++k) {
                uint32_t x0 = static_cast<uint32_t>(p0[k * 4U + 0U]), y0 = static_cast<uint32_t>(p0[k * 4U + 1U]);
                uint32_t x1 = static_cast<uint32_t>(p0[k * 4U + 2U]), y1 = static_cast<uint32_t>(p0[k * 4U + 3U]);
                uint32_t lo0 = (x0 < y0) ? x0 : y0, hi0 = (x0 < y0) ? y0 : x0;
                uint32_t lo1 = (x1 < y1) ? x1 : y1, hi1 = (x1 < y1) ? y1 : x1;
                uint32_t g0 = USE_ALIGN ? (((hi0 - lo0) << ROW_SH) - ROW_B) : (((hi0 - lo0) << (ROW_SH - 5U)) - R_BLK);
                uint32_t g1 = USE_ALIGN ? (((hi1 - lo1) << ROW_SH) - ROW_B) : (((hi1 - lo1) << (ROW_SH - 5U)) - R_BLK);
                uint32_t sw0 = (y0 < x0) ? ROW_B : 0U, sw1 = (y1 < x1) ? ROW_B : 0U;
                d0u64[k] = static_cast<uint64_t>(sw0) | (static_cast<uint64_t>(sw1) << 32);
                uint32_t a0 = lo0 << ROW_SH, a1 = lo1 << ROW_SH;
                if (__builtin_expect(static_cast<int32_t>(g0 | g1) >= 0, 1)) {
                    if constexpr (USE_ALIGN) {
                        copy_gm_to_ubuf_align_b8(dp0,          srcBase + a0, 0, 2, ROW_B, 0, 0, g0, 0);
                        copy_gm_to_ubuf_align_b8(dp0 + PAIR_B, srcBase + a1, 0, 2, ROW_B, 0, 0, g1, 0);
                    } else {
                        copy_gm_to_ubuf(dp0,          srcBase + a0, 0, 2, R_BLK, static_cast<uint16_t>(g0), 0);
                        copy_gm_to_ubuf(dp0 + PAIR_B, srcBase + a1, 0, 2, R_BLK, static_cast<uint16_t>(g1), 0);
                    }
                } else {
                    EmitPair2Cold<ROW_B, R_BLK, USE_ALIGN>(dp0, srcBase, a0, g0, a1, g1);
                }
                dp0 += (PAIR_B << 1);
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            vadd(perm0, baseE, reinterpret_cast<__ubuf__ int32_t *>(delta0), 1, 1, 1, 1, 8, 8, 8);
            vsub(perm1, baseO, reinterpret_cast<__ubuf__ int32_t *>(delta0), 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            const uint32_t hInAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(hIn));
            constexpr uint8_t H_VG = static_cast<uint8_t>(HROWS_DEF >> 4);
            #pragma unroll
            for (uint32_t b = 0U; b < R_BLK; ++b) {
                vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(hOut + (b << 5)),
                         reinterpret_cast<__ubuf__ uint32_t *>(perm0), hInAddr + (b << 5), VG_RPT, VG_BLK, H_VG);
            }
            #pragma unroll
            for (uint32_t b = 0U; b < R_BLK; ++b) {
                vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(hOut + ROW_B + (b << 5)),
                         reinterpret_cast<__ubuf__ uint32_t *>(perm1), hInAddr + (b << 5), VG_RPT, VG_BLK, H_VG);
            }
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(outBase + (startRow << ROW_SH), hOut, 0, 1, static_cast<uint16_t>(hRows * R_BLK), 0, 0);
        }

        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

        const event_t evs[5] = {EVENT_ID1, EVENT_ID2, EVENT_ID3, EVENT_ID4, EVENT_ID5};
        uint32_t st = 0U;
        #pragma clang loop unroll(disable)
        for (uint32_t subOff = 0U; subOff < remRows; subOff += BATCH) {
            uint32_t curB = remRows - subOff;
            if (curB > BATCH) curB = BATCH;
            const uint32_t curPairs = curB >> 1;
            __ubuf__ uint8_t  *const inBuf  = inBase + st * SSTR;
            __ubuf__ uint8_t  *const outBuf = outBaseUb + st * SSTR;
            __ubuf__ uint8_t  *dp           = inBuf;
            __ubuf__ uint32_t *pm           = minOff + (subOff >> 1);
            __ubuf__ uint32_t *pg           = gapArr + (subOff >> 1);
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
                    if constexpr (USE_ALIGN) {
                        copy_gm_to_ubuf_align_b8(dp,              srcBase + a0, 0, 2, ROW_B, 0, 0, d0, 0);
                        copy_gm_to_ubuf_align_b8(dp + PAIR_B,     srcBase + a1, 0, 2, ROW_B, 0, 0, d1, 0);
                        copy_gm_to_ubuf_align_b8(dp + PAIR_B * 2, srcBase + a2, 0, 2, ROW_B, 0, 0, d2, 0);
                        copy_gm_to_ubuf_align_b8(dp + PAIR_B * 3, srcBase + a3, 0, 2, ROW_B, 0, 0, d3, 0);
                    } else {
                        copy_gm_to_ubuf(dp,              srcBase + a0, 0, 2, R_BLK, static_cast<uint16_t>(d0), 0);
                        copy_gm_to_ubuf(dp + PAIR_B,     srcBase + a1, 0, 2, R_BLK, static_cast<uint16_t>(d1), 0);
                        copy_gm_to_ubuf(dp + PAIR_B * 2, srcBase + a2, 0, 2, R_BLK, static_cast<uint16_t>(d2), 0);
                        copy_gm_to_ubuf(dp + PAIR_B * 3, srcBase + a3, 0, 2, R_BLK, static_cast<uint16_t>(d3), 0);
                    }
                } else {
                    EmitPair4Cold<ROW_B, R_BLK, USE_ALIGN>(dp, srcBase, a0, d0, a1, d1, a2, d2, a3, d3);
                }
                dp += (PAIR_B << 2);
            }
            for (; p < curPairs; ++p) {
                uint32_t a0 = pm[p], d0 = pg[p];
                if (__builtin_expect(static_cast<int32_t>(d0) >= 0, 1)) {
                    if constexpr (USE_ALIGN) copy_gm_to_ubuf_align_b8(dp, srcBase + a0, 0, 2, ROW_B, 0, 0, d0, 0);
                    else copy_gm_to_ubuf(dp, srcBase + a0, 0, 2, R_BLK, static_cast<uint16_t>(d0), 0);
                } else {
                    copy_gm_to_ubuf(dp, srcBase + a0, 0, 1, R_BLK, 0, 0);
                    copy_gm_to_ubuf(dp + ROW_B, srcBase + a0, 0, 1, R_BLK, 0, 0);
                }
                dp += PAIR_B;
            }
            const event_t ev = evs[st];
            set_flag(PIPE_MTE2, PIPE_V, ev);
            __ubuf__ int32_t *const pDelta = reinterpret_cast<__ubuf__ int32_t *>(deltaB + (subOff >> 1));
            vadd(perm0, baseE, pDelta, 1, 1, 1, 1, 8, 8, 8);
            vsub(perm1, baseO, pDelta, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            wait_flag(PIPE_MTE2, PIPE_V, ev);
            const uint32_t inAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(inBuf));
            const uint8_t  vgRpt  = static_cast<uint8_t>((curPairs + 7U) >> 3);
            #pragma unroll
            for (uint32_t b = 0U; b < R_BLK; ++b) {
                vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + (b << 5)),
                         reinterpret_cast<__ubuf__ uint32_t *>(perm0), inAddr + (b << 5), VG_RPT, VG_BLK, vgRpt);
            }
            #pragma unroll
            for (uint32_t b = 0U; b < R_BLK; ++b) {
                vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + ROW_B + (b << 5)),
                         reinterpret_cast<__ubuf__ uint32_t *>(perm1), inAddr + (b << 5), VG_RPT, VG_BLK, vgRpt);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            copy_ubuf_to_gm(outBase + ((startRow + static_cast<uint64_t>(hRows + subOff)) << ROW_SH),
                            outBuf, 0, 1, static_cast<uint16_t>(curB * R_BLK), 0, 0);
            ++st;
        }
    }

    if (hasTailRow) {
        pipe_barrier(PIPE_ALL);
        uint64_t rLast = static_cast<uint32_t>(idxBaseGm[startRow + static_cast<uint64_t>(evenRows)]);
        copy_gm_to_ubuf(hIn, srcBase + (rLast << ROW_SH), 0, 1, R_BLK, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID6);
        copy_ubuf_to_gm(outBase + ((startRow + static_cast<uint64_t>(evenRows)) << ROW_SH), hIn, 0, 1, R_BLK, 0, 0);
    }
}

// =========================================================================
// MODE 20 (64B): Generic 1KB-Striped True-ZB Tapered 4-Stage align_b8 Pair VMM @ bd=20
//   - 1KB (16-row) L2-coprime output striping + branchless 0.50 cmd/row Stage 0 (106 cmds/core)
//     + tapered 4-stage flat no-reuse pipeline; compact <= 2048B (100% covered by icache_preload(4)).
// =========================================================================
__aicore__ inline void RunMedStriped64Align4Stage(GM_ADDR src, GM_ADDR index, GM_ADDR out, const __gm__ GatherCooTilingData *tp) {
    icache_preload(4);
    const uint64_t pk   = tp->packedSmall;
    const uint32_t upc  = static_cast<uint32_t>(pk & 0xFFFULL);
    const uint32_t rem  = static_cast<uint32_t>((pk >> 12) & 0xFFULL);
    const uint32_t used = static_cast<uint32_t>((pk >> 48) & 0xFFULL);
    const uint32_t cid  = static_cast<uint32_t>(get_block_idx());
    if (cid >= used) return;

    const uint32_t tiles = upc + (cid < rem ? 1U : 0U);
    if (tiles < 5U) return;
    const uint32_t remTiles    = tiles - 4U;
    const uint32_t tileStepU64 = used * 8U;
    const uint16_t idxGapBlk   = static_cast<uint16_t>((used - 1U) * 2U);
    const uint16_t outGapBlk   = static_cast<uint16_t>((used - 1U) * 32U);
    const uint64_t outRowStepB = static_cast<uint64_t>(used) << 10;

    __gm__ uint8_t *const srcBase = reinterpret_cast<__gm__ uint8_t *>(src);
    __gm__ int32_t *const idxBase = reinterpret_cast<__gm__ int32_t *>(index);
    __gm__ uint8_t *const dest    = reinterpret_cast<__gm__ uint8_t *>(out) + (static_cast<uint64_t>(cid) << 10);

    __ubuf__ uint32_t *const rawIdx  = reinterpret_cast<__ubuf__ uint32_t *>(0U);
    __ubuf__ int32_t  *const evenBuf = reinterpret_cast<__ubuf__ int32_t  *>(1024U);
    __ubuf__ int32_t  *const oddBuf  = reinterpret_cast<__ubuf__ int32_t  *>(1536U);
    __ubuf__ uint32_t *const minOff  = reinterpret_cast<__ubuf__ uint32_t *>(2048U);
    __ubuf__ uint32_t *const byteGap = reinterpret_cast<__ubuf__ uint32_t *>(2560U);
    __ubuf__ uint32_t *const deltaB  = reinterpret_cast<__ubuf__ uint32_t *>(3072U);
    __ubuf__ int32_t  *const baseE   = reinterpret_cast<__ubuf__ int32_t  *>(3584U);
    __ubuf__ int32_t  *const baseO   = reinterpret_cast<__ubuf__ int32_t  *>(4096U);
    __ubuf__ int32_t  *const perm0   = reinterpret_cast<__ubuf__ int32_t  *>(4608U);
    __ubuf__ int32_t  *const perm1   = reinterpret_cast<__ubuf__ int32_t  *>(5120U);
    __ubuf__ uint32_t *const delta0  = reinterpret_cast<__ubuf__ uint32_t *>(5632U);
    constexpr uint32_t SSTR0 = 4096U + 160U;
    constexpr uint32_t SSTR  = 3072U + 160U;
    __ubuf__ uint8_t *const in0  = reinterpret_cast<__ubuf__ uint8_t *>(6144U);
    __ubuf__ uint8_t *const out0 = in0 + SSTR0;
    __ubuf__ uint8_t *const in1  = out0 + SSTR0;
    __ubuf__ uint8_t *const out1 = in1 + 4U * SSTR;

    __gm__ int32_t *const idx0 = idxBase + (cid << 4);
    __gm__ uint64_t *const pPre = reinterpret_cast<__gm__ uint64_t *>(reinterpret_cast<uint64_t>(idx0) & ~63ULL);
    dc_preload(pPre, 0U);
    dc_preload(pPre + tileStepU64, 0U);
    dc_preload(pPre + tileStepU64 * 2U, 0U);
    dc_preload(pPre + tileStepU64 * 3U, 0U);
    copy_gm_to_ubuf(rawIdx, idxBase + (cid << 4) + 4U * used * 16U, 0, static_cast<uint16_t>(remTiles), 2, idxGapBlk, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

    *reinterpret_cast<__ubuf__ uint64_t *>(baseE + 0) = 0x0000008000000000ULL;
    *reinterpret_cast<__ubuf__ uint64_t *>(baseE + 2) = 0x0000018000000100ULL;
    *reinterpret_cast<__ubuf__ uint64_t *>(baseE + 4) = 0x0000028000000200ULL;
    *reinterpret_cast<__ubuf__ uint64_t *>(baseE + 6) = 0x0000038000000300ULL;
    set_flag(PIPE_S, PIPE_V, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFULL);
    vadds(baseE + 8,  baseE, 1024, 1, 1, 1, 8, 8);
    vadds(baseE + 16, baseE, 2048, 1, 1, 1, 8, 8);
    vadds(baseE + 24, baseE, 3072, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(baseO, baseE, 64, 1, 1, 1, 8, 8);

    const uint8_t pRpts = static_cast<uint8_t>(((remTiles << 3) + 63U) >> 6);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(remTiles << 4));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(evenBuf), rawIdx, rawIdx, 1, 1, 1, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(oddBuf),  rawIdx, rawIdx, 1, 1, 2, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vmin(reinterpret_cast<__ubuf__ int32_t *>(minOff),  evenBuf, oddBuf, pRpts, 1, 1, 1, 8, 8, 8);
    vmax(reinterpret_cast<__ubuf__ int32_t *>(byteGap), evenBuf, oddBuf, pRpts, 1, 1, 1, 8, 8, 8);
    vsub(reinterpret_cast<__ubuf__ int32_t *>(deltaB),  oddBuf,  evenBuf, pRpts, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(reinterpret_cast<__ubuf__ int32_t *>(byteGap), reinterpret_cast<__ubuf__ int32_t *>(byteGap),
         reinterpret_cast<__ubuf__ int32_t *>(minOff), pRpts, 1, 1, 1, 8, 8, 8);
    vshr(deltaB, deltaB, 31U, pRpts, 1, 1, 8, 8, false);
    pipe_barrier(PIPE_V);
    vshl(minOff,  minOff,  6U, pRpts, 1, 1, 8, 8);
    vshl(byteGap, byteGap, 6U, pRpts, 1, 1, 8, 8);
    vshl(deltaB,  deltaB,  6U, pRpts, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(byteGap), reinterpret_cast<__ubuf__ int32_t *>(byteGap), -64, pRpts, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);

    __ubuf__ uint8_t  *dp0   = in0;
    __ubuf__ uint64_t *d0u64 = reinterpret_cast<__ubuf__ uint64_t *>(delta0);
    const uint32_t tileStepI32 = used << 4;
    #pragma clang loop unroll(disable)
    for (uint32_t k = 0U; k < 16U; ++k) {
        __gm__ int32_t *pt = idx0 + (k >> 2) * tileStepI32 + ((k & 3U) << 2);
        uint32_t x0 = static_cast<uint32_t>(pt[0]), y0 = static_cast<uint32_t>(pt[1]);
        uint32_t x1 = static_cast<uint32_t>(pt[2]), y1 = static_cast<uint32_t>(pt[3]);
        uint32_t lo0 = (x0 < y0) ? x0 : y0, hi0 = (x0 < y0) ? y0 : x0;
        uint32_t lo1 = (x1 < y1) ? x1 : y1, hi1 = (x1 < y1) ? y1 : x1;
        uint32_t g0 = ((hi0 - lo0) << 6) - 64U, g1 = ((hi1 - lo1) << 6) - 64U;
        uint32_t sw0 = (y0 < x0) ? 64U : 0U, sw1 = (y1 < x1) ? 64U : 0U;
        d0u64[k] = static_cast<uint64_t>(sw0) | (static_cast<uint64_t>(sw1) << 32);
        uint32_t a0 = lo0 << 6, a1 = lo1 << 6;
        if (__builtin_expect(static_cast<int32_t>(g0 | g1) >= 0, 1)) {
            copy_gm_to_ubuf_align_b8(dp0,        srcBase + a0, 0, 2, 64, 0, 0, g0, 0);
            copy_gm_to_ubuf_align_b8(dp0 + 128U, srcBase + a1, 0, 2, 64, 0, 0, g1, 0);
        } else {
            EmitPair2Cold<64U, 2U, true>(dp0, srcBase, a0, g0, a1, g1);
        }
        dp0 += 256U;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    vadd(perm0, baseE, reinterpret_cast<__ubuf__ int32_t *>(delta0), 1, 1, 1, 1, 8, 8, 8);
    vsub(perm1, baseO, reinterpret_cast<__ubuf__ int32_t *>(delta0), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    const uint32_t in0Addr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(in0));
    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(out0 + 0U),  reinterpret_cast<__ubuf__ uint32_t *>(perm0), in0Addr + 0U,  32, 4, 4);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(out0 + 32U), reinterpret_cast<__ubuf__ uint32_t *>(perm0), in0Addr + 32U, 32, 4, 4);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(out0 + 64U), reinterpret_cast<__ubuf__ uint32_t *>(perm1), in0Addr + 0U,  32, 4, 4);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(out0 + 96U), reinterpret_cast<__ubuf__ uint32_t *>(perm1), in0Addr + 32U, 32, 4, 4);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(dest, out0, 0, 4, 32, 0, outGapBlk);

    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    const event_t evs[4] = {EVENT_ID1, EVENT_ID2, EVENT_ID3, EVENT_ID4};
    uint32_t doneT = 0U;
    uint32_t s = 0U;
    #pragma clang loop unroll(disable)
    while (doneT < remTiles) {
        uint32_t gt = remTiles - doneT;
        if (gt > 3U) gt = 3U;
        uint32_t gp = gt << 3;
        __ubuf__ uint8_t  *inBuf  = in1 + s * SSTR;
        __ubuf__ uint8_t  *outBuf = out1 + s * SSTR;
        __ubuf__ uint8_t  *dp     = inBuf;
        __ubuf__ uint32_t *pm     = minOff + (doneT << 3);
        __ubuf__ uint32_t *pg     = byteGap + (doneT << 3);
        for (uint32_t p = 0U; p < gp; p += 4U) {
            uint64_t m01 = *reinterpret_cast<__ubuf__ uint64_t *>(pm + p);
            uint64_t g01 = *reinterpret_cast<__ubuf__ uint64_t *>(pg + p);
            uint64_t m23 = *reinterpret_cast<__ubuf__ uint64_t *>(pm + p + 2U);
            uint64_t g23 = *reinterpret_cast<__ubuf__ uint64_t *>(pg + p + 2U);
            uint32_t a0 = static_cast<uint32_t>(m01), a1 = static_cast<uint32_t>(m01 >> 32);
            uint32_t d0 = static_cast<uint32_t>(g01), d1 = static_cast<uint32_t>(g01 >> 32);
            uint32_t a2 = static_cast<uint32_t>(m23), a3 = static_cast<uint32_t>(m23 >> 32);
            uint32_t d2 = static_cast<uint32_t>(g23), d3 = static_cast<uint32_t>(g23 >> 32);
            if (__builtin_expect(static_cast<int32_t>(d0 | d1 | d2 | d3) >= 0, 1)) {
                copy_gm_to_ubuf_align_b8(dp,        srcBase + a0, 0, 2, 64, 0, 0, d0, 0);
                copy_gm_to_ubuf_align_b8(dp + 128U, srcBase + a1, 0, 2, 64, 0, 0, d1, 0);
                copy_gm_to_ubuf_align_b8(dp + 256U, srcBase + a2, 0, 2, 64, 0, 0, d2, 0);
                copy_gm_to_ubuf_align_b8(dp + 384U, srcBase + a3, 0, 2, 64, 0, 0, d3, 0);
            } else {
                EmitPair4Cold<64U, 2U, true>(dp, srcBase, a0, d0, a1, d1, a2, d2, a3, d3);
            }
            dp += 512U;
        }
        event_t ev = evs[s];
        set_flag(PIPE_MTE2, PIPE_V, ev);
        __ubuf__ int32_t *pDelta = reinterpret_cast<__ubuf__ int32_t *>(deltaB + (doneT << 3));
        vadd(perm0, baseE, pDelta, 1, 1, 1, 1, 8, 8, 8);
        vsub(perm1, baseO, pDelta, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        const uint32_t inAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(inBuf));
        const uint8_t  vgRpt  = static_cast<uint8_t>(gt);
        vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 0U),  reinterpret_cast<__ubuf__ uint32_t *>(perm0), inAddr + 0U,  32, 4, vgRpt);
        vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 32U), reinterpret_cast<__ubuf__ uint32_t *>(perm0), inAddr + 32U, 32, 4, vgRpt);
        vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 64U), reinterpret_cast<__ubuf__ uint32_t *>(perm1), inAddr + 0U,  32, 4, vgRpt);
        vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf + 96U), reinterpret_cast<__ubuf__ uint32_t *>(perm1), inAddr + 32U, 32, 4, vgRpt);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(dest + (4ULL + static_cast<uint64_t>(doneT)) * outRowStepB, outBuf, 0, static_cast<uint16_t>(gt), 32, 0, outGapBlk);
        doneT += gt;
        ++s;
    }
}

// =========================================================================
// MODE 21 (128B): Uniform 0-Bank Single-Call vgatherb + 4-in/3-out 10KB Native-Pair VMM Ring
//   - Strictly uniform bd=24 split (zero heavy-core wakeup placement tax, max 344 cmds/core).
//   - Single 0-bank vgatherb(dstRpt=8, dstBlk=1, curPairs) via vbrcb + masked lane-merge + ramp128.
//   - Decoupled 4-in / 3-out 10KB ring (BATCH=80, 40 pairs/slot) + branchless HROWS=32 head burst.
// =========================================================================
__aicore__ inline void RunMed128ZeroBankRing(GM_ADDR src, GM_ADDR index, GM_ADDR out, const __gm__ GatherCooTilingData *tp) {
    icache_preload(5);
    uint64_t startRow = 0ULL;
    uint32_t eCount = 0U;
    if (!UnpackCoreRangeSmall<false>(tp, startRow, eCount)) return;

    __gm__ uint8_t *const srcBase   = reinterpret_cast<__gm__ uint8_t *>(src);
    __gm__ int32_t *const idxBaseGm = reinterpret_cast<__gm__ int32_t *>(index);
    __gm__ uint8_t *const outBase   = reinterpret_cast<__gm__ uint8_t *>(out);

    constexpr uint32_t BATCH       = 80U;
    constexpr uint32_t HROWS_DEF   = 32U;
    constexpr uint32_t N_IN        = 4U;
    constexpr uint32_t N_OUT       = 3U;
    constexpr uint32_t SLOT_STRIDE = BATCH * 128U + 160U;  // 10,400 B
    constexpr uint32_t META_BYTES  = 16U * 64U * 4U;       //  4,096 B

    const uint32_t evenRows   = eCount & ~1U;
    const bool     hasTailRow = ((eCount & 1U) != 0U);
    const uint32_t hRows      = (evenRows >= (HROWS_DEF + 16U)) ? HROWS_DEF : 0U;
    const uint32_t remRows    = evenRows - hRows;

    __ubuf__ uint32_t *const minOff    = reinterpret_cast<__ubuf__ uint32_t *>(0U);
    __ubuf__ uint32_t *const blkGap    = reinterpret_cast<__ubuf__ uint32_t *>(META_BYTES);
    __ubuf__ uint32_t *const deltaB    = reinterpret_cast<__ubuf__ uint32_t *>(META_BYTES * 2U);
    __ubuf__ int32_t  *const baseE     = reinterpret_cast<__ubuf__ int32_t  *>(12288U);
    __ubuf__ int32_t  *const baseO     = reinterpret_cast<__ubuf__ int32_t  *>(12544U);
    __ubuf__ int32_t  *const perm0     = reinterpret_cast<__ubuf__ int32_t  *>(12800U);
    __ubuf__ int32_t  *const perm1     = reinterpret_cast<__ubuf__ int32_t  *>(13056U);
    __ubuf__ int32_t  *const ramp128   = reinterpret_cast<__ubuf__ int32_t  *>(13312U);
    __ubuf__ uint32_t *const delta0    = reinterpret_cast<__ubuf__ uint32_t *>(13568U);
    __ubuf__ uint32_t *const exp0      = reinterpret_cast<__ubuf__ uint32_t *>(13824U);  // 1280B (40 pairs x 8)
    __ubuf__ uint32_t *const exp1      = reinterpret_cast<__ubuf__ uint32_t *>(15104U);  // 1280B
    __ubuf__ uint8_t  *const inBase    = reinterpret_cast<__ubuf__ uint8_t  *>(16384U);
    __ubuf__ uint8_t  *const outBaseUb = inBase + N_IN * SLOT_STRIDE;
    __ubuf__ uint8_t  *const hIn       = outBaseUb + N_OUT * SLOT_STRIDE;
    __ubuf__ uint8_t  *const hOut      = hIn + (HROWS_DEF * 128U + 160U);

    __ubuf__ uint32_t *const rawIdx    = reinterpret_cast<__ubuf__ uint32_t *>(16384U);
    __ubuf__ int32_t  *const evenBuf   = reinterpret_cast<__ubuf__ int32_t  *>(16384U + 8192U);
    __ubuf__ int32_t  *const oddBuf    = reinterpret_cast<__ubuf__ int32_t  *>(16384U + 8192U + META_BYTES);

    const event_t inEv[4]  = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
    const event_t outEv[3] = {EVENT_ID4, EVENT_ID5, EVENT_ID6};

    if (remRows > 0U) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);

        const uint32_t nPairs = remRows >> 1;
        const uint8_t  pRpts  = static_cast<uint8_t>((nPairs + 63U) >> 6);

        __gm__ int32_t *const p0 = idxBaseGm + startRow;
        if (hRows > 0U) {
            __gm__ uint64_t *const pPre = reinterpret_cast<__gm__ uint64_t *>(reinterpret_cast<uint64_t>(p0) & ~63ULL);
            dc_preload(pPre, 0U);
            dc_preload(pPre, 64U);
            dc_preload(pPre, 128U);
        }

        __gm__ int32_t *const loadGm = p0 + hRows;
        if ((reinterpret_cast<uint64_t>(loadGm) & 31ULL) == 0ULL && ((remRows & 7U) == 0U)) {
            copy_gm_to_ubuf(rawIdx, loadGm, 0, 1, static_cast<uint16_t>(remRows >> 3), 0, 0);
        } else {
            CopyIdxGmToUb(reinterpret_cast<__ubuf__ int32_t *>(rawIdx), loadGm, remRows);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

        *reinterpret_cast<__ubuf__ uint64_t *>(ramp128 + 0) = 0x0000002000000000ULL;
        *reinterpret_cast<__ubuf__ uint64_t *>(ramp128 + 2) = 0x0000006000000040ULL;
        *reinterpret_cast<__ubuf__ uint64_t *>(ramp128 + 4) = 0x0000002000000000ULL;
        *reinterpret_cast<__ubuf__ uint64_t *>(ramp128 + 6) = 0x0000006000000040ULL;

        *reinterpret_cast<__ubuf__ uint64_t *>(baseE + 0) = 0x0000010000000000ULL;
        *reinterpret_cast<__ubuf__ uint64_t *>(baseE + 2) = 0x0000030000000200ULL;
        *reinterpret_cast<__ubuf__ uint64_t *>(baseE + 4) = 0x0000050000000400ULL;
        *reinterpret_cast<__ubuf__ uint64_t *>(baseE + 6) = 0x0000070000000600ULL;
        set_flag(PIPE_S, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
        set_mask_norm();
        set_vector_mask(0ULL, 0xFFULL);
        vadds(baseE + 8,  baseE, 2048, 1, 1, 1, 8, 8);
        vadds(baseE + 16, baseE, 4096, 1, 1, 1, 8, 8);
        vadds(baseE + 24, baseE, 6144, 1, 1, 1, 8, 8);
        vadds(baseE + 32, baseE, 8192, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vadds(baseO, baseE, 128, 1, 1, 1, 8, 8);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(remRows));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(evenBuf), rawIdx, rawIdx, 1, 1, 1, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(oddBuf),  rawIdx, rawIdx, 1, 1, 2, 8, 8);
        pipe_barrier(PIPE_V);
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vmin(reinterpret_cast<__ubuf__ int32_t *>(minOff), evenBuf, oddBuf, pRpts, 1, 1, 1, 8, 8, 8);
        vmax(reinterpret_cast<__ubuf__ int32_t *>(blkGap), evenBuf, oddBuf, pRpts, 1, 1, 1, 8, 8, 8);
        vsub(reinterpret_cast<__ubuf__ int32_t *>(deltaB), oddBuf,  evenBuf, pRpts, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(reinterpret_cast<__ubuf__ int32_t *>(blkGap), reinterpret_cast<__ubuf__ int32_t *>(blkGap),
             reinterpret_cast<__ubuf__ int32_t *>(minOff), pRpts, 1, 1, 1, 8, 8, 8);
        vshr(deltaB, deltaB, 31U, pRpts, 1, 1, 8, 8, false);
        pipe_barrier(PIPE_V);
        vshl(minOff, minOff, 7U, pRpts, 1, 1, 8, 8);
        vshl(blkGap, blkGap, 2U, pRpts, 1, 1, 8, 8);
        vshl(deltaB, deltaB, 7U, pRpts, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(blkGap), reinterpret_cast<__ubuf__ int32_t *>(blkGap), -4, pRpts, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

        if (hRows > 0U) {
            __ubuf__ uint8_t  *dp0   = hIn;
            __ubuf__ uint64_t *d0u64 = reinterpret_cast<__ubuf__ uint64_t *>(delta0);
            #pragma clang loop unroll(disable)
            for (uint32_t k = 0U; k < 8U; ++k) {
                uint32_t x0 = static_cast<uint32_t>(p0[k * 4U + 0U]), y0 = static_cast<uint32_t>(p0[k * 4U + 1U]);
                uint32_t x1 = static_cast<uint32_t>(p0[k * 4U + 2U]), y1 = static_cast<uint32_t>(p0[k * 4U + 3U]);
                uint32_t lo0 = (x0 < y0) ? x0 : y0, hi0 = (x0 < y0) ? y0 : x0;
                uint32_t lo1 = (x1 < y1) ? x1 : y1, hi1 = (x1 < y1) ? y1 : x1;
                uint32_t g0 = ((hi0 - lo0) << 2) - 4U, g1 = ((hi1 - lo1) << 2) - 4U;
                uint32_t sw0 = (y0 < x0) ? 128U : 0U, sw1 = (y1 < x1) ? 128U : 0U;
                d0u64[k] = static_cast<uint64_t>(sw0) | (static_cast<uint64_t>(sw1) << 32);
                uint32_t a0 = lo0 << 7, a1 = lo1 << 7;
                if (__builtin_expect(static_cast<int32_t>(g0 | g1) >= 0, 1)) {
                    copy_gm_to_ubuf(dp0,        srcBase + a0, 0, 2, 4, static_cast<uint16_t>(g0), 0);
                    copy_gm_to_ubuf(dp0 + 256U, srcBase + a1, 0, 2, 4, static_cast<uint16_t>(g1), 0);
                } else {
                    EmitPair2Cold<128U, 4U, false>(dp0, srcBase, a0, g0, a1, g1);
                }
                dp0 += 512U;
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID6);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vadd(perm0, baseE, reinterpret_cast<__ubuf__ int32_t *>(delta0), 1, 1, 1, 1, 8, 8, 8);
            vsub(perm1, baseO, reinterpret_cast<__ubuf__ int32_t *>(delta0), 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vbrcb(exp0, reinterpret_cast<__ubuf__ uint32_t *>(perm0), 1, 8, 2);
            vbrcb(exp1, reinterpret_cast<__ubuf__ uint32_t *>(perm1), 1, 8, 2);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xF0F0F0F0F0F0F0F0ULL);
            vadds(reinterpret_cast<__ubuf__ int32_t *>(exp0), reinterpret_cast<__ubuf__ int32_t *>(exp1), 0, 2, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vadd(reinterpret_cast<__ubuf__ int32_t *>(exp0), reinterpret_cast<__ubuf__ int32_t *>(exp0), ramp128, 2, 1, 1, 0, 8, 8, 0);
            pipe_barrier(PIPE_V);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(hOut), exp0, static_cast<uint32_t>(reinterpret_cast<uint64_t>(hIn)), 8, 1, 16);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
            copy_ubuf_to_gm(outBase + (startRow << 7), hOut, 0, 1, static_cast<uint16_t>(HROWS_DEF << 2), 0, 0);
        }

        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

        uint32_t inS = 0U, outS = 0U;
        #pragma clang loop unroll(disable)
        for (uint32_t subOff = 0U; subOff < remRows; subOff += BATCH) {
            uint32_t curB = remRows - subOff;
            if (curB > BATCH) curB = BATCH;
            const uint32_t curPairs = curB >> 1;
            __ubuf__ uint8_t *const inBuf  = inBase + inS * SLOT_STRIDE;
            __ubuf__ uint8_t *const outBuf = outBaseUb + outS * SLOT_STRIDE;
            const event_t iev = inEv[inS];
            const event_t oev = outEv[outS];

            wait_flag(PIPE_V, PIPE_MTE2, iev);
            __ubuf__ uint8_t  *dp = inBuf;
            __ubuf__ uint32_t *pm = minOff + (subOff >> 1);
            __ubuf__ uint32_t *pg = blkGap + (subOff >> 1);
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
                    copy_gm_to_ubuf(dp,        srcBase + a0, 0, 2, 4, static_cast<uint16_t>(d0), 0);
                    copy_gm_to_ubuf(dp + 256U, srcBase + a1, 0, 2, 4, static_cast<uint16_t>(d1), 0);
                    copy_gm_to_ubuf(dp + 512U, srcBase + a2, 0, 2, 4, static_cast<uint16_t>(d2), 0);
                    copy_gm_to_ubuf(dp + 768U, srcBase + a3, 0, 2, 4, static_cast<uint16_t>(d3), 0);
                } else {
                    EmitPair4Cold<128U, 4U, false>(dp, srcBase, a0, d0, a1, d1, a2, d2, a3, d3);
                }
                dp += 1024U;
            }
            for (; p < curPairs; ++p) {
                uint32_t a0 = pm[p], d0 = pg[p];
                if (__builtin_expect(static_cast<int32_t>(d0) >= 0, 1)) {
                    copy_gm_to_ubuf(dp, srcBase + a0, 0, 2, 4, static_cast<uint16_t>(d0), 0);
                } else {
                    copy_gm_to_ubuf(dp, srcBase + a0, 0, 1, 4, 0, 0);
                    copy_gm_to_ubuf(dp + 128U, srcBase + a0, 0, 1, 4, 0, 0);
                }
                dp += 256U;
            }
            set_flag(PIPE_MTE2, PIPE_V, iev);

            __ubuf__ int32_t *const pDelta = reinterpret_cast<__ubuf__ int32_t *>(deltaB + (subOff >> 1));
            const uint8_t brcbRpt = static_cast<uint8_t>((curPairs + 7U) >> 3);
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vadd(perm0, baseE, pDelta, 1, 1, 1, 1, 8, 8, 8);
            vsub(perm1, baseO, pDelta, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vbrcb(exp0, reinterpret_cast<__ubuf__ uint32_t *>(perm0), 1, 8, brcbRpt);
            vbrcb(exp1, reinterpret_cast<__ubuf__ uint32_t *>(perm1), 1, 8, brcbRpt);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xF0F0F0F0F0F0F0F0ULL);
            vadds(reinterpret_cast<__ubuf__ int32_t *>(exp0), reinterpret_cast<__ubuf__ int32_t *>(exp1), 0, brcbRpt, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vadd(reinterpret_cast<__ubuf__ int32_t *>(exp0), reinterpret_cast<__ubuf__ int32_t *>(exp0), ramp128, brcbRpt, 1, 1, 0, 8, 8, 0);
            pipe_barrier(PIPE_V);

            wait_flag(PIPE_MTE2, PIPE_V, iev);
            wait_flag(PIPE_MTE3, PIPE_V, oev);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(outBuf), exp0,
                     static_cast<uint32_t>(reinterpret_cast<uint64_t>(inBuf)), 8, 1, static_cast<uint8_t>(curPairs));
            set_flag(PIPE_V, PIPE_MTE2, iev);
            set_flag(PIPE_V, PIPE_MTE3, oev);
            wait_flag(PIPE_V, PIPE_MTE3, oev);
            copy_ubuf_to_gm(outBase + ((startRow + static_cast<uint64_t>(hRows + subOff)) << 7),
                            outBuf, 0, 1, static_cast<uint16_t>(curB << 2), 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, oev);
            inS = (inS + 1U) & 3U;
            if (++outS == N_OUT) outS = 0U;
        }

        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
    }

    if (hasTailRow) {
        pipe_barrier(PIPE_ALL);
        uint64_t rLast = static_cast<uint32_t>(idxBaseGm[startRow + static_cast<uint64_t>(evenRows)]);
        copy_gm_to_ubuf(hIn, srcBase + (rLast << 7), 0, 1, 4, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
        copy_ubuf_to_gm(outBase + ((startRow + static_cast<uint64_t>(evenRows)) << 7), hIn, 0, 1, 4, 0, 0);
    }
}
