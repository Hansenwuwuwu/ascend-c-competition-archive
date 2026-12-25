#pragma once

// Generic narrow-row small-medium L2 kernels (32B / 64B, src_bytes <= 2 MiB):
//   - MODE 19 (32B) & MODE 20 (64B): Compact True-ZB 2-Stage Native Pair VMM @ bd=24
//     * 100% native copy_gm_to_ubuf(nBurst=2, R_BLK, uint16_t blkGap) (zero align_b8 overhead)
//       Host guarantees src_bytes <= 2,097,152B:
//         - 32B (R_BLK=1, M <= 65536): max blkGap = 65535 - 1 = 65534 <= 65535
//         - 64B (R_BLK=2, M <= 32768): max blkGap = 32767*2 - 2 = 65532 <= 65535
//     * Contiguous 512B/1024B-aligned output (row_unit=16 -> 64B-aligned startRow*4 per core,
//       zero strided MTE3 writes, only 2 contiguous MTE3 bursts per core).
//     * Stage 0 (HROWS=48, 24 pairs) uses 32-bit int32_t GM loads (+4B offset safe) and
//       incremental 2-MSHR 64B-masked dc_preload (0B/64B pre-CopyIdx, 128B at Stage-0 start).
//     * Stage 1 processes all remaining pairs (<= 128 pairs, pRpts=1 for <= 128 remaining rows)
//       in one flat native loop with zero stage-loop overhead and zero evs[] switch.

namespace gather_med_narrow_v2 {

template <uint32_t ROW_B, uint16_t R_BLK>
__aicore__ inline void EmitNatPair2Cold(__ubuf__ uint8_t *dp, __gm__ uint8_t *srcBase,
                                        uint32_t a0, uint32_t g0, uint32_t a1, uint32_t g1) {
    constexpr uint32_t PAIR_B = ROW_B << 1;
    if (static_cast<int32_t>(g0) >= 0) {
        copy_gm_to_ubuf(dp, srcBase + a0, 0, 2, R_BLK, static_cast<uint16_t>(g0), 0);
    } else {
        copy_gm_to_ubuf(dp,         srcBase + a0, 0, 1, R_BLK, 0, 0);
        copy_gm_to_ubuf(dp + ROW_B, srcBase + a0, 0, 1, R_BLK, 0, 0);
    }
    if (static_cast<int32_t>(g1) >= 0) {
        copy_gm_to_ubuf(dp + PAIR_B, srcBase + a1, 0, 2, R_BLK, static_cast<uint16_t>(g1), 0);
    } else {
        copy_gm_to_ubuf(dp + PAIR_B,         srcBase + a1, 0, 1, R_BLK, 0, 0);
        copy_gm_to_ubuf(dp + PAIR_B + ROW_B, srcBase + a1, 0, 1, R_BLK, 0, 0);
    }
}

template <uint32_t ROW_B, uint16_t R_BLK>
__aicore__ inline void EmitNatPair4Cold(__ubuf__ uint8_t *dp, __gm__ uint8_t *srcBase,
                                        uint32_t a0, uint32_t g0, uint32_t a1, uint32_t g1,
                                        uint32_t a2, uint32_t g2, uint32_t a3, uint32_t g3) {
    constexpr uint32_t PAIR_B = ROW_B << 1;
    uint32_t as[4] = {a0, a1, a2, a3};
    uint32_t gs[4] = {g0, g1, g2, g3};
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < 4U; ++i) {
        if (static_cast<int32_t>(gs[i]) >= 0) {
            copy_gm_to_ubuf(dp + i * PAIR_B, srcBase + as[i], 0, 2, R_BLK, static_cast<uint16_t>(gs[i]), 0);
        } else {
            copy_gm_to_ubuf(dp + i * PAIR_B,         srcBase + as[i], 0, 1, R_BLK, 0, 0);
            copy_gm_to_ubuf(dp + i * PAIR_B + ROW_B, srcBase + as[i], 0, 1, R_BLK, 0, 0);
        }
    }
}

template <uint32_t ROW_B, uint32_t ROW_SH, uint16_t R_BLK, uint32_t HROWS_DEF = 48U>
__aicore__ inline void RunMedNarrowNative2Stage(GM_ADDR src, GM_ADDR index, GM_ADDR out, const __gm__ GatherCooTilingData *tp) {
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
    constexpr uint32_t META_BYTES = 512U;   // 128 pairs * 4B (covers remRows <= 256)
    constexpr uint32_t SSTR0      = HROWS_DEF * ROW_B + 160U;
    constexpr uint32_t SSTR1      = 256U * ROW_B + 160U;

    __ubuf__ uint32_t *const minOff = reinterpret_cast<__ubuf__ uint32_t *>(0U);
    __ubuf__ uint32_t *const blkGap = reinterpret_cast<__ubuf__ uint32_t *>(512U);
    __ubuf__ uint32_t *const deltaB = reinterpret_cast<__ubuf__ uint32_t *>(1024U);
    __ubuf__ int32_t  *const baseE  = reinterpret_cast<__ubuf__ int32_t  *>(1536U);
    __ubuf__ int32_t  *const baseO  = reinterpret_cast<__ubuf__ int32_t  *>(2048U);
    __ubuf__ int32_t  *const perm0  = reinterpret_cast<__ubuf__ int32_t  *>(2560U);
    __ubuf__ int32_t  *const perm1  = reinterpret_cast<__ubuf__ int32_t  *>(3072U);
    __ubuf__ uint32_t *const delta0 = reinterpret_cast<__ubuf__ uint32_t *>(3584U);
    __ubuf__ uint8_t  *const hIn    = reinterpret_cast<__ubuf__ uint8_t  *>(3840U);
    __ubuf__ uint8_t  *const hOut   = hIn + SSTR0;
    constexpr uint32_t IN1_OFF      = ((3840U + 2U * SSTR0 + 255U) >> 8) << 8;
    __ubuf__ uint8_t  *const in1    = reinterpret_cast<__ubuf__ uint8_t  *>(IN1_OFF);
    __ubuf__ uint8_t  *const out1   = in1 + SSTR1;

    // Temporary alias inside in1 for Stage-1 index preprocessing (synced via PIPE_V -> PIPE_MTE2 EVENT_ID7)
    __ubuf__ uint32_t *const rawIdx  = reinterpret_cast<__ubuf__ uint32_t *>(IN1_OFF);
    __ubuf__ int32_t  *const evenBuf = reinterpret_cast<__ubuf__ int32_t  *>(IN1_OFF + 1024U);
    __ubuf__ int32_t  *const oddBuf  = reinterpret_cast<__ubuf__ int32_t  *>(IN1_OFF + 1024U + META_BYTES);

    if (remRows > 0U) {
        const uint32_t nPairs = remRows >> 1;
        const uint8_t  pRpts  = static_cast<uint8_t>((nPairs + 63U) >> 6);
        __gm__ int32_t *const p0 = idxBaseGm + startRow;
        __gm__ uint64_t *const pPre = reinterpret_cast<__gm__ uint64_t *>(reinterpret_cast<uint64_t>(p0) & ~63ULL);

        // 1) Incremental 2-MSHR 64B-masked prefetch (lines 0 & 1) + Stage-1 contiguous CopyIdx
        if (hRows > 0U) {
            dc_preload(pPre, 0U);
            dc_preload(pPre, 64U);
        }

        CopyIdxGmToUb(reinterpret_cast<__ubuf__ int32_t *>(rawIdx), p0 + hRows, remRows);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

        // 2) Initialize 128-element baseE/baseO table (overlapped with CopyIdx RTT)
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
        vadds(baseE + 32, baseE, static_cast<int32_t>(PAIR_B * 32U), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vadds(baseE + 64, baseE, static_cast<int32_t>(PAIR_B * 64U), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(baseO, baseE, static_cast<int32_t>(ROW_B), 2, 1, 1, 8, 8);

        // 3) True Zero-Bubble: queue ALL Stage-1 PIPE_V VMM preprocessing BEFORE Stage 0 runs!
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
        vshl(minOff, minOff, ROW_SH, pRpts, 1, 1, 8, 8);
        if constexpr (ROW_SH > 5U) {
            vshl(blkGap, blkGap, ROW_SH - 5U, pRpts, 1, 1, 8, 8);
        }
        vshl(deltaB, deltaB, ROW_SH, pRpts, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(blkGap), reinterpret_cast<__ubuf__ int32_t *>(blkGap),
              -static_cast<int32_t>(R_BLK), pRpts, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

        // 4) Stage 0 (HROWS_DEF=48 rows = 24 pairs): 2-pair unrolled native nBurst=2 using 32-bit int32 GM loads
        if (hRows > 0U) {
            dc_preload(pPre, 128U);  // 3rd line prefetched after lines 0..1 return -> stays within 2-MSHR budget!
            __ubuf__ uint8_t  *dp0   = hIn;
            __ubuf__ uint64_t *d0u64 = reinterpret_cast<__ubuf__ uint64_t *>(delta0);
            constexpr uint32_t H_Q = HROWS_DEF >> 2;
            #pragma clang loop unroll(disable)
            for (uint32_t k = 0U; k < H_Q; ++k) {
                uint32_t x0 = static_cast<uint32_t>(p0[k * 4U + 0U]), y0 = static_cast<uint32_t>(p0[k * 4U + 1U]);
                uint32_t x1 = static_cast<uint32_t>(p0[k * 4U + 2U]), y1 = static_cast<uint32_t>(p0[k * 4U + 3U]);
                uint32_t lo0 = (x0 < y0) ? x0 : y0, hi0 = (x0 < y0) ? y0 : x0;
                uint32_t lo1 = (x1 < y1) ? x1 : y1, hi1 = (x1 < y1) ? y1 : x1;
                uint32_t g0 = ((hi0 - lo0) << (ROW_SH - 5U)) - R_BLK;
                uint32_t g1 = ((hi1 - lo1) << (ROW_SH - 5U)) - R_BLK;
                uint32_t sw0 = (y0 < x0) ? ROW_B : 0U, sw1 = (y1 < x1) ? ROW_B : 0U;
                d0u64[k] = static_cast<uint64_t>(sw0) | (static_cast<uint64_t>(sw1) << 32);
                uint32_t a0 = lo0 << ROW_SH, a1 = lo1 << ROW_SH;
                if (__builtin_expect(static_cast<int32_t>(g0 | g1) >= 0, 1)) {
                    copy_gm_to_ubuf(dp0,          srcBase + a0, 0, 2, R_BLK, static_cast<uint16_t>(g0), 0);
                    copy_gm_to_ubuf(dp0 + PAIR_B, srcBase + a1, 0, 2, R_BLK, static_cast<uint16_t>(g1), 0);
                } else {
                    EmitNatPair2Cold<ROW_B, R_BLK>(dp0, srcBase, a0, g0, a1, g1);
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

        // 5) Stage 1: ALL remaining pairs in ONE flat native loop -> ONE vgatherb -> ONE contiguous MTE3 burst!
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

        __ubuf__ uint8_t *dp = in1;
        uint32_t p = 0U;
        #pragma clang loop unroll(disable)
        for (; p + 4U <= nPairs; p += 4U) {
            uint64_t m01 = *reinterpret_cast<__ubuf__ uint64_t *>(minOff + p);
            uint64_t g01 = *reinterpret_cast<__ubuf__ uint64_t *>(blkGap + p);
            uint64_t m23 = *reinterpret_cast<__ubuf__ uint64_t *>(minOff + p + 2U);
            uint64_t g23 = *reinterpret_cast<__ubuf__ uint64_t *>(blkGap + p + 2U);
            uint32_t a0 = static_cast<uint32_t>(m01), a1 = static_cast<uint32_t>(m01 >> 32);
            uint32_t d0 = static_cast<uint32_t>(g01), d1 = static_cast<uint32_t>(g01 >> 32);
            uint32_t a2 = static_cast<uint32_t>(m23), a3 = static_cast<uint32_t>(m23 >> 32);
            uint32_t d2 = static_cast<uint32_t>(g23), d3 = static_cast<uint32_t>(g23 >> 32);
            if (__builtin_expect(static_cast<int32_t>(d0 | d1 | d2 | d3) >= 0, 1)) {
                copy_gm_to_ubuf(dp,              srcBase + a0, 0, 2, R_BLK, static_cast<uint16_t>(d0), 0);
                copy_gm_to_ubuf(dp + PAIR_B,     srcBase + a1, 0, 2, R_BLK, static_cast<uint16_t>(d1), 0);
                copy_gm_to_ubuf(dp + PAIR_B * 2, srcBase + a2, 0, 2, R_BLK, static_cast<uint16_t>(d2), 0);
                copy_gm_to_ubuf(dp + PAIR_B * 3, srcBase + a3, 0, 2, R_BLK, static_cast<uint16_t>(d3), 0);
            } else {
                EmitNatPair4Cold<ROW_B, R_BLK>(dp, srcBase, a0, d0, a1, d1, a2, d2, a3, d3);
            }
            dp += (PAIR_B << 2);
        }
        #pragma clang loop unroll(disable)
        for (; p < nPairs; ++p) {
            uint32_t a0 = minOff[p], d0 = blkGap[p];
            if (__builtin_expect(static_cast<int32_t>(d0) >= 0, 1)) {
                copy_gm_to_ubuf(dp, srcBase + a0, 0, 2, R_BLK, static_cast<uint16_t>(d0), 0);
            } else {
                copy_gm_to_ubuf(dp,         srcBase + a0, 0, 1, R_BLK, 0, 0);
                copy_gm_to_ubuf(dp + ROW_B, srcBase + a0, 0, 1, R_BLK, 0, 0);
            }
            dp += PAIR_B;
        }

        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        vadd(perm0, baseE, reinterpret_cast<__ubuf__ int32_t *>(deltaB), pRpts, 1, 1, 1, 8, 8, 8);
        vsub(perm1, baseO, reinterpret_cast<__ubuf__ int32_t *>(deltaB), pRpts, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        const uint32_t in1Addr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(in1));
        const uint8_t  vgRpt   = static_cast<uint8_t>((nPairs + 7U) >> 3);
        #pragma unroll
        for (uint32_t b = 0U; b < R_BLK; ++b) {
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(out1 + (b << 5)),
                     reinterpret_cast<__ubuf__ uint32_t *>(perm0), in1Addr + (b << 5), VG_RPT, VG_BLK, vgRpt);
        }
        #pragma unroll
        for (uint32_t b = 0U; b < R_BLK; ++b) {
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(out1 + ROW_B + (b << 5)),
                     reinterpret_cast<__ubuf__ uint32_t *>(perm1), in1Addr + (b << 5), VG_RPT, VG_BLK, vgRpt);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm(outBase + ((startRow + static_cast<uint64_t>(hRows)) << ROW_SH),
                        out1, 0, 1, static_cast<uint16_t>(remRows * R_BLK), 0, 0);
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

}  // namespace gather_med_narrow_v2
