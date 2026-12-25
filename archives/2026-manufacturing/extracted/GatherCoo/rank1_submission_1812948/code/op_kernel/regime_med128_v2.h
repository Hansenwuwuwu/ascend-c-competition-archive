// Generic 128B/row Medium-Table L2 Engine (MODE 21):
//   - Strictly uniform bd=24 (12 AICore groups, zero Group-12 +1.35us cliff & zero heavy-core placement tax)
//     with 512B (ru=4) 16-way L2-slice coprime ownership.
//   - Compact <= 6 I-Cache blocks (100% covered by icache_preload(6), zero cold I-Cache misses on 910B4):
//     Branchless 0.50 cmd/row HROWS=48 Stage-0 head + copy_gm_to_ubuf_align_b8(nBurst=2, 128B) Pair-VMM
//     + BATCH=160 (20KB/slot, +160B UB bank coprime, 4-in/2-out flat ring) + tapered 48..62-row final drain tail
//     + 0-bank single-call vgatherb(dstRpt=8, dstBlk=1).
//   - 64B-masked dc_preload + safe int32_t GM loads (zero unaligned uint64_t* dereferences).
#pragma once

#include "kernel_operator.h"
#include "gather_coo_tiling.h"

namespace gather_med128 {

__aicore__ inline uint32_t PickTaperedStep(uint32_t left) {
    if (left > 160U) {
        return 160U;
    }
    if (left > 96U) {
        // Keep curB a multiple of 16 (32B-aligned pDelta for vadd/vsub) and leave a 48..62-row tapered drain tail!
        return (left - 48U) & ~15U;
    }
    return left;
}

__aicore__ inline void RunMed128Align160Ring(GM_ADDR src, GM_ADDR index, GM_ADDR out, const __gm__ GatherCooTilingData *tp) {
    icache_preload(6);
    uint64_t startRow = 0ULL;
    uint32_t eCount = 0U;
    if (!UnpackCoreRangeSmall<false>(tp, startRow, eCount)) return;

    __gm__ uint8_t *const srcBase   = reinterpret_cast<__gm__ uint8_t *>(src);
    __gm__ int32_t *const idxBaseGm = reinterpret_cast<__gm__ int32_t *>(index);
    __gm__ uint8_t *const outBase   = reinterpret_cast<__gm__ uint8_t *>(out);

    constexpr uint32_t BATCH       = 160U;                  // 80 pairs / slot = 20 KB
    constexpr uint32_t HROWS_DEF   = 48U;                   // 24 pairs = 6 KB branchless Stage-0 head
    constexpr uint32_t N_IN        = 4U;
    constexpr uint32_t N_OUT       = 2U;
    constexpr uint32_t SLOT_STRIDE = BATCH * 128U + 160U;   // 20,640 B (+160B coprime)
    constexpr uint32_t META_BYTES  = 16U * 64U * 4U;        //  4,096 B (supports <= 2048 rows/core)

    const uint32_t evenRows   = eCount & ~1U;
    const bool     hasTailRow = ((eCount & 1U) != 0U);
    const uint32_t hRows      = (evenRows >= (HROWS_DEF + 16U)) ? HROWS_DEF : 0U;
    const uint32_t remRows    = evenRows - hRows;

    // UB layout (total = 156,672 B << 192,512 B):
    __ubuf__ uint32_t *const minOff    = reinterpret_cast<__ubuf__ uint32_t *>(0U);
    __ubuf__ uint32_t *const byteGap   = reinterpret_cast<__ubuf__ uint32_t *>(META_BYTES);
    __ubuf__ uint32_t *const deltaB    = reinterpret_cast<__ubuf__ uint32_t *>(META_BYTES * 2U);
    __ubuf__ int32_t  *const baseE     = reinterpret_cast<__ubuf__ int32_t  *>(12288U);
    __ubuf__ int32_t  *const baseO     = reinterpret_cast<__ubuf__ int32_t  *>(12800U);
    __ubuf__ int32_t  *const perm0     = reinterpret_cast<__ubuf__ int32_t  *>(13312U);
    __ubuf__ int32_t  *const perm1     = reinterpret_cast<__ubuf__ int32_t  *>(13824U);
    __ubuf__ int32_t  *const ramp128   = reinterpret_cast<__ubuf__ int32_t  *>(14336U);
    __ubuf__ uint32_t *const delta0    = reinterpret_cast<__ubuf__ uint32_t *>(14592U);
    __ubuf__ uint32_t *const exp0      = reinterpret_cast<__ubuf__ uint32_t *>(14848U);  // 2560 B (10 x 256B)
    __ubuf__ uint32_t *const exp1      = reinterpret_cast<__ubuf__ uint32_t *>(17408U);  // 2560 B
    __ubuf__ uint8_t  *const inBase    = reinterpret_cast<__ubuf__ uint8_t  *>(20224U);
    __ubuf__ uint8_t  *const outBaseUb = inBase + N_IN * SLOT_STRIDE;
    __ubuf__ uint8_t  *const hIn       = outBaseUb + N_OUT * SLOT_STRIDE;
    __ubuf__ uint8_t  *const hOut      = hIn + (HROWS_DEF * 128U + 160U);

    // Phase-0 scratch aliased inside inBase (16,384 B << 82,560 B)
    __ubuf__ uint32_t *const rawIdx    = reinterpret_cast<__ubuf__ uint32_t *>(20224U);
    __ubuf__ int32_t  *const evenBuf   = reinterpret_cast<__ubuf__ int32_t  *>(20224U + 8192U);
    __ubuf__ int32_t  *const oddBuf    = reinterpret_cast<__ubuf__ int32_t  *>(20224U + 8192U + META_BYTES);

    if (remRows > 0U) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);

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
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(baseE + 32, baseE, 8192, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(baseE + 64, baseE, 16384, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vadds(baseO, baseE, 128, 2, 1, 1, 8, 8);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(remRows));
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
        vshl(minOff,  minOff,  7U, pRpts, 1, 1, 8, 8);
        vshl(byteGap, byteGap, 7U, pRpts, 1, 1, 8, 8);
        vshl(deltaB,  deltaB,  7U, pRpts, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(byteGap), reinterpret_cast<__ubuf__ int32_t *>(byteGap), -128, pRpts, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

        if (hRows > 0U) {
            __ubuf__ uint8_t  *dp0   = hIn;
            __ubuf__ uint64_t *d0u64 = reinterpret_cast<__ubuf__ uint64_t *>(delta0);
            #pragma clang loop unroll(disable)
            for (uint32_t k = 0U; k < 12U; ++k) {
                uint32_t x0 = static_cast<uint32_t>(p0[k * 4U + 0U]), y0 = static_cast<uint32_t>(p0[k * 4U + 1U]);
                uint32_t x1 = static_cast<uint32_t>(p0[k * 4U + 2U]), y1 = static_cast<uint32_t>(p0[k * 4U + 3U]);
                uint32_t lo0 = (x0 < y0) ? x0 : y0, hi0 = (x0 < y0) ? y0 : x0;
                uint32_t lo1 = (x1 < y1) ? x1 : y1, hi1 = (x1 < y1) ? y1 : x1;
                uint32_t g0 = ((hi0 - lo0) << 7) - 128U, g1 = ((hi1 - lo1) << 7) - 128U;
                uint32_t sw0 = (y0 < x0) ? 128U : 0U, sw1 = (y1 < x1) ? 128U : 0U;
                d0u64[k] = static_cast<uint64_t>(sw0) | (static_cast<uint64_t>(sw1) << 32);
                uint32_t a0 = lo0 << 7, a1 = lo1 << 7;
                if (__builtin_expect(static_cast<int32_t>(g0 | g1) >= 0, 1)) {
                    copy_gm_to_ubuf_align_b8(dp0,        srcBase + a0, 0, 2, 128, 0, 0, g0, 0);
                    copy_gm_to_ubuf_align_b8(dp0 + 256U, srcBase + a1, 0, 2, 128, 0, 0, g1, 0);
                } else {
                    EmitPair2Cold<128U, 4U, true>(dp0, srcBase, a0, g0, a1, g1);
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
            vbrcb(exp0, reinterpret_cast<__ubuf__ uint32_t *>(perm0), 1, 8, 3);
            vbrcb(exp1, reinterpret_cast<__ubuf__ uint32_t *>(perm1), 1, 8, 3);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xF0F0F0F0F0F0F0F0ULL);
            vadds(reinterpret_cast<__ubuf__ int32_t *>(exp0), reinterpret_cast<__ubuf__ int32_t *>(exp1), 0, 3, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vadd(reinterpret_cast<__ubuf__ int32_t *>(exp0), reinterpret_cast<__ubuf__ int32_t *>(exp0), ramp128, 3, 1, 1, 0, 8, 8, 0);
            pipe_barrier(PIPE_V);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(hOut), exp0, static_cast<uint32_t>(reinterpret_cast<uint64_t>(hIn)), 8, 1, 24);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
            copy_ubuf_to_gm(outBase + (startRow << 7), hOut, 0, 1, static_cast<uint16_t>(HROWS_DEF << 2), 0, 0);
        }

        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

        const event_t inEv[4]  = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
        const event_t outEv[2] = {EVENT_ID4, EVENT_ID5};
        uint32_t inS = 0U, outS = 0U;
        uint32_t subOff = 0U;
        #pragma clang loop unroll(disable)
        while (subOff < remRows) {
            const uint32_t curB = PickTaperedStep(remRows - subOff);
            const uint32_t curPairs = curB >> 1;
            __ubuf__ uint8_t *const inBuf  = inBase + inS * SLOT_STRIDE;
            __ubuf__ uint8_t *const outBuf = outBaseUb + outS * SLOT_STRIDE;
            const event_t iev = inEv[inS];
            const event_t oev = outEv[outS];

            wait_flag(PIPE_V, PIPE_MTE2, iev);
            __ubuf__ uint8_t  *dp = inBuf;
            __ubuf__ uint32_t *pm = minOff + (subOff >> 1);
            __ubuf__ uint32_t *pg = byteGap + (subOff >> 1);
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
                    copy_gm_to_ubuf_align_b8(dp,        srcBase + a0, 0, 2, 128, 0, 0, d0, 0);
                    copy_gm_to_ubuf_align_b8(dp + 256U, srcBase + a1, 0, 2, 128, 0, 0, d1, 0);
                    copy_gm_to_ubuf_align_b8(dp + 512U, srcBase + a2, 0, 2, 128, 0, 0, d2, 0);
                    copy_gm_to_ubuf_align_b8(dp + 768U, srcBase + a3, 0, 2, 128, 0, 0, d3, 0);
                } else {
                    EmitPair4Cold<128U, 4U, true>(dp, srcBase, a0, d0, a1, d1, a2, d2, a3, d3);
                }
                dp += 1024U;
            }
            #pragma clang loop unroll(disable)
            for (; p < curPairs; ++p) {
                uint32_t a0 = pm[p], d0 = pg[p];
                if (__builtin_expect(static_cast<int32_t>(d0) >= 0, 1)) {
                    copy_gm_to_ubuf_align_b8(dp, srcBase + a0, 0, 2, 128, 0, 0, d0, 0);
                } else {
                    copy_gm_to_ubuf(dp, srcBase + a0, 0, 1, 4, 0, 0);
                    copy_gm_to_ubuf(dp + 128U, srcBase + a0, 0, 1, 4, 0, 0);
                }
                dp += 256U;
            }
            set_flag(PIPE_MTE2, PIPE_V, iev);

            __ubuf__ int32_t *const pDelta = reinterpret_cast<__ubuf__ int32_t *>(deltaB + (subOff >> 1));
            const uint8_t brcbRpt = static_cast<uint8_t>((curPairs + 7U) >> 3);
            const uint8_t permRpt = (curPairs > 64U) ? 2U : 1U;
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vadd(perm0, baseE, pDelta, permRpt, 1, 1, 1, 8, 8, 8);
            vsub(perm1, baseO, pDelta, permRpt, 1, 1, 1, 8, 8, 8);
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
            subOff += curB;
            inS = (inS + 1U) & 3U;
            outS ^= 1U;
        }

        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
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

}  // namespace gather_med128
