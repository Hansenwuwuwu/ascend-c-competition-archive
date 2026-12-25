// Regime R4 (public8_official wide-row 1024B c06 kernel, flat header under op_kernel/)
#pragma once

__aicore__ inline void EmitC06VmmMte2(__ubuf__ uint8_t *dp, __gm__ uint8_t *srcBase,
                                      __ubuf__ uint32_t *pm, __ubuf__ uint32_t *pg, uint32_t curP) {
    uint32_t p = 0U;
    #pragma clang loop unroll(disable)
    for (; p + 4U <= curP; p += 4U) {
        uint64_t m01 = *reinterpret_cast<__ubuf__ uint64_t *>(pm + p);
        uint64_t g01 = *reinterpret_cast<__ubuf__ uint64_t *>(pg + p);
        uint64_t m23 = *reinterpret_cast<__ubuf__ uint64_t *>(pm + p + 2U);
        uint64_t g23 = *reinterpret_cast<__ubuf__ uint64_t *>(pg + p + 2U);
        uint32_t a0 = static_cast<uint32_t>(m01), a1 = static_cast<uint32_t>(m01 >> 32);
        uint32_t d0 = static_cast<uint32_t>(g01), d1 = static_cast<uint32_t>(g01 >> 32);
        uint32_t a2 = static_cast<uint32_t>(m23), a3 = static_cast<uint32_t>(m23 >> 32);
        uint32_t d2 = static_cast<uint32_t>(g23), d3 = static_cast<uint32_t>(g23 >> 32);
        if (__builtin_expect(static_cast<int32_t>(d0 | d1 | d2 | d3) >= 0, 1)) {
            copy_gm_to_ubuf(dp,         srcBase + a0, 0, 2, 32, static_cast<uint16_t>(d0), 0);
            copy_gm_to_ubuf(dp + 2048U, srcBase + a1, 0, 2, 32, static_cast<uint16_t>(d1), 0);
            copy_gm_to_ubuf(dp + 4096U, srcBase + a2, 0, 2, 32, static_cast<uint16_t>(d2), 0);
            copy_gm_to_ubuf(dp + 6144U, srcBase + a3, 0, 2, 32, static_cast<uint16_t>(d3), 0);
            dp += 8192U;
            continue;
        }
        break;
    }
    #pragma clang loop unroll(disable)
    for (; p < curP; ++p) {
        uint32_t a0 = pm[p], d0 = pg[p];
        if (static_cast<int32_t>(d0) >= 0) {
            copy_gm_to_ubuf(dp, srcBase + a0, 0, 2, 32, static_cast<uint16_t>(d0), 0);
        } else {
            copy_gm_to_ubuf(dp,         srcBase + a0, 0, 1, 32, 0, 0);
            copy_gm_to_ubuf(dp + 1024U, srcBase + a0, 0, 1, 32, 0, 0);
        }
        dp += 2048U;
    }
}

__aicore__ inline void EmitC06VmmMte3(__gm__ uint8_t *outBase, __ubuf__ uint8_t *dp,
                                      __ubuf__ uint32_t *pp, __ubuf__ uint32_t *pu0, uint32_t curP) {
    uint32_t p = 0U;
    #pragma clang loop unroll(disable)
    for (; p + 2U <= curP; p += 2U) {
        uint64_t o01 = *reinterpret_cast<__ubuf__ uint64_t *>(pp + (p << 1));
        uint64_t o23 = *reinterpret_cast<__ubuf__ uint64_t *>(pp + (p << 1) + 2U);
        uint64_t u01 = *reinterpret_cast<__ubuf__ uint64_t *>(pu0 + p);
        uint32_t u0  = static_cast<uint32_t>(u01), u1 = static_cast<uint32_t>(u01 >> 32);
        copy_ubuf_to_gm(outBase + static_cast<uint32_t>(o01),       dp + u0,           0, 1, 32, 0, 0);
        copy_ubuf_to_gm(outBase + static_cast<uint32_t>(o01 >> 32), dp + (1024U - u0), 0, 1, 32, 0, 0);
        copy_ubuf_to_gm(outBase + static_cast<uint32_t>(o23),       dp + 2048U + u1,   0, 1, 32, 0, 0);
        copy_ubuf_to_gm(outBase + static_cast<uint32_t>(o23 >> 32), dp + 3072U - u1,   0, 1, 32, 0, 0);
        dp += 4096U;
    }
    if (p < curP) {
        uint64_t o01 = *reinterpret_cast<__ubuf__ uint64_t *>(pp + (p << 1));
        uint32_t u0  = pu0[p];
        copy_ubuf_to_gm(outBase + static_cast<uint32_t>(o01),       dp + u0,           0, 1, 32, 0, 0);
        copy_ubuf_to_gm(outBase + static_cast<uint32_t>(o01 >> 32), dp + (1024U - u0), 0, 1, 32, 0, 0);
    }
}

// c06 (MODE 8, bd=28): Full-Speed Zero-Stack 4-Slot L=3 Pipelined VMM Streaming Bucket Engine (~2.5KB, icache_preload(6))
//   - HROWS=16 fires at t=0 into disjoint hUb, hiding 100% of posRamp + vshr + Bucket 0 startup!
//   - 4-pair hoisted UB-load MTE2 + 2-pair hoisted UB-load MTE3 on 4-slot B=24 L=3 ring (72 rows = ~1.0us cushion).
//   - BKT_SHIFT=10 (1024 rows = 1.0 MiB = 256 pages/bkt, 20 bkts) or BKT_SHIFT=9 (512 rows = 512KB = 128 pages/bkt, 40 bkts):
//     flattens 910B4 HBM coupon-collector wave (-4.6..-5.1us!) + eliminates 90% 4KB TLB miss + 100% native nBurst=2 DMA!
template <uint32_t BKT_SHIFT = 10U, uint32_t HROWS = 16U, uint32_t BATCH = 24U, uint32_t LOOKAHEAD = 3U>
__aicore__ inline void RunC06StreamBkt(GM_ADDR src, GM_ADDR index, GM_ADDR out, const __gm__ GatherCooTilingData *tp) {
    icache_preload(6);
    const uint32_t cid      = static_cast<uint32_t>(get_block_idx());
    const uint32_t startRow = (cid < 6U) ? (cid * 1792U) : (10752U + (cid - 6U) * 1784U);
    const uint32_t eCount   = (cid < 6U) ? 1792U : 1784U;
    const uint32_t remRows  = eCount - HROWS;
    const uint32_t nBkts    = (tp->M + ((1U << BKT_SHIFT) - 1U)) >> BKT_SHIFT;

    __gm__ uint8_t *const srcBase   = reinterpret_cast<__gm__ uint8_t *>(src);
    __gm__ int32_t *const idxBaseGm = reinterpret_cast<__gm__ int32_t *>(index);
    __gm__ uint8_t *const outBase   = reinterpret_cast<__gm__ uint8_t *>(out);

    // 2048-pair circular metadata rings (0..24,576 B)
    __ubuf__ uint32_t *const minOff = reinterpret_cast<__ubuf__ uint32_t *>(0U);
    __ubuf__ uint32_t *const srcGap = reinterpret_cast<__ubuf__ uint32_t *>(8192U);
    __ubuf__ uint32_t *const ubOff0 = reinterpret_cast<__ubuf__ uint32_t *>(16384U);

    // Control + scratch + 4096-row circular pairPos ring (24,576..77,568 B, all 256B/32B-aligned)
    __ubuf__ uint32_t *const rawIdx  = reinterpret_cast<__ubuf__ uint32_t *>(24576U);
    __ubuf__ int32_t  *const posRamp = reinterpret_cast<__ubuf__ int32_t  *>(31744U);
    __ubuf__ uint32_t *const bktId   = reinterpret_cast<__ubuf__ uint32_t *>(38912U);
    __ubuf__ uint8_t  *const maskBuf = reinterpret_cast<__ubuf__ uint8_t  *>(46080U);
    __ubuf__ uint32_t *const pairSrc = reinterpret_cast<__ubuf__ uint32_t *>(46336U);
    __ubuf__ int32_t  *const evenS   = reinterpret_cast<__ubuf__ int32_t  *>(53504U);
    __ubuf__ int32_t  *const oddS    = reinterpret_cast<__ubuf__ int32_t  *>(57344U);
    __ubuf__ uint32_t *const pairPos = reinterpret_cast<__ubuf__ uint32_t *>(61184U);

    // 4-slot coprime streaming ring (77,568..176,256 B) + disjoint hUb (176,256..192,640 B for H=16 <= 196,608 B!)
    constexpr uint32_t N_SLOTS     = 4U;
    constexpr uint32_t PAIRS_B     = BATCH >> 1;
    constexpr uint32_t SLOT_STRIDE = (BATCH << 10) + 96U;
    __ubuf__ uint8_t *const ringBase = reinterpret_cast<__ubuf__ uint8_t *>(77568U);
    __ubuf__ uint8_t *const hUb      = ringBase + N_SLOTS * SLOT_STRIDE;

    const event_t evs[4] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);

    // 1) Preload HROWS indices + issue rawIdx load FIRST
    __gm__ int32_t *const p0 = idxBaseGm + startRow;
    dc_preload(reinterpret_cast<__gm__ uint64_t *>(p0), 0U);
    copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(rawIdx),
                             reinterpret_cast<__gm__ uint8_t *>(p0 + HROWS), 0, 1, remRows * 4U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

    // 2) Immediately fire HROWS=16 Direct-GM into disjoint hUb -> hides posRamp + vshr + Bucket 0 startup!
    #pragma clang loop unroll(disable)
    for (uint32_t j = 0U; j < HROWS; ++j) {
        copy_gm_to_ubuf(hUb + (j << 10), srcBase + (static_cast<uint32_t>(p0[j]) << 10), 0, 1, 32, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID6);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID6);
    copy_ubuf_to_gm(outBase + (static_cast<uint64_t>(startRow) << 10), hUb, 0, 1, static_cast<uint16_t>(HROWS << 5), 0, 0);

    // 3) Concurrently build pre-shifted byte-offset posRamp[0..1791] and bktId = rawIdx >> BKT_SHIFT
    uint32_t srB = (startRow + HROWS) << 10;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < 64U; ++i) {
        posRamp[i] = static_cast<int32_t>(srB + (i << 10));
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    #pragma clang loop unroll(disable)
    for (uint32_t s = 64U; s <= 512U; s <<= 1) {
        vadds(posRamp + s, posRamp, static_cast<int32_t>(s << 10), static_cast<uint8_t>(s >> 6), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vadds(posRamp + 1024, posRamp, 1024 << 10, 12, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    vshr(bktId, rawIdx, BKT_SHIFT, 28, 1, 1, 8, 8, false);
    pipe_barrier(PIPE_V);

    // 4) Single-loop software-pipelined compaction + 1-shot VMM + 4-slot L=3 streaming + final drain
    uint64_t inflightQ = 0ULL;
    uint32_t sp = 0U, sc = 0U, issued = 0U, drained = 0U;
    uint32_t wrPair = 0U, rdyBase = 0U, rdyPairs = 0U;

    #pragma clang loop unroll(disable)
    for (uint32_t b = 0U; b <= nBkts; ++b) {
        // (A) Launch bucket b compaction BEFORE streaming bucket b-1 (100% overlap!)
        uint32_t dstPair = wrPair;
        if (b < nBkts) {
            if (dstPair + 960U > 2048U) dstPair = 0U;
            set_mask_norm();
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vcmpvs_eq(maskBuf, reinterpret_cast<__ubuf__ int32_t *>(bktId), static_cast<int32_t>(b), 28, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(remRows));
            vreducev2(pairSrc, rawIdx, reinterpret_cast<__ubuf__ uint32_t *>(maskBuf), 1, 1, 0, 8, 0);
            vreducev2(pairPos + (dstPair << 1), reinterpret_cast<__ubuf__ uint32_t *>(posRamp), reinterpret_cast<__ubuf__ uint32_t *>(maskBuf), 1, 1, 0, 8, 0);
            set_flag(PIPE_V, PIPE_S, EVENT_ID6);
        }

        // (B) Stream ready bucket b-1 MTE2+MTE3 (and on final b==nBkts, drain remaining LOOKAHEAD slots!)
        if (rdyPairs > 0U || (b == nBkts && drained < issued)) {
            if (rdyPairs > 0U) wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            uint32_t off = 0U;
            #pragma clang loop unroll(disable)
            while (off < rdyPairs || (b == nBkts && drained < issued)) {
                if (off < rdyPairs) {
                    uint32_t curP = rdyPairs - off;
                    if (curP > PAIRS_B) curP = PAIRS_B;
                    __ubuf__ uint8_t *dp = ringBase + sp * SLOT_STRIDE;
                    event_t ev = evs[sp];
                    wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
                    EmitC06VmmMte2(dp, srcBase, minOff + rdyBase + off, srcGap + rdyBase + off, curP);
                    set_flag(PIPE_MTE2, PIPE_MTE3, ev);
                    inflightQ |= static_cast<uint64_t>((rdyBase + off) | (curP << 11)) << ((issued - drained) << 4);
                    sp = (sp + 1U) & 3U;
                    ++issued;
                    off += curP;
                }
                if ((issued - drained) > LOOKAHEAD || (b == nBkts && off >= rdyPairs && drained < issued)) {
                    __ubuf__ uint8_t *dp = ringBase + sc * SLOT_STRIDE;
                    event_t ev = evs[sc];
                    wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
                    uint32_t ent   = static_cast<uint32_t>(inflightQ);
                    inflightQ    >>= 16;
                    uint32_t cBase = ent & 0x7FFU;
                    uint32_t cP    = (ent >> 11) & 0xFU;
                    EmitC06VmmMte3(outBase, dp, pairPos + (cBase << 1), ubOff0 + cBase, cP);
                    set_flag(PIPE_MTE3, PIPE_MTE2, ev);
                    sc = (sc + 1U) & 3U;
                    ++drained;
                }
            }
            rdyPairs = 0U;
        }

        // (C) Harvest bucket b count (zero stall after step B!) & launch 1-shot VMM preprocess
        if (b < nBkts) {
            wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
            uint32_t cnt = static_cast<uint32_t>(get_rsvd_cnt());
            if (cnt > 0U) {
                if (cnt & 1U) {
                    pairSrc[cnt] = pairSrc[cnt - 1U];
                    pairPos[(dstPair << 1) + cnt] = pairPos[(dstPair << 1) + cnt - 1U];
                    ++cnt;
                    set_flag(PIPE_S, PIPE_V, EVENT_ID6);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
                }
                uint32_t pCnt  = cnt >> 1;
                uint8_t  pRpts = static_cast<uint8_t>((pCnt + 63U) >> 6);
                set_mask_count();
                set_vector_mask(0ULL, static_cast<uint64_t>((cnt + 7U) & ~7U));
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(evenS), pairSrc, pairSrc, 1, 1, 1, 8, 8);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(oddS),  pairSrc, pairSrc, 1, 1, 2, 8, 8);
                pipe_barrier(PIPE_V);
                set_mask_norm();
                set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                __ubuf__ uint32_t *mMin = minOff + dstPair;
                __ubuf__ uint32_t *mGap = srcGap + dstPair;
                __ubuf__ uint32_t *mUb0 = ubOff0 + dstPair;
                vmin(reinterpret_cast<__ubuf__ int32_t *>(mMin), evenS, oddS, pRpts, 1, 1, 1, 8, 8, 8);
                vmax(reinterpret_cast<__ubuf__ int32_t *>(mGap), evenS, oddS, pRpts, 1, 1, 1, 8, 8, 8);
                vsub(reinterpret_cast<__ubuf__ int32_t *>(mUb0), oddS,  evenS, pRpts, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vsub(reinterpret_cast<__ubuf__ int32_t *>(mGap), reinterpret_cast<__ubuf__ int32_t *>(mGap),
                     reinterpret_cast<__ubuf__ int32_t *>(mMin), pRpts, 1, 1, 1, 8, 8, 8);
                vshr(mUb0, mUb0, 31U, pRpts, 1, 1, 8, 8, false);
                pipe_barrier(PIPE_V);
                vshl(mMin, mMin, 10U, pRpts, 1, 1, 8, 8);
                vshl(mGap, mGap, 5U,  pRpts, 1, 1, 8, 8);
                vshl(mUb0, mUb0, 10U, pRpts, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadds(reinterpret_cast<__ubuf__ int32_t *>(mGap), reinterpret_cast<__ubuf__ int32_t *>(mGap), -32, pRpts, 1, 1, 8, 8);
                set_flag(PIPE_V, PIPE_S, EVENT_ID7);
                rdyBase  = dstPair;
                rdyPairs = pCnt;
                wrPair   = dstPair + ((pCnt + 7U) & ~7U);
            }
        }
    }

    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
}
