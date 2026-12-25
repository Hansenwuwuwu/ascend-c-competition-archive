#pragma once

// ============================================================================
// MODE 4 FastV28_v2 (EXACT #1771681 Barrier-2-Before-rdGm + f16 + 3-Arg Cold MultiStage!)
//   - Only 2 SyncAll<true>() barriers TOTAL, with Barrier 2 RIGHT AFTER HOT-L2 65 KB bcast
//     (ZERO SyncAll stall on cold HBM rdGm DMAs -> beats V54b by -5.4 us on COLD TC6!)
//   - Exact 100% ws = 0 B in out[0..65,024) for TC6; cold 3-arg MultiStageBcastColdFV28
//     for 16,384 B <= outBytes < 65,024 B (proxy_tc11/12, regC_2k_b256, etc.)!
//   - WalkSurv1LeafFastV28 is 100% non-templated float-only leaf (identical to #1771681, <= 15.6 KiB total!)
// ============================================================================

namespace {

constexpr uint32_t RW_FLAG_TWO_STAGE_BCAST = 256u;
constexpr uint32_t RW_FLAG_USE_WS_SCRATCH  = 1024u;

// ---- Dynamic Compact 1-DMA GM Scratch Offsets (computed from nE32; <= 65,024 B!) ----
// col2Off = 0, bmOff = AlignUp256(nE32)*2, metaOff = bmOff + numFullPages*256, r0Off = metaOff + 1536, total = r0Off + 2048
constexpr uint32_t FV28_GM_COL2_OFF     = 0u;       // <= 40,960 B (AlignUp256(nE32) u16 exact 2*col[e])

// ---- Permanent Walk UB Map ([0 .. 126,208) + IOTA704/SEEDALL [188,416 .. 195,328), 100% disjoint!) ----
constexpr uint32_t FV28_COL2U32_OFF     = 0u;       // 82,432 B (20,480 + 128 guard u32 exact 2*col[e], %512==0 BG0)
constexpr uint32_t FV28_BM_OFF          = 82432u;   // 20,480 B (80 x 256 B bm256, %512==0 BG0)
constexpr uint32_t FV28_RPI16_OFF       = 102912u;  // 4,608 B  (2,304 int16 normalized [-1, nE32]; ends 107,520)
constexpr uint32_t FV28_WLUT_OFF        = 107776u;  // 4,352 B  (%512==256 BG1: 2,049 half wLut[0..2048]; ends 112,128)
constexpr uint32_t FV28_CW1H_OFF        = 112128u;  // 4,096 B  (2,048 half constant w1; ends 116,224)
constexpr uint32_t FV28_CONST_OFF       = 116224u;  // 512 B    (+0: wQScH (256B), +256: inP (256B))
constexpr uint32_t FV28_ACC_OFF         = 116736u;  // 512 B    (fringe / overlap vcmp mask)
constexpr uint32_t FV28_OUT0_OFF        = 117248u;  // 512 B    (ping-pong MTE3 slot 0)
constexpr uint32_t FV28_OUT1_OFF        = 117760u;  // 512 B    (ping-pong MTE3 slot 1)
constexpr uint32_t FV28_MYRAND_OFF      = 118272u;  // 4,608 B  (<= 36 owned surv1 walkers x 32 x 4B rand!)
constexpr uint32_t FV28_MYW_OFF         = 122880u;  // 256 B    (<= 128 u16 owned surv1 walker IDs)
constexpr uint32_t FV28_MYSEED_OFF      = 123136u;  // 512 B    (<= 64 int64 owned surv1 seeds)
constexpr uint32_t FV28_CTX_OFF         = 123648u;  // 256 B    (Mode4FastV28Ctx)
constexpr uint32_t FV28_R0_PERM_OFF     = 123904u;  // 2,048 B  (permanent r0[512] float for zero-DMA dead rows!)
constexpr uint32_t FV28_SURV1_BM_OFF    = 125952u;  // 256 B    (permanent 512-bit surv1 bitmask; ends 126,208!)

// ---- Dynamic Walk Scratch ([126,464 .. 188,416), BG0/BG1-disjoint!) ----
constexpr uint32_t FV28_WH_OFF          = 126464u;  // 43,520 B (%512==0 BG0; <=170 blocks of 128 half; ends 169,984)
constexpr uint32_t FV28_CHKH_OFF        = 170240u;  // 3,072 B  (%512==256 BG1; <=1,536 half; ends 173,312)
constexpr uint32_t FV28_CHKF_OFF        = 173568u;  // 6,144 B  (%512==0 BG0; <=1,536 float; ends 179,712)
constexpr uint32_t FV28_BLK128F_OFF     = 179968u;  // 1,024 B  (%512==256 BG1; 4x64 float; ends 180,992)
constexpr uint32_t FV28_BLK1024F_OFF    = 181248u;  // 512 B    (%512==0 BG0; +0 L[64], +256 R[64]; ends 181,760)
constexpr uint32_t FV28_DMA_SCR_OFF     = 181760u;  // 256 B    (cold unaligned rand scratch)
constexpr uint32_t FV28_NZLIST_OFF      = 182016u;  // 3,072 B  (disjoint nzList; ends 185,088)
constexpr uint32_t FV28_OVMASK_OFF      = 185088u;  // 3,072 B  (%512==256 BG1; <=384 u64 ovMask; ends 188,160)
constexpr uint32_t FV28_IOTA704_OFF     = 188416u;  // 2,816 B  (permanent iotaU32[0..703]; ends 191,232)
constexpr uint32_t FV28_SEEDALL_OFF     = 191232u;  // 4,096 B  (permanent seedAll[512] int64; ends 195,328 <= 196,608!)

// ---- Phase 1 Setup Scratch (before Barrier 1; mutually disjoint!) ----
constexpr uint32_t FV28_P1_COLDMA_OFF   = 0u;       // 16,384 B
constexpr uint32_t FV28_P1_LO_OFF       = 16384u;   // 8,192 B
constexpr uint32_t FV28_P1_HI_OFF       = 24576u;   // 8,192 B
constexpr uint32_t FV28_P1_CF32_OFF     = 32768u;   // 8,192 B
constexpr uint32_t FV28_P1_C2TMP_OFF    = 40960u;   // 8,192 B
constexpr uint32_t FV28_P1_OUTCOL2_OFF  = 49152u;   // 4,096 B
constexpr uint32_t FV28_P1_OUTBM_OFF    = 53248u;   // 2,048 B
constexpr uint32_t FV28_P1_SEENF0_OFF   = 55296u;   // 8,192 B
constexpr uint32_t FV28_P1_SEENF1_OFF   = 63488u;   // 8,192 B
constexpr uint32_t FV28_P1_MA_OFF       = 71680u;   // 256 B
constexpr uint32_t FV28_P1_MB_OFF       = 71936u;   // 256 B
constexpr uint32_t FV28_P1_MC_OFF       = 72192u;   // 256 B
constexpr uint32_t FV28_P1_META_OFF     = 72448u;   // 256 B    (ends 72,704 < 82,432)
constexpr uint32_t FV28_P1_RPF_OFF      = 82432u;   // 8,704 B
constexpr uint32_t FV28_P1_RPNEG1_OFF   = 91136u;   // 256 B
constexpr uint32_t FV28_P1_RPMASK_OFF   = 91392u;   // 512 B
constexpr uint32_t FV28_P1_RPRAW_OFF    = 107520u;  // 16,640 B (ends 124,160 < 126,464)
constexpr uint32_t FV28_P1_R0DMA_OFF    = 126464u;  // 16,384 B
constexpr uint32_t FV28_P1_R0OUT_OFF    = 142848u;  // 512 B

// ---- Phase 2B LPT Scratch (inside [43,008 .. 62,464); r0[512] sits UNTOUCHED at FV28_R0_PERM_OFF!) ----
constexpr uint32_t FV28_L_SCR0_OFF      = 43008u;   // 2,048 B
constexpr uint32_t FV28_L_SCR1_OFF      = 45056u;   // 2,048 B
constexpr uint32_t FV28_L_SCR2_OFF      = 47104u;   // 2,048 B
constexpr uint32_t FV28_L_SCR3_OFF      = 49152u;   // 2,048 B
constexpr uint32_t FV28_L_S0F_OFF       = 51200u;   // 2,048 B
constexpr uint32_t FV28_L_E0F_OFF       = 53248u;   // 2,048 B
constexpr uint32_t FV28_L_KEYS_OFF      = 59392u;   // 2,048 B
constexpr uint32_t FV28_L_M0_OFF        = 61440u;   // 256 B
constexpr uint32_t FV28_L_M1_OFF        = 61696u;   // 256 B
constexpr uint32_t FV28_L_M2_OFF        = 61952u;   // 256 B
constexpr uint32_t FV28_L_M3_OFF        = 62208u;   // 256 B

struct Mode4FastV28Ctx {
    uint32_t nN32;
    uint32_t nE32;
    uint32_t B;
    uint32_t intWP;
    uint32_t intW1;
    uint32_t intWQ;
    uint32_t w1Shift;
    uint32_t myCnt;
    uint32_t deadBeg;
    uint32_t deadEnd;
    uint32_t wl;
    uint32_t os;
    uint32_t rowRandStrideElems;
    int32_t cachedPrev;
    uint32_t w1F32Bits;
    uint16_t wPHalfBits;
    uint16_t w1HalfBits;
    uint16_t wQHalfBits;
    uint16_t pad0;
};

__aicore__ inline uint32_t FloatToU32BitsFV28(float x) {
    union { float f; uint32_t u; } u;
    u.f = x;
    return u.u;
}

__aicore__ inline void FillDeadRowFV28(__ubuf__ int64_t *oRow, uint32_t jBeg, uint32_t wl, int64_t v) {
    #pragma clang loop unroll(disable)
    for (uint32_t j = jBeg; j <= wl; ++j) oRow[j] = v;
}

__aicore__ inline void BuildIota704FV28(__ubuf__ int32_t *dst) {
    #pragma clang loop unroll(disable)
    for (uint32_t k = 0u; k < 8u; ++k) dst[k] = static_cast<int32_t>(k);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    SetMaskNorm();
    set_vector_mask(0ULL, 0xFFULL);
    int32_t c8 = 8;
    vadds(dst + 8, dst, c8, 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, 0xFFFFULL);
    int32_t c16 = 16;
    vadds(dst + 16, dst, c16, 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    int32_t c32 = 32;
    vadds(dst + 32, dst, c32, 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    RawMaskFull();
    #pragma clang loop unroll(disable)
    for (uint32_t s = 64u; s < 704u; s <<= 1u) {
        uint32_t cnt = 704u - s;
        if (cnt > s) cnt = s;
        int32_t cs = static_cast<int32_t>(s);
        vadds(dst + s, dst, cs, static_cast<uint8_t>(cnt >> 6u), 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
    }
}

template <typename DT_RAND>
__aicore__ __attribute__((noinline, cold)) void LoadUnalignedRandColdFV28(
    const __gm__ DT_RAND *rdGm, uint32_t myCnt, uint32_t wl, uint32_t rowStrideBytes) {
    const __ubuf__ uint16_t *myW = UbPtr<uint16_t>(FV28_MYW_OFF);
    if constexpr (IsHalfType<DT_RAND>::value) {
        const uint32_t halfStrideBytes = AlignUp32(wl * 2u);
        for (uint32_t k = 0u; k < myCnt; ++k) {
            RawGmToUb(FV28_WH_OFF + 32768u + k * halfStrideBytes,
                      rdGm + static_cast<uint64_t>(myW[k]) * wl, wl);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
        const uint32_t rowStrideElems = rowStrideBytes >> 2u;
        const uint32_t halfStrideElems = halfStrideBytes >> 1u;
        for (uint32_t k = 0u; k < myCnt; ++k) {
            const __ubuf__ half *srcH = UbPtr<half>(FV28_WH_OFF + 32768u) + k * halfStrideElems;
            __ubuf__ float *dstF = UbPtr<float>(FV28_MYRAND_OFF) + k * rowStrideElems;
            for (uint32_t j = 0u; j < wl; ++j) dstF[j] = static_cast<float>(srcH[j]);
        }
    } else {
        for (uint32_t k = 0u; k < myCnt; ++k) {
            RawGmToUb(FV28_MYRAND_OFF + k * rowStrideBytes,
                      rdGm + static_cast<uint64_t>(myW[k]) * wl, wl);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
    }
}

// ============================================================================
// SetupFastV28 (EXACT #1771681 Barrier-2-Before-rdGm + f16; dead twoStage removed!)
// ============================================================================
template <typename DT_RAND>
__aicore__ __attribute__((noinline)) bool SetupFastV28(
    const __gm__ int64_t *rpGm, const __gm__ int64_t *clGm,
    const __gm__ int64_t *spGm, const __gm__ DT_RAND *rdGm, __gm__ int64_t *outGm,
    GM_ADDR rawWs,
    const __gm__ RandomWalkTilingData *td, uint32_t coreIdx, uint32_t numCores) {
    const uint32_t nN32 = static_cast<uint32_t>(td->numNodes);
    const uint32_t nE32 = static_cast<uint32_t>(td->numEdges);
    const uint32_t B    = td->batchSize;
    const uint32_t wl   = td->walkLength;
    const uint32_t os   = wl + 1u;
    const uint32_t numFullPages = nE32 >> 8u;
    const uint32_t tailStart    = numFullPages << 8u;
    const uint32_t tailLen      = nE32 - tailStart;

    const uint32_t numPairs = (numFullPages + 1u) >> 1u;
    const uint32_t pairsPerCore = (numPairs + numCores - 1u) / numCores;
    uint32_t pairBeg = coreIdx * pairsPerCore;
    if (pairBeg > numPairs) pairBeg = numPairs;
    uint32_t pairEnd = pairBeg + pairsPerCore;
    if (pairEnd > numPairs) pairEnd = numPairs;
    uint32_t pBeg = pairBeg << 1u;
    if (pBeg > numFullPages) pBeg = numFullPages;
    uint32_t pEnd = pairEnd << 1u;
    if (pEnd > numFullPages) pEnd = numFullPages;
    const uint32_t ownPages = pEnd - pBeg;
    const uint32_t tailCore = (numPairs < numCores) ? numPairs : (numCores - 1u);
    const bool hasTailWrite = (coreIdx == tailCore && tailLen > 0u);

    const uint32_t gmBmOff   = ((nE32 + 255u) >> 8u) << 9u;
    const uint32_t gmMetaOff = gmBmOff + (numFullPages << 8u);
    const uint32_t gmR0Off   = gmMetaOff + 1536u;

    const uint32_t r0Base = (numCores >= numPairs + 5u) ? (numCores - 4u) : 0u;
    const bool doR0 = (coreIdx >= r0Base && coreIdx < r0Base + 4u);
    const uint32_t r0Idx = coreIdx - r0Base;

    uint32_t dmaStart = 0u, dmaCnt = 0u;
    uint32_t colWriteStart = 0u, colWriteElems = 0u;
    if (ownPages > 0u) {
        dmaStart = pBeg << 8u;
        dmaCnt = (ownPages << 8u) + (hasTailWrite ? tailLen : 0u);
        colWriteStart = pBeg << 8u;
        colWriteElems = (ownPages + (hasTailWrite ? 1u : 0u)) << 8u;
    } else if (hasTailWrite) {
        dmaStart = tailStart;
        dmaCnt = tailLen;
        colWriteStart = tailStart;
        colWriteElems = 256u;
    }

    __gm__ uint8_t *outBytesGm = ((td->flags & RW_FLAG_USE_WS_SCRATCH) != 0u)
                                     ? reinterpret_cast<__gm__ uint8_t *>(rawWs)
                                     : reinterpret_cast<__gm__ uint8_t *>(outGm);

    // ---- PHASE 1A: Launch own col DMA + all-core rpGm + seedAll + 4-core r0 DMA! ----
    if (dmaCnt > 0u) {
        RawGmToUb(FV28_P1_COLDMA_OFF, clGm + dmaStart, dmaCnt);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    const uint32_t rpCnt = nN32 + 1u;
    RawGmToUb(FV28_P1_RPRAW_OFF, rpGm, rpCnt);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    RawGmToUb(FV28_SEEDALL_OFF, spGm, B);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID2);

    uint32_t r0WBeg = 0u, r0WCnt = 0u;
    if (doR0) {
        r0WBeg = r0Idx << 7u;
        if (r0WBeg < B) {
            r0WCnt = B - r0WBeg;
            if (r0WCnt > 128u) r0WCnt = 128u;
            RawGmToUb(FV28_P1_R0DMA_OFF, rdGm + static_cast<uint64_t>(r0WBeg) * wl, r0WCnt * wl);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
        }
    }

    int32_t c0 = 0;
    uint32_t z32 = 0u;
    float fZero = 0.0f;
    float fNeg1 = -1.0f;
    float fN = static_cast<float>(static_cast<int32_t>(nN32));
    uint32_t myOob = 0u;

    // ---- PHASE 1B: Narrow own col -> col2U16 + OOB check + compact 8-wide ST_B32 bm256! ----
    if (dmaCnt > 0u) {
        RawMaskFull();
        if (ownPages > 0u) {
            vector_dup(UbPtr<float>(FV28_P1_SEENF0_OFF), fZero, 32, 1, 1, 8, 0);
            if (ownPages > 1u) {
                vector_dup(UbPtr<float>(FV28_P1_SEENF1_OFF), fZero, 32, 1, 1, 8, 0);
            }
        }
        if (dmaCnt < colWriteElems) {
            const uint8_t repZero = static_cast<uint8_t>(colWriteElems >> 6u);
            vector_dup(UbPtr<int32_t>(FV28_P1_LO_OFF), c0, repZero, 1, 1, 8, 0);
            vector_dup(UbPtr<int32_t>(FV28_P1_HI_OFF), c0, repZero, 1, 1, 8, 0);
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        const uint32_t padElems = AlignUp256(dmaCnt);
        const uint8_t rep64 = static_cast<uint8_t>(padElems >> 6u);
        GatherMaskPat1NoWaitU32(UbPtr<uint32_t>(FV28_P1_LO_OFF), UbPtr<uint32_t>(FV28_P1_COLDMA_OFF), dmaCnt * 2u);
        GatherMaskPat2NoWaitU32(UbPtr<uint32_t>(FV28_P1_HI_OFF), UbPtr<uint32_t>(FV28_P1_COLDMA_OFF), dmaCnt * 2u);
        PipeBarrier<PIPE_V>();

        const uint8_t repCol = static_cast<uint8_t>(colWriteElems >> 6u);
        vshl(UbPtr<uint32_t>(FV28_P1_C2TMP_OFF), UbPtr<uint32_t>(FV28_P1_LO_OFF), 1u, repCol, 1, 1, 8, 8);
        vconv_s322f32(UbPtr<float>(FV28_P1_CF32_OFF), UbPtr<int32_t>(FV28_P1_LO_OFF), rep64, 1, 1, 8, 8);
        vcmpvs_eq(UbPtr<uint8_t>(FV28_P1_MC_OFF), UbPtr<int32_t>(FV28_P1_HI_OFF), c0, rep64, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        GatherMaskPat1NoWaitU16(UbPtr<uint16_t>(FV28_P1_OUTCOL2_OFF),
                                UbPtr<uint16_t>(FV28_P1_C2TMP_OFF), colWriteElems * 2u);
        vcmpvs_ge(UbPtr<uint8_t>(FV28_P1_MA_OFF), UbPtr<float>(FV28_P1_CF32_OFF), fZero, rep64, 1, 1, 8, 8);
        vcmpvs_lt(UbPtr<uint8_t>(FV28_P1_MB_OFF), UbPtr<float>(FV28_P1_CF32_OFF), fN, rep64, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(
            reinterpret_cast<__gm__ void *>(outBytesGm + FV28_GM_COL2_OFF + (colWriteStart << 1u)),
            reinterpret_cast<__ubuf__ void *>(static_cast<uintptr_t>(FV28_P1_OUTCOL2_OFF)),
            0, 1, static_cast<uint16_t>(colWriteElems >> 4u), 0, 0);

        vand(UbPtr<uint16_t>(FV28_P1_MA_OFF), UbPtr<uint16_t>(FV28_P1_MA_OFF),
             UbPtr<uint16_t>(FV28_P1_MB_OFF), 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vand(UbPtr<uint16_t>(FV28_P1_MA_OFF), UbPtr<uint16_t>(FV28_P1_MA_OFF),
             UbPtr<uint16_t>(FV28_P1_MC_OFF), 1, 1, 1, 1, 8, 8, 8);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        const __ubuf__ uint64_t *mA64 = UbPtr<uint64_t>(FV28_P1_MA_OFF);
        const uint32_t nWords = padElems >> 6u;
        uint64_t bad = 0ULL;
        for (uint32_t wi = 0u; wi < nWords; ++wi) bad |= ~mA64[wi];
        myOob = (bad != 0ULL) ? 1u : 0u;

        if (ownPages > 0u && __builtin_expect(myOob == 0u, 1)) {
            const uint32_t oneBits = 0x3F800000u;
            uint32_t slot = 0u;
            uint32_t pend = 0u;
            #pragma clang loop unroll(disable)
            for (uint32_t pi = 0u; pi < ownPages; ++pi) {
                if ((pend & (1u << slot)) != 0u) {
                    if (slot == 0u) WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    else            WaitFlag<HardEvent::V_S>(EVENT_ID1);
                    pend &= ~(1u << slot);
                }
                const uint32_t seenOff = (slot == 0u) ? FV28_P1_SEENF0_OFF : FV28_P1_SEENF1_OFF;
                __ubuf__ uint8_t * __restrict__ seenB = UbPtr<uint8_t>(seenOff);
                const __ubuf__ uint64_t * __restrict__ pCol64 = UbPtr<uint64_t>(FV28_P1_OUTCOL2_OFF + (pi << 9u));
                #pragma clang loop unroll(disable)
                for (uint32_t q = 0u; q < 64u; q += 2u) {
                    const uint64_t a0 = pCol64[q], a1 = pCol64[q + 1u];
                    *reinterpret_cast<__ubuf__ uint32_t *>(seenB + (((a0) & 0xFFEu) << 1u)) = oneBits;
                    *reinterpret_cast<__ubuf__ uint32_t *>(seenB + ((((a0) >> 16u) & 0xFFEu) << 1u)) = oneBits;
                    *reinterpret_cast<__ubuf__ uint32_t *>(seenB + ((((a0) >> 32u) & 0xFFEu) << 1u)) = oneBits;
                    *reinterpret_cast<__ubuf__ uint32_t *>(seenB + ((((a0) >> 48u) & 0xFFEu) << 1u)) = oneBits;
                    *reinterpret_cast<__ubuf__ uint32_t *>(seenB + (((a1) & 0xFFEu) << 1u)) = oneBits;
                    *reinterpret_cast<__ubuf__ uint32_t *>(seenB + ((((a1) >> 16u) & 0xFFEu) << 1u)) = oneBits;
                    *reinterpret_cast<__ubuf__ uint32_t *>(seenB + ((((a1) >> 32u) & 0xFFEu) << 1u)) = oneBits;
                    *reinterpret_cast<__ubuf__ uint32_t *>(seenB + ((((a1) >> 48u) & 0xFFEu) << 1u)) = oneBits;
                }
                if (slot == 0u) { SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0); }
                else            { SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1); }
                RawMaskFull();
                vcmpvs_ne(UbPtr<uint8_t>(FV28_P1_OUTBM_OFF + (pi << 8u)),
                          UbPtr<float>(seenOff), fZero, 32, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                if (pi + 2u < ownPages) {
                    vector_dup(UbPtr<float>(seenOff), fZero, 32, 1, 1, 8, 0);
                    PipeBarrier<PIPE_V>();
                    if (slot == 0u) SetFlag<HardEvent::V_S>(EVENT_ID0);
                    else            SetFlag<HardEvent::V_S>(EVENT_ID1);
                    pend |= (1u << slot);
                }
                slot ^= 1u;
            }
            if ((pend & 1u) != 0u) WaitFlag<HardEvent::V_S>(EVENT_ID0);
            if ((pend & 2u) != 0u) WaitFlag<HardEvent::V_S>(EVENT_ID1);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            copy_ubuf_to_gm(
                reinterpret_cast<__gm__ void *>(outBytesGm + gmBmOff + (pBeg << 8u)),
                reinterpret_cast<__ubuf__ void *>(static_cast<uintptr_t>(FV28_P1_OUTBM_OFF)),
                0, 1, static_cast<uint16_t>(ownPages << 3u), 0, 0);
        }
    }

    if (doR0) {
        __ubuf__ float *r0Out = UbPtr<float>(FV28_P1_R0OUT_OFF);
        if (r0WCnt > 0u) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
            const __ubuf__ DT_RAND *rDma = UbPtr<DT_RAND>(FV28_P1_R0DMA_OFF);
            #pragma clang loop unroll(disable)
            for (uint32_t i = 0u; i < r0WCnt; ++i) r0Out[i] = static_cast<float>(rDma[i * wl]);
        }
        #pragma clang loop unroll(disable)
        for (uint32_t i = r0WCnt; i < 128u; ++i) r0Out[i] = 0.0f;
        SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
        copy_ubuf_to_gm(
            reinterpret_cast<__gm__ void *>(outBytesGm + gmR0Off + (r0Idx << 9u)),
            reinterpret_cast<__ubuf__ void *>(static_cast<uintptr_t>(FV28_P1_R0OUT_OFF)),
            0, 1, 16, 0, 0);
    }

    {
        __ubuf__ uint32_t *meta = UbPtr<uint32_t>(FV28_P1_META_OFF);
        meta[0] = myOob;
        SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
        copy_ubuf_to_gm(
            reinterpret_cast<__gm__ void *>(outBytesGm + gmMetaOff + (coreIdx << 5u)),
            reinterpret_cast<__ubuf__ void *>(static_cast<uintptr_t>(FV28_P1_META_OFF)),
            0, 1, 1, 0, 0);
    }

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    {
        const uint8_t repRp = static_cast<uint8_t>((rpCnt + 63u) >> 6u);
        RawMaskFull();
        SetMaskCount();
        set_vector_mask(0ULL, static_cast<uint64_t>(rpCnt));
        vconv_s642f32r(UbPtr<float>(FV28_P1_RPF_OFF), UbPtr<int64_t>(FV28_P1_RPRAW_OFF), 1, 1, 1, 4, 8);
        SetMaskNorm();
        RawMaskFull();
        PipeBarrier<PIPE_V>();

        float fE = static_cast<float>(static_cast<int32_t>(nE32));
        vector_dup(UbPtr<float>(FV28_P1_RPNEG1_OFF), fNeg1, 1, 1, 1, 8, 0);
        vmins(UbPtr<float>(FV28_P1_RPRAW_OFF), UbPtr<float>(FV28_P1_RPF_OFF), fE, repRp, 1, 1, 8, 8);
        vcmpvs_ge(UbPtr<uint8_t>(FV28_P1_RPMASK_OFF), UbPtr<float>(FV28_P1_RPF_OFF), fZero, repRp, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        RawVselScalarF32(UbPtr<float>(FV28_P1_RPRAW_OFF), UbPtr<float>(FV28_P1_RPRAW_OFF),
                         UbPtr<uint8_t>(FV28_P1_RPMASK_OFF), UbPtr<float>(FV28_P1_RPNEG1_OFF),
                         static_cast<uint32_t>(repRp) << 6u);
        PipeBarrier<PIPE_V>();
        vconv_f322s32r(UbPtr<int32_t>(FV28_P1_RPRAW_OFF), UbPtr<float>(FV28_P1_RPRAW_OFF), repRp, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        GatherMaskPat1NoWaitU16(UbPtr<uint16_t>(FV28_RPI16_OFF), UbPtr<uint16_t>(FV28_P1_RPRAW_OFF),
                                static_cast<uint32_t>(repRp) * 64u * 2u);
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);

    // ---- BARRIER 1 ----
    PipeBarrier<PIPE_ALL>();
    AscendC::SyncAll<true>();
    PipeBarrier<PIPE_ALL>();

    // ---- PHASE 2: Contiguous 4KB-Staggered Compact Broadcast from HOT L2 `out`/ws -> UB[0..totalBcast)! ----
    const uint32_t totalBcast = gmR0Off + 2048u;
    const uint32_t splitMask = (totalBcast > 61440u) ? 15u : 7u;
    const uint32_t splitOff = (coreIdx & splitMask) << 12u;
    if (splitOff == 0u || splitOff >= totalBcast) {
        RawGmToUb(0u, outBytesGm, totalBcast);
    } else {
        RawGmToUb(splitOff, outBytesGm + splitOff, totalBcast - splitOff);
        RawGmToUb(0u, outBytesGm, splitOff);
    }

    // ---- BARRIER 2 (`out` is now 100% FREE BEFORE any cold HBM rdGm DMAs!) ----
    PipeBarrier<PIPE_ALL>();
    AscendC::SyncAll<true>();
    PipeBarrier<PIPE_ALL>();

    uint32_t anyOob = 0u;
    #pragma clang loop unroll(disable)
    for (uint32_t c = 0u; c < numCores; ++c) {
        anyOob |= UbPtr<uint32_t>(gmMetaOff + (c << 5u))[0];
    }
    if (__builtin_expect(anyOob != 0u, 0)) {
        return false;
    }

    RawMaskFull();
    int16_t z16 = 0;
    if (numFullPages > 0u) {
        vadds(UbPtr<int16_t>(FV28_BM_OFF), UbPtr<int16_t>(gmBmOff), z16,
              static_cast<uint8_t>(numFullPages), 1, 1, 8, 8);
    }
    vadds(UbPtr<float>(FV28_R0_PERM_OFF), UbPtr<float>(gmR0Off), fZero, 8, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    // ---- PHASE 2B: Compact surv1 PIPE_V vbitsort + vmrgsort4 (TC6: nGrp=1 -> ~0.18 us!) ----
    BuildIota704FV28(UbPtr<int32_t>(FV28_IOTA704_OFF));
    RawMaskFull();

    uint32_t nSurv1 = 0u;
    {
        __ubuf__ int32_t *s0I = UbPtr<int32_t>(FV28_L_SCR0_OFF);
        __ubuf__ float *s0F   = UbPtr<float>(FV28_L_SCR0_OFF);
        __ubuf__ int32_t *s1I = UbPtr<int32_t>(FV28_L_SCR1_OFF);
        __ubuf__ float *s1F   = UbPtr<float>(FV28_L_SCR1_OFF);
        __ubuf__ int32_t *s2I = UbPtr<int32_t>(FV28_L_SCR2_OFF);
        __ubuf__ float *s2F   = UbPtr<float>(FV28_L_SCR2_OFF);
        __ubuf__ int32_t *s3I = UbPtr<int32_t>(FV28_L_SCR3_OFF);
        __ubuf__ float *s3F   = UbPtr<float>(FV28_L_SCR3_OFF);

        vector_dup(s0I, c0, 8, 1, 1, 8, 0);
        vector_dup(s1I, c0, 8, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        GatherMaskPat1NoWaitU32(reinterpret_cast<__ubuf__ uint32_t *>(s0I),
                                UbPtr<uint32_t>(FV28_SEEDALL_OFF), B * 2u);
        GatherMaskPat2NoWaitU32(reinterpret_cast<__ubuf__ uint32_t *>(s1I),
                                UbPtr<uint32_t>(FV28_SEEDALL_OFF), B * 2u);
        PipeBarrier<PIPE_V>();

        vconv_s322f32(s2F, s0I, 8, 1, 1, 8, 8);
        vconv_s322f32(s3F, UbPtr<int32_t>(FV28_IOTA704_OFF), 8, 1, 1, 8, 8);
        vcmpvs_eq(UbPtr<uint8_t>(FV28_L_M2_OFF), s1I, c0, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vcmpvs_ge(UbPtr<uint8_t>(FV28_L_M0_OFF), s2F, fZero, 8, 1, 1, 8, 8);
        vcmpvs_lt(UbPtr<uint8_t>(FV28_L_M1_OFF), s2F, fN, 8, 1, 1, 8, 8);
        float fB = static_cast<float>(static_cast<int32_t>(B));
        vcmpvs_lt(UbPtr<uint8_t>(FV28_L_M3_OFF), s3F, fB, 8, 1, 1, 8, 8);
        int32_t nNM1 = static_cast<int32_t>(nN32 - 1u);
        vmaxs(s0I, s0I, c0, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vand(UbPtr<uint16_t>(FV28_L_M0_OFF), UbPtr<uint16_t>(FV28_L_M0_OFF), UbPtr<uint16_t>(FV28_L_M1_OFF), 1, 1, 1, 1, 8, 8, 8);
        vand(UbPtr<uint16_t>(FV28_L_M2_OFF), UbPtr<uint16_t>(FV28_L_M2_OFF), UbPtr<uint16_t>(FV28_L_M3_OFF), 1, 1, 1, 1, 8, 8, 8);
        vmins(s0I, s0I, nNM1, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vand(UbPtr<uint16_t>(FV28_L_M0_OFF), UbPtr<uint16_t>(FV28_L_M0_OFF), UbPtr<uint16_t>(FV28_L_M2_OFF), 1, 1, 1, 1, 8, 8, 8);
        vshl(reinterpret_cast<__ubuf__ uint32_t *>(s0I), reinterpret_cast<__ubuf__ uint32_t *>(s0I), 1u, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        int32_t c2I = 2;
        vadds(s3I, s0I, c2I, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vgather(UbPtr<uint16_t>(FV28_L_SCR1_OFF), reinterpret_cast<__ubuf__ uint32_t *>(s0I), FV28_RPI16_OFF, 8, 4);
        vgather(UbPtr<uint16_t>(FV28_L_SCR2_OFF), reinterpret_cast<__ubuf__ uint32_t *>(s3I), FV28_RPI16_OFF, 8, 4);
        PipeBarrier<PIPE_V>();
        vconv_s162f32(UbPtr<float>(FV28_L_S0F_OFF), UbPtr<int16_t>(FV28_L_SCR1_OFF), 8, 1, 1, 8, 4);
        vconv_s162f32(UbPtr<float>(FV28_L_E0F_OFF), UbPtr<int16_t>(FV28_L_SCR2_OFF), 8, 1, 1, 8, 4);
        PipeBarrier<PIPE_V>();
        vsub(s0F, UbPtr<float>(FV28_L_E0F_OFF), UbPtr<float>(FV28_L_S0F_OFF), 8, 1, 1, 1, 8, 8, 8);
        vcmpvs_ge(UbPtr<uint8_t>(FV28_L_M1_OFF), UbPtr<float>(FV28_L_S0F_OFF), fZero, 8, 1, 1, 8, 8);
        float fE = static_cast<float>(static_cast<int32_t>(nE32));
        vcmpvs_lt(UbPtr<uint8_t>(FV28_L_M2_OFF), UbPtr<float>(FV28_L_S0F_OFF), fE, 8, 1, 1, 8, 8);
        float fNear1 = 0.99999994f;
        vmaxs(s1F, UbPtr<float>(FV28_R0_PERM_OFF), fZero, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vcmpvs_gt(UbPtr<uint8_t>(FV28_L_M3_OFF), s0F, fZero, 8, 1, 1, 8, 8);
        vand(UbPtr<uint16_t>(FV28_L_M0_OFF), UbPtr<uint16_t>(FV28_L_M0_OFF), UbPtr<uint16_t>(FV28_L_M1_OFF), 1, 1, 1, 1, 8, 8, 8);
        vmins(s1F, s1F, fNear1, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vand(UbPtr<uint16_t>(FV28_L_M2_OFF), UbPtr<uint16_t>(FV28_L_M2_OFF), UbPtr<uint16_t>(FV28_L_M3_OFF), 1, 1, 1, 1, 8, 8, 8);
        vmul(s1F, s1F, s0F, 8, 1, 1, 1, 8, 8, 8);
        vconv_f322s32r(s2I, UbPtr<float>(FV28_L_S0F_OFF), 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vand(UbPtr<uint16_t>(FV28_L_M0_OFF), UbPtr<uint16_t>(FV28_L_M0_OFF), UbPtr<uint16_t>(FV28_L_M2_OFF), 1, 1, 1, 1, 8, 8, 8);
        vconv_f322s32f(s1I, s1F, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(s1I, s1I, s2I, 8, 1, 1, 1, 8, 8, 8);
        int32_t nEM1 = static_cast<int32_t>(nE32 - 1u);
        PipeBarrier<PIPE_V>();
        vmaxs(s1I, s1I, c0, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vmins(s1I, s1I, nEM1, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vshl(reinterpret_cast<__ubuf__ uint32_t *>(s1I), reinterpret_cast<__ubuf__ uint32_t *>(s1I), 1u, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vgather(UbPtr<uint16_t>(FV28_L_SCR2_OFF), reinterpret_cast<__ubuf__ uint32_t *>(s1I), 0u, 8, 4);
        PipeBarrier<PIPE_V>();
        vconv_s162f32(s1F, UbPtr<int16_t>(FV28_L_SCR2_OFF), 8, 1, 1, 8, 4);
        PipeBarrier<PIPE_V>();
        vconv_f322s32r(s1I, s1F, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vadds(s0I, s1I, c2I, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vgather(UbPtr<uint16_t>(FV28_L_SCR2_OFF), reinterpret_cast<__ubuf__ uint32_t *>(s1I), FV28_RPI16_OFF, 8, 4);
        vgather(UbPtr<uint16_t>(FV28_L_SCR3_OFF), reinterpret_cast<__ubuf__ uint32_t *>(s0I), FV28_RPI16_OFF, 8, 4);
        PipeBarrier<PIPE_V>();
        vconv_s162f32(s0F, UbPtr<int16_t>(FV28_L_SCR2_OFF), 8, 1, 1, 8, 4);
        vconv_s162f32(s2F, UbPtr<int16_t>(FV28_L_SCR3_OFF), 8, 1, 1, 8, 4);
        PipeBarrier<PIPE_V>();
        vsub(s1F, s2F, s0F, 8, 1, 1, 1, 8, 8, 8);
        vcmpvs_ge(UbPtr<uint8_t>(FV28_L_M1_OFF), s0F, fZero, 8, 1, 1, 8, 8);
        vcmpvs_lt(UbPtr<uint8_t>(FV28_L_M2_OFF), s0F, fE, 8, 1, 1, 8, 8);
        vmin(s2F, UbPtr<float>(FV28_L_E0F_OFF), s2F, 8, 1, 1, 1, 8, 8, 8);
        vmax(s3F, UbPtr<float>(FV28_L_S0F_OFF), s0F, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vcmpvs_gt(UbPtr<uint8_t>(FV28_L_M3_OFF), s1F, fZero, 8, 1, 1, 8, 8);
        vand(UbPtr<uint16_t>(FV28_L_M1_OFF), UbPtr<uint16_t>(FV28_L_M1_OFF), UbPtr<uint16_t>(FV28_L_M2_OFF), 1, 1, 1, 1, 8, 8, 8);
        vsub(s2F, s2F, s3F, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vand(UbPtr<uint16_t>(FV28_L_M1_OFF), UbPtr<uint16_t>(FV28_L_M1_OFF), UbPtr<uint16_t>(FV28_L_M3_OFF), 1, 1, 1, 1, 8, 8, 8);
        vmaxs(s2F, s2F, fZero, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vand(UbPtr<uint16_t>(FV28_SURV1_BM_OFF), UbPtr<uint16_t>(FV28_L_M0_OFF), UbPtr<uint16_t>(FV28_L_M1_OFF), 1, 1, 1, 1, 8, 8, 8);
        vsub(s1F, s1F, s2F, 8, 1, 1, 1, 8, 8, 8);
        vector_dup(UbPtr<float>(FV28_L_KEYS_OFF), fZero, 8, 1, 1, 8, 0);
        vector_dup(UbPtr<uint32_t>(FV28_L_SCR0_OFF), z32, 8, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        float fOne = 1.0f;
        vadds(s1F, s1F, fOne, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        nSurv1 = GatherMaskCntU32(
            UbPtr<uint32_t>(FV28_L_KEYS_OFF), UbPtr<uint32_t>(FV28_L_SCR1_OFF),
            UbPtr<uint32_t>(FV28_SURV1_BM_OFF), 512u);
        if (nSurv1 > 0u) {
            GatherMaskNoWaitU32(
                UbPtr<uint32_t>(FV28_L_SCR0_OFF), UbPtr<uint32_t>(FV28_IOTA704_OFF),
                UbPtr<uint32_t>(FV28_SURV1_BM_OFF), 512u);
            PipeBarrier<PIPE_V>();
        }
    }

    const __ubuf__ int64_t *seedAll = UbPtr<int64_t>(FV28_SEEDALL_OFF);
    __ubuf__ uint16_t *myW    = UbPtr<uint16_t>(FV28_MYW_OFF);
    __ubuf__ int64_t  *mySeed = UbPtr<int64_t>(FV28_MYSEED_OFF);
    uint32_t myCnt = 0u;
    uint32_t fullWaves = 0u, remSurv = 0u;
    if (nSurv1 > 0u) {
        const uint32_t nGrp128 = (nSurv1 + 127u) >> 7u;
        __ubuf__ float *sTmp = UbPtr<float>(FV28_WH_OFF + 8192u);
        __ubuf__ float *sDst = UbPtr<float>(FV28_WH_OFF + 12288u);
        vbitsort(sTmp, UbPtr<float>(FV28_L_KEYS_OFF), UbPtr<uint32_t>(FV28_L_SCR0_OFF),
                 static_cast<uint8_t>(nGrp128 << 2u));
        PipeBarrier<PIPE_V>();
        const uint64_t cfg4 = 1ULL | (0xFULL << 8);
        const uint64_t len32 = 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48);
        for (uint32_t g = 0u; g < nGrp128; ++g) {
            __ubuf__ float *base = sTmp + (g << 8u);
            __ubuf__ float *arr[4] = {base, base + 64u, base + 128u, base + 192u};
            vmrgsort4(sDst + (g << 8u), arr, len32, cfg4);
        }
        const __ubuf__ uint32_t *sortedW = reinterpret_cast<const __ubuf__ uint32_t *>(sDst);
        if (nGrp128 > 1u) {
            PipeBarrier<PIPE_V>();
            const uint64_t cfgN = 1ULL | (((1ULL << nGrp128) - 1ULL) << 8);
            const uint64_t len128 = 128ULL | (128ULL << 16) | (128ULL << 32) | (128ULL << 48);
            __ubuf__ float *arr2[4] = {
                sDst, sDst + 256u,
                sDst + ((nGrp128 > 2u) ? 512u : 0u),
                sDst + ((nGrp128 > 3u) ? 768u : 0u)
            };
            vmrgsort4(sTmp, arr2, len128, cfgN);
            sortedW = reinterpret_cast<const __ubuf__ uint32_t *>(sTmp);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        uint32_t wave = 0u, baseR = 0u;
        for (; baseR < nSurv1; ++wave, baseR += numCores) {
            const uint32_t rank = ((wave & 1u) == 0u) ? (baseR + coreIdx)
                                                      : (baseR + (numCores - 1u - coreIdx));
            if (rank < nSurv1) {
                const uint32_t w = sortedW[(rank << 1u) + 1u];
                myW[myCnt] = static_cast<uint16_t>(w);
                mySeed[myCnt] = seedAll[w];
                ++myCnt;
            }
        }
        if (baseR == nSurv1) {
            fullWaves = wave;
            remSurv = 0u;
        } else {
            fullWaves = wave - 1u;
            remSurv = nSurv1 - (baseR - numCores);
        }
    }

    const uint32_t rowBytes = wl * 4u;
    const uint32_t rowStrideBytes = AlignUp32(rowBytes);
    const uint32_t rowStrideElems = rowStrideBytes >> 2u;
    bool pendingRandMte2 = false;
    if (myCnt > 0u) {
        if constexpr (!IsHalfType<DT_RAND>::value) {
            const bool rdAligned32 = (((rowBytes & 31u) == 0u) && ((reinterpret_cast<uint64_t>(rdGm) & 31ULL) == 0ULL));
            if (__builtin_expect(rdAligned32, 1)) {
                const uint16_t nBlk = static_cast<uint16_t>(rowBytes >> 5u);
                const __gm__ uint8_t *rdBytesGm = reinterpret_cast<const __gm__ uint8_t *>(rdGm);
                for (uint32_t k = 0u; k < myCnt; ++k) {
                    copy_gm_to_ubuf(
                        reinterpret_cast<__ubuf__ void *>(static_cast<uintptr_t>(FV28_MYRAND_OFF + k * rowStrideBytes)),
                        reinterpret_cast<const __gm__ void *>(rdBytesGm + static_cast<uint64_t>(myW[k]) * rowBytes),
                        0, 1, nBlk, 0, 0);
                }
                SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
                pendingRandMte2 = true;
            } else {
                LoadUnalignedRandColdFV28<DT_RAND>(rdGm, myCnt, wl, rowStrideBytes);
            }
        } else {
            const uint32_t rowBytesH = wl * 2u;
            const bool rdAligned32H = (((rowBytesH & 31u) == 0u) && ((reinterpret_cast<uint64_t>(rdGm) & 31ULL) == 0ULL));
            if (__builtin_expect(rdAligned32H, 1)) {
                const uint16_t nBlk = static_cast<uint16_t>(rowBytesH >> 5u);
                const uint32_t halfStrideBytes = AlignUp32(rowBytesH);
                const __gm__ uint8_t *rdBytesGm = reinterpret_cast<const __gm__ uint8_t *>(rdGm);
                for (uint32_t k = 0u; k < myCnt; ++k) {
                    copy_gm_to_ubuf(
                        reinterpret_cast<__ubuf__ void *>(static_cast<uintptr_t>(FV28_WH_OFF + 32768u + k * halfStrideBytes)),
                        reinterpret_cast<const __gm__ void *>(rdBytesGm + static_cast<uint64_t>(myW[k]) * rowBytesH),
                        0, 1, nBlk, 0, 0);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                pendingRandMte2 = true;
            } else {
                LoadUnalignedRandColdFV28<DT_RAND>(rdGm, myCnt, wl, rowStrideBytes);
            }
        }
    }

    // Compact folded 4-chunk backwards col2U16 -> col2U32 expansion (identical to #1771681!)
    RawMaskFull();
    {
        uint32_t hi = nE32;
        #pragma clang loop unroll(disable)
        for (uint32_t lo = 10240u; lo >= 2560u; lo >>= 1u) {
            if (hi > lo) {
                const uint8_t rep = static_cast<uint8_t>(((hi - lo) + 63u) >> 6u);
                vconv_s162f32(UbPtr<float>(FV28_COL2U32_OFF) + lo, UbPtr<int16_t>(0u) + lo, rep, 1, 1, 8, 4);
                PipeBarrier<PIPE_V>();
                vconv_f322s32r(UbPtr<int32_t>(FV28_COL2U32_OFF) + lo, UbPtr<float>(FV28_COL2U32_OFF) + lo, rep, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                hi = lo;
            }
        }
        {
            const uint32_t cnt = hi;
            const uint8_t rep128 = static_cast<uint8_t>((cnt + 127u) >> 7u);
            const uint8_t rep64  = static_cast<uint8_t>((cnt + 63u) >> 6u);
            int16_t z16 = 0;
            vadds(UbPtr<int16_t>(FV28_WH_OFF), UbPtr<int16_t>(0u), z16, rep128, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vconv_s162f32(UbPtr<float>(FV28_COL2U32_OFF), UbPtr<int16_t>(FV28_WH_OFF), rep64, 1, 1, 8, 4);
            PipeBarrier<PIPE_V>();
            vconv_f322s32r(UbPtr<int32_t>(FV28_COL2U32_OFF), UbPtr<float>(FV28_COL2U32_OFF), rep64, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
        }
        const uint32_t zBase = (nE32 + 7u) & ~7u;
        vector_dup(UbPtr<uint32_t>(FV28_COL2U32_OFF) + zBase, z32, 2, 1, 1, 8, 0);
        half hW1 = static_cast<half>(static_cast<int32_t>(td->intW1));
        half hWQ = static_cast<half>(static_cast<int32_t>(td->intWQ));
        vector_dup(UbPtr<half>(FV28_CW1H_OFF), hW1, 16, 1, 1, 8, 0);
        vector_dup(UbPtr<half>(FV28_CONST_OFF), hWQ, 1, 1, 1, 8, 0);
        if constexpr (IsHalfType<DT_RAND>::value) {
            if (pendingRandMte2) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                PipeBarrier<PIPE_V>();
                const uint32_t totF = myCnt * rowStrideElems;
                const uint8_t repH = static_cast<uint8_t>((totF + 63u) >> 6u);
                vconv_f162f32(UbPtr<float>(FV28_MYRAND_OFF), UbPtr<half>(FV28_WH_OFF + 32768u), repH, 1, 1, 8, 4);
                PipeBarrier<PIPE_V>();
                pendingRandMte2 = false;
            }
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }

    if constexpr (!IsHalfType<DT_RAND>::value) {
        if (pendingRandMte2) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
        }
    }

    const uint32_t nLight    = numCores - remSurv;
    const uint32_t halfC     = numCores >> 1u;
    const uint32_t deadC     = (nLight >= 8u) ? nLight : ((halfC >= 8u) ? halfC : numCores);
    const uint32_t lightRank = ((fullWaves & 1u) == 0u) ? ((numCores - 1u) - coreIdx) : coreIdx;
    uint32_t deadBeg = 0u, deadEnd = 0u;
    if (lightRank < deadC) {
        const uint32_t qD = B / deadC;
        const uint32_t rD = B - qD * deadC;
        const uint32_t add = (lightRank < rD) ? lightRank : rD;
        deadBeg = lightRank * qD + add;
        deadEnd = deadBeg + qD + ((lightRank < rD) ? 1u : 0u);
    }

    __ubuf__ Mode4FastV28Ctx *ctx = UbPtr<Mode4FastV28Ctx>(FV28_CTX_OFF);
    ctx->nN32 = nN32;
    ctx->nE32 = nE32;
    ctx->B = B;
    ctx->intWP = td->intWP;
    ctx->intW1 = td->intW1;
    ctx->intWQ = td->intWQ;
    ctx->w1Shift = 63u - ClzU64(static_cast<uint64_t>(td->intW1));
    ctx->myCnt = myCnt;
    ctx->deadBeg = deadBeg;
    ctx->deadEnd = deadEnd;
    ctx->wl = wl;
    ctx->os = os;
    ctx->rowRandStrideElems = rowStrideElems;
    ctx->cachedPrev = -1;
    ctx->w1F32Bits = FloatToU32BitsFV28(static_cast<float>(static_cast<int32_t>(td->intW1)));
    ctx->wPHalfBits = HalfToU16Bits(static_cast<half>(static_cast<int32_t>(td->intWP)));
    ctx->w1HalfBits = HalfToU16Bits(static_cast<half>(static_cast<int32_t>(td->intW1)));
    ctx->wQHalfBits = HalfToU16Bits(static_cast<half>(static_cast<int32_t>(td->intWQ)));
    return true;
}

// ============================================================================
// INLINE Walk Helpers (ALL inlined inside TRUE ZERO-CALL LEAF WalkSurv1LeafFastV28!)
// ============================================================================
__aicore__ inline void TreeOrTilesFV28(__ubuf__ uint16_t *dst16, uint32_t tA, uint32_t tB) {
    const uint32_t n = tB - tA;
    if (n == 0u) return;
    __ubuf__ uint16_t *bm16 = UbPtr<uint16_t>(FV28_BM_OFF);
    if (n == 1u) {
        int16_t z16 = 0;
        vadds(reinterpret_cast<__ubuf__ int16_t *>(dst16),
              reinterpret_cast<__ubuf__ int16_t *>(bm16 + (tA << 7u)), z16, 1, 1, 1, 8, 8);
        return;
    }
    if (n == 2u) {
        vor(dst16, bm16 + (tA << 7u), bm16 + ((tA + 1u) << 7u), 1, 1, 1, 1, 8, 8, 8);
        return;
    }
    __ubuf__ uint16_t *acc = UbPtr<uint16_t>(FV28_WH_OFF);
    uint32_t w = (n <= 4u) ? 2u : ((n <= 8u) ? 4u : ((n <= 16u) ? 8u : 16u));
    const uint32_t initPair = (n >= (w << 1u)) ? w : (n - w);
    vor(acc, bm16 + (tA << 7u), bm16 + ((tA + w) << 7u), static_cast<uint8_t>(initPair), 1, 1, 1, 8, 8, 8);
    if (initPair < w) {
        int16_t z16 = 0;
        vadds(reinterpret_cast<__ubuf__ int16_t *>(acc + (initPair << 7u)),
              reinterpret_cast<__ubuf__ int16_t *>(bm16 + ((tA + initPair) << 7u)),
              z16, static_cast<uint8_t>(w - initPair), 1, 1, 8, 8);
    }
    uint32_t k = tA + (w << 1u);
    while (k < tB) {
        const uint32_t chunk = ((tB - k) < w) ? (tB - k) : w;
        PipeBarrier<PIPE_V>();
        vor(acc, acc, bm16 + (k << 7u), static_cast<uint8_t>(chunk), 1, 1, 1, 8, 8, 8);
        k += w;
    }
    while (w > 2u) {
        w >>= 1u;
        PipeBarrier<PIPE_V>();
        vor(acc, acc, acc + (w << 7u), static_cast<uint8_t>(w), 1, 1, 1, 8, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    vor(dst16, acc, acc + 128u, 1, 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void BuildWeightFV28(
    __ubuf__ Mode4FastV28Ctx *ctx, int32_t prevI32, uint32_t psU, uint32_t peU) {
    half hWQ = HalfFromU16(ctx->wQHalfBits);
    half hW1 = HalfFromU16(ctx->w1HalfBits);
    half hWP = HalfFromU16(ctx->wPHalfBits);
    RawMaskFull();

    const uint32_t t0 = (psU + 255u) >> 8u;
    const uint32_t t1 = peU >> 8u;

    if (t0 < t1) {
        TreeOrTilesFV28(UbPtr<uint16_t>(FV28_CONST_OFF + 256u), t0, t1);
        PipeBarrier<PIPE_V>();
        RawVselScalarF16(UbPtr<half>(FV28_WLUT_OFF), UbPtr<half>(FV28_CW1H_OFF),
                         UbPtr<uint8_t>(FV28_CONST_OFF + 256u), UbPtr<half>(FV28_CONST_OFF), 2048u);
    } else {
        vector_dup(UbPtr<half>(FV28_WLUT_OFF), hWQ, 16, 1, 1, 8, 0);
    }

    const uint32_t lEnd = (t0 < t1) ? (t0 << 8u) : peU;
    const uint32_t rStart = (t0 < t1) ? (t1 << 8u) : peU;
    const uint32_t lLen = (lEnd > psU) ? (lEnd - psU) : 0u;
    const uint32_t rLen = (peU > rStart) ? (peU - rStart) : 0u;
    const uint32_t totFringe = lLen + rLen;
    const uint32_t pU = static_cast<uint32_t>(prevI32);

    if (totFringe > 0u && totFringe <= 24u) {
        SetFlag<HardEvent::V_S>(EVENT_ID1);
        WaitFlag<HardEvent::V_S>(EVENT_ID1);
        __ubuf__ uint16_t *wU16 = UbPtr<uint16_t>(FV28_WLUT_OFF);
        const __ubuf__ uint32_t *col2 = UbPtr<uint32_t>(FV28_COL2U32_OFF);
        const uint16_t w1Bits = ctx->w1HalfBits;
        for (uint32_t e = psU; e < lEnd; ++e) wU16[col2[e] >> 1u] = w1Bits;
        for (uint32_t e = rStart; e < peU; ++e) wU16[col2[e] >> 1u] = w1Bits;
        wU16[pU] = ctx->wPHalfBits;
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
    } else if (totFringe > 24u) {
        PipeBarrier<PIPE_V>();
        __ubuf__ int32_t *col2I32 = UbPtr<int32_t>(FV28_COL2U32_OFF);
        __ubuf__ uint32_t *scr0 = UbPtr<uint32_t>(FV28_WH_OFF);
        __ubuf__ half *q1H = UbPtr<half>(FV28_CHKH_OFF);

        const uint32_t lBase = psU & ~7u;
        const uint32_t lLead = psU & 7u;
        const uint32_t lSpan = lLead + lLen;
        const uint32_t lNB = (lLen > 0u) ? ((lSpan + 127u) >> 7u) : 0u;
        const uint32_t rBase = rStart & ~7u;
        const uint32_t rLead = rStart & 7u;
        const uint32_t rSpan = rLead + rLen;
        const uint32_t rNB = (rLen > 0u) ? ((rSpan + 127u) >> 7u) : 0u;
        const uint32_t rOff = lNB << 7u;
        const uint32_t totNB = lNB + rNB;

        RawMaskFull();
        int32_t z0 = 0;
        if (lNB > 0u) {
            vadds(reinterpret_cast<__ubuf__ int32_t *>(scr0), col2I32 + lBase, z0,
                  static_cast<uint8_t>(lNB << 1u), 1, 1, 8, 8);
        }
        if (rNB > 0u) {
            vadds(reinterpret_cast<__ubuf__ int32_t *>(scr0 + rOff), col2I32 + rBase, z0,
                  static_cast<uint8_t>(rNB << 1u), 1, 1, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        vgather(reinterpret_cast<__ubuf__ uint16_t *>(q1H), scr0, FV28_WLUT_OFF, 8, static_cast<uint8_t>(totNB));
        PipeBarrier<PIPE_V>();

        for (uint32_t fi = 0u; fi < 2u; ++fi) {
            const uint32_t fNB   = (fi == 0u) ? lNB : rNB;
            if (fNB == 0u) continue;
            const uint32_t fLead = (fi == 0u) ? lLead : rLead;
            const uint32_t fSpan = (fi == 0u) ? lSpan : rSpan;
            __ubuf__ half *fPtr  = q1H + ((fi == 0u) ? 0u : rOff);
            if (fLead > 0u) {
                set_vector_mask(0ULL, (1ULL << fLead) - 1ULL);
                vector_dup(fPtr, hW1, 1, 1, 1, 8, 0);
            }
            const uint32_t fAl = fNB << 7u;
            if (fSpan < fAl) {
                const uint32_t tb = fNB - 1u;
                const uint32_t v = fSpan - (tb << 7u);
                const uint64_t m0 = (v >= 64u) ? 0ULL : ~((1ULL << v) - 1ULL);
                const uint64_t m1 = (v >= 64u) ? ~((1ULL << (v - 64u)) - 1ULL) : ~0ULL;
                if (tb == 0u && fLead > 0u) PipeBarrier<PIPE_V>();
                set_vector_mask(m1, m0);
                vector_dup(fPtr + (tb << 7u), hW1, 1, 1, 1, 8, 0);
            }
        }
        RawMaskFull();
        PipeBarrier<PIPE_V>();

        vcmpvs_ne(UbPtr<uint8_t>(FV28_ACC_OFF), q1H, hW1, static_cast<uint8_t>(totNB), 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        const uint32_t uCnt = GatherMaskCntU32(
            UbPtr<uint32_t>(FV28_CHKH_OFF), scr0, UbPtr<uint32_t>(FV28_ACC_OFF), totNB << 7u);

        if (__builtin_expect(uCnt == 0u, 0)) {
            set_vector_mask(0ULL, 1ULL << (pU & 15u));
            vector_dup(UbPtr<half>(FV28_WLUT_OFF) + (pU & ~15u), hWP, 1, 1, 1, 8, 0);
            RawMaskFull();
            PipeBarrier<PIPE_V>();
        } else {
            __ubuf__ uint16_t *wU16 = UbPtr<uint16_t>(FV28_WLUT_OFF);
            const uint16_t w1Bits = ctx->w1HalfBits;
            const __ubuf__ uint32_t *un32 = UbPtr<uint32_t>(FV28_CHKH_OFF);
            const __ubuf__ uint64_t *un64 = reinterpret_cast<const __ubuf__ uint64_t *>(un32);
            const uint32_t nPairs = uCnt >> 1u;
            uint32_t pi = 0u;
            for (; pi + 2u <= nPairs; pi += 2u) {
                const uint64_t p0 = un64[pi];
                const uint64_t p1 = un64[pi + 1u];
                wU16[static_cast<uint32_t>(p0) >> 1u] = w1Bits;
                wU16[static_cast<uint32_t>(p0 >> 32u) >> 1u] = w1Bits;
                wU16[static_cast<uint32_t>(p1) >> 1u] = w1Bits;
                wU16[static_cast<uint32_t>(p1 >> 32u) >> 1u] = w1Bits;
            }
            for (uint32_t k = pi << 1u; k < uCnt; ++k) wU16[un32[k] >> 1u] = w1Bits;
            wU16[pU] = ctx->wPHalfBits;
            SetFlag<HardEvent::S_V>(EVENT_ID1);
            WaitFlag<HardEvent::S_V>(EVENT_ID1);
        }
    } else {
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 1ULL << (pU & 15u));
        vector_dup(UbPtr<half>(FV28_WLUT_OFF) + (pU & ~15u), hWP, 1, 1, 1, 8, 0);
        RawMaskFull();
        PipeBarrier<PIPE_V>();
    }
    ctx->cachedPrev = prevI32;
}

__aicore__ inline void GatherExtSegmentPipeVFV28(
    uint32_t segLo, uint32_t segHi,
    uint32_t wHBlkOff, uint32_t chkRepOff, uint32_t blk128RepOff, uint32_t slotIdx,
    uint32_t &outBase, uint32_t &outNB, uint32_t &outSuper) {
    const uint32_t deg = segHi - segLo;
    const uint32_t base = segLo & ~7u;
    const uint32_t lead = segLo & 7u;
    const uint32_t span = lead + deg;
    const uint32_t nB = (span + 127u) >> 7u;
    const uint32_t repChk64 = (nB + 7u) >> 3u;
    const uint32_t repBlk64 = (nB + 63u) >> 6u;
    outBase = base;
    outNB = nB;
    outSuper = repChk64;

    __ubuf__ half *wH = UbPtr<half>(FV28_WH_OFF) + (wHBlkOff << 7u);
    __ubuf__ half *chkH = UbPtr<half>(FV28_CHKH_OFF) + (chkRepOff << 6u);
    __ubuf__ float *chkF = UbPtr<float>(FV28_CHKF_OFF) + (chkRepOff << 6u);
    __ubuf__ float *blk128F = UbPtr<float>(FV28_BLK128F_OFF) + (blk128RepOff << 6u);
    __ubuf__ float *blk1024F = UbPtr<float>(FV28_BLK1024F_OFF) + (slotIdx << 6u);

    RawMaskFull();
    vgather(reinterpret_cast<__ubuf__ uint16_t *>(wH),
            UbPtr<uint32_t>(FV28_COL2U32_OFF) + base,
            FV28_WLUT_OFF, 8, static_cast<uint8_t>(nB));
    PipeBarrier<PIPE_V>();

    half hZero = HalfFromU16(0u);
    if (lead > 0u) {
        set_vector_mask(0ULL, (1ULL << lead) - 1ULL);
        vector_dup(wH, hZero, 1, 1, 1, 8, 0);
    }
    const uint32_t al = nB << 7u;
    if (span < al) {
        const uint32_t tb = nB - 1u;
        const uint32_t v = span - (tb << 7u);
        const uint64_t m0 = (v >= 64u) ? 0ULL : ~((1ULL << v) - 1ULL);
        const uint64_t m1 = (v >= 64u) ? ~((1ULL << (v - 64u)) - 1ULL) : ~0ULL;
        if (tb == 0u && lead > 0u) PipeBarrier<PIPE_V>();
        set_vector_mask(m1, m0);
        vector_dup(wH + (tb << 7u), hZero, 1, 1, 1, 8, 0);
    }
    RawMaskFull();
    PipeBarrier<PIPE_V>();

    const uint32_t totChunks = nB << 3u;
    const uint32_t alChunks = repChk64 << 6u;
    float fZero = 0.0f;

    vcgadd(chkH, wH, static_cast<int32_t>(nB), 1, 1, 8);
    vector_dup(blk128F, fZero, static_cast<uint8_t>(repBlk64), 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();

    if (totChunks < alChunks) {
        const uint32_t v = totChunks - (alChunks - 64u);
        set_vector_mask(0ULL, ~((1ULL << v) - 1ULL));
        vector_dup(chkH + (alChunks - 64u), hZero, 1, 1, 1, 8, 0);
        RawMaskFull();
        PipeBarrier<PIPE_V>();
    }
    vconv_f162f32(chkF, chkH, static_cast<uint8_t>(repChk64), 1, 1, 8, 4);
    PipeBarrier<PIPE_V>();
    vcgadd(blk128F, chkF, static_cast<int32_t>(repChk64), 1, 1, 8);
    PipeBarrier<PIPE_V>();
    vcgadd(blk1024F, blk128F, static_cast<int32_t>(repBlk64), 1, 1, 8);
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t *>(chkF), chkF, static_cast<uint8_t>(repChk64), 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t *>(blk128F), blk128F, static_cast<uint8_t>(repBlk64), 1, 1, 8, 8);
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t *>(blk1024F), blk1024F, 1, 1, 1, 8, 8);
}

__aicore__ inline int64_t ScanGatheredExtFV28(
    __ubuf__ Mode4FastV28Ctx *ctx, uint32_t segLo, uint32_t segHi, uint32_t base, uint32_t nB, uint32_t nSuper,
    uint32_t wHBlkOff, uint32_t chkRepOff, uint32_t blk128RepOff, uint32_t slotIdx, uint32_t rem) {
    const __ubuf__ uint32_t *blk1024I = UbPtr<uint32_t>(FV28_BLK1024F_OFF) + (slotIdx << 6u);
    const __ubuf__ uint32_t *blk128I  = UbPtr<uint32_t>(FV28_BLK128F_OFF) + (blk128RepOff << 6u);
    const __ubuf__ uint32_t *chkI     = UbPtr<uint32_t>(FV28_CHKF_OFF) + (chkRepOff << 6u);
    const __ubuf__ uint16_t *wU16     = UbPtr<uint16_t>(FV28_WH_OFF) + (wHBlkOff << 7u);
    const __ubuf__ uint32_t *col2     = UbPtr<uint32_t>(FV28_COL2U32_OFF);

    uint32_t winS = nSuper - 1u;
    for (uint32_t s = 0u; s < nSuper; ++s) {
        const uint32_t sw = blk1024I[s];
        if (rem < sw) { winS = s; break; }
        rem -= sw;
    }
    const uint32_t bLo = winS << 3u;
    uint32_t bHi = bLo + 8u;
    if (bHi > nB) bHi = nB;
    uint32_t winB = bHi - 1u;
    for (uint32_t b = bLo; b < bHi; ++b) {
        const uint32_t bw = blk128I[b];
        if (rem < bw) { winB = b; break; }
        rem -= bw;
    }
    const __ubuf__ uint32_t *chkPtr = chkI + (winB << 3u);
    uint32_t winG = 7u;
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t gw = chkPtr[g];
        if (rem < gw) { winG = g; break; }
        rem -= gw;
    }
    const uint16_t w1B = ctx->w1HalfBits;
    const uint16_t wQB = ctx->wQHalfBits;
    const uint32_t w1 = ctx->intW1;
    const uint32_t wQ = ctx->intWQ;
    const uint32_t wP = ctx->intWP;
    const uint32_t gStart = base + (winB << 7u) + (winG << 4u);
    const uint32_t eLo = (gStart < segLo) ? segLo : gStart;
    const uint32_t eHi = (gStart + 16u > segHi) ? segHi : (gStart + 16u);
    for (uint32_t e = eLo; e < eHi; ++e) {
        const uint16_t hb = wU16[e - base];
        const uint32_t ew = (hb == w1B) ? w1 : ((hb == wQB) ? wQ : wP);
        if (rem < ew) return static_cast<int64_t>(col2[e] >> 1u);
        rem -= ew;
    }
    return static_cast<int64_t>(col2[segHi - 1u] >> 1u);
}

__aicore__ inline void EmitOverlapNzPipeVFV28(
    uint32_t maskUbOff, uint32_t nzListUbOff, uint32_t segLo, uint32_t segHi, int32_t prevI32,
    uint32_t &outBase, uint32_t &outLead, uint32_t &outSpan, uint32_t &outNU32) {
    const uint32_t deg = segHi - segLo;
    const uint32_t base = segLo & ~7u;
    const uint32_t lead = segLo & 7u;
    const uint32_t span = lead + deg;
    const uint32_t totalRep64 = (span + 63u) >> 6u;
    const uint32_t nU32 = (span + 31u) >> 5u;
    const uint32_t rep32 = (nU32 + 63u) >> 6u;
    outBase = base;
    outLead = lead;
    outSpan = span;
    outNU32 = nU32;

    const int32_t prev2 = prevI32 << 1;
    RawMaskFull();
    uint32_t doneRep = 0u;
    while (doneRep < totalRep64) {
        uint32_t chunkRep = totalRep64 - doneRep;
        if (chunkRep > 252u) chunkRep = 252u;
        vcmpvs_eq(UbPtr<uint8_t>(maskUbOff) + (doneRep << 3u),
                  UbPtr<int32_t>(FV28_COL2U32_OFF) + base + (doneRep << 6u),
                  prev2, static_cast<uint8_t>(chunkRep), 1, 1, 8, 8);
        doneRep += chunkRep;
    }
    PipeBarrier<PIPE_V>();
    int32_t z0 = 0;
    vcmpvs_eq(UbPtr<uint8_t>(FV28_ACC_OFF), UbPtr<int32_t>(maskUbOff), z0,
              static_cast<uint8_t>(rep32), 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vnot(UbPtr<uint16_t>(FV28_ACC_OFF), UbPtr<uint16_t>(FV28_ACC_OFF), 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    SetMaskCount();
    set_vector_mask(0ULL, static_cast<uint64_t>(nU32));
    vreducev2(UbPtr<uint32_t>(nzListUbOff), UbPtr<uint32_t>(FV28_IOTA704_OFF),
              UbPtr<uint32_t>(FV28_ACC_OFF), 1, 1, 0, 8, 1);
    SetMaskNorm();
    ResetMask();
}

__aicore__ inline uint32_t CountOverlapRetNzFV28(
    uint32_t maskUbOff, uint32_t nzListUbOff, uint32_t nzCnt,
    uint32_t lead, uint32_t span, uint32_t nU32) {
    if (nzCnt == 0u) return 0u;
    const __ubuf__ uint32_t *m32 = UbPtr<uint32_t>(maskUbOff);
    const __ubuf__ uint32_t *nz = UbPtr<uint32_t>(nzListUbOff);
    const uint32_t lastU32 = nU32 - 1u;
    uint32_t cnt = 0u;
    for (uint32_t k = 0u; k < nzCnt; ++k) {
        const uint32_t wi = nz[k];
        uint32_t bits = m32[wi];
        if (wi == 0u && lead > 0u) bits &= (~0u << lead);
        if (wi == lastU32) {
            const uint32_t hi = span - (wi << 5u);
            if (hi < 32u) bits &= ((1u << hi) - 1u);
        }
        if (bits != 0u) cnt += PopcountU64(static_cast<uint64_t>(bits));
    }
    return cnt;
}

__aicore__ inline int64_t SelectInOverlapNzFV28(
    __ubuf__ Mode4FastV28Ctx *ctx, uint32_t maskUbOff, uint32_t nzListUbOff, uint32_t nzCnt,
    uint32_t segLo, uint32_t segHi, uint32_t base, uint32_t lead, uint32_t span, uint32_t nU32,
    uint32_t cntRet, int32_t prevI32, uint32_t remTarget) {
    const __ubuf__ uint32_t *col2 = UbPtr<uint32_t>(FV28_COL2U32_OFF);
    const uint32_t w1Sh = ctx->w1Shift;
    if (cntRet == 0u) {
        uint32_t idx = segLo + (remTarget >> w1Sh);
        if (idx >= segHi) idx = segHi - 1u;
        return static_cast<int64_t>(col2[idx] >> 1u);
    }
    const uint32_t wP = ctx->intWP;
    const __ubuf__ uint32_t *m32 = UbPtr<uint32_t>(maskUbOff);
    const __ubuf__ uint32_t *nz = UbPtr<uint32_t>(nzListUbOff);
    const uint32_t lastU32 = nU32 - 1u;
    uint32_t curPos = segLo;
    for (uint32_t k = 0u; k < nzCnt; ++k) {
        const uint32_t wi = nz[k];
        uint32_t bits = m32[wi];
        if (wi == 0u && lead > 0u) bits &= (~0u << lead);
        if (wi == lastU32) {
            const uint32_t hi = span - (wi << 5u);
            if (hi < 32u) bits &= ((1u << hi) - 1u);
        }
        uint64_t b64 = static_cast<uint64_t>(bits);
        while (b64 != 0ULL) {
            const uint64_t lsb = b64 & (~b64 + 1ULL);
            b64 ^= lsb;
            const uint32_t hitPos = base + (wi << 5u) + (63u - ClzU64(lsb));
            const uint32_t gapW = (hitPos - curPos) << w1Sh;
            if (remTarget < gapW) {
                return static_cast<int64_t>(col2[curPos + (remTarget >> w1Sh)] >> 1u);
            }
            remTarget -= gapW;
            if (remTarget < wP) return static_cast<int64_t>(prevI32);
            remTarget -= wP;
            curPos = hitPos + 1u;
        }
    }
    uint32_t idx = curPos + (remTarget >> w1Sh);
    if (idx >= segHi) idx = segHi - 1u;
    return static_cast<int64_t>(col2[idx] >> 1u);
}

__aicore__ inline int64_t SampleDirectVgatherFV28(
    __ubuf__ Mode4FastV28Ctx *ctx, uint32_t cs, uint32_t ce,
    int32_t prevI32, uint32_t psU, uint32_t peU, float rVal) {
    const uint32_t deg = ce - cs;
    uint32_t ovL = ce, ovR = ce;
    {
        const uint32_t tL = (cs > psU) ? cs : psU;
        const uint32_t tR = (ce < peU) ? ce : peU;
        if (tR > tL && (tR - tL) >= 128u) { ovL = tL; ovR = tR; }
    }
    const uint32_t lenM = ovR - ovL;
    const uint32_t w1 = ctx->intW1;
    const uint32_t wP = ctx->intWP;
    const int32_t dWP = static_cast<int32_t>(wP) - static_cast<int32_t>(w1);
    const uint32_t rBits = FloatToU32BitsFV28(rVal);

    if (lenM == deg && dWP == 0) {
        const __ubuf__ uint32_t *col2 = UbPtr<uint32_t>(FV28_COL2U32_OFF);
        uint32_t off = FloorFloatBitsMulDegLeaf(rBits, deg);
        if (__builtin_expect(off >= deg, 0)) off = deg - 1u;
        return static_cast<int64_t>(col2[cs + off] >> 1u);
    }

    const uint32_t lenL = ovL - cs;
    const uint32_t lenR = ce - ovR;
    const bool hasL = (lenL > 0u);
    const bool hasR = (lenR > 0u);
    const uint32_t nSeg = (hasL ? 1u : 0u) + (hasR ? 1u : 0u);
    const uint32_t s0Lo = hasL ? cs : ovR;
    const uint32_t s0Hi = hasL ? ovL : ce;
    const uint32_t s1Lo = ovR;
    const uint32_t s1Hi = ce;

    if (nSeg > 0u && prevI32 != ctx->cachedPrev) {
        BuildWeightFV28(ctx, prevI32, psU, peU);
    }

    // Launch EmitOverlapNz FIRST so scalar CountOverlapRetNz runs 100% IN PARALLEL with GatherExt!
    uint32_t mBase = 0u, mLead = 0u, mSpan = 0u, mNU32 = 0u;
    const bool doOvNz = (lenM > 0u && dWP != 0);
    if (doOvNz) {
        EmitOverlapNzPipeVFV28(FV28_OVMASK_OFF, FV28_NZLIST_OFF, ovL, ovR, prevI32, mBase, mLead, mSpan, mNU32);
        SetFlag<HardEvent::V_S>(EVENT_ID3);
    }

    uint32_t s0Base = 0u, s0NB = 0u, s0Sup = 0u;
    uint32_t s1Base = 0u, s1NB = 0u, s1Sup = 0u;
    uint32_t s1WHOff = 0u, s1ChkOff = 0u, s1BlkOff = 0u;
    if (nSeg > 0u) {
        uint32_t curWHOff = 0u, curChkOff = 0u, curBlkOff = 0u;
        #pragma clang loop unroll(disable)
        for (uint32_t si = 0u; si < nSeg; ++si) {
            const uint32_t cLo = (si == 0u) ? s0Lo : s1Lo;
            const uint32_t cHi = (si == 0u) ? s0Hi : s1Hi;
            uint32_t b = 0u, nb = 0u, sup = 0u;
            GatherExtSegmentPipeVFV28(cLo, cHi, curWHOff, curChkOff, curBlkOff, si, b, nb, sup);
            if (si == 0u) {
                s0Base = b; s0NB = nb; s0Sup = sup;
            } else {
                s1Base = b; s1NB = nb; s1Sup = sup;
                s1WHOff = curWHOff; s1ChkOff = curChkOff; s1BlkOff = curBlkOff;
            }
            curChkOff += sup;
            curWHOff += (sup << 3u);
            curBlkOff += ((nb + 63u) >> 6u);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID2);
    }

    uint32_t nzCnt = 0u;
    uint32_t cntRetM = 0u;
    if (doOvNz) {
        WaitFlag<HardEvent::V_S>(EVENT_ID3);
        nzCnt = static_cast<uint32_t>(get_rsvd_cnt());
        cntRetM = CountOverlapRetNzFV28(FV28_OVMASK_OFF, FV28_NZLIST_OFF, nzCnt, mLead, mSpan, mNU32);
    }

    uint32_t t0W = 0u;
    uint32_t t1W = 0u;
    if (nSeg > 0u) {
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        const __ubuf__ uint32_t *b0I = UbPtr<uint32_t>(FV28_BLK1024F_OFF);
        for (uint32_t s = 0u; s < s0Sup; ++s) t0W += b0I[s];
        if (nSeg > 1u) {
            const __ubuf__ uint32_t *b1I = b0I + 64u;
            for (uint32_t s = 0u; s < s1Sup; ++s) t1W += b1I[s];
        }
    }

    const uint32_t wL = hasL ? t0W : 0u;
    const uint32_t wM = (lenM > 0u)
                            ? static_cast<uint32_t>(static_cast<int32_t>(lenM * w1) + static_cast<int32_t>(cntRetM) * dWP)
                            : 0u;
    const uint32_t wR = hasR ? (hasL ? t1W : t0W) : 0u;
    const uint32_t totW = wL + wM + wR;
    uint32_t rem = FloorFloatBitsMulDegLeaf(rBits, totW);
    if (__builtin_expect(rem >= totW, 0)) rem = totW - 1u;

    bool useS1 = false;
    if (rem >= wL) {
        rem -= wL;
        if (rem < wM) {
            return SelectInOverlapNzFV28(ctx, FV28_OVMASK_OFF, FV28_NZLIST_OFF, nzCnt, ovL, ovR, mBase, mLead, mSpan, mNU32, cntRetM, prevI32, rem);
        }
        rem -= wM;
        useS1 = hasL;
    }
    return ScanGatheredExtFV28(
        ctx,
        useS1 ? s1Lo : s0Lo, useS1 ? s1Hi : s0Hi,
        useS1 ? s1Base : s0Base, useS1 ? s1NB : s0NB, useS1 ? s1Sup : s0Sup,
        useS1 ? s1WHOff : 0u, useS1 ? s1ChkOff : 0u, useS1 ? s1BlkOff : 0u,
        useS1 ? 1u : 0u, rem);
}

// ============================================================================
// WalkSurv1LeafFastV28 (TRUE ZERO-CALL HOT -O3 LEAF <= 6 KB -> ZERO X30 SPILLS!)
// ============================================================================
__aicore__ __attribute__((noinline)) void WalkSurv1LeafFastV28(__gm__ int64_t *outGm) {
    __ubuf__ Mode4FastV28Ctx *ctx = UbPtr<Mode4FastV28Ctx>(FV28_CTX_OFF);
    const uint32_t myCnt = ctx->myCnt;
    if (myCnt == 0u) return;
    const uint32_t wl = ctx->wl;
    const uint32_t os = ctx->os;
    const uint32_t nE32 = ctx->nE32;
    const uint32_t rowStrideElems = ctx->rowRandStrideElems;
    const __ubuf__ int16_t  *rpI16  = UbPtr<int16_t>(FV28_RPI16_OFF);
    const __ubuf__ uint32_t *col2   = UbPtr<uint32_t>(FV28_COL2U32_OFF);
    const __ubuf__ uint16_t *myW    = UbPtr<uint16_t>(FV28_MYW_OFF);
    const __ubuf__ int64_t  *mySeed = UbPtr<int64_t>(FV28_MYSEED_OFF);
    const __ubuf__ float    *myRand = UbPtr<float>(FV28_MYRAND_OFF);

    uint32_t outSlot = 0u;
    uint32_t pendingMask = 0u;

    for (uint32_t k = 0u; k < myCnt; ++k) {
        const uint32_t w = myW[k];
        int64_t v = mySeed[k];
        const __ubuf__ float *rRow = myRand + k * rowStrideElems;
        __ubuf__ int64_t *oRow = AcquireOutSlotReg(outSlot, pendingMask, FV28_OUT0_OFF, FV28_OUT1_OFF);
        oRow[0] = v;

        const uint32_t v0u = static_cast<uint32_t>(v);
        const int32_t s0 = rpI16[v0u];
        const int32_t e0 = rpI16[v0u + 1u];
        const uint32_t d0 = static_cast<uint32_t>(e0 - s0);
        uint32_t off0 = 0u;
        if (d0 > 1u) {
            off0 = FloorFloatBitsMulDegLeaf(FloatToU32BitsFV28(rRow[0]), d0);
            if (__builtin_expect(off0 >= d0, 0)) off0 = d0 - 1u;
        }
        int32_t prev = static_cast<int32_t>(v0u);
        uint32_t psU = static_cast<uint32_t>(s0);
        uint32_t peU = static_cast<uint32_t>(e0);
        v = static_cast<int64_t>(col2[psU + off0] >> 1u);
        oRow[1] = v;

        for (uint32_t step = 1u; step < wl; ++step) {
            const uint32_t vu = static_cast<uint32_t>(v);
            const int32_t st32 = rpI16[vu];
            const int32_t en32 = rpI16[vu + 1u];
            if (static_cast<uint32_t>(st32) >= nE32 || en32 <= st32) {
                FillDeadRowFV28(oRow, step + 1u, wl, v);
                break;
            }
            const uint32_t cs = static_cast<uint32_t>(st32);
            const uint32_t ce = static_cast<uint32_t>(en32);
            int64_t nextV;
            if (ce - cs == 1u) {
                nextV = static_cast<int64_t>(col2[cs] >> 1u);
            } else {
                nextV = SampleDirectVgatherFV28(ctx, cs, ce, prev, psU, peU, rRow[step]);
            }
            prev = static_cast<int32_t>(vu);
            psU = cs;
            peU = ce;
            v = nextV;
            oRow[step + 1u] = v;
        }
        FlushOutSlotReg(outGm, static_cast<uint64_t>(w) * os, os, outSlot, pendingMask,
                        FV28_OUT0_OFF, FV28_OUT1_OFF);
    }
    DrainOutSlotsReg(pendingMask);
}

// Ultra-rare 1-in-10^7 FP32 step-0 boundary guard (COLD OUTLINED!)
template <typename DT_RAND>
__aicore__ __attribute__((noinline, cold)) void WalkRareBoundaryColdFV28(
    __ubuf__ Mode4FastV28Ctx *ctx, const __gm__ DT_RAND *rdGm, uint32_t w,
    int32_t prev, int64_t v, __ubuf__ int64_t *oRow) {
    const uint32_t wl = ctx->wl;
    const uint32_t nE32 = ctx->nE32;
    RawGmToUb(FV28_MYRAND_OFF, rdGm + static_cast<uint64_t>(w) * wl, wl);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
    const __ubuf__ DT_RAND *rRow = UbPtr<DT_RAND>(FV28_MYRAND_OFF);
    const __ubuf__ int16_t  *rpI16 = UbPtr<int16_t>(FV28_RPI16_OFF);
    const __ubuf__ uint32_t *col2  = UbPtr<uint32_t>(FV28_COL2U32_OFF);
    const int64_t w1 = static_cast<int64_t>(ctx->intW1);
    const int64_t wQ = static_cast<int64_t>(ctx->intWQ);
    const int64_t wP = static_cast<int64_t>(ctx->intWP);
    const uint32_t nN32 = ctx->nN32;

    for (uint32_t step = 1u; step < wl; ++step) {
        const uint32_t vu = static_cast<uint32_t>(v);
        const int32_t st32 = rpI16[vu];
        const int32_t en32 = rpI16[vu + 1u];
        if (static_cast<uint32_t>(st32) >= nE32 || en32 <= st32) {
            FillDeadRowFV28(oRow, step + 1u, wl, v);
            return;
        }
        const uint32_t cs = static_cast<uint32_t>(st32);
        const uint32_t ce = static_cast<uint32_t>(en32);
        int64_t nextV = static_cast<int64_t>(col2[ce - 1u] >> 1u);
        if (ce - cs > 1u) {
            int32_t ps = -1, pe = -1;
            if (static_cast<uint32_t>(prev) < nN32) {
                ps = rpI16[static_cast<uint32_t>(prev)];
                pe = rpI16[static_cast<uint32_t>(prev) + 1u];
            }
            __ubuf__ uint32_t *inP = UbPtr<uint32_t>(FV28_WH_OFF);
            for (uint32_t i = 0u; i < 64u; ++i) inP[i] = 0u;
            if (ps >= 0 && pe > ps) {
                for (uint32_t e = static_cast<uint32_t>(ps); e < static_cast<uint32_t>(pe); ++e) {
                    const uint32_t dst = col2[e] >> 1u;
                    inP[dst >> 5u] |= (1u << (dst & 31u));
                }
            }
            int64_t totW = 0;
            for (uint32_t e = cs; e < ce; ++e) {
                const uint32_t dst = col2[e] >> 1u;
                totW += (static_cast<int32_t>(dst) == prev) ? wP : (((inP[dst >> 5u] >> (dst & 31u)) & 1u) ? w1 : wQ);
            }
            int64_t rem = FloorRandMulDegUb<DT_RAND>(rRow[step], totW);
            if (rem >= totW) rem = totW - 1;
            for (uint32_t e = cs; e < ce; ++e) {
                const uint32_t dst = col2[e] >> 1u;
                const int64_t ew = (static_cast<int32_t>(dst) == prev) ? wP : (((inP[dst >> 5u] >> (dst & 31u)) & 1u) ? w1 : wQ);
                if (rem < ew) { nextV = static_cast<int64_t>(dst); break; }
                rem -= ew;
            }
        }
        prev = static_cast<int32_t>(vu);
        v = nextV;
        oRow[step + 1u] = v;
    }
}

// Separate tiny noinline dead-pass so WalkSurv1LeafFastV28 remains a 100% zero-call leaf!
template <typename DT_RAND>
__aicore__ __attribute__((noinline)) void WalkDeadRowsFastV28(
    const __gm__ DT_RAND *rdGm, __gm__ int64_t *outGm) {
    __ubuf__ Mode4FastV28Ctx *ctx = UbPtr<Mode4FastV28Ctx>(FV28_CTX_OFF);
    const uint32_t deadBeg = ctx->deadBeg;
    const uint32_t deadEnd = ctx->deadEnd;
    if (deadBeg >= deadEnd) return;
    const uint32_t wl = ctx->wl;
    const uint32_t os = ctx->os;
    const uint32_t nE32 = ctx->nE32;
    const uint64_t uN = static_cast<uint64_t>(ctx->nN32);
    const __ubuf__ int16_t  *rpI16   = UbPtr<int16_t>(FV28_RPI16_OFF);
    const __ubuf__ uint32_t *col2    = UbPtr<uint32_t>(FV28_COL2U32_OFF);
    const __ubuf__ uint64_t *survBm  = UbPtr<uint64_t>(FV28_SURV1_BM_OFF);
    const __ubuf__ int64_t  *seedAll = UbPtr<int64_t>(FV28_SEEDALL_OFF);
    const __ubuf__ float    *r0Perm  = UbPtr<float>(FV28_R0_PERM_OFF);

    uint32_t outSlot = 0u;
    uint32_t pendingMask = 0u;

    #pragma clang loop unroll(disable)
    for (uint32_t w = deadBeg; w < deadEnd; ++w) {
        if ((survBm[w >> 6u] & (1ULL << (w & 63u))) != 0ULL) continue;
        int64_t v = seedAll[w];
        __ubuf__ int64_t *oRow = AcquireOutSlotReg(outSlot, pendingMask, FV28_OUT0_OFF, FV28_OUT1_OFF);
        oRow[0] = v;
        uint32_t v0u = static_cast<uint32_t>(v);
        int32_t s0 = -1, e0 = -1;
        if (static_cast<uint64_t>(v) < uN) {
            s0 = rpI16[v0u];
            e0 = rpI16[v0u + 1u];
        }
        if (static_cast<uint32_t>(s0) >= nE32 || e0 <= s0) {
            FillDeadRowFV28(oRow, 1u, wl, v);
        } else {
            const uint32_t d0 = static_cast<uint32_t>(e0 - s0);
            uint32_t off0 = 0u;
            if (d0 > 1u) {
                off0 = FloorFloatBitsMulDegLeaf(FloatToU32BitsFV28(r0Perm[w]), d0);
                if (__builtin_expect(off0 >= d0, 0)) off0 = d0 - 1u;
            }
            int32_t prev = static_cast<int32_t>(v0u);
            v = static_cast<int64_t>(col2[static_cast<uint32_t>(s0) + off0] >> 1u);
            oRow[1] = v;
            const uint32_t v1u = static_cast<uint32_t>(v);
            const int32_t s1 = rpI16[v1u];
            const int32_t e1 = rpI16[v1u + 1u];
            if (__builtin_expect(static_cast<uint32_t>(s1) >= nE32 || e1 <= s1, 1)) {
                FillDeadRowFV28(oRow, 2u, wl, v);
            } else {
                WalkRareBoundaryColdFV28<DT_RAND>(ctx, rdGm, w, prev, v, oRow);
            }
        }
        FlushOutSlotReg(outGm, static_cast<uint64_t>(w) * os, os, outSlot, pendingMask,
                        FV28_OUT0_OFF, FV28_OUT1_OFF);
    }
    DrainOutSlotsReg(pendingMask);
}

template <typename DT_RAND>
__aicore__ inline void RunBiasedMediumFastV28(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out,
    GM_ADDR rawWs, const __gm__ RandomWalkTilingData *td) {
    const uint32_t B = td->batchSize;
    if (B == 0u) return;
    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t numCores = static_cast<uint32_t>(GetBlockNum());

    const bool ok = SetupFastV28<DT_RAND>(
        reinterpret_cast<const __gm__ int64_t *>(rowptr),
        reinterpret_cast<const __gm__ int64_t *>(col),
        reinterpret_cast<const __gm__ int64_t *>(seed),
        reinterpret_cast<const __gm__ DT_RAND *>(rand),
        reinterpret_cast<__gm__ int64_t *>(out),
        rawWs, td, coreIdx, numCores);
    if (__builtin_expect(!ok, 0)) {
        RunBiasedOobColFallbackM4(rowptr, col, seed, rand, out, td, coreIdx, numCores, IsHalfType<DT_RAND>::value);
        return;
    }

    WalkSurv1LeafFastV28(reinterpret_cast<__gm__ int64_t *>(out));
    WalkDeadRowsFastV28<DT_RAND>(
        reinterpret_cast<const __gm__ DT_RAND *>(rand),
        reinterpret_cast<__gm__ int64_t *>(out));
}

}  // namespace
