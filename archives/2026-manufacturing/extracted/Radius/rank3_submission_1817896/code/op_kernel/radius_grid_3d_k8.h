// 3D Single-Batch Zero-Workspace Spatial-Hash Streaming Kernel (FP32, K=8)
// =========================================================================
//    repeats in Pass A0, Pass A1, and Stage B Collect! Frees 8 KB offX!
// 2. seqIdx vgather replaces 4-barrier vconv/vmuls/vconv index recovery!
// 3. 3x2x5 = 30 cubic micro-cells with 1-micro-lag overlapped Stage C MTE3 +
// 5. Pipelined per-Z-slab OVERLAPPED Stage C MTE3 (interleaved outRow0/outRow1,
// 6. Helper functions (no macro bloat -> 0% icache miss) + +64 guard padding (14/14 bad=0)!
// =========================================================================

__aicore__ static inline void PrepFlush24K8(
    __ubuf__ const uint32_t *qIdx,
    __ubuf__ const uint32_t *resJ,
    __ubuf__ int32_t *qOrigBuf,
    __ubuf__ int32_t *lo0Buf,
    __ubuf__ int32_t *lo1Buf,
    __ubuf__ int32_t *hiBuf,
    __ubuf__ int64_t *stgC0,
    __ubuf__ int64_t *stgC1,
    uint32_t mBase,
    uint32_t qn,
    bool &mte3Busy)
{
    constexpr uint32_t K = 8U;
    const uint32_t nSlots = qn * K;
    const uint8_t  repAll = static_cast<uint8_t>((nSlots + 63U) >> 6);
    const uint8_t  repS64 = static_cast<uint8_t>((nSlots + 31U) >> 5);
    const uint8_t  bRep   = static_cast<uint8_t>((qn + 7U) >> 3);

    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qOrigBuf), const_cast<__ubuf__ uint32_t *>(qIdx + mBase), 1U, 8U, bRep);
    vadds(lo1Buf, reinterpret_cast<__ubuf__ int32_t *>(const_cast<__ubuf__ uint32_t *>(resJ + mBase * K)), -1, repAll, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmins(hiBuf, lo1Buf, 0, repAll, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vor(reinterpret_cast<__ubuf__ int16_t *>(lo0Buf),
        reinterpret_cast<__ubuf__ int16_t *>(qOrigBuf),
        reinterpret_cast<__ubuf__ int16_t *>(hiBuf),
        repAll, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    if (mte3Busy) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        mte3Busy = false;
    }
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vconv_s322s64(stgC0, lo0Buf, repS64, 1U, 1U, 8U, 4U);
    vconv_s322s64(stgC1, lo1Buf, repS64, 1U, 1U, 8U, 4U);
    set_vector_mask(~0ULL, ~0ULL);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
}

__aicore__ static inline void EmitFlush24Mte3K8(
    __gm__ int64_t *outRow0,
    __gm__ int64_t *outRow1,
    __ubuf__ const uint32_t *qIdx,
    __ubuf__ int64_t *stgC0,
    __ubuf__ int64_t *stgC1,
    uint32_t mBase,
    uint32_t qn,
    bool &mte3Busy)
{
    constexpr uint32_t K = 8U;
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    for (uint32_t g = 0U; g < qn; ++g) {
        const uint64_t qOff = static_cast<uint64_t>(qIdx[mBase + g]) * 8ULL;
        copy_ubuf_to_gm(outRow0 + qOff, stgC0 + g * K, 0, 1, 2, 0, 0);
        copy_ubuf_to_gm(outRow1 + qOff, stgC1 + g * K, 0, 1, 2, 0, 0);
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    mte3Busy = true;
}

__aicore__ static inline void RunWave1SliceK8(
    uint32_t mBase, uint32_t aCnt, uint32_t mCnt,
    uint32_t ignoreSame, float r2Val,
    __ubuf__ const float *qX, __ubuf__ const float *qY, __ubuf__ const float *qZ,
    __ubuf__ const uint32_t *qIdx,
    __ubuf__ const float *mX0, __ubuf__ const float *mX1, __ubuf__ const float *mX2,
    __ubuf__ const uint32_t *mXJ,
    __ubuf__ float *d2Buf, __ubuf__ float *tmpA, __ubuf__ float *tmpB,
    __ubuf__ float *qBrcb0, __ubuf__ float *qBrcb1, __ubuf__ float *qBrcb2,
    __ubuf__ uint64_t *hitMask, __ubuf__ uint64_t *mBuf0,
    __ubuf__ uint32_t *resJ, __ubuf__ uint16_t *fillArr)
{
    (void)ignoreSame; (void)qIdx; (void)mBuf0; (void)fillArr;
    constexpr uint32_t K = 8U;
    const uint32_t cRep0  = (mCnt + 63U) >> 6;
    const uint32_t maskStride = (cRep0 <= 4U) ? 4U : 8U; // 32B or 64B aligned per query
    const uint32_t rowF   = cRep0 << 6;
    const uint8_t  rowBlk = static_cast<uint8_t>(cRep0 << 3);
    const uint32_t qWayR  = MinU32(24U, MinU32(6144U / rowF, 128U / maskStride));
    const uint32_t qWay   = (qWayR >= 8U) ? (qWayR & ~7U) : qWayR;
    float r2s = r2Val;

    #pragma nounroll
    for (uint32_t qb = 0U; qb < aCnt; qb += qWay) {
        const uint32_t qn   = MinU32(qWay, aCnt - qb);
        const uint8_t  qn8  = static_cast<uint8_t>(qn);
        const uint8_t  totR = static_cast<uint8_t>(qn * cRep0);
        const uint32_t bRep = (qn + 7U) >> 3;

        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qBrcb0), reinterpret_cast<__ubuf__ uint32_t *>(const_cast<__ubuf__ float *>(qX + mBase + qb)), 1U, 8U, bRep);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qBrcb1), reinterpret_cast<__ubuf__ uint32_t *>(const_cast<__ubuf__ float *>(qY + mBase + qb)), 1U, 8U, bRep);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qBrcb2), reinterpret_cast<__ubuf__ uint32_t *>(const_cast<__ubuf__ float *>(qZ + mBase + qb)), 1U, 8U, bRep);
        pipe_barrier(PIPE_V);

        for (uint32_t r = 0U; r < cRep0; ++r) {
            vsub(tmpA + r * 64U, const_cast<__ubuf__ float *>(mX0 + r * 64U), qBrcb0, qn8, 1U, 1U, 0U, rowBlk, 0U, 1U);
            vsub(tmpB + r * 64U, const_cast<__ubuf__ float *>(mX1 + r * 64U), qBrcb1, qn8, 1U, 1U, 0U, rowBlk, 0U, 1U);
        }
        pipe_barrier(PIPE_V);
        vmul(d2Buf, tmpA, tmpA, totR, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vmla(d2Buf, tmpB, tmpB, totR, 1U, 1U, 1U, 8U, 8U, 8U);
        for (uint32_t r = 0U; r < cRep0; ++r) {
            vsub(tmpA + r * 64U, const_cast<__ubuf__ float *>(mX2 + r * 64U), qBrcb2, qn8, 1U, 1U, 0U, rowBlk, 0U, 1U);
        }
        pipe_barrier(PIPE_V);
        vmla(d2Buf, tmpA, tmpA, totR, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        if (cRep0 == maskStride) {
            vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(hitMask), d2Buf, r2s, totR, 1U, 1U, 1U, 8U);
        } else {
            const uint8_t cRep8 = static_cast<uint8_t>(cRep0);
            for (uint32_t g = 0U; g < qn; ++g) {
                vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(hitMask + g * maskStride), d2Buf + g * rowF, r2s, cRep8, 1U, 1U, 1U, 8U);
            }
        }
        set_vector_mask(0ULL, 0xFFULL);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(tmpA), 0, qn8, 1U, 1U, rowBlk, 0U);
        pipe_barrier(PIPE_V);

        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(mCnt));
        for (uint32_t g = 0U; g < qn; ++g) {
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tmpA) + g * rowF,
                      const_cast<__ubuf__ uint32_t *>(mXJ),
                      reinterpret_cast<__ubuf__ uint32_t *>(hitMask + g * maskStride),
                      1U, 1U, 0U, 8U, 0U);
        }
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        pipe_barrier(PIPE_V);

        copy_ubuf_to_ubuf(resJ + (mBase + qb) * K, reinterpret_cast<__ubuf__ uint32_t *>(tmpA),
                          0, static_cast<uint16_t>(qn), 1U, static_cast<uint16_t>(rowBlk - 1U), 0U);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ __attribute__((noinline)) static void RunWave2SliceK8(
    uint32_t aSt, uint32_t aCnt, uint32_t cCnt, uint32_t ignoreSame, float r2Val)
{
    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    __ubuf__ const uint16_t *actLoc = reinterpret_cast<__ubuf__ const uint16_t *>(ub + 188416U);
    __ubuf__ const float    *qX     = reinterpret_cast<__ubuf__ const float    *>(ub + 144640U);
    __ubuf__ const float    *qY     = reinterpret_cast<__ubuf__ const float    *>(ub + 148224U);
    __ubuf__ const float    *qZ     = reinterpret_cast<__ubuf__ const float    *>(ub + 151808U);
    __ubuf__ const uint32_t *qIdx   = reinterpret_cast<__ubuf__ const uint32_t *>(ub + 155392U);
    __ubuf__ const float    *p0     = reinterpret_cast<__ubuf__ const float    *>(ub + 133376U);
    __ubuf__ const float    *p1     = reinterpret_cast<__ubuf__ const float    *>(ub + 136192U);
    __ubuf__ const float    *p2     = reinterpret_cast<__ubuf__ const float    *>(ub + 139008U);
    __ubuf__ const uint32_t *pJ     = reinterpret_cast<__ubuf__ const uint32_t *>(ub + 141824U);
    __ubuf__ float    *d2Buf   = reinterpret_cast<__ubuf__ float    *>(ub + 0U);
    __ubuf__ float    *tmpA    = reinterpret_cast<__ubuf__ float    *>(ub + 24576U);
    __ubuf__ float    *tmpB    = reinterpret_cast<__ubuf__ float    *>(ub + 49152U);
    __ubuf__ float    *qBrcb0  = reinterpret_cast<__ubuf__ float    *>(ub + 73728U);
    __ubuf__ float    *qBrcb1  = reinterpret_cast<__ubuf__ float    *>(ub + 74752U);
    __ubuf__ float    *qBrcb2  = reinterpret_cast<__ubuf__ float    *>(ub + 75776U);
    __ubuf__ float    *pack0   = reinterpret_cast<__ubuf__ float    *>(ub + 80768U);
    __ubuf__ float    *pack1   = reinterpret_cast<__ubuf__ float    *>(ub + 80896U);
    __ubuf__ float    *pack2   = reinterpret_cast<__ubuf__ float    *>(ub + 81024U);
    __ubuf__ uint64_t *hitMask = reinterpret_cast<__ubuf__ uint64_t *>(ub + 76800U);
    __ubuf__ uint32_t *resJ    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 158976U);
    __ubuf__ uint16_t *fillArr = reinterpret_cast<__ubuf__ uint16_t *>(ub + 186624U);
    constexpr uint32_t QWAY_W2 = 32U;
    constexpr uint32_t K       = 8U;
    float r2s = r2Val;

    for (uint32_t qb = 0U; qb < aCnt; qb += QWAY_W2) {
        const uint32_t qn   = MinU32(QWAY_W2, aCnt - qb);
        const uint32_t bRep = (qn + 7U) >> 3;
        for (uint32_t g = 0U; g < qn; ++g) {
            const uint32_t qiLoc = static_cast<uint32_t>(actLoc[aSt + qb + g]);
            pack0[g] = qX[qiLoc]; pack1[g] = qY[qiLoc]; pack2[g] = qZ[qiLoc];
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qBrcb0), reinterpret_cast<__ubuf__ uint32_t *>(pack0), 1U, 8U, bRep);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qBrcb1), reinterpret_cast<__ubuf__ uint32_t *>(pack1), 1U, 8U, bRep);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qBrcb2), reinterpret_cast<__ubuf__ uint32_t *>(pack2), 1U, 8U, bRep);
        pipe_barrier(PIPE_V);
        for (uint32_t cb = 0U; cb < cCnt; cb += 64U) {
            const uint32_t cn = MinU32(64U, cCnt - cb);
            const uint64_t vm = (cn == 64U) ? ~0ULL : ((1ULL << cn) - 1ULL);
            vsub(tmpA, const_cast<__ubuf__ float *>(p0 + cb), qBrcb0, qn, 1U, 1U, 0U, 8U, 0U, 1U);
            vsub(tmpB, const_cast<__ubuf__ float *>(p1 + cb), qBrcb1, qn, 1U, 1U, 0U, 8U, 0U, 1U);
            pipe_barrier(PIPE_V);
            vmul(d2Buf, tmpA, tmpA, qn, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vmla(d2Buf, tmpB, tmpB, qn, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(tmpA, const_cast<__ubuf__ float *>(p2 + cb), qBrcb2, qn, 1U, 1U, 0U, 8U, 0U, 1U);
            pipe_barrier(PIPE_V);
            vmla(d2Buf, tmpA, tmpA, qn, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(hitMask), d2Buf, r2s, qn, 1U, 1U, 1U, 8U);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            for (uint32_t g = 0U; g < qn; ++g) {
                uint64_t bits = hitMask[g] & vm;
                if (bits == 0ULL) continue;
                const uint32_t qiLoc = static_cast<uint32_t>(actLoc[aSt + qb + g]);
                uint32_t f = static_cast<uint32_t>(fillArr[qiLoc]);
                if (f >= K) continue;
                const uint32_t qiP1  = qIdx[qiLoc] + 1U;
                const uint32_t rBase = qiLoc * K;
                while (bits != 0ULL && f < K) {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= (bits - 1ULL);
                    const uint32_t jP1 = pJ[cb + b];
                    if (ignoreSame != 0U && jP1 == qiP1) continue;
                    resJ[rBase + f++] = jP1;
                }
                fillArr[qiLoc] = static_cast<uint16_t>(f);
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }
    }
}

__aicore__ __attribute__((noinline)) static bool AuditAndPatchGlobalK8(
    uint32_t runS, uint32_t wCnt, uint32_t wRep, float r2Val,
    bool alreadyFlushed, bool mte3Busy,
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1)
{
    constexpr uint32_t K = 8U;
    if (runS == 0U) return mte3Busy;
    bool patchedMte3 = false;
    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    __ubuf__ const float    *qX     = reinterpret_cast<__ubuf__ const float    *>(ub + 144640U);
    __ubuf__ const float    *qY     = reinterpret_cast<__ubuf__ const float    *>(ub + 148224U);
    __ubuf__ const float    *qZ     = reinterpret_cast<__ubuf__ const float    *>(ub + 151808U);
    __ubuf__ const uint32_t *qIdx   = reinterpret_cast<__ubuf__ const uint32_t *>(ub + 155392U);
    __ubuf__ const float    *cX0    = reinterpret_cast<__ubuf__ const float    *>(ub + 100608U);
    __ubuf__ const float    *cX1    = reinterpret_cast<__ubuf__ const float    *>(ub + 108800U);
    __ubuf__ const float    *cX2    = reinterpret_cast<__ubuf__ const float    *>(ub + 116992U);
    __ubuf__ const uint32_t *cXJ    = reinterpret_cast<__ubuf__ const uint32_t *>(ub + 125184U);
    __ubuf__ const uint64_t *validM = reinterpret_cast<__ubuf__ const uint64_t *>(ub + 191744U);
    __ubuf__ float    *d2Buf   = reinterpret_cast<__ubuf__ float    *>(ub + 0U);
    __ubuf__ float    *tmpA    = reinterpret_cast<__ubuf__ float    *>(ub + 24576U);
    __ubuf__ float    *tmpB    = reinterpret_cast<__ubuf__ float    *>(ub + 49152U);
    __ubuf__ uint64_t *hitMask = reinterpret_cast<__ubuf__ uint64_t *>(ub + 76800U);
    __ubuf__ uint64_t *mBuf0   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 190208U);
    __ubuf__ uint32_t *resJ    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 158976U);
    __ubuf__ int64_t  *stgC0   = reinterpret_cast<__ubuf__ int64_t  *>(ub + 192000U);
    __ubuf__ int64_t  *stgC1   = reinterpret_cast<__ubuf__ int64_t  *>(ub + 193536U);

    for (uint32_t qOff = 0U; qOff < runS; qOff += 768U) {
        const uint32_t qn       = MinU32(768U, runS - qOff);
        const uint32_t totSlots = qn * K;
        const uint32_t repChk   = (totSlots + 63U) >> 6;
        const uint32_t bRep     = (qn + 7U) >> 3;
        const uint32_t qRep     = (qn + 63U) >> 6;
        __ubuf__ int32_t  *qIdB  = reinterpret_cast<__ubuf__ int32_t *>(d2Buf);
        __ubuf__ int32_t  *diffB = reinterpret_cast<__ubuf__ int32_t *>(tmpA);
        __ubuf__ int32_t  *qP1   = reinterpret_cast<__ubuf__ int32_t *>(tmpB);
        __ubuf__ uint64_t *eqM   = hitMask;

        vadds(qP1, reinterpret_cast<__ubuf__ int32_t *>(const_cast<__ubuf__ uint32_t *>(qIdx + qOff)), 1, qRep, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qIdB), reinterpret_cast<__ubuf__ uint32_t *>(qP1), 1U, 8U, bRep);
        pipe_barrier(PIPE_V);
        vsub(diffB, reinterpret_cast<__ubuf__ int32_t *>(resJ + qOff * K), qIdB, repChk, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vconv_s322f32(reinterpret_cast<__ubuf__ float *>(qIdB), diffB, repChk, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
        float zeroF = 0.0f;
        vcmpvs_eq(reinterpret_cast<__ubuf__ uint8_t *>(eqM), reinterpret_cast<__ubuf__ float *>(qIdB), zeroF, repChk, 1U, 1U, 1U, 8U);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

        uint64_t anyEq = 0ULL;
        for (uint32_t w = 0U; w < repChk; ++w) anyEq |= eqM[w];
        if (anyEq != 0ULL) {
            if (mte3Busy) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); mte3Busy = false; }
            float r2s = r2Val;
            for (uint32_t w = 0U; w < repChk; ++w) {
                uint64_t eb = eqM[w];
                while (eb != 0ULL) {
                    const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(eb));
                    const uint32_t qiLoc = qOff + ((w * 64U + bit) >> 3);
                    eb &= ~(0xFFULL << ((bit >> 3) * 8U));
                    if (resJ[qiLoc * K] == 0U) continue;
                    float nqx = -qX[qiLoc], nqy = -qY[qiLoc], nqz = -qZ[qiLoc];
                    const uint32_t qi   = qIdx[qiLoc];
                    const uint32_t qiP1 = qi + 1U;
                    vadds(tmpA, const_cast<__ubuf__ float *>(cX0), nqx, wRep, 1U, 1U, 8U, 8U);
                    vadds(tmpB, const_cast<__ubuf__ float *>(cX1), nqy, wRep, 1U, 1U, 8U, 8U);
                    pipe_barrier(PIPE_V);
                    vmul(d2Buf, tmpA, tmpA, wRep, 1U, 1U, 1U, 8U, 8U, 8U);
                    pipe_barrier(PIPE_V);
                    vmla(d2Buf, tmpB, tmpB, wRep, 1U, 1U, 1U, 8U, 8U, 8U);
                    vadds(tmpA, const_cast<__ubuf__ float *>(cX2), nqz, wRep, 1U, 1U, 8U, 8U);
                    pipe_barrier(PIPE_V);
                    vmla(d2Buf, tmpA, tmpA, wRep, 1U, 1U, 1U, 8U, 8U, 8U);
                    pipe_barrier(PIPE_V);
                    vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(mBuf0), d2Buf, r2s, wRep, 1U, 1U, 1U, 8U);
                    pipe_barrier(PIPE_V);
                    set_mask_count();
                    set_vector_mask(0ULL, static_cast<uint64_t>(wCnt));
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tmpA),
                              const_cast<__ubuf__ uint32_t *>(cXJ),
                              reinterpret_cast<__ubuf__ uint32_t *>(mBuf0),
                              1U, 1U, 0U, 8U, 0U);
                    set_mask_norm();
                    set_vector_mask(~0ULL, ~0ULL);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    const uint32_t totH = static_cast<uint32_t>(get_rsvd_cnt());
                    __ubuf__ uint32_t *hRow = reinterpret_cast<__ubuf__ uint32_t *>(tmpA);
                    uint32_t f = 0U;
                    const uint32_t rBase = qiLoc * K;
                    for (uint32_t h = 0U; h < totH && f < K; ++h) {
                        const uint32_t jP1 = hRow[h];
                        if (jP1 != qiP1) resJ[rBase + f++] = jP1;
                    }
                    while (f < K) resJ[rBase + f++] = 0U;
                    if (alreadyFlushed) {
                        if (patchedMte3) { wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID4); patchedMte3 = false; }
                        const int64_t qVal64 = static_cast<int64_t>(qi);
                        for (uint32_t k = 0U; k < K; ++k) {
                            const int32_t jVal = static_cast<int32_t>(resJ[rBase + k]) - 1;
                            stgC0[k] = (jVal >= 0) ? qVal64 : -1LL;
                            stgC1[k] = static_cast<int64_t>(jVal);
                        }
                        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
                        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
                        const uint64_t qGmOff = static_cast<uint64_t>(qi) * 8ULL;
                        copy_ubuf_to_gm(outRow0 + qGmOff, stgC0, 0, 1, 2, 0, 0);
                        copy_ubuf_to_gm(outRow1 + qGmOff, stgC1, 0, 1, 2, 0, 0);
                        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID4);
                        patchedMte3 = true;
                    }
                    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                }
            }
        }
    }
    if (patchedMte3) { wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID4); }
    return mte3Busy;
}


template <typename DT_X>
__aicore__ static inline void LoadRaw3DK8(
    __ubuf__ float *dstRaw, const __gm__ DT_X *srcGm, uint32_t elemOff, uint32_t cnt)
{
    if constexpr (sizeof(DT_X) == 4U) {
        copy_gm_to_ubuf_align_b8(dstRaw, const_cast<__gm__ float *>(srcGm + static_cast<uint64_t>(elemOff) * 3ULL),
                                 0, 1, cnt * 12U, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ half *>(dstRaw),
                                 const_cast<__gm__ half *>(srcGm + static_cast<uint64_t>(elemOff) * 3ULL),
                                 0, 1, cnt * 6U, 0, 0, 0, 0);
    }
}

template <typename DT_X>
__aicore__ static inline void Deinterleave3DK8(
    __ubuf__ float *s0, __ubuf__ float *s1, __ubuf__ float *s2,
    __ubuf__ float *rawBuf,
    __ubuf__ uint64_t *maskX, __ubuf__ uint64_t *maskY, __ubuf__ uint64_t *maskZ,
    uint32_t cnt)
{
    if constexpr (sizeof(DT_X) == 4U) {
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(cnt * 3U));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(s0), reinterpret_cast<__ubuf__ uint32_t *>(rawBuf), reinterpret_cast<__ubuf__ uint32_t *>(maskX), 1U, 1U, 0U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(s1), reinterpret_cast<__ubuf__ uint32_t *>(rawBuf), reinterpret_cast<__ubuf__ uint32_t *>(maskY), 1U, 1U, 0U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(s2), reinterpret_cast<__ubuf__ uint32_t *>(rawBuf), reinterpret_cast<__ubuf__ uint32_t *>(maskZ), 1U, 1U, 0U, 8U, 0U);
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
    } else {
        // XCHUNK=2048 -> rawBuf is 24576B: lower [0..12288) holds FP16 AoS, upper [12288..24576) holds h0/h1/h2 (3*4096B).
        __ubuf__ half *rawH = reinterpret_cast<__ubuf__ half *>(rawBuf);
        __ubuf__ half *h0   = rawH + 6144U;
        __ubuf__ half *h1   = rawH + 8192U;
        __ubuf__ half *h2   = rawH + 10240U;
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(cnt * 3U));
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h0), reinterpret_cast<__ubuf__ uint16_t *>(rawH), reinterpret_cast<__ubuf__ uint16_t *>(maskX), 1U, 1U, 0U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h1), reinterpret_cast<__ubuf__ uint16_t *>(rawH), reinterpret_cast<__ubuf__ uint16_t *>(maskY), 1U, 1U, 0U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h2), reinterpret_cast<__ubuf__ uint16_t *>(rawH), reinterpret_cast<__ubuf__ uint16_t *>(maskZ), 1U, 1U, 0U, 8U, 0U);
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        pipe_barrier(PIPE_V);
        const uint8_t repF = static_cast<uint8_t>((cnt + 63U) >> 6);
        vconv_f162f32(s0, h0, repF, 1U, 1U, 8U, 4U);
        vconv_f162f32(s1, h1, repF, 1U, 1U, 8U, 4U);
        vconv_f162f32(s2, h2, repF, 1U, 1U, 8U, 4U);
    }
}

template <typename DT_X>
__aicore__ static inline void DeinterleaveXY3DK8(
    __ubuf__ float *s0, __ubuf__ float *s1,
    __ubuf__ float *rawBuf,
    __ubuf__ uint64_t *maskX, __ubuf__ uint64_t *maskY,
    uint32_t cnt)
{
    if constexpr (sizeof(DT_X) == 4U) {
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(cnt * 3U));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(s0), reinterpret_cast<__ubuf__ uint32_t *>(rawBuf), reinterpret_cast<__ubuf__ uint32_t *>(maskX), 1U, 1U, 0U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(s1), reinterpret_cast<__ubuf__ uint32_t *>(rawBuf), reinterpret_cast<__ubuf__ uint32_t *>(maskY), 1U, 1U, 0U, 8U, 0U);
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
    } else {
        __ubuf__ half *rawH = reinterpret_cast<__ubuf__ half *>(rawBuf);
        __ubuf__ half *h0   = rawH + 6144U;
        __ubuf__ half *h1   = rawH + 8192U;
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(cnt * 3U));
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h0), reinterpret_cast<__ubuf__ uint16_t *>(rawH), reinterpret_cast<__ubuf__ uint16_t *>(maskX), 1U, 1U, 0U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h1), reinterpret_cast<__ubuf__ uint16_t *>(rawH), reinterpret_cast<__ubuf__ uint16_t *>(maskY), 1U, 1U, 0U, 8U, 0U);
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        pipe_barrier(PIPE_V);
        const uint8_t repF = static_cast<uint8_t>((cnt + 63U) >> 6);
        vconv_f162f32(s0, h0, repF, 1U, 1U, 8U, 4U);
        vconv_f162f32(s1, h1, repF, 1U, 1U, 8U, 4U);
    }
}

template <typename DT_X>
__aicore__ static inline void InitAndPassA0K8(const __gm__ DT_X *yGm, uint32_t M)
{
    constexpr uint32_t XCHUNK = 2048U;
    constexpr uint32_t REP32  = 32U;
    __ubuf__ uint8_t  *ub      = reinterpret_cast<__ubuf__ uint8_t  *>(0);
    __ubuf__ float    *rawBuf0 = reinterpret_cast<__ubuf__ float    *>(ub + 0U);
    __ubuf__ float    *s0      = reinterpret_cast<__ubuf__ float    *>(ub + 49152U);
    __ubuf__ float    *s1      = reinterpret_cast<__ubuf__ float    *>(ub + 57344U);
    __ubuf__ float    *s2      = reinterpret_cast<__ubuf__ float    *>(ub + 65536U);
    __ubuf__ float    *a0Min0  = reinterpret_cast<__ubuf__ float    *>(ub + 24576U);
    __ubuf__ float    *a0Max0  = reinterpret_cast<__ubuf__ float    *>(ub + 28672U);
    __ubuf__ float    *a0Min1  = reinterpret_cast<__ubuf__ float    *>(ub + 32768U);
    __ubuf__ float    *a0Max1  = reinterpret_cast<__ubuf__ float    *>(ub + 36864U);
    __ubuf__ float    *a0Min2  = reinterpret_cast<__ubuf__ float    *>(ub + 40960U);
    __ubuf__ float    *a0Max2  = reinterpret_cast<__ubuf__ float    *>(ub + 45056U);
    __ubuf__ uint64_t *maskX   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 81920U);
    __ubuf__ uint64_t *maskY   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 82688U);
    __ubuf__ uint64_t *maskZ   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 83456U);
    __ubuf__ uint32_t *seqOff4 = reinterpret_cast<__ubuf__ uint32_t *>(ub + 84224U);
    __ubuf__ uint32_t *seqIdx  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 92416U);

    const uint32_t c0Y = MinU32(XCHUNK, M);
    LoadRaw3DK8<DT_X>(rawBuf0, yGm, 0U, c0Y);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    constexpr uint64_t W0 = 0x9249249249249249ULL;
    constexpr uint64_t W1 = 0x4924924924924924ULL;
    constexpr uint64_t W2 = 0x2492492492492492ULL;
    for (uint32_t i = 0U; i < 96U; i += 3U) {
        maskX[i] = W0; maskX[i + 1U] = W1; maskX[i + 2U] = W2;
        maskY[i] = W2; maskY[i + 1U] = W0; maskY[i + 2U] = W1;
        maskZ[i] = W1; maskZ[i + 1U] = W2; maskZ[i + 2U] = W0;
    }
    FastInitSeqVec(seqOff4, REP32, 4U, 0U);
    (void)seqIdx;
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    (void)s2; (void)a0Min2; (void)a0Max2;
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    DeinterleaveXY3DK8<DT_X>(s0, s1, rawBuf0, maskX, maskY, c0Y);
    pipe_barrier(PIPE_V);

    vmin(a0Min0, s0, s0 + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmax(a0Max0, s0, s0 + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmin(a0Min1, s1, s1 + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmax(a0Max1, s1, s1 + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vcmin(a0Min0, a0Min0, 4U, 1U, 1U, 8U, ONLY_VALUE);
    vcmax(a0Max0, a0Max0, 4U, 1U, 1U, 8U, ONLY_VALUE);
    vcmin(a0Min1, a0Min1, 4U, 1U, 1U, 8U, ONLY_VALUE);
    vcmax(a0Max1, a0Max1, 4U, 1U, 1U, 8U, ONLY_VALUE);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFULL);
    vcmin(a0Min0, a0Min0, 1U, 1U, 1U, 8U, ONLY_VALUE);
    vcmax(a0Max0, a0Max0, 1U, 1U, 1U, 8U, ONLY_VALUE);
    vcmin(a0Min1, a0Min1, 1U, 1U, 1U, 8U, ONLY_VALUE);
    vcmax(a0Max1, a0Max1, 1U, 1U, 1U, 8U, ONLY_VALUE);
    set_vector_mask(~0ULL, ~0ULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
}

__aicore__ static inline bool FlushTailMicroK8(
    uint32_t mBase, uint32_t rOff, uint32_t cnt, bool mte3Busy,
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1)
{
    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    __ubuf__ const uint32_t *qIdx = reinterpret_cast<__ubuf__ const uint32_t *>(ub + 155392U);
    __ubuf__ const uint32_t *resJ = reinterpret_cast<__ubuf__ const uint32_t *>(ub + 158976U);
    __ubuf__ int32_t *qOrigBuf = reinterpret_cast<__ubuf__ int32_t *>(ub + 24576U);
    __ubuf__ int32_t *lo0Buf   = reinterpret_cast<__ubuf__ int32_t *>(ub + 25600U);
    __ubuf__ int32_t *lo1Buf   = reinterpret_cast<__ubuf__ int32_t *>(ub + 26624U);
    __ubuf__ int32_t *hiBuf    = reinterpret_cast<__ubuf__ int32_t *>(ub + 27648U);
    __ubuf__ int64_t *stgC0    = reinterpret_cast<__ubuf__ int64_t *>(ub + 192000U);
    __ubuf__ int64_t *stgC1    = reinterpret_cast<__ubuf__ int64_t *>(ub + 193536U);
    #pragma nounroll
    for (uint32_t qb = rOff; qb < cnt; qb += 24U) {
        const uint32_t qn = MinU32(24U, cnt - qb);
        PrepFlush24K8(qIdx, resJ, qOrigBuf, lo0Buf, lo1Buf, hiBuf, stgC0, stgC1, mBase + qb, qn, mte3Busy);
        EmitFlush24Mte3K8(outRow0, outRow1, qIdx, stgC0, stgC1, mBase + qb, qn, mte3Busy);
    }
    return mte3Busy;
}


__aicore__ __attribute__((noinline)) static void RunColdWave2DispatchK8(
    uint64_t ovMicroMask, uint32_t flags, uint32_t wCnt, uint32_t wRep,
    uint32_t ignoreSame, float r2Val, float rPad)
{
    constexpr uint32_t NZSLAB = 5U;
    constexpr uint32_t K = 8U;
    constexpr uint32_t REP32 = 32U;
    bool runW2ThisWave = (flags & 1U) != 0U;
    const bool moreX         = (flags & 2U) != 0U;
    const bool firstWaveDone = (flags & 4U) != 0U;

    __ubuf__ uint8_t  *ub       = reinterpret_cast<__ubuf__ uint8_t  *>(0);
    __ubuf__ uint32_t *coldMeta = reinterpret_cast<__ubuf__ uint32_t *>(ub + 195328U);
    __ubuf__ uint32_t *mcStart  = coldMeta + 0U;
    __ubuf__ uint32_t *mcCnt    = coldMeta + 30U;
    __ubuf__ uint32_t *zActStart= coldMeta + 60U;
    __ubuf__ uint32_t *zActCnt  = coldMeta + 65U;
    __ubuf__ float    *zBounds  = reinterpret_cast<__ubuf__ float *>(coldMeta + 70U);
    __ubuf__ float    *cBounds  = reinterpret_cast<__ubuf__ float *>(coldMeta + 100U);

    __ubuf__ const float    *qX     = reinterpret_cast<__ubuf__ const float    *>(ub + 144640U);
    __ubuf__ const float    *qY     = reinterpret_cast<__ubuf__ const float    *>(ub + 148224U);
    __ubuf__ const float    *qZ     = reinterpret_cast<__ubuf__ const float    *>(ub + 151808U);
    __ubuf__ const float    *cX0    = reinterpret_cast<__ubuf__ const float    *>(ub + 100608U);
    __ubuf__ const float    *cX1    = reinterpret_cast<__ubuf__ const float    *>(ub + 108800U);
    __ubuf__ const float    *cX2    = reinterpret_cast<__ubuf__ const float    *>(ub + 116992U);
    __ubuf__ float    *zX0    = reinterpret_cast<__ubuf__ float    *>(ub + 133376U);
    __ubuf__ float    *zX1    = reinterpret_cast<__ubuf__ float    *>(ub + 136192U);
    __ubuf__ float    *zX2    = reinterpret_cast<__ubuf__ float    *>(ub + 139008U);
    __ubuf__ uint32_t *zXJ    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 141824U);
    __ubuf__ float    *tmpA   = reinterpret_cast<__ubuf__ float    *>(ub + 24576U);
    __ubuf__ uint64_t *mBuf0  = reinterpret_cast<__ubuf__ uint64_t *>(ub + 190208U);
    __ubuf__ uint64_t *mBuf1  = reinterpret_cast<__ubuf__ uint64_t *>(ub + 190464U);
    __ubuf__ uint64_t *mBuf2  = reinterpret_cast<__ubuf__ uint64_t *>(ub + 190720U);
    __ubuf__ uint64_t *mBuf3  = reinterpret_cast<__ubuf__ uint64_t *>(ub + 190976U);
    __ubuf__ uint64_t *mBuf4  = reinterpret_cast<__ubuf__ uint64_t *>(ub + 191232U);
    __ubuf__ uint64_t *mBuf5  = reinterpret_cast<__ubuf__ uint64_t *>(ub + 191488U);
    __ubuf__ uint64_t *validM = reinterpret_cast<__ubuf__ uint64_t *>(ub + 191744U);
    __ubuf__ uint32_t *seqOff4= reinterpret_cast<__ubuf__ uint32_t *>(ub + 84224U);
    __ubuf__ uint32_t *seqIdx = reinterpret_cast<__ubuf__ uint32_t *>(ub + 92416U);
    __ubuf__ uint32_t *tmpOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 73728U);
    __ubuf__ uint32_t *resJ   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 158976U);
    __ubuf__ uint16_t *fillArr= reinterpret_cast<__ubuf__ uint16_t *>(ub + 186624U);
    __ubuf__ uint16_t *actLoc = reinterpret_cast<__ubuf__ uint16_t *>(ub + 188416U);

    if (ovMicroMask != 0ULL) {
        for (uint32_t iz = 0U; iz < NZSLAB; ++iz) {
            uint32_t nAct = 0U;
            const uint32_t aSt = zActStart[iz];
            float l0 = 1.0e30f, h0 = -1.0e30f, l1 = 1.0e30f, h1 = -1.0e30f, l2 = 1.0e30f, h2 = -1.0e30f;
            for (uint32_t xy = 0U; xy < 6U; ++xy) {
                const uint32_t m = iz * 6U + xy;
                if ((ovMicroMask & (1ULL << m)) == 0ULL) continue;
                const uint32_t ms = mcStart[m], mc = mcCnt[m];
                for (uint32_t k = 0U; k < mc; ++k) {
                    const uint32_t qiLoc = ms + k;
                    fillArr[qiLoc] = 0U;
                    actLoc[aSt + nAct++] = static_cast<uint16_t>(qiLoc);
                    const float x = qX[qiLoc], y = qY[qiLoc], z = qZ[qiLoc];
                    if (x < l0) l0 = x; if (x > h0) h0 = x;
                    if (y < l1) l1 = y; if (y > h1) h1 = y;
                    if (z < l2) l2 = z; if (z > h2) h2 = z;
                }
            }
            zActCnt[iz] = nAct;
            if (nAct > 0U) {
                zBounds[iz * 6U + 0U] = l0 - rPad; zBounds[iz * 6U + 1U] = h0 + rPad;
                zBounds[iz * 6U + 2U] = l1 - rPad; zBounds[iz * 6U + 3U] = h1 + rPad;
                zBounds[iz * 6U + 4U] = l2 - rPad; zBounds[iz * 6U + 5U] = h2 + rPad;
            }
        }
        runW2ThisWave = true;
    }

    if (runW2ThisWave) {
        #pragma nounroll
        for (uint32_t iz = 0U; iz < NZSLAB; ++iz) {
            const uint32_t aCnt = zActCnt[iz];
            if (aCnt == 0U) continue;
            const uint32_t aSt = zActStart[iz];
            float zl0 = zBounds[iz * 6U + 0U], zh0 = zBounds[iz * 6U + 1U];
            float zl1 = zBounds[iz * 6U + 2U], zh1 = zBounds[iz * 6U + 3U];
            float zl2 = zBounds[iz * 6U + 4U], zh2 = zBounds[iz * 6U + 5U];
            vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mBuf0), const_cast<__ubuf__ float *>(cX0), zl0, wRep, 1U, 1U, 1U, 8U);
            vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(mBuf1), const_cast<__ubuf__ float *>(cX0), zh0, wRep, 1U, 1U, 1U, 8U);
            vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mBuf2), const_cast<__ubuf__ float *>(cX1), zl1, wRep, 1U, 1U, 1U, 8U);
            vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(mBuf3), const_cast<__ubuf__ float *>(cX1), zh1, wRep, 1U, 1U, 1U, 8U);
            vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mBuf4), const_cast<__ubuf__ float *>(cX2), zl2, wRep, 1U, 1U, 1U, 8U);
            vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(mBuf5), const_cast<__ubuf__ float *>(cX2), zh2, wRep, 1U, 1U, 1U, 8U);
            pipe_barrier(PIPE_V);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(mBuf2), reinterpret_cast<__ubuf__ uint16_t *>(mBuf2), reinterpret_cast<__ubuf__ uint16_t *>(mBuf3), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(mBuf4), reinterpret_cast<__ubuf__ uint16_t *>(mBuf4), reinterpret_cast<__ubuf__ uint16_t *>(mBuf5), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf2), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf4), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            #pragma nounroll
            for (uint32_t sOff = 0U; sOff < wCnt; sOff += 512U) {
                const uint32_t sLen = MinU32(512U, wCnt - sOff);
                const uint32_t wOff = sOff >> 6;
                vector_dup(reinterpret_cast<__ubuf__ int32_t *>(tmpA), 0, 8U, 1U, 1U, 8U, 8U);
                pipe_barrier(PIPE_V);
                set_mask_count();
                set_vector_mask(0ULL, static_cast<uint64_t>(sLen));
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tmpA), seqOff4, reinterpret_cast<__ubuf__ uint32_t *>(mBuf0 + wOff), 1U, 1U, 0U, 8U, 0U);
                set_mask_norm();
                set_vector_mask(~0ULL, ~0ULL);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                const uint32_t sCnt = static_cast<uint32_t>(get_rsvd_cnt());
                if (sCnt == 0U) continue;
                const uint32_t sRep = (sCnt + 63U) >> 6;
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(zX0), reinterpret_cast<__ubuf__ uint32_t *>(tmpA), 100608U + sOff * 4U, 8U, sRep);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(zX1), reinterpret_cast<__ubuf__ uint32_t *>(tmpA), 108800U + sOff * 4U, 8U, sRep);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(zX2), reinterpret_cast<__ubuf__ uint32_t *>(tmpA), 116992U + sOff * 4U, 8U, sRep);
                vgather(zXJ,                                        reinterpret_cast<__ubuf__ uint32_t *>(tmpA), 125184U + sOff * 4U, 8U, sRep);
                pipe_barrier(PIPE_V);
                RunWave2SliceK8(aSt, aCnt, sCnt, ignoreSame, r2Val);
            }
        }
    }

    if (moreX) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        uint32_t activeZ = 0U;
        float u0 = 1.0e30f, v0 = -1.0e30f, u1 = 1.0e30f, v1 = -1.0e30f, u2 = 1.0e30f, v2 = -1.0e30f;
        #pragma nounroll
        for (uint32_t iz = 0U; iz < NZSLAB; ++iz) {
            uint32_t nAct = 0U;
            const uint32_t aSt = zActStart[iz];
            float l0 = 1.0e30f, h0 = -1.0e30f, l1 = 1.0e30f, h1 = -1.0e30f, l2 = 1.0e30f, h2 = -1.0e30f;
            if (!firstWaveDone) {
                for (uint32_t xy = 0U; xy < 6U; ++xy) {
                    const uint32_t m = iz * 6U + xy;
                    const uint32_t ms = mcStart[m], mc = mcCnt[m];
                    for (uint32_t k = 0U; k < mc; ++k) {
                        const uint32_t qiLoc = ms + k;
                        if (resJ[qiLoc * K + (K - 1U)] != 0U) {
                            fillArr[qiLoc] = static_cast<uint16_t>(K);
                            continue;
                        }
                        uint32_t f = 0U;
                        while (f < K && resJ[qiLoc * K + f] != 0U) ++f;
                        fillArr[qiLoc] = static_cast<uint16_t>(f);
                        if (f < K) {
                            actLoc[aSt + nAct++] = static_cast<uint16_t>(qiLoc);
                            const float x = qX[qiLoc], y = qY[qiLoc], z = qZ[qiLoc];
                            if (x < l0) l0 = x; if (x > h0) h0 = x;
                            if (y < l1) l1 = y; if (y > h1) h1 = y;
                            if (z < l2) l2 = z; if (z > h2) h2 = z;
                        }
                    }
                }
            } else {
                const uint32_t aCnt = zActCnt[iz];
                for (uint32_t k = 0U; k < aCnt; ++k) {
                    const uint32_t qiLoc = static_cast<uint32_t>(actLoc[aSt + k]);
                    if (fillArr[qiLoc] < K) {
                        actLoc[aSt + nAct++] = static_cast<uint16_t>(qiLoc);
                        const float x = qX[qiLoc], y = qY[qiLoc], z = qZ[qiLoc];
                        if (x < l0) l0 = x; if (x > h0) h0 = x;
                        if (y < l1) l1 = y; if (y > h1) h1 = y;
                        if (z < l2) l2 = z; if (z > h2) h2 = z;
                    }
                }
            }
            zActCnt[iz] = nAct;
            if (nAct > 0U) {
                zBounds[iz * 6U + 0U] = l0 - rPad; zBounds[iz * 6U + 1U] = h0 + rPad;
                zBounds[iz * 6U + 2U] = l1 - rPad; zBounds[iz * 6U + 3U] = h1 + rPad;
                zBounds[iz * 6U + 4U] = l2 - rPad; zBounds[iz * 6U + 5U] = h2 + rPad;
                if (l0 - rPad < u0) u0 = l0 - rPad; if (h0 + rPad > v0) v0 = h0 + rPad;
                if (l1 - rPad < u1) u1 = l1 - rPad; if (h1 + rPad > v1) v1 = h1 + rPad;
                if (l2 - rPad < u2) u2 = l2 - rPad; if (h2 + rPad > v2) v2 = h2 + rPad;
                activeZ++;
            }
        }
        coldMeta[106U] = activeZ;
        if (activeZ > 0U) {
            cBounds[0] = u0; cBounds[1] = v0; cBounds[2] = u1; cBounds[3] = v1; cBounds[4] = u2; cBounds[5] = v2;
        }
        (void)seqIdx; (void)validM;
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(tmpOff), 0, REP32, 1U, 1U, 8U, 8U);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    }
}


template <typename DT_X>
__aicore__ inline void RunGridStream3DK8(
    const __gm__ DT_X *xGm,
    const __gm__ DT_X *yGm,
    __gm__ int64_t *outRow0,
    __gm__ int64_t *outRow1,
    uint32_t N, uint32_t M,
    uint32_t ignoreSame, uint32_t bid,
    float rVal, float r2Val)
{
    constexpr uint32_t XCHUNK     = 2048U;
    constexpr uint32_t REP32      = 32U;
    constexpr uint32_t MAX_CELL_Q = 608U;  // + 30*7 = 818 <= QBUF_CAP (always 8-aligned!)
    constexpr uint32_t QBUF_CAP   = 832U;
    constexpr uint32_t QBUF_BUF   = 896U;  // +64 guard padding for unmasked vgather!
    constexpr uint32_t WAVE_CAP   = 1984U; // fits ALL 40/40 8x5x1 cells in 1 SINGLE WAVE (<=2048b masks)!
    constexpr uint32_t WAVE_BUF   = 2048U; // +64 guard padding for unmasked vgather!
    constexpr uint32_t ZSLAB_CAP  = 704U;  // >> max 5-Z-slab -> ZERO Z-slab overflows!
    constexpr uint32_t MCAND_CAP  = 512U;  // >> ~134 micro-cands (reuses idle seqIdx!)
    constexpr uint32_t NZSLAB     = 5U;
    constexpr uint32_t NMICRO     = 30U;   // 6 (Z) x 3 (X) x 2 (Y)
    constexpr uint32_t K          = 8U;

    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);

    // === PHASE-SHARED REGION [0 .. 81920) (80.0 KB) ===
    __ubuf__ float    *rawBuf[2] = {
        reinterpret_cast<__ubuf__ float *>(ub + 0U),
        reinterpret_cast<__ubuf__ float *>(ub + 24576U)
    };
    __ubuf__ float    *s0     = reinterpret_cast<__ubuf__ float    *>(ub + 49152U); // 8192 B
    __ubuf__ float    *s1     = reinterpret_cast<__ubuf__ float    *>(ub + 57344U); // 8192 B
    __ubuf__ float    *s2     = reinterpret_cast<__ubuf__ float    *>(ub + 65536U); // 8192 B
    __ubuf__ uint32_t *tmpOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 73728U); // 8192 B

    // Pass A0 temp (inside idle rawBuf[1] [24576..49152)):
    __ubuf__ float *a0Min0 = reinterpret_cast<__ubuf__ float *>(ub + 24576U);
    __ubuf__ float *a0Max0 = reinterpret_cast<__ubuf__ float *>(ub + 28672U);
    __ubuf__ float *a0Min1 = reinterpret_cast<__ubuf__ float *>(ub + 32768U);
    __ubuf__ float *a0Max1 = reinterpret_cast<__ubuf__ float *>(ub + 36864U);
    __ubuf__ float *a0Min2 = reinterpret_cast<__ubuf__ float *>(ub + 40960U);
    __ubuf__ float *a0Max2 = reinterpret_cast<__ubuf__ float *>(ub + 45056U);

    // Pass A2 6-Z-slab Y bucketing scratch (inside [0 .. 12288)):
    __ubuf__ uint64_t *zMaskA2  = reinterpret_cast<__ubuf__ uint64_t *>(ub + 0U);     // 6 * 256 B = 1536 B
    __ubuf__ uint64_t *xMaskA2  = reinterpret_cast<__ubuf__ uint64_t *>(ub + 1536U);  // 3 * 128 B = 384 B
    __ubuf__ uint64_t *yMaskA2  = reinterpret_cast<__ubuf__ uint64_t *>(ub + 1920U);  // 2 * 128 B = 256 B
    __ubuf__ uint64_t *xyMaskA2 = reinterpret_cast<__ubuf__ uint64_t *>(ub + 2176U);  // 6 * 128 B = 768 B
    __ubuf__ uint64_t *tmpMA2   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 2944U);  // 8 * 256 B = 2048 B
    __ubuf__ float    *redTmp   = reinterpret_cast<__ubuf__ float    *>(ub + 5120U);  // 2048 B
    __ubuf__ uint32_t *offA2    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 8192U);  // 4096 B

    // FLUSH_X_WAVE scratch (512B-staggered: d2Buf@0, tmpA@256mod512, tmpB@384mod512 -> ZERO bank conflicts, qWay=24!):
    __ubuf__ float    *d2Buf    = reinterpret_cast<__ubuf__ float    *>(ub + 0U);     // 24576 B (0 mod 512)
    __ubuf__ float    *tmpA     = reinterpret_cast<__ubuf__ float    *>(ub + 24832U); // 24576 B (256 mod 512, ends 49408)
    __ubuf__ float    *tmpB     = reinterpret_cast<__ubuf__ float    *>(ub + 49536U); // 24576 B (384 mod 512, ends 74112)
    __ubuf__ float    *qBrcb0   = reinterpret_cast<__ubuf__ float    *>(ub + 74240U); // 1024 B
    __ubuf__ float    *qBrcb1   = reinterpret_cast<__ubuf__ float    *>(ub + 75264U); // 1024 B
    __ubuf__ float    *qBrcb2   = reinterpret_cast<__ubuf__ float    *>(ub + 76288U); // 1024 B
    __ubuf__ uint64_t *hitMask  = reinterpret_cast<__ubuf__ uint64_t *>(ub + 77312U); // 1024 B
    __ubuf__ uint64_t *sZMask   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 78336U); // 1536 B
    __ubuf__ uint64_t *sXMask   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 79872U); // 384 B
    __ubuf__ uint64_t *sYMask   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 80256U); // 256 B
    __ubuf__ uint64_t *xySlabM  = reinterpret_cast<__ubuf__ uint64_t *>(ub + 80512U); // 768 B
    __ubuf__ float    *pack0    = reinterpret_cast<__ubuf__ float    *>(ub + 81280U); // 128 B
    __ubuf__ float    *pack1    = reinterpret_cast<__ubuf__ float    *>(ub + 81408U); // 128 B
    __ubuf__ float    *pack2    = reinterpret_cast<__ubuf__ float    *>(ub + 81536U); // 128 B (ends 81664 < 81920!)
    __ubuf__ uint64_t *sTmpM    = reinterpret_cast<__ubuf__ uint64_t *>(ub + 0U);     // 2048 B (in d2Buf)
    __ubuf__ int32_t  *qOrigBuf = reinterpret_cast<__ubuf__ int32_t  *>(ub + 24576U); // 1024 B (in tmpA)
    __ubuf__ int32_t  *lo0Buf   = reinterpret_cast<__ubuf__ int32_t  *>(ub + 25600U); // 1024 B
    __ubuf__ int32_t  *lo1Buf   = reinterpret_cast<__ubuf__ int32_t  *>(ub + 26624U); // 1024 B
    __ubuf__ int32_t  *hiBuf    = reinterpret_cast<__ubuf__ int32_t  *>(ub + 27648U); // 1024 B

    // === PERSISTENT REGION [81920 .. 195072) = 190.5 KB (< 192.0 KB!) ===
    __ubuf__ uint64_t *maskX   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 81920U);  // 768 B
    __ubuf__ uint64_t *maskY   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 82688U);  // 768 B
    __ubuf__ uint64_t *maskZ   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 83456U);  // 768 B
    __ubuf__ uint32_t *seqOff4 = reinterpret_cast<__ubuf__ uint32_t *>(ub + 84224U);  // 8192 B
    __ubuf__ uint32_t *seqIdx  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 92416U);  // 8192 B
    __ubuf__ float    *mX0     = reinterpret_cast<__ubuf__ float    *>(ub + 92416U);  // 2048 B
    __ubuf__ float    *mX1     = reinterpret_cast<__ubuf__ float    *>(ub + 94464U);  // 2048 B
    __ubuf__ float    *mX2     = reinterpret_cast<__ubuf__ float    *>(ub + 96512U);  // 2048 B
    __ubuf__ uint32_t *mXJ     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 98560U);  // 2048 B

    __ubuf__ float    *cX0     = reinterpret_cast<__ubuf__ float    *>(ub + 100608U); // 7168 B (1792)
    __ubuf__ float    *cX1     = reinterpret_cast<__ubuf__ float    *>(ub + 108800U); // 7168 B
    __ubuf__ float    *cX2     = reinterpret_cast<__ubuf__ float    *>(ub + 116992U); // 7168 B
    __ubuf__ uint32_t *cXJ     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 125184U); // 7168 B -> end 129280

    __ubuf__ float    *zX0     = reinterpret_cast<__ubuf__ float    *>(ub + 133376U); // 3328 B (832)
    __ubuf__ float    *zX1     = reinterpret_cast<__ubuf__ float    *>(ub + 136192U); // 3328 B
    __ubuf__ float    *zX2     = reinterpret_cast<__ubuf__ float    *>(ub + 139008U); // 3328 B
    __ubuf__ uint32_t *zXJ     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 141824U); // 3328 B -> end 142592

    __ubuf__ float    *qX      = reinterpret_cast<__ubuf__ float    *>(ub + 144640U); // 3840 B (960)
    __ubuf__ float    *qY      = reinterpret_cast<__ubuf__ float    *>(ub + 148224U); // 3840 B
    __ubuf__ float    *qZ      = reinterpret_cast<__ubuf__ float    *>(ub + 151808U); // 3840 B
    __ubuf__ uint32_t *qIdx    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 155392U); // 3840 B -> end 157952

    __ubuf__ uint32_t *resJ    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 158976U); // 28672 B -> end 186624
    __ubuf__ uint16_t *fillArr = reinterpret_cast<__ubuf__ uint16_t *>(ub + 186624U); // 1792 B -> end 188416
    __ubuf__ uint16_t *actLoc  = reinterpret_cast<__ubuf__ uint16_t *>(ub + 188416U); // 1792 B -> end 190208

    __ubuf__ uint64_t *mBuf0   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 190208U); // 256 B
    __ubuf__ uint64_t *mBuf1   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 190464U); // 256 B
    __ubuf__ uint64_t *mBuf2   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 190720U); // 256 B
    __ubuf__ uint64_t *mBuf3   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 190976U); // 256 B
    __ubuf__ uint64_t *mBuf4   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 191232U); // 256 B
    __ubuf__ uint64_t *mBuf5   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 191488U); // 256 B
    __ubuf__ uint64_t *validM  = reinterpret_cast<__ubuf__ uint64_t *>(ub + 191744U); // 256 B -> end 192000

    __ubuf__ int64_t  *stgC0   = reinterpret_cast<__ubuf__ int64_t  *>(ub + 192000U); // 1536 B (24 Q)
    __ubuf__ int64_t  *stgC1   = reinterpret_cast<__ubuf__ int64_t  *>(ub + 193536U); // 1536 B -> end 195072 (< 196608!)

    uint32_t mcStart[NMICRO], mcCnt[NMICRO];
    uint32_t zRunStart[NZSLAB], zRunLen[NZSLAB];

    const uint32_t s0BaseU     = static_cast<uint32_t>(reinterpret_cast<uint64_t>(s0));
    const uint32_t s1BaseU     = static_cast<uint32_t>(reinterpret_cast<uint64_t>(s1));
    const uint32_t s2BaseU     = static_cast<uint32_t>(reinterpret_cast<uint64_t>(s2));
    const uint32_t seqIdxBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(seqIdx));
    const uint32_t cX0BaseU    = static_cast<uint32_t>(reinterpret_cast<uint64_t>(cX0));
    const uint32_t cX1BaseU    = static_cast<uint32_t>(reinterpret_cast<uint64_t>(cX1));
    const uint32_t cX2BaseU    = static_cast<uint32_t>(reinterpret_cast<uint64_t>(cX2));
    const uint32_t cXJBaseU    = static_cast<uint32_t>(reinterpret_cast<uint64_t>(cXJ));
    const uint32_t zX0BaseU    = static_cast<uint32_t>(reinterpret_cast<uint64_t>(zX0));
    const uint32_t zX1BaseU    = static_cast<uint32_t>(reinterpret_cast<uint64_t>(zX1));
    const uint32_t zX2BaseU    = static_cast<uint32_t>(reinterpret_cast<uint64_t>(zX2));
    const uint32_t zXJBaseU    = static_cast<uint32_t>(reinterpret_cast<uint64_t>(zXJ));

    const uint32_t c0Y = MinU32(XCHUNK, M);
    InitAndPassA0K8<DT_X>(yGm, M);

    __ubuf__ uint32_t *tmpOff12 = reinterpret_cast<__ubuf__ uint32_t *>(ub + 65536U); // overlays s2 in XY-only passes!
    const float gMin0 = a0Min0[0], gMax0 = a0Max0[0];
    const float gMin1 = a0Min1[0], gMax1 = a0Max1[0];

    const uint32_t bx    = bid / 5U;        // 0..7 (8)
    const uint32_t by    = bid - bx * 5U;   // 0..4 (5)

    const float sp0 = (gMax0 > gMin0) ? (gMax0 - gMin0) : 1.0f;
    const float sp1 = (gMax1 > gMin1) ? (gMax1 - gMin1) : 1.0f;

    constexpr float xFrac[9] = { 0.0f, 0.132f, 0.256f, 0.378f, 0.500f, 0.622f, 0.744f, 0.868f, 1.0f };
    constexpr float yFrac[6] = { 0.0f, 0.207f, 0.403f, 0.597f, 0.793f, 1.0f };
    float cellLo0 = (bx == 0U) ? -1.0e30f : (gMin0 + sp0 * xFrac[bx]);
    float cellHi0 = (bx == 7U) ?  1.0e30f : (gMin0 + sp0 * xFrac[bx + 1U]);
    float cellLo1 = (by == 0U) ? -1.0e30f : (gMin1 + sp1 * yFrac[by]);
    float cellHi1 = (by == 4U) ?  1.0e30f : (gMin1 + sp1 * yFrac[by + 1U]);

    #define AABB6_FILTER_K8(p0, p1, p2, lo0, hi0, lo1, hi1, lo2, hi2, nRep) do { \
        vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mBuf0), (p0), (lo0), (nRep), 1U, 1U, 1U, 8U); \
        vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(mBuf1), (p0), (hi0), (nRep), 1U, 1U, 1U, 8U); \
        vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mBuf2), (p1), (lo1), (nRep), 1U, 1U, 1U, 8U); \
        vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(mBuf3), (p1), (hi1), (nRep), 1U, 1U, 1U, 8U); \
        vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mBuf4), (p2), (lo2), (nRep), 1U, 1U, 1U, 8U); \
        vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(mBuf5), (p2), (hi2), (nRep), 1U, 1U, 1U, 8U); \
        pipe_barrier(PIPE_V); \
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf1), 1U, 1U, 1U, 1U, 8U, 8U, 8U); \
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mBuf2), reinterpret_cast<__ubuf__ uint16_t *>(mBuf2), reinterpret_cast<__ubuf__ uint16_t *>(mBuf3), 1U, 1U, 1U, 1U, 8U, 8U, 8U); \
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mBuf4), reinterpret_cast<__ubuf__ uint16_t *>(mBuf4), reinterpret_cast<__ubuf__ uint16_t *>(mBuf5), 1U, 1U, 1U, 1U, 8U, 8U, 8U); \
        pipe_barrier(PIPE_V); \
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf2), 1U, 1U, 1U, 1U, 8U, 8U, 8U); \
        pipe_barrier(PIPE_V); \
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf4), 1U, 1U, 1U, 1U, 8U, 8U, 8U); \
        pipe_barrier(PIPE_V); \
    } while (0)

    #define AABB4_FILTER_K8(p0, p1, lo0, hi0, lo1, hi1, nRep) do { \
        vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mBuf0), (p0), (lo0), (nRep), 1U, 1U, 1U, 8U); \
        vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(mBuf1), (p0), (hi0), (nRep), 1U, 1U, 1U, 8U); \
        vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mBuf2), (p1), (lo1), (nRep), 1U, 1U, 1U, 8U); \
        vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(mBuf3), (p1), (hi1), (nRep), 1U, 1U, 1U, 8U); \
        pipe_barrier(PIPE_V); \
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf1), 1U, 1U, 1U, 1U, 8U, 8U, 8U); \
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mBuf2), reinterpret_cast<__ubuf__ uint16_t *>(mBuf2), reinterpret_cast<__ubuf__ uint16_t *>(mBuf3), 1U, 1U, 1U, 1U, 8U, 8U, 8U); \
        pipe_barrier(PIPE_V); \
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf2), 1U, 1U, 1U, 1U, 8U, 8U, 8U); \
        pipe_barrier(PIPE_V); \
    } while (0)

    #define AABB4_HALFOPEN_K8(p0, p1, lo0, hi0, lo1, hi1, nRep) do { \
        if (bx == 0U) { \
            vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(mBuf0), (p0), (hi0), (nRep), 1U, 1U, 1U, 8U); \
        } else if (bx == 7U) { \
            vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mBuf0), (p0), (lo0), (nRep), 1U, 1U, 1U, 8U); \
        } else { \
            vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mBuf0), (p0), (lo0), (nRep), 1U, 1U, 1U, 8U); \
            vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(mBuf1), (p0), (hi0), (nRep), 1U, 1U, 1U, 8U); \
        } \
        if (by == 0U) { \
            vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(mBuf2), (p1), (hi1), (nRep), 1U, 1U, 1U, 8U); \
        } else if (by == 4U) { \
            vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mBuf2), (p1), (lo1), (nRep), 1U, 1U, 1U, 8U); \
        } else { \
            vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mBuf2), (p1), (lo1), (nRep), 1U, 1U, 1U, 8U); \
            vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(mBuf3), (p1), (hi1), (nRep), 1U, 1U, 1U, 8U); \
        } \
        pipe_barrier(PIPE_V); \
        if (bx >= 1U && bx <= 6U) { \
            vand(reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf1), 1U, 1U, 1U, 1U, 8U, 8U, 8U); \
        } \
        if (by >= 1U && by <= 3U) { \
            vand(reinterpret_cast<__ubuf__ uint16_t *>(mBuf2), reinterpret_cast<__ubuf__ uint16_t *>(mBuf2), reinterpret_cast<__ubuf__ uint16_t *>(mBuf3), 1U, 1U, 1U, 1U, 8U, 8U, 8U); \
        } \
        if ((bx >= 1U && bx <= 6U) || (by >= 1U && by <= 3U)) { pipe_barrier(PIPE_V); } \
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf2), 1U, 1U, 1U, 1U, 8U, 8U, 8U); \
        pipe_barrier(PIPE_V); \
    } while (0)

    #define SET_VALID_BITS_K8(pos, len) do { \
        uint32_t _p = (pos); \
        uint32_t _rem = (len); \
        while (_rem > 0U) { \
            const uint32_t _w = _p >> 6; \
            const uint32_t _b = _p & 63U; \
            const uint32_t _take = MinU32(_rem, 64U - _b); \
            const uint64_t _m = (_take == 64U) ? ~0ULL : (((1ULL << _take) - 1ULL) << _b); \
            validM[_w] |= _m; \
            _p += _take; \
            _rem -= _take; \
        } \
    } while (0)

    #define POPCOUNT_WORDS_K8(ptr, cnt, outVar) do { \
        uint32_t _t0 = 0U, _t1 = 0U; \
        const uint32_t _fw = (cnt) >> 6; \
        uint32_t _w = 0U; \
        for (; _w + 1U < _fw; _w += 2U) { \
            _t0 += static_cast<uint32_t>(bcnt1((ptr)[_w])); \
            _t1 += static_cast<uint32_t>(bcnt1((ptr)[_w + 1U])); \
        } \
        if (_w < _fw) _t0 += static_cast<uint32_t>(bcnt1((ptr)[_w])); \
        const uint32_t _tl = (cnt) & 63U; \
        if (_tl > 0U) _t0 += static_cast<uint32_t>(bcnt1((ptr)[_fw] & ((1ULL << _tl) - 1ULL))); \
        (outVar) = _t0 + _t1; \
    } while (0)

    for (uint32_t skipQ = 0U; ; skipQ += MAX_CELL_Q) {
        (void)seqIdxBaseU;
        const uint32_t numYM = (M + XCHUNK - 1U) / XCHUNK;
        const uint32_t remYM = (numYM > 1U) ? (numYM - 1U) : 0U;
        const uint32_t stYM  = (skipQ == 0U && remYM > 1U) ? (bid % remYM) : 0U;
        bool preChunk1 = false;
        if (skipQ == 0U && numYM > 1U) {
            const uint32_t nIdx1   = 1U + (stYM % remYM);
            const uint32_t nxtOff1 = nIdx1 * XCHUNK;
            const uint32_t nN1     = MinU32(XCHUNK, M - nxtOff1);
            LoadRaw3DK8<DT_X>(rawBuf[1], yGm, nxtOff1, nN1);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            preChunk1 = true;
        }
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(resJ),    0, static_cast<uint8_t>((QBUF_CAP * K) >> 6), 1U, 1U, 8U, 8U);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(qIdx),    0, static_cast<uint8_t>(QBUF_BUF >> 6), 1U, 1U, 8U, 8U);
        vector_dup(reinterpret_cast<__ubuf__ int16_t *>(fillArr), 0, static_cast<uint8_t>((QBUF_CAP + 127U) >> 7), 1U, 1U, 8U, 8U);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(validM),  0, 1U, 1U, 1U, 8U, 8U);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(tmpOff),  0, REP32, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // =====================================================================
        // =====================================================================
        uint32_t seenInCell = 0U;
        uint32_t myQ_real   = 0U;
        uint32_t myQ_al     = 0U;
        uint16_t padPos[20];
        uint16_t padLen[20];
        uint32_t nPads = 0U;
        {
            uint32_t curS = 0U;
            bool slotBusy[2] = { false, false };
            if (skipQ > 0U) {
                LoadRaw3DK8<DT_X>(rawBuf[0], yGm, 0U, c0Y);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }

            for (uint32_t step = 0U; step < numYM; ++step) {
                const uint32_t cIdx = (step == 0U) ? 0U : (1U + ((stYM + step - 1U) % remYM));
                const uint32_t off  = cIdx * XCHUNK;
                const uint32_t cN   = MinU32(XCHUNK, M - off);
                const uint32_t nxtS = curS ^ 1U;
                if (step + 1U < numYM && !(step == 0U && preChunk1)) {
                    const uint32_t nIdx   = 1U + ((stYM + step) % remYM);
                    const uint32_t nxtOff = nIdx * XCHUNK;
                    const uint32_t nN     = MinU32(XCHUNK, M - nxtOff);
                    if (slotBusy[nxtS]) { wait_flag(PIPE_V, PIPE_MTE2, nxtS ? EVENT_ID3 : EVENT_ID2); slotBusy[nxtS] = false; }
                    LoadRaw3DK8<DT_X>(rawBuf[nxtS], yGm, nxtOff, nN);
                    set_flag(PIPE_MTE2, PIPE_V, nxtS ? EVENT_ID1 : EVENT_ID0);
                }

                const uint32_t rep = (cN + 63U) >> 6;
                if (!(skipQ == 0U && step == 0U)) {
                    wait_flag(PIPE_MTE2, PIPE_V, curS ? EVENT_ID1 : EVENT_ID0);
                    DeinterleaveXY3DK8<DT_X>(s0, s1, rawBuf[curS], maskX, maskY, cN);
                    pipe_barrier(PIPE_V);
                }

                AABB4_HALFOPEN_K8(s0, s1, cellLo0, cellHi0, cellLo1, cellHi1, rep);
                set_mask_count();
                set_vector_mask(0ULL, static_cast<uint64_t>(cN));
                vreducev2(tmpOff, seqOff4, reinterpret_cast<__ubuf__ uint32_t *>(mBuf0), 1U, 1U, 0U, 8U, 0U);
                set_mask_norm();
                set_vector_mask(~0ULL, ~0ULL);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                const uint32_t hitN = static_cast<uint32_t>(get_rsvd_cnt());

                if (hitN > 0U) {
                    const uint32_t bStart = seenInCell;
                    const uint32_t bEnd   = seenInCell + hitN;
                    const uint32_t padH   = (hitN + 7U) & ~7U;
                    if (skipQ == 0U && myQ_real + hitN <= MAX_CELL_Q && myQ_al + padH <= QBUF_CAP && nPads < 20U) {
                        const uint8_t hRep = static_cast<uint8_t>((hitN + 63U) >> 6);
                        if constexpr (sizeof(DT_X) == 4U) {
                            const uint32_t rawZBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(rawBuf[curS])) + 8U;
                            vadd(reinterpret_cast<__ubuf__ int32_t *>(tmpOff12),
                                 reinterpret_cast<__ubuf__ int32_t *>(tmpOff),
                                 reinterpret_cast<__ubuf__ int32_t *>(tmpOff), hRep, 1U, 1U, 1U, 8U, 8U, 8U);
                            vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX0 + myQ_al), tmpOff, s0BaseU, 8U, hRep);
                            vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX1 + myQ_al), tmpOff, s1BaseU, 8U, hRep);
                            vshr(cXJ + myQ_al, tmpOff, 2U, hRep, 1U, 1U, 8U, 8U, false);
                            pipe_barrier(PIPE_V);
                            vadd(reinterpret_cast<__ubuf__ int32_t *>(tmpOff12),
                                 reinterpret_cast<__ubuf__ int32_t *>(tmpOff12),
                                 reinterpret_cast<__ubuf__ int32_t *>(tmpOff), hRep, 1U, 1U, 1U, 8U, 8U, 8U);
                            if (off > 0U) {
                                vadds(reinterpret_cast<__ubuf__ int32_t *>(cXJ + myQ_al),
                                      reinterpret_cast<__ubuf__ int32_t *>(cXJ + myQ_al),
                                      static_cast<int32_t>(off), hRep, 1U, 1U, 8U, 8U);
                            }
                            pipe_barrier(PIPE_V);
                            vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX2 + myQ_al), tmpOff12, rawZBaseU, 8U, hRep);
                        } else {
                            __ubuf__ half *rawH = reinterpret_cast<__ubuf__ half *>(rawBuf[curS]);
                            __ubuf__ half *h2   = rawH + 10240U;
                            vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX0 + myQ_al), tmpOff, s0BaseU, 8U, hRep);
                            vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX1 + myQ_al), tmpOff, s1BaseU, 8U, hRep);
                            vshr(cXJ + myQ_al, tmpOff, 2U, hRep, 1U, 1U, 8U, 8U, false);
                            set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(cN * 3U));
                            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h2), reinterpret_cast<__ubuf__ uint16_t *>(rawH), reinterpret_cast<__ubuf__ uint16_t *>(maskZ), 1U, 1U, 0U, 8U, 0U);
                            set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                            pipe_barrier(PIPE_V);
                            vconv_f162f32(s2, h2, static_cast<uint8_t>(rep), 1U, 1U, 8U, 4U);
                            if (off > 0U) {
                                vadds(reinterpret_cast<__ubuf__ int32_t *>(cXJ + myQ_al),
                                      reinterpret_cast<__ubuf__ int32_t *>(cXJ + myQ_al),
                                      static_cast<int32_t>(off), hRep, 1U, 1U, 8U, 8U);
                            }
                            pipe_barrier(PIPE_V);
                            vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX2 + myQ_al), tmpOff, s2BaseU, 8U, hRep);
                        }
                        SET_VALID_BITS_K8(myQ_al, hitN);
                        if (padH > hitN) {
                            padPos[nPads] = static_cast<uint16_t>(myQ_al + hitN);
                            padLen[nPads] = static_cast<uint16_t>(padH - hitN);
                            nPads++;
                        }
                        myQ_real += hitN;
                        myQ_al   += padH;
                    } else if (bEnd > skipQ && myQ_real < MAX_CELL_Q) {
                        const uint32_t i0   = (skipQ > bStart) ? (skipQ - bStart) : 0U;
                        const uint32_t take = MinU32(hitN - i0, MinU32(MAX_CELL_Q - myQ_real, QBUF_CAP - myQ_al));
                        for (uint32_t k = 0U; k < take; ++k) {
                            const uint32_t j = tmpOff[i0 + k] >> 2;
                            cX0[myQ_al + k] = s0[j];
                            cX1[myQ_al + k] = s1[j];
                            if constexpr (sizeof(DT_X) == 4U) {
                                cX2[myQ_al + k] = rawBuf[curS][j * 3U + 2U];
                            } else {
                                cX2[myQ_al + k] = static_cast<float>(reinterpret_cast<__ubuf__ half *>(rawBuf[curS])[j * 3U + 2U]);
                            }
                            cXJ[myQ_al + k] = off + j;
                        }
                        SET_VALID_BITS_K8(myQ_al, take);
                        myQ_real += take;
                        myQ_al   += take;
                        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                    }
                    seenInCell = bEnd;
                }
                set_flag(PIPE_V, PIPE_MTE2, curS ? EVENT_ID3 : EVENT_ID2);
                slotBusy[curS] = true;
                curS = nxtS;
            }
            if (slotBusy[0]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            if (slotBusy[1]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        }

        if (myQ_real == 0U) break;

        pipe_barrier(PIPE_ALL);
        constexpr uint32_t W1_CHUNKS_K8 = 10U;
        const uint32_t w1TotalX  = MinU32(N, W1_CHUNKS_K8 * XCHUNK);
        const uint32_t w1NumCX   = (w1TotalX + XCHUNK - 1U) / XCHUNK;
        const uint32_t w1StartCX = (w1NumCX > 1U) ? (bid % w1NumCX) : 0U;
        if (w1TotalX > 0U) {
            const uint32_t p0Off  = w1StartCX * XCHUNK;
            const uint32_t c0XPref = MinU32(XCHUNK, w1TotalX - p0Off);
            LoadRaw3DK8<DT_X>(rawBuf[1], xGm, p0Off, c0XPref);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        const uint32_t cRepA2 = (myQ_al + 63U) >> 6;
        const uint32_t cPad64 = cRepA2 << 6;
        {
            const float ref0 = cX0[0], ref1 = cX1[0], ref2 = cX2[0];
            for (uint32_t p = 0U; p < nPads; ++p) {
                const uint32_t ps = padPos[p], pl = padLen[p];
                for (uint32_t k = 0U; k < pl; ++k) {
                    cX0[ps + k] = ref0; cX1[ps + k] = ref1; cX2[ps + k] = ref2;
                }
            }
            for (uint32_t k = myQ_al; k < cPad64; ++k) {
                cX0[k] = ref0; cX1[k] = ref1; cX2[k] = ref2;
            }
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(offA2), 0, 16U, 1U, 1U, 8U, 8U);
        vcmin(redTmp + 0U,   cX0, cRepA2, 1U, 1U, 8U, ONLY_VALUE);
        vcmax(redTmp + 64U,  cX0, cRepA2, 1U, 1U, 8U, ONLY_VALUE);
        vcmin(redTmp + 128U, cX1, cRepA2, 1U, 1U, 8U, ONLY_VALUE);
        vcmax(redTmp + 192U, cX1, cRepA2, 1U, 1U, 8U, ONLY_VALUE);
        vcmin(redTmp + 256U, cX2, cRepA2, 1U, 1U, 8U, ONLY_VALUE);
        vcmax(redTmp + 320U, cX2, cRepA2, 1U, 1U, 8U, ONLY_VALUE);
        if (cRepA2 > 1U) {
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, (1ULL << cRepA2) - 1ULL);
            vcmin(redTmp + 0U,   redTmp + 0U,   1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmax(redTmp + 64U,  redTmp + 64U,  1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmin(redTmp + 128U, redTmp + 128U, 1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmax(redTmp + 192U, redTmp + 192U, 1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmin(redTmp + 256U, redTmp + 256U, 1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmax(redTmp + 320U, redTmp + 320U, 1U, 1U, 1U, 8U, ONLY_VALUE);
            set_vector_mask(~0ULL, ~0ULL);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

        const float cMin0 = redTmp[0],   cMax0 = redTmp[64];
        const float cMin1 = redTmp[128], cMax1 = redTmp[192];
        const float cMin2 = redTmp[256], cMax2 = redTmp[320];
        const float dzSpan = cMax2 - cMin2;
        float x0_0 = cMin0 + (cMax0 - cMin0) * 0.33333334f;
        float x0_1 = cMin0 + (cMax0 - cMin0) * 0.66666669f;
        float mid1 = 0.50f * (cMin1 + cMax1);
        float z2_0 = cMin2 + dzSpan * 0.20000000f;
        float z2_1 = cMin2 + dzSpan * 0.40000001f;
        float z2_2 = cMin2 + dzSpan * 0.60000002f;
        float z2_3 = cMin2 + dzSpan * 0.80000001f;

        vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(zMaskA2 + 0U),   cX2, z2_0, cRepA2, 1U, 1U, 1U, 8U);
        vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(tmpMA2  + 0U),   cX2, z2_0, cRepA2, 1U, 1U, 1U, 8U);
        vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(tmpMA2  + 32U),  cX2, z2_1, cRepA2, 1U, 1U, 1U, 8U);
        vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(tmpMA2  + 64U),  cX2, z2_1, cRepA2, 1U, 1U, 1U, 8U);
        vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(tmpMA2  + 96U),  cX2, z2_2, cRepA2, 1U, 1U, 1U, 8U);
        vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(tmpMA2  + 128U), cX2, z2_2, cRepA2, 1U, 1U, 1U, 8U);
        vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(tmpMA2  + 160U), cX2, z2_3, cRepA2, 1U, 1U, 1U, 8U);
        vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(zMaskA2 + 128U), cX2, z2_3, cRepA2, 1U, 1U, 1U, 8U);
        pipe_barrier(PIPE_V);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(zMaskA2 + 0U),   reinterpret_cast<__ubuf__ uint16_t *>(zMaskA2 + 0U),   reinterpret_cast<__ubuf__ uint16_t *>(validM),       1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(zMaskA2 + 32U),  reinterpret_cast<__ubuf__ uint16_t *>(tmpMA2  + 0U),   reinterpret_cast<__ubuf__ uint16_t *>(tmpMA2 + 32U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(zMaskA2 + 64U),  reinterpret_cast<__ubuf__ uint16_t *>(tmpMA2  + 64U),  reinterpret_cast<__ubuf__ uint16_t *>(tmpMA2 + 96U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(zMaskA2 + 96U),  reinterpret_cast<__ubuf__ uint16_t *>(tmpMA2  + 128U), reinterpret_cast<__ubuf__ uint16_t *>(tmpMA2 + 160U),1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(zMaskA2 + 128U), reinterpret_cast<__ubuf__ uint16_t *>(zMaskA2 + 128U), reinterpret_cast<__ubuf__ uint16_t *>(validM),       1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(zMaskA2 + 32U),  reinterpret_cast<__ubuf__ uint16_t *>(zMaskA2 + 32U),  reinterpret_cast<__ubuf__ uint16_t *>(validM),       1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(zMaskA2 + 64U),  reinterpret_cast<__ubuf__ uint16_t *>(zMaskA2 + 64U),  reinterpret_cast<__ubuf__ uint16_t *>(validM),       1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(zMaskA2 + 96U),  reinterpret_cast<__ubuf__ uint16_t *>(zMaskA2 + 96U),  reinterpret_cast<__ubuf__ uint16_t *>(validM),       1U, 1U, 1U, 1U, 8U, 8U, 8U);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

        uint32_t zqCnts[NZSLAB];
        #pragma nounroll
        for (uint32_t iz = 0U; iz < NZSLAB; ++iz) {
            POPCOUNT_WORDS_K8(zMaskA2 + iz * 32U, myQ_al, zqCnts[iz]);
        }

        uint32_t runS = 0U;
        uint16_t remOff[NMICRO];
        #pragma nounroll
        for (uint32_t iz = 0U; iz < NZSLAB; ++iz) {
            zRunStart[iz] = runS;
            const uint32_t zq = zqCnts[iz];
            if (zq == 0U) {
                for (uint32_t xy = 0U; xy < 6U; ++xy) {
                    const uint32_t m = iz * 6U + xy;
                    mcStart[m] = runS; mcCnt[m] = 0U; remOff[m] = 0U;
                }
                zRunLen[iz] = 0U;
                continue;
            }
            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(myQ_al));
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zX0), reinterpret_cast<__ubuf__ uint32_t *>(cX0), reinterpret_cast<__ubuf__ uint32_t *>(zMaskA2 + iz * 32U), 1U, 1U, 0U, 8U, 0U);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zX1), reinterpret_cast<__ubuf__ uint32_t *>(cX1), reinterpret_cast<__ubuf__ uint32_t *>(zMaskA2 + iz * 32U), 1U, 1U, 0U, 8U, 0U);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zX2), reinterpret_cast<__ubuf__ uint32_t *>(cX2), reinterpret_cast<__ubuf__ uint32_t *>(zMaskA2 + iz * 32U), 1U, 1U, 0U, 8U, 0U);
            vreducev2(zXJ,                                        cXJ,                                        reinterpret_cast<__ubuf__ uint32_t *>(zMaskA2 + iz * 32U), 1U, 1U, 0U, 8U, 0U);
            set_mask_norm();
            set_vector_mask(~0ULL, ~0ULL);
            pipe_barrier(PIPE_V);

            const uint32_t zqRep = (zq + 63U) >> 6;
            vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(xMaskA2 + 0U),  zX0, x0_0, zqRep, 1U, 1U, 1U, 8U);
            vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mBuf0),         zX0, x0_0, zqRep, 1U, 1U, 1U, 8U);
            vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(mBuf1),         zX0, x0_1, zqRep, 1U, 1U, 1U, 8U);
            vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(xMaskA2 + 32U), zX0, x0_1, zqRep, 1U, 1U, 1U, 8U);
            vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(yMaskA2 + 0U),  zX1, mid1, zqRep, 1U, 1U, 1U, 8U);
            vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(yMaskA2 + 16U), zX1, mid1, zqRep, 1U, 1U, 1U, 8U);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, ~0ULL);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(xMaskA2 + 16U), reinterpret_cast<__ubuf__ uint16_t *>(mBuf0), reinterpret_cast<__ubuf__ uint16_t *>(mBuf1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            for (uint32_t ix = 0U; ix < 3U; ++ix) {
                vand(reinterpret_cast<__ubuf__ uint16_t *>(xyMaskA2 + (ix * 2U + 0U) * 16U), reinterpret_cast<__ubuf__ uint16_t *>(xMaskA2 + ix * 16U), reinterpret_cast<__ubuf__ uint16_t *>(yMaskA2 + 0U),  1U, 1U, 1U, 1U, 8U, 8U, 8U);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(xyMaskA2 + (ix * 2U + 1U) * 16U), reinterpret_cast<__ubuf__ uint16_t *>(xMaskA2 + ix * 16U), reinterpret_cast<__ubuf__ uint16_t *>(yMaskA2 + 16U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            }
            set_vector_mask(~0ULL, ~0ULL);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            #pragma nounroll
            for (uint32_t xy = 0U; xy < 6U; ++xy) {
                uint32_t cnt = 0U;
                POPCOUNT_WORDS_K8(xyMaskA2 + xy * 16U, zq, cnt);
                const uint32_t m = iz * 6U + xy;
                mcStart[m] = runS;
                mcCnt[m]   = cnt;
                remOff[m]  = 0U;
                runS += (cnt + 7U) & ~7U;
            }
            zRunLen[iz] = runS - zRunStart[iz];
            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(zq));
            #pragma nounroll
            for (uint32_t xy = 0U; xy < 6U; ++xy) {
                const uint32_t m = iz * 6U + xy;
                const uint32_t cnt = mcCnt[m];
                if (cnt == 0U) continue;
                const uint32_t st = mcStart[m];
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(qX + st), reinterpret_cast<__ubuf__ uint32_t *>(zX0), reinterpret_cast<__ubuf__ uint32_t *>(xyMaskA2 + xy * 16U), 1U, 1U, 0U, 8U, 0U);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(qY + st), reinterpret_cast<__ubuf__ uint32_t *>(zX1), reinterpret_cast<__ubuf__ uint32_t *>(xyMaskA2 + xy * 16U), 1U, 1U, 0U, 8U, 0U);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(qZ + st), reinterpret_cast<__ubuf__ uint32_t *>(zX2), reinterpret_cast<__ubuf__ uint32_t *>(xyMaskA2 + xy * 16U), 1U, 1U, 0U, 8U, 0U);
                vreducev2(qIdx + st,                                      zXJ,                                        reinterpret_cast<__ubuf__ uint32_t *>(xyMaskA2 + xy * 16U), 1U, 1U, 0U, 8U, 0U);
            }
            set_mask_norm();
            set_vector_mask(~0ULL, ~0ULL);
            pipe_barrier(PIPE_V);
        }

        const float rPad = rVal + 1.0e-5f;


        float coreLo0 = cMin0 - rPad, coreHi0 = cMax0 + rPad;
        float coreLo1 = cMin1 - rPad, coreHi1 = cMax1 + rPad;
        float coreLo2 = cMin2 - rPad, coreHi2 = cMax2 + rPad;
        uint32_t activeZSlabs = NZSLAB;
        bool pipelinedFlushed = false;
        bool mte3Busy = false;

        uint64_t unflushedMask = 0ULL;

        // =====================================================================
        // =====================================================================
        float farVal = 1.0e18f;
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(tmpOff), 0, REP32, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
        {
            uint32_t wCnt = 0U;
            bool firstWaveDone = false;
            bool w1StaggerDone = false;

            uint32_t xOff = 0U;
            while (xOff < N && activeZSlabs > 0U) {
                if (!firstWaveDone && !w1StaggerDone) {
                    w1StaggerDone = true;
                    uint32_t curS = 1U;
                    uint32_t pivot = 0U;
                    bool slotBusy[2] = { false, false };
                    bool nxtPrefetched = false;
                    bool w1Overflow = false;

                    for (uint32_t step = 0U; step < w1NumCX; ++step) {
                        const uint32_t cIdx   = (w1StartCX + step) % w1NumCX;
                        if (step > 0U && cIdx == 0U) pivot = wCnt;
                        const uint32_t curOff = cIdx * XCHUNK;
                        const uint32_t cN     = MinU32(XCHUNK, w1TotalX - curOff);
                        const uint32_t nxtS   = curS ^ 1U;
                        if (step + 1U < w1NumCX) {
                            const uint32_t nIdx   = (w1StartCX + step + 1U) % w1NumCX;
                            const uint32_t nxtOff = nIdx * XCHUNK;
                            const uint32_t nN     = MinU32(XCHUNK, w1TotalX - nxtOff);
                            if (slotBusy[nxtS]) { wait_flag(PIPE_V, PIPE_MTE2, nxtS ? EVENT_ID3 : EVENT_ID2); slotBusy[nxtS] = false; }
                            LoadRaw3DK8<DT_X>(rawBuf[nxtS], xGm, nxtOff, nN);
                            set_flag(PIPE_MTE2, PIPE_V, nxtS ? EVENT_ID1 : EVENT_ID0);
                            nxtPrefetched = true;
                        } else {
                            nxtPrefetched = false;
                        }

                        wait_flag(PIPE_MTE2, PIPE_V, curS ? EVENT_ID1 : EVENT_ID0);
                        const uint32_t rep = (cN + 63U) >> 6;
                        DeinterleaveXY3DK8<DT_X>(s0, s1, rawBuf[curS], maskX, maskY, cN);
                        pipe_barrier(PIPE_V);

                        AABB4_FILTER_K8(s0, s1, coreLo0, coreHi0, coreLo1, coreHi1, rep);
                        set_mask_count();
                        set_vector_mask(0ULL, static_cast<uint64_t>(cN));
                        vreducev2(tmpOff, seqOff4, reinterpret_cast<__ubuf__ uint32_t *>(mBuf0), 1U, 1U, 0U, 8U, 0U);
                        set_mask_norm();
                        set_vector_mask(~0ULL, ~0ULL);
                        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                        const uint32_t cCnt = static_cast<uint32_t>(get_rsvd_cnt());

                        if (cCnt > 0U) {
                            const uint32_t padC = (cCnt + 7U) & ~7U;
                            if (wCnt + padC <= WAVE_CAP) {
                                const uint8_t hRep = static_cast<uint8_t>((cCnt + 63U) >> 6);
                                if constexpr (sizeof(DT_X) == 4U) {
                                    const uint32_t rawZBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(rawBuf[curS])) + 8U;
                                    vadd(reinterpret_cast<__ubuf__ int32_t *>(tmpOff12),
                                         reinterpret_cast<__ubuf__ int32_t *>(tmpOff),
                                         reinterpret_cast<__ubuf__ int32_t *>(tmpOff), hRep, 1U, 1U, 1U, 8U, 8U, 8U);
                                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX0 + wCnt), tmpOff, s0BaseU, 8U, hRep);
                                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX1 + wCnt), tmpOff, s1BaseU, 8U, hRep);
                                    vshr(cXJ + wCnt, tmpOff, 2U, hRep, 1U, 1U, 8U, 8U, false);
                                    pipe_barrier(PIPE_V);
                                    vadd(reinterpret_cast<__ubuf__ int32_t *>(tmpOff12),
                                         reinterpret_cast<__ubuf__ int32_t *>(tmpOff12),
                                         reinterpret_cast<__ubuf__ int32_t *>(tmpOff), hRep, 1U, 1U, 1U, 8U, 8U, 8U);
                                    vadds(reinterpret_cast<__ubuf__ int32_t *>(cXJ + wCnt),
                                          reinterpret_cast<__ubuf__ int32_t *>(cXJ + wCnt),
                                          static_cast<int32_t>(curOff) + 1, hRep, 1U, 1U, 8U, 8U);
                                    pipe_barrier(PIPE_V);
                                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX2 + wCnt), tmpOff12, rawZBaseU, 8U, hRep);
                                } else {
                                    __ubuf__ half *rawH = reinterpret_cast<__ubuf__ half *>(rawBuf[curS]);
                                    __ubuf__ half *h2   = rawH + 10240U;
                                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX0 + wCnt), tmpOff, s0BaseU, 8U, hRep);
                                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX1 + wCnt), tmpOff, s1BaseU, 8U, hRep);
                                    vshr(cXJ + wCnt, tmpOff, 2U, hRep, 1U, 1U, 8U, 8U, false);
                                    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(cN * 3U));
                                    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h2), reinterpret_cast<__ubuf__ uint16_t *>(rawH), reinterpret_cast<__ubuf__ uint16_t *>(maskZ), 1U, 1U, 0U, 8U, 0U);
                                    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                                    pipe_barrier(PIPE_V);
                                    vconv_f162f32(s2, h2, static_cast<uint8_t>(rep), 1U, 1U, 8U, 4U);
                                    vadds(reinterpret_cast<__ubuf__ int32_t *>(cXJ + wCnt),
                                          reinterpret_cast<__ubuf__ int32_t *>(cXJ + wCnt),
                                          static_cast<int32_t>(curOff) + 1, hRep, 1U, 1U, 8U, 8U);
                                    pipe_barrier(PIPE_V);
                                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX2 + wCnt), tmpOff, s2BaseU, 8U, hRep);
                                }
                                const uint32_t tail8 = cCnt & 7U;
                                if (tail8 != 0U) {
                                    pipe_barrier(PIPE_V);
                                    const uint32_t padBlk = (wCnt + cCnt) & ~7U;
                                    const uint64_t padM   = ((1ULL << (8U - tail8)) - 1ULL) << tail8;
                                    set_vector_mask(0ULL, padM);
                                    vector_dup(cX0 + padBlk, farVal, 1U, 1U, 1U, 8U, 8U);
                                    vector_dup(cX1 + padBlk, farVal, 1U, 1U, 1U, 8U, 8U);
                                    vector_dup(cX2 + padBlk, farVal, 1U, 1U, 1U, 8U, 8U);
                                    set_vector_mask(~0ULL, ~0ULL);
                                }
                                pipe_barrier(PIPE_V);
                                wCnt += padC;
                            } else {
                                set_flag(PIPE_V, PIPE_MTE2, curS ? EVENT_ID3 : EVENT_ID2);
                                slotBusy[curS] = true;
                                if (nxtPrefetched) { wait_flag(PIPE_MTE2, PIPE_V, nxtS ? EVENT_ID1 : EVENT_ID0); nxtPrefetched = false; }
                                w1Overflow = true;
                                wCnt = 0U;
                                break;
                            }
                        }
                        set_flag(PIPE_V, PIPE_MTE2, curS ? EVENT_ID3 : EVENT_ID2);
                        slotBusy[curS] = true;
                        curS = nxtS;
                    }
                    if (slotBusy[0]) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); slotBusy[0] = false; }
                    if (slotBusy[1]) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); slotBusy[1] = false; }
                    pipe_barrier(PIPE_ALL);

                    if (w1Overflow) {
                        continue; // re-run exact sequential loop from xOff = 0
                    }
                    if (pivot > 0U && pivot < wCnt) {
                        const uint32_t lenLo  = wCnt - pivot;
                        const uint16_t blkLo  = static_cast<uint16_t>(lenLo >> 3);
                        const uint16_t blkHi  = static_cast<uint16_t>(pivot >> 3);
                        const uint16_t blkAll = static_cast<uint16_t>(wCnt >> 3);
                        __ubuf__ float    *rX0 = reinterpret_cast<__ubuf__ float    *>(ub + 0U);
                        __ubuf__ float    *rX1 = reinterpret_cast<__ubuf__ float    *>(ub + 7168U);
                        __ubuf__ float    *rX2 = reinterpret_cast<__ubuf__ float    *>(ub + 14336U);
                        __ubuf__ uint32_t *rXJ = reinterpret_cast<__ubuf__ uint32_t *>(ub + 21504U);
                        copy_ubuf_to_ubuf(rX0,         cX0 + pivot, 0, 1U, blkLo, 0U, 0U);
                        copy_ubuf_to_ubuf(rX0 + lenLo, cX0,         0, 1U, blkHi, 0U, 0U);
                        copy_ubuf_to_ubuf(rX1,         cX1 + pivot, 0, 1U, blkLo, 0U, 0U);
                        copy_ubuf_to_ubuf(rX1 + lenLo, cX1,         0, 1U, blkHi, 0U, 0U);
                        copy_ubuf_to_ubuf(rX2,         cX2 + pivot, 0, 1U, blkLo, 0U, 0U);
                        copy_ubuf_to_ubuf(rX2 + lenLo, cX2,         0, 1U, blkHi, 0U, 0U);
                        copy_ubuf_to_ubuf(rXJ,         cXJ + pivot, 0, 1U, blkLo, 0U, 0U);
                        copy_ubuf_to_ubuf(rXJ + lenLo, cXJ,         0, 1U, blkHi, 0U, 0U);
                        pipe_barrier(PIPE_V);
                        copy_ubuf_to_ubuf(cX0, rX0, 0, 1U, blkAll, 0U, 0U);
                        copy_ubuf_to_ubuf(cX1, rX1, 0, 1U, blkAll, 0U, 0U);
                        copy_ubuf_to_ubuf(cX2, rX2, 0, 1U, blkAll, 0U, 0U);
                        copy_ubuf_to_ubuf(cXJ, rXJ, 0, 1U, blkAll, 0U, 0U);
                        pipe_barrier(PIPE_V);
                    }
                    xOff = w1TotalX;
                } else {
                    uint32_t curS = 0U;
                    {
                        const uint32_t c0 = MinU32(XCHUNK, N - xOff);
                        LoadRaw3DK8<DT_X>(rawBuf[0], xGm, xOff, c0);
                        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    }
                    bool slotBusy[2] = { false, false };
                    bool nxtPrefetched = false;

                    while (xOff < N) {
                        const uint32_t cN = MinU32(XCHUNK, N - xOff);
                        const uint32_t nxtOff = xOff + XCHUNK;
                        const uint32_t nxtS = curS ^ 1U;
                        if (nxtOff < N) {
                            const uint32_t nN = MinU32(XCHUNK, N - nxtOff);
                            if (slotBusy[nxtS]) { wait_flag(PIPE_V, PIPE_MTE2, nxtS ? EVENT_ID3 : EVENT_ID2); slotBusy[nxtS] = false; }
                            LoadRaw3DK8<DT_X>(rawBuf[nxtS], xGm, nxtOff, nN);
                            set_flag(PIPE_MTE2, PIPE_V, nxtS ? EVENT_ID1 : EVENT_ID0);
                            nxtPrefetched = true;
                        } else {
                            nxtPrefetched = false;
                        }

                        wait_flag(PIPE_MTE2, PIPE_V, curS ? EVENT_ID1 : EVENT_ID0);
                        const uint32_t rep = (cN + 63U) >> 6;
                        Deinterleave3DK8<DT_X>(s0, s1, s2, rawBuf[curS], maskX, maskY, maskZ, cN);
                        set_flag(PIPE_V, PIPE_MTE2, curS ? EVENT_ID3 : EVENT_ID2);
                        slotBusy[curS] = true;
                        pipe_barrier(PIPE_V);

                        AABB6_FILTER_K8(s0, s1, s2, coreLo0, coreHi0, coreLo1, coreHi1, coreLo2, coreHi2, rep);
                        set_mask_count();
                        set_vector_mask(0ULL, static_cast<uint64_t>(cN));
                        vreducev2(tmpOff, seqOff4, reinterpret_cast<__ubuf__ uint32_t *>(mBuf0), 1U, 1U, 0U, 8U, 0U);
                        set_mask_norm();
                        set_vector_mask(~0ULL, ~0ULL);
                        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                        const uint32_t cCnt = static_cast<uint32_t>(get_rsvd_cnt());

                        if (cCnt > 0U) {
                            const uint32_t padC = (cCnt + 7U) & ~7U;
                            if (wCnt + padC <= WAVE_CAP) {
                                const uint32_t hRep = (cCnt + 63U) >> 6;
                                vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX0 + wCnt), tmpOff, s0BaseU, 8U, hRep);
                                vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX1 + wCnt), tmpOff, s1BaseU, 8U, hRep);
                                vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX2 + wCnt), tmpOff, s2BaseU, 8U, hRep);
                                vshr(cXJ + wCnt, tmpOff, 2U, hRep, 1U, 1U, 8U, 8U, false);
                                pipe_barrier(PIPE_V);
                                vadds(reinterpret_cast<__ubuf__ int32_t *>(cXJ + wCnt),
                                      reinterpret_cast<__ubuf__ int32_t *>(cXJ + wCnt),
                                      static_cast<int32_t>(xOff) + 1, hRep, 1U, 1U, 8U, 8U);
                                const uint32_t tail8 = cCnt & 7U;
                                if (tail8 != 0U) {
                                    pipe_barrier(PIPE_V);
                                    const uint32_t padBlk = (wCnt + cCnt) & ~7U;
                                    const uint64_t padM   = ((1ULL << (8U - tail8)) - 1ULL) << tail8;
                                    set_vector_mask(0ULL, padM);
                                    vector_dup(cX0 + padBlk, farVal, 1U, 1U, 1U, 8U, 8U);
                                    vector_dup(cX1 + padBlk, farVal, 1U, 1U, 1U, 8U, 8U);
                                    vector_dup(cX2 + padBlk, farVal, 1U, 1U, 1U, 8U, 8U);
                                    set_vector_mask(~0ULL, ~0ULL);
                                }
                                pipe_barrier(PIPE_V);
                                wCnt += padC;
                            } else {
                                if (nxtPrefetched) { wait_flag(PIPE_MTE2, PIPE_V, nxtS ? EVENT_ID1 : EVENT_ID0); nxtPrefetched = false; }
                                if (slotBusy[0]) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); slotBusy[0] = false; }
                                if (slotBusy[1]) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); slotBusy[1] = false; }
                                pipe_barrier(PIPE_ALL);
                                if (wCnt > 0U) {
                                    break;
                                }
                                {
                                    const uint32_t hLen = MinU32(1024U, cN);
                                    vector_dup(reinterpret_cast<__ubuf__ int32_t *>(tmpOff), 0, 16U, 1U, 1U, 8U, 8U);
                                    pipe_barrier(PIPE_V);
                                    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(hLen));
                                    vreducev2(tmpOff, seqOff4, reinterpret_cast<__ubuf__ uint32_t *>(mBuf0), 1U, 1U, 0U, 8U, 0U);
                                    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                                    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                                    const uint32_t hCnt = static_cast<uint32_t>(get_rsvd_cnt());
                                    if (hCnt > 0U) {
                                        const uint32_t hRep = (hCnt + 63U) >> 6;
                                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX0), tmpOff, s0BaseU, 8U, hRep);
                                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX1), tmpOff, s1BaseU, 8U, hRep);
                                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX2), tmpOff, s2BaseU, 8U, hRep);
                                        vshr(cXJ, tmpOff, 2U, hRep, 1U, 1U, 8U, 8U, false);
                                        pipe_barrier(PIPE_V);
                                        vadds(reinterpret_cast<__ubuf__ int32_t *>(cXJ), reinterpret_cast<__ubuf__ int32_t *>(cXJ),
                                              static_cast<int32_t>(xOff) + 1, hRep, 1U, 1U, 8U, 8U);
                                        const uint32_t tail8 = hCnt & 7U;
                                        if (tail8 != 0U) {
                                            pipe_barrier(PIPE_V);
                                            const uint32_t padBlk = hCnt & ~7U;
                                            const uint64_t padM   = ((1ULL << (8U - tail8)) - 1ULL) << tail8;
                                            set_vector_mask(0ULL, padM);
                                            vector_dup(cX0 + padBlk, farVal, 1U, 1U, 1U, 8U, 8U);
                                            vector_dup(cX1 + padBlk, farVal, 1U, 1U, 1U, 8U, 8U);
                                            vector_dup(cX2 + padBlk, farVal, 1U, 1U, 1U, 8U, 8U);
                                            set_vector_mask(~0ULL, ~0ULL);
                                        }
                                        pipe_barrier(PIPE_ALL);
                                        wCnt = (hCnt + 7U) & ~7U;
                                    }
                                    xOff += hLen;
                                }
                                break;
                            }
                        }

                        xOff = nxtOff;
                        curS = nxtS;
                        if (!nxtPrefetched) break;
                    }

                    if (slotBusy[0]) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); slotBusy[0] = false; }
                    if (slotBusy[1]) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); slotBusy[1] = false; }
                    pipe_barrier(PIPE_ALL);
                }

                if ((wCnt > 0U || (!firstWaveDone && xOff < N)) && activeZSlabs > 0U) {
                    const bool moreX = (xOff < N);
                    const uint32_t wRep = (wCnt + 63U) >> 6;
                    bool runW2ThisWave = firstWaveDone;
                    uint64_t ovMicroMask = 0ULL;

                    if (!firstWaveDone && wCnt > 0U) {
                        const bool doOverlapC = !moreX;
                        float zl1 = z2_0 - rPad, zh0 = z2_0 + rPad;
                        float zl2 = z2_1 - rPad, zh1 = z2_1 + rPad;
                        float zl3 = z2_2 - rPad, zh2 = z2_2 + rPad;
                        float zl4 = z2_3 - rPad, zh3 = z2_3 + rPad;
                        vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(sZMask + 0U),   cX2, zh0, wRep, 1U, 1U, 1U, 8U);
                        vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(sTmpM  + 0U),   cX2, zl1, wRep, 1U, 1U, 1U, 8U);
                        vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(sTmpM  + 32U),  cX2, zh1, wRep, 1U, 1U, 1U, 8U);
                        vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(sTmpM  + 64U),  cX2, zl2, wRep, 1U, 1U, 1U, 8U);
                        vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(sTmpM  + 96U),  cX2, zh2, wRep, 1U, 1U, 1U, 8U);
                        vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(sTmpM  + 128U), cX2, zl3, wRep, 1U, 1U, 1U, 8U);
                        vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(sTmpM  + 160U), cX2, zh3, wRep, 1U, 1U, 1U, 8U);
                        vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(sZMask + 128U), cX2, zl4, wRep, 1U, 1U, 1U, 8U);
                        pipe_barrier(PIPE_V);
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(sZMask + 32U),  reinterpret_cast<__ubuf__ uint16_t *>(sTmpM  + 0U),   reinterpret_cast<__ubuf__ uint16_t *>(sTmpM + 32U),  1U, 1U, 1U, 1U, 8U, 8U, 8U);
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(sZMask + 64U),  reinterpret_cast<__ubuf__ uint16_t *>(sTmpM  + 64U),  reinterpret_cast<__ubuf__ uint16_t *>(sTmpM + 96U),  1U, 1U, 1U, 1U, 8U, 8U, 8U);
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(sZMask + 96U),  reinterpret_cast<__ubuf__ uint16_t *>(sTmpM  + 128U), reinterpret_cast<__ubuf__ uint16_t *>(sTmpM + 160U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

                        uint32_t zCnts[NZSLAB];
                        uint32_t prevM = NMICRO;
                        #pragma nounroll
                        for (uint32_t iz = 0U; iz < NZSLAB; ++iz) {
                            POPCOUNT_WORDS_K8(sZMask + iz * 32U, wCnt, zCnts[iz]);
                        }

                        float xl1 = x0_0 - rPad, xh0 = x0_0 + rPad;
                        float xl2 = x0_1 - rPad, xh1 = x0_1 + rPad;
                        float yl1 = mid1 - rPad, yh0 = mid1 + rPad;

                        #pragma nounroll
                        for (uint32_t iz = 0U; iz < NZSLAB; ++iz) {
                            const uint32_t zCnt = zCnts[iz];
                            if (zCnt > 0U && zCnt <= ZSLAB_CAP) {
                                set_mask_count();
                                set_vector_mask(0ULL, static_cast<uint64_t>(wCnt));
                                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zX0), reinterpret_cast<__ubuf__ uint32_t *>(cX0), reinterpret_cast<__ubuf__ uint32_t *>(sZMask + iz * 32U), 1U, 1U, 0U, 8U, 0U);
                                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zX1), reinterpret_cast<__ubuf__ uint32_t *>(cX1), reinterpret_cast<__ubuf__ uint32_t *>(sZMask + iz * 32U), 1U, 1U, 0U, 8U, 0U);
                                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zX2), reinterpret_cast<__ubuf__ uint32_t *>(cX2), reinterpret_cast<__ubuf__ uint32_t *>(sZMask + iz * 32U), 1U, 1U, 0U, 8U, 0U);
                                vreducev2(zXJ,                                        cXJ,                                        reinterpret_cast<__ubuf__ uint32_t *>(sZMask + iz * 32U), 1U, 1U, 0U, 8U, 0U);
                                set_mask_norm();
                                set_vector_mask(~0ULL, ~0ULL);
                                pipe_barrier(PIPE_V);

                                const uint32_t zRep = (zCnt + 63U) >> 6;
                                vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(sXMask + 0U),  zX0, xh0, zRep, 1U, 1U, 1U, 8U);
                                vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(sTmpM  + 0U),  zX0, xl1, zRep, 1U, 1U, 1U, 8U);
                                vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(sTmpM  + 16U), zX0, xh1, zRep, 1U, 1U, 1U, 8U);
                                vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(sXMask + 32U), zX0, xl2, zRep, 1U, 1U, 1U, 8U);
                                vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(sYMask + 0U),  zX1, yh0, zRep, 1U, 1U, 1U, 8U);
                                vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(sYMask + 16U), zX1, yl1, zRep, 1U, 1U, 1U, 8U);
                                pipe_barrier(PIPE_V);
                                set_vector_mask(0ULL, ~0ULL);
                                vand(reinterpret_cast<__ubuf__ uint16_t *>(sXMask + 16U), reinterpret_cast<__ubuf__ uint16_t *>(sTmpM + 0U), reinterpret_cast<__ubuf__ uint16_t *>(sTmpM + 16U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                                pipe_barrier(PIPE_V);
                                for (uint32_t ix = 0U; ix < 3U; ++ix) {
                                    vand(reinterpret_cast<__ubuf__ uint16_t *>(xySlabM + (ix * 2U + 0U) * 16U), reinterpret_cast<__ubuf__ uint16_t *>(sXMask + ix * 16U), reinterpret_cast<__ubuf__ uint16_t *>(sYMask + 0U),  1U, 1U, 1U, 1U, 8U, 8U, 8U);
                                    vand(reinterpret_cast<__ubuf__ uint16_t *>(xySlabM + (ix * 2U + 1U) * 16U), reinterpret_cast<__ubuf__ uint16_t *>(sXMask + ix * 16U), reinterpret_cast<__ubuf__ uint16_t *>(sYMask + 16U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                                }
                                set_vector_mask(~0ULL, ~0ULL);
                                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

                                uint32_t mCnts[6];
                                #pragma nounroll
                                for (uint32_t xy = 0U; xy < 6U; ++xy) {
                                    POPCOUNT_WORDS_K8(xySlabM + xy * 16U, zCnt, mCnts[xy]);
                                }

                                #pragma nounroll
                                for (uint32_t xy = 0U; xy < 6U; ++xy) {
                                    uint32_t deferBase = 0U, deferQn = 0U;
                                    if (doOverlapC && prevM < NMICRO) {
                                        const uint32_t pm = prevM;
                                        prevM = NMICRO;
                                        const uint32_t pCnt = mcCnt[pm];
                                        if (pCnt > 0U) {
                                            if ((ovMicroMask & (1ULL << pm)) == 0ULL) {
                                                const uint32_t ovQn = MinU32(24U, pCnt);
                                                PrepFlush24K8(qIdx, resJ, qOrigBuf, lo0Buf, lo1Buf, hiBuf, stgC0, stgC1, mcStart[pm], ovQn, mte3Busy);
                                                deferBase = mcStart[pm]; deferQn = ovQn;
                                                if (pCnt > 24U) {
                                                    remOff[pm] = 24U;
                                                    unflushedMask |= (1ULL << pm);
                                                }
                                            } else {
                                                unflushedMask |= (1ULL << pm);
                                            }
                                        }
                                    }
                                    const uint32_t m = iz * 6U + xy;
                                    const uint32_t aCnt = mcCnt[m];
                                    const uint32_t mCnt = mCnts[xy];
                                    if (aCnt > 0U && mCnt > 0U) {
                                        if (mCnt <= MCAND_CAP) {
                                            set_mask_count();
                                            set_vector_mask(0ULL, static_cast<uint64_t>(zCnt));
                                            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(mX0), reinterpret_cast<__ubuf__ uint32_t *>(zX0), reinterpret_cast<__ubuf__ uint32_t *>(xySlabM + xy * 16U), 1U, 1U, 0U, 8U, 0U);
                                            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(mX1), reinterpret_cast<__ubuf__ uint32_t *>(zX1), reinterpret_cast<__ubuf__ uint32_t *>(xySlabM + xy * 16U), 1U, 1U, 0U, 8U, 0U);
                                            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(mX2), reinterpret_cast<__ubuf__ uint32_t *>(zX2), reinterpret_cast<__ubuf__ uint32_t *>(xySlabM + xy * 16U), 1U, 1U, 0U, 8U, 0U);
                                            vreducev2(mXJ,                                        zXJ,                                        reinterpret_cast<__ubuf__ uint32_t *>(xySlabM + xy * 16U), 1U, 1U, 0U, 8U, 0U);
                                            set_mask_norm();
                                            set_vector_mask(~0ULL, ~0ULL);
                                            pipe_barrier(PIPE_V);
                                            RunWave1SliceK8(mcStart[m], aCnt, mCnt, ignoreSame, r2Val, qX, qY, qZ, qIdx, mX0, mX1, mX2, mXJ, d2Buf, tmpA, tmpB, qBrcb0, qBrcb1, qBrcb2, hitMask, mBuf0, resJ, fillArr);
                                            prevM = m;
                                        } else {
                                            ovMicroMask |= (1ULL << m);
                                        }
                                    } else if (aCnt > 0U) {
                                        prevM = m;
                                    }
                                    if (deferQn > 0U) {
                                        EmitFlush24Mte3K8(outRow0, outRow1, qIdx, stgC0, stgC1, deferBase, deferQn, mte3Busy);
                                    }
                                }
                            } else {
                                if (doOverlapC && prevM < NMICRO) { unflushedMask |= (1ULL << prevM); prevM = NMICRO; }
                                for (uint32_t xy = 0U; xy < 6U; ++xy) {
                                    const uint32_t m = iz * 6U + xy;
                                    if (mcCnt[m] > 0U) {
                                        if (zCnt > ZSLAB_CAP) ovMicroMask |= (1ULL << m);
                                        else unflushedMask |= (1ULL << m);
                                    }
                                }
                            }
                        }

                        if (doOverlapC) {
                            if (prevM < NMICRO) { unflushedMask |= (1ULL << prevM); prevM = NMICRO; }
                            pipelinedFlushed = true;
                        }
                        if (ovMicroMask != 0ULL) { unflushedMask |= ovMicroMask; }

                        if (ignoreSame != 0U && runS > 0U) {
                            mte3Busy = AuditAndPatchGlobalK8(runS, wCnt, wRep, r2Val, doOverlapC, mte3Busy, outRow0, outRow1);
                        }
                        if (mte3Busy) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); mte3Busy = false; }
                    }

                    if (ovMicroMask != 0ULL || runW2ThisWave || moreX) {
                        __ubuf__ uint32_t *coldMeta = reinterpret_cast<__ubuf__ uint32_t *>(ub + 195328U);
                        if (!firstWaveDone) {
                            for (uint32_t m = 0U; m < NMICRO; ++m) { coldMeta[m] = mcStart[m]; coldMeta[30U + m] = mcCnt[m]; }
                            for (uint32_t iz = 0U; iz < NZSLAB; ++iz) { coldMeta[60U + iz] = mcStart[iz * 6U]; coldMeta[65U + iz] = 0U; }
                        }
                        const uint32_t cFlags = ((runW2ThisWave && wCnt > 0U) ? 1U : 0U) | (moreX ? 2U : 0U) | (firstWaveDone ? 4U : 0U);
                        RunColdWave2DispatchK8(ovMicroMask, cFlags, wCnt, wRep, ignoreSame, r2Val, rPad);
                        if (moreX) {
                            activeZSlabs = coldMeta[106U];
                            if (activeZSlabs > 0U) {
                                __ubuf__ float *cb = reinterpret_cast<__ubuf__ float *>(coldMeta + 100U);
                                coreLo0 = cb[0]; coreHi0 = cb[1]; coreLo1 = cb[2]; coreHi1 = cb[3]; coreLo2 = cb[4]; coreHi2 = cb[5];
                            }
                        }
                    }
                    firstWaveDone = true;
                    wCnt = 0U;
                }
            }
        }

        {
            const uint64_t flushMask = pipelinedFlushed ? unflushedMask : ((1ULL << NMICRO) - 1ULL);
            if (flushMask != 0ULL) {
                pipe_barrier(PIPE_ALL);
                #pragma nounroll
                for (uint32_t m = 0U; m < NMICRO; ++m) {
                    if ((flushMask & (1ULL << m)) == 0ULL) continue;
                    const uint32_t cnt = mcCnt[m];
                    if (cnt == 0U) continue;
                    const uint32_t rOff = pipelinedFlushed ? static_cast<uint32_t>(remOff[m]) : 0U;
                    mte3Busy = FlushTailMicroK8(mcStart[m], rOff, cnt, mte3Busy, outRow0, outRow1);
                }
                if (mte3Busy) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); mte3Busy = false; }
            }
        }
        pipe_barrier(PIPE_ALL);

        if (seenInCell <= skipQ + MAX_CELL_Q) break;
    }


    #undef POPCOUNT_WORDS_K8
    #undef SET_VALID_BITS_K8
    #undef AABB6_HALFOPEN_K8
    #undef AABB6_FILTER_K8
}
