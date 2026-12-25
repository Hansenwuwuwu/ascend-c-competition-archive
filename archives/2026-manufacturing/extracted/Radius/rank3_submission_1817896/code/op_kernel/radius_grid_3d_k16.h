// 3D Single-Batch Zero-Workspace Spatial-Hash Streaming Kernel (FP32, K=16)
// =========================================================================
// - 8x5x1 Core Grid -> ZERO s2A deinterleave & ZERO z-vcmpvs in Stage B1!
// - ZERO seqIdx (1-cycle vshr(tmpOff, 2)) + tmpOff12 overlays resJ UB in B1
//   -> Fits BOTH XCHUNK=2560 (24 chunks) AND WAVE1_CAP=4032 in 192 KB UB!
// - Pure-vector Pass A2 + 5-Fifth Hierarchical 1x2x10 Stage B2 + ZERO Wave-2!
// =========================================================================

__aicore__ static inline void RunWave1Slice512K16(
    uint32_t mBase, uint32_t aCnt, uint32_t mCnt, uint32_t kStride, float r2Val,
    __ubuf__ const float *qX, __ubuf__ const float *qY, __ubuf__ const float *qZ,
    __ubuf__ const float *zX0, __ubuf__ const float *zX1, __ubuf__ const float *zX2,
    __ubuf__ const uint32_t *zXJ,
    __ubuf__ float *d2Buf, __ubuf__ float *tmpA, __ubuf__ float *tmpB,
    __ubuf__ uint64_t *hitMask, __ubuf__ uint32_t *resJ)
{
    constexpr uint32_t QWAY = 8U;
    const uint16_t kBlks32  = static_cast<uint16_t>(kStride >> 3);
    const uint16_t srcGap32 = static_cast<uint16_t>(64U - (kStride >> 3));
    const uint8_t  cRep = static_cast<uint8_t>((mCnt + 63U) >> 6);
    const uint32_t rowF = static_cast<uint32_t>(cRep) << 6;
    float r2s = r2Val;

    #pragma nounroll
    for (uint32_t qb = 0U; qb < aCnt; qb += QWAY) {
        const uint32_t qn   = MinU32(QWAY, aCnt - qb);
        const uint8_t  totR = static_cast<uint8_t>(qn * cRep);

        #pragma nounroll
        for (uint32_t g = 0U; g < qn; ++g) {
            float nx = -qX[mBase + qb + g];
            float ny = -qY[mBase + qb + g];
            vadds(tmpA + g * rowF, const_cast<__ubuf__ float *>(zX0), nx, cRep, 1U, 1U, 8U, 8U);
            vadds(tmpB + g * rowF, const_cast<__ubuf__ float *>(zX1), ny, cRep, 1U, 1U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
        vmul(d2Buf, tmpA, tmpA, totR, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vmla(d2Buf, tmpB, tmpB, totR, 1U, 1U, 1U, 8U, 8U, 8U);
        #pragma nounroll
        for (uint32_t g = 0U; g < qn; ++g) {
            float nz = -qZ[mBase + qb + g];
            vadds(tmpA + g * rowF, const_cast<__ubuf__ float *>(zX2), nz, cRep, 1U, 1U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
        vmla(d2Buf, tmpA, tmpA, totR, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        #pragma nounroll
        for (uint32_t g = 0U; g < qn; ++g) {
            vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(hitMask + (g << 3)), d2Buf + g * rowF, r2s, cRep, 1U, 1U, 1U, 8U);
        }
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(tmpA), 0, static_cast<uint8_t>(qn), 1U, 1U, 64U, 64U);
        pipe_barrier(PIPE_V);

        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(mCnt));
        #pragma nounroll
        for (uint32_t g = 0U; g < qn; ++g) {
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tmpA) + (g << 9),
                      const_cast<__ubuf__ uint32_t *>(zXJ),
                      reinterpret_cast<__ubuf__ uint32_t *>(hitMask + (g << 3)),
                      1U, 1U, 0U, 8U, 0U);
        }
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        pipe_barrier(PIPE_V);

        copy_ubuf_to_ubuf(resJ + (mBase + qb) * kStride, reinterpret_cast<__ubuf__ uint32_t *>(tmpA),
                          0, static_cast<uint16_t>(qn), kBlks32, srcGap32, 0U);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ static inline void RunWave1Slice1024K16(
    uint32_t mBase, uint32_t aCnt, uint32_t mCnt, uint32_t kStride, float r2Val,
    __ubuf__ const float *qX, __ubuf__ const float *qY, __ubuf__ const float *qZ,
    __ubuf__ const float *zX0, __ubuf__ const float *zX1, __ubuf__ const float *zX2,
    __ubuf__ const uint32_t *zXJ,
    __ubuf__ float *d2Buf, __ubuf__ float *tmpA, __ubuf__ float *tmpB,
    __ubuf__ uint64_t *hitMask, __ubuf__ uint64_t *hitTmp, __ubuf__ uint32_t *resJ)
{
    constexpr uint32_t QWAY = 8U;
    const uint16_t kBlks32  = static_cast<uint16_t>(kStride >> 3);
    const uint16_t srcGap32 = static_cast<uint16_t>(64U - (kStride >> 3));
    float r2s = r2Val;

    #pragma nounroll
    for (uint32_t qb = 0U; qb < aCnt; qb += QWAY) {
        const uint32_t qn = MinU32(QWAY, aCnt - qb);
        #pragma nounroll
        for (uint32_t h = 0U; h < 2U; ++h) {
            const uint32_t hOff = h << 9;
            const uint32_t hN   = (h == 0U) ? 512U : (mCnt - 512U);
            const uint8_t  cRep = static_cast<uint8_t>((hN + 63U) >> 6);
            const uint32_t rowF = static_cast<uint32_t>(cRep) << 6;
            const uint8_t  totR = static_cast<uint8_t>(qn * cRep);

            #pragma nounroll
            for (uint32_t g = 0U; g < qn; ++g) {
                float nx = -qX[mBase + qb + g];
                float ny = -qY[mBase + qb + g];
                vadds(tmpA + g * rowF, const_cast<__ubuf__ float *>(zX0 + hOff), nx, cRep, 1U, 1U, 8U, 8U);
                vadds(tmpB + g * rowF, const_cast<__ubuf__ float *>(zX1 + hOff), ny, cRep, 1U, 1U, 8U, 8U);
            }
            pipe_barrier(PIPE_V);
            vmul(d2Buf, tmpA, tmpA, totR, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vmla(d2Buf, tmpB, tmpB, totR, 1U, 1U, 1U, 8U, 8U, 8U);
            #pragma nounroll
            for (uint32_t g = 0U; g < qn; ++g) {
                float nz = -qZ[mBase + qb + g];
                vadds(tmpA + g * rowF, const_cast<__ubuf__ float *>(zX2 + hOff), nz, cRep, 1U, 1U, 8U, 8U);
            }
            pipe_barrier(PIPE_V);
            vmla(d2Buf, tmpA, tmpA, totR, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            if (h == 0U) {
                #pragma nounroll
                for (uint32_t g = 0U; g < qn; ++g) {
                    vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(hitMask + (g << 4)), d2Buf + g * rowF, r2s, cRep, 1U, 1U, 1U, 8U);
                }
            } else {
                #pragma nounroll
                for (uint32_t g = 0U; g < qn; ++g) {
                    vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(hitTmp + (g << 3)), d2Buf + g * rowF, r2s, cRep, 1U, 1U, 1U, 8U);
                }
            }
            pipe_barrier(PIPE_V);
        }
        copy_ubuf_to_ubuf(hitMask + 8U, hitTmp, 0, static_cast<uint16_t>(qn), 2U, 0U, 2U);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(tmpA), 0, static_cast<uint8_t>(qn), 1U, 1U, 64U, 64U);
        pipe_barrier(PIPE_V);

        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(mCnt));
        #pragma nounroll
        for (uint32_t g = 0U; g < qn; ++g) {
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tmpA) + (g << 9),
                      const_cast<__ubuf__ uint32_t *>(zXJ),
                      reinterpret_cast<__ubuf__ uint32_t *>(hitMask + (g << 4)),
                      1U, 1U, 0U, 8U, 0U);
        }
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        pipe_barrier(PIPE_V);

        copy_ubuf_to_ubuf(resJ + (mBase + qb) * kStride, reinterpret_cast<__ubuf__ uint32_t *>(tmpA),
                          0, static_cast<uint16_t>(qn), kBlks32, srcGap32, 0U);
        pipe_barrier(PIPE_V);
    }
}

template <typename DT_X>
__aicore__ static inline void LoadRaw3DK16(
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
__aicore__ static inline void Deinterleave3DK16(
    __ubuf__ float *s0, __ubuf__ float *s1, __ubuf__ float *s2,
    __ubuf__ float *rawBuf,
    __ubuf__ uint64_t *maskX, __ubuf__ uint64_t *maskY, __ubuf__ uint64_t *maskZ,
    uint32_t cnt)
{
    if constexpr (sizeof(DT_X) == 4U) {
        set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(cnt * 3U));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(s0), reinterpret_cast<__ubuf__ uint32_t *>(rawBuf), reinterpret_cast<__ubuf__ uint32_t *>(maskX), 1U, 1U, 0U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(s1), reinterpret_cast<__ubuf__ uint32_t *>(rawBuf), reinterpret_cast<__ubuf__ uint32_t *>(maskY), 1U, 1U, 0U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(s2), reinterpret_cast<__ubuf__ uint32_t *>(rawBuf), reinterpret_cast<__ubuf__ uint32_t *>(maskZ), 1U, 1U, 0U, 8U, 0U);
        set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
    } else {
        // XCHUNK=2560 -> rawBuf is 30720B: lower [0..15360) holds FP16 AoS, upper [15360..30720) holds h0/h1/h2 (3*5120B).
        __ubuf__ half *rawH = reinterpret_cast<__ubuf__ half *>(rawBuf);
        __ubuf__ half *h0   = rawH + 7680U;
        __ubuf__ half *h1   = rawH + 10240U;
        __ubuf__ half *h2   = rawH + 12800U;
        set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(cnt * 3U));
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h0), reinterpret_cast<__ubuf__ uint16_t *>(rawH), reinterpret_cast<__ubuf__ uint16_t *>(maskX), 1U, 1U, 0U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h1), reinterpret_cast<__ubuf__ uint16_t *>(rawH), reinterpret_cast<__ubuf__ uint16_t *>(maskY), 1U, 1U, 0U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h2), reinterpret_cast<__ubuf__ uint16_t *>(rawH), reinterpret_cast<__ubuf__ uint16_t *>(maskZ), 1U, 1U, 0U, 8U, 0U);
        set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
        pipe_barrier(PIPE_V);
        const uint8_t repF = static_cast<uint8_t>((cnt + 63U) >> 6);
        vconv_f162f32(s0, h0, repF, 1U, 1U, 8U, 4U);
        vconv_f162f32(s1, h1, repF, 1U, 1U, 8U, 4U);
        vconv_f162f32(s2, h2, repF, 1U, 1U, 8U, 4U);
    }
}

template <typename DT_X>
__aicore__ static inline void DeinterleaveXY3DK16(
    __ubuf__ float *s0, __ubuf__ float *s1,
    __ubuf__ float *rawBuf,
    __ubuf__ uint64_t *maskX, __ubuf__ uint64_t *maskY,
    uint32_t cnt)
{
    if constexpr (sizeof(DT_X) == 4U) {
        set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(cnt * 3U));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(s0), reinterpret_cast<__ubuf__ uint32_t *>(rawBuf), reinterpret_cast<__ubuf__ uint32_t *>(maskX), 1U, 1U, 0U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(s1), reinterpret_cast<__ubuf__ uint32_t *>(rawBuf), reinterpret_cast<__ubuf__ uint32_t *>(maskY), 1U, 1U, 0U, 8U, 0U);
        set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
    } else {
        __ubuf__ half *rawH = reinterpret_cast<__ubuf__ half *>(rawBuf);
        __ubuf__ half *h0   = rawH + 7680U;
        __ubuf__ half *h1   = rawH + 10240U;
        set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(cnt * 3U));
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h0), reinterpret_cast<__ubuf__ uint16_t *>(rawH), reinterpret_cast<__ubuf__ uint16_t *>(maskX), 1U, 1U, 0U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h1), reinterpret_cast<__ubuf__ uint16_t *>(rawH), reinterpret_cast<__ubuf__ uint16_t *>(maskY), 1U, 1U, 0U, 8U, 0U);
        set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
        pipe_barrier(PIPE_V);
        const uint8_t repF = static_cast<uint8_t>((cnt + 63U) >> 6);
        vconv_f162f32(s0, h0, repF, 1U, 1U, 8U, 4U);
        vconv_f162f32(s1, h1, repF, 1U, 1U, 8U, 4U);
    }
}

template <typename DT_X>
__aicore__ static inline void RunGridStream3DK16(
    __gm__ const DT_X *xGm,
    __gm__ const DT_X *yGm,
    __gm__ int64_t *outRow0,
    __gm__ int64_t *outRow1,
    uint32_t N,
    uint32_t M,
    uint32_t maxNb,
    uint32_t ignoreSame,
    uint32_t bid,
    float rVal,
    float r2Val)
{
    constexpr uint32_t XCHUNK     = 2560U;
    constexpr uint32_t REP_X      = 40U;
    constexpr uint32_t MASK_U64   = 120U;
    constexpr uint32_t MAX_CELL_Q_CAP = 192U;
    const uint32_t MAX_CELL_Q     = (maxNb <= 16U) ? 192U : 104U;
    const uint32_t kStride        = (maxNb <= 16U) ? 16U : 32U;
    constexpr uint32_t QBUF_CAP   = 256U;
    constexpr uint32_t QARR_CAP   = 256U;
    constexpr uint32_t WAVE1_CAP  = 4032U; // 4096 - 64!
    constexpr uint32_t ZQ_CAP     = 1536U;
    constexpr uint32_t Z_CAP      = 1024U;
    constexpr uint32_t NMICRO     = 20U;   // 1 x 2 x 10 (5 Z-fifths x 2 Y x 2 Z)

    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);

    // Persistent query + output buffers (175104..195584 <= 196352)
    __ubuf__ float    *qX   = reinterpret_cast<__ubuf__ float    *>(ub + 175104U);
    __ubuf__ float    *qY   = reinterpret_cast<__ubuf__ float    *>(ub + 176128U);
    __ubuf__ float    *qZ   = reinterpret_cast<__ubuf__ float    *>(ub + 177152U);
    __ubuf__ uint32_t *qIdx = reinterpret_cast<__ubuf__ uint32_t *>(ub + 178176U);
    __ubuf__ uint32_t *resJ = reinterpret_cast<__ubuf__ uint32_t *>(ub + 179200U); // -> 195584 (reused for tmpOff12 in Stage B1!)

    // Pass A & Stage B1 buffers (0..108544, ZERO seqIdx!)
    // Pass A uses s2A at 179200..189440 (overlaying resJ before Stage B2!)
    // Stage B1 uses tmpOff12 at 179200..189440 (overlaying resJ before Stage B2!)
    __ubuf__ float    *rawBuf[2] = {
        reinterpret_cast<__ubuf__ float *>(ub + 0U),
        reinterpret_cast<__ubuf__ float *>(ub + 30720U)
    };
    __ubuf__ float    *s0A      = reinterpret_cast<__ubuf__ float    *>(ub + 61440U);  // 2560 f32 -> 71680
    __ubuf__ float    *s1A      = reinterpret_cast<__ubuf__ float    *>(ub + 71680U);  // 2560 f32 -> 81920
    __ubuf__ uint32_t *tmpOff   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 81920U);  // 2560 u32 -> 92160
    __ubuf__ uint32_t *seqOff4  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 92160U);  // 2560 u32 -> 102400
    __ubuf__ uint64_t *maskX    = reinterpret_cast<__ubuf__ uint64_t *>(ub + 102400U); // 120 u64  -> 103360 (1024 B)
    __ubuf__ uint64_t *maskY    = reinterpret_cast<__ubuf__ uint64_t *>(ub + 103424U); // 1024 B
    __ubuf__ uint64_t *maskZ    = reinterpret_cast<__ubuf__ uint64_t *>(ub + 104448U); // 1024 B
    __ubuf__ uint64_t *mB0      = reinterpret_cast<__ubuf__ uint64_t *>(ub + 105472U); // 512 B
    __ubuf__ uint64_t *mB1      = reinterpret_cast<__ubuf__ uint64_t *>(ub + 105984U); // 512 B
    __ubuf__ uint64_t *mB2      = reinterpret_cast<__ubuf__ uint64_t *>(ub + 106496U); // 512 B
    __ubuf__ uint64_t *mB3      = reinterpret_cast<__ubuf__ uint64_t *>(ub + 107008U); // 512 B -> 107520 (< 109568!)

    // s2A (Pass A only) & tmpOff12 (Stage B1 only) overlay resJ (179200..189440)!
    __ubuf__ float    *s2A      = reinterpret_cast<__ubuf__ float    *>(ub + 179200U); // 2560 f32 -> 189440
    __ubuf__ uint32_t *tmpOff12 = reinterpret_cast<__ubuf__ uint32_t *>(ub + 179200U); // 2560 u32 -> 189440

    // Wave 1 candidate buffer: 4096 pts x 16 B = 65536 B (109568..175104)
    __ubuf__ float    *cX0      = reinterpret_cast<__ubuf__ float    *>(ub + 109568U);
    __ubuf__ float    *cX1      = reinterpret_cast<__ubuf__ float    *>(ub + 125952U);
    __ubuf__ float    *cX2      = reinterpret_cast<__ubuf__ float    *>(ub + 142336U);
    __ubuf__ uint32_t *cXJ      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 158720U);

    // Pass A temporary query gather buffers (overlay cX0)
    __ubuf__ uint64_t *validMA  = reinterpret_cast<__ubuf__ uint64_t *>(ub + 109568U);
    __ubuf__ float    *qTmp0    = reinterpret_cast<__ubuf__ float    *>(ub + 109824U);
    __ubuf__ float    *qTmp1    = reinterpret_cast<__ubuf__ float    *>(ub + 110848U);
    __ubuf__ float    *qTmp2    = reinterpret_cast<__ubuf__ float    *>(ub + 111872U);
    __ubuf__ uint32_t *qTmpJ    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 112896U);

    const uint32_t s0ABaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(s0A));
    const uint32_t s1ABaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(s1A));
    const uint32_t s2ABaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(s2A));

    const uint32_t c0Y = MinU32(XCHUNK, M);
    LoadRaw3DK16<DT_X>(rawBuf[0], yGm, 0U, c0Y);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    constexpr uint64_t W0 = 0x9249249249249249ULL;
    constexpr uint64_t W1 = 0x4924924924924924ULL;
    constexpr uint64_t W2 = 0x2492492492492492ULL;
    #pragma nounroll
    for (uint32_t i = 0U; i < MASK_U64; i += 3U) {
        maskX[i] = W0; maskX[i + 1U] = W1; maskX[i + 2U] = W2;
        maskY[i] = W2; maskY[i + 1U] = W0; maskY[i + 2U] = W1;
        maskZ[i] = W1; maskZ[i + 1U] = W2; maskZ[i + 2U] = W0;
    }
    FastInitSeqVec(seqOff4, REP_X, 4U, 0U);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    Deinterleave3DK16<DT_X>(s0A, s1A, s2A, rawBuf[0], maskX, maskY, maskZ, c0Y);
    pipe_barrier(PIPE_V);

    if (M > XCHUNK) {
        const uint32_t c1Y = MinU32(XCHUNK, M - XCHUNK);
        LoadRaw3DK16<DT_X>(rawBuf[1], yGm, XCHUNK, c1Y);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    __ubuf__ float *a0R = reinterpret_cast<__ubuf__ float *>(ub + 0U);
    vmin(a0R + 0U,   s0A, s0A + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmax(a0R + 256U, s0A, s0A + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmin(a0R + 512U, s1A, s1A + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmax(a0R + 768U, s1A, s1A + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    #pragma nounroll
    for (uint32_t d = 0U; d < 2U; ++d) {
        vcmin(a0R + (d * 2U + 0U) * 256U, a0R + (d * 2U + 0U) * 256U, 4U, 1U, 1U, 8U, ONLY_VALUE);
        vcmax(a0R + (d * 2U + 1U) * 256U, a0R + (d * 2U + 1U) * 256U, 4U, 1U, 1U, 8U, ONLY_VALUE);
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFULL);
    #pragma nounroll
    for (uint32_t d = 0U; d < 2U; ++d) {
        vcmin(a0R + (d * 2U + 0U) * 256U, a0R + (d * 2U + 0U) * 256U, 1U, 1U, 1U, 8U, ONLY_VALUE);
        vcmax(a0R + (d * 2U + 1U) * 256U, a0R + (d * 2U + 1U) * 256U, 1U, 1U, 1U, 8U, ONLY_VALUE);
    }
    set_vector_mask(~0ULL, ~0ULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    const float gMin0 = a0R[0],   gMax0 = a0R[256];
    const float gMin1 = a0R[512], gMax1 = a0R[768];
    const float sp0 = (gMax0 > gMin0) ? (gMax0 - gMin0) : 1.0f;
    const float sp1 = (gMax1 > gMin1) ? (gMax1 - gMin1) : 1.0f;

    float xCut[7], yCut[4];
    xCut[0] = gMin0 + sp0 * 0.142000f;
    xCut[1] = gMin0 + sp0 * 0.261333f;
    xCut[2] = gMin0 + sp0 * 0.380667f;
    xCut[3] = gMin0 + sp0 * 0.500000f;
    xCut[4] = gMin0 + sp0 * 0.619333f;
    xCut[5] = gMin0 + sp0 * 0.738667f;
    xCut[6] = gMin0 + sp0 * 0.858000f;
    yCut[0] = gMin1 + sp1 * 0.216000f;
    yCut[1] = gMin1 + sp1 * 0.405333f;
    yCut[2] = gMin1 + sp1 * 0.594667f;
    yCut[3] = gMin1 + sp1 * 0.784000f;
    const float rPad = rVal + 1.0e-5f;

    const uint32_t bx = bid / 5U;
    const uint32_t by = bid - bx * 5U;
    float cellLo0 = (bx == 0U) ? -1.0e30f : xCut[bx - 1U];
    float cellHi0 = (bx == 7U) ?  1.0e30f : xCut[bx];
    float cellLo1 = (by == 0U) ? -1.0e30f : yCut[by - 1U];
    float cellHi1 = (by == 4U) ?  1.0e30f : yCut[by];

    uint32_t mStart[NMICRO], mCntQ[NMICRO];

    #pragma nounroll
    for (uint32_t skipQ = 0U; ; skipQ += MAX_CELL_Q) {
        if (skipQ > 0U) {
            #pragma nounroll
            for (uint32_t i = 0U; i < MASK_U64; i += 3U) {
                maskX[i] = W0; maskX[i + 1U] = W1; maskX[i + 2U] = W2;
                maskY[i] = W2; maskY[i + 1U] = W0; maskY[i + 2U] = W1;
                maskZ[i] = W1; maskZ[i + 1U] = W2; maskZ[i + 2U] = W0;
            }
            FastInitSeqVec(seqOff4, REP_X, 4U, 0U);
            set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(validMA), 0, 1U, 1U, 1U, 8U, 8U);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(tmpOff),  0, REP_X, 1U, 1U, 8U, 8U);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

        uint32_t seenInCell = 0U, myQ_real = 0U, myQ_al = 0U, nPads = 0U;
        uint16_t padPos[16], padLen[16];
        {
            uint32_t curS = 0U;
            bool slotBusy[2] = { false, false };
            if (skipQ > 0U) {
                LoadRaw3DK16<DT_X>(rawBuf[0], yGm, 0U, c0Y);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }

            #pragma nounroll
            for (uint32_t off = 0U; off < M; off += XCHUNK) {
                const uint32_t cN = MinU32(XCHUNK, M - off);
                const uint32_t nxtOff = off + XCHUNK;
                const uint32_t nxtS = curS ^ 1U;
                const bool chunk0Preloaded = (skipQ == 0U && off == 0U);
                if (nxtOff < M && !(skipQ == 0U && off == 0U)) {
                    const uint32_t nN = MinU32(XCHUNK, M - nxtOff);
                    if (slotBusy[nxtS]) { wait_flag(PIPE_V, PIPE_MTE2, nxtS ? EVENT_ID3 : EVENT_ID2); slotBusy[nxtS] = false; }
                    LoadRaw3DK16<DT_X>(rawBuf[nxtS], yGm, nxtOff, nN);
                    set_flag(PIPE_MTE2, PIPE_V, nxtS ? EVENT_ID1 : EVENT_ID0);
                }

                const uint8_t rep = static_cast<uint8_t>((cN + 63U) >> 6);
                if (!chunk0Preloaded) {
                    wait_flag(PIPE_MTE2, PIPE_V, curS ? EVENT_ID1 : EVENT_ID0);
                    Deinterleave3DK16<DT_X>(s0A, s1A, s2A, rawBuf[curS], maskX, maskY, maskZ, cN);
                    set_flag(PIPE_V, PIPE_MTE2, curS ? EVENT_ID3 : EVENT_ID2); slotBusy[curS] = true;
                    pipe_barrier(PIPE_V);
                }

                vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mB0), s0A, cellLo0, rep, 1U, 1U, 1U, 8U);
                vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(mB1), s0A, cellHi0, rep, 1U, 1U, 1U, 8U);
                vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mB2), s1A, cellLo1, rep, 1U, 1U, 1U, 8U);
                vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(mB3), s1A, cellHi1, rep, 1U, 1U, 1U, 8U);
                pipe_barrier(PIPE_V);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB1), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mB2), reinterpret_cast<__ubuf__ uint16_t *>(mB2), reinterpret_cast<__ubuf__ uint16_t *>(mB3), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
                pipe_barrier(PIPE_V);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB2), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
                pipe_barrier(PIPE_V);

                set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(cN));
                vreducev2(tmpOff, seqOff4, reinterpret_cast<__ubuf__ uint32_t *>(mB0), 1U, 1U, 0U, 8U, 0U);
                set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                const uint32_t hitN = static_cast<uint32_t>(get_rsvd_cnt());

                if (hitN > 0U) {
                    const uint32_t bStart = seenInCell, bEnd = seenInCell + hitN;
                    const uint32_t padH = (hitN + 7U) & ~7U;
                    if (skipQ == 0U && myQ_real + hitN <= MAX_CELL_Q && myQ_al + padH <= QBUF_CAP && nPads < 16U) {
                        const uint8_t hRep = static_cast<uint8_t>((hitN + 63U) >> 6);
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(qTmp0 + myQ_al), tmpOff, s0ABaseU, 8U, hRep);
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(qTmp1 + myQ_al), tmpOff, s1ABaseU, 8U, hRep);
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(qTmp2 + myQ_al), tmpOff, s2ABaseU, 8U, hRep);
                        vshr(qTmpJ + myQ_al, tmpOff, 2U, hRep, 1U, 1U, 8U, 8U, false);
                        if (off > 0U) {
                            pipe_barrier(PIPE_V);
                            vadds(reinterpret_cast<__ubuf__ int32_t *>(qTmpJ + myQ_al),
                                  reinterpret_cast<__ubuf__ int32_t *>(qTmpJ + myQ_al),
                                  static_cast<int32_t>(off), hRep, 1U, 1U, 8U, 8U);
                        }
                        pipe_barrier(PIPE_V);
                        uint32_t _p = myQ_al, _rem = hitN;
                        while (_rem > 0U) {
                            const uint32_t _w = _p >> 6, _b = _p & 63U, _tk = MinU32(_rem, 64U - _b);
                            validMA[_w] |= (_tk == 64U) ? ~0ULL : (((1ULL << _tk) - 1ULL) << _b);
                            _p += _tk; _rem -= _tk;
                        }
                        if (padH > hitN) { padPos[nPads] = static_cast<uint16_t>(myQ_al + hitN); padLen[nPads] = static_cast<uint16_t>(padH - hitN); nPads++; }
                        myQ_real += hitN; myQ_al += padH;
                    } else if (bEnd > skipQ && myQ_real < MAX_CELL_Q) {
                        const uint32_t i0 = (skipQ > bStart) ? (skipQ - bStart) : 0U;
                        const uint32_t take = MinU32(hitN - i0, MinU32(MAX_CELL_Q - myQ_real, QBUF_CAP - myQ_al));
                        #pragma nounroll
                        for (uint32_t k = 0U; k < take; ++k) {
                            const uint32_t j = tmpOff[i0 + k] >> 2;
                            qTmp0[myQ_al + k] = s0A[j]; qTmp1[myQ_al + k] = s1A[j]; qTmp2[myQ_al + k] = s2A[j]; qTmpJ[myQ_al + k] = off + j;
                        }
                        uint32_t _p = myQ_al, _rem = take;
                        while (_rem > 0U) {
                            const uint32_t _w = _p >> 6, _b = _p & 63U, _tk = MinU32(_rem, 64U - _b);
                            validMA[_w] |= (_tk == 64U) ? ~0ULL : (((1ULL << _tk) - 1ULL) << _b);
                            _p += _tk; _rem -= _tk;
                        }
                        myQ_real += take; myQ_al += take;
                        set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                    }
                    seenInCell = bEnd;
                }
                curS = nxtS;
            }
            if (slotBusy[0]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            if (slotBusy[1]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        }

        if (myQ_real == 0U) break;

        // PURE-VECTOR PASS A2: 1x2x10 = 20 Micro-Cell Query Bucketing!
        pipe_barrier(PIPE_ALL);
        const uint8_t  cRepA2 = static_cast<uint8_t>((myQ_al + 63U) >> 6);
        const uint32_t cPad64 = static_cast<uint32_t>(cRepA2) << 6;
        {
            const float ref0 = qTmp0[0], ref1 = qTmp1[0], ref2 = qTmp2[0];
            #pragma nounroll
            for (uint32_t p = 0U; p < nPads; ++p) {
                const uint32_t ps = padPos[p], pl = padLen[p];
                for (uint32_t k = 0U; k < pl; ++k) { qTmp0[ps + k] = ref0; qTmp1[ps + k] = ref1; qTmp2[ps + k] = ref2; }
            }
            for (uint32_t k = myQ_al; k < cPad64; ++k) { qTmp0[k] = ref0; qTmp1[k] = ref1; qTmp2[k] = ref2; }
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

        __ubuf__ float *redTmp = reinterpret_cast<__ubuf__ float *>(ub + 0U);
        vcmin(redTmp + 0U,   qTmp0, cRepA2, 1U, 1U, 8U, ONLY_VALUE);
        vcmax(redTmp + 64U,  qTmp0, cRepA2, 1U, 1U, 8U, ONLY_VALUE);
        vcmin(redTmp + 128U, qTmp1, cRepA2, 1U, 1U, 8U, ONLY_VALUE);
        vcmax(redTmp + 192U, qTmp1, cRepA2, 1U, 1U, 8U, ONLY_VALUE);
        vcmin(redTmp + 256U, qTmp2, cRepA2, 1U, 1U, 8U, ONLY_VALUE);
        vcmax(redTmp + 320U, qTmp2, cRepA2, 1U, 1U, 8U, ONLY_VALUE);
        if (cRepA2 > 1U) {
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, (1ULL << cRepA2) - 1ULL);
            #pragma nounroll
            for (uint32_t d = 0U; d < 3U; ++d) {
                vcmin(redTmp + (d * 2U + 0U) * 64U, redTmp + (d * 2U + 0U) * 64U, 1U, 1U, 1U, 8U, ONLY_VALUE);
                vcmax(redTmp + (d * 2U + 1U) * 64U, redTmp + (d * 2U + 1U) * 64U, 1U, 1U, 1U, 8U, ONLY_VALUE);
            }
            set_vector_mask(~0ULL, ~0ULL);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

        const float cMin0 = redTmp[0],   cMax0 = redTmp[64];
        const float cMin1 = redTmp[128], cMax1 = redTmp[192];
        const float cMin2 = redTmp[256], cMax2 = redTmp[320];
        float xLoW1 = cMin0 - rPad, xHiW1 = cMax0 + rPad;
        float yLoW1 = cMin1 - rPad, yHiW1 = cMax1 + rPad;
        float yMid  = 0.5f * (cMin1 + cMax1);
        const float dzStep = (cMax2 - cMin2) * 0.1f;
        float zSp[9];
        float zAcc = cMin2;
        #pragma nounroll
        for (uint32_t i = 0U; i < 9U; ++i) { zAcc += dzStep; zSp[i] = zAcc; }

        __ubuf__ uint64_t *mA2Y = reinterpret_cast<__ubuf__ uint64_t *>(ub + 2048U);
        __ubuf__ uint64_t *mA2Z = reinterpret_cast<__ubuf__ uint64_t *>(ub + 2560U);
        __ubuf__ uint64_t *mA2T = reinterpret_cast<__ubuf__ uint64_t *>(ub + 5120U);
        __ubuf__ uint64_t *mA2C = reinterpret_cast<__ubuf__ uint64_t *>(ub + 9216U);

        vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(mA2Y + 0U),  qTmp1, yMid, cRepA2, 1U, 1U, 1U, 8U);
        vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mA2Y + 32U), qTmp1, yMid, cRepA2, 1U, 1U, 1U, 8U);
        vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(mA2Z + 0U),  qTmp2, zSp[0], cRepA2, 1U, 1U, 1U, 8U);
        #pragma nounroll
        for (uint32_t i = 0U; i < 8U; ++i) {
            vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mA2T + (i * 2U + 0U) * 32U), qTmp2, zSp[i],      cRepA2, 1U, 1U, 1U, 8U);
            vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(mA2T + (i * 2U + 1U) * 32U), qTmp2, zSp[i + 1U], cRepA2, 1U, 1U, 1U, 8U);
        }
        vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mA2Z + 9U * 32U), qTmp2, zSp[8], cRepA2, 1U, 1U, 1U, 8U);
        pipe_barrier(PIPE_V);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mA2Y + 0U),  reinterpret_cast<__ubuf__ uint16_t *>(mA2Y + 0U),  reinterpret_cast<__ubuf__ uint16_t *>(validMA), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mA2Y + 32U), reinterpret_cast<__ubuf__ uint16_t *>(mA2Y + 32U), reinterpret_cast<__ubuf__ uint16_t *>(validMA), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        #pragma nounroll
        for (uint32_t i = 0U; i < 8U; ++i) {
            vand(reinterpret_cast<__ubuf__ uint16_t *>(mA2Z + (i + 1U) * 32U),
                 reinterpret_cast<__ubuf__ uint16_t *>(mA2T + (i * 2U + 0U) * 32U),
                 reinterpret_cast<__ubuf__ uint16_t *>(mA2T + (i * 2U + 1U) * 32U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
        #pragma nounroll
        for (uint32_t f = 0U; f < 5U; ++f) {
            #pragma nounroll
            for (uint32_t iy = 0U; iy < 2U; ++iy) {
                #pragma nounroll
                for (uint32_t hz = 0U; hz < 2U; ++hz) {
                    const uint32_t mc = (f << 2) + (iy << 1) + hz;
                    const uint32_t iz = (f << 1) + hz;
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(mA2C + mc * 32U),
                         reinterpret_cast<__ubuf__ uint16_t *>(mA2Y + iy * 32U),
                         reinterpret_cast<__ubuf__ uint16_t *>(mA2Z + iz * 32U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                }
            }
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

        uint32_t runS = 0U;
        const uint32_t qW = (myQ_al + 63U) >> 6;
        #pragma nounroll
        for (uint32_t mc = 0U; mc < NMICRO; ++mc) {
            uint32_t cnt = 0U;
            __ubuf__ const uint64_t *mp = mA2C + mc * 32U;
            for (uint32_t w = 0U; w < qW; ++w) cnt += static_cast<uint32_t>(__builtin_popcountll(mp[w]));
            mStart[mc] = runS;
            mCntQ[mc]  = cnt;
            runS += (cnt + 7U) & ~7U;
        }
        set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(myQ_al));
        #pragma nounroll
        for (uint32_t mc = 0U; mc < NMICRO; ++mc) {
            if (mCntQ[mc] == 0U) continue;
            const uint32_t st = mStart[mc];
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(qX + st), reinterpret_cast<__ubuf__ uint32_t *>(qTmp0), reinterpret_cast<__ubuf__ uint32_t *>(mA2C + mc * 32U), 1U, 1U, 0U, 8U, 0U);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(qY + st), reinterpret_cast<__ubuf__ uint32_t *>(qTmp1), reinterpret_cast<__ubuf__ uint32_t *>(mA2C + mc * 32U), 1U, 1U, 0U, 8U, 0U);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(qZ + st), reinterpret_cast<__ubuf__ uint32_t *>(qTmp2), reinterpret_cast<__ubuf__ uint32_t *>(mA2C + mc * 32U), 1U, 1U, 0U, 8U, 0U);
            vreducev2(qIdx + st,                                      qTmpJ,                                        reinterpret_cast<__ubuf__ uint32_t *>(mA2C + mc * 32U), 1U, 1U, 0U, 8U, 0U);
        }
        set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
        pipe_barrier(PIPE_ALL);
        if (kStride == 32U) {
            uint32_t tightS = 0U;
            for (uint32_t mc = 0U; mc < NMICRO; ++mc) {
                const uint32_t cnt = mCntQ[mc];
                const uint32_t src = mStart[mc];
                mStart[mc] = tightS;
                if (cnt > 0U && tightS != src) {
                    for (uint32_t i = 0U; i < cnt; ++i) {
                        qX[tightS + i]   = qX[src + i];
                        qY[tightS + i]   = qY[src + i];
                        qZ[tightS + i]   = qZ[src + i];
                        qIdx[tightS + i] = qIdx[src + i];
                    }
                }
                tightS += cnt;
            }
            runS = tightS;
            set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }

        // =====================================================================
        // STAGE B1 (TRUE 1-WAVE, XCHUNK=2560 -> ONLY 24 CHUNKS!!):
        // =====================================================================
        uint32_t wCnt = 0U;
        bool w1Overflow = false;
        uint16_t wPadPos[32], wPadLen[32];
        uint32_t nWPad = 0U;
        {
            uint32_t curS = 0U;
            bool slotBusy[2] = { false, false };
            const uint32_t c0X = MinU32(XCHUNK, N);
            LoadRaw3DK16<DT_X>(rawBuf[0], xGm, 0U, c0X);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            #pragma nounroll
            for (uint32_t off = 0U; off < N; off += XCHUNK) {
                const uint32_t cN = MinU32(XCHUNK, N - off);
                const uint32_t nxtOff = off + XCHUNK;
                const uint32_t nxtS = curS ^ 1U;
                bool prefetched = false;
                if (nxtOff < N) {
                    const uint32_t nN = MinU32(XCHUNK, N - nxtOff);
                    if (slotBusy[nxtS]) { wait_flag(PIPE_V, PIPE_MTE2, nxtS ? EVENT_ID3 : EVENT_ID2); slotBusy[nxtS] = false; }
                    LoadRaw3DK16<DT_X>(rawBuf[nxtS], xGm, nxtOff, nN);
                    set_flag(PIPE_MTE2, PIPE_V, nxtS ? EVENT_ID1 : EVENT_ID0);
                    prefetched = true;
                }

                const uint8_t rep = static_cast<uint8_t>((cN + 63U) >> 6);
                wait_flag(PIPE_MTE2, PIPE_V, curS ? EVENT_ID1 : EVENT_ID0);
                DeinterleaveXY3DK16<DT_X>(s0A, s1A, rawBuf[curS], maskX, maskY, cN);
                pipe_barrier(PIPE_V);

                vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mB0), s0A, xLoW1, rep, 1U, 1U, 1U, 8U);
                vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(mB1), s0A, xHiW1, rep, 1U, 1U, 1U, 8U);
                vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(mB2), s1A, yLoW1, rep, 1U, 1U, 1U, 8U);
                vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(mB3), s1A, yHiW1, rep, 1U, 1U, 1U, 8U);
                pipe_barrier(PIPE_V);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB1), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mB2), reinterpret_cast<__ubuf__ uint16_t *>(mB2), reinterpret_cast<__ubuf__ uint16_t *>(mB3), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
                pipe_barrier(PIPE_V);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB2), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
                pipe_barrier(PIPE_V);

                set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(cN));
                vreducev2(tmpOff, seqOff4, reinterpret_cast<__ubuf__ uint32_t *>(mB0), 1U, 1U, 0U, 8U, 0U);
                set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                const uint32_t hitN = static_cast<uint32_t>(get_rsvd_cnt());

                if (hitN > 0U) {
                    const uint32_t padH = (hitN + 7U) & ~7U;
                    if (wCnt + padH > WAVE1_CAP || nWPad >= 32U) {
                        w1Overflow = true;
                        set_flag(PIPE_V, PIPE_MTE2, curS ? EVENT_ID3 : EVENT_ID2); slotBusy[curS] = true;
                        if (prefetched) { wait_flag(PIPE_MTE2, PIPE_V, nxtS ? EVENT_ID1 : EVENT_ID0); }
                        break;
                    }
                    const uint8_t hRep = static_cast<uint8_t>((hitN + 63U) >> 6);
                    if constexpr (sizeof(DT_X) == 4U) {
                        const uint32_t rawZBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(rawBuf[curS])) + 8U;
                        vadd(reinterpret_cast<__ubuf__ int32_t *>(tmpOff12),
                             reinterpret_cast<__ubuf__ int32_t *>(tmpOff),
                             reinterpret_cast<__ubuf__ int32_t *>(tmpOff), hRep, 1U, 1U, 1U, 8U, 8U, 8U);
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX0 + wCnt), tmpOff, s0ABaseU, 8U, hRep);
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX1 + wCnt), tmpOff, s1ABaseU, 8U, hRep);
                        vshr(cXJ + wCnt, tmpOff, 2U, hRep, 1U, 1U, 8U, 8U, false);
                        pipe_barrier(PIPE_V);
                        vadd(reinterpret_cast<__ubuf__ int32_t *>(tmpOff12),
                             reinterpret_cast<__ubuf__ int32_t *>(tmpOff12),
                             reinterpret_cast<__ubuf__ int32_t *>(tmpOff), hRep, 1U, 1U, 1U, 8U, 8U, 8U);
                        vadds(reinterpret_cast<__ubuf__ int32_t *>(cXJ + wCnt),
                              reinterpret_cast<__ubuf__ int32_t *>(cXJ + wCnt),
                              static_cast<int32_t>(off + 1U), hRep, 1U, 1U, 8U, 8U);
                        pipe_barrier(PIPE_V);
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX2 + wCnt), tmpOff12, rawZBaseU, 8U, hRep);
                    } else {
                        __ubuf__ half *rawH = reinterpret_cast<__ubuf__ half *>(rawBuf[curS]);
                        __ubuf__ half *h2   = rawH + 12800U;
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX0 + wCnt), tmpOff, s0ABaseU, 8U, hRep);
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX1 + wCnt), tmpOff, s1ABaseU, 8U, hRep);
                        vshr(cXJ + wCnt, tmpOff, 2U, hRep, 1U, 1U, 8U, 8U, false);
                        set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(cN * 3U));
                        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h2), reinterpret_cast<__ubuf__ uint16_t *>(rawH), reinterpret_cast<__ubuf__ uint16_t *>(maskZ), 1U, 1U, 0U, 8U, 0U);
                        set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                        pipe_barrier(PIPE_V);
                        vconv_f162f32(s2A, h2, rep, 1U, 1U, 8U, 4U);
                        vadds(reinterpret_cast<__ubuf__ int32_t *>(cXJ + wCnt),
                              reinterpret_cast<__ubuf__ int32_t *>(cXJ + wCnt),
                              static_cast<int32_t>(off + 1U), hRep, 1U, 1U, 8U, 8U);
                        pipe_barrier(PIPE_V);
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX2 + wCnt), tmpOff, s2ABaseU, 8U, hRep);
                    }
                    set_flag(PIPE_V, PIPE_MTE2, curS ? EVENT_ID3 : EVENT_ID2); slotBusy[curS] = true;
                    if (padH > hitN) {
                        wPadPos[nWPad] = static_cast<uint16_t>(wCnt + hitN);
                        wPadLen[nWPad] = static_cast<uint16_t>(padH - hitN);
                        nWPad++;
                    }
                    wCnt += padH;
                } else {
                    set_flag(PIPE_V, PIPE_MTE2, curS ? EVENT_ID3 : EVENT_ID2); slotBusy[curS] = true;
                }
                curS = nxtS;
            }
            if (slotBusy[0]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            if (slotBusy[1]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            // Zero resJ now that tmpOff12 is finished!
            vector_dup(reinterpret_cast<__ubuf__ int32_t *>(resJ), 0, 64U, 1U, 1U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }

        if (!w1Overflow && nWPad > 0U) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            #pragma nounroll
            for (uint32_t p = 0U; p < nWPad; ++p) {
                const uint32_t ps = wPadPos[p], pl = wPadLen[p];
                for (uint32_t k = 0U; k < pl; ++k) cX1[ps + k] = 1.0e30f;
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }

        // =====================================================================
        // STAGE B2: 2-Level Hierarchical 5 Z-fifths -> 2x2 = 20 Micro-Cells!
        // =====================================================================
        __ubuf__ float    *d2Buf   = reinterpret_cast<__ubuf__ float    *>(ub + 0U);
        __ubuf__ float    *tmpA    = reinterpret_cast<__ubuf__ float    *>(ub + 16640U);
        __ubuf__ float    *tmpB    = reinterpret_cast<__ubuf__ float    *>(ub + 33152U);
        __ubuf__ uint64_t *hitMask = reinterpret_cast<__ubuf__ uint64_t *>(ub + 49664U);
        __ubuf__ uint64_t *hitTmp  = reinterpret_cast<__ubuf__ uint64_t *>(ub + 50688U);
        __ubuf__ uint64_t *sZF     = reinterpret_cast<__ubuf__ uint64_t *>(ub + 51200U);
        __ubuf__ uint64_t *sZFT    = reinterpret_cast<__ubuf__ uint64_t *>(ub + 53760U);
        __ubuf__ float    *zqX0    = reinterpret_cast<__ubuf__ float    *>(ub + 53760U);
        __ubuf__ float    *zqX1    = reinterpret_cast<__ubuf__ float    *>(ub + 69632U);
        __ubuf__ float    *zqX2    = reinterpret_cast<__ubuf__ float    *>(ub + 75776U);
        __ubuf__ uint32_t *zqXJ    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 81920U);
        __ubuf__ uint64_t *l2YM    = reinterpret_cast<__ubuf__ uint64_t *>(ub + 88064U);
        __ubuf__ uint64_t *l2ZM    = reinterpret_cast<__ubuf__ uint64_t *>(ub + 88576U);
        __ubuf__ uint64_t *l2CellM = reinterpret_cast<__ubuf__ uint64_t *>(ub + 89088U);
        __ubuf__ float    *zX0     = reinterpret_cast<__ubuf__ float    *>(ub + 90112U);
        __ubuf__ float    *zX1     = reinterpret_cast<__ubuf__ float    *>(ub + 96256U);
        __ubuf__ float    *zX2     = reinterpret_cast<__ubuf__ float    *>(ub + 100352U);
        __ubuf__ uint32_t *zXJ     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 104448U);

        uint32_t coldMcMask = w1Overflow ? ((1U << NMICRO) - 1U) : 0U;
        if (!w1Overflow && wCnt > 0U) {
            const uint8_t wRep = static_cast<uint8_t>((wCnt + 63U) >> 6);
            vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(sZFT + 8U * 64U), cX1, yHiW1,        wRep, 1U, 1U, 1U, 8U);
            vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(sZFT + 0U * 64U), cX2, zSp[1] + rPad, wRep, 1U, 1U, 1U, 8U);
            vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(sZFT + 1U * 64U), cX2, zSp[1] - rPad, wRep, 1U, 1U, 1U, 8U);
            vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(sZFT + 2U * 64U), cX2, zSp[3] + rPad, wRep, 1U, 1U, 1U, 8U);
            vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(sZFT + 3U * 64U), cX2, zSp[3] - rPad, wRep, 1U, 1U, 1U, 8U);
            vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(sZFT + 4U * 64U), cX2, zSp[5] + rPad, wRep, 1U, 1U, 1U, 8U);
            vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(sZFT + 5U * 64U), cX2, zSp[5] - rPad, wRep, 1U, 1U, 1U, 8U);
            vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(sZFT + 6U * 64U), cX2, zSp[7] + rPad, wRep, 1U, 1U, 1U, 8U);
            vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(sZFT + 7U * 64U), cX2, zSp[7] - rPad, wRep, 1U, 1U, 1U, 8U);
            pipe_barrier(PIPE_V);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(sZF + 0U * 64U), reinterpret_cast<__ubuf__ uint16_t *>(sZFT + 0U * 64U), reinterpret_cast<__ubuf__ uint16_t *>(sZFT + 8U * 64U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(sZF + 1U * 64U), reinterpret_cast<__ubuf__ uint16_t *>(sZFT + 1U * 64U), reinterpret_cast<__ubuf__ uint16_t *>(sZFT + 2U * 64U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(sZF + 2U * 64U), reinterpret_cast<__ubuf__ uint16_t *>(sZFT + 3U * 64U), reinterpret_cast<__ubuf__ uint16_t *>(sZFT + 4U * 64U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(sZF + 3U * 64U), reinterpret_cast<__ubuf__ uint16_t *>(sZFT + 5U * 64U), reinterpret_cast<__ubuf__ uint16_t *>(sZFT + 6U * 64U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(sZF + 4U * 64U), reinterpret_cast<__ubuf__ uint16_t *>(sZFT + 7U * 64U), reinterpret_cast<__ubuf__ uint16_t *>(sZFT + 8U * 64U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(sZF + 1U * 64U), reinterpret_cast<__ubuf__ uint16_t *>(sZF + 1U * 64U), reinterpret_cast<__ubuf__ uint16_t *>(sZFT + 8U * 64U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(sZF + 2U * 64U), reinterpret_cast<__ubuf__ uint16_t *>(sZF + 2U * 64U), reinterpret_cast<__ubuf__ uint16_t *>(sZFT + 8U * 64U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(sZF + 3U * 64U), reinterpret_cast<__ubuf__ uint16_t *>(sZF + 3U * 64U), reinterpret_cast<__ubuf__ uint16_t *>(sZFT + 8U * 64U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);

            #pragma nounroll
            for (uint32_t f = 0U; f < 5U; ++f) {
                const uint32_t mcBase = f << 2;
                if ((mCntQ[mcBase] | mCntQ[mcBase + 1U] | mCntQ[mcBase + 2U] | mCntQ[mcBase + 3U]) == 0U) continue;
                set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(wCnt));
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zqX0), reinterpret_cast<__ubuf__ uint32_t *>(cX0), reinterpret_cast<__ubuf__ uint32_t *>(sZF + f * 64U), 1U, 1U, 0U, 8U, 0U);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                const uint32_t zqCnt = static_cast<uint32_t>(get_rsvd_cnt());
                if (zqCnt == 0U) { set_mask_norm(); set_vector_mask(~0ULL, ~0ULL); continue; }
                if (zqCnt > ZQ_CAP) {
                    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                    coldMcMask |= (0xFU << mcBase);
                    continue;
                }
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zqX1), reinterpret_cast<__ubuf__ uint32_t *>(cX1), reinterpret_cast<__ubuf__ uint32_t *>(sZF + f * 64U), 1U, 1U, 0U, 8U, 0U);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zqX2), reinterpret_cast<__ubuf__ uint32_t *>(cX2), reinterpret_cast<__ubuf__ uint32_t *>(sZF + f * 64U), 1U, 1U, 0U, 8U, 0U);
                vreducev2(zqXJ,                                        cXJ,                                        reinterpret_cast<__ubuf__ uint32_t *>(sZF + f * 64U), 1U, 1U, 0U, 8U, 0U);
                set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                pipe_barrier(PIPE_V);

                const uint8_t zqRep = static_cast<uint8_t>((zqCnt + 63U) >> 6);
                const float zMidF = zSp[f << 1];
                vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(l2YM + 0U),  zqX1, yMid + rPad,  zqRep, 1U, 1U, 1U, 8U);
                vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(l2YM + 32U), zqX1, yMid - rPad,  zqRep, 1U, 1U, 1U, 8U);
                vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(l2ZM + 0U),  zqX2, zMidF + rPad, zqRep, 1U, 1U, 1U, 8U);
                vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t *>(l2ZM + 32U), zqX2, zMidF - rPad, zqRep, 1U, 1U, 1U, 8U);
                pipe_barrier(PIPE_V);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(l2CellM + 0U * 32U), reinterpret_cast<__ubuf__ uint16_t *>(l2YM + 0U),  reinterpret_cast<__ubuf__ uint16_t *>(l2ZM + 0U),  1U, 1U, 1U, 1U, 8U, 8U, 8U);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(l2CellM + 1U * 32U), reinterpret_cast<__ubuf__ uint16_t *>(l2YM + 0U),  reinterpret_cast<__ubuf__ uint16_t *>(l2ZM + 32U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(l2CellM + 2U * 32U), reinterpret_cast<__ubuf__ uint16_t *>(l2YM + 32U), reinterpret_cast<__ubuf__ uint16_t *>(l2ZM + 0U),  1U, 1U, 1U, 1U, 8U, 8U, 8U);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(l2CellM + 3U * 32U), reinterpret_cast<__ubuf__ uint16_t *>(l2YM + 32U), reinterpret_cast<__ubuf__ uint16_t *>(l2ZM + 32U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                pipe_barrier(PIPE_V);

                #pragma nounroll
                for (uint32_t sub = 0U; sub < 4U; ++sub) {
                    const uint32_t mc   = mcBase + sub;
                    const uint32_t aCnt = mCntQ[mc];
                    if (aCnt == 0U) continue;
                    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(zqCnt));
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zX0), reinterpret_cast<__ubuf__ uint32_t *>(zqX0), reinterpret_cast<__ubuf__ uint32_t *>(l2CellM + sub * 32U), 1U, 1U, 0U, 8U, 0U);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    const uint32_t mCnt = static_cast<uint32_t>(get_rsvd_cnt());
                    if (mCnt == 0U) { set_mask_norm(); set_vector_mask(~0ULL, ~0ULL); continue; }
                    if (mCnt <= Z_CAP) {
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zX1), reinterpret_cast<__ubuf__ uint32_t *>(zqX1), reinterpret_cast<__ubuf__ uint32_t *>(l2CellM + sub * 32U), 1U, 1U, 0U, 8U, 0U);
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zX2), reinterpret_cast<__ubuf__ uint32_t *>(zqX2), reinterpret_cast<__ubuf__ uint32_t *>(l2CellM + sub * 32U), 1U, 1U, 0U, 8U, 0U);
                        vreducev2(zXJ,                                        zqXJ,                                        reinterpret_cast<__ubuf__ uint32_t *>(l2CellM + sub * 32U), 1U, 1U, 0U, 8U, 0U);
                        set_mask_norm(); set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
                        if (mCnt <= 512U) {
                            RunWave1Slice512K16(mStart[mc], aCnt, mCnt, kStride, r2Val, qX, qY, qZ, zX0, zX1, zX2, zXJ, d2Buf, tmpA, tmpB, hitMask, resJ);
                        } else {
                            RunWave1Slice1024K16(mStart[mc], aCnt, mCnt, kStride, r2Val, qX, qY, qZ, zX0, zX1, zX2, zXJ, d2Buf, tmpA, tmpB, hitMask, hitTmp, resJ);
                        }
                    } else {
                        set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                        coldMcMask |= (1U << mc);
                    }
                }
            }
        }

        if (ignoreSame != 0U && !w1Overflow && wCnt > 0U) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            #pragma nounroll
            for (uint32_t mc = 0U; mc < NMICRO; ++mc) {
                if ((coldMcMask & (1U << mc)) != 0U) continue;
                const uint32_t ms = mStart[mc], ac = mCntQ[mc];
                for (uint32_t qi = 0U; qi < ac; ++qi) {
                    const uint32_t ql = ms + qi;
                    const uint32_t qSelf = qIdx[ql] + 1U;
                    const uint32_t rb = ql * kStride;
                    bool hasSelf = false;
                    for (uint32_t h = 0U; h < maxNb; ++h) {
                        const uint32_t v = resJ[rb + h];
                        if (v == 0U) break;
                        if (v == qSelf) { hasSelf = true; break; }
                    }
                    if (hasSelf) {
                        const float qx = qX[ql], qy = qY[ql], qz = qZ[ql];
                        uint32_t fill = 0U;
                        for (uint32_t j = 0U; j < wCnt && fill < maxNb; ++j) {
                            const uint32_t jp = cXJ[j];
                            if (jp == qSelf) continue;
                            const float dx = cX0[j] - qx;
                            const float dy = cX1[j] - qy;
                            const float dz = cX2[j] - qz;
                            if (dx * dx + dy * dy + dz * dz <= r2Val) {
                                resJ[rb + fill++] = jp;
                            }
                        }
                        for (uint32_t h = fill; h < maxNb; ++h) resJ[rb + h] = 0U;
                    }
                }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }

        if (coldMcMask != 0U) {
            pipe_barrier(PIPE_ALL);
            __ubuf__ float *coldRaw = reinterpret_cast<__ubuf__ float *>(ub + 0U);
            uint16_t cAct[MAX_CELL_Q_CAP];
            uint8_t  cFill[MAX_CELL_Q_CAP];
            uint32_t nSurv = 0U;
            #pragma nounroll
            for (uint32_t mc = 0U; mc < NMICRO; ++mc) {
                if ((coldMcMask & (1U << mc)) == 0U) continue;
                const uint32_t ms = mStart[mc], ac = mCntQ[mc];
                #pragma nounroll
                for (uint32_t k = 0U; k < ac; ++k) {
                    const uint32_t ql = ms + k, rb = ql * kStride;
                    #pragma nounroll
                    for (uint32_t h = 0U; h < maxNb; ++h) resJ[rb + h] = 0U;
                    cAct[nSurv] = static_cast<uint16_t>(ql);
                    cFill[nSurv] = 0U;
                    nSurv++;
                }
            }
            #pragma nounroll
            for (uint32_t off = 0U; off < N && nSurv > 0U; off += 1024U) {
                const uint32_t cN = MinU32(1024U, N - off);
                LoadRaw3DK16<DT_X>(coldRaw, xGm, off, cN);
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                uint32_t newSurv = 0U;
                #pragma nounroll
                for (uint32_t s = 0U; s < nSurv; ++s) {
                    const uint32_t ql = cAct[s], rb = ql * kStride;
                    uint32_t fill = cFill[s];
                    const float qx = qX[ql], qy = qY[ql], qz = qZ[ql];
                    for (uint32_t j = 0U; j < cN && fill < maxNb; ++j) {
                        float cx0v, cx1v, cx2v;
                        if constexpr (sizeof(DT_X) == 4U) {
                            cx0v = coldRaw[j * 3U + 0U];
                            cx1v = coldRaw[j * 3U + 1U];
                            cx2v = coldRaw[j * 3U + 2U];
                        } else {
                            __ubuf__ half *coldRawH = reinterpret_cast<__ubuf__ half *>(coldRaw);
                            cx0v = static_cast<float>(coldRawH[j * 3U + 0U]);
                            cx1v = static_cast<float>(coldRawH[j * 3U + 1U]);
                            cx2v = static_cast<float>(coldRawH[j * 3U + 2U]);
                        }
                        const float dx = cx0v - qx;
                        const float dy = cx1v - qy;
                        const float dz = cx2v - qz;
                        if (dx * dx + dy * dy + dz * dz <= r2Val) {
                            if (ignoreSame != 0U && (off + j) == qIdx[ql]) continue;
                            resJ[rb + fill] = off + j + 1U;
                            fill++;
                        }
                    }
                    if (fill < maxNb) { cAct[newSurv] = static_cast<uint16_t>(ql); cFill[newSurv] = static_cast<uint8_t>(fill); newSurv++; }
                }
                nSurv = newSurv;
            }
        }

        // STAGE C: Bulk 64-Slot Double-Buffered K=16 Flush
        pipe_barrier(PIPE_ALL);
        __ubuf__ int32_t *qOrigC = reinterpret_cast<__ubuf__ int32_t *>(ub + 0U);
        __ubuf__ int32_t *lo0C   = reinterpret_cast<__ubuf__ int32_t *>(ub + 4096U);
        __ubuf__ int32_t *lo1C   = reinterpret_cast<__ubuf__ int32_t *>(ub + 8192U);
        __ubuf__ int32_t *hiC    = reinterpret_cast<__ubuf__ int32_t *>(ub + 12288U);
        __ubuf__ int32_t *brcC   = reinterpret_cast<__ubuf__ int32_t *>(ub + 16384U);
        __ubuf__ int64_t *stg0[2] = {
            reinterpret_cast<__ubuf__ int64_t *>(ub + 20480U),
            reinterpret_cast<__ubuf__ int64_t *>(ub + 36864U)
        };
        __ubuf__ int64_t *stg1[2] = {
            reinterpret_cast<__ubuf__ int64_t *>(ub + 28672U),
            reinterpret_cast<__ubuf__ int64_t *>(ub + 45056U)
        };

        const uint32_t qStepC = (kStride == 16U) ? 64U : 32U;
        const uint32_t outBytesQ = maxNb * 8U;
        uint32_t curC = 0U, mcCur = 0U;
        bool cBusy[2] = { false, false };
        #pragma nounroll
        for (uint32_t qb = 0U; qb < runS; qb += qStepC) {
            const uint32_t qn     = MinU32(qStepC, runS - qb);
            const uint32_t nSlots = qn * kStride;
            const uint8_t  repAll = static_cast<uint8_t>((nSlots + 63U) >> 6);
            const uint8_t  repS64 = static_cast<uint8_t>((nSlots + 31U) >> 5);
            const uint8_t  bRep   = static_cast<uint8_t>((qn + 7U) >> 3);

            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcC), const_cast<__ubuf__ uint32_t *>(qIdx + qb), 1U, 8U, bRep);
            vadds(lo1C, reinterpret_cast<__ubuf__ int32_t *>(resJ + qb * kStride), -1, repAll, 1U, 1U, 8U, 8U);
            pipe_barrier(PIPE_V);
            if (kStride == 16U) {
                copy_ubuf_to_ubuf(qOrigC,      brcC, 0, static_cast<uint16_t>(qn), 1U, 0U, 1U);
                copy_ubuf_to_ubuf(qOrigC + 8U, brcC, 0, static_cast<uint16_t>(qn), 1U, 0U, 1U);
            } else {
                copy_ubuf_to_ubuf(qOrigC + 0U,  brcC, 0, static_cast<uint16_t>(qn), 1U, 0U, 3U);
                copy_ubuf_to_ubuf(qOrigC + 8U,  brcC, 0, static_cast<uint16_t>(qn), 1U, 0U, 3U);
                copy_ubuf_to_ubuf(qOrigC + 16U, brcC, 0, static_cast<uint16_t>(qn), 1U, 0U, 3U);
                copy_ubuf_to_ubuf(qOrigC + 24U, brcC, 0, static_cast<uint16_t>(qn), 1U, 0U, 3U);
            }
            vmins(hiC, lo1C, 0, repAll, 1U, 1U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vor(reinterpret_cast<__ubuf__ int16_t *>(lo0C),
                reinterpret_cast<__ubuf__ int16_t *>(qOrigC),
                reinterpret_cast<__ubuf__ int16_t *>(hiC), repAll, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);

            if (cBusy[curC]) { wait_flag(PIPE_MTE3, PIPE_V, curC ? EVENT_ID5 : EVENT_ID4); cBusy[curC] = false; }
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vconv_s322s64(stg0[curC], lo0C, repS64, 1U, 1U, 8U, 4U);
            vconv_s322s64(stg1[curC], lo1C, repS64, 1U, 1U, 8U, 4U);
            set_vector_mask(~0ULL, ~0ULL);
            set_flag(PIPE_V, PIPE_MTE3, curC ? EVENT_ID5 : EVENT_ID4);
            wait_flag(PIPE_V, PIPE_MTE3, curC ? EVENT_ID5 : EVENT_ID4);

            const uint32_t qbEnd = qb + qn;
            #pragma nounroll
            while (mcCur < NMICRO && mStart[mcCur] < qbEnd) {
                const uint32_t ms = mStart[mcCur], me = ms + mCntQ[mcCur];
                const uint32_t s0 = (ms > qb) ? ms : qb;
                const uint32_t s1 = (me < qbEnd) ? me : qbEnd;
                #pragma nounroll
                for (uint32_t p = s0; p < s1; ++p) {
                    const uint32_t g = p - qb;
                    const uint64_t qOff = static_cast<uint64_t>(qIdx[p]) * static_cast<uint64_t>(maxNb);
                    copy_ubuf_to_gm_align_b8(outRow0 + qOff, stg0[curC] + g * kStride, 0, 1, outBytesQ, 0, 0, 0, 0);
                    copy_ubuf_to_gm_align_b8(outRow1 + qOff, stg1[curC] + g * kStride, 0, 1, outBytesQ, 0, 0, 0, 0);
                }
                if (me <= qbEnd) mcCur++;
                else break;
            }
            set_flag(PIPE_MTE3, PIPE_V, curC ? EVENT_ID5 : EVENT_ID4);
            cBusy[curC] = true;
            curC ^= 1U;
        }
        if (cBusy[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        if (cBusy[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        pipe_barrier(PIPE_ALL);

        if (seenInCell <= skipQ + MAX_CELL_Q) break;
    }
}
