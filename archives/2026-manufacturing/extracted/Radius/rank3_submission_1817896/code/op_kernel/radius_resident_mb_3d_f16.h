// Multi-Batch Zero-Workspace 5x4x2 Spatial-Grid UB-Resident 3D Kernel (FP16, B in [2..16], N<=4096, M<=4096, K in {4, 8})
#ifndef RADIUS_RESIDENT_MB_3D_F16_H
#define RADIUS_RESIDENT_MB_3D_F16_H

#include "kernel_operator.h"

using namespace AscendC;

template <typename DT_X>
__aicore__ static inline void LoadRawMB(
    __ubuf__ uint8_t *rawDst, const __gm__ DT_X *gmSrc, uint32_t elemOff, uint32_t cnt, uint32_t D)
{
    if constexpr (sizeof(DT_X) == 2U) {
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ half *>(rawDst),
                                 const_cast<__gm__ half *>(gmSrc + static_cast<uint64_t>(elemOff) * static_cast<uint64_t>(D)),
                                 0, 1, cnt * D * 2U, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ float *>(rawDst),
                                 const_cast<__gm__ float *>(gmSrc + static_cast<uint64_t>(elemOff) * static_cast<uint64_t>(D)),
                                 0, 1, cnt * D * 4U, 0, 0, 0, 0);
    }
}

template <typename DT_X>
__aicore__ static inline void DeinterleaveMB(
    __ubuf__ float *s0, __ubuf__ float *s1, __ubuf__ float *s2,
    __ubuf__ uint8_t *rawB, __ubuf__ half *h0, __ubuf__ half *h1, __ubuf__ half *h2,
    __ubuf__ uint32_t *gatherOff, uint32_t rawBaseU, uint32_t cnt, uint32_t D)
{
    const uint8_t repF = static_cast<uint8_t>((cnt + 63U) >> 6);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    if constexpr (sizeof(DT_X) == 2U) {
        if (D == 3U) {
            if (cnt <= 64U) {
                set_vector_mask(0ULL, (cnt == 64U) ? ~0ULL : ((1ULL << cnt) - 1ULL));
            }
            const uint8_t rep16 = static_cast<uint8_t>((cnt + 127U) >> 7);
            vgather(reinterpret_cast<__ubuf__ uint16_t *>(h0), gatherOff, rawBaseU + 0U, 8U, rep16);
            vgather(reinterpret_cast<__ubuf__ uint16_t *>(h1), gatherOff, rawBaseU + 2U, 8U, rep16);
            vgather(reinterpret_cast<__ubuf__ uint16_t *>(h2), gatherOff, rawBaseU + 4U, 8U, rep16);
            pipe_barrier(PIPE_V);
            vconv_f162f32(s0, h0, repF, 1U, 1U, 8U, 4U);
            vconv_f162f32(s1, h1, repF, 1U, 1U, 8U, 4U);
            vconv_f162f32(s2, h2, repF, 1U, 1U, 8U, 4U);
            set_vector_mask(~0ULL, ~0ULL);
        } else {
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h0), reinterpret_cast<__ubuf__ uint16_t *>(rawB), reinterpret_cast<__ubuf__ uint16_t *>(rawB), repF, 1U, 1U, 8U, 8U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h1), reinterpret_cast<__ubuf__ uint16_t *>(rawB), reinterpret_cast<__ubuf__ uint16_t *>(rawB), repF, 1U, 2U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vconv_f162f32(s0, h0, repF, 1U, 1U, 8U, 4U);
            vconv_f162f32(s1, h1, repF, 1U, 1U, 8U, 4U);
        }
    } else {
        if (D == 3U) {
            if (cnt <= 64U) {
                set_vector_mask(0ULL, (cnt == 64U) ? ~0ULL : ((1ULL << cnt) - 1ULL));
            }
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(s0), gatherOff, rawBaseU + 0U, 8U, repF);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(s1), gatherOff, rawBaseU + 4U, 8U, repF);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(s2), gatherOff, rawBaseU + 8U, 8U, repF);
            set_vector_mask(~0ULL, ~0ULL);
        } else {
            const uint8_t rep2 = static_cast<uint8_t>((cnt * 2U + 63U) >> 6);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(s0), reinterpret_cast<__ubuf__ uint32_t *>(rawB), reinterpret_cast<__ubuf__ uint32_t *>(rawB), rep2, 1U, 1U, 8U, 8U);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(s1), reinterpret_cast<__ubuf__ uint32_t *>(rawB), reinterpret_cast<__ubuf__ uint32_t *>(rawB), rep2, 1U, 2U, 8U, 8U);
        }
    }
    pipe_barrier(PIPE_V);
}

template <typename DT_X>
__aicore__ inline void RunResidentMB3DF16(
    const __gm__ DT_X *xGm,
    const __gm__ DT_X *yGm,
    const __gm__ int64_t *ptrX,
    const __gm__ int64_t *ptrY,
    __gm__ int64_t *outRow0,
    __gm__ int64_t *outRow1,
    uint32_t N,
    uint32_t M,
    uint32_t D,
    uint32_t B,
    uint32_t maxNb,
    uint32_t ignoreSame,
    uint32_t bid,
    float rVal,
    float r2Val)
{
    if (bid >= 40U || B == 0U || M == 0U || maxNb == 0U) return;

    constexpr uint32_t XCHUNK  = 2048U;
    constexpr uint32_t REP_X   = 32U;
    constexpr uint32_t Q_CAP   = 64U;
    constexpr uint32_t C_CAP   = 512U;
    constexpr uint32_t Q_TILE  = 16U;

    const uint32_t bx    = (D == 3U) ? (bid >> 3) : (bid >> 2);
    const uint32_t by    = (D == 3U) ? ((bid & 7U) >> 1) : (bid & 3U);
    const uint32_t bz    = (D == 3U) ? (bid & 1U) : 0U;
    const uint32_t qCapEff  = (maxNb <= 8U) ? 64U : ((maxNb <= 16U) ? 32U : 16U);
    const uint32_t qTileEff = (maxNb <= 8U) ? 16U : ((maxNb <= 16U) ? 16U : 8U);

    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);

    // Clean, non-overlapping UB layout (ends at 170240 B < 196352 B, all 256B-aligned)
    __ubuf__ half     *rawH      = reinterpret_cast<__ubuf__ half     *>(ub + 0U);       // 12288 B (2048*3 half)
    __ubuf__ half     *h0        = reinterpret_cast<__ubuf__ half     *>(ub + 12288U);   // 4096 B
    __ubuf__ half     *h1        = reinterpret_cast<__ubuf__ half     *>(ub + 16384U);   // 4096 B
    __ubuf__ half     *h2        = reinterpret_cast<__ubuf__ half     *>(ub + 20480U);   // 4096 B
    __ubuf__ float    *s0        = reinterpret_cast<__ubuf__ float    *>(ub + 24576U);   // 8192 B (2048 f32)
    __ubuf__ float    *s1        = reinterpret_cast<__ubuf__ float    *>(ub + 32768U);   // 8192 B
    __ubuf__ float    *s2        = reinterpret_cast<__ubuf__ float    *>(ub + 40960U);   // 8192 B
    __ubuf__ uint32_t *seqOff4   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 49152U);   // 8192 B (5x4x2 path)
    __ubuf__ uint32_t *tmpOff    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 57344U);   // 8192 B
    __ubuf__ uint32_t *gatherOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 65536U);   // 8192 B
    __ubuf__ int64_t  *ptrXUb    = reinterpret_cast<__ubuf__ int64_t  *>(ub + 170240U);  // 4128 B (516 i64)
    __ubuf__ int64_t  *ptrYUb    = reinterpret_cast<__ubuf__ int64_t  *>(ub + 174368U);  // 4128 B (ends 178496)
    __ubuf__ uint8_t  *mB0       = ub + 74240U;                                          // 256 B (2048 bits)
    __ubuf__ uint8_t  *mB1       = ub + 74496U;                                          // 256 B
    __ubuf__ uint8_t  *mB2       = ub + 74752U;                                          // 256 B
    __ubuf__ uint8_t  *mB3       = ub + 75008U;                                          // 256 B
    __ubuf__ uint8_t  *mB4       = ub + 75264U;                                          // 256 B
    __ubuf__ uint8_t  *mB5       = ub + 75520U;                                          // 256 B
    __ubuf__ float    *redTmp    = reinterpret_cast<__ubuf__ float    *>(ub + 75776U);   // 1024 B
    __ubuf__ float    *qX        = reinterpret_cast<__ubuf__ float    *>(ub + 76800U);   // 256 B (64 f32)
    __ubuf__ float    *qY        = reinterpret_cast<__ubuf__ float    *>(ub + 77056U);   // 256 B
    __ubuf__ float    *qZ        = reinterpret_cast<__ubuf__ float    *>(ub + 77312U);   // 256 B
    __ubuf__ uint32_t *qIdx      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 77568U);   // 256 B
    __ubuf__ float    *qB0       = reinterpret_cast<__ubuf__ float    *>(ub + 77824U);   // 512 B (16*8 f32)
    __ubuf__ float    *qB1       = reinterpret_cast<__ubuf__ float    *>(ub + 78336U);   // 512 B
    __ubuf__ float    *qB2       = reinterpret_cast<__ubuf__ float    *>(ub + 78848U);   // 512 B
    __ubuf__ int32_t  *qIdxB     = reinterpret_cast<__ubuf__ int32_t  *>(ub + 79360U);   // 512 B (16*8 i32)
    __ubuf__ float    *qTileX    = reinterpret_cast<__ubuf__ float    *>(ub + 79872U);   // 256 B
    __ubuf__ float    *qTileY    = reinterpret_cast<__ubuf__ float    *>(ub + 80128U);   // 256 B
    __ubuf__ float    *qTileZ    = reinterpret_cast<__ubuf__ float    *>(ub + 80384U);   // 256 B
    __ubuf__ int32_t  *hiBuf     = reinterpret_cast<__ubuf__ int32_t  *>(ub + 80640U);   // 512 B (16*8 i32)
    __ubuf__ int32_t  *lo0Buf    = reinterpret_cast<__ubuf__ int32_t  *>(ub + 81152U);   // 512 B (16*8 i32)
    __ubuf__ float    *cX0       = reinterpret_cast<__ubuf__ float    *>(ub + 81664U);   // 2048 B (512 f32)
    __ubuf__ float    *cX1       = reinterpret_cast<__ubuf__ float    *>(ub + 83712U);   // 2048 B
    __ubuf__ float    *cX2       = reinterpret_cast<__ubuf__ float    *>(ub + 85760U);   // 2048 B
    __ubuf__ uint32_t *cXJ       = reinterpret_cast<__ubuf__ uint32_t *>(ub + 87808U);   // 2048 B (512 u32)
    __ubuf__ float    *cXJF      = reinterpret_cast<__ubuf__ float    *>(ub + 89856U);   // 2048 B (512 f32)
    __ubuf__ uint8_t  *maskD2    = ub + 91904U;                                          // 1024 B (16*64B)
    __ubuf__ uint8_t  *maskNe    = ub + 92928U;                                          // 1024 B (16*64B)
    __ubuf__ int32_t  *resJ      = reinterpret_cast<__ubuf__ int32_t  *>(ub + 93952U);   // 2048 B (64*8 i32)
    __ubuf__ int64_t  *outBuf0   = reinterpret_cast<__ubuf__ int64_t  *>(ub + 96000U);   // 4096 B (64*8 i64)
    __ubuf__ int64_t  *outBuf1   = reinterpret_cast<__ubuf__ int64_t  *>(ub + 100096U);  // 4096 B (64*8 i64)
    __ubuf__ float    *tmpA0     = reinterpret_cast<__ubuf__ float    *>(ub + 104192U);  // 32768 B (16*512 f32)
    __ubuf__ int32_t  *hitS32    = reinterpret_cast<__ubuf__ int32_t  *>(ub + 104192U);  // 32768 B (overlays tmpA0)
    __ubuf__ float    *d2All     = reinterpret_cast<__ubuf__ float    *>(ub + 136960U);  // 32768 B -> 169728

    const uint32_t rawBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(rawH));
    const uint32_t s0BaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(s0));
    const uint32_t s1BaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(s1));
    const uint32_t s2BaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(s2));

    // Load ptr_x and ptr_y once into UB while vector unit initializes seqOff4, gatherOff, and tmpOff guard.
    const uint32_t ptrBytes = (B + 1U) * 8U;
    copy_gm_to_ubuf_align_b8(ptrXUb, const_cast<__gm__ int64_t *>(ptrX), 0, 1, ptrBytes, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b8(ptrYUb, const_cast<__gm__ int64_t *>(ptrY), 0, 1, ptrBytes, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    FastInitSeqVec(seqOff4, REP_X, 4U, 0U);
    FastInitSeqVec(gatherOff, REP_X, (sizeof(DT_X) == 2U) ? 6U : 12U, 0U);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ int32_t *>(tmpOff), 0, REP_X, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    ptrXUb[0] = 0; ptrXUb[B] = static_cast<int64_t>(N);
    ptrYUb[0] = 0; ptrYUb[B] = static_cast<int64_t>(M);
    __ubuf__ int64_t *pxArr = ptrXUb;
    __ubuf__ int64_t *pyArr = ptrYUb;

    const bool     alignedK = ((maxNb & 3U) == 0U);
    const uint16_t kBlks    = static_cast<uint16_t>(maxNb >> 2);
    const uint64_t kMask    = (maxNb >= 32U) ? 0xFFFFFFFFULL : ((1ULL << maxNb) - 1ULL);
    const float rPad = rVal + 1.0e-5f * (rVal + 1.0f);

    // =========================================================================
    // Batch-Parallel UB-Resident Fast Path (B >= 2, balanced batches, nxB <= 1024)
    // Partitions 40 cores across B batches (cpb = 40 / B cores per batch) so each
    // core processes ONLY 1 batch with contiguous 32B/64B MTE3 output stores!
    // =========================================================================
    uint32_t maxNxB = 0U, maxNyB = 0U;
    for (uint32_t b = 0U; b < B; ++b) {
        int64_t xs = pxArr[b], xe = pxArr[b + 1U];
        int64_t ys = pyArr[b], ye = pyArr[b + 1U];
        if (xs < 0) xs = 0; if (xe > static_cast<int64_t>(N)) xe = static_cast<int64_t>(N);
        if (ys < 0) ys = 0; if (ye > static_cast<int64_t>(M)) ye = static_cast<int64_t>(M);
        const uint32_t nx = (xe > xs) ? static_cast<uint32_t>(xe - xs) : 0U;
        const uint32_t ny = (ye > ys) ? static_cast<uint32_t>(ye - ys) : 0U;
        if (nx > maxNxB) maxNxB = nx;
        if (ny > maxNyB) maxNyB = ny;
    }

    if (B >= 2U && maxNxB <= 2048U && static_cast<uint64_t>(maxNyB) * static_cast<uint64_t>(B) <= static_cast<uint64_t>(M) * 4ULL) {
        const uint32_t cpb      = (B <= 40U) ? (40U / B) : 1U;
        const uint32_t myBStart = (B <= 40U) ? (bid / cpb) : bid;
        const uint32_t myBEnd   = (B <= 40U) ? ((myBStart < B) ? (myBStart + 1U) : myBStart) : B;
        const uint32_t myBStep  = (B <= 40U) ? 1U : 40U;
        const uint32_t lbid     = (B <= 40U) ? (bid - myBStart * cpb) : 0U;

        // Relocate seqOff4 & gatherOff to [149504..165888) so rawX..xJF support up to 2048 pts/batch!
        __ubuf__ uint32_t *bpSeq4   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 149504U);
        __ubuf__ uint32_t *bpGath   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 157696U);
        copy_ubuf_to_ubuf(bpSeq4, seqOff4,   0, 1U, 256U, 0U, 0U);
        copy_ubuf_to_ubuf(bpGath, gatherOff, 0, 1U, 256U, 0U, 0U);
        pipe_barrier(PIPE_V);

        __ubuf__ uint8_t  *rawX    = ub + 0U;
        __ubuf__ half     *hX0     = reinterpret_cast<__ubuf__ half     *>(ub + 12288U);
        __ubuf__ half     *hX1     = reinterpret_cast<__ubuf__ half     *>(ub + 16384U);
        __ubuf__ half     *hX2     = reinterpret_cast<__ubuf__ half     *>(ub + 20480U);
        __ubuf__ float    *x0      = reinterpret_cast<__ubuf__ float    *>(ub + 24576U);
        __ubuf__ float    *x1      = reinterpret_cast<__ubuf__ float    *>(ub + 32768U);
        __ubuf__ float    *x2      = reinterpret_cast<__ubuf__ float    *>(ub + 40960U);
        __ubuf__ uint32_t *xJ      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 49152U);
        __ubuf__ float    *xJF     = reinterpret_cast<__ubuf__ float    *>(ub + 57344U);
        __ubuf__ uint8_t  *rawY    = ub + 65536U;
        __ubuf__ half     *hY0     = reinterpret_cast<__ubuf__ half     *>(ub + 65792U);
        __ubuf__ half     *hY1     = reinterpret_cast<__ubuf__ half     *>(ub + 66048U);
        __ubuf__ half     *hY2     = reinterpret_cast<__ubuf__ half     *>(ub + 66304U);
        __ubuf__ float    *y0      = reinterpret_cast<__ubuf__ float    *>(ub + 66560U);
        __ubuf__ float    *y1      = reinterpret_cast<__ubuf__ float    *>(ub + 66816U);
        __ubuf__ float    *y2      = reinterpret_cast<__ubuf__ float    *>(ub + 67072U);
        __ubuf__ float    *yB0     = reinterpret_cast<__ubuf__ float    *>(ub + 67328U);
        __ubuf__ float    *yB1     = reinterpret_cast<__ubuf__ float    *>(ub + 67840U);
        __ubuf__ float    *yB2     = reinterpret_cast<__ubuf__ float    *>(ub + 68352U);
        __ubuf__ int32_t  *qIdxTmp = reinterpret_cast<__ubuf__ int32_t  *>(ub + 68864U);
        __ubuf__ int32_t  *qIdxBp  = reinterpret_cast<__ubuf__ int32_t  *>(ub + 69120U);
        __ubuf__ int32_t  *hiBp    = reinterpret_cast<__ubuf__ int32_t  *>(ub + 69632U);
        __ubuf__ int32_t  *lo0Bp   = reinterpret_cast<__ubuf__ int32_t  *>(ub + 70144U);
        __ubuf__ uint8_t  *mD2p    = ub + 70656U;
        __ubuf__ uint8_t  *mNep    = ub + 72704U;
        __ubuf__ float    *tA0p    = reinterpret_cast<__ubuf__ float    *>(ub + 74752U);
        __ubuf__ int32_t  *hS32p   = reinterpret_cast<__ubuf__ int32_t  *>(ub + 74752U);
        __ubuf__ float    *d2p     = reinterpret_cast<__ubuf__ float    *>(ub + 107776U);
        __ubuf__ int64_t  *outB0[2] = {
            reinterpret_cast<__ubuf__ int64_t *>(ub + 140800U),
            reinterpret_cast<__ubuf__ int64_t *>(ub + 142848U)
        };
        __ubuf__ int64_t  *outB1[2] = {
            reinterpret_cast<__ubuf__ int64_t *>(ub + 144896U),
            reinterpret_cast<__ubuf__ int64_t *>(ub + 146944U)
        };
        const uint32_t rawYBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(rawY));

        for (uint32_t myB = myBStart; myB < myBEnd; myB += myBStep) {
            int64_t ys64 = pyArr[myB], ye64 = pyArr[myB + 1U];
            int64_t xs64 = pxArr[myB], xe64 = pxArr[myB + 1U];
            if (ys64 < 0) ys64 = 0; if (ye64 > static_cast<int64_t>(M)) ye64 = static_cast<int64_t>(M);
            if (xs64 < 0) xs64 = 0; if (xe64 > static_cast<int64_t>(N)) xe64 = static_cast<int64_t>(N);
            if (ys64 >= ye64) continue;

            const uint32_t py0   = static_cast<uint32_t>(ys64);
            const uint32_t nyB   = static_cast<uint32_t>(ye64 - ys64);
            const uint32_t baseQ = nyB / cpb;
            const uint32_t remQ  = nyB - baseQ * cpb;
            const uint32_t q0    = py0 + lbid * baseQ + (lbid < remQ ? lbid : remQ);
            const uint32_t myQ   = baseQ + (lbid < remQ ? 1U : 0U);
            if (myQ == 0U) continue;

            if (xs64 >= xe64) {
                set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                vector_dup(reinterpret_cast<__ubuf__ int32_t *>(outB0[0]), static_cast<int32_t>(-1), 8, 1, 1, 8, 8);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                const uint32_t eStep = 256U / maxNb;
                for (uint32_t qo = 0U; qo < myQ; qo += eStep) {
                    const uint32_t cq    = ((myQ - qo) < eStep) ? (myQ - qo) : eStep;
                    const uint64_t gmOff = static_cast<uint64_t>(q0 + qo) * static_cast<uint64_t>(maxNb);
                    if (alignedK) {
                        const uint16_t blks = static_cast<uint16_t>(cq * static_cast<uint32_t>(kBlks));
                        copy_ubuf_to_gm(outRow0 + gmOff, outB0[0], 0, 1, blks, 0, 0);
                        copy_ubuf_to_gm(outRow1 + gmOff, outB0[0], 0, 1, blks, 0, 0);
                    } else {
                        const uint32_t bytes = cq * maxNb * 8U;
                        copy_ubuf_to_gm_align_b8(outRow0 + gmOff, outB0[0], 0, 1, bytes, 0, 0, 0, 0);
                        copy_ubuf_to_gm_align_b8(outRow1 + gmOff, outB0[0], 0, 1, bytes, 0, 0, 0, 0);
                    }
                }
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                continue;
            }

            const uint32_t px0     = static_cast<uint32_t>(xs64);
            const uint32_t nxB     = static_cast<uint32_t>(xe64 - xs64);
            const uint32_t repX    = (nxB + 63U) >> 6;
            const uint8_t  repX8   = static_cast<uint8_t>(repX);
            const uint32_t xStride = repX << 6;
            const uint8_t  xStrBlk = static_cast<uint8_t>(repX << 3);
            const uint32_t qTile   = (repX <= 8U) ? ((maxNb <= 8U) ? 16U : 8U) : ((repX <= 16U) ? 8U : 4U);
            const uint32_t mRowB   = (repX <= 16U) ? 128U : 256U;

            if (myB > myBStart) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            }
            LoadRawMB<DT_X>(rawX, xGm, px0, nxB, D);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
            vshr(xJ, bpSeq4, 2U, repX8, 1U, 1U, 8U, 8U, false);
            pipe_barrier(PIPE_V);
            vadds(reinterpret_cast<__ubuf__ int32_t *>(xJ), reinterpret_cast<__ubuf__ int32_t *>(xJ),
                  static_cast<int32_t>(px0), repX8, 1U, 1U, 8U, 8U);
            if (ignoreSame != 0U) {
                pipe_barrier(PIPE_V);
                vconv_s322f32(xJF, reinterpret_cast<__ubuf__ int32_t *>(xJ), repX8, 1U, 1U, 8U, 8U);
            }

            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            DeinterleaveMB<DT_X>(x0, x1, x2, rawX, hX0, hX1, hX2, bpGath, 0U, nxB, D);

            bool mte3InFl[2] = { false, false };
            uint32_t curO = 0U;

            for (uint32_t qb = 0U; qb < myQ; qb += qTile) {
                const uint32_t qCnt   = ((myQ - qb) < qTile) ? (myQ - qb) : qTile;
                const uint8_t  qCnt8  = static_cast<uint8_t>(qCnt);
                const uint8_t  repBT  = static_cast<uint8_t>((qCnt + 7U) >> 3);
                const uint8_t  totRep = static_cast<uint8_t>(qCnt * repX);

                if (qb > 0U) {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                }
                LoadRawMB<DT_X>(rawY, yGm, q0 + qb, qCnt, D);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

                set_mask_norm(); set_vector_mask(0ULL, 0xFFFFULL);
                vshr(reinterpret_cast<__ubuf__ uint32_t *>(qIdxTmp), bpSeq4, 2U, 1U, 1U, 1U, 8U, 8U, false);
                pipe_barrier(PIPE_V);
                vadds(qIdxTmp, qIdxTmp, static_cast<int32_t>(q0 + qb), 1U, 1U, 1U, 8U, 8U);

                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                DeinterleaveMB<DT_X>(y0, y1, y2, rawY, hY0, hY1, hY2, bpGath, rawYBaseU, qCnt, D);

                set_vector_mask(~0ULL, ~0ULL);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(yB0),    reinterpret_cast<__ubuf__ uint32_t *>(y0),      1, 8, repBT);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(yB1),    reinterpret_cast<__ubuf__ uint32_t *>(y1),      1, 8, repBT);
                if (D == 3U) {
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(yB2), reinterpret_cast<__ubuf__ uint32_t *>(y2),     1, 8, repBT);
                }
                if ((maxNb == 4U || maxNb == 8U) && repX < 32U) {
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qIdxBp), reinterpret_cast<__ubuf__ uint32_t *>(qIdxTmp), 1, 8, repBT);
                }
                pipe_barrier(PIPE_V);

                if (repX < 32U) {
                    for (uint32_t r = 0U; r < repX; ++r) {
                        vsub(tA0p + r * 64U, x0 + r * 64U, yB0, qCnt8, 1, 1, 0, xStrBlk, 0, 1);
                    }
                    pipe_barrier(PIPE_V);
                    vmul(d2p, tA0p, tA0p, totRep, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    for (uint32_t r = 0U; r < repX; ++r) {
                        vsub(tA0p + r * 64U, x1 + r * 64U, yB1, qCnt8, 1, 1, 0, xStrBlk, 0, 1);
                    }
                    pipe_barrier(PIPE_V);
                    vmla(d2p, tA0p, tA0p, totRep, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    if (D == 3U) {
                        for (uint32_t r = 0U; r < repX; ++r) {
                            vsub(tA0p + r * 64U, x2 + r * 64U, yB2, qCnt8, 1, 1, 0, xStrBlk, 0, 1);
                        }
                        pipe_barrier(PIPE_V);
                        vmla(d2p, tA0p, tA0p, totRep, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                } else {
                    for (uint32_t t = 0U; t < qCnt; ++t) {
                        vsub(tA0p + t * xStride, x0, yB0 + t * 8U, repX8, 1, 1, 0, 8, 8, 0);
                    }
                    pipe_barrier(PIPE_V);
                    vmul(d2p, tA0p, tA0p, totRep, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    for (uint32_t t = 0U; t < qCnt; ++t) {
                        vsub(tA0p + t * xStride, x1, yB1 + t * 8U, repX8, 1, 1, 0, 8, 8, 0);
                    }
                    pipe_barrier(PIPE_V);
                    vmla(d2p, tA0p, tA0p, totRep, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    if (D == 3U) {
                        for (uint32_t t = 0U; t < qCnt; ++t) {
                            vsub(tA0p + t * xStride, x2, yB2 + t * 8U, repX8, 1, 1, 0, 8, 8, 0);
                        }
                        pipe_barrier(PIPE_V);
                        vmla(d2p, tA0p, tA0p, totRep, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                }

                for (uint32_t t = 0U; t < qCnt; ++t) {
                    vcmpvs_le(mD2p + t * mRowB, d2p + t * xStride, r2Val, repX8, 1, 1, 1, 8);
                    if (ignoreSame != 0U) {
                        float qf = static_cast<float>(static_cast<int32_t>(q0 + qb + t));
                        vcmpvs_ne(mNep + t * mRowB, xJF, qf, repX8, 1, 1, 1, 8);
                    }
                }
                pipe_barrier(PIPE_V);
                if (ignoreSame != 0U) {
                    const uint8_t repAnd = static_cast<uint8_t>((qCnt * mRowB + 255U) >> 8);
                    vand(reinterpret_cast<__ubuf__ int16_t *>(mD2p),
                         reinterpret_cast<__ubuf__ int16_t *>(mD2p),
                         reinterpret_cast<__ubuf__ int16_t *>(mNep),
                         repAnd, 1, 1, 1, 8, 8, 8);
                }
                set_vector_mask(0ULL, kMask);
                if (repX < 32U) {
                    vector_dup(hS32p, static_cast<int32_t>(-1), qCnt8, 1, 1, xStrBlk, 0);
                } else {
                    for (uint32_t t = 0U; t < qCnt; ++t) {
                        vector_dup(hS32p + t * xStride, static_cast<int32_t>(-1), 1, 1, 1, 8, 8);
                    }
                }
                pipe_barrier(PIPE_V);

                set_mask_count();
                set_vector_mask(0ULL, static_cast<uint64_t>(nxB));
                for (uint32_t t = 0U; t < qCnt; ++t) {
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(hS32p + t * xStride), xJ,
                              reinterpret_cast<__ubuf__ uint32_t *>(mD2p + t * mRowB), 1, 1, 0, 8, 0);
                }
                pipe_barrier(PIPE_V);

                if (mte3InFl[curO]) {
                    if (curO == 0U) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                    else            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                    mte3InFl[curO] = false;
                }

                set_mask_norm();
                if (maxNb == 4U || maxNb == 8U) {
                    set_vector_mask(0ULL, kMask);
                    vconv_s322s64(outB1[curO], hS32p, qCnt8, 1, 1, kBlks, xStrBlk);
                    vmins(hiBp, hS32p, static_cast<int32_t>(0), qCnt8, 1, 1, 1, xStrBlk);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(~0ULL, ~0ULL);
                    vor(reinterpret_cast<__ubuf__ int16_t *>(lo0Bp),
                        reinterpret_cast<__ubuf__ int16_t *>(qIdxBp),
                        reinterpret_cast<__ubuf__ int16_t *>(hiBp), 2, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, kMask);
                    vconv_s322s64(outB0[curO], lo0Bp, qCnt8, 1, 1, kBlks, 1);
                } else if (alignedK) {
                    for (uint32_t t = 0U; t < qCnt; ++t) {
                        set_vector_mask(0ULL, kMask);
                        vconv_s322s64(outB1[curO] + t * maxNb, hS32p + t * xStride, 1, 1, 1, 8, 8);
                        vmins(hiBp, hS32p + t * xStride, static_cast<int32_t>(0), 1, 1, 1, 8, 8);
                        vector_dup(lo0Bp, static_cast<int32_t>(q0 + qb + t), 1, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        set_vector_mask(~0ULL, ~0ULL);
                        vor(reinterpret_cast<__ubuf__ int16_t *>(lo0Bp),
                            reinterpret_cast<__ubuf__ int16_t *>(lo0Bp),
                            reinterpret_cast<__ubuf__ int16_t *>(hiBp), 1, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                        set_vector_mask(0ULL, kMask);
                        vconv_s322s64(outB0[curO] + t * maxNb, lo0Bp, 1, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                } else {
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    for (uint32_t t = 0U; t < qCnt; ++t) {
                        const int64_t qi64 = static_cast<int64_t>(q0 + qb + t);
                        const uint32_t hOff = t * xStride;
                        const uint32_t oOff = t * maxNb;
                        for (uint32_t k = 0U; k < maxNb; ++k) {
                            const int32_t jv = hS32p[hOff + k];
                            outB1[curO][oOff + k] = static_cast<int64_t>(jv);
                            outB0[curO][oOff + k] = (jv >= 0) ? qi64 : -1LL;
                        }
                    }
                    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                }

                if (curO == 0U) {
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                } else {
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
                }
                const uint64_t gmOff = static_cast<uint64_t>(q0 + qb) * static_cast<uint64_t>(maxNb);
                if (alignedK) {
                    const uint16_t oBlks = static_cast<uint16_t>(qCnt * static_cast<uint32_t>(kBlks));
                    copy_ubuf_to_gm(outRow0 + gmOff, outB0[curO], 0, 1, oBlks, 0, 0);
                    copy_ubuf_to_gm(outRow1 + gmOff, outB1[curO], 0, 1, oBlks, 0, 0);
                } else {
                    const uint32_t oBytes = qCnt * maxNb * 8U;
                    copy_ubuf_to_gm_align_b8(outRow0 + gmOff, outB0[curO], 0, 1, oBytes, 0, 0, 0, 0);
                    copy_ubuf_to_gm_align_b8(outRow1 + gmOff, outB1[curO], 0, 1, oBytes, 0, 0, 0, 0);
                }
                if (curO == 0U) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                else            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                mte3InFl[curO] = true;
                curO ^= 1U;
            }
            if (mte3InFl[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            if (mte3InFl[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        }
        return;
    }

    for (uint32_t b = 0U; b < B; ++b) {
        int64_t ys64 = pyArr[b], ye64 = pyArr[b + 1U];
        int64_t xs64 = pxArr[b], xe64 = pxArr[b + 1U];
        if (ys64 < 0) ys64 = 0;
        if (ye64 > static_cast<int64_t>(M)) ye64 = static_cast<int64_t>(M);
        if (xs64 < 0) xs64 = 0;
        if (xe64 > static_cast<int64_t>(N)) xe64 = static_cast<int64_t>(N);
        if (ys64 >= ye64) continue;

        const uint32_t py0 = static_cast<uint32_t>(ys64);
        const uint32_t py1 = static_cast<uint32_t>(ye64);
        const uint32_t nyB = py1 - py0;

        // Empty x batch: fill all queries in [py0, py1) with (-1, -1) split across 40 cores.
        if (xs64 >= xe64) {
            const uint32_t baseQ = nyB / 40U;
            const uint32_t remQ  = nyB - baseQ * 40U;
            const uint32_t q0    = py0 + bid * baseQ + (bid < remQ ? bid : remQ);
            const uint32_t qn    = baseQ + (bid < remQ ? 1U : 0U);
            if (qn > 0U) {
                set_mask_norm();
                set_vector_mask(~0ULL, ~0ULL);
                vector_dup(reinterpret_cast<__ubuf__ int32_t *>(outBuf0), static_cast<int32_t>(-1), 16, 1, 1, 8, 8);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                const uint32_t eStep = 512U / maxNb;
                for (uint32_t qoff = 0U; qoff < qn; qoff += eStep) {
                    const uint32_t cq = ((qn - qoff) < eStep) ? (qn - qoff) : eStep;
                    const uint64_t gmOff = static_cast<uint64_t>(q0 + qoff) * static_cast<uint64_t>(maxNb);
                    if (alignedK) {
                        const uint16_t blks  = static_cast<uint16_t>(cq * static_cast<uint32_t>(kBlks));
                        copy_ubuf_to_gm(outRow0 + gmOff, outBuf0, 0, 1, blks, 0, 0);
                        copy_ubuf_to_gm(outRow1 + gmOff, outBuf0, 0, 1, blks, 0, 0);
                    } else {
                        const uint32_t bytes = cq * maxNb * 8U;
                        copy_ubuf_to_gm_align_b8(outRow0 + gmOff, outBuf0, 0, 1, bytes, 0, 0, 0, 0);
                        copy_ubuf_to_gm_align_b8(outRow1 + gmOff, outBuf0, 0, 1, bytes, 0, 0, 0, 0);
                    }
                }
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            }
            continue;
        }

        const uint32_t px0 = static_cast<uint32_t>(xs64);
        const uint32_t px1 = static_cast<uint32_t>(xe64);
        const uint32_t nxB = px1 - px0;

        // ---------------------------------------------------------------------
        // Stage A0: Compute batch y bounding box [gMin..gMax] from first chunk (up to 2048 pts).
        // ---------------------------------------------------------------------
        const uint32_t c0Y = (nyB < XCHUNK) ? nyB : XCHUNK;
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        LoadRawMB<DT_X>(reinterpret_cast<__ubuf__ uint8_t *>(rawH), yGm, py0, c0Y, D);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        DeinterleaveMB<DT_X>(s0, s1, s2, reinterpret_cast<__ubuf__ uint8_t *>(rawH), h0, h1, h2, gatherOff, rawBaseU, c0Y, D);

        const uint32_t rep0Y  = (c0Y + 63U) >> 6;
        const uint32_t tail0Y = c0Y & 63U;
        if (tail0Y != 0U) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            float r0 = s0[0], r1 = s1[0], r2 = s2[0];
            set_mask_norm();
            set_vector_mask(0ULL, ~((1ULL << tail0Y) - 1ULL));
            vector_dup(s0 + (c0Y & ~63U), r0, 1, 1, 1, 8, 8);
            vector_dup(s1 + (c0Y & ~63U), r1, 1, 1, 1, 8, 8);
            vector_dup(s2 + (c0Y & ~63U), r2, 1, 1, 1, 8, 8);
            set_vector_mask(~0ULL, ~0ULL);
            pipe_barrier(PIPE_V);
        }
        vcmin(redTmp + 0U,   s0, static_cast<uint8_t>(rep0Y), 1U, 1U, 8U, ONLY_VALUE);
        vcmax(redTmp + 32U,  s0, static_cast<uint8_t>(rep0Y), 1U, 1U, 8U, ONLY_VALUE);
        vcmin(redTmp + 64U,  s1, static_cast<uint8_t>(rep0Y), 1U, 1U, 8U, ONLY_VALUE);
        vcmax(redTmp + 96U,  s1, static_cast<uint8_t>(rep0Y), 1U, 1U, 8U, ONLY_VALUE);
        vcmin(redTmp + 128U, s2, static_cast<uint8_t>(rep0Y), 1U, 1U, 8U, ONLY_VALUE);
        vcmax(redTmp + 160U, s2, static_cast<uint8_t>(rep0Y), 1U, 1U, 8U, ONLY_VALUE);
        if (rep0Y > 1U) {
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, (1ULL << rep0Y) - 1ULL);
            vcmin(redTmp + 0U,   redTmp + 0U,   1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmax(redTmp + 32U,  redTmp + 32U,  1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmin(redTmp + 64U,  redTmp + 64U,  1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmax(redTmp + 96U,  redTmp + 96U,  1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmin(redTmp + 128U, redTmp + 128U, 1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmax(redTmp + 160U, redTmp + 160U, 1U, 1U, 1U, 8U, ONLY_VALUE);
            set_vector_mask(~0ULL, ~0ULL);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

        const float gMin0 = redTmp[0],   gMax0 = redTmp[32];
        const float gMin1 = redTmp[64],  gMax1 = redTmp[96];
        const float gMin2 = redTmp[128], gMax2 = redTmp[160];
        const float sp0 = (gMax0 > gMin0) ? (gMax0 - gMin0) : 0.0f;
        const float sp1 = (gMax1 > gMin1) ? (gMax1 - gMin1) : 0.0f;
        const float sp2 = (gMax2 > gMin2) ? (gMax2 - gMin2) : 0.0f;

        const float stepX = (D == 3U) ? 0.20f : 0.10f;
        const uint32_t bxLast = (D == 3U) ? 4U : 9U;
        float cellLo0  = gMin0 + sp0 * (static_cast<float>(static_cast<int32_t>(bx)) * stepX);
        float cellHi0  = gMin0 + sp0 * (static_cast<float>(static_cast<int32_t>(bx + 1U)) * stepX);
        float cellLo1  = gMin1 + sp1 * (static_cast<float>(static_cast<int32_t>(by)) * 0.25f);
        float cellHi1  = gMin1 + sp1 * (static_cast<float>(static_cast<int32_t>(by + 1U)) * 0.25f);
        float cellMid2 = gMin2 + sp2 * 0.50f;

        // ---------------------------------------------------------------------
        // Stage A1 + B + C: Process this core's cell queries in batches of Q_CAP (64).
        // ---------------------------------------------------------------------
        uint32_t skipQ = 0U;
        for (;;) {
            uint32_t seenInCell = 0U;
            uint32_t myQ = 0U;
            bool fastQVec = false;

            for (uint32_t off = 0U; off < nyB; off += XCHUNK) {
                const uint32_t cN  = ((nyB - off) < XCHUNK) ? (nyB - off) : XCHUNK;
                const uint8_t  rep = static_cast<uint8_t>((cN + 63U) >> 6);
                if (!(skipQ == 0U && off == 0U)) {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                    LoadRawMB<DT_X>(reinterpret_cast<__ubuf__ uint8_t *>(rawH), yGm, py0 + off, cN, D);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    DeinterleaveMB<DT_X>(s0, s1, s2, reinterpret_cast<__ubuf__ uint8_t *>(rawH), h0, h1, h2, gatherOff, rawBaseU, cN, D);
                }

                set_mask_norm();
                set_vector_mask(~0ULL, ~0ULL);
                if (bx == 0U) {
                    vcmpvs_lt(mB0, s0, cellHi0, rep, 1U, 1U, 1U, 8U);
                } else if (bx == bxLast) {
                    vcmpvs_ge(mB0, s0, cellLo0, rep, 1U, 1U, 1U, 8U);
                } else {
                    vcmpvs_ge(mB0, s0, cellLo0, rep, 1U, 1U, 1U, 8U);
                    vcmpvs_lt(mB1, s0, cellHi0, rep, 1U, 1U, 1U, 8U);
                }
                if (by == 0U) {
                    vcmpvs_lt(mB2, s1, cellHi1, rep, 1U, 1U, 1U, 8U);
                } else if (by == 3U) {
                    vcmpvs_ge(mB2, s1, cellLo1, rep, 1U, 1U, 1U, 8U);
                } else {
                    vcmpvs_ge(mB2, s1, cellLo1, rep, 1U, 1U, 1U, 8U);
                    vcmpvs_lt(mB3, s1, cellHi1, rep, 1U, 1U, 1U, 8U);
                }
                if (D == 3U) {
                    if (bz == 0U) {
                        vcmpvs_lt(mB4, s2, cellMid2, rep, 1U, 1U, 1U, 8U);
                    } else {
                        vcmpvs_ge(mB4, s2, cellMid2, rep, 1U, 1U, 1U, 8U);
                    }
                }
                pipe_barrier(PIPE_V);
                if (bx > 0U && bx < bxLast) {
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0),
                         reinterpret_cast<__ubuf__ uint16_t *>(mB1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                }
                if (by > 0U && by < 3U) {
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(mB2), reinterpret_cast<__ubuf__ uint16_t *>(mB2),
                         reinterpret_cast<__ubuf__ uint16_t *>(mB3), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                }
                pipe_barrier(PIPE_V);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0),
                     reinterpret_cast<__ubuf__ uint16_t *>(mB2), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                pipe_barrier(PIPE_V);
                if (D == 3U) {
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0),
                         reinterpret_cast<__ubuf__ uint16_t *>(mB4), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                    pipe_barrier(PIPE_V);
                }

                set_mask_count();
                set_vector_mask(0ULL, static_cast<uint64_t>(cN));
                vreducev2(tmpOff, seqOff4, reinterpret_cast<__ubuf__ uint32_t *>(mB0), 1U, 1U, 0U, 8U, 0U);
                set_mask_norm();
                set_vector_mask(~0ULL, ~0ULL);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                const uint32_t hitN = static_cast<uint32_t>(get_rsvd_cnt());

                if (nyB <= XCHUNK && skipQ == 0U && hitN <= qCapEff) {
                    seenInCell = hitN;
                    myQ = hitN;
                    if (myQ > 0U) {
                        // Pure-vector gather of qX/qY/qZ/qIdx + AABB vcmin/vcmax!
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(qX), tmpOff, s0BaseU, 8U, 1U);
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(qY), tmpOff, s1BaseU, 8U, 1U);
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(qZ), tmpOff, s2BaseU, 8U, 1U);
                        vshr(qIdx, tmpOff, 2U, 1U, 1U, 1U, 8U, 8U, false);
                        pipe_barrier(PIPE_V);
                        vadds(reinterpret_cast<__ubuf__ int32_t *>(qIdx), reinterpret_cast<__ubuf__ int32_t *>(qIdx),
                              static_cast<int32_t>(py0), 1U, 1U, 1U, 8U, 8U);
                        const uint64_t qMask = (myQ == 64U) ? ~0ULL : ((1ULL << myQ) - 1ULL);
                        set_vector_mask(0ULL, qMask);
                        vcmin(redTmp + 0U,   qX, 1U, 1U, 1U, 8U, ONLY_VALUE);
                        vcmax(redTmp + 32U,  qX, 1U, 1U, 1U, 8U, ONLY_VALUE);
                        vcmin(redTmp + 64U,  qY, 1U, 1U, 1U, 8U, ONLY_VALUE);
                        vcmax(redTmp + 96U,  qY, 1U, 1U, 1U, 8U, ONLY_VALUE);
                        vcmin(redTmp + 128U, qZ, 1U, 1U, 1U, 8U, ONLY_VALUE);
                        vcmax(redTmp + 160U, qZ, 1U, 1U, 1U, 8U, ONLY_VALUE);
                        set_vector_mask(~0ULL, ~0ULL);
                        fastQVec = true;
                    }
                    break;
                }

                if (hitN > 0U) {
                    const uint32_t bStart = seenInCell;
                    const uint32_t bEnd   = seenInCell + hitN;
                    if (bEnd > skipQ && myQ < qCapEff) {
                        const uint32_t i0   = (skipQ > bStart) ? (skipQ - bStart) : 0U;
                        const uint32_t take = ((hitN - i0) < (qCapEff - myQ)) ? (hitN - i0) : (qCapEff - myQ);
                        for (uint32_t k = 0U; k < take; ++k) {
                            const uint32_t j = tmpOff[i0 + k] >> 2;
                            qX[myQ + k]   = s0[j];
                            qY[myQ + k]   = s1[j];
                            qZ[myQ + k]   = s2[j];
                            qIdx[myQ + k] = py0 + off + j;
                        }
                        myQ += take;
                    }
                    seenInCell = bEnd;
                }
            }

            if (myQ == 0U) break;

            float lo0, hi0, lo1, hi1, lo2, hi2;
            uint32_t qOrigS[Q_CAP];
            if (fastQVec) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                lo0 = redTmp[0]   - rPad; hi0 = redTmp[32]  + rPad;
                lo1 = redTmp[64]  - rPad; hi1 = redTmp[96]  + rPad;
                lo2 = redTmp[128] - rPad; hi2 = redTmp[160] + rPad;
                for (uint32_t q = 0U; q < myQ; ++q) qOrigS[q] = qIdx[q];
            } else {
                float mn0 = 3.4e38f, mx0 = -3.4e38f;
                float mn1 = 3.4e38f, mx1 = -3.4e38f;
                float mn2 = 3.4e38f, mx2 = -3.4e38f;
                for (uint32_t q = 0U; q < myQ; ++q) {
                    const float vx = qX[q], vy = qY[q], vz = qZ[q];
                    qOrigS[q] = qIdx[q];
                    if (vx < mn0) mn0 = vx; if (vx > mx0) mx0 = vx;
                    if (vy < mn1) mn1 = vy; if (vy > mx1) mx1 = vy;
                    if (vz < mn2) mn2 = vz; if (vz > mx2) mx2 = vz;
                }
                lo0 = mn0 - rPad; hi0 = mx0 + rPad;
                lo1 = mn1 - rPad; hi1 = mx1 + rPad;
                lo2 = mn2 - rPad; hi2 = mx2 + rPad;
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            }

            // -----------------------------------------------------------------
            // Stage B Fast Path: single X chunk (nxB <= 2048) AND filtered candidates <= 512!
            // 100% pure-vector distance + hit extract + int32->int64 output packing!
            // -----------------------------------------------------------------
            bool handledFast = false;
            if (nxB <= XCHUNK) {
                const uint8_t repX = static_cast<uint8_t>((nxB + 63U) >> 6);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                LoadRawMB<DT_X>(reinterpret_cast<__ubuf__ uint8_t *>(rawH), xGm, px0, nxB, D);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                DeinterleaveMB<DT_X>(s0, s1, s2, reinterpret_cast<__ubuf__ uint8_t *>(rawH), h0, h1, h2, gatherOff, rawBaseU, nxB, D);

                set_mask_norm();
                set_vector_mask(~0ULL, ~0ULL);
                vcmpvs_ge(mB0, s0, lo0, repX, 1U, 1U, 1U, 8U);
                vcmpvs_le(mB1, s0, hi0, repX, 1U, 1U, 1U, 8U);
                vcmpvs_ge(mB2, s1, lo1, repX, 1U, 1U, 1U, 8U);
                vcmpvs_le(mB3, s1, hi1, repX, 1U, 1U, 1U, 8U);
                if (D == 3U) {
                    vcmpvs_ge(mB4, s2, lo2, repX, 1U, 1U, 1U, 8U);
                    vcmpvs_le(mB5, s2, hi2, repX, 1U, 1U, 1U, 8U);
                }
                pipe_barrier(PIPE_V);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0),
                     reinterpret_cast<__ubuf__ uint16_t *>(mB1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mB2), reinterpret_cast<__ubuf__ uint16_t *>(mB2),
                     reinterpret_cast<__ubuf__ uint16_t *>(mB3), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                if (D == 3U) {
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(mB4), reinterpret_cast<__ubuf__ uint16_t *>(mB4),
                         reinterpret_cast<__ubuf__ uint16_t *>(mB5), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                }
                pipe_barrier(PIPE_V);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0),
                     reinterpret_cast<__ubuf__ uint16_t *>(mB2), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                pipe_barrier(PIPE_V);
                if (D == 3U) {
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0),
                         reinterpret_cast<__ubuf__ uint16_t *>(mB4), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                    pipe_barrier(PIPE_V);
                }

                set_mask_count();
                set_vector_mask(0ULL, static_cast<uint64_t>(nxB));
                vreducev2(tmpOff, seqOff4, reinterpret_cast<__ubuf__ uint32_t *>(mB0), 1U, 1U, 0U, 8U, 0U);
                set_mask_norm();
                set_vector_mask(~0ULL, ~0ULL);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                const uint32_t hitN = static_cast<uint32_t>(get_rsvd_cnt());

                if (hitN == 0U) {
                    vector_dup(reinterpret_cast<__ubuf__ int32_t *>(outBuf0), static_cast<int32_t>(-1), 1, 1, 1, 8, 8);
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    for (uint32_t q = 0U; q < myQ; ++q) {
                        const uint64_t gmOff = static_cast<uint64_t>(qOrigS[q]) * static_cast<uint64_t>(maxNb);
                        if (alignedK) {
                            copy_ubuf_to_gm(outRow0 + gmOff, outBuf0, 0, 1, kBlks, 0, 0);
                            copy_ubuf_to_gm(outRow1 + gmOff, outBuf0, 0, 1, kBlks, 0, 0);
                        } else {
                            copy_ubuf_to_gm_align_b8(outRow0 + gmOff, outBuf0, 0, 1, maxNb * 8U, 0, 0, 0, 0);
                            copy_ubuf_to_gm_align_b8(outRow1 + gmOff, outBuf0, 0, 1, maxNb * 8U, 0, 0, 0, 0);
                        }
                    }
                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    handledFast = true;
                } else if (hitN <= C_CAP) {
                    const uint32_t repC    = (hitN + 63U) >> 6;
                    const uint8_t  repC8   = static_cast<uint8_t>(repC);
                    const uint32_t cStride = repC * 64U;
                    const uint8_t  cStrBlk = static_cast<uint8_t>(repC * 8U);

                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX0), tmpOff, s0BaseU, 8U, repC8);
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX1), tmpOff, s1BaseU, 8U, repC8);
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX2), tmpOff, s2BaseU, 8U, repC8);
                    vshr(cXJ, tmpOff, 2U, repC8, 1U, 1U, 8U, 8U, false);
                    pipe_barrier(PIPE_V);
                    vadds(reinterpret_cast<__ubuf__ int32_t *>(cXJ), reinterpret_cast<__ubuf__ int32_t *>(cXJ),
                          static_cast<int32_t>(px0), repC8, 1U, 1U, 8U, 8U);
                    if (ignoreSame != 0U) {
                        pipe_barrier(PIPE_V);
                        vconv_s322f32(cXJF, reinterpret_cast<__ubuf__ int32_t *>(cXJ), repC8, 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);

                    for (uint32_t a0 = 0U; a0 < myQ; a0 += qTileEff) {
                        const uint32_t qCnt   = ((myQ - a0) < qTileEff) ? (myQ - a0) : qTileEff;
                        const uint8_t  qCnt8  = static_cast<uint8_t>(qCnt);
                        const uint8_t  repBT  = static_cast<uint8_t>((qCnt + 7U) >> 3);
                        const uint8_t  totRep = static_cast<uint8_t>(qCnt * repC);

                        set_mask_norm();
                        set_vector_mask(~0ULL, ~0ULL);
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qB0),   reinterpret_cast<__ubuf__ uint32_t *>(qX + a0),   1, 8, repBT);
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qB1),   reinterpret_cast<__ubuf__ uint32_t *>(qY + a0),   1, 8, repBT);
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qB2),   reinterpret_cast<__ubuf__ uint32_t *>(qZ + a0),   1, 8, repBT);
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qIdxB), qIdx + a0, 1, 8, repBT);
                        pipe_barrier(PIPE_V);

                        for (uint32_t r = 0U; r < repC; ++r) {
                            vsub(tmpA0 + r * 64U, cX0 + r * 64U, qB0, qCnt8, 1, 1, 0, cStrBlk, 0, 1);
                        }
                        pipe_barrier(PIPE_V);
                        vmul(d2All, tmpA0, tmpA0, totRep, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);

                        for (uint32_t r = 0U; r < repC; ++r) {
                            vsub(tmpA0 + r * 64U, cX1 + r * 64U, qB1, qCnt8, 1, 1, 0, cStrBlk, 0, 1);
                        }
                        pipe_barrier(PIPE_V);
                        vmla(d2All, tmpA0, tmpA0, totRep, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);

                        if (D == 3U) {
                            for (uint32_t r = 0U; r < repC; ++r) {
                                vsub(tmpA0 + r * 64U, cX2 + r * 64U, qB2, qCnt8, 1, 1, 0, cStrBlk, 0, 1);
                            }
                            pipe_barrier(PIPE_V);
                            vmla(d2All, tmpA0, tmpA0, totRep, 1, 1, 1, 8, 8, 8);
                            pipe_barrier(PIPE_V);
                        }

                        for (uint32_t t = 0U; t < qCnt; ++t) {
                            vcmpvs_le(maskD2 + t * 64U, d2All + t * cStride, r2Val, repC8, 1, 1, 1, 8);
                            if (ignoreSame != 0U) {
                                float qf = static_cast<float>(static_cast<int32_t>(qOrigS[a0 + t]));
                                vcmpvs_ne(maskNe + t * 64U, cXJF, qf, repC8, 1, 1, 1, 8);
                            }
                        }
                        pipe_barrier(PIPE_V);
                        if (ignoreSame != 0U) {
                            const uint8_t repAnd = static_cast<uint8_t>((qCnt * 64U + 255U) >> 8);
                            vand(reinterpret_cast<__ubuf__ int16_t *>(maskD2),
                                 reinterpret_cast<__ubuf__ int16_t *>(maskD2),
                                 reinterpret_cast<__ubuf__ int16_t *>(maskNe),
                                 repAnd, 1, 1, 1, 8, 8, 8);
                        }
                        set_vector_mask(0ULL, kMask);
                        vector_dup(hitS32, static_cast<int32_t>(-1), qCnt8, 1, 1, cStrBlk, 0);
                        pipe_barrier(PIPE_V);

                        set_mask_count();
                        set_vector_mask(0ULL, static_cast<uint64_t>(hitN));
                        for (uint32_t t = 0U; t < qCnt; ++t) {
                            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(hitS32 + t * cStride), cXJ,
                                      reinterpret_cast<__ubuf__ uint32_t *>(maskD2 + t * 64U), 1, 1, 0, 8, 0);
                        }
                        pipe_barrier(PIPE_V);

                        // Pure-vector int32 -> int64 output packing into outBuf0 & outBuf1!
                        if (a0 > 0U) {
                            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                        }
                        set_mask_norm();
                        if (maxNb == 4U || maxNb == 8U) {
                            set_vector_mask(0ULL, kMask);
                            vconv_s322s64(outBuf1, hitS32, qCnt8, 1, 1, kBlks, cStrBlk);
                            vmins(hiBuf, hitS32, static_cast<int32_t>(0), qCnt8, 1, 1, 1, cStrBlk);
                            pipe_barrier(PIPE_V);
                            set_vector_mask(~0ULL, ~0ULL);
                            vor(reinterpret_cast<__ubuf__ int16_t *>(lo0Buf),
                                reinterpret_cast<__ubuf__ int16_t *>(qIdxB),
                                reinterpret_cast<__ubuf__ int16_t *>(hiBuf), 2, 1, 1, 1, 8, 8, 8);
                            pipe_barrier(PIPE_V);
                            set_vector_mask(0ULL, kMask);
                            vconv_s322s64(outBuf0, lo0Buf, qCnt8, 1, 1, kBlks, 1);
                        } else if (alignedK) {
                            for (uint32_t t = 0U; t < qCnt; ++t) {
                                set_vector_mask(0ULL, kMask);
                                vconv_s322s64(outBuf1 + t * maxNb, hitS32 + t * cStride, 1, 1, 1, 8, 8);
                                vmins(hiBuf, hitS32 + t * cStride, static_cast<int32_t>(0), 1, 1, 1, 8, 8);
                                vector_dup(lo0Buf, static_cast<int32_t>(qOrigS[a0 + t]), 1, 1, 1, 8, 8);
                                pipe_barrier(PIPE_V);
                                set_vector_mask(~0ULL, ~0ULL);
                                vor(reinterpret_cast<__ubuf__ int16_t *>(lo0Buf),
                                    reinterpret_cast<__ubuf__ int16_t *>(lo0Buf),
                                    reinterpret_cast<__ubuf__ int16_t *>(hiBuf), 1, 1, 1, 1, 8, 8, 8);
                                pipe_barrier(PIPE_V);
                                set_vector_mask(0ULL, kMask);
                                vconv_s322s64(outBuf0 + t * maxNb, lo0Buf, 1, 1, 1, 8, 8);
                                pipe_barrier(PIPE_V);
                            }
                        } else {
                            set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                            for (uint32_t t = 0U; t < qCnt; ++t) {
                                const int64_t qi64 = static_cast<int64_t>(qOrigS[a0 + t]);
                                const uint32_t hOff = t * cStride;
                                const uint32_t uOff = t * maxNb;
                                for (uint32_t k = 0U; k < maxNb; ++k) {
                                    const int32_t jv = hitS32[hOff + k];
                                    outBuf1[uOff + k] = static_cast<int64_t>(jv);
                                    outBuf0[uOff + k] = (jv >= 0) ? qi64 : -1LL;
                                }
                            }
                            set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                        }
                        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

                        for (uint32_t t = 0U; t < qCnt; ++t) {
                            const uint64_t gmOff = static_cast<uint64_t>(qOrigS[a0 + t]) * static_cast<uint64_t>(maxNb);
                            const uint32_t uOff  = t * maxNb;
                            if (alignedK) {
                                copy_ubuf_to_gm(outRow0 + gmOff, outBuf0 + uOff, 0, 1, kBlks, 0, 0);
                                copy_ubuf_to_gm(outRow1 + gmOff, outBuf1 + uOff, 0, 1, kBlks, 0, 0);
                            } else {
                                copy_ubuf_to_gm_align_b8(outRow0 + gmOff, outBuf0 + uOff, 0, 1, maxNb * 8U, 0, 0, 0, 0);
                                copy_ubuf_to_gm_align_b8(outRow1 + gmOff, outBuf1 + uOff, 0, 1, maxNb * 8U, 0, 0, 0, 0);
                            }
                        }
                    }
                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    handledFast = true;
                }
            }

            // -----------------------------------------------------------------
            // Stage B General Fallback: multi-chunk X (nxB > 2048) or hitN > 512.
            // -----------------------------------------------------------------
            if (!handledFast) {
                float qXS[Q_CAP], qYS[Q_CAP], qZS[Q_CAP];
                uint8_t qFill[Q_CAP], actQ[Q_CAP];
                for (uint32_t q = 0U; q < myQ; ++q) {
                    qXS[q] = qX[q]; qYS[q] = qY[q]; qZS[q] = qZ[q];
                    qFill[q] = 0U; actQ[q] = static_cast<uint8_t>(q);
                }
                set_mask_norm();
                set_vector_mask(~0ULL, ~0ULL);
                vector_dup(resJ, static_cast<int32_t>(-1), static_cast<uint8_t>((myQ * maxNb + 63U) >> 6), 1, 1, 8, 8);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

                uint32_t aliveCnt = myQ;
                uint32_t cCnt = 0U;
                for (uint32_t xOff = 0U; xOff < nxB && aliveCnt > 0U; xOff += XCHUNK) {
                    const uint32_t xN  = ((nxB - xOff) < XCHUNK) ? (nxB - xOff) : XCHUNK;
                    const uint8_t  rep = static_cast<uint8_t>((xN + 63U) >> 6);
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                    LoadRawMB<DT_X>(reinterpret_cast<__ubuf__ uint8_t *>(rawH), xGm, px0 + xOff, xN, D);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    DeinterleaveMB<DT_X>(s0, s1, s2, reinterpret_cast<__ubuf__ uint8_t *>(rawH), h0, h1, h2, gatherOff, rawBaseU, xN, D);

                    set_mask_norm();
                    set_vector_mask(~0ULL, ~0ULL);
                    vcmpvs_ge(mB0, s0, lo0, rep, 1U, 1U, 1U, 8U);
                    vcmpvs_le(mB1, s0, hi0, rep, 1U, 1U, 1U, 8U);
                    vcmpvs_ge(mB2, s1, lo1, rep, 1U, 1U, 1U, 8U);
                    vcmpvs_le(mB3, s1, hi1, rep, 1U, 1U, 1U, 8U);
                    if (D == 3U) {
                        vcmpvs_ge(mB4, s2, lo2, rep, 1U, 1U, 1U, 8U);
                        vcmpvs_le(mB5, s2, hi2, rep, 1U, 1U, 1U, 8U);
                    }
                    pipe_barrier(PIPE_V);
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0),
                         reinterpret_cast<__ubuf__ uint16_t *>(mB1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(mB2), reinterpret_cast<__ubuf__ uint16_t *>(mB2),
                         reinterpret_cast<__ubuf__ uint16_t *>(mB3), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                    if (D == 3U) {
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(mB4), reinterpret_cast<__ubuf__ uint16_t *>(mB4),
                             reinterpret_cast<__ubuf__ uint16_t *>(mB5), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                    }
                    pipe_barrier(PIPE_V);
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0),
                         reinterpret_cast<__ubuf__ uint16_t *>(mB2), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                    pipe_barrier(PIPE_V);
                    if (D == 3U) {
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0),
                             reinterpret_cast<__ubuf__ uint16_t *>(mB4), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                        pipe_barrier(PIPE_V);
                    }

                    set_mask_count();
                    set_vector_mask(0ULL, static_cast<uint64_t>(xN));
                    vreducev2(tmpOff, seqOff4, reinterpret_cast<__ubuf__ uint32_t *>(mB0), 1U, 1U, 0U, 8U, 0U);
                    set_mask_norm();
                    set_vector_mask(~0ULL, ~0ULL);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    const uint32_t hitN = static_cast<uint32_t>(get_rsvd_cnt());

                    uint32_t hPos = 0U;
                    const bool lastXChunk = (xOff + XCHUNK >= nxB);
                    for (;;) {
                        if (hPos < hitN && aliveCnt > 0U) {
                            const uint32_t room = C_CAP - cCnt;
                            const uint32_t take = ((hitN - hPos) < room) ? (hitN - hPos) : room;
                            const uint32_t gxBase = px0 + xOff;
                            for (uint32_t k = 0U; k < take; ++k) {
                                const uint32_t j = tmpOff[hPos + k] >> 2;
                                cX0[cCnt + k] = s0[j];
                                cX1[cCnt + k] = s1[j];
                                cX2[cCnt + k] = s2[j];
                                cXJ[cCnt + k] = gxBase + j;
                            }
                            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                            cCnt += take;
                            hPos += take;
                        }

                        const bool flushNow = (cCnt == C_CAP) || (lastXChunk && hPos >= hitN && cCnt > 0U);
                        if (flushNow && aliveCnt > 0U) {
                            const uint32_t repC    = (cCnt + 63U) >> 6;
                            const uint8_t  repC8   = static_cast<uint8_t>(repC);
                            const uint32_t cStride = repC * 64U;
                            const uint8_t  cStrBlk = static_cast<uint8_t>(repC * 8U);

                            set_mask_norm();
                            set_vector_mask(~0ULL, ~0ULL);
                            if (ignoreSame != 0U) {
                                vconv_s322f32(cXJF, reinterpret_cast<__ubuf__ int32_t *>(cXJ), repC8, 1, 1, 8, 8);
                                pipe_barrier(PIPE_V);
                            }

                            uint32_t newAlive = 0U;
                            for (uint32_t a0 = 0U; a0 < aliveCnt; a0 += Q_TILE) {
                                const uint32_t qCnt   = ((aliveCnt - a0) < Q_TILE) ? (aliveCnt - a0) : Q_TILE;
                                const uint8_t  qCnt8  = static_cast<uint8_t>(qCnt);
                                const uint8_t  repBT  = static_cast<uint8_t>((qCnt + 7U) >> 3);
                                const uint8_t  totRep = static_cast<uint8_t>(qCnt * repC);

                                for (uint32_t t = 0U; t < qCnt; ++t) {
                                    const uint32_t ql = static_cast<uint32_t>(actQ[a0 + t]);
                                    qTileX[t] = qXS[ql];
                                    qTileY[t] = qYS[ql];
                                    qTileZ[t] = qZS[ql];
                                }
                                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

                                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qB0), reinterpret_cast<__ubuf__ uint32_t *>(qTileX), 1, 8, repBT);
                                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qB1), reinterpret_cast<__ubuf__ uint32_t *>(qTileY), 1, 8, repBT);
                                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qB2), reinterpret_cast<__ubuf__ uint32_t *>(qTileZ), 1, 8, repBT);
                                pipe_barrier(PIPE_V);

                                set_mask_norm();
                                set_vector_mask(~0ULL, ~0ULL);
                                for (uint32_t r = 0U; r < repC; ++r) {
                                    vsub(tmpA0 + r * 64U, cX0 + r * 64U, qB0, qCnt8, 1, 1, 0, cStrBlk, 0, 1);
                                }
                                pipe_barrier(PIPE_V);
                                vmul(d2All, tmpA0, tmpA0, totRep, 1, 1, 1, 8, 8, 8);
                                pipe_barrier(PIPE_V);

                                for (uint32_t r = 0U; r < repC; ++r) {
                                    vsub(tmpA0 + r * 64U, cX1 + r * 64U, qB1, qCnt8, 1, 1, 0, cStrBlk, 0, 1);
                                }
                                pipe_barrier(PIPE_V);
                                vmla(d2All, tmpA0, tmpA0, totRep, 1, 1, 1, 8, 8, 8);
                                pipe_barrier(PIPE_V);

                                if (D == 3U) {
                                    for (uint32_t r = 0U; r < repC; ++r) {
                                        vsub(tmpA0 + r * 64U, cX2 + r * 64U, qB2, qCnt8, 1, 1, 0, cStrBlk, 0, 1);
                                    }
                                    pipe_barrier(PIPE_V);
                                    vmla(d2All, tmpA0, tmpA0, totRep, 1, 1, 1, 8, 8, 8);
                                    pipe_barrier(PIPE_V);
                                }

                                for (uint32_t t = 0U; t < qCnt; ++t) {
                                    vcmpvs_le(maskD2 + t * 64U, d2All + t * cStride, r2Val, repC8, 1, 1, 1, 8);
                                    if (ignoreSame != 0U) {
                                        const uint32_t ql = static_cast<uint32_t>(actQ[a0 + t]);
                                        float qf = static_cast<float>(static_cast<int32_t>(qOrigS[ql]));
                                        vcmpvs_ne(maskNe + t * 64U, cXJF, qf, repC8, 1, 1, 1, 8);
                                    }
                                }
                                pipe_barrier(PIPE_V);
                                if (ignoreSame != 0U) {
                                    const uint8_t repAnd = static_cast<uint8_t>((qCnt * 64U + 255U) >> 8);
                                    vand(reinterpret_cast<__ubuf__ int16_t *>(maskD2),
                                         reinterpret_cast<__ubuf__ int16_t *>(maskD2),
                                         reinterpret_cast<__ubuf__ int16_t *>(maskNe),
                                         repAnd, 1, 1, 1, 8, 8, 8);
                                }
                                set_vector_mask(0ULL, kMask);
                                vector_dup(hitS32, static_cast<int32_t>(-1), qCnt8, 1, 1, cStrBlk, 0);
                                pipe_barrier(PIPE_V);

                                set_mask_count();
                                set_vector_mask(0ULL, static_cast<uint64_t>(cCnt));
                                for (uint32_t t = 0U; t < qCnt; ++t) {
                                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(hitS32 + t * cStride), cXJ,
                                              reinterpret_cast<__ubuf__ uint32_t *>(maskD2 + t * 64U), 1, 1, 0, 8, 0);
                                }
                                set_mask_norm();
                                set_vector_mask(~0ULL, ~0ULL);
                                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

                                for (uint32_t t = 0U; t < qCnt; ++t) {
                                    const uint32_t ql = static_cast<uint32_t>(actQ[a0 + t]);
                                    uint32_t fill = static_cast<uint32_t>(qFill[ql]);
                                    const uint32_t rOff = ql * maxNb;
                                    const uint32_t hOff = t * cStride;
                                    for (uint32_t h = 0U; h < maxNb && fill < maxNb; ++h) {
                                        const int32_t jv = hitS32[hOff + h];
                                        if (jv < 0) break;
                                        resJ[rOff + fill] = jv;
                                        fill++;
                                    }
                                    qFill[ql] = static_cast<uint8_t>(fill);
                                    if (fill < maxNb) {
                                        actQ[newAlive++] = static_cast<uint8_t>(ql);
                                    }
                                }
                            }
                            aliveCnt = newAlive;
                            cCnt = 0U;
                        }
                        if (hPos >= hitN || aliveCnt == 0U) break;
                    }
                }

                for (uint32_t q = 0U; q < myQ; ++q) {
                    const int64_t qi64 = static_cast<int64_t>(qOrigS[q]);
                    const uint32_t rOff = q * maxNb;
                    for (uint32_t k = 0U; k < maxNb; ++k) {
                        const int32_t jv = resJ[rOff + k];
                        outBuf1[rOff + k] = static_cast<int64_t>(jv);
                        outBuf0[rOff + k] = (jv >= 0) ? qi64 : -1LL;
                    }
                }
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                for (uint32_t q = 0U; q < myQ; ++q) {
                    const uint64_t gmOff = static_cast<uint64_t>(qOrigS[q]) * static_cast<uint64_t>(maxNb);
                    const uint32_t uOff  = q * maxNb;
                    if (alignedK) {
                        copy_ubuf_to_gm(outRow0 + gmOff, outBuf0 + uOff, 0, 1, kBlks, 0, 0);
                        copy_ubuf_to_gm(outRow1 + gmOff, outBuf1 + uOff, 0, 1, kBlks, 0, 0);
                    } else {
                        copy_ubuf_to_gm_align_b8(outRow0 + gmOff, outBuf0 + uOff, 0, 1, maxNb * 8U, 0, 0, 0, 0);
                        copy_ubuf_to_gm_align_b8(outRow1 + gmOff, outBuf1 + uOff, 0, 1, maxNb * 8U, 0, 0, 0, 0);
                    }
                }
                set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            }

            if (seenInCell <= skipQ + myQ) break;
            skipQ += myQ;
        }
    }
}

#endif // RADIUS_RESIDENT_MB_3D_F16_H
