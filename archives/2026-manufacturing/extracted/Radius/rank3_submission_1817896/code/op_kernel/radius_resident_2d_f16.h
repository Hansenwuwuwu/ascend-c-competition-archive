// 2D Small-Scale UB-Resident Two-Batch Kernel (FP16, B=2, K=1)
#ifndef RADIUS_RESIDENT_2D_F16_H
#define RADIUS_RESIDENT_2D_F16_H

#include "kernel_operator.h"

using namespace AscendC;

// Cold helper: load & convert a remote 32-point window when a batch starts beyond the preloaded prefix.
__aicore__ __attribute__((noinline)) void LoadRemoteWindow2DF16(
    const __gm__ half *xGm, __ubuf__ uint8_t *ub,
    uint32_t xStart, uint32_t w0, uint32_t segOff)
{
    __ubuf__ float *jSeqF   = reinterpret_cast<__ubuf__ float *>(ub + 512U);
    __ubuf__ float *jSeqLoc = reinterpret_cast<__ubuf__ float *>(ub + 1280U);
    __ubuf__ half  *xRawH1  = reinterpret_cast<__ubuf__ half *>(ub + 2176U);
    __ubuf__ half  *x0H     = reinterpret_cast<__ubuf__ half *>(ub + 2688U);
    __ubuf__ half  *x1H     = reinterpret_cast<__ubuf__ half *>(ub + 2944U);
    __ubuf__ float *x0All   = reinterpret_cast<__ubuf__ float *>(ub + 3584U);
    __ubuf__ float *x1All   = reinterpret_cast<__ubuf__ float *>(ub + 4608U);

    if (segOff > 0U) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    }
    copy_gm_to_ubuf_align_b8(xRawH1, const_cast<__gm__ half *>(xGm + static_cast<uint64_t>(xStart) * 2ULL), 0, 1, w0 * 4U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    float xsF = static_cast<float>(static_cast<int32_t>(xStart));
    vadds(jSeqLoc, jSeqF, xsF, 1, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(x0H), reinterpret_cast<__ubuf__ uint16_t *>(xRawH1), reinterpret_cast<__ubuf__ uint16_t *>(xRawH1), 1, 1, 1, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(x1H), reinterpret_cast<__ubuf__ uint16_t *>(xRawH1), reinterpret_cast<__ubuf__ uint16_t *>(xRawH1), 1, 1, 2, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f162f32(x0All, x0H, 1, 1, 1, 8, 4);
    vconv_f162f32(x1All, x1H, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
}

// Cold helper: exact full-range fallback scan when any query has no hit in the initial 32-point window.
__aicore__ __attribute__((noinline)) void ScanRemaining2DF16(
    const __gm__ half *xGm, __ubuf__ uint8_t *ub,
    uint32_t remStart, uint32_t remCnt,
    __ubuf__ float *y0Ptr, __ubuf__ float *y1Ptr,
    uint8_t segCnt8, float r2Val, bool &jFullInit)
{
    __ubuf__ float   *jSeqF   = reinterpret_cast<__ubuf__ float *>(ub + 512U);
    __ubuf__ float   *jSeqLoc = reinterpret_cast<__ubuf__ float *>(ub + 1280U);
    __ubuf__ half    *xRawH1  = reinterpret_cast<__ubuf__ half *>(ub + 2176U);
    __ubuf__ half    *x0H     = reinterpret_cast<__ubuf__ half *>(ub + 2688U);
    __ubuf__ half    *x1H     = reinterpret_cast<__ubuf__ half *>(ub + 2944U);
    __ubuf__ float   *x0All   = reinterpret_cast<__ubuf__ float *>(ub + 3584U);
    __ubuf__ float   *x1All   = reinterpret_cast<__ubuf__ float *>(ub + 4608U);
    __ubuf__ float   *tmpA0   = reinterpret_cast<__ubuf__ float *>(ub + 7424U);
    __ubuf__ float   *tmpA1   = reinterpret_cast<__ubuf__ float *>(ub + 11520U);
    __ubuf__ float   *d2All   = reinterpret_cast<__ubuf__ float *>(ub + 15872U);
    __ubuf__ uint8_t *maskAll = ub + 20224U;
    __ubuf__ float   *selIdxF = reinterpret_cast<__ubuf__ float *>(ub + 20992U);
    __ubuf__ float   *minVal  = reinterpret_cast<__ubuf__ float *>(ub + 25344U);
    __ubuf__ float   *minVal1 = reinterpret_cast<__ubuf__ float *>(ub + 25600U);

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    copy_gm_to_ubuf_align_b8(xRawH1, const_cast<__gm__ half *>(xGm + static_cast<uint64_t>(remStart) * 2ULL), 0, 1, remCnt * 4U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    if (!jFullInit) {
        float f32 = 32.0f, f64 = 64.0f;
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(jSeqF + 32U, jSeqF, f32, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vadds(jSeqF + 64U, jSeqF, f64, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        jFullInit = true;
    }
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    const uint8_t repR16 = static_cast<uint8_t>((remCnt * 2U + 127U) >> 7);
    const uint8_t repRF  = static_cast<uint8_t>((remCnt + 63U) >> 6);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(x0H), reinterpret_cast<__ubuf__ uint16_t *>(xRawH1), reinterpret_cast<__ubuf__ uint16_t *>(xRawH1), repR16, 1, 1, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(x1H), reinterpret_cast<__ubuf__ uint16_t *>(xRawH1), reinterpret_cast<__ubuf__ uint16_t *>(xRawH1), repR16, 1, 2, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f162f32(x0All, x0H, repRF, 1, 1, 8, 4);
    vconv_f162f32(x1All, x1H, repRF, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    uint32_t off = 0U;
    while (off < remCnt) {
        const uint32_t wCnt = (remCnt - off <= 64U) ? (remCnt - off) : 64U;
        const uint64_t mRaw = (wCnt == 64U) ? static_cast<uint64_t>(-1) : ((1ULL << wCnt) - 1ULL);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        float passBaseF = static_cast<float>(static_cast<int32_t>(remStart + off));
        vadds(jSeqLoc, jSeqF, passBaseF, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, mRaw);
        vsub(tmpA0, x0All + off, y0Ptr, segCnt8, 1, 1, 0, 8, 0, 1);
        vsub(tmpA1, x1All + off, y1Ptr, segCnt8, 1, 1, 0, 8, 0, 1);
        pipe_barrier(PIPE_V);
        vmul(d2All, tmpA0, tmpA0, segCnt8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(d2All, tmpA1, tmpA1, segCnt8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vcmpvs_le(maskAll, d2All, r2Val, segCnt8, 1, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vsel(selIdxF, jSeqLoc, maskAll, segCnt8, 1, 1, 1, 8, 0, 1, 1);
        pipe_barrier(PIPE_V);
        vcmin(minVal1, selIdxF, segCnt8, 1, 1, 8, ONLY_VALUE);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFULL);
        vmin(minVal, minVal, minVal1, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        off += wCnt;
    }
}

__aicore__ inline void RunResident2DF16B2K1(
    const __gm__ half *xGm, const __gm__ half *yGm,
    const __gm__ int64_t *ptrX, const __gm__ int64_t *ptrY,
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1,
    uint32_t N, uint32_t myY0, uint32_t myCnt, float r2Val)
{
    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    __ubuf__ float    *bigBuf    = reinterpret_cast<__ubuf__ float *>(ub + 0U);        // 32B
    __ubuf__ float    *negOneBuf = reinterpret_cast<__ubuf__ float *>(ub + 32U);       // 32B
    __ubuf__ float    *maxChk    = reinterpret_cast<__ubuf__ float *>(ub + 64U);       // 32B
    __ubuf__ float    *jSeqF     = reinterpret_cast<__ubuf__ float *>(ub + 512U);      // 768B (0 mod 512)
    __ubuf__ float    *jSeqLoc   = reinterpret_cast<__ubuf__ float *>(ub + 1280U);     // 256B
    __ubuf__ float    *qOrigF    = reinterpret_cast<__ubuf__ float *>(ub + 1536U);     // 256B (0 mod 512)
    __ubuf__ half     *yRawH     = reinterpret_cast<__ubuf__ half *>(ub + 1792U);      // 128B (up to 16x2 halfs)
    __ubuf__ half     *xRawH0    = reinterpret_cast<__ubuf__ half *>(ub + 2048U);      // 128B (first 32 pts = 128B)
    __ubuf__ half     *x0H       = reinterpret_cast<__ubuf__ half *>(ub + 2688U);      // 256B
    __ubuf__ half     *x1H       = reinterpret_cast<__ubuf__ half *>(ub + 2944U);      // 256B
    __ubuf__ half     *y0H       = reinterpret_cast<__ubuf__ half *>(ub + 3200U);      // 128B
    __ubuf__ half     *y1H       = reinterpret_cast<__ubuf__ half *>(ub + 3328U);      // 128B
    __ubuf__ float    *x0All     = reinterpret_cast<__ubuf__ float *>(ub + 3584U);     // 1024B (0 mod 512)
    __ubuf__ float    *x1All     = reinterpret_cast<__ubuf__ float *>(ub + 4608U);     // 1024B (0 mod 512)
    __ubuf__ float    *y0        = reinterpret_cast<__ubuf__ float *>(ub + 5632U);     // 256B (0 mod 512)
    __ubuf__ float    *y1        = reinterpret_cast<__ubuf__ float *>(ub + 5888U);     // 256B
    __ubuf__ float    *y0B       = reinterpret_cast<__ubuf__ float *>(ub + 6208U);     // 512B (64 mod 512, 16Q)
    __ubuf__ float    *y1B       = reinterpret_cast<__ubuf__ float *>(ub + 6720U);     // 512B (64 mod 512)
    __ubuf__ float    *tmpA0     = reinterpret_cast<__ubuf__ float *>(ub + 7424U);     // 4096B (256 mod 512)
    __ubuf__ float    *tmpA1     = reinterpret_cast<__ubuf__ float *>(ub + 11520U);    // 4096B (256 mod 512)
    __ubuf__ float    *d2All     = reinterpret_cast<__ubuf__ float *>(ub + 15872U);    // 4096B (0 mod 512)
    __ubuf__ uint8_t  *maskAll   = ub + 20224U;                                        // 512B (256 mod 512)
    __ubuf__ float    *selIdxF   = reinterpret_cast<__ubuf__ float *>(ub + 20992U);    // 4096B (0 mod 512)
    __ubuf__ float    *minVal    = reinterpret_cast<__ubuf__ float *>(ub + 25344U);    // 256B (256 mod 512)
    __ubuf__ uint8_t  *hitMask   = ub + 25856U;                                        // 64B
    __ubuf__ float    *loBothF   = reinterpret_cast<__ubuf__ float *>(ub + 26112U);    // 256B (0 mod 512)
    __ubuf__ int32_t  *loBothI32 = reinterpret_cast<__ubuf__ int32_t *>(ub + 26368U);  // 256B
    __ubuf__ int64_t  *outBoth0  = reinterpret_cast<__ubuf__ int64_t *>(ub + 26624U);  // 512B (0 mod 512, seg 0)
    __ubuf__ int64_t  *outBoth1  = reinterpret_cast<__ubuf__ int64_t *>(ub + 27136U);  // 512B (0 mod 512, seg 1)

    // Progressive first-hit MTE2: load narrow y slice (<=48B) + first 32 points of x (<=128B, 1-rep vreducev2 & vconv).
    const uint32_t preXCnt = (N <= 32U) ? N : 32U;
    copy_gm_to_ubuf_align_b8(yRawH,  const_cast<__gm__ half *>(yGm + static_cast<uint64_t>(myY0) * 2ULL), 0, 1, myCnt * 4U, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b8(xRawH0, const_cast<__gm__ half *>(xGm), 0, 1, preXCnt * 4U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    // Build jSeqF[0..31] + qOrigF while MTE2 is in flight.
    jSeqF[0] = 0.0f; jSeqF[1] = 1.0f; jSeqF[2] = 2.0f; jSeqF[3] = 3.0f;
    jSeqF[4] = 4.0f; jSeqF[5] = 5.0f; jSeqF[6] = 6.0f; jSeqF[7] = 7.0f;
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

    float f8 = 8.0f, f16 = 16.0f, zeroF = 0.0f;
    float bigF = 1e9f, negOneF = -1.0f, threshF = 1e8f;
    float myY0F = static_cast<float>(static_cast<int32_t>(myY0));
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFULL);
    vadds(jSeqF + 8U, jSeqF, f8, 1, 1, 1, 8, 8);
    vector_dup(bigBuf, bigF, 1, 1, 1, 8, 8);
    vector_dup(negOneBuf, negOneF, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(jSeqF + 16U, jSeqF, f16, 1, 1, 1, 8, 8);
    vadds(qOrigF, jSeqF, myY0F, 1, 1, 1, 8, 8);
    set_cmpmask(bigBuf);

    // Deinterleave & convert y and preloaded x[0..31] (all 1-rep ops) BEFORE scalar ptrX[1]/ptrY[1]!
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    const uint8_t repB = static_cast<uint8_t>((myCnt + 7U) >> 3);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(x0H), reinterpret_cast<__ubuf__ uint16_t *>(xRawH0), reinterpret_cast<__ubuf__ uint16_t *>(xRawH0), 1, 1, 1, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(x1H), reinterpret_cast<__ubuf__ uint16_t *>(xRawH0), reinterpret_cast<__ubuf__ uint16_t *>(xRawH0), 1, 1, 2, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(y0H), reinterpret_cast<__ubuf__ uint16_t *>(yRawH),  reinterpret_cast<__ubuf__ uint16_t *>(yRawH),  1, 1, 1, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(y1H), reinterpret_cast<__ubuf__ uint16_t *>(yRawH),  reinterpret_cast<__ubuf__ uint16_t *>(yRawH),  1, 1, 2, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f162f32(x0All, x0H, 1, 1, 1, 8, 4);
    vconv_f162f32(x1All, x1H, 1, 1, 1, 8, 4);
    vconv_f162f32(y0,    y0H, 1, 1, 1, 8, 4);
    vconv_f162f32(y1,    y1H, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y0B), reinterpret_cast<__ubuf__ uint32_t *>(y0), 1, 8, repB);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y1B), reinterpret_cast<__ubuf__ uint32_t *>(y1), 1, 8, repB);
    pipe_barrier(PIPE_V);

    // Overlapped scalar GM loads for batch boundaries
    const uint32_t px1  = static_cast<uint32_t>(ptrX[1]);
    const uint32_t py1  = static_cast<uint32_t>(ptrY[1]);
    const uint32_t myY1 = myY0 + myCnt;

    bool jFullInit = false;
    uint32_t curY = myY0;
    while (curY < myY1) {
        const bool inB0       = (curY < py1);
        const uint32_t segEnd = inB0 ? ((myY1 < py1) ? myY1 : py1) : myY1;
        const uint32_t segOff = curY - myY0;
        const uint32_t segCnt = segEnd - curY;
        const uint8_t  segCnt8 = static_cast<uint8_t>(segCnt);
        const uint32_t xStart = inB0 ? 0U : px1;
        const uint32_t xCnt   = inB0 ? px1 : (N - px1);

        if (segOff > 0U) {
            set_cmpmask(bigBuf);
            set_vector_mask(0ULL, 0xFFFFULL);
            float curYF = static_cast<float>(static_cast<int32_t>(curY));
            vadds(qOrigF, jSeqF, curYF, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }

        if (xCnt == 0U) {
            set_vector_mask(0ULL, 0xFFFFULL);
            vector_dup(minVal, bigF, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            const uint32_t minNeed = (xCnt <= 16U) ? xCnt : 16U;
            uint32_t w0 = 0U, xBase = 0U, xShift = 0U;
            __ubuf__ float *jPtr = jSeqF;

            if (xStart + minNeed <= preXCnt) {
                w0     = (xCnt <= (preXCnt - xStart)) ? xCnt : (preXCnt - xStart);
                xBase  = xStart & ~7U;
                xShift = xStart & 7U;
                jPtr   = jSeqF + xBase;
            } else {
                w0 = (xCnt <= 32U) ? xCnt : 32U;
                LoadRemoteWindow2DF16(xGm, ub, xStart, w0, segOff);
                jPtr = jSeqLoc;
            }

            // Round vector mask up to a full 16/32-lane 32B-aligned block mask; pad inactive lanes with bigF.
            const uint32_t span     = xShift + w0;
            const uint64_t m0       = ((1ULL << w0) - 1ULL) << xShift;
            const uint64_t fullMask = (span <= 16U) ? 0xFFFFULL : 0xFFFFFFFFULL;
            if (m0 != fullMask) {
                if (jPtr == jSeqLoc) {
                    set_vector_mask(0ULL, fullMask & ~m0);
                    vector_dup(jSeqLoc, bigF, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                } else {
                    set_vector_mask(0ULL, fullMask);
                    vector_dup(jSeqLoc, bigF, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, m0);
                    vadds(jSeqLoc, jPtr, zeroF, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    jPtr = jSeqLoc;
                }
            }

            __ubuf__ float *y0Ptr = y0B + segOff * 8U;
            __ubuf__ float *y1Ptr = y1B + segOff * 8U;
            set_vector_mask(0ULL, fullMask);
            vsub(tmpA0, x0All + xBase, y0Ptr, segCnt8, 1, 1, 0, 8, 0, 1);
            vsub(tmpA1, x1All + xBase, y1Ptr, segCnt8, 1, 1, 0, 8, 0, 1);
            pipe_barrier(PIPE_V);
            vmul(d2All, tmpA0, tmpA0, segCnt8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(d2All, tmpA1, tmpA1, segCnt8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vcmpvs_le(maskAll, d2All, r2Val, segCnt8, 1, 1, 1, 8);
            pipe_barrier(PIPE_V);
            vsel(selIdxF, jPtr, maskAll, segCnt8, 1, 1, 1, 8, 0, 1, 1);
            pipe_barrier(PIPE_V);
            vcmin(minVal, selIdxF, segCnt8, 1, 1, 8, ONLY_VALUE);
            pipe_barrier(PIPE_V);

            // Exact full-range cold fallback only if xCnt > w0 and any query missed in Stage 1.
            if (xCnt > w0) {
                set_vector_mask(0ULL, (1ULL << segCnt) - 1ULL);
                vcmax(maxChk, minVal, 1, 1, 1, 8, ONLY_VALUE);
                set_flag(PIPE_V, PIPE_S, EVENT_ID4);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
                if (maxChk[0] >= threshF) {
                    ScanRemaining2DF16(xGm, ub, xStart + w0, xCnt - w0, y0Ptr, y1Ptr, segCnt8, r2Val, jFullInit);
                }
            }
        }

        __ubuf__ int64_t *outCur = (segOff == 0U) ? outBoth0 : outBoth1;
        set_vector_mask(0ULL, 0xFFFFULL);
        vcmpvs_lt(hitMask, minVal, threshF, 1, 1, 1, 1, 8);
        set_cmpmask(negOneBuf);
        pipe_barrier(PIPE_V);
        vsel(loBothF,       minVal, hitMask, 1, 1, 1, 1, 8, 8, 8, 1);
        vsel(loBothF + 32U, qOrigF, hitMask, 1, 1, 1, 1, 8, 8, 8, 1);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_f322s32r(loBothI32, loBothF, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_s322s64(outCur,       loBothI32,       1, 1, 1, 8, 4);
        vconv_s322s64(outCur + 32U, loBothI32 + 32U, 1, 1, 1, 8, 4);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b8(outRow1 + curY, outCur,       0, 1, segCnt * 8U, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b8(outRow0 + curY, outCur + 32U, 0, 1, segCnt * 8U, 0, 0, 0, 0);
        curY = segEnd;
    }
}

#endif // RADIUS_RESIDENT_2D_F16_H
