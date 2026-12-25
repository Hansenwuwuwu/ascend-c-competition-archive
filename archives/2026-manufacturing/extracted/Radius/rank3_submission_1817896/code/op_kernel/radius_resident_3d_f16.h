// 3D Small-Scale UB-Resident Kernel (FP16, B=1, K=16)
#ifndef RADIUS_RESIDENT_3D_F16_H
#define RADIUS_RESIDENT_3D_F16_H

#include "kernel_operator.h"

using namespace AscendC;

__aicore__ inline void RunResident3DF16K16(
    const __gm__ half *xGm, const __gm__ half *yGm,
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1,
    uint32_t N, uint32_t myY0, uint32_t myCnt, float r2Val)
{
    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    const uint32_t repX    = (N + 63U) >> 6;
    const uint8_t  repX8   = static_cast<uint8_t>(repX);
    const uint8_t  repX16  = static_cast<uint8_t>((N + 127U) >> 7);
    const uint8_t  myCnt8  = static_cast<uint8_t>(myCnt);
    const uint32_t xStride = repX * 64U;
    const uint8_t  xStrBlk = static_cast<uint8_t>(repX * 8U);

    __ubuf__ uint32_t *gatherOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 0U);      // 1536B (384 u32, %256=0)
    __ubuf__ uint32_t *jSeq32    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 1600U);   // 1280B (%256=64)
    __ubuf__ int32_t  *qOrigUb   = reinterpret_cast<__ubuf__ int32_t *>(ub + 2944U);    // 256B  (%256=128)
    __ubuf__ half     *yRawH     = reinterpret_cast<__ubuf__ half *>(ub + 3328U);       // 256B  (%256=0)
    __ubuf__ half     *xRawH     = reinterpret_cast<__ubuf__ half *>(ub + 3584U);       // 2048B (%256=0)
    __ubuf__ half     *x0H       = reinterpret_cast<__ubuf__ half *>(ub + 5632U);       // 768B  (%256=0)
    __ubuf__ half     *x1H       = reinterpret_cast<__ubuf__ half *>(ub + 6400U);       // 768B  (%256=0)
    __ubuf__ half     *x2H       = reinterpret_cast<__ubuf__ half *>(ub + 7168U);       // 768B  (%256=0)
    __ubuf__ half     *y0H       = reinterpret_cast<__ubuf__ half *>(ub + 7936U);       // 256B  (%256=0)
    __ubuf__ half     *y1H       = reinterpret_cast<__ubuf__ half *>(ub + 8192U);       // 256B  (%256=0)
    __ubuf__ half     *y2H       = reinterpret_cast<__ubuf__ half *>(ub + 8448U);       // 256B  (%256=0)
    __ubuf__ float    *x0        = reinterpret_cast<__ubuf__ float *>(ub + 8704U);      // 1280B (%256=0)
    __ubuf__ float    *x1        = reinterpret_cast<__ubuf__ float *>(ub + 9984U);      // 1280B (%256=0)
    __ubuf__ float    *x2        = reinterpret_cast<__ubuf__ float *>(ub + 11264U);     // 1280B (%256=0)
    __ubuf__ float    *y0        = reinterpret_cast<__ubuf__ float *>(ub + 12544U);     // 256B  (%256=0)
    __ubuf__ float    *y1        = reinterpret_cast<__ubuf__ float *>(ub + 12800U);     // 256B  (%256=0)
    __ubuf__ float    *y2        = reinterpret_cast<__ubuf__ float *>(ub + 13056U);     // 256B  (%256=0)
    __ubuf__ float    *y0B       = reinterpret_cast<__ubuf__ float *>(ub + 13376U);     // 768B  (%256=64)
    __ubuf__ float    *y1B       = reinterpret_cast<__ubuf__ float *>(ub + 14144U);     // 768B  (%256=64)
    __ubuf__ float    *y2B       = reinterpret_cast<__ubuf__ float *>(ub + 14912U);     // 768B  (%256=64)
    __ubuf__ float    *tmpA0     = reinterpret_cast<__ubuf__ float *>(ub + 15744U);     // 30720B(%256=128)
    __ubuf__ float    *tmpA1     = reinterpret_cast<__ubuf__ float *>(ub + 46464U);     // 30720B(%256=128)
    __ubuf__ float    *tmpA2     = reinterpret_cast<__ubuf__ float *>(ub + 77184U);     // 30720B(%256=128)
    __ubuf__ float    *d2All     = reinterpret_cast<__ubuf__ float *>(ub + 108032U);    // 30720B(%256=0)
    __ubuf__ uint8_t  *maskAll   = ub + 138816U;                                        // 1536B (%256=64)
    __ubuf__ int32_t  *hitS32    = reinterpret_cast<__ubuf__ int32_t *>(ub + 140416U);  // 30720B(%256=128)
    __ubuf__ int32_t  *qOrigBuf  = reinterpret_cast<__ubuf__ int32_t *>(ub + 171328U);  // 2048B (%256=64)
    __ubuf__ int32_t  *hiBuf     = reinterpret_cast<__ubuf__ int32_t *>(ub + 173440U);  // 2048B (%256=128)
    __ubuf__ int32_t  *lo0Buf    = reinterpret_cast<__ubuf__ int32_t *>(ub + 175616U);  // 2048B (%256=0)
    __ubuf__ int64_t  *outBuf1   = reinterpret_cast<__ubuf__ int64_t *>(ub + 177792U);  // 4096B (%256=128)
    __ubuf__ int64_t  *outBuf0   = reinterpret_cast<__ubuf__ int64_t *>(ub + 182080U);  // 4096B (%256=64, ends 186176 < 196352)

    copy_gm_to_ubuf_align_b8(yRawH, const_cast<__gm__ half *>(yGm + static_cast<uint64_t>(myY0) * 3ULL), 0, 1, myCnt * 6U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf_align_b8(xRawH, const_cast<__gm__ half *>(xGm), 0, 1, N * 6U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    gatherOff[0]=0U;  gatherOff[1]=6U;  gatherOff[2]=12U; gatherOff[3]=18U;
    gatherOff[4]=24U; gatherOff[5]=30U; gatherOff[6]=36U; gatherOff[7]=42U;
    jSeq32[0]=0U; jSeq32[1]=1U; jSeq32[2]=2U; jSeq32[3]=3U;
    jSeq32[4]=4U; jSeq32[5]=5U; jSeq32[6]=6U; jSeq32[7]=7U;
    const int32_t y0i = static_cast<int32_t>(myY0);
    qOrigUb[0]=y0i+0; qOrigUb[1]=y0i+1; qOrigUb[2]=y0i+2; qOrigUb[3]=y0i+3;
    qOrigUb[4]=y0i+4; qOrigUb[5]=y0i+5; qOrigUb[6]=y0i+6; qOrigUb[7]=y0i+7;
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

    __ubuf__ int32_t *gI = reinterpret_cast<__ubuf__ int32_t *>(gatherOff);
    __ubuf__ int32_t *jI = reinterpret_cast<__ubuf__ int32_t *>(jSeq32);
    const uint8_t repB = static_cast<uint8_t>((myCnt + 7U) >> 3);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFULL);
    vadds(gI + 8U, gI, 48, 1, 1, 1, 8, 8);
    vadds(jI + 8U, jI, 8,  1, 1, 1, 8, 8);
    vadds(qOrigUb + 8U, qOrigUb, 8, 1, 1, 1, 8, 8);
    set_vector_mask(0ULL, 0xFFFFULL);
    vector_dup(hitS32, -1, myCnt8, 1, 1, xStrBlk, 0);
    pipe_barrier(PIPE_V);

    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(gI + 16U, gI, 96, 1, 1, 1, 8, 8);
    vadds(jI + 16U, jI, 16, 1, 1, 1, 8, 8);
    vadds(qOrigUb + 16U, qOrigUb, 16, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(gI + 32U, gI, 192, 1, 1, 1, 8, 8);
    vadds(jI + 32U, jI, 32,  1, 1, 1, 8, 8);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qOrigBuf),      reinterpret_cast<__ubuf__ uint32_t *>(qOrigUb), 2, 16, repB);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qOrigBuf + 8U), reinterpret_cast<__ubuf__ uint32_t *>(qOrigUb), 2, 16, repB);
    pipe_barrier(PIPE_V);

    // Build remaining gatherOff/jSeq32 (including safe zero guard for odd repX so 128-lane u16 vgather never reads OOB!)
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    for (uint32_t r = 1U; r < repX; ++r) {
        vadds(gI + r * 64U, gI, static_cast<int32_t>(r * 384U), 1, 1, 1, 8, 8);
        vadds(jI + r * 64U, jI, static_cast<int32_t>(r * 64U),  1, 1, 1, 8, 8);
    }
    if ((repX & 1U) != 0U) {
        vector_dup(gI + repX * 64U, 0, 1, 1, 1, 8, 8);
    }

    // Complete y gather + f16->f32 + vbrcb while xRawH finishes MTE2!
    const uint32_t yBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(yRawH));
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vgather(reinterpret_cast<__ubuf__ uint16_t *>(y0H), gatherOff, yBaseU + 0U, 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint16_t *>(y1H), gatherOff, yBaseU + 2U, 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint16_t *>(y2H), gatherOff, yBaseU + 4U, 8, 1);
    pipe_barrier(PIPE_V);

    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vconv_f162f32(y0, y0H, 1, 1, 1, 8, 4);
    vconv_f162f32(y1, y1H, 1, 1, 1, 8, 4);
    vconv_f162f32(y2, y2H, 1, 1, 1, 8, 4);

    // Now gather x (u16, 128 lanes/repeat) in parallel with y0/1/2 f16->f32!
    const uint32_t xBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(xRawH));
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vgather(reinterpret_cast<__ubuf__ uint16_t *>(x0H), gatherOff, xBaseU + 0U, 8, repX16);
    vgather(reinterpret_cast<__ubuf__ uint16_t *>(x1H), gatherOff, xBaseU + 2U, 8, repX16);
    vgather(reinterpret_cast<__ubuf__ uint16_t *>(x2H), gatherOff, xBaseU + 4U, 8, repX16);
    pipe_barrier(PIPE_V);

    // Overlap vbrcb(y0B/1B/2B) with vconv_f162f32(x0/1/2) -> 1 SINGLE barrier before vsub!
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y0B), reinterpret_cast<__ubuf__ uint32_t *>(y0), 1, 8, repB);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y1B), reinterpret_cast<__ubuf__ uint32_t *>(y1), 1, 8, repB);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y2B), reinterpret_cast<__ubuf__ uint32_t *>(y2), 1, 8, repB);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vconv_f162f32(x0, x0H, repX8, 1, 1, 8, 4);
    vconv_f162f32(x1, x1H, repX8, 1, 1, 8, 4);
    vconv_f162f32(x2, x2H, repX8, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    const uint8_t totRep = static_cast<uint8_t>(myCnt * repX);
    for (uint32_t r = 0U; r < repX; ++r) {
        vsub(tmpA0 + r * 64U, x0 + r * 64U, y0B, myCnt8, 1, 1, 0, xStrBlk, 0, 1);
    }
    for (uint32_t r = 0U; r < repX; ++r) {
        vsub(tmpA1 + r * 64U, x1 + r * 64U, y1B, myCnt8, 1, 1, 0, xStrBlk, 0, 1);
    }
    for (uint32_t r = 0U; r < repX; ++r) {
        vsub(tmpA2 + r * 64U, x2 + r * 64U, y2B, myCnt8, 1, 1, 0, xStrBlk, 0, 1);
    }
    if (totRep < 24U) pipe_barrier(PIPE_V);
    vmul(d2All, tmpA0, tmpA0, totRep, 1, 1, 1, 8, 8, 8);
    if (totRep < 24U) pipe_barrier(PIPE_V);
    vmla(d2All, tmpA1, tmpA1, totRep, 1, 1, 1, 8, 8, 8);
    if (totRep < 24U) pipe_barrier(PIPE_V);
    vmla(d2All, tmpA2, tmpA2, totRep, 1, 1, 1, 8, 8, 8);
    if (totRep < 24U) pipe_barrier(PIPE_V);

    for (uint32_t q = 0U; q < myCnt; ++q) {
        vcmpvs_le(maskAll + q * 64U, d2All + q * xStride, r2Val, repX8, 1, 1, 1, 8);
    }
    if (totRep < 24U) pipe_barrier(PIPE_V);
    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(N));
    for (uint32_t q = 0U; q < myCnt; ++q) {
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(hitS32 + q * xStride), jSeq32,
                  reinterpret_cast<__ubuf__ uint32_t *>(maskAll + q * 64U), 1, 1, 0, 8, 0);
    }
    pipe_barrier(PIPE_V);

    const uint32_t totSlots = myCnt * 16U;
    const uint8_t repAll = static_cast<uint8_t>((totSlots + 63U) >> 6);
    const uint8_t repS64 = static_cast<uint8_t>((totSlots + 31U) >> 5);
    const uint64_t gmStart = static_cast<uint64_t>(myY0) * 16ULL;
    const uint16_t outBlks = static_cast<uint16_t>(myCnt * 4U);

    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFULL);
    vconv_s322s64(outBuf1, hitS32, myCnt8, 1, 1, 4, xStrBlk);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(outRow1 + gmStart, outBuf1, 0, 1, outBlks, 0, 0);

    vmins(hiBuf, hitS32, static_cast<int32_t>(0), myCnt8, 1, 1, 2, xStrBlk);
    pipe_barrier(PIPE_V);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vor(reinterpret_cast<__ubuf__ int16_t *>(lo0Buf), reinterpret_cast<__ubuf__ int16_t *>(qOrigBuf), reinterpret_cast<__ubuf__ int16_t *>(hiBuf), repAll, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vconv_s322s64(outBuf0, lo0Buf, repS64, 1, 1, 8, 4);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(outRow0 + gmStart, outBuf0, 0, 1, outBlks, 0, 0);
}

#endif // RADIUS_RESIDENT_3D_F16_H
