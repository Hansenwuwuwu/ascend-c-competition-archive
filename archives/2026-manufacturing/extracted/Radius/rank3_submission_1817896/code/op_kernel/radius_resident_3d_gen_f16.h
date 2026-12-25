// 3D Single-Batch UB-Resident Kernel (FP16, B=1, N<=1024, M<=512, 1<=K<=16, ignoreSame=0)
#ifndef RADIUS_RESIDENT_3D_GEN_F16_H
#define RADIUS_RESIDENT_3D_GEN_F16_H

#include "kernel_operator.h"

using namespace AscendC;

template <typename DT_X>
__aicore__ inline void RunResident3DF16Gen(
    const __gm__ DT_X *xGm,
    const __gm__ DT_X *yGm,
    __gm__ int64_t *outRow0,
    __gm__ int64_t *outRow1,
    uint32_t N,
    uint32_t maxNb,
    uint32_t ignoreSame,
    uint32_t myY0,
    uint32_t myCnt,
    float r2Val)
{
    if (myCnt == 0U || N == 0U || maxNb == 0U) return;

    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    const uint32_t repX    = (N + 63U) >> 6;
    const uint8_t  repX8   = static_cast<uint8_t>(repX);
    const uint8_t  repX16  = static_cast<uint8_t>((N + 127U) >> 7);
    const uint32_t xStride = repX * 64U;
    const uint8_t  xStrBlk = static_cast<uint8_t>(repX * 8U);
    const uint32_t qTile   = (repX <= 15U) ? 16U : 8U;

    // UB layout (total 187392 B < 196352 B, all key buffers 256B-aligned)
    __ubuf__ uint32_t *gatherOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 0U);       // 4096 B (1024 u32)
    __ubuf__ uint32_t *jSeq32    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 4096U);    // 4096 B (1024 u32)
    __ubuf__ half     *xRawH     = reinterpret_cast<__ubuf__ half *>(ub + 8192U);        // 6144 B (1024*3 half)
    __ubuf__ half     *yRawH     = reinterpret_cast<__ubuf__ half *>(ub + 14336U);       // 256 B  (32*3 half)
    __ubuf__ half     *x0H       = reinterpret_cast<__ubuf__ half *>(ub + 14592U);       // 2048 B
    __ubuf__ half     *x1H       = reinterpret_cast<__ubuf__ half *>(ub + 16640U);       // 2048 B
    __ubuf__ half     *x2H       = reinterpret_cast<__ubuf__ half *>(ub + 18688U);       // 2048 B
    __ubuf__ half     *y0H       = reinterpret_cast<__ubuf__ half *>(ub + 20736U);       // 256 B
    __ubuf__ half     *y1H       = reinterpret_cast<__ubuf__ half *>(ub + 20992U);       // 256 B
    __ubuf__ half     *y2H       = reinterpret_cast<__ubuf__ half *>(ub + 21248U);       // 256 B
    __ubuf__ float    *x0        = reinterpret_cast<__ubuf__ float *>(ub + 21504U);      // 4096 B
    __ubuf__ float    *x1        = reinterpret_cast<__ubuf__ float *>(ub + 25600U);      // 4096 B
    __ubuf__ float    *x2        = reinterpret_cast<__ubuf__ float *>(ub + 29696U);      // 4096 B
    __ubuf__ float    *y0        = reinterpret_cast<__ubuf__ float *>(ub + 33792U);      // 256 B
    __ubuf__ float    *y1        = reinterpret_cast<__ubuf__ float *>(ub + 34048U);      // 256 B
    __ubuf__ float    *y2        = reinterpret_cast<__ubuf__ float *>(ub + 34304U);      // 256 B
    __ubuf__ float    *y0B       = reinterpret_cast<__ubuf__ float *>(ub + 34560U);      // 1024 B (32*8 f32)
    __ubuf__ float    *y1B       = reinterpret_cast<__ubuf__ float *>(ub + 35584U);      // 1024 B
    __ubuf__ float    *y2B       = reinterpret_cast<__ubuf__ float *>(ub + 36608U);      // 1024 B
    __ubuf__ uint8_t  *maskAll   = ub + 37632U;                                          // 2048 B (16*128 B)
    __ubuf__ int32_t  *lo0Buf    = reinterpret_cast<__ubuf__ int32_t *>(ub + 39680U);    // 2048 B (512 i32)
    __ubuf__ int32_t  *lo1Buf    = reinterpret_cast<__ubuf__ int32_t *>(ub + 41728U);    // 2048 B (512 i32)
    __ubuf__ int32_t  *hiBuf     = reinterpret_cast<__ubuf__ int32_t *>(ub + 43776U);    // 2048 B (512 i32)
    __ubuf__ int64_t  *outBuf0   = reinterpret_cast<__ubuf__ int64_t *>(ub + 45824U);    // 4096 B (512 i64)
    __ubuf__ int64_t  *outBuf1   = reinterpret_cast<__ubuf__ int64_t *>(ub + 49920U);    // 4096 B (512 i64)
    __ubuf__ int32_t  *qOrigUb   = reinterpret_cast<__ubuf__ int32_t *>(ub + 54016U);    // 256 B  (32 i32)
    __ubuf__ int32_t  *qOrigBuf  = reinterpret_cast<__ubuf__ int32_t *>(ub + 54272U);    // 1024 B (16*16 i32)
    __ubuf__ float    *tmpA0     = reinterpret_cast<__ubuf__ float *>(ub + 56320U);      // 65536 B (also hitS32)
    __ubuf__ int32_t  *hitS32    = reinterpret_cast<__ubuf__ int32_t *>(ub + 56320U);    // 65536 B
    __ubuf__ float    *d2All     = reinterpret_cast<__ubuf__ float *>(ub + 122112U);     // 65536 B -> 187392

    __ubuf__ float *xRawF = reinterpret_cast<__ubuf__ float *>(ub + 8192U);   // 12288 B (1024*3 f32)
    __ubuf__ float *yRawF = reinterpret_cast<__ubuf__ float *>(ub + 20480U);  // 384 B (32*3 f32 < 21504)
    if constexpr (sizeof(DT_X) == 2U) {
        copy_gm_to_ubuf_align_b8(xRawH, const_cast<__gm__ half *>(xGm), 0, 1, N * 6U, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b8(xRawF, const_cast<__gm__ float *>(xGm), 0, 1, N * 12U, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    const uint32_t repXInit = (sizeof(DT_X) == 2U) ? (static_cast<uint32_t>(repX16) << 1) : repX;
    FastInitSeqVec(jSeq32, repXInit, 1U, 0U);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vmuls(reinterpret_cast<__ubuf__ int32_t *>(gatherOff),
          reinterpret_cast<__ubuf__ int32_t *>(jSeq32), (sizeof(DT_X) == 2U) ? 6 : 12,
          static_cast<uint8_t>(repXInit), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if constexpr (sizeof(DT_X) == 2U) {
        const uint32_t xBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(xRawH));
        set_vector_mask(~0ULL, ~0ULL);
        vgather(reinterpret_cast<__ubuf__ uint16_t *>(x0H), gatherOff, xBaseU + 0U, 8, repX16);
        vgather(reinterpret_cast<__ubuf__ uint16_t *>(x1H), gatherOff, xBaseU + 2U, 8, repX16);
        vgather(reinterpret_cast<__ubuf__ uint16_t *>(x2H), gatherOff, xBaseU + 4U, 8, repX16);
        pipe_barrier(PIPE_V);
        vconv_f162f32(x0, x0H, repX8, 1, 1, 8, 4);
        vconv_f162f32(x1, x1H, repX8, 1, 1, 8, 4);
        vconv_f162f32(x2, x2H, repX8, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
    } else {
        const uint32_t xBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(xRawF));
        set_vector_mask(~0ULL, ~0ULL);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(x0), gatherOff, xBaseU + 0U, 8, repX8);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(x1), gatherOff, xBaseU + 4U, 8, repX8);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(x2), gatherOff, xBaseU + 8U, 8, repX8);
        pipe_barrier(PIPE_V);
    }

    bool mte3Busy = false;
    for (uint32_t qb = 0U; qb < myCnt; qb += qTile) {
        const uint32_t qCnt   = ((myCnt - qb) < qTile) ? (myCnt - qb) : qTile;
        const uint8_t  qCnt8  = static_cast<uint8_t>(qCnt);
        const uint8_t  repB   = static_cast<uint8_t>((qCnt + 7U) >> 3);
        const uint8_t  totRep = static_cast<uint8_t>(qCnt * repX);

        if (qb > 0U) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        }
        if constexpr (sizeof(DT_X) == 2U) {
            copy_gm_to_ubuf_align_b8(yRawH, const_cast<__gm__ half *>(yGm + static_cast<uint64_t>(myY0 + qb) * 3ULL),
                                     0, 1, qCnt * 6U, 0, 0, 0, 0);
        } else {
            copy_gm_to_ubuf_align_b8(yRawF, const_cast<__gm__ float *>(yGm + static_cast<uint64_t>(myY0 + qb) * 3ULL),
                                     0, 1, qCnt * 12U, 0, 0, 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        if (maxNb == 8U) {
            set_mask_norm(); set_vector_mask(0ULL, 0xFFFFULL);
            vadds(qOrigUb, reinterpret_cast<__ubuf__ int32_t *>(jSeq32), static_cast<int32_t>(myY0 + qb), 1, 1, 1, 8, 8);
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        set_mask_norm();
        if constexpr (sizeof(DT_X) == 2U) {
            const uint32_t yBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(yRawH));
            set_vector_mask(0ULL, 0xFFFFULL);
            vgather(reinterpret_cast<__ubuf__ uint16_t *>(y0H), gatherOff, yBaseU + 0U, 8, 1);
            vgather(reinterpret_cast<__ubuf__ uint16_t *>(y1H), gatherOff, yBaseU + 2U, 8, 1);
            vgather(reinterpret_cast<__ubuf__ uint16_t *>(y2H), gatherOff, yBaseU + 4U, 8, 1);
            pipe_barrier(PIPE_V);
            vconv_f162f32(y0, y0H, 1, 1, 1, 8, 4);
            vconv_f162f32(y1, y1H, 1, 1, 1, 8, 4);
            vconv_f162f32(y2, y2H, 1, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
        } else {
            const uint32_t yBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(yRawF));
            set_vector_mask(0ULL, 0xFFFFULL);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(y0), gatherOff, yBaseU + 0U, 8, 1);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(y1), gatherOff, yBaseU + 4U, 8, 1);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(y2), gatherOff, yBaseU + 8U, 8, 1);
            pipe_barrier(PIPE_V);
        }
        set_vector_mask(~0ULL, ~0ULL);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y0B), reinterpret_cast<__ubuf__ uint32_t *>(y0), 1, 8, repB);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y1B), reinterpret_cast<__ubuf__ uint32_t *>(y1), 1, 8, repB);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y2B), reinterpret_cast<__ubuf__ uint32_t *>(y2), 1, 8, repB);
        pipe_barrier(PIPE_V);
        __ubuf__ float *y0Bp  = y0B;
        __ubuf__ float *y1Bp  = y1B;
        __ubuf__ float *y2Bp  = y2B;

        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        for (uint32_t r = 0U; r < repX; ++r) {
            vsub(tmpA0 + r * 64U, x0 + r * 64U, y0Bp, qCnt8, 1, 1, 0, xStrBlk, 0, 1);
        }
        pipe_barrier(PIPE_V);
        vmul(d2All, tmpA0, tmpA0, totRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        for (uint32_t r = 0U; r < repX; ++r) {
            vsub(tmpA0 + r * 64U, x1 + r * 64U, y1Bp, qCnt8, 1, 1, 0, xStrBlk, 0, 1);
        }
        pipe_barrier(PIPE_V);
        vmla(d2All, tmpA0, tmpA0, totRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        for (uint32_t r = 0U; r < repX; ++r) {
            vsub(tmpA0 + r * 64U, x2 + r * 64U, y2Bp, qCnt8, 1, 1, 0, xStrBlk, 0, 1);
        }
        pipe_barrier(PIPE_V);
        vmla(d2All, tmpA0, tmpA0, totRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        for (uint32_t q = 0U; q < qCnt; ++q) {
            vcmpvs_le(maskAll + q * 128U, d2All + q * xStride, r2Val, repX8, 1, 1, 1, 8);
        }
        if (ignoreSame != 0U) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            for (uint32_t q = 0U; q < qCnt; ++q) {
                const uint32_t origQ = myY0 + qb + q;
                if (origQ < N) {
                    maskAll[q * 128U + (origQ >> 3)] &= static_cast<uint8_t>(~(1U << (origQ & 7U)));
                }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }
        // Pre-fill first maxNb (<=32) slots of each row in hitS32 (=tmpA0) with -1.
        const uint64_t kFillMask = (maxNb >= 32U) ? 0xFFFFFFFFULL : ((1ULL << maxNb) - 1ULL);
        set_vector_mask(0ULL, kFillMask);
        vector_dup(hitS32, static_cast<int32_t>(-1), qCnt8, 1, 1, xStrBlk, 0);
        pipe_barrier(PIPE_V);

        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(N));
        for (uint32_t q = 0U; q < qCnt; ++q) {
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(hitS32 + q * xStride), jSeq32,
                      reinterpret_cast<__ubuf__ uint32_t *>(maskAll + q * 128U), 1, 1, 0, 8, 0);
        }
        set_mask_norm();
        pipe_barrier(PIPE_V);

        if (mte3Busy) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            mte3Busy = false;
        }

        const uint64_t gmStart = static_cast<uint64_t>(myY0 + qb) * static_cast<uint64_t>(maxNb);
        const uint32_t totSlots = qCnt * maxNb;

        if (maxNb == 8U) {
            const uint8_t repBT = static_cast<uint8_t>((qCnt + 7U) >> 3);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qOrigBuf),
                  reinterpret_cast<__ubuf__ uint32_t *>(qOrigUb), 1, 8, repBT);
            set_vector_mask(0ULL, 0xFFULL);
            vconv_s322s64(outBuf1, hitS32, qCnt8, 1, 1, 2, xStrBlk);
            vmins(hiBuf, hitS32, static_cast<int32_t>(0), qCnt8, 1, 1, 1, xStrBlk);
            pipe_barrier(PIPE_V);
            set_vector_mask(~0ULL, ~0ULL);
            vor(reinterpret_cast<__ubuf__ int16_t *>(lo0Buf),
                reinterpret_cast<__ubuf__ int16_t *>(qOrigBuf),
                reinterpret_cast<__ubuf__ int16_t *>(hiBuf),
                static_cast<uint8_t>((totSlots + 63U) >> 6), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vconv_s322s64(outBuf0, lo0Buf, static_cast<uint8_t>((totSlots + 31U) >> 5), 1, 1, 8, 4);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            const uint16_t outBlks = static_cast<uint16_t>(qCnt * 2U);
            copy_ubuf_to_gm(outRow1 + gmStart, outBuf1, 0, 1, outBlks, 0, 0);
            copy_ubuf_to_gm(outRow0 + gmStart, outBuf0, 0, 1, outBlks, 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            mte3Busy = true;
        } else {
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            for (uint32_t q = 0U; q < qCnt; ++q) {
                const int32_t qi = static_cast<int32_t>(myY0 + qb + q);
                const uint32_t rBase = q * xStride;
                const uint32_t oBase = q * maxNb;
                for (uint32_t k = 0U; k < maxNb; ++k) {
                    const int32_t hj = hitS32[rBase + k];
                    lo1Buf[oBase + k] = hj;
                    lo0Buf[oBase + k] = (hj >= 0) ? qi : -1;
                }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            const uint8_t repS64 = static_cast<uint8_t>((totSlots + 31U) >> 5);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vconv_s322s64(outBuf0, lo0Buf, repS64, 1, 1, 8, 4);
            vconv_s322s64(outBuf1, lo1Buf, repS64, 1, 1, 8, 4);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            if ((totSlots & 3U) == 0U) {
                const uint16_t outBlks = static_cast<uint16_t>(totSlots >> 2);
                copy_ubuf_to_gm(outRow0 + gmStart, outBuf0, 0, 1, outBlks, 0, 0);
                copy_ubuf_to_gm(outRow1 + gmStart, outBuf1, 0, 1, outBlks, 0, 0);
            } else {
                const uint32_t outBytes = totSlots * 8U;
                copy_ubuf_to_gm_align_b8(outRow0 + gmStart, outBuf0, 0, 1, outBytes, 0, 0, 0, 0);
                copy_ubuf_to_gm_align_b8(outRow1 + gmStart, outBuf1, 0, 1, outBytes, 0, 0, 0, 0);
            }
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            mte3Busy = true;
        }
    }
    if (mte3Busy) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
}

#endif // RADIUS_RESIDENT_3D_GEN_F16_H
