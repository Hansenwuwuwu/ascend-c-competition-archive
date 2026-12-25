#include "kernel_operator.h"
#include "radius_tiling.h"
#include "tiling_key_radius.h"

namespace {
constexpr uint32_t X_BLK = 1024U;
constexpr uint32_t Q_BLK = 32U;
constexpr uint32_t OUT_CAP = 64U;
constexpr uint32_t NEG_BUF_LEN = 256U;
constexpr uint32_t PTR_CACHE_MAX = 512U;

constexpr uint32_t GRID_CHUNK = 512U;
constexpr uint32_t INUB_PACK16_CAP = 1792U;
constexpr uint32_t GRID_Q_BLK = 16U;

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }
__aicore__ inline uint32_t MaxU32(uint32_t a, uint32_t b) { return (a > b) ? a : b; }
__aicore__ inline uint64_t Align512U64(uint64_t v) { return (v + 511ULL) & ~511ULL; }

__aicore__ inline void FastInitSeqVec(__ubuf__ uint32_t *dst, uint32_t repCount, uint32_t stride, uint32_t initBias = 0U) {
    dst[0] = initBias;
    dst[1] = initBias + stride;
    dst[2] = initBias + stride * 2U;
    dst[3] = initBias + stride * 3U;
    dst[4] = initBias + stride * 4U;
    dst[5] = initBias + stride * 5U;
    dst[6] = initBias + stride * 6U;
    dst[7] = initBias + stride * 7U;
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    __ubuf__ int32_t *dI32 = reinterpret_cast<__ubuf__ int32_t *>(dst);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFULL);
    vadds(dI32 + 8U,  dI32, static_cast<int32_t>(8U  * stride), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(dI32 + 16U, dI32, static_cast<int32_t>(16U * stride), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(dI32 + 32U, dI32, static_cast<int32_t>(32U * stride), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    uint32_t built = 1U;
    while (built < repCount) {
        const uint32_t take = MinU32(built, repCount - built);
        vadds(dI32 + built * 64U, dI32, static_cast<int32_t>(built * 64U * stride), static_cast<uint8_t>(take), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        built += take;
    }
}

__aicore__ inline void FastInitInterleaveOff(__ubuf__ uint32_t *interOff, uint32_t repU32, uint32_t hiBiasBytes) {
    interOff[0] = 0U;  interOff[1] = hiBiasBytes + 0U;
    interOff[2] = 4U;  interOff[3] = hiBiasBytes + 4U;
    interOff[4] = 8U;  interOff[5] = hiBiasBytes + 8U;
    interOff[6] = 12U; interOff[7] = hiBiasBytes + 12U;
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    __ubuf__ int32_t *iI32 = reinterpret_cast<__ubuf__ int32_t *>(interOff);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFULL);
    vadds(iI32 + 8U,  iI32, 16, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(iI32 + 16U, iI32, 32, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(iI32 + 32U, iI32, 64, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    uint32_t built = 1U;
    while (built < repU32) {
        const uint32_t take = MinU32(built, repU32 - built);
        vadds(iI32 + built * 64U, iI32, static_cast<int32_t>(built * 128U), static_cast<uint8_t>(take), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        built += take;
    }
}

__aicore__ inline void FastInitTranspose16Off512(__ubuf__ uint32_t *transOff, uint32_t arrayStrideBytes = 2048U) {
    transOff[0] = 0U; transOff[1] = arrayStrideBytes;      transOff[2] = arrayStrideBytes * 2U;      transOff[3] = arrayStrideBytes * 3U;
    transOff[4] = 4U; transOff[5] = arrayStrideBytes + 4U; transOff[6] = arrayStrideBytes * 2U + 4U; transOff[7] = arrayStrideBytes * 3U + 4U;
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    __ubuf__ int32_t *tI32 = reinterpret_cast<__ubuf__ int32_t *>(transOff);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFULL);
    vadds(tI32 + 8U,  tI32, 8,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(tI32 + 16U, tI32, 16, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(tI32 + 32U, tI32, 32, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    for (uint32_t built = 1U; built < 32U; built <<= 1) {
        vadds(tI32 + built * 64U, tI32, static_cast<int32_t>(built * 64U), static_cast<uint8_t>(built), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void FastInitTranspose32Off512(__ubuf__ uint32_t *transOff, uint32_t arrayStrideBytes = 2048U) {
    transOff[0] = 0U; transOff[1] = arrayStrideBytes; transOff[2] = arrayStrideBytes * 2U; transOff[3] = arrayStrideBytes * 3U;
    transOff[4] = 0U; transOff[5] = 0U;               transOff[6] = 0U;                     transOff[7] = 0U;
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    __ubuf__ int32_t *tI32 = reinterpret_cast<__ubuf__ int32_t *>(transOff);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFULL);
    vadds(tI32 + 8U,  tI32, 4,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(tI32 + 16U, tI32, 8,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(tI32 + 32U, tI32, 16, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    for (uint32_t built = 1U; built < 64U; built <<= 1) {
        vadds(tI32 + built * 64U, tI32, static_cast<int32_t>(built * 32U), static_cast<uint8_t>(built), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline int64_t ReadGmI64Coherent(const __gm__ int64_t *gmPtr, __ubuf__ int64_t *ubTmp) {
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID3); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);
    copy_gm_to_ubuf_align_b8(ubTmp, const_cast<__gm__ int64_t *>(gmPtr), 0, 1, 8U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    return ubTmp[0];
}

__aicore__ inline void FlushPairSlice(
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1,
    uint64_t slotOff, uint32_t count,
    __ubuf__ int64_t *buf0, __ubuf__ int64_t *buf1)
{
    if (count == 0U) return;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    const uint32_t bytes = count * 8U;
    copy_ubuf_to_gm_align_b8(outRow0 + slotOff, buf0, 0, 1, bytes, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b8(outRow1 + slotOff, buf1, 0, 1, bytes, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

__aicore__ inline void FillNegOneRange(
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1,
    uint64_t slotStart, uint64_t totalCount,
    __ubuf__ int64_t *negBuf)
{
    uint64_t done = 0ULL;
    while (done < totalCount) {
        const uint32_t chunk = (totalCount - done > NEG_BUF_LEN)
                                   ? NEG_BUF_LEN
                                   : static_cast<uint32_t>(totalCount - done);
        const uint32_t bytes = chunk * 8U;
        copy_ubuf_to_gm_align_b8(outRow0 + slotStart + done, negBuf, 0, 1, bytes, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b8(outRow1 + slotStart + done, negBuf, 0, 1, bytes, 0, 0, 0, 0);
        done += chunk;
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
}

__aicore__ inline void HardwareSortPerm(
    uint32_t curN,
    __ubuf__ float *keyF32,
    __ubuf__ uint32_t *payloadOff,
    __ubuf__ uint32_t *extractOff,
    __ubuf__ float *propA,
    __ubuf__ float *propB,
    __ubuf__ uint32_t *permOff)
{
    const uint8_t repX = static_cast<uint8_t>((curN + 63U) >> 6);
    uint32_t padN = 1536U;
    if (curN <= 64U) padN = 64U;
    else if (curN <= 128U) padN = 128U;
    else if (curN <= 256U) padN = 256U;
    else if (curN <= 384U) padN = 384U;
    else if (curN <= 512U) padN = 512U;
    else if (curN <= 768U) padN = 768U;
    else if (curN <= 1024U) padN = 1024U;

    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    const uint32_t tail = curN & 63U;
    if (tail != 0U) {
        const uint64_t tailMask = ~((1ULL << tail) - 1ULL);
        set_vector_mask(0ULL, tailMask);
        vector_dup(keyF32 + (curN & ~63U), -1.0e30f, 1, 1, 1, 8, 8);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    const uint32_t repXEnd = static_cast<uint32_t>(repX) * 64U;
    if (repXEnd < padN) {
        const uint8_t repRest = static_cast<uint8_t>((padN - repXEnd) >> 6);
        vector_dup(keyF32 + repXEnd, -1.0e30f, repRest, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);

    const uint8_t nBlk32 = static_cast<uint8_t>(padN >> 5);
    vbitsort(propA, keyF32, payloadOff, nBlk32);
    pipe_barrier(PIPE_V);

    __ubuf__ float *finalProp = propA;
    if (padN == 64U) {
        __ubuf__ float *a[4] = {propA, propA + 64U, propA, propA};
        vmrgsort4(propB, a, 32ULL | (32ULL << 16), 1ULL | (0x3ULL << 8));
        pipe_barrier(PIPE_V); finalProp = propB;
    } else if (padN == 128U) {
        __ubuf__ float *a[4] = {propA, propA + 64U, propA + 128U, propA + 192U};
        vmrgsort4(propB, a, 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48), 1ULL | (0xFULL << 8));
        pipe_barrier(PIPE_V); finalProp = propB;
    } else if (padN == 256U) {
        __ubuf__ float *a1[4] = {propA, propA + 64U, propA + 128U, propA + 192U};
        vmrgsort4(propB, a1, 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48), 2ULL | (0xFULL << 8));
        pipe_barrier(PIPE_V);
        __ubuf__ float *a2[4] = {propB, propB + 256U, propB, propB};
        vmrgsort4(propA, a2, 128ULL | (128ULL << 16), 1ULL | (0x3ULL << 8));
        pipe_barrier(PIPE_V); finalProp = propA;
    } else if (padN == 384U) {
        __ubuf__ float *a1[4] = {propA, propA + 64U, propA + 128U, propA + 192U};
        vmrgsort4(propB, a1, 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48), 3ULL | (0xFULL << 8));
        pipe_barrier(PIPE_V);
        __ubuf__ float *a2[4] = {propB, propB + 256U, propB + 512U, propB};
        vmrgsort4(propA, a2, 128ULL | (128ULL << 16) | (128ULL << 32), 1ULL | (0x7ULL << 8));
        pipe_barrier(PIPE_V); finalProp = propA;
    } else if (padN == 512U) {
        __ubuf__ float *a1[4] = {propA, propA + 64U, propA + 128U, propA + 192U};
        vmrgsort4(propB, a1, 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48), 4ULL | (0xFULL << 8));
        pipe_barrier(PIPE_V);
        __ubuf__ float *a2[4] = {propB, propB + 256U, propB + 512U, propB + 768U};
        vmrgsort4(propA, a2, 128ULL | (128ULL << 16) | (128ULL << 32) | (128ULL << 48), 1ULL | (0xFULL << 8));
        pipe_barrier(PIPE_V); finalProp = propA;
    } else if (padN == 768U) {
        __ubuf__ float *a1[4] = {propA, propA + 64U, propA + 128U, propA + 192U};
        vmrgsort4(propB, a1, 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48), 6ULL | (0xFULL << 8));
        pipe_barrier(PIPE_V);
        __ubuf__ float *a2a[4] = {propB, propB + 256U, propB + 512U, propB + 768U};
        vmrgsort4(propA, a2a, 128ULL | (128ULL << 16) | (128ULL << 32) | (128ULL << 48), 1ULL | (0xFULL << 8));
        __ubuf__ float *a2b[4] = {propB + 1024U, propB + 1280U, propB, propB};
        vmrgsort4(propA + 1024U, a2b, 128ULL | (128ULL << 16), 1ULL | (0x3ULL << 8));
        pipe_barrier(PIPE_V);
        __ubuf__ float *a3[4] = {propA, propA + 1024U, propA, propA};
        vmrgsort4(propB, a3, 512ULL | (256ULL << 16), 1ULL | (0x3ULL << 8));
        pipe_barrier(PIPE_V); finalProp = propB;
    } else if (padN == 1024U) {
        __ubuf__ float *a1[4] = {propA, propA + 64U, propA + 128U, propA + 192U};
        vmrgsort4(propB, a1, 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48), 8ULL | (0xFULL << 8));
        pipe_barrier(PIPE_V);
        __ubuf__ float *a2[4] = {propB, propB + 256U, propB + 512U, propB + 768U};
        vmrgsort4(propA, a2, 128ULL | (128ULL << 16) | (128ULL << 32) | (128ULL << 48), 2ULL | (0xFULL << 8));
        pipe_barrier(PIPE_V);
        __ubuf__ float *a3[4] = {propA, propA + 1024U, propA, propA};
        vmrgsort4(propB, a3, 512ULL | (512ULL << 16), 1ULL | (0x3ULL << 8));
        pipe_barrier(PIPE_V); finalProp = propB;
    } else {
        __ubuf__ float *a1[4] = {propA, propA + 64U, propA + 128U, propA + 192U};
        vmrgsort4(propB, a1, 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48), 12ULL | (0xFULL << 8));
        pipe_barrier(PIPE_V);
        __ubuf__ float *a2[4] = {propB, propB + 256U, propB + 512U, propB + 768U};
        vmrgsort4(propA, a2, 128ULL | (128ULL << 16) | (128ULL << 32) | (128ULL << 48), 3ULL | (0xFULL << 8));
        pipe_barrier(PIPE_V);
        __ubuf__ float *a3[4] = {propA, propA + 1024U, propA + 2048U, propA};
        vmrgsort4(propB, a3, 512ULL | (512ULL << 16) | (512ULL << 32), 1ULL | (0x7ULL << 8));
        pipe_barrier(PIPE_V); finalProp = propB;
    }

    const uint32_t propBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(finalProp));
    vgather(permOff, extractOff, propBaseU, 8, repX);
    pipe_barrier(PIPE_V);
}

template <typename DT_X>
__aicore__ inline void RunResidentGeneral(
    const __gm__ DT_X *xGm, const __gm__ DT_X *yGm,
    const __gm__ int64_t *ptrX, const __gm__ int64_t *ptrY,
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1,
    uint32_t N, uint32_t M, uint32_t D, uint32_t B,
    uint32_t maxNb, uint32_t ignoreSame,
    uint32_t myY0, uint32_t myY1, uint32_t myCnt,
    float rVal, float r2Val)
{
    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    const uint32_t repX = (N + 63U) >> 6;
    const uint32_t xStride = repX * 64U;
    const uint32_t totSlots = myCnt * maxNb;

    __ubuf__ uint32_t *gatherOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 0U);
    __ubuf__ uint8_t  *xRaw      = reinterpret_cast<__ubuf__ uint8_t *>(ub + 2048U);
    __ubuf__ float    *xF32Buf   = reinterpret_cast<__ubuf__ float *>(ub + 8192U);
    __ubuf__ float    *x0        = reinterpret_cast<__ubuf__ float *>(ub + 14336U);
    __ubuf__ float    *x1        = reinterpret_cast<__ubuf__ float *>(ub + 16384U);
    __ubuf__ float    *x2        = reinterpret_cast<__ubuf__ float *>(ub + 18432U);
    __ubuf__ uint8_t  *yRaw      = reinterpret_cast<__ubuf__ uint8_t *>(ub + 20480U);
    __ubuf__ float    *yF32Buf   = reinterpret_cast<__ubuf__ float *>(ub + 20992U);
    __ubuf__ int64_t  *ubPtrX    = reinterpret_cast<__ubuf__ int64_t *>(ub + 21504U);
    __ubuf__ int64_t  *ubPtrY    = reinterpret_cast<__ubuf__ int64_t *>(ub + 21760U);
    __ubuf__ uint64_t *maskAll   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 22016U);
    __ubuf__ int64_t  *outBuf0   = reinterpret_cast<__ubuf__ int64_t *>(ub + 24064U);
    __ubuf__ int64_t  *outBuf1   = reinterpret_cast<__ubuf__ int64_t *>(ub + 32256U);
    __ubuf__ float    *tmpA      = reinterpret_cast<__ubuf__ float *>(ub + 40960U);
    __ubuf__ float    *d2All     = reinterpret_cast<__ubuf__ float *>(ub + 73728U);

    if (rVal <= 0.0f || B == 0U || N == 0U) {
        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        const uint8_t repFill = static_cast<uint8_t>((totSlots * 2U + 63U) >> 6);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(outBuf0), static_cast<int32_t>(-1), repFill, 1, 1, 8, 8);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(outBuf1), static_cast<int32_t>(-1), repFill, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        const uint64_t start = static_cast<uint64_t>(myY0) * maxNb;
        copy_ubuf_to_gm_align_b8(outRow0 + start, outBuf0, 0, 1, totSlots * 8U, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b8(outRow1 + start, outBuf1, 0, 1, totSlots * 8U, 0, 0, 0, 0);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID2); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
        return;
    }

    copy_gm_to_ubuf_align_b8(xRaw, const_cast<__gm__ DT_X *>(xGm), 0, 1, N * D * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b8(yRaw, const_cast<__gm__ DT_X *>(yGm + static_cast<uint64_t>(myY0) * D), 0, 1, myCnt * D * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
    if (B > 1U) {
        copy_gm_to_ubuf_align_b8(ubPtrX, const_cast<__gm__ int64_t *>(ptrX), 0, 1, (B + 1U) * 8U, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b8(ubPtrY, const_cast<__gm__ int64_t *>(ptrY), 0, 1, (B + 1U) * 8U, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);

    const bool pureVecOut = (B == 1U && (maxNb & 7U) == 0U && maxNb <= 64U);
    __ubuf__ uint32_t *jPlus1   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 106496U);
    __ubuf__ float    *jF32     = reinterpret_cast<__ubuf__ float *>(ub + 108544U);
    __ubuf__ uint64_t *maskNe   = reinterpret_cast<__ubuf__ uint64_t *>(ub + 110592U);
    __ubuf__ uint32_t *interOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 112640U);

    const uint8_t repX8 = static_cast<uint8_t>(repX);
    if (pureVecOut) {
        const uint32_t repInter = (totSlots * 2U + 63U) >> 6;
        jPlus1[0] = 0U; jPlus1[1] = 1U; jPlus1[2] = 2U; jPlus1[3] = 3U;
        jPlus1[4] = 4U; jPlus1[5] = 5U; jPlus1[6] = 6U; jPlus1[7] = 7U;
        interOff[0] = 0U;  interOff[1] = 4096U; interOff[2] = 4U;  interOff[3] = 4100U;
        interOff[4] = 8U;  interOff[5] = 4104U; interOff[6] = 12U; interOff[7] = 4108U;
        set_flag(PIPE_S, PIPE_V, EVENT_ID3); wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
        __ubuf__ int32_t *jI = reinterpret_cast<__ubuf__ int32_t *>(jPlus1);
        __ubuf__ int32_t *iI = reinterpret_cast<__ubuf__ int32_t *>(interOff);
        set_mask_norm();
        set_vector_mask(0ULL, 0xFFULL);
        vadds(jI + 8U,  jI, 8,  1, 1, 1, 8, 8);
        vadds(iI + 8U,  iI, 16, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(jI + 16U, jI, 16, 1, 1, 1, 8, 8);
        vadds(iI + 16U, iI, 32, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(jI + 32U, jI, 32, 1, 1, 1, 8, 8);
        vadds(iI + 32U, iI, 64, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        for (uint32_t r = 1U; r < repX; ++r) vadds(jI + r * 64U, jI, static_cast<int32_t>(r * 64U), 1, 1, 1, 8, 8);
        for (uint32_t r = 1U; r < repInter; ++r) vadds(iI + r * 64U, iI, static_cast<int32_t>(r * 128U), 1, 1, 1, 8, 8);
        if (repX > 1U || repInter > 1U) pipe_barrier(PIPE_V);
        if (D == 3U) vmuls(reinterpret_cast<__ubuf__ int32_t *>(gatherOff), jI, 12, repX8, 1, 1, 8, 8);
        vadds(jI, jI, 1, repX8, 1, 1, 8, 8);
        if (ignoreSame) { pipe_barrier(PIPE_V); vconv_s322f32(jF32, jI, repX8, 1, 1, 8, 8); }
    } else {
        if (D == 3U) FastInitSeqVec(gatherOff, repX, 12U, 0U);
        if (maxNb > 1U) {
            set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            const uint8_t repFill = static_cast<uint8_t>((totSlots * 2U + 63U) >> 6);
            vector_dup(reinterpret_cast<__ubuf__ int32_t *>(outBuf0), static_cast<int32_t>(-1), repFill, 1, 1, 8, 8);
            vector_dup(reinterpret_cast<__ubuf__ int32_t *>(outBuf1), static_cast<int32_t>(-1), repFill, 1, 1, 8, 8);
        }
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    if constexpr (sizeof(DT_X) == 2U) {
        vconv_f162f32(yF32Buf, reinterpret_cast<__ubuf__ half *>(yRaw), static_cast<uint8_t>((myCnt * D + 63U) >> 6), 1, 1, 8, 4);
        vconv_f162f32(xF32Buf, reinterpret_cast<__ubuf__ half *>(xRaw), static_cast<uint8_t>((N * D + 63U) >> 6), 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vmuls(yF32Buf, yF32Buf, -1.0f, 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    } else if (D == 3U && pureVecOut) {
        pipe_barrier(PIPE_V);
    }
    __ubuf__ float *xF32Ptr = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(xRaw) : xF32Buf;
    if (D == 2U) {
        const uint8_t repX2 = static_cast<uint8_t>((N * 2U + 63U) >> 6);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(x0), reinterpret_cast<__ubuf__ uint32_t *>(xF32Ptr), reinterpret_cast<__ubuf__ uint32_t *>(xF32Ptr), repX2, 1, 1, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(x1), reinterpret_cast<__ubuf__ uint32_t *>(xF32Ptr), reinterpret_cast<__ubuf__ uint32_t *>(xF32Ptr), repX2, 1, 2, 8, 8);
    } else {
        const uint32_t xF32BaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(xF32Ptr));
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(x0), gatherOff, xF32BaseU + 0U, 8, repX8);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(x1), gatherOff, xF32BaseU + 4U, 8, repX8);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(x2), gatherOff, xF32BaseU + 8U, 8, repX8);
    }

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    if constexpr (sizeof(DT_X) == 2U) { wait_flag(PIPE_V, PIPE_S, EVENT_ID2); }

    __ubuf__ float *ySrcF32 = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(yRaw) : yF32Buf;
    pipe_barrier(PIPE_V);
    for (uint32_t q = 0U; q < myCnt; ++q) {
        float sv = (sizeof(DT_X) == 4U) ? (-ySrcF32[q * D + 0U]) : ySrcF32[q * D + 0U];
        vadds(tmpA + q * xStride, x0, sv, repX8, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (uint32_t q = 0U; q < myCnt; ++q) vmul(d2All + q * xStride, tmpA + q * xStride, tmpA + q * xStride, repX8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (uint32_t q = 0U; q < myCnt; ++q) {
        float sv = (sizeof(DT_X) == 4U) ? (-ySrcF32[q * D + 1U]) : ySrcF32[q * D + 1U];
        vadds(tmpA + q * xStride, x1, sv, repX8, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (uint32_t q = 0U; q < myCnt; ++q) vmla(d2All + q * xStride, tmpA + q * xStride, tmpA + q * xStride, repX8, 1, 1, 1, 8, 8, 8);
    if (D == 3U) {
        pipe_barrier(PIPE_V);
        for (uint32_t q = 0U; q < myCnt; ++q) {
            float sv = (sizeof(DT_X) == 4U) ? (-ySrcF32[q * 3U + 2U]) : ySrcF32[q * 3U + 2U];
            vadds(tmpA + q * xStride, x2, sv, repX8, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        for (uint32_t q = 0U; q < myCnt; ++q) vmla(d2All + q * xStride, tmpA + q * xStride, tmpA + q * xStride, repX8, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (uint32_t q = 0U; q < myCnt; ++q) vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(maskAll + q * 16U), d2All + q * xStride, r2Val, repX8, 1, 1, 1, 8);

    if (pureVecOut) {
        if (ignoreSame) {
            for (uint32_t q = 0U; q < myCnt; ++q) {
                float qf1 = static_cast<float>(static_cast<int32_t>(myY0 + q + 1U));
                vcmpvs_ne(reinterpret_cast<__ubuf__ uint8_t *>(maskNe + q * 16U), jF32, qf1, repX8, 1, 1, 1, 8);
            }
            pipe_barrier(PIPE_V);
            for (uint32_t q = 0U; q < myCnt; ++q) {
                vand(reinterpret_cast<__ubuf__ int16_t *>(maskAll + q * 16U), reinterpret_cast<__ubuf__ int16_t *>(maskAll + q * 16U), reinterpret_cast<__ubuf__ int16_t *>(maskNe + q * 16U), 1, 1, 1, 1, 8, 8, 8);
            }
        }
        __ubuf__ uint32_t *hitS     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 40960U);
        __ubuf__ int32_t  *lo1Buf   = reinterpret_cast<__ubuf__ int32_t *>(ub + 73728U);
        __ubuf__ int32_t  *hiBuf    = reinterpret_cast<__ubuf__ int32_t *>(ub + 77824U);
        __ubuf__ int32_t  *lo0Buf   = reinterpret_cast<__ubuf__ int32_t *>(ub + 81920U);
        __ubuf__ int32_t  *hiBufCpy = reinterpret_cast<__ubuf__ int32_t *>(ub + 86016U);
        __ubuf__ int32_t  *qOrigBuf = reinterpret_cast<__ubuf__ int32_t *>(ub + 90112U);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(hitS), 0, static_cast<uint8_t>(myCnt), 1, 1, 64, 64);
        const uint64_t kMask = (maxNb == 64U) ? static_cast<uint64_t>(-1) : ((1ULL << maxNb) - 1ULL);
        set_vector_mask(0ULL, (ignoreSame != 0U) ? 0x1FFFFULL : kMask);
        for (uint32_t q = 0U; q < myCnt; ++q) vector_dup(qOrigBuf + q * maxNb, static_cast<int32_t>(myY0 + q), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(N));
        for (uint32_t q = 0U; q < myCnt; ++q) vreducev2(hitS + q * 512U, jPlus1, reinterpret_cast<__ubuf__ uint32_t *>(maskAll + q * 16U), 1, 1, 0, 8, 0);
        pipe_barrier(PIPE_V);
        const uint16_t kBlks = static_cast<uint16_t>(maxNb >> 3);
        copy_ubuf_to_ubuf(lo1Buf, reinterpret_cast<__ubuf__ int32_t *>(hitS), 0, static_cast<uint16_t>(myCnt), kBlks, static_cast<uint16_t>(64U - kBlks), 0);
        pipe_barrier(PIPE_V);
        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        const uint8_t repAll = static_cast<uint8_t>((totSlots + 63U) >> 6);
        const uint8_t repI64 = static_cast<uint8_t>((totSlots * 2U + 63U) >> 6);
        vadds(lo1Buf, lo1Buf, static_cast<int32_t>(-1), repAll, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmins(hiBuf, lo1Buf, static_cast<int32_t>(0), repAll, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vor(reinterpret_cast<__ubuf__ int16_t *>(lo0Buf), reinterpret_cast<__ubuf__ int16_t *>(qOrigBuf), reinterpret_cast<__ubuf__ int16_t *>(hiBuf), repAll, 1, 1, 1, 8, 8, 8);
        vadds(hiBufCpy, hiBuf, static_cast<int32_t>(0), repAll, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(outBuf0), interOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(lo0Buf)), 8, repI64);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(outBuf1), interOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(lo1Buf)), 8, repI64);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        const uint64_t gmStart = static_cast<uint64_t>(myY0) * maxNb;
        copy_ubuf_to_gm_align_b8(outRow0 + gmStart, outBuf0, 0, 1, totSlots * 8U, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b8(outRow1 + gmStart, outBuf1, 0, 1, totSlots * 8U, 0, 0, 0, 0);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        return;
    }

    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (B == 1U) {
        const uint32_t wEndIdx = (N - 1U) >> 6;
        for (uint32_t q = 0U; q < myCnt; ++q) {
            const uint32_t qIdx = myY0 + q, outOff = q * maxNb;
            const __ubuf__ uint64_t *mRow = maskAll + q * 16U;
            if (maxNb == 1U) {
                int64_t r0 = -1, r1 = -1;
                for (uint32_t w = 0U; w <= wEndIdx; ++w) {
                    uint64_t m = mRow[w]; const uint32_t wBase = w << 6;
                    if (wBase + 64U > N) m &= ((1ULL << (N - wBase)) - 1ULL);
                    if (ignoreSame && qIdx >= wBase && qIdx < wBase + 64U) m &= ~(1ULL << (qIdx - wBase));
                    if (m != 0ULL) { r0 = static_cast<int64_t>(qIdx); r1 = static_cast<int64_t>(wBase + static_cast<uint32_t>(__builtin_ctzll(m))); break; }
                }
                outBuf0[q] = r0; outBuf1[q] = r1;
            } else {
                uint32_t cnt = 0U;
                for (uint32_t w = 0U; w <= wEndIdx; ++w) {
                    uint64_t m = mRow[w]; const uint32_t wBase = w << 6;
                    if (wBase + 64U > N) m &= ((1ULL << (N - wBase)) - 1ULL);
                    while (m != 0ULL) {
                        const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m)); m &= (m - 1ULL);
                        const uint32_t jIdx = wBase + bit;
                        if (ignoreSame && jIdx == qIdx) continue;
                        outBuf0[outOff + cnt] = static_cast<int64_t>(qIdx); outBuf1[outOff + cnt] = static_cast<int64_t>(jIdx);
                        if (++cnt == maxNb) break;
                    }
                    if (cnt == maxNb) break;
                }
            }
        }
    } else {
        for (uint32_t b = 0U; b < B; ++b) {
            int64_t ys64 = (b == 0U) ? 0 : ubPtrY[b], ye64 = (b + 1U == B) ? static_cast<int64_t>(M) : ubPtrY[b + 1U];
            if (ys64 < 0) ys64 = 0; if (ye64 > static_cast<int64_t>(M)) ye64 = static_cast<int64_t>(M);
            if (ys64 >= ye64) continue;
            const uint32_t qS = MaxU32(myY0, static_cast<uint32_t>(ys64)), qE = MinU32(myY1, static_cast<uint32_t>(ye64));
            if (qS >= qE) { if (static_cast<uint32_t>(ys64) >= myY1) break; continue; }
            int64_t xs64 = (b == 0U) ? 0 : ubPtrX[b], xe64 = (b + 1U == B) ? static_cast<int64_t>(N) : ubPtrX[b + 1U];
            if (xs64 < 0) xs64 = 0; if (xe64 > static_cast<int64_t>(N)) xe64 = static_cast<int64_t>(N);
            if (xs64 >= xe64) {
                if (maxNb == 1U) {
                    for (uint32_t qIdx = qS; qIdx < qE; ++qIdx) { const uint32_t q = qIdx - myY0; outBuf0[q] = -1; outBuf1[q] = -1; }
                }
                if (static_cast<uint32_t>(ye64) >= myY1) break;
                continue;
            }
            const uint32_t xs = static_cast<uint32_t>(xs64), xe = static_cast<uint32_t>(xe64);
            const uint32_t wStartIdx = xs >> 6, wEndIdx = (xe - 1U) >> 6;
            const uint64_t firstMask = ~0ULL << (xs & 63U);
            const uint64_t lastMask  = ((xe & 63U) == 0U) ? ~0ULL : ((1ULL << (xe & 63U)) - 1ULL);
            for (uint32_t qIdx = qS; qIdx < qE; ++qIdx) {
                const uint32_t q = qIdx - myY0;
                const __ubuf__ uint64_t *mRow = maskAll + q * 16U;
                if (maxNb == 1U) {
                    int64_t r0 = -1, r1 = -1;
                    for (uint32_t w = wStartIdx; w <= wEndIdx; ++w) {
                        uint64_t m = mRow[w];
                        if (w == wStartIdx) m &= firstMask;
                        if (w == wEndIdx)   m &= lastMask;
                        const uint32_t wBase = w << 6;
                        if (ignoreSame && qIdx >= wBase && qIdx < wBase + 64U) m &= ~(1ULL << (qIdx - wBase));
                        if (m != 0ULL) { r0 = static_cast<int64_t>(qIdx); r1 = static_cast<int64_t>(wBase + static_cast<uint32_t>(__builtin_ctzll(m))); break; }
                    }
                    outBuf0[q] = r0; outBuf1[q] = r1;
                } else {
                    const uint32_t outOff = q * maxNb; uint32_t cnt = 0U;
                    for (uint32_t w = wStartIdx; w <= wEndIdx; ++w) {
                        uint64_t m = mRow[w];
                        if (w == wStartIdx) m &= firstMask;
                        if (w == wEndIdx)   m &= lastMask;
                        const uint32_t wBase = w << 6;
                        while (m != 0ULL) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m)); m &= (m - 1ULL);
                            const uint32_t jIdx = wBase + bit;
                            if (ignoreSame && jIdx == qIdx) continue;
                            outBuf0[outOff + cnt] = static_cast<int64_t>(qIdx); outBuf1[outOff + cnt] = static_cast<int64_t>(jIdx);
                            if (++cnt == maxNb) break;
                        }
                        if (cnt == maxNb) break;
                    }
                }
            }
            if (static_cast<uint32_t>(ye64) >= myY1) break;
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    const uint64_t gmStart = static_cast<uint64_t>(myY0) * maxNb;
    copy_ubuf_to_gm_align_b8(outRow0 + gmStart, outBuf0, 0, 1, totSlots * 8U, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b8(outRow1 + gmStart, outBuf1, 0, 1, totSlots * 8U, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

__aicore__ inline void FlushContiguousResults(
    uint32_t baseY, uint32_t tileCnt, uint32_t maxNb, uint32_t resStride,
    __ubuf__ int32_t *resUb,
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1,
    __ubuf__ uint8_t *ub)
{
    if (tileCnt == 0U) return;
    __ubuf__ int32_t  *lo1Buf     = reinterpret_cast<__ubuf__ int32_t *>(ub + 8192U);   // 2KB (512 i32)
    __ubuf__ int32_t  *hiBuf      = reinterpret_cast<__ubuf__ int32_t *>(ub + 10240U);  // 2KB
    __ubuf__ int32_t  *lo0Buf     = reinterpret_cast<__ubuf__ int32_t *>(ub + 12288U);  // 2KB
    __ubuf__ int32_t  *qOrigBuf   = reinterpret_cast<__ubuf__ int32_t *>(ub + 16384U);  // 2KB
    __ubuf__ int64_t  *outBuf0A   = reinterpret_cast<__ubuf__ int64_t *>(ub + 20480U);  // 4KB
    __ubuf__ int64_t  *outBuf1A   = reinterpret_cast<__ubuf__ int64_t *>(ub + 24576U);  // 4KB
    __ubuf__ int64_t  *outBuf0B   = reinterpret_cast<__ubuf__ int64_t *>(ub + 28672U);  // 4KB
    __ubuf__ int64_t  *outBuf1B   = reinterpret_cast<__ubuf__ int64_t *>(ub + 32768U);  // 4KB
    __ubuf__ uint32_t *qExpandOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 36864U); // 2KB
    __ubuf__ int32_t  *qBaseSeq   = reinterpret_cast<__ubuf__ int32_t *>(ub + 38912U);  // 2KB
    __ubuf__ uint32_t *packOff    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 40960U); // 2KB
    __ubuf__ uint32_t *tmpBrcb    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 45056U); // 4KB (128*8 u32)

    const uint32_t maxQPerBurst = 512U / maxNb;
    const bool fastQExpand = (maxNb == 4U || maxNb == 8U);
    const bool fastPack    = (resStride == maxNb && ((maxQPerBurst * resStride) & 7U) == 0U);
    if (!fastQExpand || !fastPack) {
        for (uint32_t q = 0U; q < maxQPerBurst; ++q) {
            const uint32_t v = q * 4U;
            for (uint32_t k = 0U; k < maxNb; ++k) {
                if (!fastQExpand) qExpandOff[q * maxNb + k] = v;
                if (!fastPack)    packOff[q * maxNb + k] = (q * resStride + k) * 4U;
            }
        }
    }
    FastInitSeqVec(reinterpret_cast<__ubuf__ uint32_t *>(qBaseSeq), (maxQPerBurst + 63U) >> 6, 1U, 0U);
    if (!fastQExpand || !fastPack) { set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0); }

    bool slotBusy[2] = {false, false};
    uint32_t curSlot = 0U;
    const uint32_t qSeqBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(qBaseSeq));
    const uint32_t resBaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(resUb));

    for (uint32_t qOff = 0U; qOff < tileCnt; qOff += maxQPerBurst) {
        const uint32_t qCnt = MinU32(maxQPerBurst, tileCnt - qOff);
        const uint32_t nSlots = qCnt * maxNb;
        const uint8_t repAll = static_cast<uint8_t>((nSlots + 63U) >> 6);
        const uint8_t repS64 = static_cast<uint8_t>((nSlots + 31U) >> 5);

        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        if (maxNb == 4U) {
            vbrcb(tmpBrcb, reinterpret_cast<__ubuf__ uint32_t *>(qBaseSeq), 1, 8, static_cast<uint8_t>((qCnt + 7U) >> 3));
            pipe_barrier(PIPE_V);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(qOrigBuf), tmpBrcb, tmpBrcb, static_cast<uint8_t>((qCnt * 8U + 63U) >> 6), 1, 1, 8, 8);
        } else if (maxNb == 8U) {
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qOrigBuf), reinterpret_cast<__ubuf__ uint32_t *>(qBaseSeq), 1, 8, static_cast<uint8_t>((qCnt + 7U) >> 3));
        } else {
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(qOrigBuf), qExpandOff, qSeqBaseU, 8, repAll);
        }
        const uint32_t resOffElems = qOff * resStride;
        if (resStride == maxNb && (resOffElems & 7U) == 0U) {
            vadds(lo1Buf, resUb + resOffElems, 0, repAll, 1, 1, 8, 8);
        } else {
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(lo1Buf), packOff, resBaseU + resOffElems * 4U, 8, repAll);
        }
        pipe_barrier(PIPE_V);
        vadds(qOrigBuf, qOrigBuf, static_cast<int32_t>(baseY + qOff), repAll, 1, 1, 8, 8);
        vmins(hiBuf, lo1Buf, static_cast<int32_t>(0), repAll, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vor(reinterpret_cast<__ubuf__ int16_t *>(lo0Buf), reinterpret_cast<__ubuf__ int16_t *>(qOrigBuf), reinterpret_cast<__ubuf__ int16_t *>(hiBuf), repAll, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        if (slotBusy[curSlot]) { if (curSlot == 0U) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); else wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); }
        __ubuf__ int64_t *o0 = (curSlot == 0U) ? outBuf0A : outBuf0B;
        __ubuf__ int64_t *o1 = (curSlot == 0U) ? outBuf1A : outBuf1B;
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_s322s64(o0, lo0Buf, repS64, 1, 1, 8, 4);
        vconv_s322s64(o1, lo1Buf, repS64, 1, 1, 8, 4);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        if (curSlot == 0U) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); }
        else               { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); }
        const uint64_t gmSlot = static_cast<uint64_t>(baseY + qOff) * maxNb;
        copy_ubuf_to_gm_align_b8(outRow0 + gmSlot, o0, 0, 1, nSlots * 8U, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b8(outRow1 + gmSlot, o1, 0, 1, nSlots * 8U, 0, 0, 0, 0);
        if (curSlot == 0U) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); else set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        slotBusy[curSlot] = true; curSlot ^= 1U;
    }
    if (slotBusy[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    if (slotBusy[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

template <typename DT_X>
__aicore__ inline void RunStream2DCompact(
    const __gm__ DT_X *xGm, const __gm__ DT_X *yGm,
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1,
    uint32_t N, uint32_t maxNb, uint32_t ignoreSame,
    uint32_t myY0, uint32_t myCnt,
    float rVal, float r2Val)
{
    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    const uint32_t outStride = (maxNb <= 4U) ? 4U : 8U;

    __ubuf__ uint32_t *qSeqP1      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 0U);      // 4KB (1..1024)
    __ubuf__ uint32_t *jPlus1      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 4096U);   // 4KB
    __ubuf__ float    *x0          = reinterpret_cast<__ubuf__ float *>(ub + 8192U);      // 4KB (1024 f32)
    __ubuf__ float    *x1          = reinterpret_cast<__ubuf__ float *>(ub + 12288U);     // 4KB (1024 f32)
    __ubuf__ float    *sNy0        = reinterpret_cast<__ubuf__ float *>(ub + 16384U);     // 4KB
    __ubuf__ float    *sNy1        = reinterpret_cast<__ubuf__ float *>(ub + 20480U);     // 4KB
    __ubuf__ float    *sQOrigF32   = reinterpret_cast<__ubuf__ float *>(ub + 24576U);     // 4KB
    __ubuf__ uint32_t *permOff     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 28672U);  // 4KB
    __ubuf__ uint32_t *lastSlotOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 32768U);  // 4KB (q*32)
    __ubuf__ uint32_t *extractOff  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 36864U);  // 4KB
    __ubuf__ uint32_t *rleStarts   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 40960U);  // 4KB
    __ubuf__ int32_t  *sYBktI      = reinterpret_cast<__ubuf__ int32_t *>(ub + 45056U);   // 4KB
    __ubuf__ int32_t  *resSorted   = reinterpret_cast<__ubuf__ int32_t *>(ub + 129024U);  // 33KB (stride-8!)
    __ubuf__ int32_t  *resUb       = reinterpret_cast<__ubuf__ int32_t *>(ub + 163840U);  // 32KB (free in Stage A/B/P1!)

    __ubuf__ uint8_t  *xRawA       = reinterpret_cast<__ubuf__ uint8_t *>(ub + 49152U);   // 8KB (1024*2 f32)
    __ubuf__ float    *xF32BufA    = reinterpret_cast<__ubuf__ float *>(ub + 57344U);     // 8KB
    __ubuf__ uint8_t  *yRawA       = reinterpret_cast<__ubuf__ uint8_t *>(ub + 65536U);   // 8KB
    __ubuf__ float    *yF32BufA    = reinterpret_cast<__ubuf__ float *>(ub + 73728U);     // 8KB
    __ubuf__ float    *ny0Raw      = reinterpret_cast<__ubuf__ float *>(ub + 81920U);     // 4KB
    __ubuf__ float    *ny1Raw      = reinterpret_cast<__ubuf__ float *>(ub + 86016U);     // 4KB
    __ubuf__ int32_t  *yBktI       = reinterpret_cast<__ubuf__ int32_t *>(ub + 90112U);   // 4KB
    __ubuf__ float    *qOrigRaw    = reinterpret_cast<__ubuf__ float *>(ub + 94208U);     // 4KB
    __ubuf__ float    *keyF32A     = reinterpret_cast<__ubuf__ float *>(ub + 98304U);     // 4KB
    __ubuf__ uint32_t *payloadOffA = reinterpret_cast<__ubuf__ uint32_t *>(ub + 102400U); // 4KB
    __ubuf__ float    *propAA      = reinterpret_cast<__ubuf__ float *>(ub + 106496U);    // 8KB
    __ubuf__ float    *propBA      = reinterpret_cast<__ubuf__ float *>(ub + 114688U);    // 8KB
    __ubuf__ float    *tmpH0       = reinterpret_cast<__ubuf__ float *>(ub + 122880U);    // 4KB
    __ubuf__ float    *tmpH1       = reinterpret_cast<__ubuf__ float *>(ub + 163840U);    // 4KB
    __ubuf__ uint32_t *shRleOff    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 167936U); // 4KB
    __ubuf__ float    *sYBktPad    = reinterpret_cast<__ubuf__ float *>(ub + 172032U);    // 32B + 4KB
    __ubuf__ float    *sYBktF      = sYBktPad + 8U;
    __ubuf__ float    *sYBktPrev   = reinterpret_cast<__ubuf__ float *>(ub + 176192U);    // 4KB
    __ubuf__ uint32_t *bndMask     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 180288U); // 256B
    __ubuf__ float    *chkMax      = reinterpret_cast<__ubuf__ float *>(ub + 180544U);    // 256B

    const uint32_t xCnt0 = MinU32(768U, N);
    const uint8_t  repX0 = static_cast<uint8_t>((xCnt0 + 63U) >> 6);
    const uint8_t  repY  = static_cast<uint8_t>((myCnt + 63U) >> 6);

    copy_gm_to_ubuf_align_b8(xRawA, const_cast<__gm__ DT_X *>(xGm), 0, 1, xCnt0 * 2U * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b8(yRawA, const_cast<__gm__ DT_X *>(yGm + static_cast<uint64_t>(myY0) * 2ULL), 0, 1, myCnt * 2U * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    FastInitSeqVec(qSeqP1, 16U, 1U, 0U); // 0..1023
    vmuls(reinterpret_cast<__ubuf__ int32_t *>(payloadOffA), reinterpret_cast<__ubuf__ int32_t *>(qSeqP1), 4,  repY, 1, 1, 8, 8);
    vmuls(reinterpret_cast<__ubuf__ int32_t *>(extractOff),  reinterpret_cast<__ubuf__ int32_t *>(qSeqP1), 8,  repY, 1, 1, 8, 8);
    vmuls(reinterpret_cast<__ubuf__ int32_t *>(lastSlotOff), reinterpret_cast<__ubuf__ int32_t *>(qSeqP1), 32, repY, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(qSeqP1),     reinterpret_cast<__ubuf__ int32_t *>(qSeqP1),     1,  16,   1, 1, 8, 8);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(extractOff), reinterpret_cast<__ubuf__ int32_t *>(extractOff), 4,  repY, 1, 1, 8, 8);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(shRleOff),   reinterpret_cast<__ubuf__ int32_t *>(payloadOffA), 28, repY, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(jPlus1), reinterpret_cast<__ubuf__ int32_t *>(qSeqP1), 0, repX0, 1, 1, 8, 8);
    if (ignoreSame) {
        vadds(reinterpret_cast<__ubuf__ int32_t *>(tmpH0), reinterpret_cast<__ubuf__ int32_t *>(qSeqP1), static_cast<int32_t>(myY0), repY, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_s322f32(qOrigRaw, reinterpret_cast<__ubuf__ int32_t *>(tmpH0), repY, 1, 1, 8, 8);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    __ubuf__ float *xfPtr = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(xRawA) : xF32BufA;
    __ubuf__ float *yfPtr = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(yRawA) : yF32BufA;
    if constexpr (sizeof(DT_X) == 2U) {
        vconv_f162f32(xF32BufA, reinterpret_cast<__ubuf__ half *>(xRawA), static_cast<uint8_t>((xCnt0 * 2U + 63U) >> 6), 1, 1, 8, 4);
        vconv_f162f32(yF32BufA, reinterpret_cast<__ubuf__ half *>(yRawA), static_cast<uint8_t>((myCnt * 2U + 63U) >> 6), 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
    }
    const uint8_t repX0_2 = static_cast<uint8_t>((xCnt0 * 2U + 63U) >> 6);
    const uint8_t repY_2  = static_cast<uint8_t>((myCnt * 2U + 63U) >> 6);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(x0),     reinterpret_cast<__ubuf__ uint32_t *>(xfPtr), reinterpret_cast<__ubuf__ uint32_t *>(xfPtr), repX0_2, 1, 1, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(x1),     reinterpret_cast<__ubuf__ uint32_t *>(xfPtr), reinterpret_cast<__ubuf__ uint32_t *>(xfPtr), repX0_2, 1, 2, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(ny0Raw), reinterpret_cast<__ubuf__ uint32_t *>(yfPtr), reinterpret_cast<__ubuf__ uint32_t *>(yfPtr), repY_2,  1, 1, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(ny1Raw), reinterpret_cast<__ubuf__ uint32_t *>(yfPtr), reinterpret_cast<__ubuf__ uint32_t *>(yfPtr), repY_2,  1, 2, 8, 8);
    pipe_barrier(PIPE_V);

    const uint32_t xTail0 = xCnt0 & 63U;
    if (xTail0 != 0U) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID2); wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
        float px0 = x0[0], px1 = x1[0];
        set_vector_mask(0ULL, ~((1ULL << xTail0) - 1ULL));
        vector_dup(x0 + (xCnt0 & ~63U), px0, 1, 1, 1, 8, 8);
        vector_dup(x1 + (xCnt0 & ~63U), px1, 1, 1, 1, 8, 8);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        pipe_barrier(PIPE_V);
    }
    vcmin(chkMax + 0U,  x0, repX0, 1, 1, 8, ONLY_VALUE);
    vcmax(chkMax + 16U, x0, repX0, 1, 1, 8, ONLY_VALUE);
    vcmin(chkMax + 32U, x1, repX0, 1, 1, 8, ONLY_VALUE);
    vcmax(chkMax + 48U, x1, repX0, 1, 1, 8, ONLY_VALUE);
    if (repX0 > 1U) {
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, (1ULL << repX0) - 1ULL);
        vcmin(chkMax + 0U,  chkMax + 0U,  1, 1, 1, 8, ONLY_VALUE);
        vcmax(chkMax + 16U, chkMax + 16U, 1, 1, 1, 8, ONLY_VALUE);
        vcmin(chkMax + 32U, chkMax + 32U, 1, 1, 1, 8, ONLY_VALUE);
        vcmax(chkMax + 48U, chkMax + 48U, 1, 1, 1, 8, ONLY_VALUE);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID2); wait_flag(PIPE_V, PIPE_S, EVENT_ID2);

    float minX0 = chkMax[0],  maxX0 = chkMax[16];
    float minX1 = chkMax[32], maxX1 = chkMax[48];
    float minCell = (2.01f * rVal > 1.0e-12f) ? (2.01f * rVal) : 1.0e-12f;
    float span0 = maxX0 - minX0; if (!(span0 >= 0.0f && span0 < 1.0e30f)) span0 = 0.0f;
    float span1 = maxX1 - minX1; if (!(span1 >= 0.0f && span1 < 1.0e30f)) span1 = 0.0f;
    float cell0 = (span0 * 0.1667f > minCell) ? (span0 * 0.1667f) : minCell;
    float cell1 = (span1 * 0.1667f > minCell) ? (span1 * 0.1667f) : minCell;
    float inv0  = 1.0f / cell0;
    float inv1  = 1.0f / cell1;
    int32_t nbX = static_cast<int32_t>(span0 * inv0) + 1; if (nbX > 6) nbX = 6; if (nbX < 1) nbX = 1;
    int32_t nbY = static_cast<int32_t>(span1 * inv1) + 1; if (nbY > 6) nbY = 6; if (nbY < 1) nbY = 1;
    const uint32_t nBktX = static_cast<uint32_t>(nbX);
    const uint32_t nBktY = static_cast<uint32_t>(nbY);
    float maxCy0F = static_cast<float>(nbX - 1);
    float maxCy1F = static_cast<float>(nbY - 1);

    shRleOff[0] = 0U;
    sYBktPad[0] = -1.0f;
    set_flag(PIPE_S, PIPE_V, EVENT_ID2); wait_flag(PIPE_S, PIPE_V, EVENT_ID2);

    vadds(tmpH0, ny0Raw, -minX0, repY, 1, 1, 8, 8);
    vadds(tmpH1, ny1Raw, -minX1, repY, 1, 1, 8, 8);
    vmuls(ny0Raw, ny0Raw, -1.0f, repY, 1, 1, 8, 8);
    vmuls(ny1Raw, ny1Raw, -1.0f, repY, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(tmpH0, tmpH0, inv0, repY, 1, 1, 8, 8);
    vmuls(tmpH1, tmpH1, inv1, repY, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vmaxs(tmpH0, tmpH0, 0.0f, repY, 1, 1, 8, 8);
    vmaxs(tmpH1, tmpH1, 0.0f, repY, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vmins(tmpH0, tmpH0, maxCy0F, repY, 1, 1, 8, 8);
    vmins(tmpH1, tmpH1, maxCy1F, repY, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vconv_f322s32f(yBktI, tmpH0, repY, 1, 1, 8, 8);
    vconv_f322s32f(reinterpret_cast<__ubuf__ int32_t *>(tmpH1), tmpH1, repY, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vmuls(reinterpret_cast<__ubuf__ int32_t *>(tmpH1), reinterpret_cast<__ubuf__ int32_t *>(tmpH1), 8, repY, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vadd(yBktI, yBktI, reinterpret_cast<__ubuf__ int32_t *>(tmpH1), repY, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);

    vconv_s322f32(keyF32A, yBktI, repY, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vmuls(keyF32A, keyF32A, -1.0f, repY, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    HardwareSortPerm(myCnt, keyF32A, payloadOffA, extractOff, propAA, propBA, permOff);

    const uint32_t ny0BaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(ny0Raw));
    const uint32_t ny1BaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(ny1Raw));
    const uint32_t yBktBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(yBktI));
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(sNy0),   permOff, ny0BaseU,  8, repY);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(sNy1),   permOff, ny1BaseU,  8, repY);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(sYBktI), permOff, yBktBaseU, 8, repY);
    if (ignoreSame) {
        const uint32_t qOrigBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(qOrigRaw));
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(sQOrigF32), permOff, qOrigBaseU, 8, repY);
    }
    pipe_barrier(PIPE_V);

    vconv_s322f32(sYBktF, sYBktI, repY, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    const uint32_t sYBktPadU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(sYBktPad));
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(sYBktPrev), shRleOff, sYBktPadU, 8, repY); pipe_barrier(PIPE_V);
    vsub(sYBktPrev, sYBktF, sYBktPrev, repY, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vcmpvs_ne(reinterpret_cast<__ubuf__ uint8_t *>(bndMask), sYBktPrev, 0.0f, repY, 1, 1, 1, 8); pipe_barrier(PIPE_V);
    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(myCnt));
    vreducev2(rleStarts, qSeqP1, bndMask, 1, 1, 0, 8, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const uint32_t nRuns = static_cast<uint32_t>(get_rsvd_cnt());

    __ubuf__ float    *rowX0       = reinterpret_cast<__ubuf__ float *>(ub + 49152U);     // 4KB (1024 f32)
    __ubuf__ float    *rowX1       = reinterpret_cast<__ubuf__ float *>(ub + 53248U);     // 4KB
    __ubuf__ uint32_t *rowJP1      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 57344U);  // 4KB
    __ubuf__ float    *curX0Row    = reinterpret_cast<__ubuf__ float *>(ub + 61440U);     // 1536B (6*64 f32)
    __ubuf__ float    *curX1Row    = reinterpret_cast<__ubuf__ float *>(ub + 62976U);     // 1536B
    __ubuf__ uint32_t *curJP1Row   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 64512U);  // 1536B
    __ubuf__ float    *curJF32Row  = reinterpret_cast<__ubuf__ float *>(ub + 66048U);     // 1536B
    __ubuf__ uint8_t  *mRow0       = reinterpret_cast<__ubuf__ uint8_t *>(ub + 67584U);   // 256B
    __ubuf__ uint8_t  *mRow1       = reinterpret_cast<__ubuf__ uint8_t *>(ub + 67840U);   // 256B
    __ubuf__ uint8_t  *mCol        = reinterpret_cast<__ubuf__ uint8_t *>(ub + 68096U);   // 1536B (6*256B)
    __ubuf__ uint8_t  *mTmpLo      = reinterpret_cast<__ubuf__ uint8_t *>(ub + 69632U);   // 1536B (6*256B)
    __ubuf__ uint8_t  *mTmpHi      = reinterpret_cast<__ubuf__ uint8_t *>(ub + 71168U);   // 1536B (6*256B)
    __ubuf__ uint8_t  *mHit        = reinterpret_cast<__ubuf__ uint8_t *>(ub + 72704U);   // 512B (64*8B)
    __ubuf__ uint8_t  *mNe         = reinterpret_cast<__ubuf__ uint8_t *>(ub + 73216U);   // 512B
    __ubuf__ uint8_t  *mHit32B     = reinterpret_cast<__ubuf__ uint8_t *>(ub + 73728U);   // 2KB (64*32B)
    __ubuf__ uint32_t *expand16Off = reinterpret_cast<__ubuf__ uint32_t *>(ub + 75776U);  // 2KB (512 u32)
    __ubuf__ uint32_t *tmp8A       = reinterpret_cast<__ubuf__ uint32_t *>(ub + 77824U);  // 2816B (88*8 u32)
    __ubuf__ uint32_t *tmp8B       = reinterpret_cast<__ubuf__ uint32_t *>(ub + 80640U);  // 2816B
    __ubuf__ float    *qX0         = reinterpret_cast<__ubuf__ float *>(ub + 83456U);     // 14336B (56*64 f32)
    __ubuf__ float    *qX1         = reinterpret_cast<__ubuf__ float *>(ub + 97792U);     // 14336B
    __ubuf__ float    *d2W         = reinterpret_cast<__ubuf__ float *>(ub + 112128U);    // 14336B
    __ubuf__ uint32_t *hitSW       = reinterpret_cast<__ubuf__ uint32_t *>(ub + 83456U);  // 14336B (shares qX0!)
    __ubuf__ float    *ovf128X0    = reinterpret_cast<__ubuf__ float *>(ub + 83456U);     // 3KB (6*128 f32)
    __ubuf__ float    *ovf128X1    = reinterpret_cast<__ubuf__ float *>(ub + 86528U);     // 3KB
    __ubuf__ uint32_t *ovf128JP1   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 89600U);  // 3KB
    __ubuf__ float    *tmpColX0    = reinterpret_cast<__ubuf__ float *>(ub + 97792U);     // 4KB (shares qX1!)
    __ubuf__ float    *tmpColX1    = reinterpret_cast<__ubuf__ float *>(ub + 101888U);    // 4KB
    __ubuf__ uint32_t *tmpColJP1   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 105984U); // 4KB
    __ubuf__ float    *y0BroadBuf  = reinterpret_cast<__ubuf__ float *>(ub + 163840U);    // 16128B (63*64 f32)
    __ubuf__ float    *y1BroadBuf  = reinterpret_cast<__ubuf__ float *>(ub + 179968U);    // 16128B

    expand16Off[0] = 0U; expand16Off[1] = 4U; expand16Off[2] = 0U; expand16Off[3] = 0U;
    expand16Off[4] = 0U; expand16Off[5] = 0U; expand16Off[6] = 0U; expand16Off[7] = 0U;
    set_flag(PIPE_S, PIPE_V, EVENT_ID2); wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    __ubuf__ int32_t *eI = reinterpret_cast<__ubuf__ int32_t *>(expand16Off);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFULL);       vadds(eI + 8U,  eI, 8,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);     vadds(eI + 16U, eI, 16, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL); vadds(eI + 32U, eI, 32, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    for (uint32_t r = 1U; r < 7U; ++r) vadds(eI + r * 64U, eI, static_cast<int32_t>(r * 64U), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    const uint32_t mHitBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(mHit));
    const float margin0 = rVal + 1.0e-4f * cell0 + 1.0e-6f;
    const float margin1 = rVal + 1.0e-4f * cell1 + 1.0e-6f;

    uint16_t bktDoneJ[64];
    for (uint32_t b = 0U; b < 64U; ++b) bktDoneJ[b] = static_cast<uint16_t>(xCnt0);

    uint32_t ri = 0U;
    while (ri < nRuns) {
        const uint32_t by = static_cast<uint32_t>(sYBktI[rleStarts[ri] - 1U]) >> 3;
        uint32_t riEnd = ri + 1U;
        while (riEnd < nRuns && (static_cast<uint32_t>(sYBktI[rleStarts[riEnd] - 1U]) >> 3) == by) riEnd++;

        const uint32_t rowQStart = rleStarts[ri] - 1U;
        const uint32_t rowQEnd   = (riEnd < nRuns) ? (rleStarts[riEnd] - 1U) : myCnt;

        float byLo = (by == 0U)         ? -3.4e38f : (minX1 + static_cast<float>(static_cast<int32_t>(by)) * cell1 - margin1);
        float byHi = (by + 1U == nBktY) ?  3.4e38f : (minX1 + static_cast<float>(static_cast<int32_t>(by + 1U)) * cell1 + margin1);
        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vcmpvs_ge(mRow0, x1, byLo, repX0, 1, 1, 1, 8);
        vcmpvs_le(mRow1, x1, byHi, repX0, 1, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vand(reinterpret_cast<__ubuf__ int16_t *>(mRow0), reinterpret_cast<__ubuf__ int16_t *>(mRow0), reinterpret_cast<__ubuf__ int16_t *>(mRow1), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(xCnt0));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(rowX0), reinterpret_cast<__ubuf__ uint32_t *>(x0), reinterpret_cast<__ubuf__ uint32_t *>(mRow0), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(rowX1), reinterpret_cast<__ubuf__ uint32_t *>(x1), reinterpret_cast<__ubuf__ uint32_t *>(mRow0), 1, 1, 0, 8, 0);
        vreducev2(rowJP1,                                       jPlus1,                                   reinterpret_cast<__ubuf__ uint32_t *>(mRow0), 1, 1, 0, 8, 0);
        set_flag(PIPE_V, PIPE_S, EVENT_ID6); wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
        const uint32_t rowCnt = static_cast<uint32_t>(get_rsvd_cnt());
        if (rowCnt == 0U) {
            set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            for (uint32_t q = rowQStart; q < rowQEnd; q += 8U) {
                const uint32_t nZ = MinU32(8U, rowQEnd - q);
                vector_dup(resSorted + q * 8U, 0, 1, 1, 1, 8, 8);
                (void)nZ;
            }
            pipe_barrier(PIPE_V);
            ri = riEnd;
            continue;
        }

        const uint8_t  repRow   = static_cast<uint8_t>((rowCnt + 63U) >> 6);
        const uint32_t rowTail  = rowCnt & 63U;
        const uint64_t rowLastM = (rowTail == 0U) ? ~0ULL : ((1ULL << rowTail) - 1ULL);

        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        for (uint32_t r = ri; r < riEnd; ++r) {
            const uint32_t bx = static_cast<uint32_t>(sYBktI[rleStarts[r] - 1U]) & 7U;
            float bxLo = (bx == 0U)         ? -3.4e38f : (minX0 + static_cast<float>(static_cast<int32_t>(bx)) * cell0 - margin0);
            float bxHi = (bx + 1U == nBktX) ?  3.4e38f : (minX0 + static_cast<float>(static_cast<int32_t>(bx + 1U)) * cell0 + margin0);
            vcmpvs_ge(mTmpLo + bx * 256U, rowX0, bxLo, repRow, 1, 1, 1, 8);
            vcmpvs_le(mTmpHi + bx * 256U, rowX0, bxHi, repRow, 1, 1, 1, 8);
        }
        vector_dup(curX0Row, 1.0e18f, static_cast<uint8_t>(nBktX), 1, 1, 8, 8); // pad unused lanes with 1e18!
        pipe_barrier(PIPE_V);
        for (uint32_t r = ri; r < riEnd; ++r) {
            const uint32_t bx = static_cast<uint32_t>(sYBktI[rleStarts[r] - 1U]) & 7U;
            vand(reinterpret_cast<__ubuf__ int16_t *>(mCol + bx * 256U),
                 reinterpret_cast<__ubuf__ int16_t *>(mTmpLo + bx * 256U),
                 reinterpret_cast<__ubuf__ int16_t *>(mTmpHi + bx * 256U), 1, 1, 1, 1, 8, 8, 8);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID6); wait_flag(PIPE_V, PIPE_S, EVENT_ID6);

        uint32_t colCnt[6];
        bool anyOvf128 = false, anyOverflow = false;
        for (uint32_t r = ri; r < riEnd; ++r) {
            const uint32_t bx = static_cast<uint32_t>(sYBktI[rleStarts[r] - 1U]) & 7U;
            const __ubuf__ uint64_t *mw = reinterpret_cast<const __ubuf__ uint64_t *>(mCol + bx * 256U);
            uint32_t cnt = 0U;
            for (uint32_t w = 0U; w + 1U < static_cast<uint32_t>(repRow); ++w) cnt += static_cast<uint32_t>(bcnt1(mw[w]));
            cnt += static_cast<uint32_t>(bcnt1(mw[static_cast<uint32_t>(repRow) - 1U] & rowLastM));
            colCnt[bx] = cnt;
            if (cnt > 64U) { anyOverflow = true; if (cnt <= 128U) anyOvf128 = true; }
        }

        set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(rowCnt));
        for (uint32_t r = ri; r < riEnd; ++r) {
            const uint32_t bx = static_cast<uint32_t>(sYBktI[rleStarts[r] - 1U]) & 7U;
            const uint32_t cnt = colCnt[bx];
            if (cnt == 0U) continue;
            if (cnt <= 64U) {
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(curX0Row + bx * 64U), reinterpret_cast<__ubuf__ uint32_t *>(rowX0), reinterpret_cast<__ubuf__ uint32_t *>(mCol + bx * 256U), 1, 1, 0, 8, 0);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(curX1Row + bx * 64U), reinterpret_cast<__ubuf__ uint32_t *>(rowX1), reinterpret_cast<__ubuf__ uint32_t *>(mCol + bx * 256U), 1, 1, 0, 8, 0);
                vreducev2(curJP1Row + bx * 64U,                                      rowJP1,                                       reinterpret_cast<__ubuf__ uint32_t *>(mCol + bx * 256U), 1, 1, 0, 8, 0);
            } else if (cnt <= 128U) {
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(ovf128X0 + bx * 128U), reinterpret_cast<__ubuf__ uint32_t *>(rowX0), reinterpret_cast<__ubuf__ uint32_t *>(mCol + bx * 256U), 1, 1, 0, 8, 0);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(ovf128X1 + bx * 128U), reinterpret_cast<__ubuf__ uint32_t *>(rowX1), reinterpret_cast<__ubuf__ uint32_t *>(mCol + bx * 256U), 1, 1, 0, 8, 0);
                vreducev2(ovf128JP1 + bx * 128U,                                       rowJP1,                                       reinterpret_cast<__ubuf__ uint32_t *>(mCol + bx * 256U), 1, 1, 0, 8, 0);
            } else {
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tmpColX0), reinterpret_cast<__ubuf__ uint32_t *>(rowX0), reinterpret_cast<__ubuf__ uint32_t *>(mCol + bx * 256U), 1, 1, 0, 8, 0);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tmpColX1), reinterpret_cast<__ubuf__ uint32_t *>(rowX1), reinterpret_cast<__ubuf__ uint32_t *>(mCol + bx * 256U), 1, 1, 0, 8, 0);
                vreducev2(tmpColJP1,                                       rowJP1,                                       reinterpret_cast<__ubuf__ uint32_t *>(mCol + bx * 256U), 1, 1, 0, 8, 0);
                pipe_barrier(PIPE_V);
                copy_ubuf_to_ubuf(curX0Row  + bx * 64U, tmpColX0,  0, 1, 8, 0, 0);
                copy_ubuf_to_ubuf(curX1Row  + bx * 64U, tmpColX1,  0, 1, 8, 0, 0);
                copy_ubuf_to_ubuf(curJP1Row + bx * 64U, tmpColJP1, 0, 1, 8, 0, 0);
                pipe_barrier(PIPE_V);
            }
        }
        pipe_barrier(PIPE_V);
        if (anyOvf128) {
            for (uint32_t r = ri; r < riEnd; ++r) {
                const uint32_t bx = static_cast<uint32_t>(sYBktI[rleStarts[r] - 1U]) & 7U;
                if (colCnt[bx] > 64U && colCnt[bx] <= 128U) {
                    copy_ubuf_to_ubuf(curX0Row  + bx * 64U, ovf128X0  + bx * 128U, 0, 1, 8, 0, 0);
                    copy_ubuf_to_ubuf(curX1Row  + bx * 64U, ovf128X1  + bx * 128U, 0, 1, 8, 0, 0);
                    copy_ubuf_to_ubuf(curJP1Row + bx * 64U, ovf128JP1 + bx * 128U, 0, 1, 8, 0, 0);
                }
            }
            pipe_barrier(PIPE_V);
        }
        if (anyOverflow) set_flag(PIPE_V, PIPE_S, EVENT_ID6); // read curJP1Row[bx*64+63] OVERLAPPED with Batch 0!
        if (ignoreSame) {
            set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vconv_s322f32(curJF32Row, reinterpret_cast<__ubuf__ int32_t *>(curJP1Row), static_cast<uint8_t>(nBktX), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }

        uint32_t qBase = rowQStart;
        uint32_t rCur  = ri;
        bool needReadOvf = anyOverflow;
        while (qBase < rowQEnd) {
            const uint32_t gCnt  = MinU32(56U, rowQEnd - qBase);
            const uint32_t qEndB = qBase + gCnt;
            const uint8_t  gRep  = static_cast<uint8_t>(gCnt);

            uint32_t sbBx[8], sbLen[8], nSb = 0U;
            uint32_t qPos = qBase;
            while (qPos < qEndB) {
                const uint32_t runEnd = (rCur + 1U < nRuns) ? (rleStarts[rCur + 1U] - 1U) : myCnt;
                const uint32_t subEnd = MinU32(runEnd, qEndB);
                const uint32_t bx     = static_cast<uint32_t>(sYBktI[rleStarts[rCur] - 1U]) & 7U;
                sbBx[nSb]  = bx;
                sbLen[nSb] = subEnd - qPos;
                nSb++;
                qPos = subEnd;
                if (qPos == runEnd) rCur++;
            }

            const uint32_t qAl   = qBase & ~7U;
            const uint32_t qOff  = qBase & 7U;
            const uint32_t gAl   = gCnt + qOff;
            const uint8_t  repB1 = static_cast<uint8_t>((gAl + 7U) >> 3);
            const uint8_t  repB2 = static_cast<uint8_t>(gAl);
            set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vbrcb(tmp8A, reinterpret_cast<__ubuf__ uint32_t *>(sNy0 + qAl), 1, 8, repB1);
            vbrcb(tmp8B, reinterpret_cast<__ubuf__ uint32_t *>(sNy1 + qAl), 1, 8, repB1);
            pipe_barrier(PIPE_V);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y0BroadBuf), tmp8A, 1, 8, repB2);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y1BroadBuf), tmp8B, 1, 8, repB2);
            pipe_barrier(PIPE_V);

            __ubuf__ float *y0Broad = y0BroadBuf + qOff * 64U;
            __ubuf__ float *y1Broad = y1BroadBuf + qOff * 64U;

            uint32_t off = 0U;
            for (uint32_t s = 0U; s < nSb; ++s) {
                const uint8_t slR = static_cast<uint8_t>(sbLen[s]);
                const uint32_t bx = sbBx[s];
                vadd(qX0 + off * 64U, curX0Row + bx * 64U, y0Broad + off * 64U, slR, 1, 1, 1, 8, 0, 8);
                vadd(qX1 + off * 64U, curX1Row + bx * 64U, y1Broad + off * 64U, slR, 1, 1, 1, 8, 0, 8);
                off += sbLen[s];
            }
            pipe_barrier(PIPE_V);
            vmul(d2W, qX0, qX0, gRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(d2W, qX1, qX1, gRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vcmpvs_le(mHit, d2W, r2Val, gRep, 1, 1, 1, 8);
            if (ignoreSame) {
                vbrcb(tmp8A, reinterpret_cast<__ubuf__ uint32_t *>(sQOrigF32 + qAl), 1, 8, repB1);
                pipe_barrier(PIPE_V);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y0BroadBuf), tmp8A, 1, 8, repB2);
                pipe_barrier(PIPE_V);
                __ubuf__ float *qOB = y0BroadBuf + qOff * 64U;
                uint32_t off2 = 0U;
                for (uint32_t s = 0U; s < nSb; ++s) {
                    vsub(qX0 + off2 * 64U, curJF32Row + sbBx[s] * 64U, qOB + off2 * 64U, static_cast<uint8_t>(sbLen[s]), 1, 1, 1, 8, 0, 8);
                    off2 += sbLen[s];
                }
                pipe_barrier(PIPE_V);
                vcmpvs_ne(mNe, qX0, 0.0f, gRep, 1, 1, 1, 8);
                pipe_barrier(PIPE_V);
                vand(reinterpret_cast<__ubuf__ int16_t *>(mHit), reinterpret_cast<__ubuf__ int16_t *>(mHit), reinterpret_cast<__ubuf__ int16_t *>(mNe), static_cast<uint8_t>((gCnt * 8U + 255U) >> 8), 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);

            vgather(reinterpret_cast<__ubuf__ uint32_t *>(mHit32B), expand16Off, mHitBaseU, 8, static_cast<uint8_t>((gCnt * 8U + 63U) >> 6));
            vector_dup(reinterpret_cast<__ubuf__ int32_t *>(hitSW), 0, gRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            set_mask_count(); set_vector_mask(0ULL, 64ULL);
            uint32_t gOff = 0U;
            for (uint32_t s = 0U; s < nSb; ++s) {
                __ubuf__ uint32_t *jpPtr = curJP1Row + sbBx[s] * 64U;
                const uint32_t sl = sbLen[s];
                uint32_t g = 0U;
                for (; g + 3U < sl; g += 4U) {
                    vreducev2(hitSW + (gOff + g + 0U) * 64U, jpPtr, reinterpret_cast<__ubuf__ uint32_t *>(mHit32B + (gOff + g + 0U) * 32U), 1, 1, 0, 8, 0);
                    vreducev2(hitSW + (gOff + g + 1U) * 64U, jpPtr, reinterpret_cast<__ubuf__ uint32_t *>(mHit32B + (gOff + g + 1U) * 32U), 1, 1, 0, 8, 0);
                    vreducev2(hitSW + (gOff + g + 2U) * 64U, jpPtr, reinterpret_cast<__ubuf__ uint32_t *>(mHit32B + (gOff + g + 2U) * 32U), 1, 1, 0, 8, 0);
                    vreducev2(hitSW + (gOff + g + 3U) * 64U, jpPtr, reinterpret_cast<__ubuf__ uint32_t *>(mHit32B + (gOff + g + 3U) * 32U), 1, 1, 0, 8, 0);
                }
                for (; g < sl; ++g) {
                    vreducev2(hitSW + (gOff + g) * 64U, jpPtr, reinterpret_cast<__ubuf__ uint32_t *>(mHit32B + (gOff + g) * 32U), 1, 1, 0, 8, 0);
                }
                gOff += sl;
            }
            if (needReadOvf) {
                wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
                for (uint32_t r = ri; r < riEnd; ++r) {
                    const uint32_t bx = static_cast<uint32_t>(sYBktI[rleStarts[r] - 1U]) & 7U;
                    if (colCnt[bx] > 64U) bktDoneJ[by * 8U + bx] = static_cast<uint16_t>(curJP1Row[bx * 64U + 63U]);
                }
                needReadOvf = false;
            }
            pipe_barrier(PIPE_V);
            copy_ubuf_to_ubuf(resSorted + qBase * 8U, reinterpret_cast<__ubuf__ int32_t *>(hitSW), 0, static_cast<uint16_t>(gCnt), 1, 7, 0);
            pipe_barrier(PIPE_V);
            qBase = qEndB;
        }
        ri = riEnd;
    }

    __ubuf__ int32_t  *lastSlot = reinterpret_cast<__ubuf__ int32_t *>(ub + 49152U);   // 4KB
    __ubuf__ uint32_t *needMask = reinterpret_cast<__ubuf__ uint32_t *>(ub + 53248U);  // 256B
    __ubuf__ uint32_t *activeQ  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 53504U);  // 4KB
    __ubuf__ float    *tmpC     = reinterpret_cast<__ubuf__ float *>(ub + 57600U);     // 4KB

    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    const uint32_t resSortedBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(resSorted));
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(lastSlot), lastSlotOff, resSortedBaseU + (maxNb - 1U) * 4U, 8, repY);
    pipe_barrier(PIPE_V);
    vconv_s322f32(tmpC, lastSlot, repY, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vcmpvs_eq(reinterpret_cast<__ubuf__ uint8_t *>(needMask), tmpC, 0.0f, repY, 1, 1, 1, 8); pipe_barrier(PIPE_V);
    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(myCnt));
    vreducev2(activeQ, qSeqP1, needMask, 1, 1, 0, 8, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint32_t activeCnt = static_cast<uint32_t>(get_rsvd_cnt());

    if (activeCnt > 0U) {
        __ubuf__ uint8_t  *xRawP0   = reinterpret_cast<__ubuf__ uint8_t *>(ub + 57600U);   // 8KB
        __ubuf__ uint8_t  *xRawP1   = reinterpret_cast<__ubuf__ uint8_t *>(ub + 65792U);   // 8KB
        __ubuf__ float    *xF32BufP = reinterpret_cast<__ubuf__ float *>(ub + 73984U);     // 8KB
        __ubuf__ float    *xP0      = reinterpret_cast<__ubuf__ float *>(ub + 82176U);     // 4KB
        __ubuf__ float    *xP1      = reinterpret_cast<__ubuf__ float *>(ub + 86272U);     // 4KB
        __ubuf__ float    *xPJF32   = reinterpret_cast<__ubuf__ float *>(ub + 90368U);     // 4KB
        __ubuf__ float    *tmpWP    = reinterpret_cast<__ubuf__ float *>(ub + 94464U);     // 32KB (8*1024 f32)
        __ubuf__ float    *d2WP     = reinterpret_cast<__ubuf__ float *>(ub + 163840U);    // 32KB (uses free resUb!)
        __ubuf__ uint8_t  *maskWP   = reinterpret_cast<__ubuf__ uint8_t *>(ub + 49152U);   // 2KB (8*256B)
        __ubuf__ uint8_t  *maskNeP  = reinterpret_cast<__ubuf__ uint8_t *>(ub + 51200U);   // 2KB (8*256B)

        uint32_t xPos = xCnt0;
        for (uint32_t i = 0U; i < activeCnt; ++i) {
            const uint32_t qi = activeQ[i] - 1U;
            const uint32_t dJ = static_cast<uint32_t>(bktDoneJ[static_cast<uint32_t>(sYBktI[qi])]);
            if (dJ < xPos) xPos = dJ;
        }

        if (xPos < N) {
            uint32_t curBuf  = 0U;
            uint32_t curXPos = xPos;
            uint32_t curXCnt = MinU32(1024U, N - curXPos);
            copy_gm_to_ubuf_align_b8(xRawP0, const_cast<__gm__ DT_X *>(xGm + static_cast<uint64_t>(curXPos) * 2ULL), 0, 1, curXCnt * 2U * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            while (curXPos < N && activeCnt > 0U) {
                const uint32_t nextXPos = curXPos + curXCnt;
                const bool hasNext = (nextXPos < N);
                uint32_t nextXCnt = 0U;
                if (hasNext) {
                    nextXCnt = MinU32(1024U, N - nextXPos);
                    __ubuf__ uint8_t *dstRaw = (curBuf == 0U) ? xRawP1 : xRawP0;
                    copy_gm_to_ubuf_align_b8(dstRaw, const_cast<__gm__ DT_X *>(xGm + static_cast<uint64_t>(nextXPos) * 2ULL), 0, 1, nextXCnt * 2U * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
                    if (curBuf == 0U) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); else set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                }

                if (curBuf == 0U) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); else wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                __ubuf__ uint8_t *curRaw = (curBuf == 0U) ? xRawP0 : xRawP1;
                const uint8_t  repX     = static_cast<uint8_t>((curXCnt + 63U) >> 6);
                const uint32_t tailBits = curXCnt & 63U;
                const uint64_t lastMask = (tailBits == 0U) ? ~0ULL : ((1ULL << tailBits) - 1ULL);

                set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                __ubuf__ float *pF = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(curRaw) : xF32BufP;
                if constexpr (sizeof(DT_X) == 2U) {
                    vconv_f162f32(xF32BufP, reinterpret_cast<__ubuf__ half *>(curRaw), static_cast<uint8_t>((curXCnt * 2U + 63U) >> 6), 1, 1, 8, 4);
                    pipe_barrier(PIPE_V);
                }
                const uint8_t repX_2 = static_cast<uint8_t>((curXCnt * 2U + 63U) >> 6);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xP0), reinterpret_cast<__ubuf__ uint32_t *>(pF), reinterpret_cast<__ubuf__ uint32_t *>(pF), repX_2, 1, 1, 8, 8);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xP1), reinterpret_cast<__ubuf__ uint32_t *>(pF), reinterpret_cast<__ubuf__ uint32_t *>(pF), repX_2, 1, 2, 8, 8);
                if (ignoreSame) {
                    vadds(reinterpret_cast<__ubuf__ int32_t *>(xPJF32), reinterpret_cast<__ubuf__ int32_t *>(qSeqP1), static_cast<int32_t>(curXPos), repX, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vconv_s322f32(xPJF32, reinterpret_cast<__ubuf__ int32_t *>(xPJF32), repX, 1, 1, 8, 8);
                }
                pipe_barrier(PIPE_V);
                if (curBuf == 0U) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); }
                else              { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); }

                uint32_t newActive = 0U;
                for (uint32_t ai = 0U; ai < activeCnt; ai += 8U) {
                    const uint32_t gCnt    = MinU32(8U, activeCnt - ai);
                    const uint8_t  totReps = static_cast<uint8_t>(gCnt * static_cast<uint32_t>(repX));
                    const uint32_t strideX = static_cast<uint32_t>(repX) * 64U;
                    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    for (uint32_t g = 0U; g < gCnt; ++g) { float sv = sNy0[activeQ[ai + g] - 1U]; vadds(tmpWP + g * strideX, xP0, sv, repX, 1, 1, 8, 8); }
                    pipe_barrier(PIPE_V);
                    vmul(d2WP, tmpWP, tmpWP, totReps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                    for (uint32_t g = 0U; g < gCnt; ++g) { float sv = sNy1[activeQ[ai + g] - 1U]; vadds(tmpWP + g * strideX, xP1, sv, repX, 1, 1, 8, 8); }
                    pipe_barrier(PIPE_V);
                    vmla(d2WP, tmpWP, tmpWP, totReps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                    for (uint32_t g = 0U; g < gCnt; ++g) {
                        vcmpvs_le(maskWP + g * 256U, d2WP + g * strideX, r2Val, repX, 1, 1, 1, 8);
                        if (ignoreSame) { float qf = sQOrigF32[activeQ[ai + g] - 1U]; vcmpvs_ne(maskNeP + g * 256U, xPJF32, qf, repX, 1, 1, 1, 8); }
                    }
                    if (ignoreSame) {
                        pipe_barrier(PIPE_V);
                        vand(reinterpret_cast<__ubuf__ int16_t *>(maskWP), reinterpret_cast<__ubuf__ int16_t *>(maskWP), reinterpret_cast<__ubuf__ int16_t *>(maskNeP), static_cast<uint8_t>(gCnt), 1, 1, 1, 8, 8, 8);
                    }
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

                    for (uint32_t g = 0U; g < gCnt; ++g) {
                        const uint32_t qi = activeQ[ai + g] - 1U;
                        const uint32_t dJ = static_cast<uint32_t>(bktDoneJ[static_cast<uint32_t>(sYBktI[qi])]);
                        __ubuf__ int32_t *dst = resSorted + qi * 8U;
                        uint32_t f = 0U;
                        while (f < maxNb && dst[f] != 0) f++;
                        const __ubuf__ uint64_t *mw = reinterpret_cast<const __ubuf__ uint64_t *>(maskWP + g * 256U);
                        for (uint32_t w = 0U; w < static_cast<uint32_t>(repX) && f < maxNb; ++w) {
                            const uint32_t wStart = curXPos + w * 64U;
                            if (dJ >= wStart + 64U) continue;
                            uint64_t m = mw[w] & ((w + 1U == static_cast<uint32_t>(repX)) ? lastMask : ~0ULL);
                            if (dJ > wStart) m &= ~((1ULL << (dJ - wStart)) - 1ULL);
                            while (m != 0ULL && f < maxNb) {
                                uint64_t bt = m & (0ULL - m); m ^= bt;
                                dst[f++] = static_cast<int32_t>(wStart + 64U - static_cast<uint32_t>(clz(bt)));
                            }
                        }
                        if (f < maxNb) activeQ[newActive++] = qi + 1U;
                    }
                    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                }
                activeCnt = newActive;
                curXPos   = nextXPos;
                curXCnt   = nextXCnt;
                curBuf   ^= 1U;
            }
            if (curXPos < N) {
                if (curBuf == 0U) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); else wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            }
        }
    }

    __ubuf__ uint32_t *transOff  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 49152U);  // 8KB
    __ubuf__ float    *keyF32C   = reinterpret_cast<__ubuf__ float *>(ub + 57344U);     // 4KB
    __ubuf__ float    *propAC    = reinterpret_cast<__ubuf__ float *>(ub + 61440U);     // 8KB
    __ubuf__ float    *propBC    = reinterpret_cast<__ubuf__ float *>(ub + 69632U);     // 8KB
    __ubuf__ uint32_t *invRowOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 77824U);  // 4KB
    __ubuf__ uint32_t *colBuf    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 81920U);  // 32KB

    if (outStride == 4U) {
        transOff[0] = 0U; transOff[1] = 4096U; transOff[2] = 8192U;  transOff[3] = 12288U;
        transOff[4] = 4U; transOff[5] = 4100U; transOff[6] = 8196U;  transOff[7] = 12292U;
    } else {
        transOff[0] = 0U;     transOff[1] = 4096U;  transOff[2] = 8192U;  transOff[3] = 12288U;
        transOff[4] = 16384U; transOff[5] = 20480U; transOff[6] = 24576U; transOff[7] = 28672U;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    __ubuf__ int32_t *tI = reinterpret_cast<__ubuf__ int32_t *>(transOff);
    const int32_t s1 = (outStride == 4U) ? 8 : 4;
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFULL);       vadds(tI + 8U,  tI, s1,      1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);     vadds(tI + 16U, tI, s1 * 2,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL); vadds(tI + 32U, tI, s1 * 4,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    const uint32_t tReps = (outStride == 4U) ? 16U : 32U;
    for (uint32_t r = 1U; r < tReps; ++r) vadds(tI + r * 64U, tI, static_cast<int32_t>(r * s1 * 8), 1, 1, 1, 8, 8);

    vconv_s322f32(keyF32C, reinterpret_cast<__ubuf__ int32_t *>(permOff), repY, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vmuls(keyF32C, keyF32C, -1.0f, repY, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    HardwareSortPerm(myCnt, keyF32C, lastSlotOff, extractOff, propAC, propBC, invRowOff);

    for (uint32_t k = 0U; k < maxNb; ++k) {
        vgather(colBuf + k * 1024U, invRowOff, resSortedBaseU + k * 4U, 8, repY);
    }
    pipe_barrier(PIPE_V);
    const uint32_t colBufBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(colBuf));
    for (uint32_t qBase = 0U; qBase < myCnt; qBase += 256U) {
        const uint32_t qC   = MinU32(256U, myCnt - qBase);
        const uint8_t  repT = static_cast<uint8_t>((qC * outStride + 63U) >> 6);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(resUb + qBase * outStride), transOff, colBufBaseU + qBase * 4U, 8, repT);
    }
    pipe_barrier(PIPE_V);

    vadds(resUb, resUb, static_cast<int32_t>(-1), static_cast<uint8_t>((myCnt * outStride + 63U) >> 6), 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    FlushContiguousResults(myY0, myCnt, maxNb, outStride, resUb, outRow0, outRow1, ub);
}
template <typename DT_X>
__aicore__ inline void RunSpatialStream3D(
    const __gm__ DT_X *xGm, const __gm__ DT_X *yGm,
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1,
    uint32_t N, uint32_t M, uint32_t maxNb, uint32_t ignoreSame,
    uint32_t bid, uint32_t numCores,
    float rVal, float r2Val)
{
    uint32_t gZ = 1U, gY = 1U, gX = numCores;
    if      (numCores == 40U) { gZ = 2U; gY = 4U; gX = 5U; }
    else if (numCores == 32U) { gZ = 2U; gY = 4U; gX = 4U; }
    else if (numCores == 24U) { gZ = 2U; gY = 3U; gX = 4U; }
    else if (numCores == 20U) { gZ = 2U; gY = 2U; gX = 5U; }
    else if (numCores == 16U) { gZ = 2U; gY = 2U; gX = 4U; }
    else if (numCores == 8U)  { gZ = 2U; gY = 2U; gX = 2U; }
    const uint32_t bz  = bid / (gY * gX);
    const uint32_t rem = bid - bz * (gY * gX);
    const uint32_t by  = rem / gX;
    const uint32_t bx  = rem - by * gX;

    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    const uint32_t padK4 = (maxNb + 3U) & ~3U; // padK4 * 8B is always 32B-aligned!

    __ubuf__ uint32_t *gatherOff3 = reinterpret_cast<__ubuf__ uint32_t *>(ub + 0U);      // 8KB (2048 u32: 0,12,24,...)
    __ubuf__ uint32_t *payloadOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 8192U);   // 8KB (2048 u32: 0,4,8,...)
    __ubuf__ int32_t  *resLoc     = reinterpret_cast<__ubuf__ int32_t *>(ub + 16384U);   // 4KB (32*32 i32)
    __ubuf__ int32_t  *resRow0    = reinterpret_cast<__ubuf__ int32_t *>(ub + 20480U);   // 4KB (32*32 i32)
    __ubuf__ float    *actNy0     = reinterpret_cast<__ubuf__ float *>(ub + 24576U);     // 256B (32 f32)
    __ubuf__ float    *actNy1     = reinterpret_cast<__ubuf__ float *>(ub + 24832U);     // 256B
    __ubuf__ float    *actNy2     = reinterpret_cast<__ubuf__ float *>(ub + 25088U);     // 256B
    __ubuf__ float    *actQOrig   = reinterpret_cast<__ubuf__ float *>(ub + 25344U);     // 256B
    __ubuf__ uint32_t *myQOrigUb  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 25600U);  // 256B (32 u32 for vbrcb resRow0)

    __ubuf__ uint8_t  *yRawA      = reinterpret_cast<__ubuf__ uint8_t *>(ub + 25856U);   // 12KB
    __ubuf__ float    *yF32BufA   = reinterpret_cast<__ubuf__ float *>(ub + 38144U);     // 12KB
    __ubuf__ float    *y0         = reinterpret_cast<__ubuf__ float *>(ub + 50432U);     // 4KB
    __ubuf__ float    *y1         = reinterpret_cast<__ubuf__ float *>(ub + 54528U);     // 4KB
    __ubuf__ float    *y2         = reinterpret_cast<__ubuf__ float *>(ub + 58624U);     // 4KB
    __ubuf__ uint32_t *extractOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 62720U);  // 4KB
    __ubuf__ float    *propA      = reinterpret_cast<__ubuf__ float *>(ub + 66816U);     // 8KB
    __ubuf__ float    *propB      = reinterpret_cast<__ubuf__ float *>(ub + 75008U);     // 8KB
    __ubuf__ uint32_t *permOff    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 83200U);  // 4KB
    __ubuf__ float    *keyBuf     = reinterpret_cast<__ubuf__ float *>(ub + 87296U);     // 4KB
    __ubuf__ float    *zY1        = reinterpret_cast<__ubuf__ float *>(ub + 91392U);     // 4KB (<=512 f32)
    __ubuf__ uint32_t *zQIdx      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 95488U);  // 4KB (orig 4*qo)
    __ubuf__ float    *yY0        = reinterpret_cast<__ubuf__ float *>(ub + 99584U);     // 2KB (<=256 f32)
    __ubuf__ uint32_t *yQIdx      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 101632U); // 2KB (orig 4*qo)

    const uint8_t repM = static_cast<uint8_t>((M + 63U) >> 6);

    copy_gm_to_ubuf_align_b8(yRawA, const_cast<__gm__ DT_X *>(yGm), 0, 1, M * 3U * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    FastInitSeqVec(payloadOff, 32U, 1U, 0U); // 0..2047
    vmuls(reinterpret_cast<__ubuf__ int32_t *>(gatherOff3), reinterpret_cast<__ubuf__ int32_t *>(payloadOff), 12, 32, 1, 1, 8, 8);
    vmuls(reinterpret_cast<__ubuf__ int32_t *>(extractOff), reinterpret_cast<__ubuf__ int32_t *>(payloadOff), 8,  repM, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(reinterpret_cast<__ubuf__ int32_t *>(payloadOff), reinterpret_cast<__ubuf__ int32_t *>(payloadOff), 4,  32, 1, 1, 8, 8);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(extractOff), reinterpret_cast<__ubuf__ int32_t *>(extractOff), 4,  repM, 1, 1, 8, 8);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    __ubuf__ float *yfPtr = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(yRawA) : yF32BufA;
    if constexpr (sizeof(DT_X) == 2U) {
        vconv_f162f32(yF32BufA, reinterpret_cast<__ubuf__ half *>(yRawA), static_cast<uint8_t>((M * 3U + 63U) >> 6), 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
    }
    const uint32_t yfBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(yfPtr));
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(y0), gatherOff3, yfBaseU + 0U, 8, repM);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(y1), gatherOff3, yfBaseU + 4U, 8, repM);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(y2), gatherOff3, yfBaseU + 8U, 8, repM);
    pipe_barrier(PIPE_V);

    __ubuf__ float    *finSortKey = y0;
    __ubuf__ uint32_t *finQIdx    = payloadOff; // byte-offsets 4*qo into untouched y0/y1/y2!
    uint32_t curCntKD = M;

    if (gZ > 1U) {
        vadds(keyBuf, y2, 0.0f, repM, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        HardwareSortPerm(curCntKD, keyBuf, payloadOff, extractOff, propA, propB, permOff);
        const uint32_t bZ = curCntKD / gZ, rZ = curCntKD - bZ * gZ;
        const uint32_t z0 = bz * bZ + (bz < rZ ? bz : rZ);
        const uint32_t nZ = bZ + (bz < rZ ? 1U : 0U);
        if (nZ == 0U) return;
        const uint8_t  repZ   = static_cast<uint8_t>((nZ + 63U) >> 6);
        const uint32_t zTail  = nZ & 63U;
        const uint64_t zMask  = (zTail == 0U) ? ~0ULL : ((1ULL << zTail) - 1ULL);
        const uint32_t zTBase = (static_cast<uint32_t>(repZ) - 1U) * 64U;
        const uint32_t permBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(permOff));
        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vadds(reinterpret_cast<__ubuf__ int32_t *>(keyBuf), reinterpret_cast<__ubuf__ int32_t *>(payloadOff), static_cast<int32_t>(z0 * 4U), repZ, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if (repZ > 1U) vgather(zQIdx, reinterpret_cast<__ubuf__ uint32_t *>(keyBuf), permBaseU, 8, static_cast<uint8_t>(repZ - 1U));
        set_vector_mask(0ULL, zMask);
        vgather(zQIdx + zTBase, reinterpret_cast<__ubuf__ uint32_t *>(keyBuf) + zTBase, permBaseU, 8, 1);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        pipe_barrier(PIPE_V);

        const uint32_t y1B = static_cast<uint32_t>(reinterpret_cast<uint64_t>(y1));
        if (repZ > 1U) vgather(reinterpret_cast<__ubuf__ uint32_t *>(zY1), zQIdx, y1B, 8, static_cast<uint8_t>(repZ - 1U));
        set_vector_mask(0ULL, zMask);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(zY1 + zTBase), zQIdx + zTBase, y1B, 8, 1);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        pipe_barrier(PIPE_V);

        finSortKey = zY1; finQIdx = zQIdx; curCntKD = nZ;

        if (gY > 1U) {
            vadds(keyBuf, zY1, 0.0f, repZ, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            HardwareSortPerm(curCntKD, keyBuf, payloadOff, extractOff, propA, propB, permOff);
            const uint32_t bY = curCntKD / gY, rY = curCntKD - bY * gY;
            const uint32_t ys0 = by * bY + (by < rY ? by : rY);
            const uint32_t nY  = bY + (by < rY ? 1U : 0U);
            if (nY == 0U) return;
            const uint8_t  repY   = static_cast<uint8_t>((nY + 63U) >> 6);
            const uint32_t yTail  = nY & 63U;
            const uint64_t yMask  = (yTail == 0U) ? ~0ULL : ((1ULL << yTail) - 1ULL);
            const uint32_t yTBase = (static_cast<uint32_t>(repY) - 1U) * 64U;
            set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vadds(reinterpret_cast<__ubuf__ int32_t *>(keyBuf), reinterpret_cast<__ubuf__ int32_t *>(payloadOff), static_cast<int32_t>(ys0 * 4U), repY, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            if (repY > 1U) vgather(yQIdx, reinterpret_cast<__ubuf__ uint32_t *>(keyBuf), permBaseU, 8, static_cast<uint8_t>(repY - 1U));
            set_vector_mask(0ULL, yMask);
            vgather(yQIdx + yTBase, reinterpret_cast<__ubuf__ uint32_t *>(keyBuf) + yTBase, permBaseU, 8, 1);
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            pipe_barrier(PIPE_V);

            const uint32_t zqB = static_cast<uint32_t>(reinterpret_cast<uint64_t>(zQIdx));
            const uint32_t y0B = static_cast<uint32_t>(reinterpret_cast<uint64_t>(y0));
            if (repY > 1U) vgather(reinterpret_cast<__ubuf__ uint32_t *>(keyBuf), yQIdx, zqB, 8, static_cast<uint8_t>(repY - 1U));
            set_vector_mask(0ULL, yMask);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(keyBuf) + yTBase, yQIdx + yTBase, zqB, 8, 1);
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            pipe_barrier(PIPE_V);
            vadds(reinterpret_cast<__ubuf__ int32_t *>(yQIdx), reinterpret_cast<__ubuf__ int32_t *>(keyBuf), 0, repY, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            if (repY > 1U) vgather(reinterpret_cast<__ubuf__ uint32_t *>(yY0), yQIdx, y0B, 8, static_cast<uint8_t>(repY - 1U));
            set_vector_mask(0ULL, yMask);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(yY0 + yTBase), yQIdx + yTBase, y0B, 8, 1);
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            pipe_barrier(PIPE_V);

            finSortKey = yY0; finQIdx = yQIdx; curCntKD = nY;
        }
    }

    const uint8_t repF = static_cast<uint8_t>((curCntKD + 63U) >> 6);
    vadds(keyBuf, finSortKey, 0.0f, repF, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    HardwareSortPerm(curCntKD, keyBuf, payloadOff, extractOff, propA, propB, permOff);

    const uint32_t bX    = curCntKD / gX;
    const uint32_t rX    = curCntKD - bX * gX;
    const uint32_t x0S   = bx * bX + (bx < rX ? bx : rX);
    const uint32_t myCnt = bX + (bx < rX ? 1U : 0U);
    if (myCnt == 0U) return;

    const uint8_t repRes = static_cast<uint8_t>((myCnt * padK4 + 63U) >> 6);
    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vector_dup(resLoc, static_cast<int32_t>(-1), repRes, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    float    locY0S[32], locY1S[32], locY2S[32];
    uint16_t myQOrigS[32];
    uint8_t  fillS[32];
    float mn0 = 3.4e38f, mx0 = -3.4e38f, mn1 = 3.4e38f, mx1 = -3.4e38f, mn2 = 3.4e38f, mx2 = -3.4e38f;
    for (uint32_t i = 0U; i < myCnt; ++i) {
        const uint32_t li = permOff[x0S + i] >> 2;
        const uint32_t qo = finQIdx[li] >> 2;
        const float vy0 = y0[qo], vy1 = y1[qo], vy2 = y2[qo];
        myQOrigS[i]  = static_cast<uint16_t>(qo);
        myQOrigUb[i] = qo;
        fillS[i]     = 0U;
        locY0S[i] = vy0; locY1S[i] = vy1; locY2S[i] = vy2;
        actNy0[i] = -vy0; actNy1[i] = -vy1; actNy2[i] = -vy2;
        if (ignoreSame) actQOrig[i] = static_cast<float>(static_cast<int32_t>(qo));
        if (vy0 < mn0) mn0 = vy0; if (vy0 > mx0) mx0 = vy0;
        if (vy1 < mn1) mn1 = vy1; if (vy1 > mx1) mx1 = vy1;
        if (vy2 < mn2) mn2 = vy2; if (vy2 > mx2) mx2 = vy2;
    }
    const float rPad = rVal + 1.0e-5f * (rVal + 1.0f);
    float lo0 = mn0 - rPad, hi0 = mx0 + rPad;
    float lo1 = mn1 - rPad, hi1 = mx1 + rPad;
    float lo2 = mn2 - rPad, hi2 = mx2 + rPad;
    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    __ubuf__ uint8_t  *xRaw0    = reinterpret_cast<__ubuf__ uint8_t *>(ub + 25856U);   // 24KB (fp16: 12KB)
    __ubuf__ uint8_t  *xRaw1    = reinterpret_cast<__ubuf__ uint8_t *>(ub + ((sizeof(DT_X) == 4U) ? 50432U : 38144U));
    __ubuf__ float    *xF32Buf  = reinterpret_cast<__ubuf__ float *>(ub + 50432U);     // fp16 only: 24KB
    __ubuf__ float    *xP0      = reinterpret_cast<__ubuf__ float *>(ub + 75008U);     // 8KB
    __ubuf__ float    *xP1      = reinterpret_cast<__ubuf__ float *>(ub + 83200U);     // 8KB
    __ubuf__ float    *xP2      = reinterpret_cast<__ubuf__ float *>(ub + 91392U);     // 8KB
    __ubuf__ uint32_t *curOffS[3] = {
        reinterpret_cast<__ubuf__ uint32_t *>(ub + 99584U),  // 8KB
        reinterpret_cast<__ubuf__ uint32_t *>(ub + 107776U), // 8KB
        reinterpret_cast<__ubuf__ uint32_t *>(ub + 115968U)  // 8KB
    };
    __ubuf__ float    *curX0    = reinterpret_cast<__ubuf__ float *>(ub + 124160U);    // 3KB (768 f32)
    __ubuf__ float    *curX1    = reinterpret_cast<__ubuf__ float *>(ub + 127232U);    // 3KB
    __ubuf__ float    *curX2    = reinterpret_cast<__ubuf__ float *>(ub + 130304U);    // 3KB
    __ubuf__ float    *curJF32  = reinterpret_cast<__ubuf__ float *>(ub + 133376U);    // 3KB
    __ubuf__ uint8_t  *mBox0    = reinterpret_cast<__ubuf__ uint8_t *>(ub + 136448U);  // 256B
    __ubuf__ uint8_t  *mBox1    = reinterpret_cast<__ubuf__ uint8_t *>(ub + 136704U);  // 256B
    __ubuf__ uint8_t  *mBox2    = reinterpret_cast<__ubuf__ uint8_t *>(ub + 136960U);  // 256B
    __ubuf__ uint8_t  *mBox3    = reinterpret_cast<__ubuf__ uint8_t *>(ub + 137216U);  // 256B
    __ubuf__ uint8_t  *mBox4    = reinterpret_cast<__ubuf__ uint8_t *>(ub + 137472U);  // 256B
    __ubuf__ uint8_t  *mBox5    = reinterpret_cast<__ubuf__ uint8_t *>(ub + 137728U);  // 256B
    __ubuf__ uint8_t  *mHitS[2] = {
        reinterpret_cast<__ubuf__ uint8_t *>(ub + 137984U), // 3KB (12 * 256B)
        reinterpret_cast<__ubuf__ uint8_t *>(ub + 141056U)  // 3KB
    };
    __ubuf__ uint8_t  *mAnyS[2] = {
        reinterpret_cast<__ubuf__ uint8_t *>(ub + 144128U), // 256B
        reinterpret_cast<__ubuf__ uint8_t *>(ub + 144384U)  // 256B
    };
    __ubuf__ uint8_t  *mNe      = reinterpret_cast<__ubuf__ uint8_t *>(ub + 144640U);  // 256B
    __ubuf__ float    *y0Broad  = reinterpret_cast<__ubuf__ float *>(ub + 144896U);    // 8KB (32*64 f32)
    __ubuf__ float    *y1Broad  = reinterpret_cast<__ubuf__ float *>(ub + 153088U);    // 8KB
    __ubuf__ float    *y2Broad  = reinterpret_cast<__ubuf__ float *>(ub + 161280U);    // 8KB
    __ubuf__ float    *tmpW0    = reinterpret_cast<__ubuf__ float *>(ub + 169472U);    // 8KB
    __ubuf__ float    *tmpW1    = reinterpret_cast<__ubuf__ float *>(ub + 177664U);    // 8KB
    __ubuf__ float    *d2W      = reinterpret_cast<__ubuf__ float *>(ub + 185856U);    // 8KB -> end 194048 < 196608!
    __ubuf__ float    *fbTmpW   = reinterpret_cast<__ubuf__ float *>(ub + 144896U);    // 16KB
    __ubuf__ float    *fbD2W    = reinterpret_cast<__ubuf__ float *>(ub + 161280U);    // 16KB
    __ubuf__ uint8_t  *fbMaskW  = reinterpret_cast<__ubuf__ uint8_t *>(ub + 177664U);  // 512B
    __ubuf__ uint8_t  *fbMaskNe = reinterpret_cast<__ubuf__ uint8_t *>(ub + 178176U);  // 512B
    __ubuf__ float    *fbJF32   = reinterpret_cast<__ubuf__ float *>(ub + 178688U);    // 8KB -> end 186880!
    __ubuf__ int64_t  *out64_0  = reinterpret_cast<__ubuf__ int64_t *>(ub + 25856U);   // 8KB
    __ubuf__ int64_t  *out64_1  = reinterpret_cast<__ubuf__ int64_t *>(ub + 34048U);   // 8KB

    const uint32_t xP0BaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(xP0));
    const uint32_t xP1BaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(xP1));
    const uint32_t xP2BaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(xP2));
    const uint8_t  gRep      = static_cast<uint8_t>(myCnt);
    const uint8_t  repB1     = static_cast<uint8_t>((myCnt + 7U) >> 3);
    const uint32_t midG      = myCnt >> 1;

    bool needRebroad = false;
    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    {
        __ubuf__ uint32_t *t8A = reinterpret_cast<__ubuf__ uint32_t *>(tmpW0);
        __ubuf__ uint32_t *t8B = t8A + 256U;
        __ubuf__ uint32_t *t8C = t8B + 256U;
        vbrcb(t8A, reinterpret_cast<__ubuf__ uint32_t *>(actNy0), 1, 8, repB1);
        vbrcb(t8B, reinterpret_cast<__ubuf__ uint32_t *>(actNy1), 1, 8, repB1);
        vbrcb(t8C, reinterpret_cast<__ubuf__ uint32_t *>(actNy2), 1, 8, repB1);
        pipe_barrier(PIPE_V);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y0Broad), t8A, 1, 8, gRep);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y1Broad), t8B, 1, 8, gRep);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y2Broad), t8C, 1, 8, gRep);
        pipe_barrier(PIPE_V);
    }

    uint32_t aliveCnt     = myCnt;
    uint32_t shrinkCredit = 0U;

    bool     hasPrev      = false;
    uint32_t prevMSlot    = 0U;
    uint32_t prevOffSlot  = 0U;
    uint32_t prevXPos     = 0U;
    uint32_t prevRepCur   = 0U;
    uint64_t prevLastMask = ~0ULL;

    uint32_t curMSlot     = 0U;
    uint32_t curOffSlot   = 0U;
    bool     offDirty[3]  = {false, false, false};
    bool     mDirty[2]    = {false, false};
    bool     mte2InFl[2]  = {false, false};
    bool     step3Pending = false;

    #define LAUNCH_STEP3_KD(bufIdx, xCntArg, offIdx) do { \
        if ((bufIdx) == 0U) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); else wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); \
        mte2InFl[(bufIdx)] = false; \
        __ubuf__ uint8_t *rawP = ((bufIdx) == 0U) ? xRaw0 : xRaw1; \
        const uint8_t repXL = static_cast<uint8_t>(((xCntArg) + 63U) >> 6); \
        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1)); \
        __ubuf__ float *pFL = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(rawP) : xF32Buf; \
        if constexpr (sizeof(DT_X) == 2U) { \
            vconv_f162f32(xF32Buf, reinterpret_cast<__ubuf__ half *>(rawP), static_cast<uint8_t>(((xCntArg) * 3U + 63U) >> 6), 1, 1, 8, 4); \
            pipe_barrier(PIPE_V); \
        } \
        const uint32_t pFBU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(pFL)); \
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(xP0), gatherOff3, pFBU + 0U, 8, repXL); \
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(xP1), gatherOff3, pFBU + 4U, 8, repXL); \
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(xP2), gatherOff3, pFBU + 8U, 8, repXL); \
        pipe_barrier(PIPE_V); \
        if ((bufIdx) == 0U) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); } \
        else                { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); } \
        vcmpvs_ge(mBox0, xP0, lo0, repXL, 1, 1, 1, 8); \
        vcmpvs_le(mBox1, xP0, hi0, repXL, 1, 1, 1, 8); \
        vcmpvs_ge(mBox2, xP1, lo1, repXL, 1, 1, 1, 8); \
        vcmpvs_le(mBox3, xP1, hi1, repXL, 1, 1, 1, 8); \
        vcmpvs_ge(mBox4, xP2, lo2, repXL, 1, 1, 1, 8); \
        vcmpvs_le(mBox5, xP2, hi2, repXL, 1, 1, 1, 8); \
        pipe_barrier(PIPE_V); \
        vand(reinterpret_cast<__ubuf__ int16_t *>(mBox0), reinterpret_cast<__ubuf__ int16_t *>(mBox0), reinterpret_cast<__ubuf__ int16_t *>(mBox1), 1, 1, 1, 1, 8, 8, 8); \
        vand(reinterpret_cast<__ubuf__ int16_t *>(mBox2), reinterpret_cast<__ubuf__ int16_t *>(mBox2), reinterpret_cast<__ubuf__ int16_t *>(mBox3), 1, 1, 1, 1, 8, 8, 8); \
        vand(reinterpret_cast<__ubuf__ int16_t *>(mBox4), reinterpret_cast<__ubuf__ int16_t *>(mBox4), reinterpret_cast<__ubuf__ int16_t *>(mBox5), 1, 1, 1, 1, 8, 8, 8); \
        pipe_barrier(PIPE_V); \
        vand(reinterpret_cast<__ubuf__ int16_t *>(mBox0), reinterpret_cast<__ubuf__ int16_t *>(mBox0), reinterpret_cast<__ubuf__ int16_t *>(mBox2), 1, 1, 1, 1, 8, 8, 8); \
        pipe_barrier(PIPE_V); \
        vand(reinterpret_cast<__ubuf__ int16_t *>(mBox0), reinterpret_cast<__ubuf__ int16_t *>(mBox0), reinterpret_cast<__ubuf__ int16_t *>(mBox4), 1, 1, 1, 1, 8, 8, 8); \
        pipe_barrier(PIPE_V); \
        if (offDirty[(offIdx)]) { \
            if ((offIdx) == 0U) wait_flag(PIPE_S, PIPE_V, EVENT_ID1); \
            else if ((offIdx) == 1U) wait_flag(PIPE_S, PIPE_V, EVENT_ID2); \
            else wait_flag(PIPE_S, PIPE_V, EVENT_ID3); \
            offDirty[(offIdx)] = false; \
        } \
        set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>((xCntArg))); \
        vreducev2(curOffS[(offIdx)], payloadOff, reinterpret_cast<__ubuf__ uint32_t *>(mBox0), 1, 1, 0, 8, 0); \
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); \
        step3Pending = true; \
    } while (0)

    #define DRAIN_RANGE_KD(gStart, gEnd) do { \
        const __ubuf__ uint64_t *mAnyP = reinterpret_cast<const __ubuf__ uint64_t *>(mAnyS[prevMSlot]); \
        const __ubuf__ uint64_t *mAllP = reinterpret_cast<const __ubuf__ uint64_t *>(mHitS[prevMSlot]); \
        const __ubuf__ uint32_t *cOffP = curOffS[prevOffSlot]; \
        const uint32_t lastW = prevRepCur - 1U; \
        for (uint32_t g = (gStart); g < (gEnd); ++g) { \
            uint32_t f = static_cast<uint32_t>(fillS[g]); \
            if (f >= maxNb) continue; \
            uint64_t anyM = mAnyP[g]; \
            if (anyM == 0ULL) continue; \
            __ubuf__ int32_t *dstJ = resLoc + g * padK4; \
            if (prevRepCur == 1U) { \
                uint64_t m = anyM & prevLastMask; \
                while (m != 0ULL && f < maxNb) { \
                    uint64_t bt = m & (0ULL - m); m ^= bt; \
                    const uint32_t pos = 63U - static_cast<uint32_t>(clz(bt)); \
                    dstJ[f++] = static_cast<int32_t>(prevXPos + (cOffP[pos] >> 2)); \
                } \
            } else { \
                for (uint32_t w = 0U; w < lastW && f < maxNb; ++w) { \
                    uint64_t m = mAllP[w * 32U + g]; \
                    while (m != 0ULL && f < maxNb) { \
                        uint64_t bt = m & (0ULL - m); m ^= bt; \
                        const uint32_t pos = w * 64U + 63U - static_cast<uint32_t>(clz(bt)); \
                        dstJ[f++] = static_cast<int32_t>(prevXPos + (cOffP[pos] >> 2)); \
                    } \
                } \
                if (f < maxNb) { \
                    uint64_t m = mAllP[lastW * 32U + g] & prevLastMask; \
                    while (m != 0ULL && f < maxNb) { \
                        uint64_t bt = m & (0ULL - m); m ^= bt; \
                        const uint32_t pos = lastW * 64U + 63U - static_cast<uint32_t>(clz(bt)); \
                        dstJ[f++] = static_cast<int32_t>(prevXPos + (cOffP[pos] >> 2)); \
                    } \
                } \
            } \
            fillS[g] = static_cast<uint8_t>(f); \
            if (f >= maxNb) { aliveCnt--; shrinkCredit++; } \
        } \
    } while (0)

    #define FINISH_DRAIN_KD() do { \
        if (prevOffSlot == 0U) set_flag(PIPE_S, PIPE_V, EVENT_ID1); \
        else if (prevOffSlot == 1U) set_flag(PIPE_S, PIPE_V, EVENT_ID2); \
        else set_flag(PIPE_S, PIPE_V, EVENT_ID3); \
        offDirty[prevOffSlot] = true; \
        if (prevMSlot == 0U) set_flag(PIPE_S, PIPE_V, EVENT_ID4); else set_flag(PIPE_S, PIPE_V, EVENT_ID5); \
        mDirty[prevMSlot] = true; \
        hasPrev = false; \
        if (aliveCnt > 0U && (shrinkCredit >= 2U || (shrinkCredit > 0U && aliveCnt <= 12U))) { \
            float smn0 = 3.4e38f, smx0 = -3.4e38f, smn1 = 3.4e38f, smx1 = -3.4e38f, smn2 = 3.4e38f, smx2 = -3.4e38f; \
            for (uint32_t i = 0U; i < myCnt; ++i) { \
                if (static_cast<uint32_t>(fillS[i]) < maxNb) { \
                    const float vy0 = locY0S[i], vy1 = locY1S[i], vy2 = locY2S[i]; \
                    if (vy0 < smn0) smn0 = vy0; if (vy0 > smx0) smx0 = vy0; \
                    if (vy1 < smn1) smn1 = vy1; if (vy1 > smx1) smx1 = vy1; \
                    if (vy2 < smn2) smn2 = vy2; if (vy2 > smx2) smx2 = vy2; \
                } \
            } \
            lo0 = smn0 - rPad; hi0 = smx0 + rPad; \
            lo1 = smn1 - rPad; hi1 = smx1 + rPad; \
            lo2 = smn2 - rPad; hi2 = smx2 + rPad; \
            shrinkCredit = 0U; \
        } \
    } while (0)

    uint32_t curBuf  = 0U;
    uint32_t curXPos = 0U;
    uint32_t curXCnt = MinU32(2048U, N);
    copy_gm_to_ubuf_align_b8(xRaw0, const_cast<__gm__ DT_X *>(xGm), 0, 1, curXCnt * 3U * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    mte2InFl[0] = true;
    if (curXCnt < N) {
        const uint32_t nxtCnt0 = MinU32(2048U, N - curXCnt);
        copy_gm_to_ubuf_align_b8(xRaw1, const_cast<__gm__ DT_X *>(xGm + static_cast<uint64_t>(curXCnt) * 3ULL), 0, 1, nxtCnt0 * 3U * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        mte2InFl[1] = true;
    }
    LAUNCH_STEP3_KD(0U, curXCnt, 0U);

    while (curXPos < N && aliveCnt > 0U) {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        step3Pending = false;
        const uint32_t curCnt = static_cast<uint32_t>(get_rsvd_cnt());

        const uint32_t nextXPos   = curXPos + curXCnt;
        const bool     hasNext    = (nextXPos < N);
        const uint32_t nextXCnt   = hasNext ? MinU32(2048U, N - nextXPos) : 0U;
        const uint32_t nxtOffSlot = (curOffSlot == 2U) ? 0U : (curOffSlot + 1U);
        const uint32_t nxtBuf     = curBuf ^ 1U;

        if (curCnt <= 768U) {
            bool     queuedCur  = false;
            bool     drainedH1  = false;
            uint8_t  repCurQ    = 0U;
            uint64_t lastMaskQ  = ~0ULL;

            if (curCnt > 0U) {
                repCurQ = static_cast<uint8_t>((curCnt + 63U) >> 6);
                const uint32_t tailBits = curCnt & 63U;
                lastMaskQ = (tailBits == 0U) ? ~0ULL : ((1ULL << tailBits) - 1ULL);
                const uint32_t tailBase = (static_cast<uint32_t>(repCurQ) - 1U) * 64U;

                if (mDirty[curMSlot]) {
                    if (curMSlot == 0U) wait_flag(PIPE_S, PIPE_V, EVENT_ID4); else wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
                    mDirty[curMSlot] = false;
                }
                set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                if (needRebroad) {
                    __ubuf__ uint32_t *t8A = reinterpret_cast<__ubuf__ uint32_t *>(tmpW0);
                    __ubuf__ uint32_t *t8B = t8A + 256U;
                    __ubuf__ uint32_t *t8C = t8B + 256U;
                    vbrcb(t8A, reinterpret_cast<__ubuf__ uint32_t *>(actNy0), 1, 8, repB1);
                    vbrcb(t8B, reinterpret_cast<__ubuf__ uint32_t *>(actNy1), 1, 8, repB1);
                    vbrcb(t8C, reinterpret_cast<__ubuf__ uint32_t *>(actNy2), 1, 8, repB1);
                    pipe_barrier(PIPE_V);
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y0Broad), t8A, 1, 8, gRep);
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y1Broad), t8B, 1, 8, gRep);
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y2Broad), t8C, 1, 8, gRep);
                    pipe_barrier(PIPE_V);
                    needRebroad = false;
                }

                __ubuf__ uint32_t *curOffP = curOffS[curOffSlot];
                if (repCurQ > 1U) {
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(curX0), curOffP, xP0BaseU, 8, static_cast<uint8_t>(repCurQ - 1U));
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(curX1), curOffP, xP1BaseU, 8, static_cast<uint8_t>(repCurQ - 1U));
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(curX2), curOffP, xP2BaseU, 8, static_cast<uint8_t>(repCurQ - 1U));
                }
                set_vector_mask(0ULL, lastMaskQ);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(curX0 + tailBase), curOffP + tailBase, xP0BaseU, 8, 1);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(curX1 + tailBase), curOffP + tailBase, xP1BaseU, 8, 1);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(curX2 + tailBase), curOffP + tailBase, xP2BaseU, 8, 1);
                if (tailBits != 0U) {
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, ~lastMaskQ);
                    vector_dup(curX0 + tailBase, 1.0e38f, 1, 1, 1, 8, 8);
                    vector_dup(curX1 + tailBase, 1.0e38f, 1, 1, 1, 8, 8);
                    vector_dup(curX2 + tailBase, 1.0e38f, 1, 1, 1, 8, 8);
                }
                set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                if (ignoreSame) {
                    vconv_s322f32(curJF32, reinterpret_cast<__ubuf__ int32_t *>(curOffP), repCurQ, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                    vmuls(curJF32, curJF32, 0.25f, repCurQ, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                    float xPosF = static_cast<float>(static_cast<int32_t>(curXPos));
                    vadds(curJF32, curJF32, xPosF, repCurQ, 1, 1, 8, 8);
                }
                pipe_barrier(PIPE_V);

                __ubuf__ uint8_t *mHitCur = mHitS[curMSlot];
                __ubuf__ uint8_t *mAnyCur = mAnyS[curMSlot];
                const uint32_t midC = (static_cast<uint32_t>(repCurQ) + 1U) >> 1;
                for (uint32_t c = 0U; c < static_cast<uint32_t>(repCurQ); ++c) {
                    if (c == midC && hasPrev) {
                        DRAIN_RANGE_KD(0U, midG);
                        drainedH1 = true;
                    }
                    vadd(tmpW0, curX0 + c * 64U, y0Broad, gRep, 1, 1, 1, 8, 0, 8);
                    vadd(tmpW1, curX1 + c * 64U, y1Broad, gRep, 1, 1, 1, 8, 0, 8);
                    pipe_barrier(PIPE_V);
                    vmul(d2W,   tmpW0, tmpW0, gRep, 1, 1, 1, 8, 8, 8);
                    vadd(tmpW0, curX2 + c * 64U, y2Broad, gRep, 1, 1, 1, 8, 0, 8);
                    pipe_barrier(PIPE_V);
                    vmla(d2W,   tmpW1, tmpW1, gRep, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmla(d2W,   tmpW0, tmpW0, gRep, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    __ubuf__ uint8_t *dstMask = (repCurQ == 1U) ? mAnyCur : (mHitCur + c * 256U);
                    vcmpvs_le(dstMask, d2W, r2Val, gRep, 1, 1, 1, 8);
                    if (c + 1U < static_cast<uint32_t>(repCurQ)) pipe_barrier(PIPE_V);
                }
                if (ignoreSame) {
                    pipe_barrier(PIPE_V);
                    __ubuf__ uint32_t *t8Q = reinterpret_cast<__ubuf__ uint32_t *>(tmpW0);
                    vbrcb(t8Q, reinterpret_cast<__ubuf__ uint32_t *>(actQOrig), 1, 8, repB1); pipe_barrier(PIPE_V);
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(d2W), t8Q, 1, 8, gRep); pipe_barrier(PIPE_V);
                    for (uint32_t c = 0U; c < static_cast<uint32_t>(repCurQ); ++c) {
                        vsub(tmpW0, curJF32 + c * 64U, d2W, gRep, 1, 1, 1, 8, 0, 8); pipe_barrier(PIPE_V);
                        vcmpvs_ne(mNe, tmpW0, 0.0f, gRep, 1, 1, 1, 8); pipe_barrier(PIPE_V);
                        __ubuf__ uint8_t *dstMask = (repCurQ == 1U) ? mAnyCur : (mHitCur + c * 256U);
                        vand(reinterpret_cast<__ubuf__ int16_t *>(dstMask), reinterpret_cast<__ubuf__ int16_t *>(dstMask), reinterpret_cast<__ubuf__ int16_t *>(mNe), 1, 1, 1, 1, 8, 8, 8);
                        if (c + 1U < static_cast<uint32_t>(repCurQ)) pipe_barrier(PIPE_V);
                    }
                }
                if (repCurQ >= 2U) {
                    pipe_barrier(PIPE_V);
                    vor(reinterpret_cast<__ubuf__ int16_t *>(mAnyCur), reinterpret_cast<__ubuf__ int16_t *>(mHitCur), reinterpret_cast<__ubuf__ int16_t *>(mHitCur + 256U), 1, 1, 1, 1, 8, 8, 8);
                    for (uint32_t c = 2U; c < static_cast<uint32_t>(repCurQ); ++c) {
                        pipe_barrier(PIPE_V);
                        vor(reinterpret_cast<__ubuf__ int16_t *>(mAnyCur), reinterpret_cast<__ubuf__ int16_t *>(mAnyCur), reinterpret_cast<__ubuf__ int16_t *>(mHitCur + c * 256U), 1, 1, 1, 1, 8, 8, 8);
                    }
                }
                queuedCur = true;
            }

            if (hasNext) {
                LAUNCH_STEP3_KD(nxtBuf, nextXCnt, nxtOffSlot);
                const uint32_t n2XPos = nextXPos + nextXCnt;
                if (n2XPos < N) {
                    const uint32_t n2XCnt = MinU32(2048U, N - n2XPos);
                    __ubuf__ uint8_t *dstRaw2 = (curBuf == 0U) ? xRaw0 : xRaw1;
                    copy_gm_to_ubuf_align_b8(dstRaw2, const_cast<__gm__ DT_X *>(xGm + static_cast<uint64_t>(n2XPos) * 3ULL), 0, 1, n2XCnt * 3U * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
                    if (curBuf == 0U) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); else set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                    mte2InFl[curBuf] = true;
                }
            }

            if (hasPrev) {
                if (drainedH1) DRAIN_RANGE_KD(midG, myCnt);
                else           DRAIN_RANGE_KD(0U, myCnt);
                FINISH_DRAIN_KD();
            }

            if (queuedCur) {
                hasPrev      = true;
                prevMSlot    = curMSlot;
                prevOffSlot  = curOffSlot;
                prevXPos     = curXPos;
                prevRepCur   = static_cast<uint32_t>(repCurQ);
                prevLastMask = lastMaskQ;
                curMSlot    ^= 1U;
            }
        } else {
            if (hasPrev) {
                DRAIN_RANGE_KD(0U, myCnt);
                FINISH_DRAIN_KD();
            }
            if (aliveCnt > 0U) {
                needRebroad = true;
                const uint8_t  repX     = static_cast<uint8_t>((curXCnt + 63U) >> 6);
                const uint32_t strideX  = static_cast<uint32_t>(repX) * 64U;
                const uint32_t tailBits = curXCnt & 63U;
                const uint64_t lastMask = (tailBits == 0U) ? ~0ULL : ((1ULL << tailBits) - 1ULL);
                set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                if (ignoreSame) {
                    vconv_s322f32(fbJF32, reinterpret_cast<__ubuf__ int32_t *>(payloadOff), repX, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                    vmuls(fbJF32, fbJF32, 0.25f, repX, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                    float xPosF = static_cast<float>(static_cast<int32_t>(curXPos));
                    vadds(fbJF32, fbJF32, xPosF, repX, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                }
                for (uint32_t ai = 0U; ai < myCnt; ai += 2U) {
                    const uint32_t gCnt    = MinU32(2U, myCnt - ai);
                    const uint8_t  totReps = static_cast<uint8_t>(gCnt * static_cast<uint32_t>(repX));
                    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    for (uint32_t g = 0U; g < gCnt; ++g) { float sv = -locY0S[ai + g]; vadds(fbTmpW + g * strideX, xP0, sv, repX, 1, 1, 8, 8); }
                    pipe_barrier(PIPE_V);
                    vmul(fbD2W, fbTmpW, fbTmpW, totReps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                    for (uint32_t g = 0U; g < gCnt; ++g) { float sv = -locY1S[ai + g]; vadds(fbTmpW + g * strideX, xP1, sv, repX, 1, 1, 8, 8); }
                    pipe_barrier(PIPE_V);
                    vmla(fbD2W, fbTmpW, fbTmpW, totReps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                    for (uint32_t g = 0U; g < gCnt; ++g) { float sv = -locY2S[ai + g]; vadds(fbTmpW + g * strideX, xP2, sv, repX, 1, 1, 8, 8); }
                    pipe_barrier(PIPE_V);
                    vmla(fbD2W, fbTmpW, fbTmpW, totReps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                    for (uint32_t g = 0U; g < gCnt; ++g) {
                        vcmpvs_le(fbMaskW + g * 256U, fbD2W + g * strideX, r2Val, repX, 1, 1, 1, 8);
                        if (ignoreSame) { float qf = static_cast<float>(static_cast<int32_t>(myQOrigS[ai + g])); vcmpvs_ne(fbMaskNe + g * 256U, fbJF32, qf, repX, 1, 1, 1, 8); }
                    }
                    if (ignoreSame) {
                        pipe_barrier(PIPE_V);
                        vand(reinterpret_cast<__ubuf__ int16_t *>(fbMaskW), reinterpret_cast<__ubuf__ int16_t *>(fbMaskW), reinterpret_cast<__ubuf__ int16_t *>(fbMaskNe), static_cast<uint8_t>(gCnt), 1, 1, 1, 8, 8, 8);
                    }
                    set_flag(PIPE_V, PIPE_S, EVENT_ID1); wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
                    for (uint32_t g = 0U; g < gCnt; ++g) {
                        const uint32_t idx = ai + g;
                        uint32_t f = static_cast<uint32_t>(fillS[idx]);
                        if (f >= maxNb) continue;
                        __ubuf__ int32_t *dstJ = resLoc + idx * padK4;
                        const __ubuf__ uint64_t *mw = reinterpret_cast<const __ubuf__ uint64_t *>(fbMaskW + g * 256U);
                        for (uint32_t w = 0U; w < static_cast<uint32_t>(repX) && f < maxNb; ++w) {
                            uint64_t m = mw[w] & ((w + 1U == static_cast<uint32_t>(repX)) ? lastMask : ~0ULL);
                            while (m != 0ULL && f < maxNb) {
                                uint64_t bt = m & (0ULL - m); m ^= bt;
                                const uint32_t pos = w * 64U + 63U - static_cast<uint32_t>(clz(bt));
                                dstJ[f++] = static_cast<int32_t>(curXPos + pos);
                            }
                        }
                        fillS[idx] = static_cast<uint8_t>(f);
                        if (f >= maxNb) { aliveCnt--; shrinkCredit++; }
                    }
                    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                }
                if (aliveCnt > 0U && shrinkCredit > 0U) {
                    float smn0 = 3.4e38f, smx0 = -3.4e38f, smn1 = 3.4e38f, smx1 = -3.4e38f, smn2 = 3.4e38f, smx2 = -3.4e38f;
                    for (uint32_t i = 0U; i < myCnt; ++i) {
                        if (static_cast<uint32_t>(fillS[i]) < maxNb) {
                            const float vy0 = locY0S[i], vy1 = locY1S[i], vy2 = locY2S[i];
                            if (vy0 < smn0) smn0 = vy0; if (vy0 > smx0) smx0 = vy0;
                            if (vy1 < smn1) smn1 = vy1; if (vy1 > smx1) smx1 = vy1;
                            if (vy2 < smn2) smn2 = vy2; if (vy2 > smx2) smx2 = vy2;
                        }
                    }
                    lo0 = smn0 - rPad; hi0 = smx0 + rPad;
                    lo1 = smn1 - rPad; hi1 = smx1 + rPad;
                    lo2 = smn2 - rPad; hi2 = smx2 + rPad;
                    shrinkCredit = 0U;
                }
                if (aliveCnt > 0U && hasNext) {
                    LAUNCH_STEP3_KD(nxtBuf, nextXCnt, nxtOffSlot);
                    const uint32_t n2XPos = nextXPos + nextXCnt;
                    if (n2XPos < N) {
                        const uint32_t n2XCnt = MinU32(2048U, N - n2XPos);
                        __ubuf__ uint8_t *dstRaw2 = (curBuf == 0U) ? xRaw0 : xRaw1;
                        copy_gm_to_ubuf_align_b8(dstRaw2, const_cast<__gm__ DT_X *>(xGm + static_cast<uint64_t>(n2XPos) * 3ULL), 0, 1, n2XCnt * 3U * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
                        if (curBuf == 0U) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); else set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                        mte2InFl[curBuf] = true;
                    }
                }
            }
        }

        curXPos    = nextXPos;
        curXCnt    = nextXCnt;
        curOffSlot = nxtOffSlot;
        curBuf     = nxtBuf;
    }

    if (step3Pending) {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        step3Pending = false;
    } else if (hasPrev) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    }
    if (hasPrev) {
        DRAIN_RANGE_KD(0U, myCnt);
        FINISH_DRAIN_KD();
    }
    #undef LAUNCH_STEP3_KD
    #undef DRAIN_RANGE_KD
    #undef FINISH_DRAIN_KD
    if (offDirty[0]) { wait_flag(PIPE_S, PIPE_V, EVENT_ID1); offDirty[0] = false; }
    if (offDirty[1]) { wait_flag(PIPE_S, PIPE_V, EVENT_ID2); offDirty[1] = false; }
    if (offDirty[2]) { wait_flag(PIPE_S, PIPE_V, EVENT_ID3); offDirty[2] = false; }
    if (mDirty[0])   { wait_flag(PIPE_S, PIPE_V, EVENT_ID4); mDirty[0] = false; }
    if (mDirty[1])   { wait_flag(PIPE_S, PIPE_V, EVENT_ID5); mDirty[1] = false; }
    if (mte2InFl[0]) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); mte2InFl[0] = false; }
    if (mte2InFl[1]) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); mte2InFl[1] = false; }

    if (padK4 == 8U) {
        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(resRow0), myQOrigUb, 1, 8, repB1);
        pipe_barrier(PIPE_V);
        if (aliveCnt > 0U || maxNb < 8U) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            for (uint32_t i = 0U; i < myCnt; ++i) {
                const uint32_t f = static_cast<uint32_t>(fillS[i]);
                for (uint32_t k = f; k < maxNb; ++k) resRow0[i * 8U + k] = -1;
            }
        }
    } else {
        for (uint32_t i = 0U; i < myCnt; ++i) {
            const uint32_t f = static_cast<uint32_t>(fillS[i]);
            const int32_t qOut = static_cast<int32_t>(myQOrigS[i]);
            __ubuf__ int32_t *dstQ = resRow0 + i * padK4;
            for (uint32_t k = 0U; k < f; ++k) dstQ[k] = qOut;
            for (uint32_t k = f; k < maxNb; ++k) dstQ[k] = -1;
        }
    }
    const uint8_t repS64 = static_cast<uint8_t>((myCnt * padK4 + 31U) >> 5);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_mask_norm(); set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vconv_s322s64(out64_0, resRow0, repS64, 1, 1, 8, 4);
    vconv_s322s64(out64_1, resLoc,  repS64, 1, 1, 8, 4);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    const uint32_t bytesPerQ = maxNb * 8U;
    for (uint32_t i = 0U; i < myCnt; ++i) {
        const uint64_t gmSlot = static_cast<uint64_t>(myQOrigS[i]) * static_cast<uint64_t>(maxNb);
        copy_ubuf_to_gm_align_b8(outRow0 + gmSlot, out64_0 + i * padK4, 0, 1, bytesPerQ, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b8(outRow1 + gmSlot, out64_1 + i * padK4, 0, 1, bytesPerQ, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

template <typename DT_X>
__aicore__ inline void RunStreamGeneral(
    const __gm__ DT_X *xGm, const __gm__ DT_X *yGm,
    const __gm__ int64_t *ptrX, const __gm__ int64_t *ptrY,
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1,
    uint32_t N, uint32_t M, uint32_t D, uint32_t B,
    uint32_t maxNb, uint32_t ignoreSame,
    uint32_t myY0, uint32_t myY1, uint32_t myCnt,
    float rVal, float r2Val)
{
    (void)rVal;
    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    const uint32_t totSlots = myCnt * maxNb;

    __ubuf__ uint32_t *gatherOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 0U);      // 4KB
    __ubuf__ uint32_t *locJPlus1 = reinterpret_cast<__ubuf__ uint32_t *>(ub + 4096U);   // 4KB (1..1024)
    __ubuf__ uint8_t  *xRaw0     = reinterpret_cast<__ubuf__ uint8_t *>(ub + 8192U);    // 12KB
    __ubuf__ uint8_t  *xRaw1     = reinterpret_cast<__ubuf__ uint8_t *>(ub + 20480U);   // 12KB
    __ubuf__ float    *xF32Buf   = reinterpret_cast<__ubuf__ float *>(ub + 32768U);     // 12KB
    __ubuf__ float    *x0        = reinterpret_cast<__ubuf__ float *>(ub + 45056U);     // 4KB
    __ubuf__ float    *x1        = reinterpret_cast<__ubuf__ float *>(ub + 49152U);     // 4KB
    __ubuf__ float    *x2        = reinterpret_cast<__ubuf__ float *>(ub + 53248U);     // 4KB
    __ubuf__ float    *xNorm     = reinterpret_cast<__ubuf__ float *>(ub + 57344U);     // 4KB
    __ubuf__ uint8_t  *yRaw      = reinterpret_cast<__ubuf__ uint8_t *>(ub + 61440U);   // 1KB
    __ubuf__ float    *yF32Buf   = reinterpret_cast<__ubuf__ float *>(ub + 62464U);     // 1KB
    __ubuf__ int64_t  *ubPtrX    = reinterpret_cast<__ubuf__ int64_t *>(ub + 63488U);   // 256B
    __ubuf__ int64_t  *ubPtrY    = reinterpret_cast<__ubuf__ int64_t *>(ub + 63744U);   // 256B
    __ubuf__ float    *d2W       = reinterpret_cast<__ubuf__ float *>(ub + 65536U);
    __ubuf__ float    *tmpW      = reinterpret_cast<__ubuf__ float *>(ub + 98304U);
    __ubuf__ uint64_t *maskHi    = reinterpret_cast<__ubuf__ uint64_t *>(ub + 131072U); // 4KB (32 * 128B)
    __ubuf__ uint64_t *maskLo    = reinterpret_cast<__ubuf__ uint64_t *>(ub + 135168U); // 4KB
    __ubuf__ uint64_t *maskDiff  = reinterpret_cast<__ubuf__ uint64_t *>(ub + 139264U); // 4KB
    __ubuf__ int32_t  *resUb     = reinterpret_cast<__ubuf__ int32_t *>(ub + 147456U);  // 16KB
    __ubuf__ float    *chkMax    = reinterpret_cast<__ubuf__ float *>(ub + 163840U);    // 256B

    copy_gm_to_ubuf_align_b8(yRaw, const_cast<__gm__ DT_X *>(yGm + static_cast<uint64_t>(myY0) * D), 0, 1, myCnt * D * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
    if (B > 1U) {
        copy_gm_to_ubuf_align_b8(ubPtrX, const_cast<__gm__ int64_t *>(ptrX), 0, 1, (B + 1U) * 8U, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b8(ubPtrY, const_cast<__gm__ int64_t *>(ptrY), 0, 1, (B + 1U) * 8U, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);

    FastInitSeqVec(locJPlus1, X_BLK >> 6, 1U, 0U);
    vmuls(reinterpret_cast<__ubuf__ int32_t *>(gatherOff), reinterpret_cast<__ubuf__ int32_t *>(locJPlus1), static_cast<int32_t>(D * 4U), X_BLK >> 6, 1, 1, 8, 8);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(locJPlus1), reinterpret_cast<__ubuf__ int32_t *>(locJPlus1), 1, X_BLK >> 6, 1, 1, 8, 8);
    vector_dup(resUb, static_cast<int32_t>(-1), static_cast<uint8_t>((totSlots + 63U) >> 6), 1, 1, 8, 8);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    if constexpr (sizeof(DT_X) == 2U) {
        vconv_f162f32(yF32Buf, reinterpret_cast<__ubuf__ half *>(yRaw), static_cast<uint8_t>((myCnt * D + 63U) >> 6), 1, 1, 8, 4);
        set_flag(PIPE_V, PIPE_S, EVENT_ID1); wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    }
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);

    int64_t pxArr[17], pyArr[17];
    if (B == 1U) { pxArr[0] = 0; pxArr[1] = static_cast<int64_t>(N); pyArr[0] = 0; pyArr[1] = static_cast<int64_t>(M); }
    else {
        for (uint32_t i = 0U; i <= B; ++i) { pxArr[i] = ubPtrX[i]; pyArr[i] = ubPtrY[i]; }
        pxArr[0] = 0; pxArr[B] = static_cast<int64_t>(N); pyArr[0] = 0; pyArr[B] = static_cast<int64_t>(M);
    }

    __ubuf__ float *ySrcF32 = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(yRaw) : yF32Buf;
    float y0A[64], y1A[64], y2A[64], neg2y0[64], neg2y1[64], neg2y2[64], yNormR2[64];
    float maxYN = 0.0f;
    for (uint32_t q = 0U; q < myCnt; ++q) {
        const float a = ySrcF32[q * D + 0U];
        const float b = ySrcF32[q * D + 1U];
        const float c = (D == 3U) ? ySrcF32[q * D + 2U] : 0.0f;
        y0A[q] = a; y1A[q] = b; y2A[q] = c;
        neg2y0[q] = -2.0f * a; neg2y1[q] = -2.0f * b; neg2y2[q] = -2.0f * c;
        const float yn = a * a + b * b + c * c;
        if (yn > maxYN) maxYN = yn;
        yNormR2[q] = yn - r2Val;
    }
    const bool yNormOk = (maxYN <= 64.0f);
    float posEps = (r2Val > 64.0f ? r2Val : 64.0f) * 1.0e-6f + 2.0e-5f;
    float negEps = -posEps;

    uint32_t found[64], activeIdx[64];
    for (uint32_t b = 0U; b < B; ++b) {
        int64_t ys64 = pyArr[b], ye64 = pyArr[b + 1U], xs64 = pxArr[b], xe64 = pxArr[b + 1U];
        if (ys64 < 0) ys64 = 0; if (ye64 > static_cast<int64_t>(M)) ye64 = static_cast<int64_t>(M);
        if (xs64 < 0) xs64 = 0; if (xe64 > static_cast<int64_t>(N)) xe64 = static_cast<int64_t>(N);
        if (ys64 >= ye64 || xs64 >= xe64) continue;
        const uint32_t qS = MaxU32(myY0, static_cast<uint32_t>(ys64)), qE = MinU32(myY1, static_cast<uint32_t>(ye64));
        if (qS >= qE) continue;
        const uint32_t xs = static_cast<uint32_t>(xs64), xe = static_cast<uint32_t>(xe64);

        uint32_t activeCnt = 0U;
        for (uint32_t qIdx = qS; qIdx < qE; ++qIdx) { const uint32_t q = qIdx - myY0; found[q] = 0U; activeIdx[activeCnt++] = q; }

        uint32_t xPos = xs, bufIdx = 0U;
        uint32_t curBlk = (activeCnt > 16U && activeCnt <= 32U && yNormOk) ? 512U : 1024U;
        {
            const uint32_t firstCnt = MinU32(curBlk, xe - xPos);
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf_align_b8(xRaw0, const_cast<__gm__ DT_X *>(xGm + static_cast<uint64_t>(xPos) * D), 0, 1, firstCnt * D * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }

        while (xPos < xe && activeCnt > 0U) {
            const uint32_t xCnt = MinU32(curBlk, xe - xPos), nextPos = xPos + xCnt;
            const bool hasNext = (nextPos < xe);
            const uint32_t nextBlk = (activeCnt > 16U && activeCnt <= 32U && yNormOk) ? 512U : 1024U;
            __ubuf__ uint8_t *curRaw = (bufIdx == 0U) ? xRaw0 : xRaw1, *nxtRaw = (bufIdx == 0U) ? xRaw1 : xRaw0;
            if (hasNext) copy_gm_to_ubuf_align_b8(nxtRaw, const_cast<__gm__ DT_X *>(xGm + static_cast<uint64_t>(nextPos) * D), 0, 1, MinU32(nextBlk, xe - nextPos) * D * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if (hasNext) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            const uint32_t repX = (xCnt + 63U) >> 6;
            const uint8_t repX8 = static_cast<uint8_t>(repX);
            set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            __ubuf__ float *xF32Ptr = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(curRaw) : xF32Buf;
            if constexpr (sizeof(DT_X) == 2U) {
                vconv_f162f32(xF32Buf, reinterpret_cast<__ubuf__ half *>(curRaw), static_cast<uint8_t>((xCnt * D + 63U) >> 6), 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
            }
            const uint32_t xF32BaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(xF32Ptr));
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(x0), gatherOff, xF32BaseU + 0U, 8, repX8);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(x1), gatherOff, xF32BaseU + 4U, 8, repX8);
            if (D == 3U) vgather(reinterpret_cast<__ubuf__ uint32_t *>(x2), gatherOff, xF32BaseU + 8U, 8, repX8);
            pipe_barrier(PIPE_V);

            bool useVaxpy = yNormOk;
            if (useVaxpy) {
                vmul(xNorm, x0, x0, repX8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vmla(xNorm, x1, x1, repX8, 1, 1, 1, 8, 8, 8);
                if (D == 3U) { pipe_barrier(PIPE_V); vmla(xNorm, x2, x2, repX8, 1, 1, 1, 8, 8, 8); }
                pipe_barrier(PIPE_V);
                const uint32_t xTail = xCnt & 63U;
                if (xTail != 0U) {
                    set_vector_mask(0ULL, ~((1ULL << xTail) - 1ULL));
                    vector_dup(xNorm + (xCnt & ~63U), 0.0f, 1, 1, 1, 8, 8);
                    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    pipe_barrier(PIPE_V);
                }
                vcmax(chkMax, xNorm, repX8, 1, 1, 8, ONLY_VALUE);
                if (repX > 1U) {
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, (1ULL << repX) - 1ULL);
                    vcmax(chkMax, chkMax, 1, 1, 1, 8, ONLY_VALUE);
                    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                }
            }

            const uint32_t strideW = curBlk;
            uint32_t newActive = 0U;
            bool forceExact = !useVaxpy;
            for (int pass = 0; pass < 2; ++pass) {
                const bool curVaxpy = !forceExact;
                const uint32_t batchW = curVaxpy ? ((strideW == 512U) ? 32U : 16U) : ((strideW == 512U) ? 16U : 8U);
                __ubuf__ uint32_t *hitW = reinterpret_cast<__ubuf__ uint32_t *>(d2W);
                newActive = 0U;
                bool chunkAborted = false;

                for (uint32_t ai = 0U; ai < activeCnt; ai += batchW) {
                    const uint32_t gCnt = MinU32(batchW, activeCnt - ai);
                    float rN[32], r20[32], r21[32], r22[32];
                    for (uint32_t g = 0U; g < gCnt; ++g) {
                        const uint32_t q = activeIdx[ai + g];
                        if (curVaxpy) { rN[g] = yNormR2[q]; r20[g] = neg2y0[q]; r21[g] = neg2y1[q]; if (D == 3U) r22[g] = neg2y2[q]; }
                        else { r20[g] = -y0A[q]; r21[g] = -y1A[q]; if (D == 3U) r22[g] = -y2A[q]; }
                    }
                    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    if (curVaxpy) {
                        for (uint32_t g = 0U; g < gCnt; ++g) vadds(d2W + g * strideW, xNorm, rN[g], repX8, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        for (uint32_t g = 0U; g < gCnt; ++g) vaxpy(d2W + g * strideW, x0, r20[g], repX8, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        for (uint32_t g = 0U; g < gCnt; ++g) vaxpy(d2W + g * strideW, x1, r21[g], repX8, 1, 1, 8, 8);
                        if (D == 3U) {
                            pipe_barrier(PIPE_V);
                            for (uint32_t g = 0U; g < gCnt; ++g) vaxpy(d2W + g * strideW, x2, r22[g], repX8, 1, 1, 8, 8);
                        }
                        pipe_barrier(PIPE_V);
                        for (uint32_t g = 0U; g < gCnt; ++g) {
                            vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(maskHi + g * 16U), d2W + g * strideW, posEps, repX8, 1, 1, 1, 8);
                            vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(maskLo + g * 16U), d2W + g * strideW, negEps, repX8, 1, 1, 1, 8);
                        }
                        pipe_barrier(PIPE_V);
                        vsub(reinterpret_cast<__ubuf__ int16_t *>(maskDiff), reinterpret_cast<__ubuf__ int16_t *>(maskHi), reinterpret_cast<__ubuf__ int16_t *>(maskLo), static_cast<uint8_t>((gCnt + 1U) >> 1), 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                        __ubuf__ int16_t *md16 = reinterpret_cast<__ubuf__ int16_t *>(maskDiff);
                        const uint8_t repG = static_cast<uint8_t>(gCnt);
                        if (strideW == 1024U) {
                            set_vector_mask(0ULL, 0x00000000FFFFFFFFULL); vor(md16, md16, md16 + 32U, repG, 1, 1, 1, 4, 4, 4); pipe_barrier(PIPE_V);
                        }
                        set_vector_mask(0ULL, 0x000000000000FFFFULL); vor(md16, md16, md16 + 16U, repG, 1, 1, 1, 4, 4, 4);
                        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    } else {
                        for (uint32_t g = 0U; g < gCnt; ++g) vadds(tmpW + g * strideW, x0, r20[g], repX8, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        for (uint32_t g = 0U; g < gCnt; ++g) vmul(d2W + g * strideW, tmpW + g * strideW, tmpW + g * strideW, repX8, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                        for (uint32_t g = 0U; g < gCnt; ++g) vadds(tmpW + g * strideW, x1, r21[g], repX8, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        for (uint32_t g = 0U; g < gCnt; ++g) vmla(d2W + g * strideW, tmpW + g * strideW, tmpW + g * strideW, repX8, 1, 1, 1, 8, 8, 8);
                        if (D == 3U) {
                            pipe_barrier(PIPE_V);
                            for (uint32_t g = 0U; g < gCnt; ++g) vadds(tmpW + g * strideW, x2, r22[g], repX8, 1, 1, 8, 8);
                            pipe_barrier(PIPE_V);
                            for (uint32_t g = 0U; g < gCnt; ++g) vmla(d2W + g * strideW, tmpW + g * strideW, tmpW + g * strideW, repX8, 1, 1, 1, 8, 8, 8);
                        }
                        pipe_barrier(PIPE_V);
                        for (uint32_t g = 0U; g < gCnt; ++g) vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(maskHi + g * 16U), d2W + g * strideW, r2Val, repX8, 1, 1, 1, 8);
                    }
                    pipe_barrier(PIPE_V);
                    if (maxNb < 64U) {
                        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(hitW), 0, static_cast<uint8_t>(gCnt), 1, 1, static_cast<uint8_t>(strideW >> 3), static_cast<uint8_t>(strideW >> 3));
                    } else {
                        for (uint32_t g = 0U; g < gCnt; ++g) vector_dup(reinterpret_cast<__ubuf__ int32_t *>(hitW + g * strideW), 0, 2, 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(xCnt));
                    for (uint32_t g = 0U; g < gCnt; ++g) vreducev2(hitW + g * strideW, locJPlus1, reinterpret_cast<__ubuf__ uint32_t *>(maskHi + g * 16U), 1, 1, 0, 8, 0);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

                    if (curVaxpy && ai == 0U && chkMax[0] > 64.0f) {
                        forceExact = true; chunkAborted = true; break;
                    }

                    for (uint32_t g = 0U; g < gCnt; ++g) {
                        const uint32_t q = activeIdx[ai + g];
                        __ubuf__ uint32_t *h = hitW + g * strideW;
                        uint32_t hv = h[0];
                        if (hv == 0U) { activeIdx[newActive++] = q; continue; }
                        bool needVerify = false;
                        if (curVaxpy) {
                            const __ubuf__ uint64_t *md = maskDiff + g * 16U;
                            needVerify = ((md[0] | md[1] | md[2] | md[3]) != 0ULL);
                        }
                        const uint32_t qIdx = myY0 + q;
                        __ubuf__ int32_t *dst = resUb + q * maxNb;
                        uint32_t f = found[q];
                        const float y0v = y0A[q], y1v = y1A[q], y2v = y2A[q];
                        uint32_t k = 0U;
                        while (hv != 0U && k < xCnt) {
                            const uint32_t locJ = hv - 1U;
                            const uint32_t jIdx = xPos + locJ;
                            if (!(ignoreSame && jIdx == qIdx)) {
                                bool ok = true;
                                if (needVerify) {
                                    const float dx0 = x0[locJ] - y0v;
                                    const float dx1 = x1[locJ] - y1v;
                                    const float dx2 = (D == 3U) ? (x2[locJ] - y2v) : 0.0f;
                                    ok = (dx0 * dx0 + dx1 * dx1 + dx2 * dx2 <= r2Val);
                                }
                                if (ok) {
                                    dst[f++] = static_cast<int32_t>(jIdx);
                                    if (f == maxNb) break;
                                }
                            }
                            k++;
                            hv = (k < xCnt) ? h[k] : 0U;
                        }
                        found[q] = f;
                        if (f < maxNb) activeIdx[newActive++] = q;
                    }
                }
                if (!chunkAborted) break;
            }
            activeCnt = newActive;
            if (hasNext) {
                if (activeCnt == 0U) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                else { set_flag(PIPE_S, PIPE_MTE2, EVENT_ID3); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID3); }
            }
            xPos = nextPos; curBlk = nextBlk; bufIdx ^= 1U;
        }
    }

    FlushContiguousResults(myY0, myCnt, maxNb, maxNb, resUb, outRow0, outRow1, ub);
}

__aicore__ inline void ComputeDualBucketTablesU16Opt(
    const __gm__ int16_t *allHistX,
    const __gm__ int16_t *allHistY,
    uint32_t bid, uint32_t numCores, uint32_t T,
    uint32_t nbX, uint32_t myXMax,
    uint32_t nbY, uint32_t myYMax,
    __ubuf__ uint32_t *bStartXOut, __ubuf__ uint32_t *bLenXOut, __ubuf__ uint32_t *myDstXOut,
    __ubuf__ uint32_t *bStartYOut, __ubuf__ uint32_t *bLenYOut, __ubuf__ uint32_t *myDstYOut,
    __ubuf__ uint8_t *scratchUb)
{
    __ubuf__ int16_t  *allHist16Ub = reinterpret_cast<__ubuf__ int16_t *>(scratchUb + 0U);
    __ubuf__ float    *padA        = reinterpret_cast<__ubuf__ float *>(scratchUb + 40960U);
    __ubuf__ float    *totF32      = reinterpret_cast<__ubuf__ float *>(scratchUb + 41984U);
    __ubuf__ float    *padB        = reinterpret_cast<__ubuf__ float *>(scratchUb + 44032U);
    __ubuf__ float    *tmpF32      = reinterpret_cast<__ubuf__ float *>(scratchUb + 45056U);
    __ubuf__ float    *preF32      = reinterpret_cast<__ubuf__ float *>(scratchUb + 47104U);
    __ubuf__ float    *lenF32      = reinterpret_cast<__ubuf__ float *>(scratchUb + 49152U);
    __ubuf__ int16_t  *acc16A      = reinterpret_cast<__ubuf__ int16_t *>(scratchUb + 51200U);
    __ubuf__ int16_t  *acc16B      = reinterpret_cast<__ubuf__ int16_t *>(scratchUb + 52224U);
    __ubuf__ int16_t  *acc16C      = reinterpret_cast<__ubuf__ int16_t *>(scratchUb + 53248U);
    __ubuf__ int16_t  *acc16D      = reinterpret_cast<__ubuf__ int16_t *>(scratchUb + 54272U);
    __ubuf__ uint32_t *shOff1      = reinterpret_cast<__ubuf__ uint32_t *>(scratchUb + 55296U);
    __ubuf__ uint32_t *shOff2      = reinterpret_cast<__ubuf__ uint32_t *>(scratchUb + 57344U);
    __ubuf__ uint32_t *shOff4      = reinterpret_cast<__ubuf__ uint32_t *>(scratchUb + 59392U);

    copy_gm_to_ubuf_align_b8(allHist16Ub, const_cast<__gm__ int16_t *>(allHistX), 0, 1, numCores * T * 2U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    const uint8_t repT = static_cast<uint8_t>(T >> 6);
    const uint8_t repT16 = static_cast<uint8_t>(T >> 7);
    const uint32_t totBaseM64 = static_cast<uint32_t>(reinterpret_cast<uint64_t>(totF32 - 64U));

    FastInitSeqVec(shOff1, repT, 4U, 256U - 4U);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(shOff2), reinterpret_cast<__ubuf__ int32_t *>(shOff1), -4,  repT, 1, 1, 8, 8);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(shOff4), reinterpret_cast<__ubuf__ int32_t *>(shOff1), -12, repT, 1, 1, 8, 8);
    vector_dup(padA,   0.0f, 4,    1, 1, 8, 8);
    vector_dup(padB,   0.0f, 4,    1, 1, 8, 8);
    vector_dup(totF32, 0.0f, repT, 1, 1, 8, 8);
    vector_dup(preF32, 0.0f, repT, 1, 1, 8, 8);

    #define SUM_HIST_I16_OPT(cStart, cEnd, dstF32, chunkLim) do { \
        uint32_t _c = (cStart); \
        const uint32_t _cEnd = (cEnd); \
        const uint32_t _cLim = (chunkLim); \
        while (_c < _cEnd) { \
            const uint32_t _segEnd = MinU32(_cEnd, _c + _cLim); \
            const uint32_t _segLen = _segEnd - _c; \
            if (_segLen == 1U) { \
                vconv_s162f32(tmpF32, allHist16Ub + _c * T, repT, 1, 1, 8, 4); pipe_barrier(PIPE_V); \
                vadd((dstF32), (dstF32), tmpF32, repT, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
                _c = _segEnd; \
            } else { \
                if (_segLen >= 4U) { \
                    vadd(acc16A, allHist16Ub + (_c + 0U) * T, allHist16Ub + (_c + 1U) * T, repT16, 1, 1, 1, 8, 8, 8); \
                    vadd(acc16B, allHist16Ub + (_c + 2U) * T, allHist16Ub + (_c + 3U) * T, repT16, 1, 1, 1, 8, 8, 8); \
                    _c += 4U; \
                    if (_c + 4U <= _segEnd) { \
                        vadd(acc16C, allHist16Ub + (_c + 0U) * T, allHist16Ub + (_c + 1U) * T, repT16, 1, 1, 1, 8, 8, 8); \
                        vadd(acc16D, allHist16Ub + (_c + 2U) * T, allHist16Ub + (_c + 3U) * T, repT16, 1, 1, 1, 8, 8, 8); \
                        _c += 4U; pipe_barrier(PIPE_V); \
                        while (_c + 4U <= _segEnd) { \
                            vadd(acc16A, acc16A, allHist16Ub + (_c + 0U) * T, repT16, 1, 1, 1, 8, 8, 8); \
                            vadd(acc16B, acc16B, allHist16Ub + (_c + 1U) * T, repT16, 1, 1, 1, 8, 8, 8); \
                            vadd(acc16C, acc16C, allHist16Ub + (_c + 2U) * T, repT16, 1, 1, 1, 8, 8, 8); \
                            vadd(acc16D, acc16D, allHist16Ub + (_c + 3U) * T, repT16, 1, 1, 1, 8, 8, 8); \
                            pipe_barrier(PIPE_V); _c += 4U; \
                        } \
                        vadd(acc16A, acc16A, acc16B, repT16, 1, 1, 1, 8, 8, 8); \
                        vadd(acc16C, acc16C, acc16D, repT16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
                        vadd(acc16A, acc16A, acc16C, repT16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
                    } else { \
                        pipe_barrier(PIPE_V); \
                        vadd(acc16A, acc16A, acc16B, repT16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
                    } \
                    while (_c < _segEnd) { \
                        vadd(acc16A, acc16A, allHist16Ub + _c * T, repT16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); ++_c; \
                    } \
                } else { \
                    vadd(acc16A, allHist16Ub + (_c + 0U) * T, allHist16Ub + (_c + 1U) * T, repT16, 1, 1, 1, 8, 8, 8); \
                    pipe_barrier(PIPE_V); _c += 2U; \
                    if (_c < _segEnd) { \
                        vadd(acc16A, acc16A, allHist16Ub + _c * T, repT16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); ++_c; \
                    } \
                } \
                vconv_s162f32(tmpF32, acc16A, repT, 1, 1, 8, 4); pipe_barrier(PIPE_V); \
                vadd((dstF32), (dstF32), tmpF32, repT, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
            } \
        } \
    } while (0)

    #define PREFIX_SUM_OUT_OPT(bStartOut_, bLenOut_, myDstOut_) do { \
        vadds(lenF32, totF32, 0.0f, repT, 1, 1, 8, 8); \
        vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t *>(bLenOut_), totF32, repT, 1, 1, 8, 8); \
        pipe_barrier(PIPE_V); \
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(tmpF32), shOff1, totBaseM64, 8, repT); pipe_barrier(PIPE_V); \
        vadd(totF32, totF32, tmpF32, repT, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(tmpF32), shOff2, totBaseM64, 8, repT); pipe_barrier(PIPE_V); \
        vadd(totF32, totF32, tmpF32, repT, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(tmpF32), shOff4, totBaseM64, 8, repT); pipe_barrier(PIPE_V); \
        vadd(totF32, totF32, tmpF32, repT, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
        vadd(tmpF32, totF32, totF32 - 8U,   repT, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
        vadd(totF32, tmpF32, tmpF32 - 16U,  repT, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
        vadd(tmpF32, totF32, totF32 - 32U,  repT, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
        vadd(totF32, tmpF32, tmpF32 - 64U,  repT, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
        vadd(tmpF32, totF32, totF32 - 128U, repT, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
        __ubuf__ float *_inclF32 = tmpF32; \
        if (T == 512U) { \
            vadd(totF32, tmpF32, tmpF32 - 256U, repT, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
            _inclF32 = totF32; \
        } \
        vsub(lenF32, _inclF32, lenF32, repT, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
        vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t *>(bStartOut_), lenF32, repT, 1, 1, 8, 8); \
        vadd(preF32, lenF32, preF32, repT, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
        vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t *>(myDstOut_), preF32, repT, 1, 1, 8, 8); \
    } while (0)

    const uint32_t chunkLimX = (nbX <= 32767U) ? numCores : MaxU32(1U, 32767U / MaxU32(1U, myXMax));
    const uint32_t chunkLimY = (nbY <= 32767U) ? numCores : MaxU32(1U, 32767U / MaxU32(1U, myYMax));

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    SUM_HIST_I16_OPT(0U, bid, preF32, chunkLimX);
    if (bid > 0U) { vadds(totF32, preF32, 0.0f, repT, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    SUM_HIST_I16_OPT(bid, numCores, totF32, chunkLimX);

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    copy_gm_to_ubuf_align_b8(allHist16Ub, const_cast<__gm__ int16_t *>(allHistY), 0, 1, numCores * T * 2U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    PREFIX_SUM_OUT_OPT(bStartXOut, bLenXOut, myDstXOut);

    pipe_barrier(PIPE_V);
    vector_dup(totF32, 0.0f, repT, 1, 1, 8, 8);
    vector_dup(preF32, 0.0f, repT, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    SUM_HIST_I16_OPT(0U, bid, preF32, chunkLimY);
    if (bid > 0U) { vadds(totF32, preF32, 0.0f, repT, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    SUM_HIST_I16_OPT(bid, numCores, totF32, chunkLimY);
    PREFIX_SUM_OUT_OPT(bStartYOut, bLenYOut, myDstYOut);

    #undef SUM_HIST_I16_OPT
    #undef PREFIX_SUM_OUT_OPT
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
}

template <typename DT_X, bool SHIFT_HALF>
__aicore__ inline uint32_t HashAndPack1536OneShotOpt(
    const __gm__ DT_X *ptsGm,
    uint32_t baseOff, uint32_t myStart, uint32_t myEnd,
    uint32_t D, uint32_t T, uint32_t axisBits, float invCell,
    float negOrigin0, float negOrigin1, float negOrigin2,
    __ubuf__ uint32_t *packEvenUb,
    __ubuf__ uint32_t *packOddUb,
    __ubuf__ uint32_t *runPackUb,
    __gm__ int16_t *allHistGm,
    uint32_t bid,
    __ubuf__ uint8_t *ub)
{
    const uint32_t cnt = (myEnd > myStart) ? (myEnd - myStart) : 0U;
    __ubuf__ int16_t *hist16Ub = reinterpret_cast<__ubuf__ int16_t *>(ub + 38912U);
    const uint8_t repT16 = static_cast<uint8_t>((T + 127U) >> 7);
    if (cnt == 0U) {
        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vector_dup(hist16Ub, static_cast<int16_t>(0), repT16, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm_align_b8(allHistGm + bid * T, hist16Ub, 0, 1, T * 2U, 0, 0, 0, 0);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
        return 0U;
    }

    const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);
    __ubuf__ float    *c0      = reinterpret_cast<__ubuf__ float *>(ub + 0U);      // 6KB
    __ubuf__ float    *c1      = reinterpret_cast<__ubuf__ float *>(ub + 6144U);   // 6KB
    __ubuf__ float    *c2      = reinterpret_cast<__ubuf__ float *>(ub + 12288U);  // 6KB
    __ubuf__ int32_t  *i0      = reinterpret_cast<__ubuf__ int32_t *>(ub + 18432U);// 6KB
    __ubuf__ uint32_t *origVec = reinterpret_cast<__ubuf__ uint32_t *>(ub + 24576U);// 6KB

    __ubuf__ uint32_t *gatherOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 30720U); // 6KB
    __ubuf__ uint8_t  *pRaw      = reinterpret_cast<__ubuf__ uint8_t *>(ub + 36864U);  // 18KB
    __ubuf__ float    *pF32Buf   = reinterpret_cast<__ubuf__ float *>(ub + 55296U);    // 18KB
    __ubuf__ int32_t  *i1        = reinterpret_cast<__ubuf__ int32_t *>(ub + 73728U);  // 6KB
    __ubuf__ int32_t  *i2        = reinterpret_cast<__ubuf__ int32_t *>(ub + 79872U);  // 6KB
    __ubuf__ float    *keyF32    = reinterpret_cast<__ubuf__ float *>(ub + 86016U);    // 6KB
    __ubuf__ int32_t  *maskVec   = reinterpret_cast<__ubuf__ int32_t *>(ub + 92160U);  // 256B

    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    copy_gm_to_ubuf_align_b8(pRaw, const_cast<__gm__ DT_X *>(ptsGm + static_cast<uint64_t>(baseOff + myStart) * D), 0, 1, cnt * D * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    FastInitSeqVec(origVec, rep, 1U, 0U);
    vmuls(reinterpret_cast<__ubuf__ int32_t *>(gatherOff), reinterpret_cast<__ubuf__ int32_t *>(origVec), static_cast<int32_t>(D * 4U), rep, 1, 1, 8, 8);
    if (D == 2U) vector_dup(c2, 0.0f, rep, 1, 1, 8, 8);
    const int32_t axisMask = static_cast<int32_t>((1U << axisBits) - 1U);
    const int32_t yMul = static_cast<int32_t>(1U << axisBits);
    vector_dup(maskVec, axisMask, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    __ubuf__ float *fPtr = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(pRaw) : pF32Buf;
    if constexpr (sizeof(DT_X) == 2U) {
        vconv_f162f32(pF32Buf, reinterpret_cast<__ubuf__ half *>(pRaw), static_cast<uint8_t>((cnt * D + 63U) >> 6), 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
    }
    const uint32_t fBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(fPtr));
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(c0), gatherOff, fBaseU + 0U, 8, rep);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(c1), gatherOff, fBaseU + 4U, 8, rep);
    if (D == 3U) vgather(reinterpret_cast<__ubuf__ uint32_t *>(c2), gatherOff, fBaseU + 8U, 8, rep);
    pipe_barrier(PIPE_V);

    float invCellF = invCell, nO0 = negOrigin0, nO1 = negOrigin1, nO2 = negOrigin2;
    const bool useOrigin = (nO0 != 0.0f || nO1 != 0.0f || nO2 != 0.0f);
    if (useOrigin) {
        vadds(reinterpret_cast<__ubuf__ float *>(i0), c0, nO0, rep, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ float *>(i1), c1, nO1, rep, 1, 1, 8, 8);
        if (D == 3U) vadds(reinterpret_cast<__ubuf__ float *>(i2), c2, nO2, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(reinterpret_cast<__ubuf__ float *>(i0), reinterpret_cast<__ubuf__ float *>(i0), invCellF, rep, 1, 1, 8, 8);
        vmuls(reinterpret_cast<__ubuf__ float *>(i1), reinterpret_cast<__ubuf__ float *>(i1), invCellF, rep, 1, 1, 8, 8);
        if (D == 3U) vmuls(reinterpret_cast<__ubuf__ float *>(i2), reinterpret_cast<__ubuf__ float *>(i2), invCellF, rep, 1, 1, 8, 8);
    } else {
        vmuls(reinterpret_cast<__ubuf__ float *>(i0), c0, invCellF, rep, 1, 1, 8, 8);
        vmuls(reinterpret_cast<__ubuf__ float *>(i1), c1, invCellF, rep, 1, 1, 8, 8);
        if (D == 3U) vmuls(reinterpret_cast<__ubuf__ float *>(i2), c2, invCellF, rep, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if constexpr (SHIFT_HALF) {
        vadds(reinterpret_cast<__ubuf__ float *>(i0), reinterpret_cast<__ubuf__ float *>(i0), 0.5f, rep, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ float *>(i1), reinterpret_cast<__ubuf__ float *>(i1), 0.5f, rep, 1, 1, 8, 8);
        if (D == 3U) vadds(reinterpret_cast<__ubuf__ float *>(i2), reinterpret_cast<__ubuf__ float *>(i2), 0.5f, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vmins(reinterpret_cast<__ubuf__ float *>(i0), reinterpret_cast<__ubuf__ float *>(i0), 1.0e7f, rep, 1, 1, 8, 8);
    vmins(reinterpret_cast<__ubuf__ float *>(i1), reinterpret_cast<__ubuf__ float *>(i1), 1.0e7f, rep, 1, 1, 8, 8);
    if (D == 3U) vmins(reinterpret_cast<__ubuf__ float *>(i2), reinterpret_cast<__ubuf__ float *>(i2), 1.0e7f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmaxs(reinterpret_cast<__ubuf__ float *>(i0), reinterpret_cast<__ubuf__ float *>(i0), -1.0e7f, rep, 1, 1, 8, 8);
    vmaxs(reinterpret_cast<__ubuf__ float *>(i1), reinterpret_cast<__ubuf__ float *>(i1), -1.0e7f, rep, 1, 1, 8, 8);
    if (D == 3U) vmaxs(reinterpret_cast<__ubuf__ float *>(i2), reinterpret_cast<__ubuf__ float *>(i2), -1.0e7f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32f(i0, reinterpret_cast<__ubuf__ float *>(i0), rep, 1, 1, 8, 8);
    vconv_f322s32f(i1, reinterpret_cast<__ubuf__ float *>(i1), rep, 1, 1, 8, 8);
    if (D == 3U) vconv_f322s32f(i2, reinterpret_cast<__ubuf__ float *>(i2), rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(reinterpret_cast<__ubuf__ int16_t *>(i0), reinterpret_cast<__ubuf__ int16_t *>(i0), reinterpret_cast<__ubuf__ int16_t *>(maskVec), rep, 1, 1, 1, 8, 8, 0);
    vand(reinterpret_cast<__ubuf__ int16_t *>(i1), reinterpret_cast<__ubuf__ int16_t *>(i1), reinterpret_cast<__ubuf__ int16_t *>(maskVec), rep, 1, 1, 1, 8, 8, 0);
    if (D == 3U) vand(reinterpret_cast<__ubuf__ int16_t *>(i2), reinterpret_cast<__ubuf__ int16_t *>(i2), reinterpret_cast<__ubuf__ int16_t *>(maskVec), rep, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    if (D == 3U) {
        vmuls(i0, i0, static_cast<int32_t>(64), rep, 1, 1, 8, 8);
        vmuls(i1, i1, static_cast<int32_t>(8),  rep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vadd(i0, i0, i1, rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vadd(i0, i0, i2, rep, 1, 1, 1, 8, 8, 8);
    } else {
        vmuls(i1, i1, yMul, rep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vadd(i0, i1, i0, rep, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vmuls(i1, i0, static_cast<int32_t>(2048), rep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vadd(i1, i1, reinterpret_cast<__ubuf__ int32_t *>(origVec), rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vconv_s322f32(keyF32, i1, rep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vmuls(keyF32, keyF32, -1.0f, rep, 1, 1, 8, 8); pipe_barrier(PIPE_V);

    __ubuf__ uint32_t *payloadOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 30720U); // 6KB
    __ubuf__ uint32_t *extractOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 36864U); // 6KB
    __ubuf__ float    *propA      = reinterpret_cast<__ubuf__ float *>(ub + 43008U);    // 12KB
    __ubuf__ float    *propB      = reinterpret_cast<__ubuf__ float *>(ub + 55296U);    // 12KB
    __ubuf__ uint32_t *permOff    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 67584U); // 6KB
    uint32_t padN = 1536U;
    if (cnt <= 64U) padN = 64U; else if (cnt <= 128U) padN = 128U; else if (cnt <= 256U) padN = 256U; else if (cnt <= 512U) padN = 512U; else if (cnt <= 1024U) padN = 1024U;
    const uint8_t repPad = static_cast<uint8_t>(padN >> 6);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3); wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    FastInitSeqVec(payloadOff, repPad, 4U, 0U);
    vmuls(reinterpret_cast<__ubuf__ int32_t *>(extractOff), reinterpret_cast<__ubuf__ int32_t *>(payloadOff), 2, repPad, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(extractOff), reinterpret_cast<__ubuf__ int32_t *>(extractOff), 4, repPad, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    HardwareSortPerm(cnt, keyF32, payloadOff, extractOff, propA, propB, permOff);

    __ubuf__ uint32_t *soaBase    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 30720U); // 24KB: s0[1536], s1[1536], s2[1536], sJ[1536]
    __ubuf__ uint32_t *s0 = soaBase + 0U, *s1 = soaBase + 1536U, *s2 = soaBase + 3072U, *sJ = soaBase + 4608U;
    __ubuf__ int32_t  *sBkt       = reinterpret_cast<__ubuf__ int32_t *>(ub + 55296U); // 6KB
    __ubuf__ uint32_t *trans16Off = reinterpret_cast<__ubuf__ uint32_t *>(ub + 73728U); // 8KB (stride 6144B!)

    set_flag(PIPE_V, PIPE_S, EVENT_ID3); wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    FastInitTranspose16Off512(trans16Off, 6144U);
    vgather(s0, permOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(c0)), 8, rep);
    vgather(s1, permOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(c1)), 8, rep);
    vgather(s2, permOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(c2)), 8, rep);
    vgather(sJ, permOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(origVec)), 8, rep);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(sBkt), permOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(i0)), 8, rep);
    pipe_barrier(PIPE_V);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(sJ), reinterpret_cast<__ubuf__ int32_t *>(sJ), static_cast<int32_t>(baseOff + myStart), rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    const uint32_t soaBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(soaBase));
    for (uint32_t chunk = 0U; chunk < cnt; chunk += 512U) {
        const uint32_t cN = MinU32(512U, cnt - chunk);
        const uint8_t cRep = static_cast<uint8_t>((cN + 63U) >> 6);
        vgather(packEvenUb + chunk * 4U, trans16Off, soaBaseU + chunk * 4U,      8, static_cast<uint8_t>(cRep * 4U));
        vgather(packOddUb  + chunk * 4U, trans16Off, soaBaseU + chunk * 4U + 4U, 8, static_cast<uint8_t>(cRep * 4U));
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID3); wait_flag(PIPE_V, PIPE_S, EVENT_ID3);

    __ubuf__ uint32_t *shRleOff  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 0U);      // 6KB
    __ubuf__ float    *sBktPad   = reinterpret_cast<__ubuf__ float *>(ub + 6144U);      // 256B
    __ubuf__ float    *sBktF     = reinterpret_cast<__ubuf__ float *>(ub + 6400U);      // 6KB
    __ubuf__ float    *sBktPrev  = reinterpret_cast<__ubuf__ float *>(ub + 12800U);     // 6KB
    __ubuf__ uint32_t *bndMask   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 19200U);  // 256B
    __ubuf__ uint32_t *rleBkts   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 19456U);  // 6KB
    __ubuf__ uint32_t *rleStarts = reinterpret_cast<__ubuf__ uint32_t *>(ub + 25600U);  // 6KB
    __ubuf__ uint32_t *origP1    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 31744U);  // 6KB

    FastInitSeqVec(shRleOff, rep, 4U, 256U - 4U);
    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vector_dup(sBktPad, -1.0f, 1, 1, 1, 8, 8);
    vector_dup(hist16Ub, static_cast<int16_t>(0), repT16, 1, 1, 8, 8);
    vconv_s322f32(sBktF, sBkt, rep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(sBktPrev), shRleOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(sBktPad)), 8, rep); pipe_barrier(PIPE_V);
    vsub(sBktPrev, sBktF, sBktPrev, rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vcmpvs_ne(reinterpret_cast<__ubuf__ uint8_t *>(bndMask), sBktPrev, 0.0f, rep, 1, 1, 1, 8); pipe_barrier(PIPE_V);
    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
    vreducev2(rleBkts,   reinterpret_cast<__ubuf__ uint32_t *>(sBkt), bndMask, 1, 1, 0, 8, 0);
    vreducev2(rleStarts, origVec,                                      bndMask, 1, 1, 0, 8, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const uint32_t nR = static_cast<uint32_t>(get_rsvd_cnt());
    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    uint32_t nRuns = 0U;
    if (nR > 0U) {
        rleStarts[nR] = cnt;
        uint32_t k0 = rleStarts[0];
        for (uint32_t r = 0U; r < nR; ++r) {
            const uint32_t b = rleBkts[r];
            const uint32_t k1 = rleStarts[r + 1U];
            uint32_t rem = k1 - k0, curK = k0;
            hist16Ub[b] = static_cast<int16_t>(rem);
            while (rem > 0U) {
                const uint32_t take = (rem > 512U) ? 512U : rem;
                runPackUb[nRuns++] = (b << 20) | (curK << 9) | (take - 1U);
                curK += take; rem -= take;
            }
            k0 = k1;
        }
    }

    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b8(allHistGm + bid * T, hist16Ub, 0, 1, T * 2U, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
    return nRuns;
}

template <typename DT_X, bool SHIFT_HALF, bool PACK_32B>
__aicore__ inline uint32_t HashAndPackInUbOpt(
    const __gm__ DT_X *ptsGm,
    uint32_t baseOff, uint32_t myStart, uint32_t myEnd,
    uint32_t D, uint32_t T, uint32_t axisBits, float invCell,
    float negOrigin0, float negOrigin1, float negOrigin2,
    bool inUbMode,
    __ubuf__ uint32_t *packEvenUb,
    __ubuf__ uint32_t *packOddUb,
    __ubuf__ uint32_t *runPackUb,
    uint32_t *runPackStack,
    __gm__ uint16_t *bktGm,
    __gm__ int16_t *allHistGm,
    uint32_t bid,
    __ubuf__ uint8_t *ub)
{
    __ubuf__ uint32_t *gatherOff  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 0U);
    __ubuf__ uint32_t *transOff   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 2048U);
    __ubuf__ uint32_t *payloadOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 18432U);
    __ubuf__ uint32_t *extractOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 20480U);
    __ubuf__ uint32_t *origVec    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 22528U);
    __ubuf__ uint8_t  *pRaw       = reinterpret_cast<__ubuf__ uint8_t *>(ub + 24576U);
    __ubuf__ float    *pF32Buf    = reinterpret_cast<__ubuf__ float *>(ub + 30720U);
    __ubuf__ float    *c0         = reinterpret_cast<__ubuf__ float *>(ub + 36864U);
    __ubuf__ float    *c1         = reinterpret_cast<__ubuf__ float *>(ub + 38912U);
    __ubuf__ float    *c2         = reinterpret_cast<__ubuf__ float *>(ub + 40960U);
    __ubuf__ int32_t  *i0         = reinterpret_cast<__ubuf__ int32_t *>(ub + 43008U);
    __ubuf__ int32_t  *i1         = reinterpret_cast<__ubuf__ int32_t *>(ub + 45056U);
    __ubuf__ int32_t  *i2         = reinterpret_cast<__ubuf__ int32_t *>(ub + 47104U);
    __ubuf__ float    *keyF32     = reinterpret_cast<__ubuf__ float *>(ub + 49152U);
    __ubuf__ float    *propA      = reinterpret_cast<__ubuf__ float *>(ub + 51200U);
    __ubuf__ float    *propB      = reinterpret_cast<__ubuf__ float *>(ub + 55296U);
    __ubuf__ uint32_t *permOff    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 59392U);
    __ubuf__ uint32_t *soaBase    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 61440U);
    __ubuf__ uint32_t *s0 = soaBase + 0U, *s1 = soaBase + 512U, *s2 = soaBase + 1024U, *sJ = soaBase + 1536U;
    __ubuf__ int32_t  *sBkt       = reinterpret_cast<__ubuf__ int32_t *>(ub + 69632U);
    __ubuf__ int32_t  *maskVec    = reinterpret_cast<__ubuf__ int32_t *>(ub + 71680U);
    __ubuf__ int16_t  *hist16Ub   = reinterpret_cast<__ubuf__ int16_t *>(ub + 71936U);
    __ubuf__ uint16_t *bBuf       = reinterpret_cast<__ubuf__ uint16_t *>(ub + 73984U);
    __ubuf__ uint32_t *shRleOff   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 76032U);
    __ubuf__ float    *sBktPad    = reinterpret_cast<__ubuf__ float *>(ub + 78080U);
    __ubuf__ float    *sBktF      = reinterpret_cast<__ubuf__ float *>(ub + 78336U);
    __ubuf__ float    *sBktPrev   = reinterpret_cast<__ubuf__ float *>(ub + 80384U);
    __ubuf__ uint32_t *bndMask    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 82432U);
    __ubuf__ uint32_t *rleBkts    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 82688U);
    __ubuf__ uint32_t *rleStarts  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 84736U);
    __ubuf__ uint32_t *origP1     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 86784U);

    const uint32_t myCnt = (myEnd > myStart) ? (myEnd - myStart) : 0U;
    const uint8_t repT16 = static_cast<uint8_t>((T + 127U) >> 7);
    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vector_dup(hist16Ub, static_cast<int16_t>(0), repT16, 1, 1, 8, 8);
    if (D == 2U) vector_dup(c2, 0.0f, 8, 1, 1, 8, 8);

    uint32_t nRuns = 0U;
    if (myCnt > 0U) {
        const int32_t axisMask = static_cast<int32_t>((1U << axisBits) - 1U);
        const int32_t yMul = static_cast<int32_t>(1U << axisBits);
        vector_dup(maskVec, axisMask, 1, 1, 1, 8, 8);
        if (inUbMode) {
            vector_dup(sBktPad, -1.0f, 1, 1, 1, 8, 8);
            FastInitSeqVec(shRleOff, 8U, 4U, 256U - 4U);
            vadds(reinterpret_cast<__ubuf__ int32_t *>(origP1), reinterpret_cast<__ubuf__ int32_t *>(origVec), 1, 8, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);

        const uint32_t c0BaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(c0));
        const uint32_t c1BaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(c1));
        const uint32_t c2BaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(c2));
        const uint32_t oJBaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(origVec));
        const uint32_t i0BaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(i0));
        const uint32_t soaBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(soaBase));
        const uint32_t sBktPadU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(sBktPad));
        const bool singleChunk  = (myCnt <= GRID_CHUNK);
        float invCellF = invCell, nO0 = negOrigin0, nO1 = negOrigin1, nO2 = negOrigin2;
        const bool useOrigin = (nO0 != 0.0f || nO1 != 0.0f || nO2 != 0.0f);

        for (uint32_t off = 0U; off < myCnt; off += GRID_CHUNK) {
            const uint32_t cnt = MinU32(GRID_CHUNK, myCnt - off);
            const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf_align_b8(
                pRaw, const_cast<__gm__ DT_X *>(ptsGm + static_cast<uint64_t>(baseOff + myStart + off) * D),
                0, 1, cnt * D * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            __ubuf__ float *fPtr = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(pRaw) : pF32Buf;
            if constexpr (sizeof(DT_X) == 2U) {
                vconv_f162f32(pF32Buf, reinterpret_cast<__ubuf__ half *>(pRaw), static_cast<uint8_t>((cnt * D + 63U) >> 6), 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
            }
            const uint32_t fBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(fPtr));
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(c0), gatherOff, fBaseU + 0U, 8, rep);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(c1), gatherOff, fBaseU + 4U, 8, rep);
            if (D == 3U) vgather(reinterpret_cast<__ubuf__ uint32_t *>(c2), gatherOff, fBaseU + 8U, 8, rep);
            pipe_barrier(PIPE_V);

            if (useOrigin) {
                vadds(reinterpret_cast<__ubuf__ float *>(i0), c0, nO0, rep, 1, 1, 8, 8);
                vadds(reinterpret_cast<__ubuf__ float *>(i1), c1, nO1, rep, 1, 1, 8, 8);
                if (D == 3U) vadds(reinterpret_cast<__ubuf__ float *>(i2), c2, nO2, rep, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vmuls(reinterpret_cast<__ubuf__ float *>(i0), reinterpret_cast<__ubuf__ float *>(i0), invCellF, rep, 1, 1, 8, 8);
                vmuls(reinterpret_cast<__ubuf__ float *>(i1), reinterpret_cast<__ubuf__ float *>(i1), invCellF, rep, 1, 1, 8, 8);
                if (D == 3U) vmuls(reinterpret_cast<__ubuf__ float *>(i2), reinterpret_cast<__ubuf__ float *>(i2), invCellF, rep, 1, 1, 8, 8);
            } else {
                vmuls(reinterpret_cast<__ubuf__ float *>(i0), c0, invCellF, rep, 1, 1, 8, 8);
                vmuls(reinterpret_cast<__ubuf__ float *>(i1), c1, invCellF, rep, 1, 1, 8, 8);
                if (D == 3U) vmuls(reinterpret_cast<__ubuf__ float *>(i2), c2, invCellF, rep, 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
            if constexpr (SHIFT_HALF) {
                vadds(reinterpret_cast<__ubuf__ float *>(i0), reinterpret_cast<__ubuf__ float *>(i0), 0.5f, rep, 1, 1, 8, 8);
                vadds(reinterpret_cast<__ubuf__ float *>(i1), reinterpret_cast<__ubuf__ float *>(i1), 0.5f, rep, 1, 1, 8, 8);
                if (D == 3U) vadds(reinterpret_cast<__ubuf__ float *>(i2), reinterpret_cast<__ubuf__ float *>(i2), 0.5f, rep, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
            vmins(reinterpret_cast<__ubuf__ float *>(i0), reinterpret_cast<__ubuf__ float *>(i0), 1.0e7f, rep, 1, 1, 8, 8);
            vmins(reinterpret_cast<__ubuf__ float *>(i1), reinterpret_cast<__ubuf__ float *>(i1), 1.0e7f, rep, 1, 1, 8, 8);
            if (D == 3U) vmins(reinterpret_cast<__ubuf__ float *>(i2), reinterpret_cast<__ubuf__ float *>(i2), 1.0e7f, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmaxs(reinterpret_cast<__ubuf__ float *>(i0), reinterpret_cast<__ubuf__ float *>(i0), -1.0e7f, rep, 1, 1, 8, 8);
            vmaxs(reinterpret_cast<__ubuf__ float *>(i1), reinterpret_cast<__ubuf__ float *>(i1), -1.0e7f, rep, 1, 1, 8, 8);
            if (D == 3U) vmaxs(reinterpret_cast<__ubuf__ float *>(i2), reinterpret_cast<__ubuf__ float *>(i2), -1.0e7f, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vconv_f322s32f(i0, reinterpret_cast<__ubuf__ float *>(i0), rep, 1, 1, 8, 8);
            vconv_f322s32f(i1, reinterpret_cast<__ubuf__ float *>(i1), rep, 1, 1, 8, 8);
            if (D == 3U) vconv_f322s32f(i2, reinterpret_cast<__ubuf__ float *>(i2), rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vand(reinterpret_cast<__ubuf__ int16_t *>(i0), reinterpret_cast<__ubuf__ int16_t *>(i0), reinterpret_cast<__ubuf__ int16_t *>(maskVec), rep, 1, 1, 1, 8, 8, 0);
            vand(reinterpret_cast<__ubuf__ int16_t *>(i1), reinterpret_cast<__ubuf__ int16_t *>(i1), reinterpret_cast<__ubuf__ int16_t *>(maskVec), rep, 1, 1, 1, 8, 8, 0);
            if (D == 3U) vand(reinterpret_cast<__ubuf__ int16_t *>(i2), reinterpret_cast<__ubuf__ int16_t *>(i2), reinterpret_cast<__ubuf__ int16_t *>(maskVec), rep, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            if (D == 3U) {
                vmuls(i0, i0, static_cast<int32_t>(64), rep, 1, 1, 8, 8);
                vmuls(i1, i1, static_cast<int32_t>(8),  rep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                vadd(i0, i0, i1, rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vadd(i0, i0, i2, rep, 1, 1, 1, 8, 8, 8);
            } else {
                vmuls(i1, i1, yMul, rep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                vadd(i0, i1, i0, rep, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);

            if (inUbMode) {
                vmuls(i1, i0, static_cast<int32_t>(512), rep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                vadd(i1, i1, reinterpret_cast<__ubuf__ int32_t *>(origVec), rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vconv_s322f32(keyF32, i1, rep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                vmuls(keyF32, keyF32, -1.0f, rep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                HardwareSortPerm(cnt, keyF32, payloadOff, extractOff, propA, propB, permOff);

                vgather(s0, permOff, c0BaseU, 8, rep);
                vgather(s1, permOff, c1BaseU, 8, rep);
                vgather(s2, permOff, c2BaseU, 8, rep);
                vgather(sJ, permOff, oJBaseU, 8, rep);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(sBkt), permOff, i0BaseU, 8, rep); pipe_barrier(PIPE_V);
                vadds(reinterpret_cast<__ubuf__ int32_t *>(sJ), reinterpret_cast<__ubuf__ int32_t *>(sJ), static_cast<int32_t>(baseOff + myStart + off), rep, 1, 1, 8, 8);
                vconv_s322f32(sBktF, sBkt, rep, 1, 1, 8, 8); pipe_barrier(PIPE_V);

                if constexpr (PACK_32B) {
                    vgather(packEvenUb + off * 8U, transOff, soaBaseU, 8, static_cast<uint8_t>(rep * 8U));
                } else {
                    vgather(packEvenUb + off * 4U, transOff, soaBaseU,      8, static_cast<uint8_t>(rep * 4U));
                    vgather(packOddUb  + off * 4U, transOff, soaBaseU + 4U, 8, static_cast<uint8_t>(rep * 4U));
                }

                vgather(reinterpret_cast<__ubuf__ uint32_t *>(sBktPrev), shRleOff, sBktPadU, 8, rep); pipe_barrier(PIPE_V);
                vsub(sBktPrev, sBktF, sBktPrev, rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vcmpvs_ne(reinterpret_cast<__ubuf__ uint8_t *>(bndMask), sBktPrev, 0.0f, rep, 1, 1, 1, 8); pipe_barrier(PIPE_V);
                set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
                vreducev2(rleBkts,   reinterpret_cast<__ubuf__ uint32_t *>(sBkt), bndMask, 1, 1, 0, 8, 0);
                vreducev2(rleStarts, origVec,                                      bndMask, 1, 1, 0, 8, 0);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                const uint32_t nR = static_cast<uint32_t>(get_rsvd_cnt());
                set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

                if (nR > 0U) {
                    rleStarts[nR] = cnt;
                    uint32_t k0 = rleStarts[0];
                    if (runPackStack != nullptr && singleChunk) {
                        uint32_t r = 0U;
                        for (; r + 4U <= nR; r += 4U) {
                            const uint32_t b0 = rleBkts[r + 0U], b1 = rleBkts[r + 1U], b2 = rleBkts[r + 2U], b3 = rleBkts[r + 3U];
                            const uint32_t k1 = rleStarts[r + 1U], k2 = rleStarts[r + 2U], k3 = rleStarts[r + 3U], k4 = rleStarts[r + 4U];
                            const uint32_t l0 = k1 - k0, l1 = k2 - k1, l2 = k3 - k2, l3 = k4 - k3;
                            runPackStack[nRuns + 0U] = (b0 << 20) | (k0 << 9) | (l0 - 1U);
                            runPackStack[nRuns + 1U] = (b1 << 20) | (k1 << 9) | (l1 - 1U);
                            runPackStack[nRuns + 2U] = (b2 << 20) | (k2 << 9) | (l2 - 1U);
                            runPackStack[nRuns + 3U] = (b3 << 20) | (k3 << 9) | (l3 - 1U);
                            hist16Ub[b0] = static_cast<int16_t>(l0);
                            hist16Ub[b1] = static_cast<int16_t>(l1);
                            hist16Ub[b2] = static_cast<int16_t>(l2);
                            hist16Ub[b3] = static_cast<int16_t>(l3);
                            nRuns += 4U; k0 = k4;
                        }
                        for (; r < nR; ++r) {
                            const uint32_t b = rleBkts[r];
                            const uint32_t k1 = rleStarts[r + 1U];
                            const uint32_t rLen = k1 - k0;
                            runPackStack[nRuns++] = (b << 20) | (k0 << 9) | (rLen - 1U);
                            hist16Ub[b] = static_cast<int16_t>(rLen);
                            k0 = k1;
                        }
                    } else if (runPackStack != nullptr) {
                        for (uint32_t r = 0U; r < nR; ++r) {
                            const uint32_t b = rleBkts[r];
                            const uint32_t k1 = rleStarts[r + 1U];
                            const uint32_t rLen = k1 - k0;
                            runPackStack[nRuns++] = (b << 20) | ((off + k0) << 9) | (rLen - 1U);
                            hist16Ub[b] = static_cast<int16_t>(hist16Ub[b] + static_cast<int16_t>(rLen));
                            k0 = k1;
                        }
                    } else {
                        for (uint32_t r = 0U; r < nR; ++r) {
                            const uint32_t b = rleBkts[r];
                            const uint32_t k1 = rleStarts[r + 1U];
                            const uint32_t rLen = k1 - k0;
                            runPackUb[nRuns++] = (b << 20) | ((off + k0) << 9) | (rLen - 1U);
                            hist16Ub[b] = singleChunk ? static_cast<int16_t>(rLen)
                                                      : static_cast<int16_t>(hist16Ub[b] + static_cast<int16_t>(rLen));
                            k0 = k1;
                        }
                    }
                }
            } else {
                set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                for (uint32_t k = 0U; k < cnt; ++k) {
                    const uint32_t b = static_cast<uint32_t>(i0[k]);
                    bBuf[k] = static_cast<uint16_t>(b);
                    hist16Ub[b] = static_cast<int16_t>(hist16Ub[b] + 1);
                }
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                copy_ubuf_to_gm_align_b8(bktGm + myStart + off, bBuf, 0, 1, cnt * 2U, 0, 0, 0, 0);
                set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            }
        }
    } else {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    }

    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b8(allHistGm + bid * T, hist16Ub, 0, 1, T * 2U, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
    return nRuns;
}

__aicore__ inline uint32_t Scatter16ZeroCopyWaveAOpt(
    uint32_t nRuns, bool multiChunk,
    __ubuf__ uint32_t *runPackUb,
    __ubuf__ uint32_t *packEvenUb, __ubuf__ uint32_t *packOddUb,
    __ubuf__ uint32_t *myDstUb, __gm__ uint32_t *packedGm,
    __ubuf__ uint32_t *oddLeadDst, __ubuf__ uint32_t *oddLeadOff)
{
    if (nRuns == 0U) return 0U;
    uint32_t nLead = 0U;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    for (uint32_t r = 0U; r < nRuns; ++r) {
        const uint32_t pk = runPackUb[r];
        const uint32_t bkt = pk >> 20, off = (pk >> 9) & 0x7FFU, n = (pk & 0x1FFU) + 1U;
        uint32_t dst = myDstUb[bkt];
        if (multiChunk) myDstUb[bkt] = dst + n;
        uint32_t curOff = off, curN = n;
        if ((dst & 1U) != 0U) {
            oddLeadDst[nLead] = dst; oddLeadOff[nLead] = curOff;
            nLead++; dst++; curOff++; curN--;
        }
        if (curN > 0U) {
            __ubuf__ uint32_t *srcP = ((curOff & 1U) == 0U) ? (packEvenUb + curOff * 4U) : (packOddUb + (curOff - 1U) * 4U);
            copy_ubuf_to_gm_align_b8(packedGm + static_cast<uint64_t>(dst) * 4ULL, srcP, 0, 1, curN * 16U, 0, 0, 0, 0);
        }
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    return nLead;
}

__aicore__ inline void Scatter16ZeroCopyWaveBOpt(
    uint32_t nLead,
    __ubuf__ uint32_t *oddLeadDst, __ubuf__ uint32_t *oddLeadOff,
    __ubuf__ uint32_t *packEvenUb, __ubuf__ uint32_t *packOddUb,
    __gm__ uint32_t *packedGm)
{
    if (nLead == 0U) return;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    for (uint32_t i = 0U; i < nLead; ++i) {
        const uint32_t off = oddLeadOff[i];
        __ubuf__ uint32_t *srcP = ((off & 1U) == 0U) ? (packEvenUb + off * 4U) : (packOddUb + (off - 1U) * 4U);
        copy_ubuf_to_gm_align_b8(packedGm + static_cast<uint64_t>(oddLeadDst[i]) * 4ULL, srcP, 0, 1, 16U, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

__aicore__ inline void Scatter32SingleWaveOpt(
    uint32_t nRuns, bool multiChunk,
    __ubuf__ uint32_t *runPackUb, const uint32_t *runPackStack, __ubuf__ uint32_t *packCacheUb,
    __ubuf__ uint32_t *myDstUb, __gm__ uint32_t *packedGm)
{
    if (nRuns == 0U) return;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    if (runPackStack != nullptr && !multiChunk) {
        uint32_t r = 0U;
        for (; r + 4U <= nRuns; r += 4U) {
            const uint32_t p0 = runPackStack[r + 0U], p1 = runPackStack[r + 1U], p2 = runPackStack[r + 2U], p3 = runPackStack[r + 3U];
            const uint32_t d0 = myDstUb[p0 >> 20], d1 = myDstUb[p1 >> 20], d2 = myDstUb[p2 >> 20], d3 = myDstUb[p3 >> 20];
            copy_ubuf_to_gm_align_b8(packedGm + static_cast<uint64_t>(d0) * 8ULL, packCacheUb + ((p0 >> 9) & 0x7FFU) * 8U, 0, 1, ((p0 & 0x1FFU) + 1U) * 32U, 0, 0, 0, 0);
            copy_ubuf_to_gm_align_b8(packedGm + static_cast<uint64_t>(d1) * 8ULL, packCacheUb + ((p1 >> 9) & 0x7FFU) * 8U, 0, 1, ((p1 & 0x1FFU) + 1U) * 32U, 0, 0, 0, 0);
            copy_ubuf_to_gm_align_b8(packedGm + static_cast<uint64_t>(d2) * 8ULL, packCacheUb + ((p2 >> 9) & 0x7FFU) * 8U, 0, 1, ((p2 & 0x1FFU) + 1U) * 32U, 0, 0, 0, 0);
            copy_ubuf_to_gm_align_b8(packedGm + static_cast<uint64_t>(d3) * 8ULL, packCacheUb + ((p3 >> 9) & 0x7FFU) * 8U, 0, 1, ((p3 & 0x1FFU) + 1U) * 32U, 0, 0, 0, 0);
        }
        for (; r < nRuns; ++r) {
            const uint32_t pk = runPackStack[r];
            const uint32_t dst = myDstUb[pk >> 20];
            copy_ubuf_to_gm_align_b8(packedGm + static_cast<uint64_t>(dst) * 8ULL, packCacheUb + ((pk >> 9) & 0x7FFU) * 8U, 0, 1, ((pk & 0x1FFU) + 1U) * 32U, 0, 0, 0, 0);
        }
    } else if (runPackStack != nullptr) {
        for (uint32_t r = 0U; r < nRuns; ++r) {
            const uint32_t pk = runPackStack[r];
            const uint32_t bkt = pk >> 20, off = (pk >> 9) & 0x7FFU, n = (pk & 0x1FFU) + 1U;
            const uint32_t dst = myDstUb[bkt];
            copy_ubuf_to_gm_align_b8(packedGm + static_cast<uint64_t>(dst) * 8ULL, packCacheUb + off * 8U, 0, 1, n * 32U, 0, 0, 0, 0);
            myDstUb[bkt] = dst + n;
        }
    } else {
        for (uint32_t r = 0U; r < nRuns; ++r) {
            const uint32_t pk = runPackUb[r];
            const uint32_t bkt = pk >> 20, off = (pk >> 9) & 0x7FFU, n = (pk & 0x1FFU) + 1U;
            const uint32_t dst = myDstUb[bkt];
            copy_ubuf_to_gm_align_b8(packedGm + static_cast<uint64_t>(dst) * 8ULL, packCacheUb + off * 8U, 0, 1, n * 32U, 0, 0, 0, 0);
            if (multiChunk) myDstUb[bkt] = dst + n;
        }
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

template <typename DT_X>
__aicore__ inline void Scatter16FallbackOpt(
    const __gm__ DT_X *ptsGm, const __gm__ uint16_t *bktGm, __gm__ uint32_t *packedGm,
    uint32_t baseOff, uint32_t myStart, uint32_t myEnd, uint32_t D,
    __ubuf__ uint32_t *myDstUb, __ubuf__ uint8_t *scratchUb)
{
    const uint32_t myCnt = (myEnd > myStart) ? (myEnd - myStart) : 0U;
    __ubuf__ uint32_t *gatherOff  = reinterpret_cast<__ubuf__ uint32_t *>(scratchUb + 0U);
    __ubuf__ uint32_t *trans16Off = reinterpret_cast<__ubuf__ uint32_t *>(scratchUb + 2048U);
    __ubuf__ uint32_t *payloadOff = reinterpret_cast<__ubuf__ uint32_t *>(scratchUb + 10240U);
    __ubuf__ uint32_t *extractOff = reinterpret_cast<__ubuf__ uint32_t *>(scratchUb + 12288U);
    __ubuf__ uint32_t *origVec    = reinterpret_cast<__ubuf__ uint32_t *>(scratchUb + 14336U);
    __ubuf__ uint8_t  *pRaw       = reinterpret_cast<__ubuf__ uint8_t *>(scratchUb + 16384U);
    __ubuf__ float    *pF32Buf    = reinterpret_cast<__ubuf__ float *>(scratchUb + 22528U);
    __ubuf__ float    *c0         = reinterpret_cast<__ubuf__ float *>(scratchUb + 28672U);
    __ubuf__ float    *c1         = reinterpret_cast<__ubuf__ float *>(scratchUb + 30720U);
    __ubuf__ float    *c2         = reinterpret_cast<__ubuf__ float *>(scratchUb + 32768U);
    __ubuf__ int32_t  *i0         = reinterpret_cast<__ubuf__ int32_t *>(scratchUb + 34816U);
    __ubuf__ int32_t  *i1         = reinterpret_cast<__ubuf__ int32_t *>(scratchUb + 36864U);
    __ubuf__ float    *keyF32     = reinterpret_cast<__ubuf__ float *>(scratchUb + 38912U);
    __ubuf__ float    *propA      = reinterpret_cast<__ubuf__ float *>(scratchUb + 40960U);
    __ubuf__ float    *propB      = reinterpret_cast<__ubuf__ float *>(scratchUb + 45056U);
    __ubuf__ uint32_t *permOff    = reinterpret_cast<__ubuf__ uint32_t *>(scratchUb + 49152U);
    __ubuf__ uint32_t *soaBase    = reinterpret_cast<__ubuf__ uint32_t *>(scratchUb + 51200U);
    __ubuf__ uint32_t *s0 = soaBase + 0U, *s1 = soaBase + 512U, *s2 = soaBase + 1024U, *sJ = soaBase + 1536U;
    __ubuf__ int32_t  *sBkt       = reinterpret_cast<__ubuf__ int32_t *>(scratchUb + 59392U);
    __ubuf__ uint16_t *bBuf       = reinterpret_cast<__ubuf__ uint16_t *>(scratchUb + 61440U);
    __ubuf__ uint32_t *packEven   = reinterpret_cast<__ubuf__ uint32_t *>(scratchUb + 63488U);
    __ubuf__ uint32_t *packOdd    = reinterpret_cast<__ubuf__ uint32_t *>(scratchUb + 71680U);
    __ubuf__ uint32_t *oddDst     = reinterpret_cast<__ubuf__ uint32_t *>(scratchUb + 79872U);
    __ubuf__ uint32_t *oddOff     = reinterpret_cast<__ubuf__ uint32_t *>(scratchUb + 81920U);
    __ubuf__ uint32_t *runPk      = reinterpret_cast<__ubuf__ uint32_t *>(scratchUb + 83968U);

    if (myCnt > 0U) {
        FastInitSeqVec(gatherOff, (MinU32(GRID_CHUNK, myCnt) + 63U) >> 6, D * 4U, 0U);
        FastInitTranspose16Off512(trans16Off);
        FastInitSeqVec(payloadOff, 8U, 4U, 0U); FastInitSeqVec(extractOff, 8U, 8U, 4U); FastInitSeqVec(origVec, 8U, 1U, 0U);
        if (D == 2U) { set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1)); vector_dup(c2, 0.0f, 8, 1, 1, 8, 8); }
    }
    const uint32_t c0BaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(c0)), c1BaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(c1));
    const uint32_t c2BaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(c2)), oJBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(origVec));
    const uint32_t i0BaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(i0)), soaBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(soaBase));

    for (uint32_t off = 0U; off < myCnt; off += GRID_CHUNK) {
        const uint32_t cnt = MinU32(GRID_CHUNK, myCnt - off);
        const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        copy_gm_to_ubuf_align_b8(pRaw, const_cast<__gm__ DT_X *>(ptsGm + static_cast<uint64_t>(baseOff + myStart + off) * D), 0, 1, cnt * D * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b8(bBuf, const_cast<__gm__ uint16_t *>(bktGm + myStart + off), 0, 1, cnt * 2U, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        for (uint32_t k = 0U; k < cnt; ++k) i0[k] = static_cast<int32_t>(bBuf[k]);
        set_flag(PIPE_S, PIPE_V, EVENT_ID1); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        __ubuf__ float *fPtr = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(pRaw) : pF32Buf;
        if constexpr (sizeof(DT_X) == 2U) { vconv_f162f32(pF32Buf, reinterpret_cast<__ubuf__ half *>(pRaw), static_cast<uint8_t>((cnt * D + 63U) >> 6), 1, 1, 8, 4); pipe_barrier(PIPE_V); }
        const uint32_t fBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(fPtr));
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(c0), gatherOff, fBaseU + 0U, 8, rep);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(c1), gatherOff, fBaseU + 4U, 8, rep);
        if (D == 3U) vgather(reinterpret_cast<__ubuf__ uint32_t *>(c2), gatherOff, fBaseU + 8U, 8, rep);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        vmuls(i1, i0, static_cast<int32_t>(512), rep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vadd(i1, i1, reinterpret_cast<__ubuf__ int32_t *>(origVec), rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vconv_s322f32(keyF32, i1, rep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmuls(keyF32, keyF32, -1.0f, rep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        HardwareSortPerm(cnt, keyF32, payloadOff, extractOff, propA, propB, permOff);
        vgather(s0, permOff, c0BaseU, 8, rep); vgather(s1, permOff, c1BaseU, 8, rep); vgather(s2, permOff, c2BaseU, 8, rep);
        vgather(sJ, permOff, oJBaseU, 8, rep); vgather(reinterpret_cast<__ubuf__ uint32_t *>(sBkt), permOff, i0BaseU, 8, rep); pipe_barrier(PIPE_V);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(sJ), reinterpret_cast<__ubuf__ int32_t *>(sJ), static_cast<int32_t>(baseOff + myStart + off), rep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vgather(packEven, trans16Off, soaBaseU,      8, static_cast<uint8_t>(rep * 4U));
        vgather(packOdd,  trans16Off, soaBaseU + 4U, 8, static_cast<uint8_t>(rep * 4U));
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        uint32_t nR = 0U, k = 0U;
        while (k < cnt) { const uint32_t b = static_cast<uint32_t>(sBkt[k]); uint32_t kEnd = k + 1U; while (kEnd < cnt && static_cast<uint32_t>(sBkt[kEnd]) == b) ++kEnd; runPk[nR++] = (b << 20) | (k << 9) | ((kEnd - k) - 1U); k = kEnd; }
        const uint32_t nLead = Scatter16ZeroCopyWaveAOpt(nR, true, runPk, packEven, packOdd, myDstUb, packedGm, oddDst, oddOff);
        AscendC::SyncAll<true>();
        Scatter16ZeroCopyWaveBOpt(nLead, oddDst, oddOff, packEven, packOdd, packedGm);
        AscendC::SyncAll<true>();
    }
}

__aicore__ inline void EvalVreduceFastOpt(
    uint32_t curX, uint32_t D, uint32_t padK8, uint32_t ignoreSame, float r2Val, bool useVaxpy, float maxN2,
    uint32_t qCnt,
    const __ubuf__ float *ny0Ub, const __ubuf__ float *ny1Ub, const __ubuf__ float *ny2Ub,
    const __ubuf__ float *yNormR2Ub, const __ubuf__ float *origQF32Ub, uint32_t yOff,
    __ubuf__ float *sx0, __ubuf__ float *sx1, __ubuf__ float *sx2, __ubuf__ float *sxNorm,
    __ubuf__ uint32_t *sxJPlus1, __ubuf__ float *sxJF32,
    __ubuf__ uint8_t *evalScratch, __ubuf__ int32_t *lo1Buf)
{
    const uint8_t repX = static_cast<uint8_t>((curX + 63U) >> 6);
    const uint16_t padK8Blks = static_cast<uint16_t>(padK8 >> 3);
    const uint8_t repAnd = (curX <= 1024U) ? 1 : 2;
    const float maxRef = (maxN2 > r2Val) ? maxN2 : r2Val;
    float posEps = maxRef * 2.0e-6f + 1.0e-6f;
    float negEps = -posEps;

    if (useVaxpy) {
        const uint32_t wayCnt = (curX <= 512U) ? 16U : ((curX <= 1024U) ? 8U : 4U);
        const uint32_t stride = (curX <= 512U) ? 512U : ((curX <= 1024U) ? 1024U : 1536U);
        const uint16_t strideBlks = static_cast<uint16_t>(stride >> 3);
        __ubuf__ float    *d2W      = reinterpret_cast<__ubuf__ float *>(evalScratch + 0U);      // 32KB
        __ubuf__ uint8_t  *maskHi   = reinterpret_cast<__ubuf__ uint8_t *>(evalScratch + 32768U);// 4KB
        __ubuf__ uint8_t  *maskLo   = reinterpret_cast<__ubuf__ uint8_t *>(evalScratch + 36864U);// 4KB
        __ubuf__ uint8_t  *maskDiff = reinterpret_cast<__ubuf__ uint8_t *>(evalScratch + 40960U);// 4KB
        __ubuf__ uint8_t  *maskNe   = reinterpret_cast<__ubuf__ uint8_t *>(evalScratch + 45056U);// 4KB
        __ubuf__ uint32_t *hitSW    = reinterpret_cast<__ubuf__ uint32_t *>(evalScratch + 49152U);// 32KB

        float rN[16], r20[16], r21[16], r22[16], rQ[16];
        for (uint32_t qi = 0U; qi < qCnt; qi += wayCnt) {
            const uint32_t gCnt = MinU32(wayCnt, qCnt - qi);
            for (uint32_t g = 0U; g < gCnt; ++g) {
                const uint32_t idx = yOff + qi + g;
                rN[g]  = yNormR2Ub[idx];
                r20[g] = ny0Ub[idx];
                r21[g] = ny1Ub[idx];
                if (D == 3U) r22[g] = ny2Ub[idx];
                if (ignoreSame) rQ[g] = origQF32Ub[idx];
            }
            set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            for (uint32_t g = 0U; g < gCnt; ++g) vadds(d2W + g * stride, sxNorm, rN[g], repX, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            for (uint32_t g = 0U; g < gCnt; ++g) vaxpy(d2W + g * stride, sx0, r20[g], repX, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            for (uint32_t g = 0U; g < gCnt; ++g) vaxpy(d2W + g * stride, sx1, r21[g], repX, 1, 1, 8, 8);
            if (D == 3U) {
                pipe_barrier(PIPE_V);
                for (uint32_t g = 0U; g < gCnt; ++g) vaxpy(d2W + g * stride, sx2, r22[g], repX, 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
            for (uint32_t g = 0U; g < gCnt; ++g) {
                vcmpvs_le(maskHi + g * 256U, d2W + g * stride, posEps, repX, 1, 1, 1, 8);
                vcmpvs_le(maskLo + g * 256U, d2W + g * stride, negEps, repX, 1, 1, 1, 8);
                if (ignoreSame) vcmpvs_ne(maskNe + g * 256U, sxJF32, rQ[g], repX, 1, 1, 1, 8);
            }
            pipe_barrier(PIPE_V);
            vsub(reinterpret_cast<__ubuf__ int16_t *>(maskDiff), reinterpret_cast<__ubuf__ int16_t *>(maskHi), reinterpret_cast<__ubuf__ int16_t *>(maskLo), static_cast<uint8_t>(gCnt), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            __ubuf__ int16_t *md16 = reinterpret_cast<__ubuf__ int16_t *>(maskDiff);
            __ubuf__ int16_t *or16 = reinterpret_cast<__ubuf__ int16_t *>(hitSW);
            uint32_t remG = gCnt;
            if (remG == 1U) {
                vadds(or16, md16, static_cast<int16_t>(0), 1, 1, 1, 8, 8);
            } else {
                const uint32_t h0 = remG >> 1;
                vor(or16, md16, md16 + h0 * 128U, static_cast<uint8_t>(h0), 1, 1, 1, 8, 8, 8);
                if ((remG & 1U) != 0U) {
                    pipe_barrier(PIPE_V);
                    vor(or16, or16, md16 + (remG - 1U) * 128U, 1, 1, 1, 1, 8, 8, 8);
                }
                remG = h0;
                while (remG > 1U) {
                    pipe_barrier(PIPE_V);
                    const uint32_t h = remG >> 1;
                    vor(or16, or16, or16 + h * 128U, static_cast<uint8_t>(h), 1, 1, 1, 8, 8, 8);
                    if ((remG & 1U) != 0U) {
                        pipe_barrier(PIPE_V);
                        vor(or16, or16, or16 + (remG - 1U) * 128U, 1, 1, 1, 1, 8, 8, 8);
                    }
                    remG = h;
                }
            }
            set_flag(PIPE_V, PIPE_S, EVENT_ID2); wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
            const __ubuf__ uint64_t *or64 = reinterpret_cast<const __ubuf__ uint64_t *>(hitSW);
            uint64_t ambig = 0ULL;
            const uint32_t nWords = (curX + 63U) >> 6;
            for (uint32_t w = 0U; w < nWords; ++w) ambig |= or64[w];
            if (ambig != 0ULL) {
                __ubuf__ float *tmpExact = reinterpret_cast<__ubuf__ float *>(hitSW);
                set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                for (uint32_t g = 0U; g < gCnt; ++g) {
                    const __ubuf__ uint64_t *mg = reinterpret_cast<const __ubuf__ uint64_t *>(maskDiff + g * 256U);
                    uint64_t ag = 0ULL;
                    for (uint32_t w = 0U; w < nWords; ++w) ag |= mg[w];
                    if (ag == 0ULL) continue;
                    float s0 = r20[g] * 0.5f, s1 = r21[g] * 0.5f, s2 = r22[g] * 0.5f;
                    vadds(tmpExact, sx0, s0, repX, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                    vmul(d2W + g * stride, tmpExact, tmpExact, repX, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                    vadds(tmpExact, sx1, s1, repX, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                    vmla(d2W + g * stride, tmpExact, tmpExact, repX, 1, 1, 1, 8, 8, 8);
                    if (D == 3U) {
                        pipe_barrier(PIPE_V);
                        vadds(tmpExact, sx2, s2, repX, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                        vmla(d2W + g * stride, tmpExact, tmpExact, repX, 1, 1, 1, 8, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                    vcmpvs_le(maskHi + g * 256U, d2W + g * stride, r2Val, repX, 1, 1, 1, 8);
                    pipe_barrier(PIPE_V);
                }
            }
            set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vector_dup(reinterpret_cast<__ubuf__ int32_t *>(hitSW), 0, static_cast<uint8_t>(gCnt), 1, 1, static_cast<uint8_t>(strideBlks), static_cast<uint8_t>(strideBlks));
            if (ignoreSame) {
                for (uint32_t g = 0U; g < gCnt; ++g) vand(reinterpret_cast<__ubuf__ int16_t *>(maskHi + g * 256U), reinterpret_cast<__ubuf__ int16_t *>(maskHi + g * 256U), reinterpret_cast<__ubuf__ int16_t *>(maskNe + g * 256U), repAnd, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);
            set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(curX));
            for (uint32_t g = 0U; g < gCnt; ++g) vreducev2(hitSW + g * stride, sxJPlus1, reinterpret_cast<__ubuf__ uint32_t *>(maskHi + g * 256U), 1, 1, 0, 8, 0);
            pipe_barrier(PIPE_V);
            copy_ubuf_to_ubuf(lo1Buf + qi * padK8, reinterpret_cast<__ubuf__ int32_t *>(hitSW), 0, static_cast<uint16_t>(gCnt), padK8Blks, static_cast<uint16_t>(strideBlks - padK8Blks), 0);
            pipe_barrier(PIPE_V);
        }
        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        return;
    }

    const uint32_t wayCnt = (curX <= 512U) ? 8U : ((curX <= 1024U) ? 4U : 2U);
    const uint32_t stride = (curX <= 512U) ? 512U : ((curX <= 1024U) ? 1024U : 1536U);
    __ubuf__ float    *tmpW   = reinterpret_cast<__ubuf__ float *>(evalScratch + 0U);
    __ubuf__ float    *d2W    = reinterpret_cast<__ubuf__ float *>(evalScratch + 16384U);
    __ubuf__ uint8_t  *maskW  = reinterpret_cast<__ubuf__ uint8_t *>(evalScratch + 32768U);
    __ubuf__ uint8_t  *maskNe = reinterpret_cast<__ubuf__ uint8_t *>(evalScratch + 34816U);
    __ubuf__ uint32_t *hitSW  = reinterpret_cast<__ubuf__ uint32_t *>(evalScratch + 36864U);

    for (uint32_t qi = 0U; qi < qCnt; qi += wayCnt) {
        const uint32_t gCnt = MinU32(wayCnt, qCnt - qi);
        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        for (uint32_t g = 0U; g < gCnt; ++g) { float s0 = ny0Ub[yOff + qi + g]; vadds(tmpW + g * stride, sx0, s0, repX, 1, 1, 8, 8); }
        pipe_barrier(PIPE_V);
        for (uint32_t g = 0U; g < gCnt; ++g) vmul(d2W + g * stride, tmpW + g * stride, tmpW + g * stride, repX, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        for (uint32_t g = 0U; g < gCnt; ++g) { float s1 = ny1Ub[yOff + qi + g]; vadds(tmpW + g * stride, sx1, s1, repX, 1, 1, 8, 8); }
        pipe_barrier(PIPE_V);
        for (uint32_t g = 0U; g < gCnt; ++g) vmla(d2W + g * stride, tmpW + g * stride, tmpW + g * stride, repX, 1, 1, 1, 8, 8, 8);
        if (D == 3U) {
            pipe_barrier(PIPE_V);
            for (uint32_t g = 0U; g < gCnt; ++g) { float s2 = ny2Ub[yOff + qi + g]; vadds(tmpW + g * stride, sx2, s2, repX, 1, 1, 8, 8); }
            pipe_barrier(PIPE_V);
            for (uint32_t g = 0U; g < gCnt; ++g) vmla(d2W + g * stride, tmpW + g * stride, tmpW + g * stride, repX, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        for (uint32_t g = 0U; g < gCnt; ++g) {
            vcmpvs_le(maskW + g * 256U, d2W + g * stride, r2Val, repX, 1, 1, 1, 8);
            if (ignoreSame) { float qf = origQF32Ub[yOff + qi + g]; vcmpvs_ne(maskNe + g * 256U, sxJF32, qf, repX, 1, 1, 1, 8); }
            vector_dup(reinterpret_cast<__ubuf__ int32_t *>(hitSW + g * stride), 0, 1, 1, 1, 8, 8);
        }
        if (ignoreSame) {
            pipe_barrier(PIPE_V);
            for (uint32_t g = 0U; g < gCnt; ++g) vand(reinterpret_cast<__ubuf__ int16_t *>(maskW + g * 256U), reinterpret_cast<__ubuf__ int16_t *>(maskW + g * 256U), reinterpret_cast<__ubuf__ int16_t *>(maskNe + g * 256U), repAnd, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(curX));
        for (uint32_t g = 0U; g < gCnt; ++g) vreducev2(hitSW + g * stride, sxJPlus1, reinterpret_cast<__ubuf__ uint32_t *>(maskW + g * 256U), 1, 1, 0, 8, 0);
        pipe_barrier(PIPE_V);
        for (uint32_t g = 0U; g < gCnt; ++g) copy_ubuf_to_ubuf(lo1Buf + (qi + g) * padK8, reinterpret_cast<__ubuf__ int32_t *>(hitSW + g * stride), 0, 1, padK8Blks, 0, 0);
        pipe_barrier(PIPE_V);
    }
    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
}

__aicore__ inline uint32_t EvalVreduceWaveNoRsvdOpt(
    uint32_t curX, uint32_t D, uint32_t maxNb, uint32_t padK8, uint32_t ignoreSame, float r2Val,
    uint32_t activeCnt, uint8_t *active,
    const __ubuf__ float *ny0Ub, const __ubuf__ float *ny1Ub, const __ubuf__ float *ny2Ub,
    const __ubuf__ float *origQF32Ub,
    bool firstWave, uint8_t *foundCnt,
    __ubuf__ float *sx0, __ubuf__ float *sx1, __ubuf__ float *sx2,
    __ubuf__ uint32_t *sxJPlus1, __ubuf__ float *sxJF32,
    __ubuf__ uint8_t *evalScratch, __ubuf__ int32_t *lo1Buf)
{
    const uint8_t repX = static_cast<uint8_t>((curX + 63U) >> 6);
    const uint32_t wayCnt = (curX <= 512U) ? 8U : ((curX <= 1024U) ? 4U : 2U);
    const uint32_t stride = (curX <= 512U) ? 512U : ((curX <= 1024U) ? 1024U : 1536U);
    __ubuf__ float    *tmpW   = reinterpret_cast<__ubuf__ float *>(evalScratch + 0U);
    __ubuf__ float    *d2W    = reinterpret_cast<__ubuf__ float *>(evalScratch + 16384U);
    __ubuf__ uint8_t  *maskW  = reinterpret_cast<__ubuf__ uint8_t *>(evalScratch + 32768U);
    __ubuf__ uint8_t  *maskNe = reinterpret_cast<__ubuf__ uint8_t *>(evalScratch + 34816U);
    __ubuf__ uint32_t *hitSW  = reinterpret_cast<__ubuf__ uint32_t *>(evalScratch + 36864U);

    uint32_t newActive = 0U;
    for (uint32_t ai = 0U; ai < activeCnt; ai += wayCnt) {
        const uint32_t gCnt = MinU32(wayCnt, activeCnt - ai);
        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        for (uint32_t g = 0U; g < gCnt; ++g) { float s0 = ny0Ub[active[ai + g]]; vadds(tmpW + g * stride, sx0, s0, repX, 1, 1, 8, 8); }
        pipe_barrier(PIPE_V);
        for (uint32_t g = 0U; g < gCnt; ++g) vmul(d2W + g * stride, tmpW + g * stride, tmpW + g * stride, repX, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        for (uint32_t g = 0U; g < gCnt; ++g) { float s1 = ny1Ub[active[ai + g]]; vadds(tmpW + g * stride, sx1, s1, repX, 1, 1, 8, 8); }
        pipe_barrier(PIPE_V);
        for (uint32_t g = 0U; g < gCnt; ++g) vmla(d2W + g * stride, tmpW + g * stride, tmpW + g * stride, repX, 1, 1, 1, 8, 8, 8);
        if (D == 3U) {
            pipe_barrier(PIPE_V);
            for (uint32_t g = 0U; g < gCnt; ++g) { float s2 = ny2Ub[active[ai + g]]; vadds(tmpW + g * stride, sx2, s2, repX, 1, 1, 8, 8); }
            pipe_barrier(PIPE_V);
            for (uint32_t g = 0U; g < gCnt; ++g) vmla(d2W + g * stride, tmpW + g * stride, tmpW + g * stride, repX, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        for (uint32_t g = 0U; g < gCnt; ++g) {
            vcmpvs_le(maskW + g * 256U, d2W + g * stride, r2Val, repX, 1, 1, 1, 8);
            if (ignoreSame) { float qf = origQF32Ub[active[ai + g]]; vcmpvs_ne(maskNe + g * 256U, sxJF32, qf, repX, 1, 1, 1, 8); }
            vector_dup(reinterpret_cast<__ubuf__ int32_t *>(hitSW + g * stride), 0, 1, 1, 1, 8, 8);
        }
        if (ignoreSame) {
            pipe_barrier(PIPE_V);
            const uint8_t repAnd = (curX <= 1024U) ? 1 : 2;
            for (uint32_t g = 0U; g < gCnt; ++g) vand(reinterpret_cast<__ubuf__ int16_t *>(maskW + g * 256U), reinterpret_cast<__ubuf__ int16_t *>(maskW + g * 256U), reinterpret_cast<__ubuf__ int16_t *>(maskNe + g * 256U), repAnd, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(curX));
        for (uint32_t g = 0U; g < gCnt; ++g) vreducev2(hitSW + g * stride, sxJPlus1, reinterpret_cast<__ubuf__ uint32_t *>(maskW + g * 256U), 1, 1, 0, 8, 0);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        for (uint32_t g = 0U; g < gCnt; ++g) {
            const uint8_t q = active[ai + g];
            __ubuf__ uint32_t *h = hitSW + g * stride;
            __ubuf__ int32_t *dst = lo1Buf + q * padK8;
            uint32_t f = foundCnt[q];
            if (firstWave && h[maxNb - 1U] != 0U) {
                for (uint32_t k = 0U; k < maxNb; ++k) dst[k] = static_cast<int32_t>(h[k] - 1U);
                foundCnt[q] = static_cast<uint8_t>(maxNb);
            } else {
                uint32_t k = 0U;
                while (f < maxNb && h[k] != 0U) dst[f++] = static_cast<int32_t>(h[k++] - 1U);
                foundCnt[q] = static_cast<uint8_t>(f);
                if (f < maxNb) active[newActive++] = q;
            }
        }
    }
    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    return newActive;
}

__aicore__ inline void EmitDualGridBlockOpt(
    uint32_t gridSubMode, uint32_t qCnt, uint32_t padK, uint32_t padK8, bool subOne, bool scalarLo1,
    const __ubuf__ uint32_t *origQUb, uint32_t yOff,
    __ubuf__ int32_t *lo1Buf, __ubuf__ int32_t *hiBuf, __ubuf__ int32_t *lo0Buf, __ubuf__ int32_t *hiBufCopy,
    __ubuf__ int32_t *qOrigBuf, __ubuf__ uint32_t *interOff, __ubuf__ int64_t *outBuf0, __ubuf__ int64_t *outBuf1,
    uint32_t bufSlot, bool &slotBusy, __gm__ int64_t *dstRow0, __gm__ int64_t *dstRow1,
    __ubuf__ int32_t *resUb, __ubuf__ uint32_t *resQIdUb, uint32_t &resSavedQ)
{
    const uint32_t totU32 = qCnt * padK8;
    const uint8_t repAll = static_cast<uint8_t>((totU32 + 63U) >> 6);
    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    if (gridSubMode == 2U) {
        if (scalarLo1) { set_flag(PIPE_S, PIPE_V, EVENT_ID2); wait_flag(PIPE_S, PIPE_V, EVENT_ID2); }
        if (subOne) { vadds(lo1Buf, lo1Buf, static_cast<int32_t>(-1), repAll, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
        copy_ubuf_to_ubuf(resUb + resSavedQ * padK8, lo1Buf, 0, 1, static_cast<uint16_t>(totU32 >> 3), 0, 0);
        pipe_barrier(PIPE_V);
        for (uint32_t q = 0U; q < qCnt; ++q) resQIdUb[resSavedQ + q] = origQUb[yOff + q];
        resSavedQ += qCnt;
        return;
    }
    if (scalarLo1) { set_flag(PIPE_S, PIPE_V, EVENT_ID2); wait_flag(PIPE_S, PIPE_V, EVENT_ID2); }
    if (subOne) { vadds(lo1Buf, lo1Buf, static_cast<int32_t>(-1), repAll, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    const uint8_t repI64 = static_cast<uint8_t>((totU32 * 2U + 63U) >> 6);
    vmins(hiBuf, lo1Buf, static_cast<int32_t>(0), repAll, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    if (gridSubMode == 0U) {
        const uint64_t kMask = (padK8 == 64U) ? static_cast<uint64_t>(-1) : ((1ULL << padK8) - 1ULL);
        set_vector_mask(0ULL, kMask);
        for (uint32_t q = 0U; q < qCnt; ++q) vector_dup(qOrigBuf + q * padK8, static_cast<int32_t>(origQUb[yOff + q]), 1, 1, 1, 8, 8);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1)); pipe_barrier(PIPE_V);
        vor(reinterpret_cast<__ubuf__ int16_t *>(lo0Buf), reinterpret_cast<__ubuf__ int16_t *>(qOrigBuf), reinterpret_cast<__ubuf__ int16_t *>(hiBuf), repAll, 1, 1, 1, 8, 8, 8);
        vadds(hiBufCopy, hiBuf, static_cast<int32_t>(0), repAll, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    }
    if (slotBusy) { if (bufSlot == 0U) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); else wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); }
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(outBuf1), interOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(lo1Buf)), 8, repI64);
    if (gridSubMode == 0U) vgather(reinterpret_cast<__ubuf__ uint32_t *>(outBuf0), interOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(lo0Buf)), 8, repI64);
    if (bufSlot == 0U) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); }
    else               { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); }
    const uint32_t outBytes = padK * 8U;
    for (uint32_t q = 0U; q < qCnt; ++q) {
        const uint64_t slot = static_cast<uint64_t>(origQUb[yOff + q]) * padK;
        if (gridSubMode == 0U) copy_ubuf_to_gm_align_b8(dstRow0 + slot, outBuf0 + q * padK8, 0, 1, outBytes, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b8(dstRow1 + slot, outBuf1 + q * padK8, 0, 1, outBytes, 0, 0, 0, 0);
    }
    if (bufSlot == 0U) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); else set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    slotBusy = true;
}

template <typename DT_X>
__aicore__ inline void Compute3DBBoxFastOpt(
    const __gm__ DT_X *xGm, uint32_t xs, uint32_t myX0, uint32_t myX1,
    __gm__ float *bboxScratchGm, uint32_t bid, uint32_t numCores,
    __ubuf__ uint8_t *ub,
    float &gMin0, float &gMin1, float &gMin2, float &gMaxSpan)
{
    __ubuf__ uint32_t *gOff   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 0U);
    __ubuf__ uint8_t  *pRaw   = reinterpret_cast<__ubuf__ uint8_t *>(ub + 512U);
    __ubuf__ float    *pF32   = reinterpret_cast<__ubuf__ float *>(ub + 1536U);
    __ubuf__ float    *c0     = reinterpret_cast<__ubuf__ float *>(ub + 2560U);
    __ubuf__ float    *c1     = reinterpret_cast<__ubuf__ float *>(ub + 3072U);
    __ubuf__ float    *c2     = reinterpret_cast<__ubuf__ float *>(ub + 3584U);
    __ubuf__ float    *rRes   = reinterpret_cast<__ubuf__ float *>(ub + 4096U);
    __ubuf__ float    *myBB   = reinterpret_cast<__ubuf__ float *>(ub + 4608U);
    __ubuf__ float    *allBB  = reinterpret_cast<__ubuf__ float *>(ub + 5120U);

    const uint32_t myCnt = (myX1 > myX0) ? (myX1 - myX0) : 0U;
    const uint32_t sCnt = MinU32(64U, myCnt);
    float mn0 = 1.0e30f, mn1 = 1.0e30f, mn2 = 1.0e30f;
    float mx0 = -1.0e30f, mx1 = -1.0e30f, mx2 = -1.0e30f;

    if (sCnt == 64U) {
        copy_gm_to_ubuf_align_b8(pRaw, const_cast<__gm__ DT_X *>(xGm + static_cast<uint64_t>(xs + myX0) * 3ULL), 0, 1, 64U * 3U * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        FastInitSeqVec(gOff, 1U, 12U, 0U);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        __ubuf__ float *fPtr = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(pRaw) : pF32;
        if constexpr (sizeof(DT_X) == 2U) { vconv_f162f32(pF32, reinterpret_cast<__ubuf__ half *>(pRaw), 3, 1, 1, 8, 4); pipe_barrier(PIPE_V); }
        const uint32_t fBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(fPtr));
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(c0), gOff, fBaseU + 0U, 8, 1);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(c1), gOff, fBaseU + 4U, 8, 1);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(c2), gOff, fBaseU + 8U, 8, 1); pipe_barrier(PIPE_V);
        vcmin(rRes + 0U,  c0, 1, 1, 1, 8, ONLY_VALUE);
        vcmin(rRes + 8U,  c1, 1, 1, 1, 8, ONLY_VALUE);
        vcmin(rRes + 16U, c2, 1, 1, 1, 8, ONLY_VALUE);
        vcmax(rRes + 24U, c0, 1, 1, 1, 8, ONLY_VALUE);
        vcmax(rRes + 32U, c1, 1, 1, 1, 8, ONLY_VALUE);
        vcmax(rRes + 40U, c2, 1, 1, 1, 8, ONLY_VALUE);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        mn0 = rRes[0]; mn1 = rRes[8]; mn2 = rRes[16];
        mx0 = rRes[24]; mx1 = rRes[32]; mx2 = rRes[40];
    }

    myBB[0] = mn0; myBB[1] = mn1; myBB[2] = mn2;
    myBB[3] = mx0; myBB[4] = mx1; myBB[5] = mx2;
    myBB[6] = 0.0f; myBB[7] = 0.0f;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8(bboxScratchGm + bid * 8U, myBB, 0, 1, 32U, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    AscendC::SyncAll<true>();

    copy_gm_to_ubuf_align_b8(allBB, bboxScratchGm, 0, 1, numCores * 32U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    float fmn0 = 1.0e30f, fmn1 = 1.0e30f, fmn2 = 1.0e30f;
    float fmx0 = -1.0e30f, fmx1 = -1.0e30f, fmx2 = -1.0e30f;
    for (uint32_t c = 0U; c < numCores; ++c) {
        const uint32_t o = c * 8U;
        if (allBB[o + 0U] < fmn0) fmn0 = allBB[o + 0U];
        if (allBB[o + 1U] < fmn1) fmn1 = allBB[o + 1U];
        if (allBB[o + 2U] < fmn2) fmn2 = allBB[o + 2U];
        if (allBB[o + 3U] > fmx0) fmx0 = allBB[o + 3U];
        if (allBB[o + 4U] > fmx1) fmx1 = allBB[o + 4U];
        if (allBB[o + 5U] > fmx2) fmx2 = allBB[o + 5U];
    }
    gMin0 = fmn0; gMin1 = fmn1; gMin2 = fmn2;
    float s0 = fmx0 - fmn0, s1 = fmx1 - fmn1, s2 = fmx2 - fmn2;
    gMaxSpan = (s0 > s1) ? ((s0 > s2) ? s0 : s2) : ((s1 > s2) ? s1 : s2);
}

template <typename DT_X>
__aicore__ inline void RunDualGridGeneral(
    const __gm__ DT_X *xGm, const __gm__ DT_X *yGm,
    const __gm__ int64_t *ptrX, const __gm__ int64_t *ptrY,
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1,
    __gm__ uint8_t *wsGm, uint32_t gridSubMode, bool histDisjoint, bool usePack32,
    uint32_t N, uint32_t M, uint32_t D, uint32_t B,
    uint32_t maxNb, uint32_t ignoreSame,
    uint32_t bid, uint32_t numCores, uint32_t qUnit,
    float rVal, float r2Val)
{
    (void)gridSubMode;
    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    const uint32_t T = (D == 3U) ? 512U : 256U;
    const uint32_t ptBytes = usePack32 ? 32U : 16U;
    const uint32_t ptU32   = usePack32 ? 8U : 4U;
    const uint32_t xSortMax = 1536U;

    const uint64_t histBytes  = Align512U64(static_cast<uint64_t>(numCores) * T * 2ULL);
    const uint64_t xPackBytes = Align512U64(static_cast<uint64_t>(N) * ptBytes);
    const uint64_t yPackBytes = Align512U64(static_cast<uint64_t>(M) * ptBytes);
    const uint32_t myXMaxHost = (((N + 15U) >> 4) + numCores - 1U) / numCores * 16U;
    const uint32_t myYMaxHost = (((M + 15U) >> 4) + numCores - 1U) / numCores * 16U;
    const uint32_t inUbCap    = usePack32 ? 1024U : INUB_PACK16_CAP;
    const bool inUbGlobal     = ((myXMaxHost + myYMaxHost) <= inUbCap);
    const uint64_t xBktBytes  = inUbGlobal ? 0ULL : Align512U64(static_cast<uint64_t>(N) * 2ULL);
    const uint64_t yBktBytes  = inUbGlobal ? 0ULL : Align512U64(static_cast<uint64_t>(M) * 2ULL);

    __gm__ uint8_t *scratchGm = wsGm;
    __gm__ int16_t  *allHistX  = reinterpret_cast<__gm__ int16_t *>(scratchGm);
    __gm__ int16_t  *allHistY  = reinterpret_cast<__gm__ int16_t *>(scratchGm + histBytes);
    const uint64_t packBaseOff = histDisjoint ? (histBytes * 2ULL) : 0ULL;
    __gm__ uint32_t *xPackedGm = reinterpret_cast<__gm__ uint32_t *>(scratchGm + packBaseOff);
    __gm__ uint32_t *yPackedGm = reinterpret_cast<__gm__ uint32_t *>(scratchGm + packBaseOff + xPackBytes);
    const uint64_t bktBaseOff  = histDisjoint
                                     ? (histBytes * 2ULL + xPackBytes + yPackBytes)
                                     : ((xPackBytes + yPackBytes > histBytes * 2ULL) ? (xPackBytes + yPackBytes) : (histBytes * 2ULL));
    __gm__ uint16_t *xBucket   = reinterpret_cast<__gm__ uint16_t *>(scratchGm + bktBaseOff);
    __gm__ uint16_t *yBucket   = reinterpret_cast<__gm__ uint16_t *>(scratchGm + bktBaseOff + xBktBytes);

    const bool needPadOut = ((maxNb & 3U) != 0U);
    const uint32_t padK  = needPadOut ? ((maxNb + 3U) & ~3U) : maxNb;
    const uint32_t padK8 = (padK + 7U) & ~7U;
    const uint32_t qBlk  = MinU32(32U, 512U / padK8);
    __gm__ int64_t *dstRow0 = outRow0, *dstRow1 = outRow1;
    if (needPadOut) {
        const uint64_t scratchTot = bktBaseOff + xBktBytes + yBktBytes;
        const uint64_t padBytes = Align512U64(static_cast<uint64_t>(M) * padK * 8ULL);
        dstRow0 = reinterpret_cast<__gm__ int64_t *>(wsGm + scratchTot);
        dstRow1 = reinterpret_cast<__gm__ int64_t *>(wsGm + scratchTot + padBytes);
    }

    int64_t pxArr[17], pyArr[17];
    if (B == 1U) { pxArr[0] = 0; pxArr[1] = static_cast<int64_t>(N); pyArr[0] = 0; pyArr[1] = static_cast<int64_t>(M); }
    else {
        __ubuf__ int64_t *ubPx = reinterpret_cast<__ubuf__ int64_t *>(ub + 0U), *ubPy = reinterpret_cast<__ubuf__ int64_t *>(ub + 256U);
        copy_gm_to_ubuf_align_b8(ubPx, const_cast<__gm__ int64_t *>(ptrX), 0, 1, (B + 1U) * 8U, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b8(ubPy, const_cast<__gm__ int64_t *>(ptrY), 0, 1, (B + 1U) * 8U, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t i = 0U; i <= B; ++i) { pxArr[i] = ubPx[i]; pyArr[i] = ubPy[i]; }
        pxArr[0] = 0; pxArr[B] = static_cast<int64_t>(N); pyArr[0] = 0; pyArr[B] = static_cast<int64_t>(M);
    }

    uint32_t runPackXS[512];
    uint32_t runPackYS[512];

    for (uint32_t b = 0U; b < B; ++b) {
        int64_t ys64 = pyArr[b], ye64 = pyArr[b + 1U], xs64 = pxArr[b], xe64 = pxArr[b + 1U];
        if (ys64 < 0) ys64 = 0; if (ye64 > static_cast<int64_t>(M)) ye64 = static_cast<int64_t>(M);
        if (xs64 < 0) xs64 = 0; if (xe64 > static_cast<int64_t>(N)) xe64 = static_cast<int64_t>(N);
        if (ys64 >= ye64) continue;
        const uint32_t ys = static_cast<uint32_t>(ys64), ye = static_cast<uint32_t>(ye64), nbY = ye - ys;

        if (xs64 >= xe64) {
            __ubuf__ int64_t *negBuf = reinterpret_cast<__ubuf__ int64_t *>(ub + 0U);
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vector_dup(reinterpret_cast<__ubuf__ int32_t *>(negBuf), static_cast<int32_t>(-1), static_cast<uint8_t>((NEG_BUF_LEN * 2U) >> 6), 1, 1, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            const uint32_t qPer = (nbY + numCores - 1U) / numCores;
            const uint32_t q0 = MinU32(nbY, bid * qPer), q1 = MinU32(nbY, q0 + qPer);
            if (q1 > q0) FillNegOneRange(dstRow0, dstRow1, static_cast<uint64_t>(ys + q0) * padK, static_cast<uint64_t>(q1 - q0) * padK, negBuf);
            if (b + 1U < B || needPadOut) AscendC::SyncAll<true>();
            continue;
        }

        const uint32_t xs = static_cast<uint32_t>(xs64), xe = static_cast<uint32_t>(xe64), nbX = xe - xs;
        const uint32_t xChunks16 = (nbX + 15U) >> 4, xBase16 = xChunks16 / numCores, xRem16 = xChunks16 - xBase16 * numCores;
        const uint32_t myX0 = MinU32(nbX, (bid * xBase16 + (bid < xRem16 ? bid : xRem16)) << 4);
        const uint32_t myX1 = MinU32(nbX, ((bid + 1U) * xBase16 + (bid + 1U < xRem16 ? (bid + 1U) : xRem16)) << 4);
        const uint32_t myXCnt = (myX1 > myX0) ? (myX1 - myX0) : 0U;

        const uint32_t yChunks16 = (nbY + 15U) >> 4, yBase16 = yChunks16 / numCores, yRem16 = yChunks16 - yBase16 * numCores;
        const uint32_t myY0 = MinU32(nbY, (bid * yBase16 + (bid < yRem16 ? bid : yRem16)) << 4);
        const uint32_t myY1 = MinU32(nbY, ((bid + 1U) * yBase16 + (bid + 1U < yRem16 ? (bid + 1U) : yRem16)) << 4);
        const uint32_t myYCnt = (myY1 > myY0) ? (myY1 - myY0) : 0U;
        const bool inUbMode = inUbGlobal && ((myXCnt + myYCnt) <= inUbCap);

        float cellSize = (D == 3U) ? (2.0f * rVal) : rVal;
        float negO0 = 0.0f, negO1 = 0.0f, negO2 = 0.0f;
        if (D == 3U && B == 1U && nbX >= 32768U) {
            float gmn0, gmn1, gmn2, gSpan;
            Compute3DBBoxFastOpt<DT_X>(xGm, xs, myX0, myX1, reinterpret_cast<__gm__ float *>(scratchGm + histBytes * 2ULL), bid, numCores, ub, gmn0, gmn1, gmn2, gSpan);
            if (gSpan > 15.9f * rVal && gSpan <= 28.0f * rVal) {
                cellSize = gSpan * 0.1255f;
                negO0 = -gmn0; negO1 = -gmn1; negO2 = -gmn2;
            }
        }
        const float invCell = 1.0f / (cellSize * 1.0001220703125f);

        const bool oneShot1536 = (!usePack32 && inUbMode && myXCnt <= 1536U && myYCnt <= 1536U);
        __ubuf__ uint32_t *runPackX   = reinterpret_cast<__ubuf__ uint32_t *>(ub + (oneShot1536 ? 106496U : 90112U));
        __ubuf__ uint32_t *runPackY   = reinterpret_cast<__ubuf__ uint32_t *>(ub + (oneShot1536 ? 110592U : 98304U));
        __ubuf__ uint32_t *packEvenUb = reinterpret_cast<__ubuf__ uint32_t *>(ub + 114688U);
        const uint32_t myXPad2    = (myXCnt + 1U) & ~1U;
        const uint32_t myYPad64   = (myYCnt + 63U) & ~63U;
        const uint32_t myXYStride = MaxU32((myXCnt + 63U) & ~63U, (myXPad2 + myYPad64 + 1U) & ~1U);
        __ubuf__ uint32_t *packOddUb  = packEvenUb + myXYStride * 4U;

        uint32_t *rpXS = (usePack32 && inUbMode && myXCnt <= 512U) ? runPackXS : nullptr;
        uint32_t *rpYS = (usePack32 && inUbMode && myYCnt <= 512U) ? runPackYS : nullptr;

        const uint32_t axisBits = (D == 3U) ? 3U : 4U;
        uint32_t nRunsX = 0U, nRunsY = 0U;
        if (oneShot1536) {
            nRunsX = HashAndPack1536OneShotOpt<DT_X, false>(xGm, xs, myX0, myX1, D, T, axisBits, invCell, negO0, negO1, negO2, packEvenUb, packOddUb, runPackX, allHistX, bid, ub);
            nRunsY = (D == 3U)
                ? HashAndPack1536OneShotOpt<DT_X, true>(yGm, ys, myY0, myY1, D, T, axisBits, invCell, negO0, negO1, negO2, packEvenUb + myXPad2 * 4U, packOddUb + myXPad2 * 4U, runPackY, allHistY, bid, ub)
                : HashAndPack1536OneShotOpt<DT_X, false>(yGm, ys, myY0, myY1, D, T, axisBits, invCell, negO0, negO1, negO2, packEvenUb + myXPad2 * 4U, packOddUb + myXPad2 * 4U, runPackY, allHistY, bid, ub);
        } else {
            const uint32_t maxP1 = MinU32(GRID_CHUNK, MaxU32(myXCnt, myYCnt));
            if (maxP1 > 0U) {
                FastInitSeqVec(reinterpret_cast<__ubuf__ uint32_t *>(ub + 0U), (maxP1 + 63U) >> 6, D * 4U, 0U);
                if (inUbMode) {
                    if (usePack32) FastInitTranspose32Off512(reinterpret_cast<__ubuf__ uint32_t *>(ub + 2048U));
                    else           FastInitTranspose16Off512(reinterpret_cast<__ubuf__ uint32_t *>(ub + 2048U));
                    __ubuf__ int32_t *origI32 = reinterpret_cast<__ubuf__ int32_t *>(ub + 22528U);
                    FastInitSeqVec(reinterpret_cast<__ubuf__ uint32_t *>(origI32), 8U, 1U, 0U);
                    vmuls(reinterpret_cast<__ubuf__ int32_t *>(ub + 18432U), origI32, 4, 8, 1, 1, 8, 8);
                    vmuls(reinterpret_cast<__ubuf__ int32_t *>(ub + 20480U), origI32, 8, 8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                    vadds(reinterpret_cast<__ubuf__ int32_t *>(ub + 20480U), reinterpret_cast<__ubuf__ int32_t *>(ub + 20480U), 4, 8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                }
            }
            if (usePack32) {
                nRunsX = HashAndPackInUbOpt<DT_X, false, true>(xGm, xs, myX0, myX1, D, T, axisBits, invCell, negO0, negO1, negO2, inUbMode, packEvenUb, nullptr, runPackX, rpXS, xBucket, allHistX, bid, ub);
                nRunsY = (D == 3U)
                    ? HashAndPackInUbOpt<DT_X, true, true>(yGm, ys, myY0, myY1, D, T, axisBits, invCell, negO0, negO1, negO2, inUbMode, packEvenUb + myXCnt * 8U, nullptr, runPackY, rpYS, yBucket, allHistY, bid, ub)
                    : HashAndPackInUbOpt<DT_X, false, true>(yGm, ys, myY0, myY1, D, T, axisBits, invCell, negO0, negO1, negO2, inUbMode, packEvenUb + myXCnt * 8U, nullptr, runPackY, rpYS, yBucket, allHistY, bid, ub);
            } else {
                nRunsX = HashAndPackInUbOpt<DT_X, false, false>(xGm, xs, myX0, myX1, D, T, axisBits, invCell, negO0, negO1, negO2, inUbMode, packEvenUb, packOddUb, runPackX, nullptr, xBucket, allHistX, bid, ub);
                nRunsY = (D == 3U)
                    ? HashAndPackInUbOpt<DT_X, true, false>(yGm, ys, myY0, myY1, D, T, axisBits, invCell, negO0, negO1, negO2, inUbMode, packEvenUb + myXPad2 * 4U, packOddUb + myXPad2 * 4U, runPackY, nullptr, yBucket, allHistY, bid, ub)
                    : HashAndPackInUbOpt<DT_X, false, false>(yGm, ys, myY0, myY1, D, T, axisBits, invCell, negO0, negO1, negO2, inUbMode, packEvenUb + myXPad2 * 4U, packOddUb + myXPad2 * 4U, runPackY, nullptr, yBucket, allHistY, bid, ub);
            }
        }
        AscendC::SyncAll<true>();

        __ubuf__ uint32_t *bStartXUb = reinterpret_cast<__ubuf__ uint32_t *>(ub + 0U);
        __ubuf__ uint32_t *bLenXUb   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 2048U);
        __ubuf__ uint32_t *bLenYUb   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 4096U);
        __ubuf__ uint32_t *bStartYUb = reinterpret_cast<__ubuf__ uint32_t *>(ub + 6144U);
        __ubuf__ uint32_t *myDstXUb  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 8192U);
        __ubuf__ uint32_t *myDstYUb  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 10240U);

        ComputeDualBucketTablesU16Opt(
            allHistX, allHistY, bid, numCores, T,
            nbX, myXMaxHost, nbY, myYMaxHost,
            bStartXUb, bLenXUb, myDstXUb,
            bStartYUb, bLenYUb, myDstYUb,
            ub + 12288U);
        if (!histDisjoint) AscendC::SyncAll<true>();

        if (inUbMode) {
            if (usePack32) {
                Scatter32SingleWaveOpt(nRunsX, (myXCnt > GRID_CHUNK), runPackX, rpXS, packEvenUb, myDstXUb, xPackedGm);
                Scatter32SingleWaveOpt(nRunsY, (myYCnt > GRID_CHUNK), runPackY, rpYS, packEvenUb + myXCnt * 8U, myDstYUb, yPackedGm);
                AscendC::SyncAll<true>();
            } else {
                __ubuf__ uint32_t *oddDstX = reinterpret_cast<__ubuf__ uint32_t *>(ub + 12288U);
                __ubuf__ uint32_t *oddOffX = reinterpret_cast<__ubuf__ uint32_t *>(ub + 20480U);
                __ubuf__ uint32_t *oddDstY = reinterpret_cast<__ubuf__ uint32_t *>(ub + 28672U);
                __ubuf__ uint32_t *oddOffY = reinterpret_cast<__ubuf__ uint32_t *>(ub + 36864U);
                const uint32_t nLeadX = Scatter16ZeroCopyWaveAOpt(nRunsX, true, runPackX, packEvenUb, packOddUb, myDstXUb, xPackedGm, oddDstX, oddOffX);
                const uint32_t nLeadY = Scatter16ZeroCopyWaveAOpt(nRunsY, true, runPackY, packEvenUb + myXPad2 * 4U, packOddUb + myXPad2 * 4U, myDstYUb, yPackedGm, oddDstY, oddOffY);
                AscendC::SyncAll<true>();
                Scatter16ZeroCopyWaveBOpt(nLeadX, oddDstX, oddOffX, packEvenUb, packOddUb, xPackedGm);
                Scatter16ZeroCopyWaveBOpt(nLeadY, oddDstY, oddOffY, packEvenUb + myXPad2 * 4U, packOddUb + myXPad2 * 4U, yPackedGm);
                AscendC::SyncAll<true>();
            }
        } else {
            const uint32_t maxXC = ((((nbX + 15U) >> 4) + numCores - 1U) / numCores) * 16U;
            const uint32_t maxYC = ((((nbY + 15U) >> 4) + numCores - 1U) / numCores) * 16U;
            Scatter16FallbackOpt<DT_X>(xGm, xBucket, xPackedGm, xs, myX0, myX1, D, myDstXUb, ub + 12288U);
            for (uint32_t pad = (myXCnt + GRID_CHUNK - 1U) / GRID_CHUNK; pad < (maxXC + GRID_CHUNK - 1U) / GRID_CHUNK; ++pad) { AscendC::SyncAll<true>(); AscendC::SyncAll<true>(); }
            Scatter16FallbackOpt<DT_X>(yGm, yBucket, yPackedGm, ys, myY0, myY1, D, myDstYUb, ub + 12288U);
            for (uint32_t pad = (myYCnt + GRID_CHUNK - 1U) / GRID_CHUNK; pad < (maxYC + GRID_CHUNK - 1U) / GRID_CHUNK; ++pad) { AscendC::SyncAll<true>(); AscendC::SyncAll<true>(); }
        }

        __ubuf__ uint32_t *gatherPtOff   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 8192U);   // 6KB
        __ubuf__ uint32_t *payloadOff    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 14336U);  // 6KB
        __ubuf__ uint32_t *extractOff    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 20480U);  // 6KB
        __ubuf__ float    *sx0           = reinterpret_cast<__ubuf__ float *>(ub + 26624U);     // 6KB
        __ubuf__ float    *sx1           = reinterpret_cast<__ubuf__ float *>(ub + 32768U);     // 6KB
        __ubuf__ float    *sx2           = reinterpret_cast<__ubuf__ float *>(ub + 38912U);     // 6KB
        __ubuf__ uint32_t *sxJ           = reinterpret_cast<__ubuf__ uint32_t *>(ub + 45056U);  // 6KB
        __ubuf__ float    *sxJF32        = reinterpret_cast<__ubuf__ float *>(ub + 51200U);     // 6KB
        __ubuf__ uint8_t  *maskNe        = ub + 57344U;                                         // 6KB (disjoint!)

        __ubuf__ uint32_t *yPackRaw      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 65536U);  // 2KB (64*32B)
        __ubuf__ float    *ny0Ub         = reinterpret_cast<__ubuf__ float *>(ub + 67584U);     // 256B
        __ubuf__ float    *ny1Ub         = reinterpret_cast<__ubuf__ float *>(ub + 67840U);     // 256B
        __ubuf__ float    *ny2Ub         = reinterpret_cast<__ubuf__ float *>(ub + 68096U);     // 256B
        __ubuf__ uint32_t *origQUb       = reinterpret_cast<__ubuf__ uint32_t *>(ub + 68352U);  // 256B

        __ubuf__ int32_t  *resLoc        = reinterpret_cast<__ubuf__ int32_t *>(ub + 69632U);   // 2KB (512 i32)
        __ubuf__ int32_t  *hiSign        = reinterpret_cast<__ubuf__ int32_t *>(ub + 71680U);   // 2KB (512 i32)
        __ubuf__ int32_t  *resRow0       = reinterpret_cast<__ubuf__ int32_t *>(ub + 73728U);   // 2KB (512 i32)
        __ubuf__ int64_t  *out64_0S[2]   = { reinterpret_cast<__ubuf__ int64_t *>(ub + 75776U), reinterpret_cast<__ubuf__ int64_t *>(ub + 83968U) };
        __ubuf__ int64_t  *out64_1S[2]   = { reinterpret_cast<__ubuf__ int64_t *>(ub + 79872U), reinterpret_cast<__ubuf__ int64_t *>(ub + 88064U) };

        __ubuf__ uint32_t *xPackRaw      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 92160U);  // 48KB
        __ubuf__ uint32_t *xJ            = reinterpret_cast<__ubuf__ uint32_t *>(ub + 141312U); // 6KB
        __ubuf__ float    *keyF32        = reinterpret_cast<__ubuf__ float *>(ub + 147456U);    // 6KB
        __ubuf__ float    *propA         = reinterpret_cast<__ubuf__ float *>(ub + 153600U);    // 12KB
        __ubuf__ float    *propB         = reinterpret_cast<__ubuf__ float *>(ub + 165888U);    // 12KB
        __ubuf__ uint32_t *permOff       = reinterpret_cast<__ubuf__ uint32_t *>(ub + 178176U); // 6KB
        __ubuf__ uint32_t *permPtOff     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 184320U); // 6KB

        __ubuf__ float    *tmpW          = reinterpret_cast<__ubuf__ float *>(ub + 92160U);     // 48KB (12288 f32)
        __ubuf__ float    *d2W           = reinterpret_cast<__ubuf__ float *>(ub + 141312U);    // 48KB (12288 f32)
        __ubuf__ uint32_t *hitSW         = reinterpret_cast<__ubuf__ uint32_t *>(ub + 92160U);  // 48KB (12288 u32)
        __ubuf__ int32_t  *ignI32        = reinterpret_cast<__ubuf__ int32_t *>(ub + 141312U);  // 8KB
        __ubuf__ float    *ignF32        = reinterpret_cast<__ubuf__ float *>(ub + 149504U);    // 8KB
        __ubuf__ uint32_t *ignOut        = reinterpret_cast<__ubuf__ uint32_t *>(ub + 157696U); // 8KB
        __ubuf__ uint8_t  *maskIgn       = ub + 165888U;                                        // 1KB
        __ubuf__ uint8_t  *maskT         = ub + 190464U;                                        // 6KB (disjoint from tmpW/d2W/hitSW!)
        __ubuf__ float    *y0Broad       = reinterpret_cast<__ubuf__ float *>(ub + 92160U);
        __ubuf__ float    *y1Broad       = reinterpret_cast<__ubuf__ float *>(ub + 100352U);
        __ubuf__ float    *y2Broad       = reinterpret_cast<__ubuf__ float *>(ub + 108544U);
        __ubuf__ float    *tmpW0         = reinterpret_cast<__ubuf__ float *>(ub + 116736U);
        __ubuf__ float    *tmpW1         = reinterpret_cast<__ubuf__ float *>(ub + 124928U);
        __ubuf__ float    *d2W_fb        = reinterpret_cast<__ubuf__ float *>(ub + 133120U);
        __ubuf__ uint8_t  *mHit          = ub + 149504U;

        const uint32_t repSortMax = xSortMax >> 6; // 24
        FastInitSeqVec(payloadOff, repSortMax, 4U, 0U);
        vmuls(reinterpret_cast<__ubuf__ int32_t *>(gatherPtOff), reinterpret_cast<__ubuf__ int32_t *>(payloadOff), static_cast<int32_t>(ptBytes >> 2), static_cast<uint8_t>(repSortMax), 1, 1, 8, 8);
        vmuls(reinterpret_cast<__ubuf__ int32_t *>(extractOff),  reinterpret_cast<__ubuf__ int32_t *>(payloadOff), 2, static_cast<uint8_t>(repSortMax), 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(extractOff),  reinterpret_cast<__ubuf__ int32_t *>(extractOff), 4, static_cast<uint8_t>(repSortMax), 1, 1, 8, 8); pipe_barrier(PIPE_V);

        const uint32_t xPackBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(xPackRaw));
        const uint32_t yPackBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(yPackRaw));
        const uint32_t outBytes   = padK * 8U;
        const uint16_t padK8Blks  = static_cast<uint16_t>(padK8 >> 3);

        const uint32_t qBase = nbY / numCores, qRem = nbY - qBase * numCores;
        const uint32_t myQ0 = bid * qBase + (bid < qRem ? bid : qRem);
        const uint32_t myQ1 = myQ0 + qBase + (bid < qRem ? 1U : 0U);

        uint8_t active[32], foundCnt[32];
        uint32_t nbList[9];
        uint32_t batchQOrigS[64];
        float ny0S[64], ny1S[64], ny2S[64];
        bool mte3Busy[2] = {false, false};
        uint32_t curESlot = 0U;

        uint32_t qPrefix = 0U;
        for (uint32_t bOrd = 0U; bOrd < T && qPrefix < myQ1; ++bOrd) {
            const uint32_t bY = (bOrd * 197U) & (T - 1U);
            const uint32_t bLenYCur = bLenYUb[bY];
            if (bLenYCur == 0U) continue;
            const uint32_t bEndQ = qPrefix + bLenYCur;
            if (bEndQ <= myQ0) { qPrefix = bEndQ; continue; }
            const uint32_t sub0 = (myQ0 > qPrefix) ? (myQ0 - qPrefix) : 0U;
            const uint32_t sub1 = (myQ1 < bEndQ) ? (myQ1 - qPrefix) : bLenYCur;
            const uint32_t bYStart = bStartYUb[bY];

            uint32_t nNb = 0U, totNbX = 0U;
            if (D == 3U) {
                const uint32_t kx = (bY >> 6) & 7U, ky = (bY >> 3) & 7U, kz = bY & 7U;
                const uint32_t xAxes[2] = {(kx + 7U) & 7U, kx};
                const uint32_t yAxes[2] = {(ky + 7U) & 7U, ky};
                const uint32_t zAxes[2] = {(kz + 7U) & 7U, kz};
                for (uint32_t ix = 0U; ix < 2U; ++ix)
                    for (uint32_t iy = 0U; iy < 2U; ++iy)
                        for (uint32_t iz = 0U; iz < 2U; ++iz) {
                            const uint32_t nb = (xAxes[ix] << 6) | (yAxes[iy] << 3) | zAxes[iz];
                            const uint32_t l = bLenXUb[nb];
                            if (l > 0U) { nbList[nNb++] = nb; totNbX += l; }
                        }
            } else {
                const uint32_t ky = (bY >> 4) & 15U, kx = bY & 15U;
                const uint32_t yAxes[3] = {(ky + 15U) & 15U, ky, (ky + 1U) & 15U};
                const uint32_t xAxes[3] = {(kx + 15U) & 15U, kx, (kx + 1U) & 15U};
                for (uint32_t iy = 0U; iy < 3U; ++iy)
                    for (uint32_t ix = 0U; ix < 3U; ++ix) {
                        const uint32_t nb = (yAxes[iy] << 4) | xAxes[ix];
                        const uint32_t l = bLenXUb[nb];
                        if (l > 0U) { nbList[nNb++] = nb; totNbX += l; }
                    }
            }

            if (totNbX == 0U) {
                for (uint32_t sOff = sub0; sOff < sub1; sOff += qBlk) {
                    const uint32_t qCnt = MinU32(qBlk, sub1 - sOff);
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                    copy_gm_to_ubuf_align_b8(yPackRaw, yPackedGm + static_cast<uint64_t>(bYStart + sOff) * ptU32, 0, 1, qCnt * ptBytes, 0, 0, 0, 0);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    vgather(origQUb, gatherPtOff, yPackBaseU + 12U, 8, 1);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
                    if (mte3Busy[curESlot]) {
                        if (curESlot == 0U) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); else wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                        mte3Busy[curESlot] = false;
                    }
                    const uint8_t repDup = static_cast<uint8_t>((qCnt * padK8 * 2U + 63U) >> 6);
                    vector_dup(reinterpret_cast<__ubuf__ int32_t *>(out64_0S[curESlot]), static_cast<int32_t>(-1), repDup, 1, 1, 8, 8);
                    vector_dup(reinterpret_cast<__ubuf__ int32_t *>(out64_1S[curESlot]), static_cast<int32_t>(-1), repDup, 1, 1, 8, 8);
                    if (curESlot == 0U) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); }
                    else                { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); }
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
                    __ubuf__ int64_t *o0 = out64_0S[curESlot], *o1 = out64_1S[curESlot];
                    for (uint32_t q = 0U; q < qCnt; ++q) {
                        const uint64_t slot = static_cast<uint64_t>(origQUb[q]) * padK;
                        copy_ubuf_to_gm_align_b8(dstRow0 + slot, o0 + q * padK8, 0, 1, outBytes, 0, 0, 0, 0);
                        copy_ubuf_to_gm_align_b8(dstRow1 + slot, o1 + q * padK8, 0, 1, outBytes, 0, 0, 0, 0);
                    }
                    if (curESlot == 0U) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); else set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                    mte3Busy[curESlot] = true; curESlot ^= 1U;
                }
                qPrefix = bEndQ; continue;
            }

            if (totNbX <= xSortMax) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                uint32_t ubPos = 0U, gapIdx[9], nGaps = 0U, curX = 0U;
                for (uint32_t ni = 0U; ni < nNb; ) {
                    uint32_t runStartGm = bStartXUb[nbList[ni]], runLen = bLenXUb[nbList[ni]], nj = ni + 1U;
                    while (nj < nNb && bStartXUb[nbList[nj]] == runStartGm + runLen) { runLen += bLenXUb[nbList[nj]]; nj++; }
                    if (!usePack32 && (ubPos & 1U) != 0U) { gapIdx[nGaps++] = ubPos; ubPos++; }
                    copy_gm_to_ubuf_align_b8(xPackRaw + ubPos * ptU32, xPackedGm + static_cast<uint64_t>(runStartGm) * ptU32, 0, 1, runLen * ptBytes, 0, 0, 0, 0);
                    ubPos += runLen; curX += runLen; ni = nj;
                }
                if (nGaps == 0U) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

                const uint32_t firstYBCnt = MinU32(64U, sub1 - sub0);
                copy_gm_to_ubuf_align_b8(yPackRaw, yPackedGm + static_cast<uint64_t>(bYStart + sub0) * ptU32, 0, 1, firstYBCnt * ptBytes, 0, 0, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

                if (nGaps > 0U) {
                    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                    uint32_t tailPos = ubPos;
                    for (int32_t gi = static_cast<int32_t>(nGaps) - 1; gi >= 0; --gi) {
                        --tailPos; const uint32_t dstIdx = gapIdx[gi];
                        if (tailPos != dstIdx) { for (uint32_t t = 0U; t < 4U; ++t) xPackRaw[dstIdx * 4U + t] = xPackRaw[tailPos * 4U + t]; }
                    }
                    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                } else {
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                }

                const uint8_t repX = static_cast<uint8_t>((curX + 63U) >> 6);
                set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                __ubuf__ uint32_t *srcPtOff = gatherPtOff;
                if (nNb > 1U) {
                    vgather(xJ, gatherPtOff, xPackBaseU + 12U, 8, repX); pipe_barrier(PIPE_V);
                    vconv_s322f32(keyF32, reinterpret_cast<__ubuf__ int32_t *>(xJ), repX, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                    vmuls(keyF32, keyF32, -1.0f, repX, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                    HardwareSortPerm(curX, keyF32, gatherPtOff, extractOff, propA, propB, permPtOff);
                    srcPtOff = permPtOff;
                }
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(sx0), srcPtOff, xPackBaseU + 0U,  8, repX);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(sx1), srcPtOff, xPackBaseU + 4U,  8, repX);
                if (D == 3U) vgather(reinterpret_cast<__ubuf__ uint32_t *>(sx2), srcPtOff, xPackBaseU + 8U, 8, repX);
                vgather(sxJ, srcPtOff, xPackBaseU + 12U, 8, repX); pipe_barrier(PIPE_V);
                if (ignoreSame) vconv_s322f32(sxJF32, reinterpret_cast<__ubuf__ int32_t *>(sxJ), repX, 1, 1, 8, 8);
                vadds(reinterpret_cast<__ubuf__ int32_t *>(sxJ), reinterpret_cast<__ubuf__ int32_t *>(sxJ), 1, repX, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);

                const uint32_t repXU      = static_cast<uint32_t>(repX);
                const uint32_t dynStride  = repXU * 64U;
                const uint16_t dynStrBlks = static_cast<uint16_t>(repXU * 8U);
                const uint32_t evalWay    = MinU32(qBlk, 192U / repXU);
                const uint32_t mStrideB   = ((repXU * 8U) + 31U) & ~31U;

                for (uint32_t yBatch = sub0; yBatch < sub1; yBatch += 64U) {
                    const uint32_t yBCnt = MinU32(64U, sub1 - yBatch);
                    if (yBatch > sub0) {
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                        copy_gm_to_ubuf_align_b8(yPackRaw, yPackedGm + static_cast<uint64_t>(bYStart + yBatch) * ptU32, 0, 1, yBCnt * ptBytes, 0, 0, 0, 0);
                        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                    }
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(ny0Ub), gatherPtOff, yPackBaseU + 0U,  8, 1);
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(ny1Ub), gatherPtOff, yPackBaseU + 4U,  8, 1);
                    if (D == 3U) vgather(reinterpret_cast<__ubuf__ uint32_t *>(ny2Ub), gatherPtOff, yPackBaseU + 8U, 8, 1);
                    vgather(origQUb, gatherPtOff, yPackBaseU + 12U, 8, 1);
                    pipe_barrier(PIPE_V);
                    vmuls(ny0Ub, ny0Ub, -1.0f, 1, 1, 1, 8, 8);
                    vmuls(ny1Ub, ny1Ub, -1.0f, 1, 1, 1, 8, 8);
                    if (D == 3U) vmuls(ny2Ub, ny2Ub, -1.0f, 1, 1, 1, 8, 8);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID6); wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
                    for (uint32_t qi = 0U; qi < yBCnt; ++qi) {
                        ny0S[qi] = ny0Ub[qi];
                        ny1S[qi] = ny1Ub[qi];
                        if (D == 3U) ny2S[qi] = ny2Ub[qi];
                        batchQOrigS[qi] = origQUb[qi];
                    }

                    for (uint32_t bOff = 0U; bOff < yBCnt; bOff += qBlk) {
                        const uint32_t gCnt  = MinU32(qBlk, yBCnt - bOff);
                        const uint8_t  repB1 = static_cast<uint8_t>((gCnt + 7U) >> 3);

                        for (uint32_t wi = 0U; wi < gCnt; wi += evalWay) {
                            const uint32_t wCnt = MinU32(evalWay, gCnt - wi);
                            const uint8_t  totR = static_cast<uint8_t>(wCnt * repXU);
                            set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                            for (uint32_t g = 0U; g < wCnt; ++g) { float s0 = ny0S[bOff + wi + g]; vadds(tmpW + g * dynStride, sx0, s0, repX, 1, 1, 8, 8); }
                            pipe_barrier(PIPE_V);
                            vmul(d2W, tmpW, tmpW, totR, 1, 1, 1, 8, 8, 8);
                            pipe_barrier(PIPE_V);
                            for (uint32_t g = 0U; g < wCnt; ++g) { float s1 = ny1S[bOff + wi + g]; vadds(tmpW + g * dynStride, sx1, s1, repX, 1, 1, 8, 8); }
                            pipe_barrier(PIPE_V);
                            vmla(d2W, tmpW, tmpW, totR, 1, 1, 1, 8, 8, 8);
                            if (D == 3U) {
                                pipe_barrier(PIPE_V);
                                for (uint32_t g = 0U; g < wCnt; ++g) { float s2 = ny2S[bOff + wi + g]; vadds(tmpW + g * dynStride, sx2, s2, repX, 1, 1, 8, 8); }
                                pipe_barrier(PIPE_V);
                                vmla(d2W, tmpW, tmpW, totR, 1, 1, 1, 8, 8, 8);
                            }
                            pipe_barrier(PIPE_V);
                            for (uint32_t g = 0U; g < wCnt; ++g) {
                                vcmpvs_le(maskT + g * mStrideB, d2W + g * dynStride, r2Val, repX, 1, 1, 1, 8);
                                if (ignoreSame) {
                                    float qf = static_cast<float>(static_cast<int32_t>(batchQOrigS[bOff + wi + g]));
                                    vcmpvs_ne(maskNe + g * mStrideB, sxJF32, qf, repX, 1, 1, 1, 8);
                                }
                            }
                            vector_dup(reinterpret_cast<__ubuf__ int32_t *>(hitSW), 0, static_cast<uint8_t>(wCnt), 1, 1, static_cast<uint8_t>(dynStrBlks), static_cast<uint8_t>(dynStrBlks));
                            pipe_barrier(PIPE_V);
                            if (ignoreSame) {
                                const uint8_t repMaskAnd = static_cast<uint8_t>((wCnt * mStrideB + 255U) >> 8);
                                vand(reinterpret_cast<__ubuf__ int16_t *>(maskT), reinterpret_cast<__ubuf__ int16_t *>(maskT), reinterpret_cast<__ubuf__ int16_t *>(maskNe), repMaskAnd, 1, 1, 1, 8, 8, 8);
                                pipe_barrier(PIPE_V);
                            }

                            set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(curX));
                            for (uint32_t g = 0U; g < wCnt; ++g) {
                                vreducev2(hitSW + g * dynStride, sxJ, reinterpret_cast<__ubuf__ uint32_t *>(maskT + g * mStrideB), 1, 1, 0, 8, 0);
                            }
                            pipe_barrier(PIPE_V);
                            set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                            copy_ubuf_to_ubuf(resLoc + wi * padK8, reinterpret_cast<__ubuf__ int32_t *>(hitSW), 0, static_cast<uint16_t>(wCnt), padK8Blks, static_cast<uint16_t>(dynStrBlks - padK8Blks), 0);
                            pipe_barrier(PIPE_V);
                        }

                        const uint32_t totU32 = gCnt * padK8;
                        const uint8_t  repTot = static_cast<uint8_t>((totU32 + 63U) >> 6);
                        const uint8_t  repS64 = static_cast<uint8_t>((totU32 + 31U) >> 5);
                        vadds(resLoc, resLoc, static_cast<int32_t>(-1), repTot, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                        vmins(hiSign, resLoc, static_cast<int32_t>(0), repTot, 1, 1, 8, 8);
                        if (padK8 == 8U) {
                            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(resRow0), origQUb + bOff, 1, 8, repB1);
                        } else if (padK8 == 16U) {
                            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(resRow0),      origQUb + bOff, 2, 16, repB1);
                            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(resRow0 + 8U), origQUb + bOff, 2, 16, repB1);
                        } else {
                            const uint64_t kMask = (padK8 == 64U) ? static_cast<uint64_t>(-1) : ((1ULL << padK8) - 1ULL);
                            set_vector_mask(0ULL, kMask);
                            for (uint32_t g = 0U; g < gCnt; ++g) vector_dup(resRow0 + g * padK8, static_cast<int32_t>(batchQOrigS[bOff + g]), 1, 1, 1, 8, 8);
                            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                        }
                        pipe_barrier(PIPE_V);
                        vor(reinterpret_cast<__ubuf__ int16_t *>(resRow0), reinterpret_cast<__ubuf__ int16_t *>(resRow0), reinterpret_cast<__ubuf__ int16_t *>(hiSign), repTot, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);

                        if (mte3Busy[curESlot]) {
                            if (curESlot == 0U) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); else wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                            mte3Busy[curESlot] = false;
                        }
                        set_vector_mask(0ULL, 0xFFFFFFFFULL);
                        vconv_s322s64(out64_0S[curESlot], resRow0, repS64, 1, 1, 8, 4);
                        vconv_s322s64(out64_1S[curESlot], resLoc,  repS64, 1, 1, 8, 4);
                        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                        if (curESlot == 0U) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); }
                        else                { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); }

                        __ubuf__ int64_t *o0 = out64_0S[curESlot], *o1 = out64_1S[curESlot];
                        for (uint32_t g = 0U; g < gCnt; ++g) {
                            const uint64_t slot = static_cast<uint64_t>(batchQOrigS[bOff + g]) * padK;
                            copy_ubuf_to_gm_align_b8(dstRow0 + slot, o0 + g * padK8, 0, 1, outBytes, 0, 0, 0, 0);
                            copy_ubuf_to_gm_align_b8(dstRow1 + slot, o1 + g * padK8, 0, 1, outBytes, 0, 0, 0, 0);
                        }
                        if (curESlot == 0U) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); else set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                        mte3Busy[curESlot] = true;
                        curESlot ^= 1U;
                    }
                }
            } else {
                uint32_t pos[9], segOff[9], segLen[9];
                for (uint32_t sOff = sub0; sOff < sub1; sOff += qBlk) {
                    const uint32_t qCnt = MinU32(qBlk, sub1 - sOff);
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                    copy_gm_to_ubuf_align_b8(yPackRaw, yPackedGm + static_cast<uint64_t>(bYStart + sOff) * ptU32, 0, 1, qCnt * ptBytes, 0, 0, 0, 0);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(ny0Ub), gatherPtOff, yPackBaseU + 0U,  8, 1);
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(ny1Ub), gatherPtOff, yPackBaseU + 4U,  8, 1);
                    if (D == 3U) vgather(reinterpret_cast<__ubuf__ uint32_t *>(ny2Ub), gatherPtOff, yPackBaseU + 8U, 8, 1);
                    vgather(origQUb, gatherPtOff, yPackBaseU + 12U, 8, 1);
                    pipe_barrier(PIPE_V);
                    vmuls(ny0Ub, ny0Ub, -1.0f, 1, 1, 1, 8, 8);
                    vmuls(ny1Ub, ny1Ub, -1.0f, 1, 1, 1, 8, 8);
                    if (D == 3U) vmuls(ny2Ub, ny2Ub, -1.0f, 1, 1, 1, 8, 8);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID6); wait_flag(PIPE_V, PIPE_S, EVENT_ID6);

                    for (uint32_t q = 0U; q < qCnt; ++q) {
                        batchQOrigS[q] = origQUb[q];
                        active[q] = static_cast<uint8_t>(q);
                        foundCnt[q] = 0U;
                    }
                    uint32_t activeCnt = qCnt;
                    for (uint32_t ni = 0U; ni < nNb; ++ni) pos[ni] = 0U;
                    bool firstWave = true;
                    const uint8_t gRepW = static_cast<uint8_t>(qCnt);
                    const uint8_t repB1W = static_cast<uint8_t>((qCnt + 7U) >> 3);

                    while (activeCnt > 0U) {
                        uint32_t remLists = 0U;
                        for (uint32_t ni = 0U; ni < nNb; ++ni) if (pos[ni] < bLenXUb[nbList[ni]]) remLists++;
                        if (remLists == 0U) break;
                        const uint32_t waveCap = firstWave ? 512U : xSortMax;
                        uint32_t perList = waveCap / remLists;
                        if (perList == 0U) perList = 1U; else if (perList >= 16U) perList &= ~15U;
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                        uint32_t ubPos = 0U, gapIdx[9], nGaps = 0U, curX = 0U;
                        for (uint32_t ni = 0U; ni < nNb; ++ni) {
                            const uint32_t nb = nbList[ni], rem = bLenXUb[nb] - pos[ni];
                            if (rem == 0U) { segOff[ni] = ubPos; segLen[ni] = 0U; continue; }
                            if (!usePack32 && (ubPos & 1U) != 0U) { gapIdx[nGaps++] = ubPos; ubPos++; }
                            const uint32_t take = MinU32(rem, perList);
                            copy_gm_to_ubuf_align_b8(xPackRaw + ubPos * ptU32, xPackedGm + static_cast<uint64_t>(bStartXUb[nb] + pos[ni]) * ptU32, 0, 1, take * ptBytes, 0, 0, 0, 0);
                            segOff[ni] = ubPos; segLen[ni] = take; ubPos += take; curX += take;
                        }
                        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                        uint32_t safeCutoff = 0xFFFFFFFFU;
                        for (uint32_t ni = 0U; ni < nNb; ++ni) {
                            if (segLen[ni] > 0U && pos[ni] + segLen[ni] < bLenXUb[nbList[ni]]) {
                                const uint32_t lastJ = xPackRaw[(segOff[ni] + segLen[ni] - 1U) * ptU32 + 3U];
                                if (lastJ < safeCutoff) safeCutoff = lastJ;
                            }
                        }
                        uint32_t safeCnt = 0U;
                        if (safeCutoff == 0xFFFFFFFFU) { for (uint32_t ni = 0U; ni < nNb; ++ni) pos[ni] += segLen[ni]; safeCnt = curX; }
                        else {
                            for (uint32_t ni = 0U; ni < nNb; ++ni) {
                                const uint32_t sl = segLen[ni]; if (sl == 0U) continue;
                                uint32_t lo = 0U, hi = sl, so = segOff[ni];
                                while (lo < hi) { const uint32_t mid = (lo + hi) >> 1; if (xPackRaw[(so + mid) * ptU32 + 3U] <= safeCutoff) lo = mid + 1U; else hi = mid; }
                                pos[ni] += lo; safeCnt += lo;
                            }
                        }
                        if (nGaps > 0U) {
                            uint32_t tailPos = ubPos;
                            for (int32_t gi = static_cast<int32_t>(nGaps) - 1; gi >= 0; --gi) {
                                --tailPos; const uint32_t dstIdx = gapIdx[gi];
                                if (tailPos != dstIdx) { for (uint32_t t = 0U; t < 4U; ++t) xPackRaw[dstIdx * 4U + t] = xPackRaw[tailPos * 4U + t]; }
                            }
                        }
                        set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                        const uint8_t repX = static_cast<uint8_t>((curX + 63U) >> 6);
                        const uint8_t repSafe = static_cast<uint8_t>((safeCnt + 63U) >> 6);
                        const uint32_t tailSafe = safeCnt & 63U;
                        const uint64_t lastMaskS = (tailSafe == 0U) ? ~0ULL : ((1ULL << tailSafe) - 1ULL);
                        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                        vgather(xJ, gatherPtOff, xPackBaseU + 12U, 8, repX); pipe_barrier(PIPE_V);
                        vconv_s322f32(keyF32, reinterpret_cast<__ubuf__ int32_t *>(xJ), repX, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                        vmuls(keyF32, keyF32, -1.0f, repX, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                        HardwareSortPerm(curX, keyF32, payloadOff, extractOff, propA, propB, permOff);
                        vmuls(reinterpret_cast<__ubuf__ int32_t *>(permPtOff), reinterpret_cast<__ubuf__ int32_t *>(permOff), static_cast<int32_t>(ptBytes >> 2), repSafe, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(sx0), permPtOff, xPackBaseU + 0U,  8, repSafe);
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(sx1), permPtOff, xPackBaseU + 4U,  8, repSafe);
                        if (D == 3U) vgather(reinterpret_cast<__ubuf__ uint32_t *>(sx2), permPtOff, xPackBaseU + 8U, 8, repSafe);
                        vgather(sxJ, permPtOff, xPackBaseU + 12U, 8, repSafe);
                        pipe_barrier(PIPE_V);

                        __ubuf__ uint32_t *t8A = reinterpret_cast<__ubuf__ uint32_t *>(tmpW0);
                        __ubuf__ uint32_t *t8B = t8A + 256U;
                        __ubuf__ uint32_t *t8C = t8B + 256U;
                        vbrcb(t8A, reinterpret_cast<__ubuf__ uint32_t *>(ny0Ub), 1, 8, repB1W);
                        vbrcb(t8B, reinterpret_cast<__ubuf__ uint32_t *>(ny1Ub), 1, 8, repB1W);
                        if (D == 3U) vbrcb(t8C, reinterpret_cast<__ubuf__ uint32_t *>(ny2Ub), 1, 8, repB1W);
                        pipe_barrier(PIPE_V);
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y0Broad), t8A, 1, 8, gRepW);
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y1Broad), t8B, 1, 8, gRepW);
                        if (D == 3U) vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y2Broad), t8C, 1, 8, gRepW);
                        pipe_barrier(PIPE_V);

                        for (uint32_t c = 0U; c < static_cast<uint32_t>(repSafe); ++c) {
                            vadd(tmpW0, sx0 + c * 64U, y0Broad, gRepW, 1, 1, 1, 8, 0, 8);
                            vadd(tmpW1, sx1 + c * 64U, y1Broad, gRepW, 1, 1, 1, 8, 0, 8);
                            pipe_barrier(PIPE_V);
                            vmul(d2W_fb, tmpW0, tmpW0, gRepW, 1, 1, 1, 8, 8, 8);
                            if (D == 3U) vadd(tmpW0, sx2 + c * 64U, y2Broad, gRepW, 1, 1, 1, 8, 0, 8);
                            pipe_barrier(PIPE_V);
                            vmla(d2W_fb, tmpW1, tmpW1, gRepW, 1, 1, 1, 8, 8, 8);
                            if (D == 3U) {
                                pipe_barrier(PIPE_V);
                                vmla(d2W_fb, tmpW0, tmpW0, gRepW, 1, 1, 1, 8, 8, 8);
                            }
                            pipe_barrier(PIPE_V);
                            vcmpvs_le(mHit + c * 256U, d2W_fb, r2Val, gRepW, 1, 1, 1, 8);
                            if (c + 1U < static_cast<uint32_t>(repSafe)) pipe_barrier(PIPE_V);
                        }
                        set_flag(PIPE_V, PIPE_S, EVENT_ID2); wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
                        const __ubuf__ uint64_t *mHitB = reinterpret_cast<const __ubuf__ uint64_t *>(mHit);
                        uint32_t newActive = 0U;
                        for (uint32_t ai = 0U; ai < activeCnt; ++ai) {
                            const uint32_t q = active[ai];
                            const int32_t qO = static_cast<int32_t>(batchQOrigS[q]);
                            __ubuf__ int32_t *dstJ = resLoc + q * padK8;
                            uint32_t f = foundCnt[q];
                            for (uint32_t c = 0U; c < static_cast<uint32_t>(repSafe) && f < maxNb; ++c) {
                                uint64_t m = mHitB[c * 32U + q];
                                if (c + 1U == static_cast<uint32_t>(repSafe)) m &= lastMaskS;
                                while (m != 0ULL && f < maxNb) {
                                    uint64_t bt = m & (0ULL - m); m ^= bt;
                                    const uint32_t idx = c * 64U + 63U - static_cast<uint32_t>(clz(bt));
                                    const int32_t jv = static_cast<int32_t>(sxJ[idx]);
                                    if (ignoreSame && jv == qO) continue;
                                    dstJ[f++] = jv;
                                }
                            }
                            foundCnt[q] = static_cast<uint8_t>(f);
                            if (f < maxNb) active[newActive++] = static_cast<uint8_t>(q);
                        }
                        activeCnt = newActive;
                        firstWave = false;
                    }
                    for (uint32_t q = 0U; q < qCnt; ++q) {
                        const uint32_t f = foundCnt[q];
                        const int32_t qO = static_cast<int32_t>(batchQOrigS[q]);
                        __ubuf__ int32_t *dstJ = resLoc + q * padK8;
                        __ubuf__ int32_t *dstQ = resRow0 + q * padK8;
                        for (uint32_t k = 0U; k < f; ++k) dstQ[k] = qO;
                        for (uint32_t k = f; k < maxNb; ++k) { dstJ[k] = -1; dstQ[k] = -1; }
                    }
                    const uint8_t repS64 = static_cast<uint8_t>((qCnt * padK8 + 31U) >> 5);
                    set_flag(PIPE_S, PIPE_V, EVENT_ID4); wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
                    if (mte3Busy[curESlot]) {
                        if (curESlot == 0U) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); else wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                        mte3Busy[curESlot] = false;
                    }
                    set_mask_norm(); set_vector_mask(0ULL, 0xFFFFFFFFULL);
                    vconv_s322s64(out64_0S[curESlot], resRow0, repS64, 1, 1, 8, 4);
                    vconv_s322s64(out64_1S[curESlot], resLoc,  repS64, 1, 1, 8, 4);
                    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    if (curESlot == 0U) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); }
                    else                { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); }
                    __ubuf__ int64_t *o0 = out64_0S[curESlot], *o1 = out64_1S[curESlot];
                    for (uint32_t q = 0U; q < qCnt; ++q) {
                        const uint64_t slot = static_cast<uint64_t>(batchQOrigS[q]) * padK;
                        copy_ubuf_to_gm_align_b8(dstRow0 + slot, o0 + q * padK8, 0, 1, outBytes, 0, 0, 0, 0);
                        copy_ubuf_to_gm_align_b8(dstRow1 + slot, o1 + q * padK8, 0, 1, outBytes, 0, 0, 0, 0);
                    }
                    if (curESlot == 0U) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); else set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                    mte3Busy[curESlot] = true;
                    curESlot ^= 1U;
                }
            }
            qPrefix = bEndQ;
        }

        if (mte3Busy[0]) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); mte3Busy[0] = false; }
        if (mte3Busy[1]) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); mte3Busy[1] = false; }
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        if (b + 1U < B || needPadOut) AscendC::SyncAll<true>();
    }

    if (needPadOut) {
        const uint32_t numU = (M + qUnit - 1U) / qUnit;
        const uint32_t bU = numU / numCores, rU = numU - bU * numCores;
        const uint32_t u0 = bid * bU + (bid < rU ? bid : rU), u1 = u0 + bU + (bid < rU ? 1U : 0U);
        const uint32_t yS = MinU32(M, u0 * qUnit), yE = MinU32(M, u1 * qUnit);
        __ubuf__ int64_t *in0 = reinterpret_cast<__ubuf__ int64_t *>(ub + 0U), *in1 = reinterpret_cast<__ubuf__ int64_t *>(ub + 16384U);
        __ubuf__ int64_t *pk0 = reinterpret_cast<__ubuf__ int64_t *>(ub + 32768U), *pk1 = reinterpret_cast<__ubuf__ int64_t *>(ub + 49152U);
        const uint32_t maxQB = 2048U / padK;
        for (uint32_t q = yS; q < yE; q += maxQB) {
            const uint32_t qc = MinU32(maxQB, yE - q);
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf_align_b8(in0, dstRow0 + static_cast<uint64_t>(q) * padK, 0, 1, qc * padK * 8U, 0, 0, 0, 0);
            copy_gm_to_ubuf_align_b8(in1, dstRow1 + static_cast<uint64_t>(q) * padK, 0, 1, qc * padK * 8U, 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            for (uint32_t i = 0U; i < qc; ++i) for (uint32_t k = 0U; k < maxNb; ++k) { pk0[i * maxNb + k] = in0[i * padK + k]; pk1[i * maxNb + k] = in1[i * padK + k]; }
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm_align_b8(outRow0 + static_cast<uint64_t>(q) * maxNb, pk0, 0, 1, qc * maxNb * 8U, 0, 0, 0, 0);
            copy_ubuf_to_gm_align_b8(outRow1 + static_cast<uint64_t>(q) * maxNb, pk1, 0, 1, qc * maxNb * 8U, 0, 0, 0, 0);
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        }
    }
}

template <typename DT_X>
__aicore__ inline void RunVecMode(
    const __gm__ DT_X *xGm, const __gm__ DT_X *yGm,
    const __gm__ int64_t *ptrX, const __gm__ int64_t *ptrY,
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1,
    uint32_t N, uint32_t M, uint32_t D, uint32_t B,
    uint32_t maxNb, uint32_t ignoreSame,
    uint32_t myY0, uint32_t myY1, uint32_t myCnt,
    float rVal, float r2Val)
{
    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    __ubuf__ int64_t *negBuf = reinterpret_cast<__ubuf__ int64_t *>(ub + 0U);
    __ubuf__ int64_t *outBuf0 = reinterpret_cast<__ubuf__ int64_t *>(ub + 2048U);
    __ubuf__ int64_t *outBuf1 = reinterpret_cast<__ubuf__ int64_t *>(ub + 2560U);
    __ubuf__ int64_t *ubPtrX = reinterpret_cast<__ubuf__ int64_t *>(ub + 3072U);
    __ubuf__ int64_t *ubPtrY = reinterpret_cast<__ubuf__ int64_t *>(ub + 7168U);
    __ubuf__ int64_t *ubScalarTmp = reinterpret_cast<__ubuf__ int64_t *>(ub + 11264U);
    __ubuf__ uint32_t *gatherOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 12288U);
    __ubuf__ uint8_t *xRaw0 = reinterpret_cast<__ubuf__ uint8_t *>(ub + 16384U);
    __ubuf__ uint8_t *xRaw1 = reinterpret_cast<__ubuf__ uint8_t *>(ub + 28672U);
    __ubuf__ float *xF32Buf = reinterpret_cast<__ubuf__ float *>(ub + 40960U);
    __ubuf__ float *x0 = reinterpret_cast<__ubuf__ float *>(ub + 53248U);
    __ubuf__ float *x1 = reinterpret_cast<__ubuf__ float *>(ub + 57344U);
    __ubuf__ float *x2 = reinterpret_cast<__ubuf__ float *>(ub + 61440U);
    __ubuf__ float *tmp0 = reinterpret_cast<__ubuf__ float *>(ub + 65536U);
    __ubuf__ float *tmp1 = reinterpret_cast<__ubuf__ float *>(ub + 69632U);
    __ubuf__ float *tmp2 = reinterpret_cast<__ubuf__ float *>(ub + 73728U);
    __ubuf__ float *tmp3 = reinterpret_cast<__ubuf__ float *>(ub + 77824U);
    __ubuf__ float *d2_0 = reinterpret_cast<__ubuf__ float *>(ub + 81920U);
    __ubuf__ float *d2_1 = reinterpret_cast<__ubuf__ float *>(ub + 86016U);
    __ubuf__ float *d2_2 = reinterpret_cast<__ubuf__ float *>(ub + 90112U);
    __ubuf__ float *d2_3 = reinterpret_cast<__ubuf__ float *>(ub + 94208U);
    __ubuf__ uint64_t *maskBuf = reinterpret_cast<__ubuf__ uint64_t *>(ub + 98304U);
    __ubuf__ uint8_t *yRaw = reinterpret_cast<__ubuf__ uint8_t *>(ub + 102400U);
    __ubuf__ float *yF32Buf = reinterpret_cast<__ubuf__ float *>(ub + 106496U);
    __ubuf__ int64_t *res0Ub = reinterpret_cast<__ubuf__ int64_t *>(ub + 114688U);
    __ubuf__ int64_t *res1Ub = reinterpret_cast<__ubuf__ int64_t *>(ub + 131072U);

    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vector_dup(reinterpret_cast<__ubuf__ int32_t *>(negBuf), static_cast<int32_t>(-1), static_cast<uint8_t>((NEG_BUF_LEN * 2U) >> 6), 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);

    if (rVal <= 0.0f || B == 0U || N == 0U) {
        FillNegOneRange(outRow0, outRow1, static_cast<uint64_t>(myY0) * maxNb, static_cast<uint64_t>(myCnt) * maxNb, negBuf);
        return;
    }

    const bool ptrCached = (B <= PTR_CACHE_MAX);
    if (ptrCached) {
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID3); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);
        copy_gm_to_ubuf_align_b8(ubPtrX, const_cast<__gm__ int64_t *>(ptrX), 0, 1, (B + 1U) * 8U, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b8(ubPtrY, const_cast<__gm__ int64_t *>(ptrY), 0, 1, (B + 1U) * 8U, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        ubPtrX[0] = 0; ubPtrX[B] = static_cast<int64_t>(N); ubPtrY[0] = 0; ubPtrY[B] = static_cast<int64_t>(M);
    }

    const bool fastD = (D == 2U || D == 3U);
    const bool vecGenD = (!fastD && D >= 1U && D <= 32U && maxNb <= 64U);
    const uint32_t xBlkGen = vecGenD ? MinU32(1024U, MaxU32(64U, (3072U / D) & ~63U)) : 0U;
    if (fastD) FastInitSeqVec(gatherOff, X_BLK >> 6, D * 4U, 0U);
    else if (vecGenD && D > 1U) FastInitSeqVec(gatherOff, xBlkGen >> 6, D * 4U, 0U);

    uint32_t bStart = 0U, bEnd = B;
    if (B > 1U) {
        uint32_t lo = 0U, hi = B;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            const int64_t py = ptrCached ? ubPtrY[mid + 1U] : ((mid + 1U == B) ? static_cast<int64_t>(M) : ReadGmI64Coherent(ptrY + mid + 1U, ubScalarTmp));
            if (py <= static_cast<int64_t>(myY0)) lo = mid + 1U; else hi = mid;
        }
        bStart = lo;
    }

    for (uint32_t b = bStart; b < bEnd; ++b) {
        int64_t ys64 = (b == 0U) ? 0 : (ptrCached ? ubPtrY[b] : ReadGmI64Coherent(ptrY + b, ubScalarTmp));
        int64_t ye64 = (b + 1U == B) ? static_cast<int64_t>(M) : (ptrCached ? ubPtrY[b + 1U] : ReadGmI64Coherent(ptrY + b + 1U, ubScalarTmp));
        if (ys64 < 0) ys64 = 0; if (ye64 > static_cast<int64_t>(M)) ye64 = static_cast<int64_t>(M);
        if (ys64 >= static_cast<int64_t>(myY1)) break;
        if (ys64 >= ye64) continue;
        const uint32_t qS = MaxU32(myY0, static_cast<uint32_t>(ys64)), qE = MinU32(myY1, static_cast<uint32_t>(ye64));
        if (qS >= qE) continue;

        int64_t xs64 = (b == 0U) ? 0 : (ptrCached ? ubPtrX[b] : ReadGmI64Coherent(ptrX + b, ubScalarTmp));
        int64_t xe64 = (b + 1U == B) ? static_cast<int64_t>(N) : (ptrCached ? ubPtrX[b + 1U] : ReadGmI64Coherent(ptrX + b + 1U, ubScalarTmp));
        if (xs64 < 0) xs64 = 0; if (xe64 > static_cast<int64_t>(N)) xe64 = static_cast<int64_t>(N);
        if (xs64 >= xe64) { FillNegOneRange(outRow0, outRow1, static_cast<uint64_t>(qS) * maxNb, static_cast<uint64_t>(qE - qS) * maxNb, negBuf); continue; }

        const uint32_t xs = static_cast<uint32_t>(xs64), xe = static_cast<uint32_t>(xe64);
        if (fastD && maxNb <= 64U) {
            uint32_t qCur = qS;
            while (qCur < qE) {
                const uint32_t qCnt = MinU32(Q_BLK, qE - qCur);
                set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
                copy_gm_to_ubuf_align_b8(yRaw, const_cast<__gm__ DT_X *>(yGm + static_cast<uint64_t>(qCur) * D), 0, 1, qCnt * D * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                __ubuf__ float *yF32Ptr = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(yRaw) : yF32Buf;
                if constexpr (sizeof(DT_X) == 2U) {
                    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    vconv_f162f32(yF32Buf, reinterpret_cast<__ubuf__ half *>(yRaw), static_cast<uint8_t>((qCnt * D + 63U) >> 6), 1, 1, 8, 4);
                }
                set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

                float ny0[Q_BLK], ny1[Q_BLK], ny2[Q_BLK];
                uint32_t found[Q_BLK], activeIdx[Q_BLK];
                for (uint32_t q = 0U; q < qCnt; ++q) {
                    ny0[q] = -yF32Ptr[q * D + 0U]; ny1[q] = -yF32Ptr[q * D + 1U]; ny2[q] = (D == 3U) ? -yF32Ptr[q * D + 2U] : 0.0f;
                    found[q] = 0U; activeIdx[q] = q;
                }
                set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                const uint8_t repFill = static_cast<uint8_t>((qCnt * maxNb * 2U + 63U) >> 6);
                vector_dup(reinterpret_cast<__ubuf__ int32_t *>(res0Ub), static_cast<int32_t>(-1), repFill, 1, 1, 8, 8);
                vector_dup(reinterpret_cast<__ubuf__ int32_t *>(res1Ub), static_cast<int32_t>(-1), repFill, 1, 1, 8, 8);
                set_flag(PIPE_V, PIPE_S, EVENT_ID1); wait_flag(PIPE_V, PIPE_S, EVENT_ID1);

                uint32_t activeCnt = qCnt, xPos = xs, bufIdx = 0U;
                {
                    const uint32_t firstCnt = MinU32(X_BLK, xe - xPos);
                    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
                    copy_gm_to_ubuf_align_b8(xRaw0, const_cast<__gm__ DT_X *>(xGm + static_cast<uint64_t>(xPos) * D), 0, 1, firstCnt * D * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                }
                while (xPos < xe && activeCnt > 0U) {
                    const uint32_t xCnt = MinU32(X_BLK, xe - xPos), nextPos = xPos + xCnt;
                    const bool hasNext = (nextPos < xe);
                    __ubuf__ uint8_t *curRaw = (bufIdx == 0U) ? xRaw0 : xRaw1, *nxtRaw = (bufIdx == 0U) ? xRaw1 : xRaw0;
                    if (hasNext) copy_gm_to_ubuf_align_b8(nxtRaw, const_cast<__gm__ DT_X *>(xGm + static_cast<uint64_t>(nextPos) * D), 0, 1, MinU32(X_BLK, xe - nextPos) * D * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    if (hasNext) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

                    const uint32_t repX = (xCnt + 63U) >> 6; const uint8_t repX8 = static_cast<uint8_t>(repX);
                    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    __ubuf__ float *xF32Ptr = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(curRaw) : xF32Buf;
                    if constexpr (sizeof(DT_X) == 2U) { vconv_f162f32(xF32Buf, reinterpret_cast<__ubuf__ half *>(curRaw), static_cast<uint8_t>((xCnt * D + 63U) >> 6), 1, 1, 8, 4); pipe_barrier(PIPE_V); }
                    const uint32_t xF32BaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(xF32Ptr));
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(x0), gatherOff, xF32BaseU + 0U, 8, repX8);
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(x1), gatherOff, xF32BaseU + 4U, 8, repX8);
                    if (D == 3U) vgather(reinterpret_cast<__ubuf__ uint32_t *>(x2), gatherOff, xF32BaseU + 8U, 8, repX8);
                    pipe_barrier(PIPE_V);

                    for (uint32_t ai = 0U; ai < activeCnt; ai += 4U) {
                        const uint32_t gCnt = MinU32(4U, activeCnt - ai);
                        __ubuf__ float *tP[4] = {tmp0, tmp1, tmp2, tmp3}, *dP[4] = {d2_0, d2_1, d2_2, d2_3};
                        for (uint32_t g = 0U; g < gCnt; ++g) vadds(tP[g], x0, ny0[activeIdx[ai + g]], repX8, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        for (uint32_t g = 0U; g < gCnt; ++g) vmul(dP[g], tP[g], tP[g], repX8, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                        for (uint32_t g = 0U; g < gCnt; ++g) vadds(tP[g], x1, ny1[activeIdx[ai + g]], repX8, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        for (uint32_t g = 0U; g < gCnt; ++g) vmla(dP[g], tP[g], tP[g], repX8, 1, 1, 1, 8, 8, 8);
                        if (D == 3U) {
                            pipe_barrier(PIPE_V);
                            for (uint32_t g = 0U; g < gCnt; ++g) vadds(tP[g], x2, ny2[activeIdx[ai + g]], repX8, 1, 1, 8, 8);
                            pipe_barrier(PIPE_V);
                            for (uint32_t g = 0U; g < gCnt; ++g) vmla(dP[g], tP[g], tP[g], repX8, 1, 1, 1, 8, 8, 8);
                        }
                        pipe_barrier(PIPE_V);
                        for (uint32_t g = 0U; g < gCnt; ++g) vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(maskBuf + (ai + g) * 16U), dP[g], r2Val, repX8, 1, 1, 1, 8);
                    }
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    uint32_t newActive = 0U;
                    const uint64_t tailKeep = ((xCnt & 63U) == 0U) ? ~0ULL : ((1ULL << (xCnt & 63U)) - 1ULL);
                    for (uint32_t ai = 0U; ai < activeCnt; ++ai) {
                        const uint32_t q = activeIdx[ai];
                        const __ubuf__ uint64_t *mRow = maskBuf + ai * 16U;
                        uint64_t anyMask = 0ULL;
                        for (uint32_t w = 0U; w + 1U < repX; ++w) anyMask |= mRow[w];
                        anyMask |= (mRow[repX - 1U] & tailKeep);
                        if (anyMask == 0ULL) { activeIdx[newActive++] = q; continue; }
                        const uint32_t qIdx = qCur + q, outOff = q * maxNb;
                        uint32_t f = found[q];
                        for (uint32_t w = 0U; w < repX; ++w) {
                            uint64_t m = mRow[w]; if (w + 1U == repX) m &= tailKeep;
                            const uint32_t wBase = w << 6;
                            while (m != 0ULL) {
                                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m)); m &= (m - 1ULL);
                                const uint32_t jIdx = xPos + wBase + bit;
                                if (ignoreSame && jIdx == qIdx) continue;
                                res0Ub[outOff + f] = static_cast<int64_t>(qIdx); res1Ub[outOff + f] = static_cast<int64_t>(jIdx);
                                if (++f == maxNb) break;
                            }
                            if (f == maxNb) break;
                        }
                        found[q] = f;
                        if (f < maxNb) activeIdx[newActive++] = q;
                    }
                    activeCnt = newActive;
                    if (hasNext) {
                        if (activeCnt == 0U) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                        else { set_flag(PIPE_S, PIPE_MTE2, EVENT_ID3); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID3); }
                    }
                    xPos = nextPos; bufIdx ^= 1U;
                }
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                const uint64_t gmStart = static_cast<uint64_t>(qCur) * maxNb;
                copy_ubuf_to_gm_align_b8(outRow0 + gmStart, res0Ub, 0, 1, qCnt * maxNb * 8U, 0, 0, 0, 0);
                copy_ubuf_to_gm_align_b8(outRow1 + gmStart, res1Ub, 0, 1, qCnt * maxNb * 8U, 0, 0, 0, 0);
                set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
                qCur += qCnt;
            }
        } else if (vecGenD) {
            const uint32_t qBlkGen = MinU32(32U, MaxU32(1U, 1024U / D));
            uint32_t qCur = qS;
            while (qCur < qE) {
                const uint32_t qCnt = MinU32(qBlkGen, qE - qCur);
                set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
                copy_gm_to_ubuf_align_b8(yRaw, const_cast<__gm__ DT_X *>(yGm + static_cast<uint64_t>(qCur) * D), 0, 1, qCnt * D * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                __ubuf__ float *yF32Ptr = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(yRaw) : yF32Buf;
                if constexpr (sizeof(DT_X) == 2U) {
                    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    vconv_f162f32(yF32Buf, reinterpret_cast<__ubuf__ half *>(yRaw), static_cast<uint8_t>((qCnt * D + 63U) >> 6), 1, 1, 8, 4);
                }
                set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

                uint32_t found[32], activeIdx[32];
                for (uint32_t q = 0U; q < qCnt; ++q) { found[q] = 0U; activeIdx[q] = q; }
                set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                const uint8_t repFill = static_cast<uint8_t>((qCnt * maxNb * 2U + 63U) >> 6);
                vector_dup(reinterpret_cast<__ubuf__ int32_t *>(res0Ub), static_cast<int32_t>(-1), repFill, 1, 1, 8, 8);
                vector_dup(reinterpret_cast<__ubuf__ int32_t *>(res1Ub), static_cast<int32_t>(-1), repFill, 1, 1, 8, 8);
                set_flag(PIPE_V, PIPE_S, EVENT_ID1); wait_flag(PIPE_V, PIPE_S, EVENT_ID1);

                uint32_t activeCnt = qCnt, xPos = xs, bufIdx = 0U;
                {
                    const uint32_t firstCnt = MinU32(xBlkGen, xe - xPos);
                    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
                    copy_gm_to_ubuf_align_b8(xRaw0, const_cast<__gm__ DT_X *>(xGm + static_cast<uint64_t>(xPos) * D), 0, 1, firstCnt * D * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                }
                while (xPos < xe && activeCnt > 0U) {
                    const uint32_t xCnt = MinU32(xBlkGen, xe - xPos), nextPos = xPos + xCnt;
                    const bool hasNext = (nextPos < xe);
                    __ubuf__ uint8_t *curRaw = (bufIdx == 0U) ? xRaw0 : xRaw1, *nxtRaw = (bufIdx == 0U) ? xRaw1 : xRaw0;
                    if (hasNext) copy_gm_to_ubuf_align_b8(nxtRaw, const_cast<__gm__ DT_X *>(xGm + static_cast<uint64_t>(nextPos) * D), 0, 1, MinU32(xBlkGen, xe - nextPos) * D * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    if (hasNext) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

                    const uint32_t repX = (xCnt + 63U) >> 6; const uint8_t repX8 = static_cast<uint8_t>(repX);
                    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    __ubuf__ float *xF32Ptr = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(curRaw) : xF32Buf;
                    if constexpr (sizeof(DT_X) == 2U) { vconv_f162f32(xF32Buf, reinterpret_cast<__ubuf__ half *>(curRaw), static_cast<uint8_t>((xCnt * D + 63U) >> 6), 1, 1, 8, 4); pipe_barrier(PIPE_V); }
                    const uint32_t xF32BaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(xF32Ptr));

                    for (uint32_t ai = 0U; ai < activeCnt; ai += 4U) {
                        const uint32_t gCnt = MinU32(4U, activeCnt - ai);
                        __ubuf__ float *tP[4] = {tmp0, tmp1, tmp2, tmp3}, *dP[4] = {d2_0, d2_1, d2_2, d2_3};
                        for (uint32_t d = 0U; d < D; ++d) {
                            __ubuf__ float *xDPtr = (D == 1U) ? xF32Ptr : x0;
                            if (D > 1U) {
                                vgather(reinterpret_cast<__ubuf__ uint32_t *>(x0), gatherOff, xF32BaseU + d * 4U, 8, repX8);
                                pipe_barrier(PIPE_V);
                            }
                            for (uint32_t g = 0U; g < gCnt; ++g) {
                                float nyd = -yF32Ptr[activeIdx[ai + g] * D + d];
                                vadds(tP[g], xDPtr, nyd, repX8, 1, 1, 8, 8);
                            }
                            pipe_barrier(PIPE_V);
                            if (d == 0U) {
                                for (uint32_t g = 0U; g < gCnt; ++g) vmul(dP[g], tP[g], tP[g], repX8, 1, 1, 1, 8, 8, 8);
                            } else {
                                for (uint32_t g = 0U; g < gCnt; ++g) vmla(dP[g], tP[g], tP[g], repX8, 1, 1, 1, 8, 8, 8);
                            }
                            pipe_barrier(PIPE_V);
                        }
                        for (uint32_t g = 0U; g < gCnt; ++g) vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(maskBuf + (ai + g) * 16U), dP[g], r2Val, repX8, 1, 1, 1, 8);
                    }
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    uint32_t newActive = 0U;
                    const uint64_t tailKeep = ((xCnt & 63U) == 0U) ? ~0ULL : ((1ULL << (xCnt & 63U)) - 1ULL);
                    for (uint32_t ai = 0U; ai < activeCnt; ++ai) {
                        const uint32_t q = activeIdx[ai];
                        const __ubuf__ uint64_t *mRow = maskBuf + ai * 16U;
                        uint64_t anyMask = 0ULL;
                        for (uint32_t w = 0U; w + 1U < repX; ++w) anyMask |= mRow[w];
                        anyMask |= (mRow[repX - 1U] & tailKeep);
                        if (anyMask == 0ULL) { activeIdx[newActive++] = q; continue; }
                        const uint32_t qIdx = qCur + q, outOff = q * maxNb;
                        uint32_t f = found[q];
                        for (uint32_t w = 0U; w < repX; ++w) {
                            uint64_t m = mRow[w]; if (w + 1U == repX) m &= tailKeep;
                            const uint32_t wBase = w << 6;
                            while (m != 0ULL) {
                                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m)); m &= (m - 1ULL);
                                const uint32_t jIdx = xPos + wBase + bit;
                                if (ignoreSame && jIdx == qIdx) continue;
                                res0Ub[outOff + f] = static_cast<int64_t>(qIdx); res1Ub[outOff + f] = static_cast<int64_t>(jIdx);
                                if (++f == maxNb) break;
                            }
                            if (f == maxNb) break;
                        }
                        found[q] = f;
                        if (f < maxNb) activeIdx[newActive++] = q;
                    }
                    activeCnt = newActive;
                    if (hasNext) {
                        if (activeCnt == 0U) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                        else { set_flag(PIPE_S, PIPE_MTE2, EVENT_ID3); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID3); }
                    }
                    xPos = nextPos; bufIdx ^= 1U;
                }
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                const uint64_t gmStart = static_cast<uint64_t>(qCur) * maxNb;
                copy_ubuf_to_gm_align_b8(outRow0 + gmStart, res0Ub, 0, 1, qCnt * maxNb * 8U, 0, 0, 0, 0);
                copy_ubuf_to_gm_align_b8(outRow1 + gmStart, res1Ub, 0, 1, qCnt * maxNb * 8U, 0, 0, 0, 0);
                set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
                qCur += qCnt;
            }
        } else {
            __ubuf__ uint8_t *xScalBuf = reinterpret_cast<__ubuf__ uint8_t *>(ub + 16384U);
            __ubuf__ uint8_t *yScalBuf = reinterpret_cast<__ubuf__ uint8_t *>(ub + 65536U);
            const uint32_t elemBytes = static_cast<uint32_t>(sizeof(DT_X));
            const uint32_t xTile = MinU32(256U, 49152U / MaxU32(1U, D * elemBytes));
            for (uint32_t qIdx = qS; qIdx < qE; ++qIdx) {
                set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
                copy_gm_to_ubuf_align_b8(yScalBuf, const_cast<__gm__ DT_X *>(yGm + static_cast<uint64_t>(qIdx) * D), 0, 1, D * elemBytes, 0, 0, 0, 0);
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                const uint64_t baseSlot = static_cast<uint64_t>(qIdx) * maxNb;
                uint32_t found = 0U, bufCnt = 0U, flushed = 0U;
                for (uint32_t xPos = xs; xPos < xe && found < maxNb; xPos += xTile) {
                    const uint32_t xCnt = MinU32(xTile, xe - xPos);
                    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
                    copy_gm_to_ubuf_align_b8(xScalBuf, const_cast<__gm__ DT_X *>(xGm + static_cast<uint64_t>(xPos) * D), 0, 1, xCnt * D * elemBytes, 0, 0, 0, 0);
                    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                    const __ubuf__ DT_X *xp = reinterpret_cast<const __ubuf__ DT_X *>(xScalBuf), *yp = reinterpret_cast<const __ubuf__ DT_X *>(yScalBuf);
                    for (uint32_t j = 0U; j < xCnt && found < maxNb; ++j) {
                        const uint32_t jIdx = xPos + j;
                        if (ignoreSame && jIdx == qIdx) continue;
                        float dist2 = 0.0f;
                        for (uint32_t d = 0U; d < D; ++d) { const float diff = static_cast<float>(xp[j * D + d]) - static_cast<float>(yp[d]); dist2 += diff * diff; }
                        if (dist2 <= r2Val) {
                            outBuf0[bufCnt] = static_cast<int64_t>(qIdx); outBuf1[bufCnt] = static_cast<int64_t>(jIdx);
                            bufCnt++; found++;
                            if (bufCnt == OUT_CAP) { FlushPairSlice(outRow0, outRow1, baseSlot + flushed, bufCnt, outBuf0, outBuf1); flushed += bufCnt; bufCnt = 0U; }
                        }
                    }
                }
                if (bufCnt > 0U) { FlushPairSlice(outRow0, outRow1, baseSlot + flushed, bufCnt, outBuf0, outBuf1); flushed += bufCnt; }
                if (flushed < maxNb) FillNegOneRange(outRow0, outRow1, baseSlot + flushed, static_cast<uint64_t>(maxNb - flushed), negBuf);
            }
        }
    }
}
template <typename DT_X>
__aicore__ inline void RunMortonStream3D(
    const __gm__ DT_X *xGm, const __gm__ DT_X *yGm,
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1,
    __gm__ uint8_t *wsGm,
    uint32_t N, uint32_t M,
    uint32_t maxNb, uint32_t ignoreSame,
    uint32_t bid, uint32_t numCores, uint32_t qUnit,
    float rVal, float r2Val)
{
    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    const uint64_t bboxBytes  = Align512U64(static_cast<uint64_t>(numCores) * 32ULL);
    const uint64_t h64Bytes   = Align512U64(static_cast<uint64_t>(numCores) * 64ULL * 2ULL);
    const uint64_t yPackBytes = Align512U64(static_cast<uint64_t>(M) * 32ULL);
    const uint64_t xSoaStride = Align512U64(static_cast<uint64_t>(N) * 4ULL);
    const uint64_t xSoaBytes  = xSoaStride * 3ULL;

    __gm__ float    *bboxGm    = reinterpret_cast<__gm__ float *>(wsGm);
    __gm__ int16_t  *allHistY  = reinterpret_cast<__gm__ int16_t *>(wsGm + bboxBytes);
    __gm__ uint32_t *yPackedGm = reinterpret_cast<__gm__ uint32_t *>(wsGm + bboxBytes + h64Bytes);
    __gm__ float    *xSoa0Gm   = reinterpret_cast<__gm__ float *>(wsGm + bboxBytes + h64Bytes + yPackBytes);
    __gm__ float    *xSoa1Gm   = reinterpret_cast<__gm__ float *>(wsGm + bboxBytes + h64Bytes + yPackBytes + xSoaStride);
    __gm__ float    *xSoa2Gm   = reinterpret_cast<__gm__ float *>(wsGm + bboxBytes + h64Bytes + yPackBytes + xSoaStride * 2ULL);

    const bool needPadOut = ((maxNb & 3U) != 0U);
    const uint32_t padK  = needPadOut ? ((maxNb + 3U) & ~3U) : maxNb;
    const uint32_t padK8 = (padK + 7U) & ~7U;
    const uint32_t qBlk  = MinU32(64U, 512U / padK8);
    __gm__ int64_t *dstRow0 = outRow0, *dstRow1 = outRow1;
    if (needPadOut) {
        const uint64_t scratchTot = bboxBytes + h64Bytes + yPackBytes + xSoaBytes;
        const uint64_t padBytes = Align512U64(static_cast<uint64_t>(M) * padK * 8ULL);
        dstRow0 = reinterpret_cast<__gm__ int64_t *>(wsGm + scratchTot);
        dstRow1 = reinterpret_cast<__gm__ int64_t *>(wsGm + scratchTot + padBytes);
    }

    const uint32_t yChunks16 = (M + 15U) >> 4;
    const uint32_t yBase16 = yChunks16 / numCores, yRem16 = yChunks16 - yBase16 * numCores;
    const uint32_t myY0 = MinU32(M, (bid * yBase16 + (bid < yRem16 ? bid : yRem16)) << 4);
    const uint32_t myY1 = MinU32(M, ((bid + 1U) * yBase16 + (bid + 1U < yRem16 ? (bid + 1U) : yRem16)) << 4);
    const uint32_t myYCnt = (myY1 > myY0) ? (myY1 - myY0) : 0U;

    __ubuf__ float    *c0          = reinterpret_cast<__ubuf__ float *>(ub + 0U);        // 4KB
    __ubuf__ float    *c1          = reinterpret_cast<__ubuf__ float *>(ub + 4096U);     // 4KB
    __ubuf__ float    *c2          = reinterpret_cast<__ubuf__ float *>(ub + 8192U);     // 4KB
    __ubuf__ uint32_t *origVec     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 12288U); // 4KB
    __ubuf__ uint32_t *gatherYOff  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 16384U); // 4KB
    __ubuf__ uint8_t  *pRawY       = ub + 20480U;                                        // 12KB
    __ubuf__ float    *pF32Y       = reinterpret_cast<__ubuf__ float *>(ub + 32768U);    // 12KB
    __ubuf__ float    *rRed        = reinterpret_cast<__ubuf__ float *>(ub + 45056U);    // 2KB
    __ubuf__ float    *myBB        = reinterpret_cast<__ubuf__ float *>(ub + 47104U);    // 256B
    __ubuf__ float    *allBB       = reinterpret_cast<__ubuf__ float *>(ub + 47360U);    // 2KB
    __ubuf__ int32_t  *i0          = reinterpret_cast<__ubuf__ int32_t *>(ub + 49152U);  // 4KB
    __ubuf__ int32_t  *i1          = reinterpret_cast<__ubuf__ int32_t *>(ub + 53248U);  // 4KB
    __ubuf__ int32_t  *i2          = reinterpret_cast<__ubuf__ int32_t *>(ub + 57344U);  // 4KB
    __ubuf__ int32_t  *tBit0       = reinterpret_cast<__ubuf__ int32_t *>(ub + 61440U);  // 4KB
    __ubuf__ int32_t  *tBit1       = reinterpret_cast<__ubuf__ int32_t *>(ub + 65536U);  // 4KB
    __ubuf__ int32_t  *mVec1       = reinterpret_cast<__ubuf__ int32_t *>(ub + 69632U);  // 256B
    __ubuf__ int32_t  *mVec2       = reinterpret_cast<__ubuf__ int32_t *>(ub + 69888U);  // 256B
    __ubuf__ float    *keyF32      = reinterpret_cast<__ubuf__ float *>(ub + 70144U);    // 4KB
    __ubuf__ uint32_t *payloadOff  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 74240U); // 4KB
    __ubuf__ uint32_t *extractOff  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 78336U); // 4KB
    __ubuf__ float    *propA       = reinterpret_cast<__ubuf__ float *>(ub + 82432U);    // 8KB
    __ubuf__ float    *propB       = reinterpret_cast<__ubuf__ float *>(ub + 90624U);    // 8KB
    __ubuf__ uint32_t *permOff     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 98816U); // 4KB
    __ubuf__ uint32_t *soaBase     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 102912U);// 16KB
    __ubuf__ uint32_t *s0 = soaBase + 0U, *s1 = soaBase + 1024U, *s2 = soaBase + 2048U, *sJ = soaBase + 3072U;
    __ubuf__ int32_t  *sBkt        = reinterpret_cast<__ubuf__ int32_t *>(ub + 119296U); // 4KB
    __ubuf__ uint32_t *trans32Off  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 123392U);// 16KB
    __ubuf__ int16_t  *hist16Ub    = reinterpret_cast<__ubuf__ int16_t *>(ub + 139776U); // 256B
    __ubuf__ uint32_t *shRleOff    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 140032U);// 4KB
    __ubuf__ float    *sBktPad     = reinterpret_cast<__ubuf__ float *>(ub + 144128U);   // 256B
    __ubuf__ float    *sBktF       = reinterpret_cast<__ubuf__ float *>(ub + 144384U);   // 4KB
    __ubuf__ float    *sBktPrev    = reinterpret_cast<__ubuf__ float *>(ub + 148480U);   // 4KB
    __ubuf__ uint32_t *bndMask     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 152576U);// 256B
    __ubuf__ uint32_t *rleBkts     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 152832U);// 4KB
    __ubuf__ uint32_t *rleStarts   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 156928U);// 4KB + 256B
    __ubuf__ uint32_t *pack32Ub    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 163840U);// 32KB

    float mn0 = 1.0e30f, mn1 = 1.0e30f, mn2 = 1.0e30f;
    float mx0 = -1.0e30f, mx1 = -1.0e30f, mx2 = -1.0e30f;
    const uint8_t repY = static_cast<uint8_t>((myYCnt + 63U) >> 6);

    if (myYCnt > 0U) {
        copy_gm_to_ubuf_align_b8(pRawY, const_cast<__gm__ DT_X *>(yGm + static_cast<uint64_t>(myY0) * 3ULL),
                                 0, 1, myYCnt * 3U * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        FastInitSeqVec(origVec, repY, 1U, 0U);
        vmuls(reinterpret_cast<__ubuf__ int32_t *>(gatherYOff), reinterpret_cast<__ubuf__ int32_t *>(origVec), 12, repY, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        __ubuf__ float *fPtr = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(pRawY) : pF32Y;
        if constexpr (sizeof(DT_X) == 2U) {
            vconv_f162f32(pF32Y, reinterpret_cast<__ubuf__ half *>(pRawY), static_cast<uint8_t>((myYCnt * 3U + 63U) >> 6), 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
        }
        const uint32_t fBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(fPtr));
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(c0), gatherYOff, fBaseU + 0U, 8, repY);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(c1), gatherYOff, fBaseU + 4U, 8, repY);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(c2), gatherYOff, fBaseU + 8U, 8, repY);
        pipe_barrier(PIPE_V);

        const uint32_t yTail = myYCnt & 63U;
        if (yTail != 0U) {
            const uint32_t tBase = (static_cast<uint32_t>(repY) - 1U) * 64U;
            set_vector_mask(0ULL, ~((1ULL << yTail) - 1ULL));
            vector_dup(c0 + tBase, 1.0e30f, 1, 1, 1, 8, 8);
            vector_dup(c1 + tBase, 1.0e30f, 1, 1, 1, 8, 8);
            vector_dup(c2 + tBase, 1.0e30f, 1, 1, 1, 8, 8);
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            pipe_barrier(PIPE_V);
        }
        vcmin(rRed + 0U,   c0, repY, 1, 1, 8, ONLY_VALUE);
        vcmin(rRed + 64U,  c1, repY, 1, 1, 8, ONLY_VALUE);
        vcmin(rRed + 128U, c2, repY, 1, 1, 8, ONLY_VALUE);
        if (yTail != 0U) {
            pipe_barrier(PIPE_V);
            const uint32_t tBase = (static_cast<uint32_t>(repY) - 1U) * 64U;
            set_vector_mask(0ULL, ~((1ULL << yTail) - 1ULL));
            vector_dup(c0 + tBase, -1.0e30f, 1, 1, 1, 8, 8);
            vector_dup(c1 + tBase, -1.0e30f, 1, 1, 1, 8, 8);
            vector_dup(c2 + tBase, -1.0e30f, 1, 1, 1, 8, 8);
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            pipe_barrier(PIPE_V);
        }
        vcmax(rRed + 192U, c0, repY, 1, 1, 8, ONLY_VALUE);
        vcmax(rRed + 256U, c1, repY, 1, 1, 8, ONLY_VALUE);
        vcmax(rRed + 320U, c2, repY, 1, 1, 8, ONLY_VALUE);
        if (repY > 1U) {
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, (1ULL << repY) - 1ULL);
            vcmin(rRed + 0U,   rRed + 0U,   1, 1, 1, 8, ONLY_VALUE);
            vcmin(rRed + 64U,  rRed + 64U,  1, 1, 1, 8, ONLY_VALUE);
            vcmin(rRed + 128U, rRed + 128U, 1, 1, 1, 8, ONLY_VALUE);
            vcmax(rRed + 192U, rRed + 192U, 1, 1, 1, 8, ONLY_VALUE);
            vcmax(rRed + 256U, rRed + 256U, 1, 1, 1, 8, ONLY_VALUE);
            vcmax(rRed + 320U, rRed + 320U, 1, 1, 1, 8, ONLY_VALUE);
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        mn0 = rRed[0]; mn1 = rRed[64]; mn2 = rRed[128];
        mx0 = rRed[192]; mx1 = rRed[256]; mx2 = rRed[320];
    }

    myBB[0] = mn0; myBB[1] = mn1; myBB[2] = mn2;
    myBB[3] = mx0; myBB[4] = mx1; myBB[5] = mx2;
    myBB[6] = 0.0f; myBB[7] = 0.0f;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8(bboxGm + bid * 8U, myBB, 0, 1, 32U, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    AscendC::SyncAll<true>();

    copy_gm_to_ubuf_align_b8(allBB, bboxGm, 0, 1, numCores * 32U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    float gMin0 = 1.0e30f, gMin1 = 1.0e30f, gMin2 = 1.0e30f;
    float gMax0 = -1.0e30f, gMax1 = -1.0e30f, gMax2 = -1.0e30f;
    for (uint32_t c = 0U; c < numCores; ++c) {
        const uint32_t o = c * 8U;
        if (allBB[o + 0U] < gMin0) gMin0 = allBB[o + 0U];
        if (allBB[o + 1U] < gMin1) gMin1 = allBB[o + 1U];
        if (allBB[o + 2U] < gMin2) gMin2 = allBB[o + 2U];
        if (allBB[o + 3U] > gMax0) gMax0 = allBB[o + 3U];
        if (allBB[o + 4U] > gMax1) gMax1 = allBB[o + 4U];
        if (allBB[o + 5U] > gMax2) gMax2 = allBB[o + 5U];
    }
    const float sp0 = gMax0 - gMin0, sp1 = gMax1 - gMin1, sp2 = gMax2 - gMin2;
    uint32_t d0 = 4U, d1 = 4U, d2 = 4U;
    if (numCores == 40U) { d0 = 5U; d1 = 4U; d2 = 2U; }
    else if (numCores == 48U) { d0 = 4U; d1 = 4U; d2 = 3U; }
    else if (numCores == 32U) { d0 = 4U; d1 = 4U; d2 = 2U; }
    else if (numCores == 24U) { d0 = 4U; d1 = 3U; d2 = 2U; }
    else if (numCores == 20U) { d0 = 5U; d1 = 2U; d2 = 2U; }
    else if (numCores < 40U) {
        d0 = 1U; d1 = 1U; d2 = 1U;
        uint32_t best = 1U;
        for (uint32_t a = 1U; a <= 8U; ++a)
            for (uint32_t b = 1U; b <= a; ++b)
                for (uint32_t c = 1U; c <= b; ++c)
                    if (a * b * c <= numCores && a * b * c > best) { best = a * b * c; d0 = a; d1 = b; d2 = c; }
    }
    uint32_t nx = d0, ny = d1, nz = d2;
    if (sp0 >= sp1 && sp0 >= sp2) {
        nx = d0; if (sp1 >= sp2) { ny = d1; nz = d2; } else { ny = d2; nz = d1; }
    } else if (sp1 >= sp0 && sp1 >= sp2) {
        ny = d0; if (sp0 >= sp2) { nx = d1; nz = d2; } else { nx = d2; nz = d1; }
    } else {
        nz = d0; if (sp0 >= sp1) { nx = d1; ny = d2; } else { nx = d2; ny = d1; }
    }
    const uint32_t Tgrid = nx * ny * nz;
    float inv0 = (sp0 > 1.0e-6f) ? ((static_cast<float>(static_cast<int32_t>(nx)) - 0.001f) / sp0) : 0.0f;
    float inv1 = (sp1 > 1.0e-6f) ? ((static_cast<float>(static_cast<int32_t>(ny)) - 0.001f) / sp1) : 0.0f;
    float inv2 = (sp2 > 1.0e-6f) ? ((static_cast<float>(static_cast<int32_t>(nz)) - 0.001f) / sp2) : 0.0f;
    float maxI0 = static_cast<float>(static_cast<int32_t>(nx - 1U)), maxI1 = static_cast<float>(static_cast<int32_t>(ny - 1U)), maxI2 = static_cast<float>(static_cast<int32_t>(nz - 1U));
    const int32_t mulX = static_cast<int32_t>(ny * nz), mulY = static_cast<int32_t>(nz);

    uint32_t runPackYS[64];
    uint32_t nRunsY = 0U;
    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vector_dup(hist16Ub, static_cast<int16_t>(0), 1, 1, 1, 8, 8);

    if (myYCnt > 0U) {
        vadds(reinterpret_cast<__ubuf__ float *>(i0), c0, -gMin0, repY, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ float *>(i1), c1, -gMin1, repY, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ float *>(i2), c2, -gMin2, repY, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(reinterpret_cast<__ubuf__ float *>(i0), reinterpret_cast<__ubuf__ float *>(i0), inv0, repY, 1, 1, 8, 8);
        vmuls(reinterpret_cast<__ubuf__ float *>(i1), reinterpret_cast<__ubuf__ float *>(i1), inv1, repY, 1, 1, 8, 8);
        vmuls(reinterpret_cast<__ubuf__ float *>(i2), reinterpret_cast<__ubuf__ float *>(i2), inv2, repY, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmaxs(reinterpret_cast<__ubuf__ float *>(i0), reinterpret_cast<__ubuf__ float *>(i0), 0.0f, repY, 1, 1, 8, 8);
        vmaxs(reinterpret_cast<__ubuf__ float *>(i1), reinterpret_cast<__ubuf__ float *>(i1), 0.0f, repY, 1, 1, 8, 8);
        vmaxs(reinterpret_cast<__ubuf__ float *>(i2), reinterpret_cast<__ubuf__ float *>(i2), 0.0f, repY, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(reinterpret_cast<__ubuf__ float *>(i0), reinterpret_cast<__ubuf__ float *>(i0), maxI0, repY, 1, 1, 8, 8);
        vmins(reinterpret_cast<__ubuf__ float *>(i1), reinterpret_cast<__ubuf__ float *>(i1), maxI1, repY, 1, 1, 8, 8);
        vmins(reinterpret_cast<__ubuf__ float *>(i2), reinterpret_cast<__ubuf__ float *>(i2), maxI2, repY, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322s32f(i0, reinterpret_cast<__ubuf__ float *>(i0), repY, 1, 1, 8, 8);
        vconv_f322s32f(i1, reinterpret_cast<__ubuf__ float *>(i1), repY, 1, 1, 8, 8);
        vconv_f322s32f(i2, reinterpret_cast<__ubuf__ float *>(i2), repY, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        vmuls(i0, i0, mulX, repY, 1, 1, 8, 8);
        vmuls(i1, i1, mulY, repY, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(i0, i0, i1, repY, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vadd(i0, i0, i2, repY, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);

        vmuls(i1, i0, 1024, repY, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vadd(i1, i1, reinterpret_cast<__ubuf__ int32_t *>(origVec), repY, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vconv_s322f32(keyF32, i1, repY, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmuls(keyF32, keyF32, -1.0f, repY, 1, 1, 8, 8); pipe_barrier(PIPE_V);

        uint32_t padN = 1024U;
        if (myYCnt <= 64U) padN = 64U; else if (myYCnt <= 128U) padN = 128U; else if (myYCnt <= 256U) padN = 256U;
        else if (myYCnt <= 384U) padN = 384U; else if (myYCnt <= 512U) padN = 512U; else if (myYCnt <= 768U) padN = 768U;
        const uint8_t repPad = static_cast<uint8_t>(padN >> 6);
        FastInitSeqVec(payloadOff, repPad, 4U, 0U);
        vmuls(reinterpret_cast<__ubuf__ int32_t *>(extractOff), reinterpret_cast<__ubuf__ int32_t *>(payloadOff), 2, repPad, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(extractOff), reinterpret_cast<__ubuf__ int32_t *>(extractOff), 4, repPad, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        HardwareSortPerm(myYCnt, keyF32, payloadOff, extractOff, propA, propB, permOff);

        vgather(s0, permOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(c0)), 8, repY);
        vgather(s1, permOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(c1)), 8, repY);
        vgather(s2, permOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(c2)), 8, repY);
        vgather(sJ, permOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(origVec)), 8, repY);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(sBkt), permOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(i0)), 8, repY);
        pipe_barrier(PIPE_V);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(sJ), reinterpret_cast<__ubuf__ int32_t *>(sJ), static_cast<int32_t>(myY0), repY, 1, 1, 8, 8);
        vconv_s322f32(sBktF, sBkt, repY, 1, 1, 8, 8);
        vector_dup(sBktPad, -1.0f, 1, 1, 1, 8, 8);
        FastInitTranspose32Off512(trans32Off, 4096U);
        FastInitSeqVec(shRleOff, repY, 4U, 256U - 4U);
        pipe_barrier(PIPE_V);

        const uint32_t soaBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(soaBase));
        for (uint32_t chunk = 0U; chunk < myYCnt; chunk += 512U) {
            const uint32_t cN = MinU32(512U, myYCnt - chunk);
            const uint8_t cRep = static_cast<uint8_t>((cN + 63U) >> 6);
            vgather(pack32Ub + chunk * 8U, trans32Off, soaBaseU + chunk * 4U, 8, static_cast<uint8_t>(cRep * 8U));
        }

        vgather(reinterpret_cast<__ubuf__ uint32_t *>(sBktPrev), shRleOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(sBktPad)), 8, repY); pipe_barrier(PIPE_V);
        vsub(sBktPrev, sBktF, sBktPrev, repY, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vcmpvs_ne(reinterpret_cast<__ubuf__ uint8_t *>(bndMask), sBktPrev, 0.0f, repY, 1, 1, 1, 8); pipe_barrier(PIPE_V);
        set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(myYCnt));
        vreducev2(rleBkts,   reinterpret_cast<__ubuf__ uint32_t *>(sBkt), bndMask, 1, 1, 0, 8, 0);
        vreducev2(rleStarts, origVec,                                      bndMask, 1, 1, 0, 8, 0);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        const uint32_t nR = static_cast<uint32_t>(get_rsvd_cnt());
        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

        if (nR > 0U) {
            rleStarts[nR] = myYCnt;
            uint32_t k0 = rleStarts[0];
            for (uint32_t r = 0U; r < nR; ++r) {
                const uint32_t b = rleBkts[r];
                const uint32_t k1 = rleStarts[r + 1U];
                const uint32_t rLen = k1 - k0;
                hist16Ub[b] = static_cast<int16_t>(rLen);
                runPackYS[nRunsY++] = (b << 21) | (k0 << 11) | (rLen - 1U);
                k0 = k1;
            }
        }
    } else {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    }

    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b8(allHistY + bid * 64U, hist16Ub, 0, 1, 64U * 2U, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
    AscendC::SyncAll<true>();

    __ubuf__ int16_t  *allH64Ub = reinterpret_cast<__ubuf__ int16_t *>(ub + 0U);
    __ubuf__ float    *pad64A   = reinterpret_cast<__ubuf__ float *>(ub + 8192U);
    __ubuf__ float    *tot64F   = reinterpret_cast<__ubuf__ float *>(ub + 8448U);
    __ubuf__ float    *pad64B   = reinterpret_cast<__ubuf__ float *>(ub + 8704U);
    __ubuf__ float    *tmp64F   = reinterpret_cast<__ubuf__ float *>(ub + 8960U);
    __ubuf__ float    *pre64F   = reinterpret_cast<__ubuf__ float *>(ub + 9216U);
    __ubuf__ float    *len64F   = reinterpret_cast<__ubuf__ float *>(ub + 9472U);
    __ubuf__ int16_t  *h16A     = reinterpret_cast<__ubuf__ int16_t *>(ub + 9728U);
    __ubuf__ int16_t  *h16B     = reinterpret_cast<__ubuf__ int16_t *>(ub + 9984U);
    __ubuf__ uint32_t *sh64_1   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 10240U);
    __ubuf__ uint32_t *sh64_2   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 10496U);
    __ubuf__ uint32_t *sh64_4   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 10752U);
    __ubuf__ uint32_t *myDstY64   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 11008U);
    __ubuf__ uint32_t *bStart64Ub = reinterpret_cast<__ubuf__ uint32_t *>(ub + 11264U);

    copy_gm_to_ubuf_align_b8(allH64Ub, allHistY, 0, 1, numCores * 64U * 2U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    FastInitSeqVec(sh64_1, 1U, 4U, 256U - 4U);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(sh64_2), reinterpret_cast<__ubuf__ int32_t *>(sh64_1), -4,  1, 1, 1, 8, 8);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(sh64_4), reinterpret_cast<__ubuf__ int32_t *>(sh64_1), -12, 1, 1, 1, 8, 8);
    vector_dup(pad64A, 0.0f, 1, 1, 1, 8, 8);
    vector_dup(pad64B, 0.0f, 1, 1, 1, 8, 8);
    vector_dup(tot64F, 0.0f, 1, 1, 1, 8, 8);
    vector_dup(pre64F, 0.0f, 1, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    #define SUM64_OPT(cS_, cE_, dstF_) do { \
        uint32_t _c = (cS_); \
        while (_c < (cE_)) { \
            const uint32_t _se = MinU32((cE_), _c + 16U); \
            set_vector_mask(0ULL, ~0ULL); \
            if (_se - _c == 1U) { \
                set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1)); \
                vconv_s162f32(tmp64F, allH64Ub + _c * 64U, 1, 1, 1, 8, 4); pipe_barrier(PIPE_V); \
                vadd((dstF_), (dstF_), tmp64F, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
                _c = _se; \
            } else { \
                vadd(h16A, allH64Ub + _c * 64U, allH64Ub + (_c + 1U) * 64U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
                _c += 2U; \
                while (_c + 2U <= _se) { \
                    vadd(h16B, allH64Ub + _c * 64U, allH64Ub + (_c + 1U) * 64U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
                    vadd(h16A, h16A, h16B, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
                    _c += 2U; \
                } \
                if (_c < _se) { \
                    vadd(h16A, h16A, allH64Ub + _c * 64U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); ++_c; \
                } \
                set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1)); \
                vconv_s162f32(tmp64F, h16A, 1, 1, 1, 8, 4); pipe_barrier(PIPE_V); \
                vadd((dstF_), (dstF_), tmp64F, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); \
            } \
        } \
    } while (0)

    SUM64_OPT(0U, bid, pre64F);
    if (bid > 0U) { vadds(tot64F, pre64F, 0.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    SUM64_OPT(bid, numCores, tot64F);
    #undef SUM64_OPT

    vadds(len64F, tot64F, 0.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    const uint32_t tot64M64 = static_cast<uint32_t>(reinterpret_cast<uint64_t>(tot64F - 64U));
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(tmp64F), sh64_1, tot64M64, 8, 1); pipe_barrier(PIPE_V);
    vadd(tot64F, tot64F, tmp64F, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(tmp64F), sh64_2, tot64M64, 8, 1); pipe_barrier(PIPE_V);
    vadd(tot64F, tot64F, tmp64F, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(tmp64F), sh64_4, tot64M64, 8, 1); pipe_barrier(PIPE_V);
    vadd(tot64F, tot64F, tmp64F, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vadd(tmp64F, tot64F, tot64F - 8U,  1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vadd(tot64F, tmp64F, tmp64F - 16U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vadd(tmp64F, tot64F, tot64F - 32U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vsub(len64F, tmp64F, len64F, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vadd(pre64F, len64F, pre64F, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t *>(myDstY64), pre64F, 1, 1, 1, 8, 8);
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t *>(bStart64Ub), len64F, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    uint32_t bStartS[65];
    for (uint32_t b = 0U; b < Tgrid; ++b) bStartS[b] = bStart64Ub[b];
    bStartS[Tgrid] = M;

    if (nRunsY > 0U) {
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        uint32_t r = 0U;
        for (; r + 4U <= nRunsY; r += 4U) {
            const uint32_t p0 = runPackYS[r + 0U], p1 = runPackYS[r + 1U], p2 = runPackYS[r + 2U], p3 = runPackYS[r + 3U];
            const uint32_t d0 = myDstY64[p0 >> 21], d1 = myDstY64[p1 >> 21], d2 = myDstY64[p2 >> 21], d3 = myDstY64[p3 >> 21];
            copy_ubuf_to_gm_align_b8(yPackedGm + static_cast<uint64_t>(d0) * 8ULL, pack32Ub + ((p0 >> 11) & 0x3FFU) * 8U, 0, 1, ((p0 & 0x7FFU) + 1U) * 32U, 0, 0, 0, 0);
            copy_ubuf_to_gm_align_b8(yPackedGm + static_cast<uint64_t>(d1) * 8ULL, pack32Ub + ((p1 >> 11) & 0x3FFU) * 8U, 0, 1, ((p1 & 0x7FFU) + 1U) * 32U, 0, 0, 0, 0);
            copy_ubuf_to_gm_align_b8(yPackedGm + static_cast<uint64_t>(d2) * 8ULL, pack32Ub + ((p2 >> 11) & 0x3FFU) * 8U, 0, 1, ((p2 & 0x7FFU) + 1U) * 32U, 0, 0, 0, 0);
            copy_ubuf_to_gm_align_b8(yPackedGm + static_cast<uint64_t>(d3) * 8ULL, pack32Ub + ((p3 >> 11) & 0x3FFU) * 8U, 0, 1, ((p3 & 0x7FFU) + 1U) * 32U, 0, 0, 0, 0);
        }
        for (; r < nRunsY; ++r) {
            const uint32_t pk = runPackYS[r];
            const uint32_t d0 = myDstY64[pk >> 21];
            copy_ubuf_to_gm_align_b8(yPackedGm + static_cast<uint64_t>(d0) * 8ULL, pack32Ub + ((pk >> 11) & 0x3FFU) * 8U, 0, 1, ((pk & 0x7FFU) + 1U) * 32U, 0, 0, 0, 0);
        }
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }

    {
        const uint32_t xC16 = (N + 15U) >> 4;
        const uint32_t xB16 = xC16 / numCores, xR16 = xC16 - xB16 * numCores;
        const uint32_t myX0 = MinU32(N, (bid * xB16 + (bid < xR16 ? bid : xR16)) << 4);
        const uint32_t myX1 = MinU32(N, ((bid + 1U) * xB16 + (bid + 1U < xR16 ? (bid + 1U) : xR16)) << 4);
        if (myX1 > myX0) {
            __ubuf__ uint32_t *gxOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 0U);      // 6KB (1536 u32)
            __ubuf__ uint8_t  *xRaw  = ub + 6144U;                                          // 18KB
            __ubuf__ float    *xF32  = reinterpret_cast<__ubuf__ float *>(ub + 24576U);     // 18KB
            __ubuf__ float    *xs0   = reinterpret_cast<__ubuf__ float *>(ub + 43008U);     // 6KB
            __ubuf__ float    *xs1   = reinterpret_cast<__ubuf__ float *>(ub + 49152U);     // 6KB
            __ubuf__ float    *xs2   = reinterpret_cast<__ubuf__ float *>(ub + 55296U);     // 6KB
            const uint32_t maxXC = MinU32(1536U, myX1 - myX0);
            FastInitSeqVec(gxOff, (maxXC + 63U) >> 6, 12U, 0U);
            for (uint32_t xp = myX0; xp < myX1; xp += 1536U) {
                const uint32_t xc = MinU32(1536U, myX1 - xp);
                const uint8_t repXc = static_cast<uint8_t>((xc + 63U) >> 6);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                copy_gm_to_ubuf_align_b8(xRaw, const_cast<__gm__ DT_X *>(xGm + static_cast<uint64_t>(xp) * 3ULL),
                                         0, 1, xc * 3U * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                __ubuf__ float *fPtr = (sizeof(DT_X) == 4U) ? reinterpret_cast<__ubuf__ float *>(xRaw) : xF32;
                if constexpr (sizeof(DT_X) == 2U) {
                    vconv_f162f32(xF32, reinterpret_cast<__ubuf__ half *>(xRaw), static_cast<uint8_t>((xc * 3U + 63U) >> 6), 1, 1, 8, 4);
                    pipe_barrier(PIPE_V);
                }
                const uint32_t fBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(fPtr));
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(xs0), gxOff, fBaseU + 0U, 8, repXc);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(xs1), gxOff, fBaseU + 4U, 8, repXc);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(xs2), gxOff, fBaseU + 8U, 8, repXc);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                copy_ubuf_to_gm_align_b8(xSoa0Gm + xp, xs0, 0, 1, xc * 4U, 0, 0, 0, 0);
                copy_ubuf_to_gm_align_b8(xSoa1Gm + xp, xs1, 0, 1, xc * 4U, 0, 0, 0, 0);
                copy_ubuf_to_gm_align_b8(xSoa2Gm + xp, xs2, 0, 1, xc * 4U, 0, 0, 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            }
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        }
    }
    AscendC::SyncAll<true>();

    const uint32_t qTaskCap = MinU32(640U, 5120U / padK8);
    bool allFitSingle = (Tgrid <= numCores);
    for (uint32_t b = 0U; b < Tgrid; ++b) {
        if (bStartS[b + 1U] - bStartS[b] > qTaskCap) { allFitSingle = false; break; }
    }
    uint32_t myTaskQ0[32], myTaskQLen[32];
    uint32_t myNTasks = 0U;
    if (allFitSingle) {
        if (bid < Tgrid) {
            const uint32_t len = bStartS[bid + 1U] - bStartS[bid];
            if (len > 0U) { myTaskQ0[0] = bStartS[bid]; myTaskQLen[0] = len; myNTasks = 1U; }
        }
    } else {
        uint32_t tQ0[128], tQLen[128];
        uint32_t nTasks = 0U;
        for (uint32_t b = 0U; b < Tgrid; ++b) {
            const uint32_t st = bStartS[b], len = bStartS[b + 1U] - st;
            if (len == 0U) continue;
            const uint32_t parts = (len + qTaskCap - 1U) / qTaskCap;
            const uint32_t baseP = len / parts, remP = len - baseP * parts;
            uint32_t cur = st;
            for (uint32_t p = 0U; p < parts; ++p) {
                const uint32_t take = baseP + (p < remP ? 1U : 0U);
                tQ0[nTasks] = cur; tQLen[nTasks] = take; nTasks++; cur += take;
            }
        }
        uint32_t cLoad[64];
        for (uint32_t c = 0U; c < numCores; ++c) cLoad[c] = 0U;
        uint8_t used[128];
        for (uint32_t ti = 0U; ti < nTasks; ++ti) used[ti] = 0U;
        for (uint32_t step = 0U; step < nTasks; ++step) {
            uint32_t bestT = 0U, bestL = 0U;
            for (uint32_t ti = 0U; ti < nTasks; ++ti) {
                if (!used[ti] && tQLen[ti] > bestL) { bestL = tQLen[ti]; bestT = ti; }
            }
            used[bestT] = 1U;
            uint32_t minC = 0U, minL = cLoad[0];
            for (uint32_t c = 1U; c < numCores; ++c) {
                if (cLoad[c] < minL) { minL = cLoad[c]; minC = c; }
            }
            cLoad[minC] += bestL;
            if (minC == bid && myNTasks < 32U) {
                myTaskQ0[myNTasks] = tQ0[bestT]; myTaskQLen[myNTasks] = bestL; myNTasks++;
            }
        }
    }

    if (myNTasks == 0U) {
        if (needPadOut) AscendC::SyncAll<true>();
        return;
    }

    __ubuf__ float    *sy0          = reinterpret_cast<__ubuf__ float *>(ub + 0U);         // 3KB (768 f32)
    __ubuf__ float    *sy1          = reinterpret_cast<__ubuf__ float *>(ub + 3072U);      // 3KB
    __ubuf__ float    *sy2          = reinterpret_cast<__ubuf__ float *>(ub + 6144U);      // 3KB
    __ubuf__ uint32_t *sOrigQ       = reinterpret_cast<__ubuf__ uint32_t *>(ub + 9216U);   // 3KB
    __ubuf__ uint32_t *seq4Off      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 12288U);  // 8KB (2048 u32: 0,4,8.. READ-ONLY!)
    __ubuf__ float    *candX0       = reinterpret_cast<__ubuf__ float *>(ub + 20480U);     // 8KB+256B (2048+64)
    __ubuf__ float    *candX1       = reinterpret_cast<__ubuf__ float *>(ub + 28928U);     // 8KB+256B
    __ubuf__ float    *candX2       = reinterpret_cast<__ubuf__ float *>(ub + 37376U);     // 8KB+256B
    __ubuf__ uint32_t *candJ        = reinterpret_cast<__ubuf__ uint32_t *>(ub + 45824U);  // 8KB+256B
    __ubuf__ int32_t  *resLoc       = reinterpret_cast<__ubuf__ int32_t *>(ub + 54272U);   // 2KB (512 i32)
    __ubuf__ int32_t  *hiSign       = reinterpret_cast<__ubuf__ int32_t *>(ub + 56320U);   // 2KB
    __ubuf__ int32_t  *resRow0      = reinterpret_cast<__ubuf__ int32_t *>(ub + 58368U);   // 2KB
    __ubuf__ int64_t  *out64_0S[2]  = { reinterpret_cast<__ubuf__ int64_t *>(ub + 60416U), reinterpret_cast<__ubuf__ int64_t *>(ub + 68608U) };
    __ubuf__ int64_t  *out64_1S[2]  = { reinterpret_cast<__ubuf__ int64_t *>(ub + 64512U), reinterpret_cast<__ubuf__ int64_t *>(ub + 72704U) };
    __ubuf__ uint32_t *grpQOrigS[2] = { reinterpret_cast<__ubuf__ uint32_t *>(ub + 76800U), reinterpret_cast<__ubuf__ uint32_t *>(ub + 77056U) };
    __ubuf__ int32_t  *resAllUb     = reinterpret_cast<__ubuf__ int32_t *>(ub + 77312U);   // 20KB (5120 i32)

    __ubuf__ uint32_t *myYPackRaw   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 97792U);  // 20KB (640*32B)
    __ubuf__ uint32_t *gPt32Off     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 118272U); // 3KB
    __ubuf__ float    *uY0          = reinterpret_cast<__ubuf__ float *>(ub + 121344U);    // 3KB
    __ubuf__ float    *uY1          = reinterpret_cast<__ubuf__ float *>(ub + 124416U);    // 3KB
    __ubuf__ float    *uY2          = reinterpret_cast<__ubuf__ float *>(ub + 127488U);    // 3KB
    __ubuf__ uint32_t *uQ           = reinterpret_cast<__ubuf__ uint32_t *>(ub + 130560U); // 3KB
    __ubuf__ int32_t  *subI0        = reinterpret_cast<__ubuf__ int32_t *>(ub + 133632U);  // 3KB
    __ubuf__ int32_t  *subI1        = reinterpret_cast<__ubuf__ int32_t *>(ub + 136704U);  // 3KB
    __ubuf__ int32_t  *subI2        = reinterpret_cast<__ubuf__ int32_t *>(ub + 139776U);  // 3KB
    __ubuf__ uint32_t *s2Orig       = reinterpret_cast<__ubuf__ uint32_t *>(ub + 142848U); // 3KB
    __ubuf__ uint32_t *s2Pay        = reinterpret_cast<__ubuf__ uint32_t *>(ub + 145920U); // 4KB
    __ubuf__ uint32_t *s2Ext        = reinterpret_cast<__ubuf__ uint32_t *>(ub + 150016U); // 4KB
    __ubuf__ float    *s2Key        = reinterpret_cast<__ubuf__ float *>(ub + 154112U);    // 4KB
    __ubuf__ float    *s2PropA      = reinterpret_cast<__ubuf__ float *>(ub + 158208U);    // 8KB
    __ubuf__ float    *s2PropB      = reinterpret_cast<__ubuf__ float *>(ub + 166400U);    // 8KB
    __ubuf__ uint32_t *s2Perm       = reinterpret_cast<__ubuf__ uint32_t *>(ub + 174592U); // 4KB
    __ubuf__ int32_t  *sSubId       = reinterpret_cast<__ubuf__ int32_t *>(ub + 178688U);  // 3KB
    __ubuf__ float    *s2Red        = reinterpret_cast<__ubuf__ float *>(ub + 181760U);    // 2KB
    __ubuf__ float    *s2BktPad     = reinterpret_cast<__ubuf__ float *>(ub + 97792U);     // 256B
    __ubuf__ float    *s2BktF       = reinterpret_cast<__ubuf__ float *>(ub + 98048U);     // 3KB
    __ubuf__ float    *s2BktPrev    = reinterpret_cast<__ubuf__ float *>(ub + 101120U);    // 3KB
    __ubuf__ uint32_t *s2ShRle      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 104192U); // 3KB
    __ubuf__ uint32_t *s2BndMask    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 107264U); // 256B
    __ubuf__ uint32_t *s2RleIds     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 107520U); // 3KB
    __ubuf__ uint32_t *s2RleStarts  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 110592U); // 3KB

    constexpr uint32_t X_CHUNK  = 2048U;
    constexpr uint32_t CAND_CAP = 2048U;
    __ubuf__ float    *x0Buf[2]     = { reinterpret_cast<__ubuf__ float *>(ub + 97792U),  reinterpret_cast<__ubuf__ float *>(ub + 122368U) };
    __ubuf__ float    *x1Buf[2]     = { reinterpret_cast<__ubuf__ float *>(ub + 105984U), reinterpret_cast<__ubuf__ float *>(ub + 130560U) };
    __ubuf__ float    *x2Buf[2]     = { reinterpret_cast<__ubuf__ float *>(ub + 114176U), reinterpret_cast<__ubuf__ float *>(ub + 138752U) };
    __ubuf__ uint32_t *survOff      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 146944U);      // 8KB
    __ubuf__ uint32_t *seq1Off      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 155136U);      // 8KB (0,1,2..2047)
    __ubuf__ uint8_t  *mAabb0       = ub + 163328U;                                             // 256B
    __ubuf__ uint8_t  *mAabb1       = ub + 163584U;                                             // 256B
    __ubuf__ uint8_t  *mAabb2       = ub + 163840U;                                             // 256B
    __ubuf__ uint8_t  *mAabb3       = ub + 164096U;                                             // 256B
    __ubuf__ uint8_t  *mAabb4       = ub + 164352U;                                             // 256B
    __ubuf__ uint8_t  *mAabb5       = ub + 164608U;                                             // 256B

    __ubuf__ float    *subX0        = reinterpret_cast<__ubuf__ float *>(ub + 97792U);          // 8KB
    __ubuf__ float    *subX1        = reinterpret_cast<__ubuf__ float *>(ub + 105984U);         // 8KB
    __ubuf__ float    *subX2        = reinterpret_cast<__ubuf__ float *>(ub + 114176U);         // 8KB
    __ubuf__ uint32_t *subJ         = reinterpret_cast<__ubuf__ uint32_t *>(ub + 122368U);      // 8KB
    __ubuf__ float    *subJF32      = reinterpret_cast<__ubuf__ float *>(ub + 130560U);         // 8KB
    __ubuf__ uint32_t *subOff       = reinterpret_cast<__ubuf__ uint32_t *>(ub + 138752U);      // 8KB
    __ubuf__ uint8_t  *mSub0        = ub + 146944U;                                             // 256B
    __ubuf__ uint8_t  *mSub1        = ub + 147200U;                                             // 256B
    __ubuf__ uint8_t  *mSub2        = ub + 147456U;                                             // 256B
    __ubuf__ uint8_t  *mSub3        = ub + 147712U;                                             // 256B
    __ubuf__ uint8_t  *mSub4        = ub + 147968U;                                             // 256B
    __ubuf__ uint8_t  *mSub5        = ub + 148224U;                                             // 256B
    __ubuf__ uint8_t  *maskT        = ub + 148480U;                                             // 2KB
    __ubuf__ uint8_t  *maskNe       = ub + 150528U;                                             // 2KB
    __ubuf__ float    *tmpW         = reinterpret_cast<__ubuf__ float *>(ub + 152576U);         // 22016B (86 reps)
    __ubuf__ float    *d2W          = reinterpret_cast<__ubuf__ float *>(ub + 174592U);         // 22016B (86 reps)
    __ubuf__ uint32_t *hitSW        = reinterpret_cast<__ubuf__ uint32_t *>(ub + 152576U);      // 22016B

    const uint32_t x0BaseU[2]  = { static_cast<uint32_t>(reinterpret_cast<uint64_t>(x0Buf[0])), static_cast<uint32_t>(reinterpret_cast<uint64_t>(x0Buf[1])) };
    const uint32_t x1BaseU[2]  = { static_cast<uint32_t>(reinterpret_cast<uint64_t>(x1Buf[0])), static_cast<uint32_t>(reinterpret_cast<uint64_t>(x1Buf[1])) };
    const uint32_t x2BaseU[2]  = { static_cast<uint32_t>(reinterpret_cast<uint64_t>(x2Buf[0])), static_cast<uint32_t>(reinterpret_cast<uint64_t>(x2Buf[1])) };
    const uint32_t candX0BaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(candX0));
    const uint32_t candX1BaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(candX1));
    const uint32_t candX2BaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(candX2));
    const uint32_t candJBaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(candJ));
    const uint32_t outBytes    = padK * 8U;
    const uint16_t padK8Blks   = static_cast<uint16_t>(padK8 >> 3);

    FastInitSeqVec(seq4Off, 32U, 4U, 0U);
    bool mte3Busy[2] = {false, false};
    uint32_t curESlot = 0U;
    uint8_t qFill[640];
    float rNy0[64], rNy1[64], rNy2[64];
    uint32_t rQOrig[64];
    uint16_t grpOff[64];
    uint8_t  grpCnt[64], grpDone[64];
    float gLo0[64], gHi0[64], gLo1[64], gHi1[64], gLo2[64], gHi2[64];

    for (uint32_t tIdx = 0U; tIdx < myNTasks; ++tIdx) {
        const uint32_t myQ0   = myTaskQ0[tIdx];
        const uint32_t myQCnt = myTaskQLen[tIdx];
        const uint8_t  repQ   = static_cast<uint8_t>((myQCnt + 63U) >> 6);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        copy_gm_to_ubuf_align_b8(myYPackRaw, yPackedGm + static_cast<uint64_t>(myQ0) * 8ULL, 0, 1, myQCnt * 32U, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        FastInitSeqVec(s2Orig, repQ, 1U, 0U);
        vmuls(reinterpret_cast<__ubuf__ int32_t *>(gPt32Off), reinterpret_cast<__ubuf__ int32_t *>(s2Orig), 32, repQ, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        const uint32_t myYPackU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(myYPackRaw));
        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(uY0), gPt32Off, myYPackU + 0U,  8, repQ);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(uY1), gPt32Off, myYPackU + 4U,  8, repQ);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(uY2), gPt32Off, myYPackU + 8U,  8, repQ);
        vgather(uQ,                                          gPt32Off, myYPackU + 12U, 8, repQ);
        pipe_barrier(PIPE_V);

        const uint32_t qTail = myQCnt & 63U;
        if (qTail != 0U) {
            const uint32_t tBase = (static_cast<uint32_t>(repQ) - 1U) * 64U;
            set_vector_mask(0ULL, ~((1ULL << qTail) - 1ULL));
            vector_dup(uY0 + tBase, 1.0e30f, 1, 1, 1, 8, 8);
            vector_dup(uY1 + tBase, 1.0e30f, 1, 1, 1, 8, 8);
            vector_dup(uY2 + tBase, 1.0e30f, 1, 1, 1, 8, 8);
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            pipe_barrier(PIPE_V);
        }
        vcmin(s2Red + 0U,   uY0, repQ, 1, 1, 8, ONLY_VALUE);
        vcmin(s2Red + 64U,  uY1, repQ, 1, 1, 8, ONLY_VALUE);
        vcmin(s2Red + 128U, uY2, repQ, 1, 1, 8, ONLY_VALUE);
        if (qTail != 0U) {
            pipe_barrier(PIPE_V);
            const uint32_t tBase = (static_cast<uint32_t>(repQ) - 1U) * 64U;
            set_vector_mask(0ULL, ~((1ULL << qTail) - 1ULL));
            vector_dup(uY0 + tBase, -1.0e30f, 1, 1, 1, 8, 8);
            vector_dup(uY1 + tBase, -1.0e30f, 1, 1, 1, 8, 8);
            vector_dup(uY2 + tBase, -1.0e30f, 1, 1, 1, 8, 8);
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            pipe_barrier(PIPE_V);
        }
        vcmax(s2Red + 192U, uY0, repQ, 1, 1, 8, ONLY_VALUE);
        vcmax(s2Red + 256U, uY1, repQ, 1, 1, 8, ONLY_VALUE);
        vcmax(s2Red + 320U, uY2, repQ, 1, 1, 8, ONLY_VALUE);
        if (repQ > 1U) {
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, (1ULL << repQ) - 1ULL);
            vcmin(s2Red + 0U,   s2Red + 0U,   1, 1, 1, 8, ONLY_VALUE);
            vcmin(s2Red + 64U,  s2Red + 64U,  1, 1, 1, 8, ONLY_VALUE);
            vcmin(s2Red + 128U, s2Red + 128U, 1, 1, 1, 8, ONLY_VALUE);
            vcmax(s2Red + 192U, s2Red + 192U, 1, 1, 1, 8, ONLY_VALUE);
            vcmax(s2Red + 256U, s2Red + 256U, 1, 1, 1, 8, ONLY_VALUE);
            vcmax(s2Red + 320U, s2Red + 320U, 1, 1, 1, 8, ONLY_VALUE);
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        const float oMin0 = s2Red[0],   oMin1 = s2Red[64],  oMin2 = s2Red[128];
        const float oMax0 = s2Red[192], oMax1 = s2Red[256], oMax2 = s2Red[320];
        const float rPad = rVal * 1.0002f + 1.0e-6f;
        float oLo0 = oMin0 - rPad, oHi0 = oMax0 + rPad;
        float oLo1 = oMin1 - rPad, oHi1 = oMax1 + rPad;
        float oLo2 = oMin2 - rPad, oHi2 = oMax2 + rPad;

        const float oSp0 = oMax0 - oMin0, oSp1 = oMax1 - oMin1, oSp2 = oMax2 - oMin2;
        const uint32_t longAx = (oSp0 >= oSp1 && oSp0 >= oSp2) ? 0U : ((oSp1 >= oSp2) ? 1U : 2U);
        const float sc0 = (longAx == 0U) ? 3.999f : 1.999f;
        const float sc1 = (longAx == 1U) ? 3.999f : 1.999f;
        const float sc2 = (longAx == 2U) ? 3.999f : 1.999f;
        float sInv0 = (oSp0 > 1.0e-6f) ? (sc0 / oSp0) : 0.0f;
        float sInv1 = (oSp1 > 1.0e-6f) ? (sc1 / oSp1) : 0.0f;
        float sInv2 = (oSp2 > 1.0e-6f) ? (sc2 / oSp2) : 0.0f;
        const int32_t mA0 = (longAx == 0U) ? 4 : 2;
        const int32_t mA1 = (longAx == 1U) ? 4 : ((longAx == 0U) ? 2 : 1);
        const int32_t mA2 = (longAx == 2U) ? 4 : 1;

        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vadds(reinterpret_cast<__ubuf__ float *>(subI0), uY0, -oMin0, repQ, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ float *>(subI1), uY1, -oMin1, repQ, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ float *>(subI2), uY2, -oMin2, repQ, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmuls(reinterpret_cast<__ubuf__ float *>(subI0), reinterpret_cast<__ubuf__ float *>(subI0), sInv0, repQ, 1, 1, 8, 8);
        vmuls(reinterpret_cast<__ubuf__ float *>(subI1), reinterpret_cast<__ubuf__ float *>(subI1), sInv1, repQ, 1, 1, 8, 8);
        vmuls(reinterpret_cast<__ubuf__ float *>(subI2), reinterpret_cast<__ubuf__ float *>(subI2), sInv2, repQ, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmaxs(reinterpret_cast<__ubuf__ float *>(subI0), reinterpret_cast<__ubuf__ float *>(subI0), 0.0f, repQ, 1, 1, 8, 8);
        vmaxs(reinterpret_cast<__ubuf__ float *>(subI1), reinterpret_cast<__ubuf__ float *>(subI1), 0.0f, repQ, 1, 1, 8, 8);
        vmaxs(reinterpret_cast<__ubuf__ float *>(subI2), reinterpret_cast<__ubuf__ float *>(subI2), 0.0f, repQ, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmins(reinterpret_cast<__ubuf__ float *>(subI0), reinterpret_cast<__ubuf__ float *>(subI0), (longAx == 0U) ? 3.0f : 1.0f, repQ, 1, 1, 8, 8);
        vmins(reinterpret_cast<__ubuf__ float *>(subI1), reinterpret_cast<__ubuf__ float *>(subI1), (longAx == 1U) ? 3.0f : 1.0f, repQ, 1, 1, 8, 8);
        vmins(reinterpret_cast<__ubuf__ float *>(subI2), reinterpret_cast<__ubuf__ float *>(subI2), (longAx == 2U) ? 3.0f : 1.0f, repQ, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vconv_f322s32f(subI0, reinterpret_cast<__ubuf__ float *>(subI0), repQ, 1, 1, 8, 8);
        vconv_f322s32f(subI1, reinterpret_cast<__ubuf__ float *>(subI1), repQ, 1, 1, 8, 8);
        vconv_f322s32f(subI2, reinterpret_cast<__ubuf__ float *>(subI2), repQ, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmuls(subI0, subI0, mA0, repQ, 1, 1, 8, 8);
        vmuls(subI1, subI1, mA1, repQ, 1, 1, 8, 8);
        vmuls(subI2, subI2, mA2, repQ, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vadd(subI0, subI0, subI1, repQ, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vadd(subI0, subI0, subI2, repQ, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);

        vmuls(subI1, subI0, 1024, repQ, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vadd(subI1, subI1, reinterpret_cast<__ubuf__ int32_t *>(s2Orig), repQ, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vconv_s322f32(s2Key, subI1, repQ, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmuls(s2Key, s2Key, -1.0f, repQ, 1, 1, 8, 8); pipe_barrier(PIPE_V);

        uint32_t padNQ = 1024U;
        if (myQCnt <= 64U) padNQ = 64U; else if (myQCnt <= 128U) padNQ = 128U; else if (myQCnt <= 256U) padNQ = 256U;
        else if (myQCnt <= 384U) padNQ = 384U; else if (myQCnt <= 512U) padNQ = 512U; else if (myQCnt <= 768U) padNQ = 768U;
        const uint8_t repPadQ = static_cast<uint8_t>(padNQ >> 6);
        FastInitSeqVec(s2Pay, repPadQ, 4U, 0U);
        vmuls(reinterpret_cast<__ubuf__ int32_t *>(s2Ext), reinterpret_cast<__ubuf__ int32_t *>(s2Pay), 2, repPadQ, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(s2Ext), reinterpret_cast<__ubuf__ int32_t *>(s2Ext), 4, repPadQ, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        HardwareSortPerm(myQCnt, s2Key, s2Pay, s2Ext, s2PropA, s2PropB, s2Perm);

        vgather(reinterpret_cast<__ubuf__ uint32_t *>(sy0), s2Perm, static_cast<uint32_t>(reinterpret_cast<uint64_t>(uY0)), 8, repQ);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(sy1), s2Perm, static_cast<uint32_t>(reinterpret_cast<uint64_t>(uY1)), 8, repQ);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(sy2), s2Perm, static_cast<uint32_t>(reinterpret_cast<uint64_t>(uY2)), 8, repQ);
        vgather(sOrigQ,                                      s2Perm, static_cast<uint32_t>(reinterpret_cast<uint64_t>(uQ)),  8, repQ);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(sSubId), s2Perm, static_cast<uint32_t>(reinterpret_cast<uint64_t>(subI0)), 8, repQ);
        pipe_barrier(PIPE_V);

        vmuls(sy0, sy0, -1.0f, repQ, 1, 1, 8, 8);
        vmuls(sy1, sy1, -1.0f, repQ, 1, 1, 8, 8);
        vmuls(sy2, sy2, -1.0f, repQ, 1, 1, 8, 8);
        vconv_s322f32(s2BktF, sSubId, repQ, 1, 1, 8, 8);
        vector_dup(s2BktPad, -1.0f, 1, 1, 1, 8, 8);
        FastInitSeqVec(s2ShRle, repQ, 4U, 256U - 4U);
        pipe_barrier(PIPE_V);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(s2BktPrev), s2ShRle, static_cast<uint32_t>(reinterpret_cast<uint64_t>(s2BktPad)), 8, repQ); pipe_barrier(PIPE_V);
        vsub(s2BktPrev, s2BktF, s2BktPrev, repQ, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vcmpvs_ne(reinterpret_cast<__ubuf__ uint8_t *>(s2BndMask), s2BktPrev, 0.0f, repQ, 1, 1, 1, 8); pipe_barrier(PIPE_V);
        set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(myQCnt));
        vreducev2(s2RleIds,    reinterpret_cast<__ubuf__ uint32_t *>(sSubId), s2BndMask, 1, 1, 0, 8, 0);
        vreducev2(s2RleStarts, s2Orig,                                         s2BndMask, 1, 1, 0, 8, 0);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        const uint32_t nSubRuns = static_cast<uint32_t>(get_rsvd_cnt());
        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

        const float dxS = oSp0 / ((longAx == 0U) ? 4.0f : 2.0f);
        const float dyS = oSp1 / ((longAx == 1U) ? 4.0f : 2.0f);
        const float dzS = oSp2 / ((longAx == 2U) ? 4.0f : 2.0f);
        const float eS0 = oSp0 * 1.0e-3f + 1.0e-5f;
        const float eS1 = oSp1 * 1.0e-3f + 1.0e-5f;
        const float eS2 = oSp2 * 1.0e-3f + 1.0e-5f;
        uint32_t nGroups = 0U;
        if (nSubRuns > 0U) {
            s2RleStarts[nSubRuns] = myQCnt;
            uint32_t p0 = s2RleStarts[0];
            for (uint32_t r = 0U; r < nSubRuns; ++r) {
                const uint32_t sid = s2RleIds[r];
                const uint32_t p1  = s2RleStarts[r + 1U];
                uint32_t ix, iy, iz;
                if (longAx == 0U)      { ix = sid >> 2; iy = (sid >> 1) & 1U; iz = sid & 1U; }
                else if (longAx == 1U) { iy = sid >> 2; ix = (sid >> 1) & 1U; iz = sid & 1U; }
                else                   { iz = sid >> 2; ix = (sid >> 1) & 1U; iy = sid & 1U; }
                float a0 = oMin0 + static_cast<float>(static_cast<int32_t>(ix)) * dxS - eS0;
                float b0 = oMin0 + static_cast<float>(static_cast<int32_t>(ix + 1U)) * dxS + eS0;
                float a1 = oMin1 + static_cast<float>(static_cast<int32_t>(iy)) * dyS - eS1;
                float b1 = oMin1 + static_cast<float>(static_cast<int32_t>(iy + 1U)) * dyS + eS1;
                float a2 = oMin2 + static_cast<float>(static_cast<int32_t>(iz)) * dzS - eS2;
                float b2 = oMin2 + static_cast<float>(static_cast<int32_t>(iz + 1U)) * dzS + eS2;
                if (a0 < oMin0) a0 = oMin0; if (b0 > oMax0) b0 = oMax0;
                if (a1 < oMin1) a1 = oMin1; if (b1 > oMax1) b1 = oMax1;
                if (a2 < oMin2) a2 = oMin2; if (b2 > oMax2) b2 = oMax2;
                uint32_t p = p0;
                while (p < p1) {
                    const uint32_t take = MinU32(qBlk, p1 - p);
                    grpOff[nGroups] = static_cast<uint16_t>(p);
                    grpCnt[nGroups] = static_cast<uint8_t>(take);
                    grpDone[nGroups] = 0U;
                    gLo0[nGroups] = a0 - rPad; gHi0[nGroups] = b0 + rPad;
                    gLo1[nGroups] = a1 - rPad; gHi1[nGroups] = b1 + rPad;
                    gLo2[nGroups] = a2 - rPad; gHi2[nGroups] = b2 + rPad;
                    nGroups++;
                    p += take;
                }
                p0 = p1;
            }
        }

        FastInitSeqVec(seq1Off, 32U, 1U, 0U);

        uint32_t candCnt = 0U;
        bool didMultiWave = false;
        uint32_t aliveGrps = nGroups;

        #define VGATHER_SAFE_OPT(dst_, offPtr_, baseU_, cnt_) do { \
            const uint32_t _cn = (cnt_); \
            const uint32_t _rp = (_cn + 63U) >> 6; \
            const uint32_t _tb = _cn & 63U; \
            const uint64_t _lm = (_tb == 0U) ? ~0ULL : ((1ULL << _tb) - 1ULL); \
            set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1)); \
            if (_rp > 1U) vgather((dst_), (offPtr_), (baseU_), 8, static_cast<uint8_t>(_rp - 1U)); \
            set_vector_mask(0ULL, _lm); \
            vgather((dst_) + (_rp - 1U) * 64U, (offPtr_) + (_rp - 1U) * 64U, (baseU_), 8, 1); \
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1)); \
        } while (0)

        #define FLUSH_CAND_OPT(isSingleShot_) do { \
            const bool _single = (isSingleShot_); \
            if (!_single && !didMultiWave) { \
                didMultiWave = true; \
                for (uint32_t _qi = 0U; _qi < myQCnt; ++_qi) qFill[_qi] = 0U; \
                set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1)); \
                vector_dup(resAllUb, static_cast<int32_t>(-1), static_cast<uint8_t>((myQCnt * padK8 + 63U) >> 6), 1, 1, 8, 8); \
                pipe_barrier(PIPE_V); \
            } \
            const uint8_t _repCand = static_cast<uint8_t>((candCnt + 63U) >> 6); \
            for (uint32_t _gr = 0U; _gr < nGroups; ++_gr) { \
                if (grpDone[_gr]) continue; \
                const uint32_t _gOff = grpOff[_gr]; \
                const uint32_t _gCnt = grpCnt[_gr]; \
                uint32_t _subCnt = 0U; \
                if (candCnt > 0U) { \
                    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1)); \
                    vcmpvs_ge(mSub0, candX0, gLo0[_gr], _repCand, 1, 1, 1, 8); \
                    vcmpvs_le(mSub1, candX0, gHi0[_gr], _repCand, 1, 1, 1, 8); \
                    vcmpvs_ge(mSub2, candX1, gLo1[_gr], _repCand, 1, 1, 1, 8); \
                    vcmpvs_le(mSub3, candX1, gHi1[_gr], _repCand, 1, 1, 1, 8); \
                    vcmpvs_ge(mSub4, candX2, gLo2[_gr], _repCand, 1, 1, 1, 8); \
                    vcmpvs_le(mSub5, candX2, gHi2[_gr], _repCand, 1, 1, 1, 8); \
                    pipe_barrier(PIPE_V); \
                    vand(reinterpret_cast<__ubuf__ int16_t *>(mSub0), reinterpret_cast<__ubuf__ int16_t *>(mSub0), reinterpret_cast<__ubuf__ int16_t *>(mSub1), 1, 1, 1, 1, 8, 8, 8); \
                    vand(reinterpret_cast<__ubuf__ int16_t *>(mSub2), reinterpret_cast<__ubuf__ int16_t *>(mSub2), reinterpret_cast<__ubuf__ int16_t *>(mSub3), 1, 1, 1, 1, 8, 8, 8); \
                    vand(reinterpret_cast<__ubuf__ int16_t *>(mSub4), reinterpret_cast<__ubuf__ int16_t *>(mSub4), reinterpret_cast<__ubuf__ int16_t *>(mSub5), 1, 1, 1, 1, 8, 8, 8); \
                    pipe_barrier(PIPE_V); \
                    vand(reinterpret_cast<__ubuf__ int16_t *>(mSub0), reinterpret_cast<__ubuf__ int16_t *>(mSub0), reinterpret_cast<__ubuf__ int16_t *>(mSub2), 1, 1, 1, 1, 8, 8, 8); \
                    pipe_barrier(PIPE_V); \
                    vand(reinterpret_cast<__ubuf__ int16_t *>(mSub0), reinterpret_cast<__ubuf__ int16_t *>(mSub0), reinterpret_cast<__ubuf__ int16_t *>(mSub4), 1, 1, 1, 1, 8, 8, 8); \
                    pipe_barrier(PIPE_V); \
                    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(candCnt)); \
                    vreducev2(subOff, seq4Off, reinterpret_cast<__ubuf__ uint32_t *>(mSub0), 1, 1, 0, 8, 0); \
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0); \
                    _subCnt = static_cast<uint32_t>(get_rsvd_cnt()); \
                } \
                if (_subCnt == 0U) { \
                    if (_single) { \
                        if (mte3Busy[curESlot]) { \
                            if (curESlot == 0U) wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID4); else wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID5); \
                            mte3Busy[curESlot] = false; \
                        } \
                        for (uint32_t _g = 0U; _g < _gCnt; ++_g) rQOrig[_g] = sOrigQ[_gOff + _g]; \
                        set_flag(PIPE_S, PIPE_V, EVENT_ID1); wait_flag(PIPE_S, PIPE_V, EVENT_ID1); \
                        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1)); \
                        const uint8_t _repD = static_cast<uint8_t>((_gCnt * padK8 * 2U + 63U) >> 6); \
                        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(out64_0S[curESlot]), static_cast<int32_t>(-1), _repD, 1, 1, 8, 8); \
                        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(out64_1S[curESlot]), static_cast<int32_t>(-1), _repD, 1, 1, 8, 8); \
                        if (curESlot == 0U) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); } \
                        else                { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); } \
                        __ubuf__ int64_t *_o0 = out64_0S[curESlot], *_o1 = out64_1S[curESlot]; \
                        for (uint32_t _g = 0U; _g < _gCnt; ++_g) { \
                            const uint64_t _sl = static_cast<uint64_t>(rQOrig[_g]) * padK; \
                            copy_ubuf_to_gm_align_b8(dstRow0 + _sl, _o0 + _g * padK8, 0, 1, outBytes, 0, 0, 0, 0); \
                            copy_ubuf_to_gm_align_b8(dstRow1 + _sl, _o1 + _g * padK8, 0, 1, outBytes, 0, 0, 0, 0); \
                        } \
                        if (curESlot == 0U) set_flag(PIPE_MTE3, PIPE_S, EVENT_ID4); else set_flag(PIPE_MTE3, PIPE_S, EVENT_ID5); \
                        mte3Busy[curESlot] = true; curESlot ^= 1U; \
                    } \
                    continue; \
                } \
                const uint8_t _repS = static_cast<uint8_t>((_subCnt + 63U) >> 6); \
                VGATHER_SAFE_OPT(reinterpret_cast<__ubuf__ uint32_t *>(subX0), subOff, candX0BaseU, _subCnt); \
                VGATHER_SAFE_OPT(reinterpret_cast<__ubuf__ uint32_t *>(subX1), subOff, candX1BaseU, _subCnt); \
                VGATHER_SAFE_OPT(reinterpret_cast<__ubuf__ uint32_t *>(subX2), subOff, candX2BaseU, _subCnt); \
                VGATHER_SAFE_OPT(subJ,                                         subOff, candJBaseU,  _subCnt); \
                pipe_barrier(PIPE_V); \
                if (ignoreSame) vconv_s322f32(subJF32, reinterpret_cast<__ubuf__ int32_t *>(subJ), _repS, 1, 1, 8, 8); \
                vadds(reinterpret_cast<__ubuf__ int32_t *>(subJ), reinterpret_cast<__ubuf__ int32_t *>(subJ), 1, _repS, 1, 1, 8, 8); \
                pipe_barrier(PIPE_V); \
                { \
                    uint32_t _g = 0U; \
                    for (; _g + 4U <= _gCnt; _g += 4U) { \
                        const uint32_t _p = _gOff + _g; \
                        const float _x0 = sy0[_p], _x1 = sy0[_p + 1U], _x2 = sy0[_p + 2U], _x3 = sy0[_p + 3U]; \
                        const float _y0 = sy1[_p], _y1 = sy1[_p + 1U], _y2 = sy1[_p + 2U], _y3 = sy1[_p + 3U]; \
                        const float _z0 = sy2[_p], _z1 = sy2[_p + 1U], _z2 = sy2[_p + 2U], _z3 = sy2[_p + 3U]; \
                        const uint32_t _q0 = sOrigQ[_p], _q1 = sOrigQ[_p + 1U], _q2 = sOrigQ[_p + 2U], _q3 = sOrigQ[_p + 3U]; \
                        rNy0[_g] = _x0; rNy0[_g + 1U] = _x1; rNy0[_g + 2U] = _x2; rNy0[_g + 3U] = _x3; \
                        rNy1[_g] = _y0; rNy1[_g + 1U] = _y1; rNy1[_g + 2U] = _y2; rNy1[_g + 3U] = _y3; \
                        rNy2[_g] = _z0; rNy2[_g + 1U] = _z1; rNy2[_g + 2U] = _z2; rNy2[_g + 3U] = _z3; \
                        rQOrig[_g] = _q0; rQOrig[_g + 1U] = _q1; rQOrig[_g + 2U] = _q2; rQOrig[_g + 3U] = _q3; \
                    } \
                    for (; _g < _gCnt; ++_g) { \
                        rNy0[_g] = sy0[_gOff + _g]; rNy1[_g] = sy1[_gOff + _g]; rNy2[_g] = sy2[_gOff + _g]; \
                        rQOrig[_g] = sOrigQ[_gOff + _g]; \
                    } \
                } \
                const uint32_t _repSU = static_cast<uint32_t>(_repS); \
                const uint32_t _dStr  = _repSU * 64U; \
                const uint16_t _dBlks = static_cast<uint16_t>(_repSU * 8U); \
                const uint32_t _eWay  = MinU32(_gCnt, 86U / _repSU); \
                const uint32_t _mStrB = ((_repSU * 8U) + 31U) & ~31U; \
                for (uint32_t _wi = 0U; _wi < _gCnt; _wi += _eWay) { \
                    const uint32_t _wCnt = MinU32(_eWay, _gCnt - _wi); \
                    const uint8_t  _totR = static_cast<uint8_t>(_wCnt * _repSU); \
                    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1)); \
                    for (uint32_t _g = 0U; _g < _wCnt; ++_g) vadds(tmpW + _g * _dStr, subX0, rNy0[_wi + _g], _repS, 1, 1, 8, 8); \
                    pipe_barrier(PIPE_V); \
                    vmul(d2W, tmpW, tmpW, _totR, 1, 1, 1, 8, 8, 8); \
                    pipe_barrier(PIPE_V); \
                    for (uint32_t _g = 0U; _g < _wCnt; ++_g) vadds(tmpW + _g * _dStr, subX1, rNy1[_wi + _g], _repS, 1, 1, 8, 8); \
                    pipe_barrier(PIPE_V); \
                    vmla(d2W, tmpW, tmpW, _totR, 1, 1, 1, 8, 8, 8); \
                    pipe_barrier(PIPE_V); \
                    for (uint32_t _g = 0U; _g < _wCnt; ++_g) vadds(tmpW + _g * _dStr, subX2, rNy2[_wi + _g], _repS, 1, 1, 8, 8); \
                    pipe_barrier(PIPE_V); \
                    vmla(d2W, tmpW, tmpW, _totR, 1, 1, 1, 8, 8, 8); \
                    pipe_barrier(PIPE_V); \
                    for (uint32_t _g = 0U; _g < _wCnt; ++_g) { \
                        vcmpvs_le(maskT + _g * _mStrB, d2W + _g * _dStr, r2Val, _repS, 1, 1, 1, 8); \
                        if (ignoreSame) { \
                            float _qf = static_cast<float>(static_cast<int32_t>(rQOrig[_wi + _g])); \
                            vcmpvs_ne(maskNe + _g * _mStrB, subJF32, _qf, _repS, 1, 1, 1, 8); \
                        } \
                    } \
                    if (_dBlks <= 255U) { \
                        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(hitSW), 0, static_cast<uint8_t>(_wCnt), 1, 1, static_cast<uint8_t>(_dBlks), static_cast<uint8_t>(_dBlks)); \
                    } else { \
                        for (uint32_t _g = 0U; _g < _wCnt; ++_g) vector_dup(reinterpret_cast<__ubuf__ int32_t *>(hitSW + _g * _dStr), 0, 1, 1, 1, 8, 8); \
                    } \
                    pipe_barrier(PIPE_V); \
                    if (ignoreSame) { \
                        const uint8_t _rAnd = static_cast<uint8_t>((_wCnt * _mStrB + 255U) >> 8); \
                        vand(reinterpret_cast<__ubuf__ int16_t *>(maskT), reinterpret_cast<__ubuf__ int16_t *>(maskT), reinterpret_cast<__ubuf__ int16_t *>(maskNe), _rAnd, 1, 1, 1, 8, 8, 8); \
                        pipe_barrier(PIPE_V); \
                    } \
                    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(_subCnt)); \
                    for (uint32_t _g = 0U; _g < _wCnt; ++_g) { \
                        vreducev2(hitSW + _g * _dStr, subJ, reinterpret_cast<__ubuf__ uint32_t *>(maskT + _g * _mStrB), 1, 1, 0, 8, 0); \
                    } \
                    if (_single) { \
                        pipe_barrier(PIPE_V); \
                        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1)); \
                        copy_ubuf_to_ubuf(resLoc + _wi * padK8, reinterpret_cast<__ubuf__ int32_t *>(hitSW), 0, static_cast<uint16_t>(_wCnt), padK8Blks, static_cast<uint16_t>(_dBlks - padK8Blks), 0); \
                        pipe_barrier(PIPE_V); \
                    } else { \
                        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0); \
                        for (uint32_t _g = 0U; _g < _wCnt; ++_g) { \
                            const uint32_t _qi = _gOff + _wi + _g; \
                            uint32_t _f = qFill[_qi]; \
                            if (_f >= maxNb) continue; \
                            __ubuf__ uint32_t *_h = hitSW + _g * _dStr; \
                            __ubuf__ int32_t  *_d = resAllUb + _qi * padK8; \
                            uint32_t _k = 0U; \
                            bool _hitZ = false; \
                            while (_f < maxNb && _k + 4U <= _subCnt) { \
                                const uint32_t _h0 = _h[_k], _h1 = _h[_k + 1U], _h2 = _h[_k + 2U], _h3 = _h[_k + 3U]; \
                                if (_h0 == 0U) { _hitZ = true; break; } \
                                _d[_f++] = static_cast<int32_t>(_h0 - 1U); \
                                if (_f >= maxNb || _h1 == 0U) { _hitZ = true; break; } \
                                _d[_f++] = static_cast<int32_t>(_h1 - 1U); \
                                if (_f >= maxNb || _h2 == 0U) { _hitZ = true; break; } \
                                _d[_f++] = static_cast<int32_t>(_h2 - 1U); \
                                if (_f >= maxNb || _h3 == 0U) { _hitZ = true; break; } \
                                _d[_f++] = static_cast<int32_t>(_h3 - 1U); \
                                _k += 4U; \
                            } \
                            if (!_hitZ) { \
                                while (_f < maxNb && _k < _subCnt) { \
                                    const uint32_t _hv = _h[_k++]; \
                                    if (_hv == 0U) break; \
                                    _d[_f++] = static_cast<int32_t>(_hv - 1U); \
                                } \
                            } \
                            qFill[_qi] = static_cast<uint8_t>(_f); \
                        } \
                        set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0); \
                    } \
                } \
                if (_single) { \
                    if (mte3Busy[curESlot]) { \
                        if (curESlot == 0U) wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID4); else wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID5); \
                        mte3Busy[curESlot] = false; \
                    } \
                    __ubuf__ uint32_t *_qUb = grpQOrigS[curESlot]; \
                    for (uint32_t _g = 0U; _g < _gCnt; ++_g) _qUb[_g] = rQOrig[_g]; \
                    const uint32_t _totU32 = _gCnt * padK8; \
                    const uint8_t  _repTot = static_cast<uint8_t>((_totU32 + 63U) >> 6); \
                    const uint8_t  _repS64 = static_cast<uint8_t>((_totU32 + 31U) >> 5); \
                    const uint8_t  _repB1  = static_cast<uint8_t>((_gCnt + 7U) >> 3); \
                    set_flag(PIPE_S, PIPE_V, EVENT_ID1); wait_flag(PIPE_S, PIPE_V, EVENT_ID1); \
                    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1)); \
                    vadds(resLoc, resLoc, static_cast<int32_t>(-1), _repTot, 1, 1, 8, 8); pipe_barrier(PIPE_V); \
                    vmins(hiSign, resLoc, static_cast<int32_t>(0), _repTot, 1, 1, 8, 8); \
                    if (padK8 == 8U) { \
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(resRow0), _qUb, 1, 8, _repB1); \
                    } else if (padK8 == 16U) { \
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(resRow0),      _qUb, 2, 16, _repB1); \
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(resRow0 + 8U), _qUb, 2, 16, _repB1); \
                    } else { \
                        const uint64_t _kM = (padK8 == 64U) ? static_cast<uint64_t>(-1) : ((1ULL << padK8) - 1ULL); \
                        set_vector_mask(0ULL, _kM); \
                        for (uint32_t _g = 0U; _g < _gCnt; ++_g) vector_dup(resRow0 + _g * padK8, static_cast<int32_t>(rQOrig[_g]), 1, 1, 1, 8, 8); \
                        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1)); \
                    } \
                    pipe_barrier(PIPE_V); \
                    vor(reinterpret_cast<__ubuf__ int16_t *>(resRow0), reinterpret_cast<__ubuf__ int16_t *>(resRow0), reinterpret_cast<__ubuf__ int16_t *>(hiSign), _repTot, 1, 1, 1, 8, 8, 8); \
                    pipe_barrier(PIPE_V); \
                    set_vector_mask(0ULL, 0xFFFFFFFFULL); \
                    vconv_s322s64(out64_0S[curESlot], resRow0, _repS64, 1, 1, 8, 4); \
                    vconv_s322s64(out64_1S[curESlot], resLoc,  _repS64, 1, 1, 8, 4); \
                    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1)); \
                    if (curESlot == 0U) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); } \
                    else                { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); } \
                    __ubuf__ int64_t *_o0 = out64_0S[curESlot], *_o1 = out64_1S[curESlot]; \
                    for (uint32_t _g = 0U; _g < _gCnt; ++_g) { \
                        const uint64_t _sl = static_cast<uint64_t>(rQOrig[_g]) * padK; \
                        copy_ubuf_to_gm_align_b8(dstRow0 + _sl, _o0 + _g * padK8, 0, 1, outBytes, 0, 0, 0, 0); \
                        copy_ubuf_to_gm_align_b8(dstRow1 + _sl, _o1 + _g * padK8, 0, 1, outBytes, 0, 0, 0, 0); \
                    } \
                    if (curESlot == 0U) set_flag(PIPE_MTE3, PIPE_S, EVENT_ID4); else set_flag(PIPE_MTE3, PIPE_S, EVENT_ID5); \
                    mte3Busy[curESlot] = true; curESlot ^= 1U; \
                } else { \
                    bool _allF = true; \
                    for (uint32_t _g = 0U; _g < _gCnt; ++_g) { if (qFill[_gOff + _g] < maxNb) { _allF = false; break; } } \
                    if (_allF) { grpDone[_gr] = 1U; aliveGrps--; } \
                } \
            } \
            if (!_single && aliveGrps > 0U) { \
                float _nLo0 = 1.0e30f, _nHi0 = -1.0e30f, _nLo1 = 1.0e30f, _nHi1 = -1.0e30f, _nLo2 = 1.0e30f, _nHi2 = -1.0e30f; \
                for (uint32_t _gr = 0U; _gr < nGroups; ++_gr) { \
                    if (grpDone[_gr]) continue; \
                    if (gLo0[_gr] < _nLo0) _nLo0 = gLo0[_gr]; if (gHi0[_gr] > _nHi0) _nHi0 = gHi0[_gr]; \
                    if (gLo1[_gr] < _nLo1) _nLo1 = gLo1[_gr]; if (gHi1[_gr] > _nHi1) _nHi1 = gHi1[_gr]; \
                    if (gLo2[_gr] < _nLo2) _nLo2 = gLo2[_gr]; if (gHi2[_gr] > _nHi2) _nHi2 = gHi2[_gr]; \
                } \
                oLo0 = _nLo0; oHi0 = _nHi0; oLo1 = _nLo1; oHi1 = _nHi1; oLo2 = _nLo2; oHi2 = _nHi2; \
            } \
            candCnt = 0U; \
        } while (0)

        uint32_t curBuf = 0U;
        bool mte2Busy[2] = {false, false};
        bool vReadBusy[2] = {false, false};
        if (N > 0U) {
            const uint32_t c0N = MinU32(X_CHUNK, N);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            copy_gm_to_ubuf_align_b8(x0Buf[0], xSoa0Gm, 0, 1, c0N * 4U, 0, 0, 0, 0);
            copy_gm_to_ubuf_align_b8(x1Buf[0], xSoa1Gm, 0, 1, c0N * 4U, 0, 0, 0, 0);
            copy_gm_to_ubuf_align_b8(x2Buf[0], xSoa2Gm, 0, 1, c0N * 4U, 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); mte2Busy[0] = true;
        }

        uint32_t xPos = 0U;
        while (xPos < N && aliveGrps > 0U) {
            const uint32_t xCnt = MinU32(X_CHUNK, N - xPos);
            const uint8_t  repX = static_cast<uint8_t>((xCnt + 63U) >> 6);
            const uint32_t nxtBuf = curBuf ^ 1U;
            const uint32_t nxtPos = xPos + xCnt;
            if (!mte2Busy[curBuf]) {
                if (vReadBusy[curBuf]) {
                    if (curBuf == 0U) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); else wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
                    vReadBusy[curBuf] = false;
                }
                copy_gm_to_ubuf_align_b8(x0Buf[curBuf], xSoa0Gm + xPos, 0, 1, xCnt * 4U, 0, 0, 0, 0);
                copy_gm_to_ubuf_align_b8(x1Buf[curBuf], xSoa1Gm + xPos, 0, 1, xCnt * 4U, 0, 0, 0, 0);
                copy_gm_to_ubuf_align_b8(x2Buf[curBuf], xSoa2Gm + xPos, 0, 1, xCnt * 4U, 0, 0, 0, 0);
                if (curBuf == 0U) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); else set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                mte2Busy[curBuf] = true;
            }
            if (nxtPos < N && !mte2Busy[nxtBuf]) {
                const uint32_t nxtCnt = MinU32(X_CHUNK, N - nxtPos);
                if (vReadBusy[nxtBuf]) {
                    if (nxtBuf == 0U) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); else wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
                    vReadBusy[nxtBuf] = false;
                }
                copy_gm_to_ubuf_align_b8(x0Buf[nxtBuf], xSoa0Gm + nxtPos, 0, 1, nxtCnt * 4U, 0, 0, 0, 0);
                copy_gm_to_ubuf_align_b8(x1Buf[nxtBuf], xSoa1Gm + nxtPos, 0, 1, nxtCnt * 4U, 0, 0, 0, 0);
                copy_gm_to_ubuf_align_b8(x2Buf[nxtBuf], xSoa2Gm + nxtPos, 0, 1, nxtCnt * 4U, 0, 0, 0, 0);
                if (nxtBuf == 0U) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); else set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                mte2Busy[nxtBuf] = true;
            }
            if (curBuf == 0U) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); else wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            mte2Busy[curBuf] = false;

            set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vcmpvs_ge(mAabb0, x0Buf[curBuf], oLo0, repX, 1, 1, 1, 8);
            vcmpvs_le(mAabb1, x0Buf[curBuf], oHi0, repX, 1, 1, 1, 8);
            vcmpvs_ge(mAabb2, x1Buf[curBuf], oLo1, repX, 1, 1, 1, 8);
            vcmpvs_le(mAabb3, x1Buf[curBuf], oHi1, repX, 1, 1, 1, 8);
            vcmpvs_ge(mAabb4, x2Buf[curBuf], oLo2, repX, 1, 1, 1, 8);
            vcmpvs_le(mAabb5, x2Buf[curBuf], oHi2, repX, 1, 1, 1, 8);
            pipe_barrier(PIPE_V);
            vand(reinterpret_cast<__ubuf__ int16_t *>(mAabb0), reinterpret_cast<__ubuf__ int16_t *>(mAabb0), reinterpret_cast<__ubuf__ int16_t *>(mAabb1), 1, 1, 1, 1, 8, 8, 8);
            vand(reinterpret_cast<__ubuf__ int16_t *>(mAabb2), reinterpret_cast<__ubuf__ int16_t *>(mAabb2), reinterpret_cast<__ubuf__ int16_t *>(mAabb3), 1, 1, 1, 1, 8, 8, 8);
            vand(reinterpret_cast<__ubuf__ int16_t *>(mAabb4), reinterpret_cast<__ubuf__ int16_t *>(mAabb4), reinterpret_cast<__ubuf__ int16_t *>(mAabb5), 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vand(reinterpret_cast<__ubuf__ int16_t *>(mAabb0), reinterpret_cast<__ubuf__ int16_t *>(mAabb0), reinterpret_cast<__ubuf__ int16_t *>(mAabb2), 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vand(reinterpret_cast<__ubuf__ int16_t *>(mAabb0), reinterpret_cast<__ubuf__ int16_t *>(mAabb0), reinterpret_cast<__ubuf__ int16_t *>(mAabb4), 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(xCnt));
            vreducev2(survOff, seq4Off, reinterpret_cast<__ubuf__ uint32_t *>(mAabb0), 1, 1, 0, 8, 0);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            const uint32_t survCnt = static_cast<uint32_t>(get_rsvd_cnt());
            const uint32_t survPad8 = (survCnt + 7U) & ~7U;

            if (candCnt > 0U && candCnt + survPad8 > CAND_CAP) {
                if (mte2Busy[0]) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); mte2Busy[0] = false; }
                if (mte2Busy[1]) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); mte2Busy[1] = false; }
                if (vReadBusy[0]) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); vReadBusy[0] = false; }
                if (vReadBusy[1]) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); vReadBusy[1] = false; }
                FLUSH_CAND_OPT(false);
                if (aliveGrps == 0U) break;
                FastInitSeqVec(seq1Off, 32U, 1U, 0U);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); vReadBusy[0] = true;
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); vReadBusy[1] = true;
                continue;
            }

            if (survCnt > 0U) {
                const uint8_t repT = static_cast<uint8_t>((survCnt + 63U) >> 6);
                set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(xCnt));
                vreducev2(candJ + candCnt, seq1Off, reinterpret_cast<__ubuf__ uint32_t *>(mAabb0), 1, 1, 0, 8, 0);
                VGATHER_SAFE_OPT(reinterpret_cast<__ubuf__ uint32_t *>(candX0 + candCnt), survOff, x0BaseU[curBuf], survCnt);
                VGATHER_SAFE_OPT(reinterpret_cast<__ubuf__ uint32_t *>(candX1 + candCnt), survOff, x1BaseU[curBuf], survCnt);
                VGATHER_SAFE_OPT(reinterpret_cast<__ubuf__ uint32_t *>(candX2 + candCnt), survOff, x2BaseU[curBuf], survCnt);
                pipe_barrier(PIPE_V);
                set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                vadds(reinterpret_cast<__ubuf__ int32_t *>(candJ + candCnt), reinterpret_cast<__ubuf__ int32_t *>(candJ + candCnt), static_cast<int32_t>(xPos), repT, 1, 1, 8, 8);
                const uint32_t tRem = survCnt & 7U;
                if (tRem != 0U) {
                    const uint32_t tBase = candCnt + (survCnt & ~7U);
                    set_vector_mask(0ULL, (0xFFULL << tRem) & 0xFFULL);
                    vector_dup(candX0 + tBase, 1.0e38f, 1, 1, 1, 8, 8);
                    vector_dup(candX1 + tBase, 1.0e38f, 1, 1, 1, 8, 8);
                    vector_dup(candX2 + tBase, 1.0e38f, 1, 1, 1, 8, 8);
                    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                }
                pipe_barrier(PIPE_V);
                candCnt += survPad8;
            }
            if (curBuf == 0U) set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); else set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            vReadBusy[curBuf] = true;
            xPos = nxtPos;
            curBuf = nxtBuf;
        }

        if (mte2Busy[0]) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); mte2Busy[0] = false; }
        if (mte2Busy[1]) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); mte2Busy[1] = false; }
        if (vReadBusy[0]) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); vReadBusy[0] = false; }
        if (vReadBusy[1]) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); vReadBusy[1] = false; }

        if (!didMultiWave) {
            FLUSH_CAND_OPT(true);
        } else {
            if (candCnt > 0U && aliveGrps > 0U) FLUSH_CAND_OPT(false);
            for (uint32_t qOff = 0U; qOff < myQCnt; qOff += qBlk) {
                const uint32_t gCnt = MinU32(qBlk, myQCnt - qOff);
                if (mte3Busy[curESlot]) {
                    if (curESlot == 0U) wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID4); else wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID5);
                    mte3Busy[curESlot] = false;
                }
                __ubuf__ uint32_t *qUb = grpQOrigS[curESlot];
                for (uint32_t g = 0U; g < gCnt; ++g) { const uint32_t qo = sOrigQ[qOff + g]; rQOrig[g] = qo; qUb[g] = qo; }
                set_flag(PIPE_S, PIPE_V, EVENT_ID1); wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
                const uint32_t totU32 = gCnt * padK8;
                const uint8_t  repTot = static_cast<uint8_t>((totU32 + 63U) >> 6);
                const uint8_t  repS64 = static_cast<uint8_t>((totU32 + 31U) >> 5);
                const uint8_t  repB1  = static_cast<uint8_t>((gCnt + 7U) >> 3);
                set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                copy_ubuf_to_ubuf(resLoc, resAllUb + qOff * padK8, 0, 1, static_cast<uint16_t>(totU32 >> 3), 0, 0);
                pipe_barrier(PIPE_V);
                vmins(hiSign, resLoc, static_cast<int32_t>(0), repTot, 1, 1, 8, 8);
                if (padK8 == 8U) {
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(resRow0), qUb, 1, 8, repB1);
                } else if (padK8 == 16U) {
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(resRow0),      qUb, 2, 16, repB1);
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(resRow0 + 8U), qUb, 2, 16, repB1);
                } else {
                    const uint64_t kM = (padK8 == 64U) ? static_cast<uint64_t>(-1) : ((1ULL << padK8) - 1ULL);
                    set_vector_mask(0ULL, kM);
                    for (uint32_t g = 0U; g < gCnt; ++g) vector_dup(resRow0 + g * padK8, static_cast<int32_t>(rQOrig[g]), 1, 1, 1, 8, 8);
                    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                }
                pipe_barrier(PIPE_V);
                vor(reinterpret_cast<__ubuf__ int16_t *>(resRow0), reinterpret_cast<__ubuf__ int16_t *>(resRow0), reinterpret_cast<__ubuf__ int16_t *>(hiSign), repTot, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFULL);
                vconv_s322s64(out64_0S[curESlot], resRow0, repS64, 1, 1, 8, 4);
                vconv_s322s64(out64_1S[curESlot], resLoc,  repS64, 1, 1, 8, 4);
                set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                if (curESlot == 0U) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); }
                else                { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); }
                __ubuf__ int64_t *o0 = out64_0S[curESlot], *o1 = out64_1S[curESlot];
                for (uint32_t g = 0U; g < gCnt; ++g) {
                    const uint64_t sl = static_cast<uint64_t>(rQOrig[g]) * padK;
                    copy_ubuf_to_gm_align_b8(dstRow0 + sl, o0 + g * padK8, 0, 1, outBytes, 0, 0, 0, 0);
                    copy_ubuf_to_gm_align_b8(dstRow1 + sl, o1 + g * padK8, 0, 1, outBytes, 0, 0, 0, 0);
                }
                if (curESlot == 0U) set_flag(PIPE_MTE3, PIPE_S, EVENT_ID4); else set_flag(PIPE_MTE3, PIPE_S, EVENT_ID5);
                mte3Busy[curESlot] = true; curESlot ^= 1U;
            }
        }
        #undef VGATHER_SAFE_OPT
        #undef FLUSH_CAND_OPT

        if (mte3Busy[0]) { wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID4); mte3Busy[0] = false; }
        if (mte3Busy[1]) { wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID5); mte3Busy[1] = false; }
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);

    if (needPadOut) {
        AscendC::SyncAll<true>();
        const uint32_t numU = (M + qUnit - 1U) / qUnit;
        const uint32_t bU = numU / numCores, rU = numU - bU * numCores;
        const uint32_t u0 = bid * bU + (bid < rU ? bid : rU), u1 = u0 + bU + (bid < rU ? 1U : 0U);
        const uint32_t yS = MinU32(M, u0 * qUnit), yE = MinU32(M, u1 * qUnit);
        __ubuf__ int64_t *in0 = reinterpret_cast<__ubuf__ int64_t *>(ub + 0U), *in1 = reinterpret_cast<__ubuf__ int64_t *>(ub + 16384U);
        __ubuf__ int64_t *pk0 = reinterpret_cast<__ubuf__ int64_t *>(ub + 32768U), *pk1 = reinterpret_cast<__ubuf__ int64_t *>(ub + 49152U);
        const uint32_t maxQB = 2048U / padK;
        for (uint32_t q = yS; q < yE; q += maxQB) {
            const uint32_t qc = MinU32(maxQB, yE - q);
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf_align_b8(in0, dstRow0 + static_cast<uint64_t>(q) * padK, 0, 1, qc * padK * 8U, 0, 0, 0, 0);
            copy_gm_to_ubuf_align_b8(in1, dstRow1 + static_cast<uint64_t>(q) * padK, 0, 1, qc * padK * 8U, 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            for (uint32_t i = 0U; i < qc; ++i) for (uint32_t k = 0U; k < maxNb; ++k) { pk0[i * maxNb + k] = in0[i * padK + k]; pk1[i * maxNb + k] = in1[i * padK + k]; }
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm_align_b8(outRow0 + static_cast<uint64_t>(q) * maxNb, pk0, 0, 1, qc * maxNb * 8U, 0, 0, 0, 0);
            copy_ubuf_to_gm_align_b8(outRow1 + static_cast<uint64_t>(q) * maxNb, pk1, 0, 1, qc * maxNb * 8U, 0, 0, 0, 0);
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        }
    }
}

__aicore__ inline void RunResident3DF32K16(
    const __gm__ float *xGm, const __gm__ float *yGm,
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1,
    uint32_t N, uint32_t myY0, uint32_t myCnt, float r2Val)
{
    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    const uint32_t repX    = (N + 63U) >> 6;
    const uint8_t  repX8   = static_cast<uint8_t>(repX);
    const uint8_t  myCnt8  = static_cast<uint8_t>(myCnt);
    const uint32_t xStride = repX * 64U;
    const uint8_t  xStrBlk = static_cast<uint8_t>(repX * 8U);

    __ubuf__ uint32_t *gatherOff = reinterpret_cast<__ubuf__ uint32_t *>(ub + 0U);
    __ubuf__ uint32_t *jSeq32    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 1344U);
    __ubuf__ int32_t  *qOrigUb   = reinterpret_cast<__ubuf__ int32_t *>(ub + 2688U);
    __ubuf__ float    *yRaw      = reinterpret_cast<__ubuf__ float *>(ub + 3072U);
    __ubuf__ float    *xRaw      = reinterpret_cast<__ubuf__ float *>(ub + 3584U);
    __ubuf__ float    *x0        = reinterpret_cast<__ubuf__ float *>(ub + 7424U);
    __ubuf__ float    *x1        = reinterpret_cast<__ubuf__ float *>(ub + 8704U);
    __ubuf__ float    *x2        = reinterpret_cast<__ubuf__ float *>(ub + 9984U);
    __ubuf__ float    *y0        = reinterpret_cast<__ubuf__ float *>(ub + 11264U);
    __ubuf__ float    *y1        = reinterpret_cast<__ubuf__ float *>(ub + 11520U);
    __ubuf__ float    *y2        = reinterpret_cast<__ubuf__ float *>(ub + 11776U);
    __ubuf__ float    *y0B       = reinterpret_cast<__ubuf__ float *>(ub + 12096U);
    __ubuf__ float    *y1B       = reinterpret_cast<__ubuf__ float *>(ub + 12864U);
    __ubuf__ float    *y2B       = reinterpret_cast<__ubuf__ float *>(ub + 13632U);
    __ubuf__ float    *tmpA0     = reinterpret_cast<__ubuf__ float *>(ub + 14464U);
    __ubuf__ float    *tmpA1     = reinterpret_cast<__ubuf__ float *>(ub + 45184U);
    __ubuf__ float    *tmpA2     = reinterpret_cast<__ubuf__ float *>(ub + 75904U);
    __ubuf__ float    *d2All     = reinterpret_cast<__ubuf__ float *>(ub + 106752U);
    __ubuf__ uint8_t  *maskAll   = ub + 137536U;
    __ubuf__ int32_t  *hitS32    = reinterpret_cast<__ubuf__ int32_t *>(ub + 139136U);
    __ubuf__ int32_t  *qOrigBuf  = reinterpret_cast<__ubuf__ int32_t *>(ub + 170048U);
    __ubuf__ int32_t  *hiBuf     = reinterpret_cast<__ubuf__ int32_t *>(ub + 172160U);
    __ubuf__ int32_t  *lo0Buf    = reinterpret_cast<__ubuf__ int32_t *>(ub + 174336U);
    __ubuf__ int64_t  *outBuf1   = reinterpret_cast<__ubuf__ int64_t *>(ub + 176512U);
    __ubuf__ int64_t  *outBuf0   = reinterpret_cast<__ubuf__ int64_t *>(ub + 180736U);

    copy_gm_to_ubuf_align_b8(yRaw, const_cast<__gm__ float *>(yGm + static_cast<uint64_t>(myY0) * 3ULL), 0, 1, myCnt * 12U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf_align_b8(xRaw, const_cast<__gm__ float *>(xGm), 0, 1, N * 12U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    gatherOff[0]=0U;  gatherOff[1]=12U; gatherOff[2]=24U; gatherOff[3]=36U;
    gatherOff[4]=48U; gatherOff[5]=60U; gatherOff[6]=72U; gatherOff[7]=84U;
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
    vadds(gI + 8U, gI, 96, 1, 1, 1, 8, 8);
    vadds(jI + 8U, jI, 8,  1, 1, 1, 8, 8);
    vadds(qOrigUb + 8U, qOrigUb, 8, 1, 1, 1, 8, 8);
    set_vector_mask(0ULL, 0xFFFFULL);
    vector_dup(hitS32, -1, myCnt8, 1, 1, xStrBlk, 0);
    pipe_barrier(PIPE_V);

    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(gI + 16U, gI, 192, 1, 1, 1, 8, 8);
    vadds(jI + 16U, jI, 16,  1, 1, 1, 8, 8);
    vadds(qOrigUb + 16U, qOrigUb, 16, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(gI + 32U, gI, 384, 1, 1, 1, 8, 8);
    vadds(jI + 32U, jI, 32,  1, 1, 1, 8, 8);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qOrigBuf),      reinterpret_cast<__ubuf__ uint32_t *>(qOrigUb), 2, 16, repB);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qOrigBuf + 8U), reinterpret_cast<__ubuf__ uint32_t *>(qOrigUb), 2, 16, repB);
    pipe_barrier(PIPE_V);

    const uint32_t yBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(yRaw));
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(y0), gatherOff, yBaseU + 0U, 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(y1), gatherOff, yBaseU + 4U, 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(y2), gatherOff, yBaseU + 8U, 8, 1);
    for (uint32_t r = 1U; r < repX; ++r) {
        vadds(gI + r * 64U, gI, static_cast<int32_t>(r * 768U), 1, 1, 1, 8, 8);
        vadds(jI + r * 64U, jI, static_cast<int32_t>(r * 64U),  1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y0B), reinterpret_cast<__ubuf__ uint32_t *>(y0), 1, 8, repB);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y1B), reinterpret_cast<__ubuf__ uint32_t *>(y1), 1, 8, repB);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y2B), reinterpret_cast<__ubuf__ uint32_t *>(y2), 1, 8, repB);

    const uint32_t xBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(xRaw));
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(x0), gatherOff, xBaseU + 0U, 8, repX8);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(x1), gatherOff, xBaseU + 4U, 8, repX8);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(x2), gatherOff, xBaseU + 8U, 8, repX8);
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

__aicore__ inline void RunResident2DF32B2K1(
    const __gm__ float *xGm, const __gm__ float *yGm,
    const __gm__ int64_t *ptrX, const __gm__ int64_t *ptrY,
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1,
    uint32_t N, uint32_t myY0, uint32_t myCnt, float r2Val)
{
    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    __ubuf__ float    *bigBuf    = reinterpret_cast<__ubuf__ float *>(ub + 0U);
    __ubuf__ float    *negOneBuf = reinterpret_cast<__ubuf__ float *>(ub + 32U);
    __ubuf__ float    *maxChk    = reinterpret_cast<__ubuf__ float *>(ub + 64U);
    __ubuf__ float    *jSeqF     = reinterpret_cast<__ubuf__ float *>(ub + 512U);
    __ubuf__ float    *jSeqLoc   = reinterpret_cast<__ubuf__ float *>(ub + 1280U);
    __ubuf__ float    *qOrigF    = reinterpret_cast<__ubuf__ float *>(ub + 1536U);
    __ubuf__ float    *yRaw      = reinterpret_cast<__ubuf__ float *>(ub + 1792U);
    __ubuf__ float    *xRaw      = reinterpret_cast<__ubuf__ float *>(ub + 2048U);
    __ubuf__ float    *x0All     = reinterpret_cast<__ubuf__ float *>(ub + 3072U);
    __ubuf__ float    *x1All     = reinterpret_cast<__ubuf__ float *>(ub + 4096U);
    __ubuf__ float    *y0        = reinterpret_cast<__ubuf__ float *>(ub + 5120U);
    __ubuf__ float    *y1        = reinterpret_cast<__ubuf__ float *>(ub + 5376U);
    __ubuf__ float    *y0B       = reinterpret_cast<__ubuf__ float *>(ub + 5696U);
    __ubuf__ float    *y1B       = reinterpret_cast<__ubuf__ float *>(ub + 6208U);
    __ubuf__ float    *tmpA0     = reinterpret_cast<__ubuf__ float *>(ub + 6912U);
    __ubuf__ float    *tmpA1     = reinterpret_cast<__ubuf__ float *>(ub + 11008U);
    __ubuf__ float    *d2All     = reinterpret_cast<__ubuf__ float *>(ub + 15360U);
    __ubuf__ uint8_t  *maskAll   = ub + 19712U;
    __ubuf__ float    *selIdxF   = reinterpret_cast<__ubuf__ float *>(ub + 20480U);
    __ubuf__ float    *minVal    = reinterpret_cast<__ubuf__ float *>(ub + 24832U);
    __ubuf__ float    *minVal1   = reinterpret_cast<__ubuf__ float *>(ub + 25088U);
    __ubuf__ uint8_t  *hitMask   = ub + 25344U;
    __ubuf__ float    *loBothF   = reinterpret_cast<__ubuf__ float *>(ub + 25600U);
    __ubuf__ int32_t  *loBothI32 = reinterpret_cast<__ubuf__ int32_t *>(ub + 25856U);
    __ubuf__ int64_t  *outBoth0  = reinterpret_cast<__ubuf__ int64_t *>(ub + 26112U);
    __ubuf__ int64_t  *outBoth1  = reinterpret_cast<__ubuf__ int64_t *>(ub + 26624U);

    copy_gm_to_ubuf_align_b8(xRaw, const_cast<__gm__ float *>(xGm), 0, 1, N * 8U, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b8(yRaw, const_cast<__gm__ float *>(yGm + static_cast<uint64_t>(myY0) * 2ULL), 0, 1, myCnt * 8U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    jSeqF[0] = 0.0f; jSeqF[1] = 1.0f; jSeqF[2] = 2.0f; jSeqF[3] = 3.0f;
    jSeqF[4] = 4.0f; jSeqF[5] = 5.0f; jSeqF[6] = 6.0f; jSeqF[7] = 7.0f;
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

    float f8 = 8.0f, f16 = 16.0f, f32 = 32.0f, f64 = 64.0f, zeroF = 0.0f;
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
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(jSeqF + 32U, jSeqF, f32, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vadds(jSeqF + 64U, jSeqF, f64, 1, 1, 1, 8, 8);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    const uint8_t repX2 = static_cast<uint8_t>((N * 2U + 63U) >> 6);
    const uint8_t repB  = static_cast<uint8_t>((myCnt + 7U) >> 3);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(x0All), reinterpret_cast<__ubuf__ uint32_t *>(xRaw), reinterpret_cast<__ubuf__ uint32_t *>(xRaw), repX2, 1, 1, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(x1All), reinterpret_cast<__ubuf__ uint32_t *>(xRaw), reinterpret_cast<__ubuf__ uint32_t *>(xRaw), repX2, 1, 2, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(y0),    reinterpret_cast<__ubuf__ uint32_t *>(yRaw), reinterpret_cast<__ubuf__ uint32_t *>(yRaw), 1, 1, 1, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(y1),    reinterpret_cast<__ubuf__ uint32_t *>(yRaw), reinterpret_cast<__ubuf__ uint32_t *>(yRaw), 1, 1, 2, 8, 8);
    pipe_barrier(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y0B), reinterpret_cast<__ubuf__ uint32_t *>(y0), 1, 8, repB);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y1B), reinterpret_cast<__ubuf__ uint32_t *>(y1), 1, 8, repB);
    pipe_barrier(PIPE_V);

    const uint32_t px1  = static_cast<uint32_t>(ptrX[1]);
    const uint32_t py1  = static_cast<uint32_t>(ptrY[1]);
    const uint32_t myY1 = myY0 + myCnt;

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
            uint32_t xBase  = xStart & ~7U;
            uint32_t xShift = xStart & 7U;
            uint32_t rem    = xCnt;
            uint32_t pass   = 0U;
            __ubuf__ float *y0Ptr = y0B + segOff * 8U;
            __ubuf__ float *y1Ptr = y1B + segOff * 8U;
            while (rem > 0U) {
                const uint32_t maxW = 64U - xShift;
                const uint32_t wCnt = (rem <= maxW) ? rem : maxW;
                const uint64_t mRaw = (wCnt == 64U) ? static_cast<uint64_t>(-1) : ((1ULL << wCnt) - 1ULL);
                const uint64_t m0   = mRaw << xShift;
                const uint32_t span = xShift + wCnt;
                const uint64_t fullMask = (span <= 16U) ? 0xFFFFULL : ((span <= 32U) ? 0xFFFFFFFFULL : 0xFFFFFFFFFFFFFFFFULL);
                __ubuf__ float *jPtr = jSeqF + xBase;
                if (m0 != fullMask) {
                    set_vector_mask(0ULL, fullMask);
                    vector_dup(jSeqLoc, bigF, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, m0);
                    vadds(jSeqLoc, jPtr, zeroF, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    jPtr = jSeqLoc;
                }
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
                __ubuf__ float *dstMin = (pass == 0U) ? minVal : minVal1;
                vcmin(dstMin, selIdxF, segCnt8, 1, 1, 8, ONLY_VALUE);
                pipe_barrier(PIPE_V);
                if (pass > 0U) {
                    set_vector_mask(0ULL, 0xFFFFULL);
                    vmin(minVal, minVal, minVal1, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                rem -= wCnt;
                if (rem > 0U) {
                    set_vector_mask(0ULL, (1ULL << segCnt) - 1ULL);
                    vcmax(maxChk, minVal, 1, 1, 1, 8, ONLY_VALUE);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
                    if (maxChk[0] < threshF) break;
                }
                xBase += 64U;
                xShift = 0U;
                ++pass;
            }
        }

        __ubuf__ int64_t *outCur = (segOff == 0U) ? outBoth0 : outBoth1;
        set_vector_mask(0ULL, 0xFFFFULL);
        vcmpvs_lt(hitMask, minVal, threshF, 1, 1, 1, 1, 8);
        set_cmpmask(negOneBuf);
        pipe_barrier(PIPE_V);
        vsel(loBothF,       minVal, hitMask, 1, 1, 1, 1, 8, 8, 8, 1);
        vsel(loBothF + 16U, qOrigF, hitMask, 1, 1, 1, 1, 8, 8, 8, 1);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_f322s32r(loBothI32, loBothF, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_s322s64(outCur, loBothI32, 1, 1, 1, 8, 4);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b8(outRow1 + curY, outCur,       0, 1, segCnt * 8U, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b8(outRow0 + curY, outCur + 16U, 0, 1, segCnt * 8U, 0, 0, 0, 0);
        curY = segEnd;
    }
}

template <typename DT_X>
__aicore__ static inline void LoadRaw3DStream(
    __ubuf__ float *dstRaw, const __gm__ DT_X *srcGm, uint32_t ptOff, uint32_t cnt)
{
    if constexpr (sizeof(DT_X) == 4U) {
        if (((cnt * 3U) & 7U) == 0U && ((ptOff * 3U) & 7U) == 0U) {
            copy_gm_to_ubuf(dstRaw, const_cast<__gm__ float *>(srcGm + static_cast<uint64_t>(ptOff) * 3ULL),
                            0, 1, static_cast<uint16_t>((cnt * 3U) >> 3), 0, 0);
        } else {
            copy_gm_to_ubuf_align_b8(dstRaw, const_cast<__gm__ float *>(srcGm + static_cast<uint64_t>(ptOff) * 3ULL),
                                     0, 1, cnt * 12U, 0, 0, 0, 0);
        }
    } else {
        if (((cnt * 3U) & 15U) == 0U && ((ptOff * 3U) & 15U) == 0U) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ half *>(dstRaw),
                            const_cast<__gm__ half *>(srcGm + static_cast<uint64_t>(ptOff) * 3ULL),
                            0, 1, static_cast<uint16_t>((cnt * 3U) >> 4), 0, 0);
        } else {
            copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ half *>(dstRaw),
                                     const_cast<__gm__ half *>(srcGm + static_cast<uint64_t>(ptOff) * 3ULL),
                                     0, 1, cnt * 6U, 0, 0, 0, 0);
        }
    }
}

template <typename DT_X>
__aicore__ static inline void LoadStaggeredY3DStream(
    __ubuf__ float *dstRaw, const __gm__ DT_X *srcGm, uint32_t M, uint32_t bid)
{
    if (M >= 256U) {
        constexpr uint32_t NS = 4U;
        const uint32_t sl = (((M + NS - 1U) / NS) + 15U) & ~15U;
        const uint32_t st = bid % NS;
        for (uint32_t s = 0U; s < NS; ++s) {
            const uint32_t c = (st + s) % NS;
            const uint32_t off = c * sl;
            if (off >= M) continue;
            const uint32_t cnt = MinU32(sl, M - off);
            if constexpr (sizeof(DT_X) == 4U) {
                LoadRaw3DStream<DT_X>(dstRaw + off * 3U, srcGm, off, cnt);
            } else {
                __ubuf__ float *dstP = reinterpret_cast<__ubuf__ float *>(
                    reinterpret_cast<__ubuf__ half *>(dstRaw) + off * 3U);
                LoadRaw3DStream<DT_X>(dstP, srcGm, off, cnt);
            }
        }
    } else {
        LoadRaw3DStream<DT_X>(dstRaw, srcGm, 0U, M);
    }
}

__aicore__ static inline void InitStride3Patterns(
    __ubuf__ uint32_t *patX, __ubuf__ uint32_t *patY, __ubuf__ uint32_t *patZ)
{
    // 192 u32 words = 6144 bits = 2048 3D points (24 x 32B blocks, exact multiple of 3 words = 96 bits)
    constexpr uint32_t P0 = 0x49249249U;
    constexpr uint32_t P1 = 0x92492492U;
    constexpr uint32_t P2 = 0x24924924U;
    for (uint32_t g = 0U; g < 8U; ++g) {
        const uint32_t b = g * 3U;
        patX[b + 0U] = P0; patX[b + 1U] = P1; patX[b + 2U] = P2;
        patY[b + 0U] = P1; patY[b + 1U] = P2; patY[b + 2U] = P0;
        patZ[b + 0U] = P2; patZ[b + 1U] = P0; patZ[b + 2U] = P1;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    // Double 24 u32 (3 blks) -> 48 (6) -> 96 (12) -> 192 (24 blks)
    copy_ubuf_to_ubuf(patX + 24U, patX, 0, 1U, 3U, 0U, 0U);
    copy_ubuf_to_ubuf(patY + 24U, patY, 0, 1U, 3U, 0U, 0U);
    copy_ubuf_to_ubuf(patZ + 24U, patZ, 0, 1U, 3U, 0U, 0U);
    pipe_barrier(PIPE_V);
    copy_ubuf_to_ubuf(patX + 48U, patX, 0, 1U, 6U, 0U, 0U);
    copy_ubuf_to_ubuf(patY + 48U, patY, 0, 1U, 6U, 0U, 0U);
    copy_ubuf_to_ubuf(patZ + 48U, patZ, 0, 1U, 6U, 0U, 0U);
    pipe_barrier(PIPE_V);
    copy_ubuf_to_ubuf(patX + 96U, patX, 0, 1U, 12U, 0U, 0U);
    copy_ubuf_to_ubuf(patY + 96U, patY, 0, 1U, 12U, 0U, 0U);
    copy_ubuf_to_ubuf(patZ + 96U, patZ, 0, 1U, 12U, 0U, 0U);
    pipe_barrier(PIPE_V);
}

template <typename DT_X>
__aicore__ static inline void DeinterleaveXYZ3DStream(
    __ubuf__ float *s0, __ubuf__ float *s1, __ubuf__ float *s2,
    __ubuf__ float *rawBuf,
    __ubuf__ uint32_t *patX, __ubuf__ uint32_t *patY, __ubuf__ uint32_t *patZ,
    uint32_t cnt, uint32_t hStrideHalf)
{
    const uint64_t nElem = static_cast<uint64_t>(cnt) * 3ULL;
    set_mask_count();
    set_vector_mask(0ULL, nElem);
    if constexpr (sizeof(DT_X) == 4U) {
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(s0), reinterpret_cast<__ubuf__ uint32_t *>(rawBuf), patX, 1U, 1U, 0U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(s1), reinterpret_cast<__ubuf__ uint32_t *>(rawBuf), patY, 1U, 1U, 0U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(s2), reinterpret_cast<__ubuf__ uint32_t *>(rawBuf), patZ, 1U, 1U, 0U, 8U, 0U);
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        pipe_barrier(PIPE_V);
    } else {
        __ubuf__ half *h0 = reinterpret_cast<__ubuf__ half *>(rawBuf) + hStrideHalf * 3U;
        __ubuf__ half *h1 = h0 + hStrideHalf;
        __ubuf__ half *h2 = h1 + hStrideHalf;
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h0), reinterpret_cast<__ubuf__ uint16_t *>(rawBuf), reinterpret_cast<__ubuf__ uint16_t *>(patX), 1U, 1U, 0U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h1), reinterpret_cast<__ubuf__ uint16_t *>(rawBuf), reinterpret_cast<__ubuf__ uint16_t *>(patY), 1U, 1U, 0U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h2), reinterpret_cast<__ubuf__ uint16_t *>(rawBuf), reinterpret_cast<__ubuf__ uint16_t *>(patZ), 1U, 1U, 0U, 8U, 0U);
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        pipe_barrier(PIPE_V);
        const uint8_t repF = static_cast<uint8_t>((cnt + 63U) >> 6);
        vconv_f162f32(s0, h0, repF, 1U, 1U, 8U, 4U);
        vconv_f162f32(s1, h1, repF, 1U, 1U, 8U, 4U);
        vconv_f162f32(s2, h2, repF, 1U, 1U, 8U, 4U);
        pipe_barrier(PIPE_V);
    }
}

template <typename DT_X>
__aicore__ static inline void EvalZSlabSlice1024V5(
    uint32_t qn, uint32_t zCnt, uint32_t maxNb, uint32_t padK, uint16_t padKBlks, uint64_t kMask,
    uint32_t ignoreSame, __ubuf__ const uint32_t *qIdx,
    float r2Val, bool firstWrite, float maxAbsC,
    __ubuf__ float *sqX, __ubuf__ float *sqY, __ubuf__ float *sqZ, __ubuf__ uint32_t *sqLoc,
    uint8_t *fillS,
    __ubuf__ const float *zX0, __ubuf__ const float *zX1, __ubuf__ const float *zX2,
    __ubuf__ const uint32_t *zXJ,
    __ubuf__ float *zXNorm2,
    __ubuf__ float *d2Buf, __ubuf__ float *tmpA, __ubuf__ float *tmpB,
    __ubuf__ uint8_t *hitMask, __ubuf__ float *qB0, __ubuf__ float *qB1, __ubuf__ float *qB2,
    __ubuf__ int32_t *resLoc)
{
    (void)maxAbsC; (void)zXNorm2; (void)qB0; (void)qB1; (void)qB2;
    float r2s = r2Val;
    const uint32_t cRep        = (zCnt + 63U) >> 6;
    const uint8_t  cRep8       = static_cast<uint8_t>(cRep);
    const uint32_t rowF        = cRep << 6;
    const uint32_t maskStrideB = ((cRep << 3) + 31U) & ~31U;
    const uint32_t qWay        = MinU32(16U, MinU32(4096U / rowF, 1024U / maskStrideB));
    const uint8_t  hitRepBlk   = static_cast<uint8_t>(cRep << 3);

    #pragma nounroll
    for (uint32_t qb = 0U; qb < qn; qb += qWay) {
        const uint32_t curQ  = MinU32(qWay, qn - qb);
        const uint8_t  curQ8 = static_cast<uint8_t>(curQ);
        const uint8_t  totR  = static_cast<uint8_t>(curQ * cRep);

        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        for (uint32_t g = 0U; g < curQ; ++g) {
            float nqx = -sqX[qb + g];
            float nqy = -sqY[qb + g];
            vadds(tmpA + g * rowF, const_cast<__ubuf__ float *>(zX0), nqx, cRep8, 1U, 1U, 8U, 8U);
            vadds(tmpB + g * rowF, const_cast<__ubuf__ float *>(zX1), nqy, cRep8, 1U, 1U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
        vmul(d2Buf, tmpA, tmpA, totR, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vmla(d2Buf, tmpB, tmpB, totR, 1U, 1U, 1U, 8U, 8U, 8U);
        for (uint32_t g = 0U; g < curQ; ++g) {
            float nqz = -sqZ[qb + g];
            vadds(tmpA + g * rowF, const_cast<__ubuf__ float *>(zX2), nqz, cRep8, 1U, 1U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
        vmla(d2Buf, tmpA, tmpA, totR, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        for (uint32_t g = 0U; g < curQ; ++g) {
            vcmpvs_le(hitMask + g * maskStrideB, d2Buf + g * rowF, r2s, cRep8, 1U, 1U, 1U, 8U);
        }

        __ubuf__ int32_t *hitS32 = reinterpret_cast<__ubuf__ int32_t *>(tmpA);
        set_vector_mask(0ULL, kMask);
        vector_dup(hitS32, static_cast<int32_t>(-1), curQ8, 1U, 1U, hitRepBlk, 0U);
        pipe_barrier(PIPE_V);

        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(zCnt));
        for (uint32_t g = 0U; g < curQ; ++g) {
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(hitS32 + g * rowF),
                      const_cast<__ubuf__ uint32_t *>(zXJ),
                      reinterpret_cast<__ubuf__ uint32_t *>(hitMask + g * maskStrideB),
                      1U, 1U, 0U, 8U, 0U);
        }
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        pipe_barrier(PIPE_V);

        if (firstWrite && ignoreSame == 0U) {
            for (uint32_t g = 0U; g < curQ; ++g) {
                const uint32_t ql = sqLoc[qb + g];
                copy_ubuf_to_ubuf(resLoc + ql * padK, hitS32 + g * rowF, 0, 1U, padKBlks, 0U, 0U);
            }
            pipe_barrier(PIPE_V);
        } else {
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            for (uint32_t g = 0U; g < curQ; ++g) {
                const uint32_t ql = sqLoc[qb + g];
                const int32_t qOrig = static_cast<int32_t>(qIdx[ql]);
                uint32_t fill = firstWrite ? 0U : static_cast<uint32_t>(fillS[ql]);
                const uint32_t rOff = ql * padK;
                const uint32_t hOff = g * rowF;
                const uint32_t scanLim = (ignoreSame != 0U) ? MinU32(maxNb + 1U, zCnt) : maxNb;
                for (uint32_t k = 0U; k < scanLim && fill < maxNb; ++k) {
                    const int32_t jv = hitS32[hOff + k];
                    if (jv < 0) break;
                    if (ignoreSame != 0U && jv == qOrig) continue;
                    resLoc[rOff + fill] = jv;
                    fill++;
                }
                if (firstWrite) {
                    for (uint32_t k = fill; k < padK; ++k) resLoc[rOff + k] = -1;
                }
                fillS[ql] = static_cast<uint8_t>(fill);
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }
    }
}

template <typename DT_X>
__aicore__ inline void RunKdStream3D(
    const __gm__ DT_X *xGm, const __gm__ DT_X *yGm,
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1,
    uint32_t N, uint32_t M, uint32_t maxNb, uint32_t ignoreSame,
    uint32_t bid,
    float rVal, float r2Val)
{
    if (bid >= 20U || M == 0U || maxNb == 0U) return;

    // 5x2x2 (=20) 3D spatial grid + W1=10240 (5 cyclic chunks) + 2Yx3Z B2 + 1-wave cyclic W2
    constexpr uint32_t XCHUNK      = 2048U;
    constexpr uint32_t REP_X       = 32U;
    constexpr uint32_t Q_CAP       = 128U;
    constexpr uint32_t WAVE1_CAP   = 2048U;
    constexpr uint32_t Z_CAP       = 1024U;
    constexpr uint32_t W1_CHUNKS   = 5U;
    constexpr uint32_t WAVE1_MAX_X = W1_CHUNKS * XCHUNK;

    const uint32_t bx = bid >> 2;         // 0..4
    const uint32_t by = (bid >> 1) & 1U;  // 0..1
    const uint32_t bz = bid & 1U;         // 0..1

    const uint32_t qCapEff  = (maxNb <= 16U) ? 128U : 64U;
    const uint32_t padK     = (maxNb <= 8U) ? 8U : ((maxNb <= 16U) ? 16U : 32U);
    const uint16_t padKBlks = static_cast<uint16_t>(padK >> 3);
    const uint64_t kMask    = (maxNb <= 8U) ? 0xFFULL : ((maxNb <= 16U) ? 0xFFFFULL : 0xFFFFFFFFULL);

    const uint32_t w1Total  = MinU32(N, WAVE1_MAX_X);
    const uint32_t w1NumC   = (w1Total + XCHUNK - 1U) / XCHUNK;
    const uint32_t w1StartC = (w1NumC > 1U) ? (bid % w1NumC) : 0U;

    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);

    // Fixed low UB [0 .. 24576)
    __ubuf__ uint32_t *patX       = reinterpret_cast<__ubuf__ uint32_t *>(ub + 0U);       // 768 B
    __ubuf__ uint32_t *patY       = reinterpret_cast<__ubuf__ uint32_t *>(ub + 768U);     // 768 B
    __ubuf__ uint32_t *patZ       = reinterpret_cast<__ubuf__ uint32_t *>(ub + 1536U);    // 768 B
    __ubuf__ uint32_t *seqOff4    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 8192U);    // 8192 B
    __ubuf__ uint32_t *tmpOff     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 16384U);   // 8192 B

    // Phase-shared [24576 .. 98304) = 73728 B
    __ubuf__ float    *xRaw[2]    = {
        reinterpret_cast<__ubuf__ float *>(ub + 24576U),                                  // 24576 B
        reinterpret_cast<__ubuf__ float *>(ub + 49152U)                                   // 24576 B
    };
    __ubuf__ float    *s0         = reinterpret_cast<__ubuf__ float    *>(ub + 73728U);   // 8192 B
    __ubuf__ float    *s1         = reinterpret_cast<__ubuf__ float    *>(ub + 81920U);   // 8192 B
    __ubuf__ float    *s2         = reinterpret_cast<__ubuf__ float    *>(ub + 90112U);   // 8192 B

    __ubuf__ float    *d2Buf      = reinterpret_cast<__ubuf__ float    *>(ub + 24576U);   // 16384 B (0 mod 512)
    __ubuf__ float    *tmpA       = reinterpret_cast<__ubuf__ float    *>(ub + 41216U);   // 16384 B (256 mod 512)
    __ubuf__ float    *tmpB       = reinterpret_cast<__ubuf__ float    *>(ub + 157568U);  // 16384 B (384 mod 512, ends 173952 < 196608)
    __ubuf__ float    *zX0        = reinterpret_cast<__ubuf__ float    *>(ub + 73728U);   // 4352 B (1088)
    __ubuf__ float    *zX1        = reinterpret_cast<__ubuf__ float    *>(ub + 78080U);   // 4352 B
    __ubuf__ float    *zX2        = reinterpret_cast<__ubuf__ float    *>(ub + 82432U);   // 4352 B
    __ubuf__ uint32_t *zXJ        = reinterpret_cast<__ubuf__ uint32_t *>(ub + 86784U);   // 4352 B
    __ubuf__ uint8_t  *hitMask    = ub + 91136U;                                          // 1024 B
    __ubuf__ float    *sqX        = reinterpret_cast<__ubuf__ float    *>(ub + 92160U);   // 512 B (128)
    __ubuf__ float    *sqY        = reinterpret_cast<__ubuf__ float    *>(ub + 92672U);   // 512 B
    __ubuf__ float    *sqZ        = reinterpret_cast<__ubuf__ float    *>(ub + 93184U);   // 512 B
    __ubuf__ uint32_t *sqLoc      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 93696U);   // 512 B
    __ubuf__ float    *qB0        = reinterpret_cast<__ubuf__ float    *>(ub + 94208U);   // 512 B
    __ubuf__ float    *qB1        = reinterpret_cast<__ubuf__ float    *>(ub + 94720U);   // 512 B
    __ubuf__ float    *qB2        = reinterpret_cast<__ubuf__ float    *>(ub + 95232U);   // 512 B

    __ubuf__ int32_t  *resRow0    = reinterpret_cast<__ubuf__ int32_t  *>(ub + 24576U);   // 8192 B
    __ubuf__ int32_t  *hiBufC     = reinterpret_cast<__ubuf__ int32_t  *>(ub + 32768U);   // 8192 B
    __ubuf__ int64_t  *out64_0    = reinterpret_cast<__ubuf__ int64_t  *>(ub + 40960U);   // 16384 B
    __ubuf__ int64_t  *out64_1    = reinterpret_cast<__ubuf__ int64_t  *>(ub + 57344U);   // 16384 B

    // Candidate pool [98304 .. 132096) = 33792 B (2048 + 64 guard = 2112 f32 each = 8448 B)
    __ubuf__ float    *cX0        = reinterpret_cast<__ubuf__ float    *>(ub + 98304U);   // 8448 B
    __ubuf__ float    *cX1        = reinterpret_cast<__ubuf__ float    *>(ub + 106752U);  // 8448 B
    __ubuf__ float    *cX2        = reinterpret_cast<__ubuf__ float    *>(ub + 115200U);  // 8448 B
    __ubuf__ uint32_t *cXJ        = reinterpret_cast<__ubuf__ uint32_t *>(ub + 123648U);  // 8448 B

    // Masks (256 B each = 2048 bits) + persistent query/result buffers [132096 .. 157440)
    __ubuf__ uint8_t  *mB0        = ub + 132096U;                                         // 256 B
    __ubuf__ uint8_t  *mB1        = ub + 132352U;                                         // 256 B
    __ubuf__ uint8_t  *mB2        = ub + 132608U;                                         // 256 B
    __ubuf__ uint8_t  *mB3        = ub + 132864U;                                         // 256 B
    __ubuf__ uint8_t  *mB4        = ub + 133120U;                                         // 256 B
    __ubuf__ uint8_t  *mB5        = ub + 133376U;                                         // 256 B
    __ubuf__ uint8_t  *mSub       = ub + 133632U;                                         // 256 B
    __ubuf__ float    *redTmp     = reinterpret_cast<__ubuf__ float    *>(ub + 133888U);  // 1024 B
    __ubuf__ float    *qX         = reinterpret_cast<__ubuf__ float    *>(ub + 134912U);  // 512 B
    __ubuf__ float    *qY         = reinterpret_cast<__ubuf__ float    *>(ub + 135424U);  // 512 B
    __ubuf__ float    *qZ         = reinterpret_cast<__ubuf__ float    *>(ub + 135936U);  // 512 B
    __ubuf__ uint32_t *qIdx       = reinterpret_cast<__ubuf__ uint32_t *>(ub + 136448U);  // 512 B
    __ubuf__ int32_t  *resLoc     = reinterpret_cast<__ubuf__ int32_t  *>(ub + 136960U);  // 8192 B
    __ubuf__ float    *yRaw       = reinterpret_cast<__ubuf__ float    *>(ub + 145152U);  // 12288 B (ends 157440 < 196608)

    const uint32_t s0BaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(s0));
    const uint32_t s1BaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(s1));
    const uint32_t s2BaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(s2));
    const uint32_t qXBaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(qX));
    const uint32_t qYBaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(qY));
    const uint32_t qZBaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(qZ));

    LoadStaggeredY3DStream<DT_X>(yRaw, yGm, M, bid);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    bool mte2InFl[2] = {false, false};

    InitStride3Patterns(patX, patY, patZ);
    FastInitSeqVec(seqOff4, REP_X, 4U, 0U);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ int32_t *>(tmpOff), 0, REP_X, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    if (w1Total > 0U) {
        const uint32_t c0Pos = w1StartC * XCHUNK;
        LoadRaw3DStream<DT_X>(xRaw[0], xGm, c0Pos, MinU32(XCHUNK, w1Total - c0Pos));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        mte2InFl[0] = true;
    }
    DeinterleaveXYZ3DStream<DT_X>(s0, s1, s2, yRaw, patX, patY, patZ, M, 1024U);

    const uint32_t repM  = (M + 63U) >> 6;
    const uint32_t tailM = M & 63U;
    if (tailM != 0U) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        float r0 = s0[0], r1 = s1[0], r2v = s2[0];
        set_mask_norm();
        set_vector_mask(0ULL, ~((1ULL << tailM) - 1ULL));
        vector_dup(s0 + (M & ~63U), r0,  1, 1, 1, 8, 8);
        vector_dup(s1 + (M & ~63U), r1,  1, 1, 1, 8, 8);
        vector_dup(s2 + (M & ~63U), r2v, 1, 1, 1, 8, 8);
        set_vector_mask(~0ULL, ~0ULL);
        pipe_barrier(PIPE_V);
    }
    vcmin(redTmp + 0U,   s0, static_cast<uint8_t>(repM), 1U, 1U, 8U, ONLY_VALUE);
    vcmax(redTmp + 32U,  s0, static_cast<uint8_t>(repM), 1U, 1U, 8U, ONLY_VALUE);
    vcmin(redTmp + 64U,  s1, static_cast<uint8_t>(repM), 1U, 1U, 8U, ONLY_VALUE);
    vcmax(redTmp + 96U,  s1, static_cast<uint8_t>(repM), 1U, 1U, 8U, ONLY_VALUE);
    vcmin(redTmp + 128U, s2, static_cast<uint8_t>(repM), 1U, 1U, 8U, ONLY_VALUE);
    vcmax(redTmp + 160U, s2, static_cast<uint8_t>(repM), 1U, 1U, 8U, ONLY_VALUE);
    if (repM > 1U) {
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, (1ULL << repM) - 1ULL);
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
    float cellLo0  = gMin0 + sp0 * (static_cast<float>(static_cast<int32_t>(bx)) * 0.20f);
    float cellHi0  = gMin0 + sp0 * (static_cast<float>(static_cast<int32_t>(bx + 1U)) * 0.20f);
    float cellMid1 = 0.5f * (gMin1 + gMax1);
    float cellMid2 = 0.5f * (gMin2 + gMax2);

    const float rPad = rVal + 1.0e-5f * (rVal + 1.0f);
    uint32_t skipQ = 0U;

    for (;;) {
        if (skipQ > 0U) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            LoadRaw3DStream<DT_X>(yRaw, yGm, 0U, M);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            if (w1Total > 0U) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                const uint32_t c0Pos = w1StartC * XCHUNK;
                LoadRaw3DStream<DT_X>(xRaw[0], xGm, c0Pos, MinU32(XCHUNK, w1Total - c0Pos));
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                mte2InFl[0] = true;
            }
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            DeinterleaveXYZ3DStream<DT_X>(s0, s1, s2, yRaw, patX, patY, patZ, M, 1024U);
            set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
            vector_dup(reinterpret_cast<__ubuf__ int32_t *>(tmpOff), 0, 16U, 1U, 1U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }

        const uint8_t repM8 = static_cast<uint8_t>(repM);
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        if (bx == 0U) {
            vcmpvs_lt(mB0, s0, cellHi0, repM8, 1U, 1U, 1U, 8U);
        } else if (bx == 4U) {
            vcmpvs_ge(mB0, s0, cellLo0, repM8, 1U, 1U, 1U, 8U);
        } else {
            vcmpvs_ge(mB0, s0, cellLo0, repM8, 1U, 1U, 1U, 8U);
            vcmpvs_lt(mB1, s0, cellHi0, repM8, 1U, 1U, 1U, 8U);
        }
        if (by == 0U) vcmpvs_lt(mB2, s1, cellMid1, repM8, 1U, 1U, 1U, 8U);
        else          vcmpvs_ge(mB2, s1, cellMid1, repM8, 1U, 1U, 1U, 8U);
        if (bz == 0U) vcmpvs_lt(mB4, s2, cellMid2, repM8, 1U, 1U, 1U, 8U);
        else          vcmpvs_ge(mB4, s2, cellMid2, repM8, 1U, 1U, 1U, 8U);
        pipe_barrier(PIPE_V);
        if (bx > 0U && bx < 4U) {
            vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0),
                 reinterpret_cast<__ubuf__ uint16_t *>(mB1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0),
             reinterpret_cast<__ubuf__ uint16_t *>(mB2), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0),
             reinterpret_cast<__ubuf__ uint16_t *>(mB4), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(M));
        vreducev2(tmpOff, seqOff4, reinterpret_cast<__ubuf__ uint32_t *>(mB0), 1U, 1U, 0U, 8U, 0U);
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        const uint32_t totalInCell = static_cast<uint32_t>(get_rsvd_cnt());

        if (totalInCell <= skipQ) break;
        const uint32_t myCnt = MinU32(qCapEff, totalInCell - skipQ);
        const uint8_t  qRep  = static_cast<uint8_t>((myCnt + 63U) >> 6);

        vgather(reinterpret_cast<__ubuf__ uint32_t *>(qX), tmpOff + skipQ, s0BaseU, 8U, qRep);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(qY), tmpOff + skipQ, s1BaseU, 8U, qRep);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(qZ), tmpOff + skipQ, s2BaseU, 8U, qRep);
        vshr(qIdx, tmpOff + skipQ, 2U, qRep, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);

        if (myCnt <= 64U) {
            const uint64_t qMask = (myCnt == 64U) ? ~0ULL : ((1ULL << myCnt) - 1ULL);
            set_vector_mask(0ULL, qMask);
            vcmin(redTmp + 0U,   qX, 1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmax(redTmp + 32U,  qX, 1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmin(redTmp + 64U,  qY, 1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmax(redTmp + 96U,  qY, 1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmin(redTmp + 128U, qZ, 1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmax(redTmp + 160U, qZ, 1U, 1U, 1U, 8U, ONLY_VALUE);
            set_vector_mask(~0ULL, ~0ULL);
        } else {
            const uint32_t tailQ = myCnt & 63U;
            if (tailQ != 0U) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                float q0 = qX[0], q1 = qY[0], q2 = qZ[0];
                set_vector_mask(0ULL, ~((1ULL << tailQ) - 1ULL));
                vector_dup(qX + 64U, q0, 1U, 1U, 1U, 8U, 8U);
                vector_dup(qY + 64U, q1, 1U, 1U, 1U, 8U, 8U);
                vector_dup(qZ + 64U, q2, 1U, 1U, 1U, 8U, 8U);
                set_vector_mask(~0ULL, ~0ULL);
                pipe_barrier(PIPE_V);
            }
            vcmin(redTmp + 0U,   qX, 2U, 1U, 1U, 8U, ONLY_VALUE);
            vcmax(redTmp + 32U,  qX, 2U, 1U, 1U, 8U, ONLY_VALUE);
            vcmin(redTmp + 64U,  qY, 2U, 1U, 1U, 8U, ONLY_VALUE);
            vcmax(redTmp + 96U,  qY, 2U, 1U, 1U, 8U, ONLY_VALUE);
            vcmin(redTmp + 128U, qZ, 2U, 1U, 1U, 8U, ONLY_VALUE);
            vcmax(redTmp + 160U, qZ, 2U, 1U, 1U, 8U, ONLY_VALUE);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 3ULL);
            vcmin(redTmp + 0U,   redTmp + 0U,   1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmax(redTmp + 32U,  redTmp + 32U,  1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmin(redTmp + 64U,  redTmp + 64U,  1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmax(redTmp + 96U,  redTmp + 96U,  1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmin(redTmp + 128U, redTmp + 128U, 1U, 1U, 1U, 8U, ONLY_VALUE);
            vcmax(redTmp + 160U, redTmp + 160U, 1U, 1U, 1U, 8U, ONLY_VALUE);
            set_vector_mask(~0ULL, ~0ULL);
        }
        vector_dup(resLoc, static_cast<int32_t>(-1), static_cast<uint8_t>((myCnt * padK + 63U) >> 6), 1U, 1U, 8U, 8U);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

        const float mn0Init = redTmp[0],   mx0Init = redTmp[32];
        const float yMinQ   = redTmp[64],  yMaxQ   = redTmp[96];
        const float zMinQ   = redTmp[128], zMaxQ   = redTmp[160];
        float xLoW = mn0Init - rPad, xHiW = mx0Init + rPad;
        float yLoW = yMinQ   - rPad, yHiW = yMaxQ   + rPad;
        float zLoW = zMinQ   - rPad, zHiW = zMaxQ   + rPad;
        float yMidQ = 0.5f * (yMinQ + yMaxQ);
        const float dzQ = zMaxQ - zMinQ;
        float z1Q = zMinQ + dzQ * 0.33333334f;
        float z2Q = zMinQ + dzQ * 0.66666669f;
        float farVal = (rVal < 1.0e17f) ? ((mn0Init > 0.0f) ? -1.0e18f : 1.0e18f) : 3.4e38f;

        uint32_t aliveCnt = myCnt;
        uint8_t  fillS[Q_CAP];
        uint8_t  aliveQ[Q_CAP];
        for (uint32_t q = 0U; q < myCnt; ++q) { fillS[q] = 0U; aliveQ[q] = static_cast<uint8_t>(q); }
        bool didAnyEval  = false;
        uint32_t wCnt    = 0U;
        uint32_t xBuf    = 0U;
        bool seqFallback = false;
        uint32_t seqStartX = 0U;

        // =====================================================================
        // WAVE 1: 5 cyclic-staggered chunks X[0..10240) + UB rotate + 2Yx3Z B2
        // =====================================================================
        if (w1NumC > 0U && aliveCnt > 0U) {
            wCnt = 0U;
            uint32_t pivot = 0U;
            for (uint32_t step = 0U; step < w1NumC; ++step) {
                const uint32_t cIdx     = (w1StartC + step) % w1NumC;
                if (step > 0U && cIdx == 0U) pivot = wCnt;
                const uint32_t curXBase = cIdx * XCHUNK;
                const uint32_t xN       = MinU32(XCHUNK, w1Total - curXBase);
                const uint8_t  repX     = static_cast<uint8_t>((xN + 63U) >> 6);
                const uint32_t curBuf   = xBuf;

                if (mte2InFl[curBuf]) {
                    if (curBuf == 0U) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    else              wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                    mte2InFl[curBuf] = false;
                } else {
                    set_flag(PIPE_V, PIPE_MTE2, curBuf ? EVENT_ID1 : EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE2, curBuf ? EVENT_ID1 : EVENT_ID0);
                    LoadRaw3DStream<DT_X>(xRaw[curBuf], xGm, curXBase, xN);
                    set_flag(PIPE_MTE2, PIPE_V, curBuf ? EVENT_ID1 : EVENT_ID0);
                    wait_flag(PIPE_MTE2, PIPE_V, curBuf ? EVENT_ID1 : EVENT_ID0);
                }

                const uint32_t nxtBuf = curBuf ^ 1U;
                if (step + 1U < w1NumC) {
                    const uint32_t nxtCIdx = (w1StartC + step + 1U) % w1NumC;
                    const uint32_t nPos    = nxtCIdx * XCHUNK;
                    set_flag(PIPE_V, PIPE_MTE2, nxtBuf ? EVENT_ID1 : EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE2, nxtBuf ? EVENT_ID1 : EVENT_ID0);
                    LoadRaw3DStream<DT_X>(xRaw[nxtBuf], xGm, nPos, MinU32(XCHUNK, w1Total - nPos));
                    set_flag(PIPE_MTE2, PIPE_V, nxtBuf ? EVENT_ID1 : EVENT_ID0);
                    mte2InFl[nxtBuf] = true;
                }

                DeinterleaveXYZ3DStream<DT_X>(s0, s1, s2, xRaw[curBuf], patX, patY, patZ, xN, 2048U);

                set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                if (bx == 0U) {
                    vcmpvs_le(mB0, s0, xHiW, repX, 1U, 1U, 1U, 8U);
                } else if (bx == 4U) {
                    vcmpvs_ge(mB0, s0, xLoW, repX, 1U, 1U, 1U, 8U);
                } else {
                    vcmpvs_ge(mB0, s0, xLoW, repX, 1U, 1U, 1U, 8U);
                    vcmpvs_le(mB1, s0, xHiW, repX, 1U, 1U, 1U, 8U);
                }
                if (by == 0U) vcmpvs_le(mB2, s1, yHiW, repX, 1U, 1U, 1U, 8U);
                else          vcmpvs_ge(mB2, s1, yLoW, repX, 1U, 1U, 1U, 8U);
                if (bz == 0U) vcmpvs_le(mB4, s2, zHiW, repX, 1U, 1U, 1U, 8U);
                else          vcmpvs_ge(mB4, s2, zLoW, repX, 1U, 1U, 1U, 8U);
                pipe_barrier(PIPE_V);
                if (bx > 0U && bx < 4U) {
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0),
                         reinterpret_cast<__ubuf__ uint16_t *>(mB1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                    pipe_barrier(PIPE_V);
                }
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0),
                     reinterpret_cast<__ubuf__ uint16_t *>(mB2), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                pipe_barrier(PIPE_V);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0),
                     reinterpret_cast<__ubuf__ uint16_t *>(mB4), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                pipe_barrier(PIPE_V);

                set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(xN));
                vreducev2(tmpOff, seqOff4, reinterpret_cast<__ubuf__ uint32_t *>(mB0), 1U, 1U, 0U, 8U, 0U);
                set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                const uint32_t hitN = static_cast<uint32_t>(get_rsvd_cnt());

                if (wCnt + ((hitN + 7U) & ~7U) > WAVE1_CAP) {
                    seqFallback = true;
                    seqStartX   = 0U;
                    wCnt        = 0U;
                    break;
                }
                if (hitN > 0U) {
                    const uint8_t hRep = static_cast<uint8_t>((hitN + 63U) >> 6);
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX0 + wCnt), tmpOff, s0BaseU, 8U, hRep);
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX1 + wCnt), tmpOff, s1BaseU, 8U, hRep);
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX2 + wCnt), tmpOff, s2BaseU, 8U, hRep);
                    vshr(cXJ + wCnt, tmpOff, 2U, hRep, 1U, 1U, 8U, 8U, false);
                    pipe_barrier(PIPE_V);
                    vadds(reinterpret_cast<__ubuf__ int32_t *>(cXJ + wCnt),
                          reinterpret_cast<__ubuf__ int32_t *>(cXJ + wCnt),
                          static_cast<int32_t>(curXBase), hRep, 1U, 1U, 8U, 8U);
                    const uint32_t tail8 = hitN & 7U;
                    if (tail8 != 0U) {
                        pipe_barrier(PIPE_V);
                        const uint32_t padBlk = (wCnt + hitN) & ~7U;
                        const uint64_t padM   = ((1ULL << (8U - tail8)) - 1ULL) << tail8;
                        set_vector_mask(0ULL, padM);
                        vector_dup(cX0 + padBlk, farVal, 1U, 1U, 1U, 8U, 8U);
                        vector_dup(cX2 + padBlk, farVal, 1U, 1U, 1U, 8U, 8U);
                        set_vector_mask(~0ULL, ~0ULL);
                    }
                    pipe_barrier(PIPE_V);
                    wCnt = (wCnt + hitN + 7U) & ~7U;
                }
                xBuf = nxtBuf;
            }

            if (mte2InFl[0]) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); mte2InFl[0] = false; }
            if (mte2InFl[1]) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); mte2InFl[1] = false; }

            if (!seqFallback) {
                if (pivot > 0U && pivot < wCnt) {
                    const uint32_t lenLo  = wCnt - pivot;
                    const uint16_t blkLo  = static_cast<uint16_t>(lenLo >> 3);
                    const uint16_t blkHi  = static_cast<uint16_t>(pivot >> 3);
                    const uint16_t blkAll = static_cast<uint16_t>(wCnt >> 3);
                    __ubuf__ float    *rX0 = reinterpret_cast<__ubuf__ float    *>(ub + 24576U);
                    __ubuf__ float    *rX1 = reinterpret_cast<__ubuf__ float    *>(ub + 32768U);
                    __ubuf__ float    *rX2 = reinterpret_cast<__ubuf__ float    *>(ub + 40960U);
                    __ubuf__ uint32_t *rXJ = reinterpret_cast<__ubuf__ uint32_t *>(ub + 49152U);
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

                // Stage B2: 2(Y) x 3(Z) = 6 sub-cells (~8 Q x ~360 cands -> single-half vadds!)
                if (wCnt > 0U) {
                    const uint8_t  repW    = static_cast<uint8_t>((wCnt + 63U) >> 6);
                    const uint32_t nWordsW = (wCnt + 63U) >> 6;
                    const uint64_t tailW   = ((wCnt & 63U) == 0U) ? ~0ULL : ((1ULL << (wCnt & 63U)) - 1ULL);

                    float yhiM = yMidQ + rPad, yloM = yMidQ - rPad;
                    float z1hi = z1Q   + rPad, z1lo = z1Q   - rPad;
                    float z2hi = z2Q   + rPad, z2lo = z2Q   - rPad;

                    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                    vcmpvs_le(mB0, cX1, yhiM, repW, 1U, 1U, 1U, 8U); // cY0
                    vcmpvs_ge(mB1, cX1, yloM, repW, 1U, 1U, 1U, 8U); // cY1
                    vcmpvs_le(mB2, cX2, z1hi, repW, 1U, 1U, 1U, 8U); // cZ0
                    vcmpvs_ge(mB3, cX2, z1lo, repW, 1U, 1U, 1U, 8U); // cZ1_lo
                    vcmpvs_le(mB5, cX2, z2hi, repW, 1U, 1U, 1U, 8U); // cZ1_hi
                    vcmpvs_ge(mB4, cX2, z2lo, repW, 1U, 1U, 1U, 8U); // cZ2
                    pipe_barrier(PIPE_V);
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(mB3),
                         reinterpret_cast<__ubuf__ uint16_t *>(mB3),
                         reinterpret_cast<__ubuf__ uint16_t *>(mB5),
                         1U, 1U, 1U, 1U, 8U, 8U, 8U);
                    pipe_barrier(PIPE_V);

                    #pragma nounroll
                    for (uint32_t sy = 0U; sy < 2U; ++sy) {
                        __ubuf__ uint8_t *cYMask = (sy == 0U) ? mB0 : mB1;
                        #pragma nounroll
                        for (uint32_t sz = 0U; sz < 3U; ++sz) {
                            __ubuf__ uint8_t *cZMask = (sz == 0U) ? mB2 : ((sz == 1U) ? mB3 : mB4);
                            set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                            if (sy == 0U) vcmpvs_lt(mB5,  qY, yMidQ, qRep, 1U, 1U, 1U, 8U);
                            else          vcmpvs_ge(mB5,  qY, yMidQ, qRep, 1U, 1U, 1U, 8U);
                            if (sz == 0U) {
                                vcmpvs_lt(mSub, qZ, z1Q, qRep, 1U, 1U, 1U, 8U);
                            } else if (sz == 1U) {
                                vcmpvs_ge(mSub,    qZ, z1Q, qRep, 1U, 1U, 1U, 8U);
                                vcmpvs_lt(hitMask, qZ, z2Q, qRep, 1U, 1U, 1U, 8U);
                            } else {
                                vcmpvs_ge(mSub, qZ, z2Q, qRep, 1U, 1U, 1U, 8U);
                            }
                            pipe_barrier(PIPE_V);
                            if (sz == 1U) {
                                vand(reinterpret_cast<__ubuf__ uint16_t *>(mSub),
                                     reinterpret_cast<__ubuf__ uint16_t *>(mSub),
                                     reinterpret_cast<__ubuf__ uint16_t *>(hitMask),
                                     1U, 1U, 1U, 1U, 8U, 8U, 8U);
                                pipe_barrier(PIPE_V);
                            }
                            vand(reinterpret_cast<__ubuf__ uint16_t *>(mB5),
                                 reinterpret_cast<__ubuf__ uint16_t *>(mB5),
                                 reinterpret_cast<__ubuf__ uint16_t *>(mSub),
                                 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                            pipe_barrier(PIPE_V);
                            vand(reinterpret_cast<__ubuf__ uint16_t *>(mSub),
                                 reinterpret_cast<__ubuf__ uint16_t *>(cYMask),
                                 reinterpret_cast<__ubuf__ uint16_t *>(cZMask),
                                 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                            pipe_barrier(PIPE_V);

                            set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(myCnt));
                            vreducev2(tmpOff, seqOff4, reinterpret_cast<__ubuf__ uint32_t *>(mB5), 1U, 1U, 0U, 8U, 0U);
                            set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                            const uint32_t qn = static_cast<uint32_t>(get_rsvd_cnt());
                            if (qn == 0U) continue;

                            __ubuf__ const uint64_t *mSub64 = reinterpret_cast<__ubuf__ const uint64_t *>(mSub);
                            uint32_t zHitN = 0U;
                            for (uint32_t w = 0U; w + 1U < nWordsW; ++w) {
                                zHitN += static_cast<uint32_t>(bcnt1(mSub64[w]));
                            }
                            zHitN += static_cast<uint32_t>(bcnt1(mSub64[nWordsW - 1U] & tailW));
                            if (zHitN == 0U) continue;

                            const uint8_t sqRep = static_cast<uint8_t>((qn + 63U) >> 6);
                            vgather(reinterpret_cast<__ubuf__ uint32_t *>(sqX), tmpOff, qXBaseU, 8U, sqRep);
                            vgather(reinterpret_cast<__ubuf__ uint32_t *>(sqY), tmpOff, qYBaseU, 8U, sqRep);
                            vgather(reinterpret_cast<__ubuf__ uint32_t *>(sqZ), tmpOff, qZBaseU, 8U, sqRep);
                            vshr(sqLoc, tmpOff, 2U, sqRep, 1U, 1U, 8U, 8U, false);

                            didAnyEval = true;
                            if (zHitN <= Z_CAP) {
                                set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(wCnt));
                                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zX0), reinterpret_cast<__ubuf__ uint32_t *>(cX0), reinterpret_cast<__ubuf__ uint32_t *>(mSub), 1U, 1U, 0U, 8U, 0U);
                                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zX1), reinterpret_cast<__ubuf__ uint32_t *>(cX1), reinterpret_cast<__ubuf__ uint32_t *>(mSub), 1U, 1U, 0U, 8U, 0U);
                                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zX2), reinterpret_cast<__ubuf__ uint32_t *>(cX2), reinterpret_cast<__ubuf__ uint32_t *>(mSub), 1U, 1U, 0U, 8U, 0U);
                                vreducev2(zXJ, cXJ, reinterpret_cast<__ubuf__ uint32_t *>(mSub), 1U, 1U, 0U, 8U, 0U);
                                set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                                EvalZSlabSlice1024V5<DT_X>(qn, zHitN, maxNb, padK, padKBlks, kMask, ignoreSame, qIdx, r2Val, true, 0.0f,
                                                     sqX, sqY, sqZ, sqLoc, fillS,
                                                     zX0, zX1, zX2, zXJ, d2Buf, d2Buf, tmpA, tmpB, hitMask, qB0, qB1, qB2, resLoc);
                            } else {
                                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                                for (uint32_t cOff = 0U; cOff < wCnt; cOff += Z_CAP) {
                                    const uint32_t cLen = MinU32(Z_CAP, wCnt - cOff);
                                    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(cLen));
                                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zX0), reinterpret_cast<__ubuf__ uint32_t *>(cX0 + cOff), reinterpret_cast<__ubuf__ uint32_t *>(mSub + (cOff >> 3)), 1U, 1U, 0U, 8U, 0U);
                                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zX1), reinterpret_cast<__ubuf__ uint32_t *>(cX1 + cOff), reinterpret_cast<__ubuf__ uint32_t *>(mSub + (cOff >> 3)), 1U, 1U, 0U, 8U, 0U);
                                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(zX2), reinterpret_cast<__ubuf__ uint32_t *>(cX2 + cOff), reinterpret_cast<__ubuf__ uint32_t *>(mSub + (cOff >> 3)), 1U, 1U, 0U, 8U, 0U);
                                    vreducev2(zXJ, cXJ + cOff, reinterpret_cast<__ubuf__ uint32_t *>(mSub + (cOff >> 3)), 1U, 1U, 0U, 8U, 0U);
                                    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                                    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                                    const uint32_t subH = static_cast<uint32_t>(get_rsvd_cnt());
                                    if (subH == 0U) continue;
                                    EvalZSlabSlice1024V5<DT_X>(qn, subH, maxNb, padK, padKBlks, kMask, ignoreSame, qIdx, r2Val, false, 0.0f,
                                                         sqX, sqY, sqZ, sqLoc, fillS,
                                                         zX0, zX1, zX2, zXJ, d2Buf, d2Buf, tmpA, tmpB, hitMask, qB0, qB1, qB2, resLoc);
                                }
                            }
                        }
                    }
                }

                // =====================================================================
                // WAVE 2: 1-wave cyclic-staggered double-buffered scan for surviving boundary Qs!
                // =====================================================================
                if (w1Total < N) {
                    if (didAnyEval) {
                        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    }
                    uint32_t remAlive = 0U;
                    float nMin0 = 3.4e38f, nMax0 = -3.4e38f;
                    float nMin1 = 3.4e38f, nMax1 = -3.4e38f;
                    float nMin2 = 3.4e38f, nMax2 = -3.4e38f;
                    for (uint32_t q = 0U; q < myCnt; ++q) {
                        const uint32_t rOff = q * padK;
                        uint32_t f = 0U;
                        if (resLoc[rOff + (maxNb - 1U)] >= 0) {
                            f = maxNb;
                        } else {
                            while (f < maxNb && resLoc[rOff + f] >= 0) ++f;
                        }
                        fillS[q] = static_cast<uint8_t>(f);
                        if (f < maxNb) {
                            aliveQ[remAlive++] = static_cast<uint8_t>(q);
                            const float vx = qX[q], vy = qY[q], vz = qZ[q];
                            if (vx < nMin0) nMin0 = vx; if (vx > nMax0) nMax0 = vx;
                            if (vy < nMin1) nMin1 = vy; if (vy > nMax1) nMax1 = vy;
                            if (vz < nMin2) nMin2 = vz; if (vz > nMax2) nMax2 = vz;
                        }
                    }
                    aliveCnt = remAlive;
                    if (aliveCnt > 0U) {
                        xLoW = nMin0 - rPad; xHiW = nMax0 + rPad;
                        yLoW = nMin1 - rPad; yHiW = nMax1 + rPad;
                        zLoW = nMin2 - rPad; zHiW = nMax2 + rPad;

                        const uint32_t w2Total  = N - w1Total;
                        const uint32_t w2NumC   = (w2Total + XCHUNK - 1U) / XCHUNK;
                        const uint32_t w2StartC = (w2NumC > 1U) ? (bid % w2NumC) : 0U;

                        uint32_t wCnt2  = 0U;
                        uint32_t pivot2 = 0U;
                        xBuf = 0U;
                        {
                            const uint32_t c0Pos = w1Total + w2StartC * XCHUNK;
                            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                            LoadRaw3DStream<DT_X>(xRaw[0], xGm, c0Pos, MinU32(XCHUNK, N - c0Pos));
                            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                            mte2InFl[0] = true;
                        }

                        for (uint32_t step = 0U; step < w2NumC; ++step) {
                            const uint32_t cIdx     = (w2StartC + step) % w2NumC;
                            if (step > 0U && cIdx == 0U) pivot2 = wCnt2;
                            const uint32_t curXBase = w1Total + cIdx * XCHUNK;
                            const uint32_t xN       = MinU32(XCHUNK, N - curXBase);
                            const uint8_t  repX     = static_cast<uint8_t>((xN + 63U) >> 6);
                            const uint32_t curBuf   = xBuf;

                            if (curBuf == 0U) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                            else              wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                            mte2InFl[curBuf] = false;

                            const uint32_t nxtBuf = curBuf ^ 1U;
                            if (step + 1U < w2NumC) {
                                const uint32_t nxtCIdx = (w2StartC + step + 1U) % w2NumC;
                                const uint32_t nPos    = w1Total + nxtCIdx * XCHUNK;
                                set_flag(PIPE_V, PIPE_MTE2, nxtBuf ? EVENT_ID1 : EVENT_ID0);
                                wait_flag(PIPE_V, PIPE_MTE2, nxtBuf ? EVENT_ID1 : EVENT_ID0);
                                LoadRaw3DStream<DT_X>(xRaw[nxtBuf], xGm, nPos, MinU32(XCHUNK, N - nPos));
                                set_flag(PIPE_MTE2, PIPE_V, nxtBuf ? EVENT_ID1 : EVENT_ID0);
                                mte2InFl[nxtBuf] = true;
                            }

                            DeinterleaveXYZ3DStream<DT_X>(s0, s1, s2, xRaw[curBuf], patX, patY, patZ, xN, 2048U);

                            set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                            vcmpvs_ge(mB0, s0, xLoW, repX, 1U, 1U, 1U, 8U);
                            vcmpvs_le(mB1, s0, xHiW, repX, 1U, 1U, 1U, 8U);
                            vcmpvs_ge(mB2, s1, yLoW, repX, 1U, 1U, 1U, 8U);
                            vcmpvs_le(mB3, s1, yHiW, repX, 1U, 1U, 1U, 8U);
                            vcmpvs_ge(mB4, s2, zLoW, repX, 1U, 1U, 1U, 8U);
                            vcmpvs_le(mB5, s2, zHiW, repX, 1U, 1U, 1U, 8U);
                            pipe_barrier(PIPE_V);
                            vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                            vand(reinterpret_cast<__ubuf__ uint16_t *>(mB2), reinterpret_cast<__ubuf__ uint16_t *>(mB2), reinterpret_cast<__ubuf__ uint16_t *>(mB3), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                            vand(reinterpret_cast<__ubuf__ uint16_t *>(mB4), reinterpret_cast<__ubuf__ uint16_t *>(mB4), reinterpret_cast<__ubuf__ uint16_t *>(mB5), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                            pipe_barrier(PIPE_V);
                            vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB2), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                            pipe_barrier(PIPE_V);
                            vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB4), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                            pipe_barrier(PIPE_V);

                            set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(xN));
                            vreducev2(tmpOff, seqOff4, reinterpret_cast<__ubuf__ uint32_t *>(mB0), 1U, 1U, 0U, 8U, 0U);
                            set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                            set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                            const uint32_t hitN = static_cast<uint32_t>(get_rsvd_cnt());

                            if (wCnt2 + ((hitN + 7U) & ~7U) > WAVE1_CAP) {
                                seqFallback = true;
                                seqStartX   = w1Total;
                                wCnt2       = 0U;
                                break;
                            }
                            if (hitN > 0U) {
                                const uint8_t hRep = static_cast<uint8_t>((hitN + 63U) >> 6);
                                vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX0 + wCnt2), tmpOff, s0BaseU, 8U, hRep);
                                vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX1 + wCnt2), tmpOff, s1BaseU, 8U, hRep);
                                vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX2 + wCnt2), tmpOff, s2BaseU, 8U, hRep);
                                vshr(cXJ + wCnt2, tmpOff, 2U, hRep, 1U, 1U, 8U, 8U, false);
                                pipe_barrier(PIPE_V);
                                vadds(reinterpret_cast<__ubuf__ int32_t *>(cXJ + wCnt2),
                                      reinterpret_cast<__ubuf__ int32_t *>(cXJ + wCnt2),
                                      static_cast<int32_t>(curXBase), hRep, 1U, 1U, 8U, 8U);
                                const uint32_t tail8 = hitN & 7U;
                                if (tail8 != 0U) {
                                    pipe_barrier(PIPE_V);
                                    const uint32_t padBlk = (wCnt2 + hitN) & ~7U;
                                    const uint64_t padM   = ((1ULL << (8U - tail8)) - 1ULL) << tail8;
                                    set_vector_mask(0ULL, padM);
                                    vector_dup(cX0 + padBlk, farVal, 1U, 1U, 1U, 8U, 8U);
                                    vector_dup(cX2 + padBlk, farVal, 1U, 1U, 1U, 8U, 8U);
                                    set_vector_mask(~0ULL, ~0ULL);
                                }
                                pipe_barrier(PIPE_V);
                                wCnt2 = (wCnt2 + hitN + 7U) & ~7U;
                            }
                            xBuf = nxtBuf;
                        }

                        if (mte2InFl[0]) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); mte2InFl[0] = false; }
                        if (mte2InFl[1]) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); mte2InFl[1] = false; }

                        if (!seqFallback && wCnt2 > 0U) {
                            if (pivot2 > 0U && pivot2 < wCnt2) {
                                const uint32_t lenLo  = wCnt2 - pivot2;
                                const uint16_t blkLo  = static_cast<uint16_t>(lenLo >> 3);
                                const uint16_t blkHi  = static_cast<uint16_t>(pivot2 >> 3);
                                const uint16_t blkAll = static_cast<uint16_t>(wCnt2 >> 3);
                                __ubuf__ float    *rX0 = reinterpret_cast<__ubuf__ float    *>(ub + 24576U);
                                __ubuf__ float    *rX1 = reinterpret_cast<__ubuf__ float    *>(ub + 32768U);
                                __ubuf__ float    *rX2 = reinterpret_cast<__ubuf__ float    *>(ub + 40960U);
                                __ubuf__ uint32_t *rXJ = reinterpret_cast<__ubuf__ uint32_t *>(ub + 49152U);
                                copy_ubuf_to_ubuf(rX0,         cX0 + pivot2, 0, 1U, blkLo, 0U, 0U);
                                copy_ubuf_to_ubuf(rX0 + lenLo, cX0,          0, 1U, blkHi, 0U, 0U);
                                copy_ubuf_to_ubuf(rX1,         cX1 + pivot2, 0, 1U, blkLo, 0U, 0U);
                                copy_ubuf_to_ubuf(rX1 + lenLo, cX1,          0, 1U, blkHi, 0U, 0U);
                                copy_ubuf_to_ubuf(rX2,         cX2 + pivot2, 0, 1U, blkLo, 0U, 0U);
                                copy_ubuf_to_ubuf(rX2 + lenLo, cX2,          0, 1U, blkHi, 0U, 0U);
                                copy_ubuf_to_ubuf(rXJ,         cXJ + pivot2, 0, 1U, blkLo, 0U, 0U);
                                copy_ubuf_to_ubuf(rXJ + lenLo, cXJ,          0, 1U, blkHi, 0U, 0U);
                                pipe_barrier(PIPE_V);
                                copy_ubuf_to_ubuf(cX0, rX0, 0, 1U, blkAll, 0U, 0U);
                                copy_ubuf_to_ubuf(cX1, rX1, 0, 1U, blkAll, 0U, 0U);
                                copy_ubuf_to_ubuf(cX2, rX2, 0, 1U, blkAll, 0U, 0U);
                                copy_ubuf_to_ubuf(cXJ, rXJ, 0, 1U, blkAll, 0U, 0U);
                                pipe_barrier(PIPE_V);
                            }
                            for (uint32_t i = 0U; i < aliveCnt; ++i) {
                                const uint32_t ql = static_cast<uint32_t>(aliveQ[i]);
                                sqX[i] = qX[ql]; sqY[i] = qY[ql]; sqZ[i] = qZ[ql]; sqLoc[i] = ql;
                            }
                            set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                            for (uint32_t zOff = 0U; zOff < wCnt2; zOff += Z_CAP) {
                                const uint32_t zN = MinU32(Z_CAP, wCnt2 - zOff);
                                EvalZSlabSlice1024V5<DT_X>(aliveCnt, zN, maxNb, padK, padKBlks, kMask, ignoreSame, qIdx, r2Val, false, 0.0f,
                                                     sqX, sqY, sqZ, sqLoc, fillS,
                                                     cX0 + zOff, cX1 + zOff, cX2 + zOff, cXJ + zOff,
                                                     d2Buf, d2Buf, tmpA, tmpB, hitMask, qB0, qB1, qB2, resLoc);
                            }
                        }
                    }
                }
            }
        }

        // Exact sequential fallback if candidate buffer ever overflowed (dense adversarial inputs)
        if (seqFallback) {
            if (mte2InFl[0]) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); mte2InFl[0] = false; }
            if (mte2InFl[1]) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); mte2InFl[1] = false; }
            uint32_t xPos = seqStartX;
            uint32_t carryHitN = 0U, carryHPos = 0U, carryXPos = 0U;
            bool hasCarry = false;
            wCnt = 0U;
            while (aliveCnt > 0U && (xPos < N || hasCarry || wCnt > 0U)) {
                while (wCnt < WAVE1_CAP && (hasCarry || xPos < N)) {
                    uint32_t hitN, hPos, curXBase;
                    if (hasCarry) {
                        hitN = carryHitN; hPos = carryHPos; curXBase = carryXPos; hasCarry = false;
                        const uint32_t cN   = MinU32(XCHUNK, N - curXBase);
                        const uint8_t  repC = static_cast<uint8_t>((cN + 63U) >> 6);
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                        LoadRaw3DStream<DT_X>(xRaw[0], xGm, curXBase, cN);
                        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                        DeinterleaveXYZ3DStream<DT_X>(s0, s1, s2, xRaw[0], patX, patY, patZ, cN, 2048U);
                        set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                        vcmpvs_ge(mB0, s0, xLoW, repC, 1U, 1U, 1U, 8U);
                        vcmpvs_le(mB1, s0, xHiW, repC, 1U, 1U, 1U, 8U);
                        vcmpvs_ge(mB2, s1, yLoW, repC, 1U, 1U, 1U, 8U);
                        vcmpvs_le(mB3, s1, yHiW, repC, 1U, 1U, 1U, 8U);
                        vcmpvs_ge(mB4, s2, zLoW, repC, 1U, 1U, 1U, 8U);
                        vcmpvs_le(mB5, s2, zHiW, repC, 1U, 1U, 1U, 8U);
                        pipe_barrier(PIPE_V);
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(mB2), reinterpret_cast<__ubuf__ uint16_t *>(mB2), reinterpret_cast<__ubuf__ uint16_t *>(mB3), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(mB4), reinterpret_cast<__ubuf__ uint16_t *>(mB4), reinterpret_cast<__ubuf__ uint16_t *>(mB5), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                        pipe_barrier(PIPE_V);
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB2), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                        pipe_barrier(PIPE_V);
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB4), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                        pipe_barrier(PIPE_V);
                        set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(cN));
                        vreducev2(tmpOff, seqOff4, reinterpret_cast<__ubuf__ uint32_t *>(mB0), 1U, 1U, 0U, 8U, 0U);
                        set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                        pipe_barrier(PIPE_V);
                    } else {
                        const uint32_t xN   = MinU32(XCHUNK, N - xPos);
                        const uint8_t  repX = static_cast<uint8_t>((xN + 63U) >> 6);
                        curXBase = xPos;
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                        LoadRaw3DStream<DT_X>(xRaw[0], xGm, xPos, xN);
                        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                        DeinterleaveXYZ3DStream<DT_X>(s0, s1, s2, xRaw[0], patX, patY, patZ, xN, 2048U);
                        set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                        vcmpvs_ge(mB0, s0, xLoW, repX, 1U, 1U, 1U, 8U);
                        vcmpvs_le(mB1, s0, xHiW, repX, 1U, 1U, 1U, 8U);
                        vcmpvs_ge(mB2, s1, yLoW, repX, 1U, 1U, 1U, 8U);
                        vcmpvs_le(mB3, s1, yHiW, repX, 1U, 1U, 1U, 8U);
                        vcmpvs_ge(mB4, s2, zLoW, repX, 1U, 1U, 1U, 8U);
                        vcmpvs_le(mB5, s2, zHiW, repX, 1U, 1U, 1U, 8U);
                        pipe_barrier(PIPE_V);
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(mB2), reinterpret_cast<__ubuf__ uint16_t *>(mB2), reinterpret_cast<__ubuf__ uint16_t *>(mB3), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(mB4), reinterpret_cast<__ubuf__ uint16_t *>(mB4), reinterpret_cast<__ubuf__ uint16_t *>(mB5), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                        pipe_barrier(PIPE_V);
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB2), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                        pipe_barrier(PIPE_V);
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB0), reinterpret_cast<__ubuf__ uint16_t *>(mB4), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
                        pipe_barrier(PIPE_V);
                        set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(xN));
                        vreducev2(tmpOff, seqOff4, reinterpret_cast<__ubuf__ uint32_t *>(mB0), 1U, 1U, 0U, 8U, 0U);
                        set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                        hitN = static_cast<uint32_t>(get_rsvd_cnt());
                        hPos = 0U;
                        xPos += XCHUNK;
                    }
                    while (hPos < hitN && wCnt < WAVE1_CAP) {
                        const uint32_t room = MinU32(1024U, WAVE1_CAP - wCnt);
                        const uint32_t take = MinU32(hitN - hPos, room);
                        const uint8_t  hRep = static_cast<uint8_t>((take + 63U) >> 6);
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX0 + wCnt), tmpOff + hPos, s0BaseU, 8U, hRep);
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX1 + wCnt), tmpOff + hPos, s1BaseU, 8U, hRep);
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(cX2 + wCnt), tmpOff + hPos, s2BaseU, 8U, hRep);
                        vshr(cXJ + wCnt, tmpOff + hPos, 2U, hRep, 1U, 1U, 8U, 8U, false);
                        pipe_barrier(PIPE_V);
                        vadds(reinterpret_cast<__ubuf__ int32_t *>(cXJ + wCnt),
                              reinterpret_cast<__ubuf__ int32_t *>(cXJ + wCnt),
                              static_cast<int32_t>(curXBase), hRep, 1U, 1U, 8U, 8U);
                        const uint32_t tail8 = take & 7U;
                        if (tail8 != 0U) {
                            pipe_barrier(PIPE_V);
                            const uint32_t padBlk = (wCnt + take) & ~7U;
                            const uint64_t padM   = ((1ULL << (8U - tail8)) - 1ULL) << tail8;
                            set_vector_mask(0ULL, padM);
                            vector_dup(cX0 + padBlk, farVal, 1U, 1U, 1U, 8U, 8U);
                            vector_dup(cX2 + padBlk, farVal, 1U, 1U, 1U, 8U, 8U);
                            set_vector_mask(~0ULL, ~0ULL);
                        }
                        pipe_barrier(PIPE_V);
                        wCnt = (wCnt + take + 7U) & ~7U;
                        hPos += take;
                    }
                    if (hPos < hitN) {
                        carryHitN = hitN; carryHPos = hPos; carryXPos = curXBase; hasCarry = true;
                    }
                }
                if (wCnt > 0U) {
                    const uint32_t zN0 = wCnt;
                    for (uint32_t qOff = 0U; qOff < aliveCnt; qOff += 64U) {
                        const uint32_t qn = MinU32(64U, aliveCnt - qOff);
                        for (uint32_t i = 0U; i < qn; ++i) {
                            const uint32_t ql = static_cast<uint32_t>(aliveQ[qOff + i]);
                            sqX[i] = qX[ql]; sqY[i] = qY[ql]; sqZ[i] = qZ[ql]; sqLoc[i] = ql;
                        }
                        set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                        for (uint32_t zOff = 0U; zOff < zN0; zOff += Z_CAP) {
                            const uint32_t zN = MinU32(Z_CAP, zN0 - zOff);
                            EvalZSlabSlice1024V5<DT_X>(qn, zN, maxNb, padK, padKBlks, kMask, ignoreSame, qIdx, r2Val, false, 0.0f,
                                                 sqX, sqY, sqZ, sqLoc, fillS,
                                                 cX0 + zOff, cX1 + zOff, cX2 + zOff, cXJ + zOff,
                                                 d2Buf, d2Buf, tmpA, tmpB, hitMask, qB0, qB1, qB2, resLoc);
                        }
                    }
                    wCnt = 0U;
                    uint32_t remA = 0U;
                    for (uint32_t q = 0U; q < myCnt; ++q) {
                        if (fillS[q] < maxNb) aliveQ[remA++] = static_cast<uint8_t>(q);
                    }
                    aliveCnt = remA;
                }
            }
        }

        if (mte2InFl[0]) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); mte2InFl[0] = false; }
        if (mte2InFl[1]) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); mte2InFl[1] = false; }

        // ---------------------------------------------------------------------
        // Stage C: Pure-Vector resRow0 + int32->int64 + MTE3!
        // ---------------------------------------------------------------------
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        const uint8_t repBAll = static_cast<uint8_t>((myCnt + 7U) >> 3);
        const uint8_t repPAll = static_cast<uint8_t>((myCnt * padK + 63U) >> 6);
        const uint8_t repS64  = static_cast<uint8_t>((myCnt * padK + 31U) >> 5);

        if (padK == 8U) {
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(resRow0), qIdx, 1, 8, repBAll);
        } else if (padK == 16U) {
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(resRow0),      qIdx, 2, 16, repBAll);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(resRow0 + 8U), qIdx, 2, 16, repBAll);
        } else {
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(resRow0),       qIdx, 4, 32, repBAll);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(resRow0 + 8U),  qIdx, 4, 32, repBAll);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(resRow0 + 16U), qIdx, 4, 32, repBAll);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(resRow0 + 24U), qIdx, 4, 32, repBAll);
        }
        vmins(hiBufC, resLoc, static_cast<int32_t>(0), repPAll, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vor(reinterpret_cast<__ubuf__ int16_t *>(resRow0),
            reinterpret_cast<__ubuf__ int16_t *>(resRow0),
            reinterpret_cast<__ubuf__ int16_t *>(hiBufC), repPAll, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_s322s64(out64_0, resRow0, repS64, 1, 1, 8, 4);
        vconv_s322s64(out64_1, resLoc,  repS64, 1, 1, 8, 4);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        if ((maxNb & 3U) == 0U) {
            const uint16_t blk32 = static_cast<uint16_t>(maxNb >> 2);
            for (uint32_t i = 0U; i < myCnt; ++i) {
                const uint64_t gmSlot = static_cast<uint64_t>(qIdx[i]) * static_cast<uint64_t>(maxNb);
                copy_ubuf_to_gm(outRow0 + gmSlot, out64_0 + i * padK, 0, 1, blk32, 0, 0);
                copy_ubuf_to_gm(outRow1 + gmSlot, out64_1 + i * padK, 0, 1, blk32, 0, 0);
            }
        } else {
            const uint32_t bytesPerQ = maxNb * 8U;
            for (uint32_t i = 0U; i < myCnt; ++i) {
                const uint64_t gmSlot = static_cast<uint64_t>(qIdx[i]) * static_cast<uint64_t>(maxNb);
                copy_ubuf_to_gm_align_b8(outRow0 + gmSlot, out64_0 + i * padK, 0, 1, bytesPerQ, 0, 0, 0, 0);
                copy_ubuf_to_gm_align_b8(outRow1 + gmSlot, out64_1 + i * padK, 0, 1, bytesPerQ, 0, 0, 0, 0);
            }
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);

        if (totalInCell <= skipQ + myCnt) break;
        skipQ += myCnt;
    }

    if (mte2InFl[0]) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); mte2InFl[0] = false; }
    if (mte2InFl[1]) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); mte2InFl[1] = false; }
}

#include "radius_grid_3d_k8.h"
#include "radius_grid_3d_k16.h"
#include "radius_grid_2d_k4.h"
#include "radius_zero_r.h"
#include "radius_resident_3d_gen_f16.h"
#include "radius_resident_mb_3d_f16.h"
#include "radius_resident_3d_f16.h"
#include "radius_resident_2d_f16.h"
} // namespace

template <typename DT_X, uint32_t MODE>
__global__ __aicore__ void radius(
    GM_ADDR x, GM_ADDR y, GM_ADDR ptr_x, GM_ADDR ptr_y,
    GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(RadiusTilingData);
#ifdef __DAV_C220_VEC__
    const __gm__ RadiusTilingData *t = reinterpret_cast<const __gm__ RadiusTilingData *>(tiling);
    if constexpr (MODE == 12U) {
        (void)x; (void)y; (void)ptr_x; (void)ptr_y; (void)workspace;
        const uint32_t M        = t->M;
        const uint32_t maxNb    = t->maxNb;
        const uint32_t numCores = t->numCores;
        const uint32_t bid      = static_cast<uint32_t>(AscendC::GetBlockIdx());
        const uint64_t E        = static_cast<uint64_t>(M) * static_cast<uint64_t>(maxNb);
        __gm__ int64_t *outRow0 = reinterpret_cast<__gm__ int64_t *>(out);
        RunZeroRadiusFill(outRow0, outRow0 + E, E, bid, numCores);
        return;
    }
    if constexpr (MODE == 13U) {
        (void)ptr_x; (void)ptr_y; (void)workspace;
        const uint32_t N        = t->N;
        const uint32_t M        = t->M;
        const uint32_t maxNb    = t->maxNb;
        const uint32_t numCores = t->numCores;
        const uint32_t qUnit    = t->pad0 & 0xFFFFU;
        const float    r2Val    = t->r2;
        const uint32_t bid      = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (bid < numCores && M > 0U && maxNb > 0U) {
            const uint32_t numUnits = (M + qUnit - 1U) / qUnit;
            const uint32_t baseU    = numUnits / numCores;
            const uint32_t remU     = numUnits - baseU * numCores;
            const uint32_t u0       = bid * baseU + (bid < remU ? bid : remU);
            const uint32_t u1       = u0 + baseU + (bid < remU ? 1U : 0U);
            const uint32_t myY0     = MinU32(M, u0 * qUnit);
            const uint32_t myY1     = MinU32(M, u1 * qUnit);
            const uint32_t myCnt    = (myY1 > myY0) ? (myY1 - myY0) : 0U;
            const uint64_t E        = static_cast<uint64_t>(M) * static_cast<uint64_t>(maxNb);
            __gm__ int64_t *outRow0 = reinterpret_cast<__gm__ int64_t *>(out);
            RunResident3DF16Gen<DT_X>(reinterpret_cast<const __gm__ DT_X *>(x),
                                      reinterpret_cast<const __gm__ DT_X *>(y),
                                      outRow0, outRow0 + E,
                                      N, maxNb, t->ignoreSame, myY0, myCnt, r2Val);
        }
        return;
    }
    if constexpr (MODE == 14U) {
        (void)workspace;
        const uint32_t N          = t->N;
        const uint32_t M          = t->M;
        const uint32_t D          = t->D;
        const uint32_t B          = t->B;
        const uint32_t maxNb      = t->maxNb;
        const uint32_t ignoreSame = t->ignoreSame;
        const float    rVal       = t->r;
        const float    r2Val      = t->r2;
        const uint32_t bid        = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (bid < 40U && M > 0U && maxNb > 0U) {
            const uint64_t E        = static_cast<uint64_t>(M) * static_cast<uint64_t>(maxNb);
            __gm__ int64_t *outRow0 = reinterpret_cast<__gm__ int64_t *>(out);
            RunResidentMB3DF16<DT_X>(reinterpret_cast<const __gm__ DT_X *>(x),
                                     reinterpret_cast<const __gm__ DT_X *>(y),
                                     reinterpret_cast<const __gm__ int64_t *>(ptr_x),
                                     reinterpret_cast<const __gm__ int64_t *>(ptr_y),
                                     outRow0, outRow0 + E,
                                     N, M, D, B, maxNb, ignoreSame, bid, rVal, r2Val);
        }
        return;
    }
    if constexpr (MODE == 10U) {
        if constexpr (sizeof(DT_X) == 2U) {
            const uint32_t bid   = static_cast<uint32_t>(AscendC::GetBlockIdx());
            const uint64_t t64   = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
            const uint32_t lo    = static_cast<uint32_t>(t64);
            union { uint32_t u; float f; } r2u;
            r2u.u = static_cast<uint32_t>(t64 >> 32);
            const uint32_t N     = lo & 0x1FFU;
            const uint32_t M     = (lo >> 9) & 0x1FFU;
            const uint32_t baseQ = (lo >> 18) & 0x3FU;
            const uint32_t remQ  = (lo >> 24) & 0x3FU;
            const uint32_t myY0  = bid * baseQ + (bid < remQ ? bid : remQ);
            const uint32_t myCnt = baseQ + (bid < remQ ? 1U : 0U);
            if (myCnt > 0U) {
                __gm__ int64_t *outRow0 = reinterpret_cast<__gm__ int64_t *>(out);
                __gm__ int64_t *outRow1 = outRow0 + static_cast<uint64_t>(M) * 16ULL;
                RunResident3DF16K16(reinterpret_cast<const __gm__ half *>(x),
                                  reinterpret_cast<const __gm__ half *>(y),
                                  outRow0, outRow1, N, myY0, myCnt, r2u.f);
            }
        }
        return;
    }
    if constexpr (MODE == 4U) {
        if constexpr (sizeof(DT_X) == 4U) {
            const uint32_t bid   = static_cast<uint32_t>(AscendC::GetBlockIdx());
            const uint64_t t64   = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
            const uint32_t lo    = static_cast<uint32_t>(t64);
            union { uint32_t u; float f; } r2u;
            r2u.u = static_cast<uint32_t>(t64 >> 32);
            const uint32_t N     = lo & 0x1FFU;
            const uint32_t M     = (lo >> 9) & 0x1FFU;
            const uint32_t baseQ = (lo >> 18) & 0x3FU;
            const uint32_t remQ  = (lo >> 24) & 0x3FU;
            const uint32_t myY0  = bid * baseQ + (bid < remQ ? bid : remQ);
            const uint32_t myCnt = baseQ + (bid < remQ ? 1U : 0U);
            if (myCnt > 0U) {
                __gm__ int64_t *outRow0 = reinterpret_cast<__gm__ int64_t *>(out);
                __gm__ int64_t *outRow1 = outRow0 + static_cast<uint64_t>(M) * 16ULL;
                RunResident3DF32K16(reinterpret_cast<const __gm__ float *>(x),
                                    reinterpret_cast<const __gm__ float *>(y),
                                    outRow0, outRow1, N, myY0, myCnt, r2u.f);
            }
        }
        return;
    }
    if constexpr (MODE == 11U) {
        if constexpr (sizeof(DT_X) == 2U) {
            const uint32_t bid   = static_cast<uint32_t>(AscendC::GetBlockIdx());
            const uint64_t t64   = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
            const uint32_t lo    = static_cast<uint32_t>(t64);
            union { uint32_t u; float f; } r2u;
            r2u.u = static_cast<uint32_t>(t64 >> 32);
            const uint32_t N     = lo & 0x1FFU;
            const uint32_t M     = (lo >> 9) & 0x1FFU;
            const uint32_t baseQ = (lo >> 18) & 0x3FU;
            const uint32_t remQ  = (lo >> 24) & 0x3FU;
            const uint32_t myY0  = bid * baseQ + (bid < remQ ? bid : remQ);
            const uint32_t myCnt = baseQ + (bid < remQ ? 1U : 0U);
            if (myCnt > 0U) {
                __gm__ int64_t *outRow0 = reinterpret_cast<__gm__ int64_t *>(out);
                __gm__ int64_t *outRow1 = outRow0 + static_cast<uint64_t>(M);
                RunResident2DF16B2K1(reinterpret_cast<const __gm__ half *>(x),
                                  reinterpret_cast<const __gm__ half *>(y),
                                  reinterpret_cast<const __gm__ int64_t *>(ptr_x),
                                  reinterpret_cast<const __gm__ int64_t *>(ptr_y),
                                  outRow0, outRow1, N, myY0, myCnt, r2u.f);
            }
        }
        return;
    }
    if constexpr (MODE == 5U) {
        if constexpr (sizeof(DT_X) == 4U) {
            const uint32_t bid   = static_cast<uint32_t>(AscendC::GetBlockIdx());
            const uint64_t t64   = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
            const uint32_t lo    = static_cast<uint32_t>(t64);
            union { uint32_t u; float f; } r2u;
            r2u.u = static_cast<uint32_t>(t64 >> 32);
            const uint32_t N     = lo & 0x1FFU;
            const uint32_t M     = (lo >> 9) & 0x1FFU;
            const uint32_t baseQ = (lo >> 18) & 0x3FU;
            const uint32_t remQ  = (lo >> 24) & 0x3FU;
            const uint32_t myY0  = bid * baseQ + (bid < remQ ? bid : remQ);
            const uint32_t myCnt = baseQ + (bid < remQ ? 1U : 0U);
            if (myCnt > 0U) {
                __gm__ int64_t *outRow0 = reinterpret_cast<__gm__ int64_t *>(out);
                __gm__ int64_t *outRow1 = outRow0 + static_cast<uint64_t>(M);
                RunResident2DF32B2K1(reinterpret_cast<const __gm__ float *>(x),
                                    reinterpret_cast<const __gm__ float *>(y),
                                    reinterpret_cast<const __gm__ int64_t *>(ptr_x),
                                    reinterpret_cast<const __gm__ int64_t *>(ptr_y),
                                    outRow0, outRow1, N, myY0, myCnt, r2u.f);
            }
        }
        return;
    }
    if constexpr (MODE == 9U) {
        (void)workspace;
        const uint32_t N        = t->N;
        const uint32_t M        = t->M;
        const uint32_t numCores = t->numCores;
        const uint32_t qUnit    = t->pad0 & 0xFFFFU;
        const float    rVal     = t->r;
        const float    r2Val    = t->r2;
        const uint32_t bid      = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (bid < numCores && M > 0U) {
            const uint32_t numUnits = (M + qUnit - 1U) / qUnit;
            const uint32_t baseU    = numUnits / numCores;
            const uint32_t remU     = numUnits - baseU * numCores;
            const uint32_t u0       = bid * baseU + (bid < remU ? bid : remU);
            const uint32_t u1       = u0 + baseU + (bid < remU ? 1U : 0U);
            const uint32_t myY0     = MinU32(M, u0 * qUnit);
            const uint32_t myY1     = MinU32(M, u1 * qUnit);
            const uint32_t myCnt    = (myY1 > myY0) ? (myY1 - myY0) : 0U;
            const uint64_t E = static_cast<uint64_t>(M) * 4ULL;
            __gm__ int64_t *outRow0 = reinterpret_cast<__gm__ int64_t *>(out);
            RunGridCompact2DK4<DT_X>(reinterpret_cast<const __gm__ DT_X *>(x),
                                     reinterpret_cast<const __gm__ DT_X *>(y),
                                     outRow0, outRow0 + E,
                                     reinterpret_cast<__gm__ uint8_t *>(workspace),
                                     N, myY0, myCnt, t->ignoreSame, bid, numCores, rVal, r2Val);
        }
        return;
    }
    if constexpr (MODE == 8U) {
        const uint32_t N   = t->N;
        const uint32_t M   = t->M;
        const float    rV  = t->r;
        const float    r2V = t->r2;
        const uint32_t bid = static_cast<uint32_t>(AscendC::GetBlockIdx());
        const uint32_t maxNb = t->maxNb;
        if (bid < 40U && M > 0U && maxNb > 0U) {
            const uint64_t E = static_cast<uint64_t>(M) * static_cast<uint64_t>(maxNb);
            __gm__ int64_t *outRow0 = reinterpret_cast<__gm__ int64_t *>(out);
            RunGridStream3DK16<DT_X>(reinterpret_cast<const __gm__ DT_X *>(x),
                                     reinterpret_cast<const __gm__ DT_X *>(y),
                                     outRow0, outRow0 + E,
                                     N, M, maxNb, t->ignoreSame, bid, rV, r2V);
        }
        return;
    }
    if constexpr (MODE == 7U) {
        const uint32_t N          = t->N;
        const uint32_t M          = t->M;
        const uint32_t ignoreSame = t->ignoreSame;
        const float    rVal       = t->r;
        const float    r2Val      = t->r2;
        const uint32_t bid        = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (bid < 40U && M > 0U) {
            const uint64_t E = static_cast<uint64_t>(M) * 8ULL;
            __gm__ int64_t *outRow0 = reinterpret_cast<__gm__ int64_t *>(out);
            RunGridStream3DK8<DT_X>(reinterpret_cast<const __gm__ DT_X *>(x),
                                    reinterpret_cast<const __gm__ DT_X *>(y),
                                    outRow0, outRow0 + E,
                                    N, M, ignoreSame, bid, rVal, r2Val);
        }
        return;
    }
    if constexpr (MODE == 6U) {
        const uint32_t N     = t->N;
        const uint32_t M     = t->M;
        const uint32_t maxNb = t->maxNb;
        float          rVal  = t->r;
        float          r2Val = t->r2;
        const uint32_t bid   = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (bid < 40U && M > 0U && maxNb > 0U) {
            const uint64_t E = static_cast<uint64_t>(M) * static_cast<uint64_t>(maxNb);
            __gm__ int64_t *outRow0 = reinterpret_cast<__gm__ int64_t *>(out);
            RunKdStream3D<DT_X>(reinterpret_cast<const __gm__ DT_X *>(x),
                                reinterpret_cast<const __gm__ DT_X *>(y),
                                outRow0, outRow0 + E,
                                N, M, maxNb, t->ignoreSame, bid, rVal, r2Val);
        }
        return;
    }
    const uint32_t N            = t->N;
    const uint32_t M            = t->M;
    const uint32_t D            = t->D;
    const uint32_t B            = t->B;
    const uint32_t maxNb        = t->maxNb;
    const uint32_t ignoreSame   = t->ignoreSame;
    const uint32_t numCores     = t->numCores;
    const uint32_t qUnit        = t->pad0 & 0xFFFFU;
    const uint32_t subMode      = (t->pad0 >> 16) & 0xFU;
    const bool     histDisjoint = ((t->pad0 >> 20) & 1U) != 0U;
    const bool     usePack32    = ((t->pad0 >> 21) & 1U) != 0U;
    const float rVal            = t->r;
    const float r2Val           = t->r2;

    const uint32_t bid = static_cast<uint32_t>(AscendC::GetBlockIdx());
    if (bid >= numCores || M == 0U || maxNb == 0U) return;

    const uint64_t E = static_cast<uint64_t>(M) * static_cast<uint64_t>(maxNb);
    __gm__ int64_t *outRow0 = reinterpret_cast<__gm__ int64_t *>(out);
    __gm__ int64_t *outRow1 = outRow0 + E;
    const __gm__ int64_t *ptrX = reinterpret_cast<const __gm__ int64_t *>(ptr_x);
    const __gm__ int64_t *ptrY = reinterpret_cast<const __gm__ int64_t *>(ptr_y);
    const __gm__ DT_X    *xGm  = reinterpret_cast<const __gm__ DT_X *>(x);
    const __gm__ DT_X    *yGm  = reinterpret_cast<const __gm__ DT_X *>(y);

    if constexpr (MODE == 1U) {
        (void)workspace;
        if (subMode == 4U) {
            RunMortonStream3D<DT_X>(xGm, yGm, outRow0, outRow1,
                                    reinterpret_cast<__gm__ uint8_t *>(GetSysWorkSpacePtr()),
                                    N, M, maxNb, ignoreSame, bid, numCores, qUnit, rVal, r2Val);
        } else {
            RunDualGridGeneral<DT_X>(xGm, yGm, ptrX, ptrY, outRow0, outRow1,
                                 reinterpret_cast<__gm__ uint8_t *>(GetSysWorkSpacePtr()), subMode, histDisjoint, usePack32,
                                 N, M, D, B, maxNb, ignoreSame, bid, numCores, qUnit, rVal, r2Val);
        }
    } else {
        (void)workspace;
        uint32_t baseU, remU;
        if constexpr (MODE == 0U) {
            baseU = (t->pad0 >> 16) & 0xFFU;
            remU  = (t->pad0 >> 24) & 0xFFU;
        } else {
            const uint32_t numUnits = (M + qUnit - 1U) / qUnit;
            baseU = numUnits / numCores;
            remU  = numUnits - baseU * numCores;
        }
        if constexpr (MODE == 3U) {
            if (subMode == 2U) {
                RunSpatialStream3D<DT_X>(xGm, yGm, outRow0, outRow1,
                                            N, M, maxNb, ignoreSame, bid, numCores, rVal, r2Val);
                return;
            }
        }
        const uint32_t u0    = bid * baseU + (bid < remU ? bid : remU);
        const uint32_t u1    = u0 + baseU + (bid < remU ? 1U : 0U);
        const uint32_t myY0  = MinU32(M, u0 * qUnit);
        const uint32_t myY1  = MinU32(M, u1 * qUnit);
        const uint32_t myCnt = (myY1 > myY0) ? (myY1 - myY0) : 0U;
        if (myCnt == 0U) return;

        if constexpr (MODE == 0U) {
            RunResidentGeneral<DT_X>(xGm, yGm, ptrX, ptrY, outRow0, outRow1,
                                  N, M, D, B, maxNb, ignoreSame, myY0, myY1, myCnt, rVal, r2Val);
        } else if constexpr (MODE == 3U) {
            if (subMode == 1U) {
                RunStream2DCompact<DT_X>(xGm, yGm, outRow0, outRow1, N, maxNb, ignoreSame, myY0, myCnt, rVal, r2Val);
            } else {
                RunStreamGeneral<DT_X>(xGm, yGm, ptrX, ptrY, outRow0, outRow1,
                                     N, M, D, B, maxNb, ignoreSame, myY0, myY1, myCnt, rVal, r2Val);
            }
        } else {
            RunVecMode<DT_X>(xGm, yGm, ptrX, ptrY, outRow0, outRow1,
                             N, M, D, B, maxNb, ignoreSame, myY0, myY1, myCnt, rVal, r2Val);
        }
    }
#else
    (void)x; (void)y; (void)ptr_x; (void)ptr_y; (void)out; (void)workspace; (void)tiling;
#endif
}
