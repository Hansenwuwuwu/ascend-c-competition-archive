// 2D Single-Batch Zero-Workspace Spatial-Grid Compaction Kernel (FP32, K=4)
#define GRID2D_G 5U
#define GRID2D_XCNT0 768U
#define GRID2D_PRE_XCNT 2048U
// =========================================================================
//   1. ZERO-CONFLICT 512B-staggered AoS cellX01 ([cellX0@0mod512, cellX1@256mod512]):
//      - qX0@256, qX1/jpTile16@0, packedHits16@256, mHitAll@0, tmp8A/B@128, allCellOff@256!
//   2. EARLY xRawPre MTE2 PREFETCH at ub+171008 (16KB, PRE=1024/1536/2048) issued BEFORE Phase 2:
//      - 100% hidden behind all 8.5us of Phase 2 -> ZERO exposed Pass 1+ MTE2 on critical core!
//   3. Stage A/C trim: keep sortedOff4 & extractOff alive across kernel (ub+187392..195584),
//      skip Stage A keyF32A negation (sort 35..0!), fuse scatter_vnchwconv_b16 Stage C+Flush!
// =========================================================================

#ifndef GRID2D_G
#define GRID2D_G 6U
#endif
#ifndef GRID2D_XCNT0
#define GRID2D_XCNT0 1024U
#endif
#ifndef GRID2D_PRE_XCNT
#define GRID2D_PRE_XCNT 1536U
#endif

__aicore__ static inline void HardwareSortPerm1024(
    uint32_t curN,
    __ubuf__ float *keyF32,
    __ubuf__ uint32_t *payloadOff,
    __ubuf__ uint32_t *extractOff,
    __ubuf__ float *propA,
    __ubuf__ float *propB,
    __ubuf__ uint32_t *permOff)
{
    const uint8_t repX = static_cast<uint8_t>((curN + 63U) >> 6);
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    const uint32_t tail = curN & 63U;
    if (tail != 0U) {
        set_vector_mask(0ULL, ~((1ULL << tail) - 1ULL));
        vector_dup(keyF32 + (curN & ~63U), -1.0e30f, 1, 1, 1, 8, 8);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    const uint32_t repXEnd = static_cast<uint32_t>(repX) * 64U;
    if (curN <= 512U) {
        if (repXEnd < 512U) {
            vector_dup(keyF32 + repXEnd, -1.0e30f, static_cast<uint8_t>((512U - repXEnd) >> 6), 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);

        vbitsort(propA, keyF32, payloadOff, 16);
        pipe_barrier(PIPE_V);

        __ubuf__ float *a1[4] = {propA, propA + 64U, propA + 128U, propA + 192U};
        vmrgsort4(propB, a1, 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48), 4ULL | (0xFULL << 8));
        pipe_barrier(PIPE_V);
        __ubuf__ float *a2[4] = {propB, propB + 256U, propB + 512U, propB + 768U};
        vmrgsort4(propA, a2, 128ULL | (128ULL << 16) | (128ULL << 32) | (128ULL << 48), 1ULL | (0xFULL << 8));
        pipe_barrier(PIPE_V);
    } else {
        if (repXEnd < 1024U) {
            vector_dup(keyF32 + repXEnd, -1.0e30f, static_cast<uint8_t>((1024U - repXEnd) >> 6), 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);

        vbitsort(propA, keyF32, payloadOff, 32);
        pipe_barrier(PIPE_V);

        __ubuf__ float *a1[4] = {propA, propA + 64U, propA + 128U, propA + 192U};
        vmrgsort4(propB, a1, 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48), 8ULL | (0xFULL << 8));
        pipe_barrier(PIPE_V);
        __ubuf__ float *a2[4] = {propB, propB + 256U, propB + 512U, propB + 768U};
        vmrgsort4(propA, a2, 128ULL | (128ULL << 16) | (128ULL << 32) | (128ULL << 48), 2ULL | (0xFULL << 8));
        pipe_barrier(PIPE_V);
    }

    const uint32_t propBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(propA));
    vgather(permOff, extractOff, propBaseU, 8, repX);
    pipe_barrier(PIPE_V);
}

template <typename DT_X>
__aicore__ static inline void LoadRaw2DK4(
    __ubuf__ float *dstRaw, const __gm__ DT_X *srcGm, uint32_t elemOff, uint32_t cnt)
{
    if constexpr (sizeof(DT_X) == 4U) {
        copy_gm_to_ubuf_align_b8(dstRaw, const_cast<__gm__ float *>(srcGm + static_cast<uint64_t>(elemOff) * 2ULL),
                                 0, 1, cnt * 8U, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ half *>(dstRaw),
                                 const_cast<__gm__ half *>(srcGm + static_cast<uint64_t>(elemOff) * 2ULL),
                                 0, 1, cnt * 4U, 0, 0, 0, 0);
    }
}

template <typename DT_X>
__aicore__ static inline void Deinterleave2DK4(
    __ubuf__ float *d0, __ubuf__ float *d1,
    __ubuf__ float *rawBuf, uint32_t cnt, uint32_t maxChunk)
{
    if constexpr (sizeof(DT_X) == 4U) {
        const uint8_t rep2 = static_cast<uint8_t>((cnt * 2U + 63U) >> 6);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(d0), reinterpret_cast<__ubuf__ uint32_t *>(rawBuf), reinterpret_cast<__ubuf__ uint32_t *>(rawBuf), rep2, 1, 1, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(d1), reinterpret_cast<__ubuf__ uint32_t *>(rawBuf), reinterpret_cast<__ubuf__ uint32_t *>(rawBuf), rep2, 1, 2, 8, 8);
    } else {
        // rawBuf has maxChunk*8 bytes: lower [0..maxChunk*4) holds FP16 AoS, upper [maxChunk*4..maxChunk*8) holds h0/h1.
        __ubuf__ half *rawH = reinterpret_cast<__ubuf__ half *>(rawBuf);
        __ubuf__ half *h0   = rawH + maxChunk * 2U;
        __ubuf__ half *h1   = h0 + maxChunk;
        const uint8_t repF = static_cast<uint8_t>((cnt + 63U) >> 6);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h0), reinterpret_cast<__ubuf__ uint16_t *>(rawH), reinterpret_cast<__ubuf__ uint16_t *>(rawH), repF, 1, 1, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(h1), reinterpret_cast<__ubuf__ uint16_t *>(rawH), reinterpret_cast<__ubuf__ uint16_t *>(rawH), repF, 1, 2, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f162f32(d0, h0, repF, 1, 1, 8, 4);
        vconv_f162f32(d1, h1, repF, 1, 1, 8, 4);
    }
}

template <typename DT_X>
__aicore__ static inline void RunGridCompact2DK4(
    const __gm__ DT_X *xGm, const __gm__ DT_X *yGm,
    __gm__ int64_t *outRow0, __gm__ int64_t *outRow1,
    __gm__ uint8_t *wsGm,
    uint32_t N, uint32_t myY0, uint32_t myCnt, uint32_t ignoreSame,
    uint32_t bid, uint32_t numCores,
    float rVal, float r2Val)
{
    (void)wsGm;
    (void)bid;
    (void)numCores;
    if (myCnt == 0U) return;


    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    constexpr uint32_t G_MAX    = GRID2D_G;
    constexpr uint32_t X0_MAX   = GRID2D_XCNT0;
    constexpr uint32_t PRE_XMAX = GRID2D_PRE_XCNT;

    // Permanent buffers [0 .. 20480) = 20KB
    __ubuf__ float    *sNy0        = reinterpret_cast<__ubuf__ float *>(ub + 0U);         // 4KB
    __ubuf__ float    *sNy1        = reinterpret_cast<__ubuf__ float *>(ub + 4096U);      // 4KB
    __ubuf__ uint16_t *sYBkt16     = reinterpret_cast<__ubuf__ uint16_t *>(ub + 8192U);   // 2KB
    __ubuf__ uint32_t *permOff     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 10240U);  // 4KB
    __ubuf__ uint32_t *qSeqP1      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 14336U);  // 4KB
    __ubuf__ uint32_t *rleStarts   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 18432U);  // 1KB
    __ubuf__ uint32_t *runCid      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 19456U);  // 1KB (ends 20480 = 0 mod 512)

    // 512B-staggered AoS cellX01 [20480 .. 38912) = 18KB: cellX0[c]@0mod512, cellX1[c]@256mod512!
    __ubuf__ float    *cellX01     = reinterpret_cast<__ubuf__ float *>(ub + 20480U);     // 36*512B = 18432B (0 mod 512)
    __ubuf__ int16_t  *cellJP      = reinterpret_cast<__ubuf__ int16_t *>(ub + 38912U);   // 36*256B = 9216B (ends 48128)

    // SoA result columns uint16_t [48128 .. 56320) = 8KB
    __ubuf__ uint16_t *resCol0     = reinterpret_cast<__ubuf__ uint16_t *>(ub + 48128U);  // 2KB
    __ubuf__ uint16_t *resCol1     = reinterpret_cast<__ubuf__ uint16_t *>(ub + 50176U);  // 2KB
    __ubuf__ uint16_t *resCol2     = reinterpret_cast<__ubuf__ uint16_t *>(ub + 52224U);  // 2KB
    __ubuf__ uint16_t *resCol3     = reinterpret_cast<__ubuf__ uint16_t *>(ub + 54272U);  // 2KB (ends 56320)

    // Permanent sort tables [187392 .. 195584) (live from Stage A ALL THE WAY THROUGH Stage C!)
    __ubuf__ uint32_t *sortedOff4  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 187392U); // 4KB (0 mod 512)
    __ubuf__ uint32_t *extractOff  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 191488U); // 4KB (ends 195584 < 196608)

    // Semi-permanent [122368 .. 137632) (live Stage A -> B1 -> bktDoneJ init, dead before Phase 2!)
    __ubuf__ uint32_t *cellOver    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 122368U); // 2KB
    __ubuf__ float    *x0          = reinterpret_cast<__ubuf__ float *>(ub + 129152U);    // 4KB + 32B (128 mod 512)
    __ubuf__ float    *x1          = reinterpret_cast<__ubuf__ float *>(ub + 133504U);    // 4KB + 32B (384 mod 512)

    // Stage A scratch [20480 .. 96288)
    __ubuf__ float    *xRawA       = reinterpret_cast<__ubuf__ float *>(ub + 20480U);
    __ubuf__ float    *yRawA       = reinterpret_cast<__ubuf__ float *>(ub + 28672U);
    __ubuf__ float    *ny0Raw      = reinterpret_cast<__ubuf__ float *>(ub + 36864U);
    __ubuf__ float    *ny1Raw      = reinterpret_cast<__ubuf__ float *>(ub + 40960U);
    __ubuf__ int32_t  *yBktI       = reinterpret_cast<__ubuf__ int32_t *>(ub + 45056U);
    __ubuf__ float    *keyF32A     = reinterpret_cast<__ubuf__ float *>(ub + 49152U);
    __ubuf__ float    *propAA      = reinterpret_cast<__ubuf__ float *>(ub + 53248U);
    __ubuf__ float    *propBA      = reinterpret_cast<__ubuf__ float *>(ub + 61696U);
    __ubuf__ float    *tmpH0       = reinterpret_cast<__ubuf__ float *>(ub + 69888U);
    __ubuf__ float    *tmpH1       = reinterpret_cast<__ubuf__ float *>(ub + 73984U);
    __ubuf__ uint32_t *shRleOff    = reinterpret_cast<__ubuf__ uint32_t *>(ub + 78080U);
    __ubuf__ float    *sYBktPad    = reinterpret_cast<__ubuf__ float *>(ub + 82176U);
    __ubuf__ float    *sYBktF      = sYBktPad + 8U;
    __ubuf__ float    *sYBktPrev   = reinterpret_cast<__ubuf__ float *>(ub + 86304U);
    __ubuf__ uint32_t *bndMask     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 90400U);
    __ubuf__ float    *chkMax      = reinterpret_cast<__ubuf__ float *>(ub + 90656U);
    __ubuf__ uint32_t *tmpRunOff   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 91168U);
    __ubuf__ int32_t  *sYBktI32    = reinterpret_cast<__ubuf__ int32_t *>(ub + 92192U);

    const uint32_t xCnt0 = MinU32(X0_MAX, N);
    const uint8_t  repX0 = static_cast<uint8_t>((xCnt0 + 63U) >> 6);
    const uint8_t  repY  = static_cast<uint8_t>((myCnt + 63U) >> 6);

    LoadRaw2DK4<DT_X>(xRawA, xGm, 0U, xCnt0);
    LoadRaw2DK4<DT_X>(yRawA, yGm, myY0, myCnt);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    FastInitSeqVec(qSeqP1, 16U, 1U, 0U);
    vshl(sortedOff4, qSeqP1, 2U, 16U, 1, 1, 8, 8);
    vshl(extractOff, qSeqP1, 3U, repY, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ int32_t *>(cellOver), 0, 8, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ int32_t *>(rleStarts), 1, 4, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(qSeqP1), reinterpret_cast<__ubuf__ int32_t *>(qSeqP1), 1, 16U, 1, 1, 8, 8);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(extractOff), reinterpret_cast<__ubuf__ int32_t *>(extractOff), 4,  repY, 1, 1, 8, 8);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(shRleOff),   reinterpret_cast<__ubuf__ int32_t *>(sortedOff4), 28, repY, 1, 1, 8, 8);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    Deinterleave2DK4<DT_X>(x0, x1, xRawA, xCnt0, 1024U);
    Deinterleave2DK4<DT_X>(ny0Raw, ny1Raw, yRawA, myCnt, 1024U);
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
    const uint8_t repBbox = (repX0 > 4U) ? 4U : repX0;
    vcmin(chkMax + 0U,  x0, repBbox, 1, 1, 8, ONLY_VALUE);
    vcmax(chkMax + 32U, x0, repBbox, 1, 1, 8, ONLY_VALUE);
    vcmin(chkMax + 64U, x1, repBbox, 1, 1, 8, ONLY_VALUE);
    vcmax(chkMax + 96U, x1, repBbox, 1, 1, 8, ONLY_VALUE);
    if (repBbox > 1U) {
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, (1ULL << repBbox) - 1ULL);
        vcmin(chkMax + 0U,  chkMax + 0U,  1, 1, 1, 8, ONLY_VALUE);
        vcmax(chkMax + 32U, chkMax + 32U, 1, 1, 1, 8, ONLY_VALUE);
        vcmin(chkMax + 64U, chkMax + 64U, 1, 1, 1, 8, ONLY_VALUE);
        vcmax(chkMax + 96U, chkMax + 96U, 1, 1, 1, 8, ONLY_VALUE);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID2); wait_flag(PIPE_V, PIPE_S, EVENT_ID2);

    float minX0 = chkMax[0],  maxX0 = chkMax[32];
    float minX1 = chkMax[64], maxX1 = chkMax[96];
    float minCell = (rVal > 1.0e-12f) ? (1.01f * rVal) : 1.0e-12f;
    float span0 = maxX0 - minX0; if (!(span0 >= 0.0f && span0 < 1.0e30f)) span0 = 0.0f;
    float span1 = maxX1 - minX1; if (!(span1 >= 0.0f && span1 < 1.0e30f)) span1 = 0.0f;
    constexpr float invGConst = (G_MAX == 6U) ? 0.1667f : ((G_MAX == 5U) ? 0.2001f : 0.2501f);
    float cell0 = (span0 * invGConst > minCell) ? (span0 * invGConst) : minCell;
    float cell1 = (span1 * invGConst > minCell) ? (span1 * invGConst) : minCell;
    float inv0  = 1.0f / cell0;
    float inv1  = 1.0f / cell1;
    int32_t nbX = static_cast<int32_t>(span0 * inv0) + 1;
    if (nbX > static_cast<int32_t>(G_MAX)) nbX = static_cast<int32_t>(G_MAX);
    if (nbX < 1) nbX = 1;
    int32_t nbY = static_cast<int32_t>(span1 * inv1) + 1;
    if (nbY > static_cast<int32_t>(G_MAX)) nbY = static_cast<int32_t>(G_MAX);
    if (nbY < 1) nbY = 1;
    const uint32_t nBktX = static_cast<uint32_t>(nbX);
    const uint32_t nBktY = static_cast<uint32_t>(nbY);
    const uint32_t totalCells = nBktX * nBktY;
    float maxCy0F = static_cast<float>(nbX - 1);
    float maxCy1F = static_cast<float>(nbY - 1);
    const float margin0 = rVal + 1.0e-4f * cell0 + 1.0e-6f;
    const float margin1 = rVal + 1.0e-4f * cell1 + 1.0e-6f;

    shRleOff[0] = 0U;
    sYBktPad[0] = -1.0f;
    x0[1024]    = 1.0e18f;
    x1[1024]    = 0.0f;
    set_flag(PIPE_S, PIPE_V, EVENT_ID2); wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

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
    vmuls(reinterpret_cast<__ubuf__ int32_t *>(tmpH1), reinterpret_cast<__ubuf__ int32_t *>(tmpH1), nbX, repY, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vadd(yBktI, yBktI, reinterpret_cast<__ubuf__ int32_t *>(tmpH1), repY, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);

    // Sort descending (35..0) directly 鈥?saves vmuls(-1.0f) + 1 barrier!
    vconv_s322f32(keyF32A, yBktI, repY, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    HardwareSortPerm1024(myCnt, keyF32A, sortedOff4, extractOff, propAA, propBA, permOff);

    const uint32_t ny0BaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(ny0Raw));
    const uint32_t ny1BaseU  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(ny1Raw));
    const uint32_t yBktBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(yBktI));
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(sNy0),     permOff, ny0BaseU,  8, repY);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(sNy1),     permOff, ny1BaseU,  8, repY);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(sYBktI32), permOff, yBktBaseU, 8, repY);
    pipe_barrier(PIPE_V);

    vconv_s322s16(reinterpret_cast<__ubuf__ int16_t *>(sYBkt16), sYBktI32, repY, 1, 1, 4, 8);
    vconv_s322f32(sYBktF, sYBktI32, repY, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    const uint32_t sYBktPadU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(sYBktPad));
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(sYBktPrev), shRleOff, sYBktPadU, 8, repY); pipe_barrier(PIPE_V);
    vsub(sYBktPrev, sYBktF, sYBktPrev, repY, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vcmpvs_ne(reinterpret_cast<__ubuf__ uint8_t *>(bndMask), sYBktPrev, 0.0f, repY, 1, 1, 1, 8); pipe_barrier(PIPE_V);
    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(myCnt));
    vreducev2(rleStarts, qSeqP1, bndMask, 1, 1, 0, 8, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const uint32_t nRuns = static_cast<uint32_t>(get_rsvd_cnt());

    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vadds(reinterpret_cast<__ubuf__ int32_t *>(rleStarts), reinterpret_cast<__ubuf__ int32_t *>(rleStarts), -1, 4, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vshl(tmpRunOff, rleStarts, 2U, 4, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(runCid, tmpRunOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(sYBktI32)), 8, 4);
    pipe_barrier(PIPE_V);


    // =====================================================================
    // STAGE B1: ZERO-SYNC BOUNDARY-SKIP 2D MASK + AoS cellX01 (G=5, X0=640!)
    // =====================================================================
    __ubuf__ uint32_t *tmpOff4Base = reinterpret_cast<__ubuf__ uint32_t *>(ub + 48384U);
    __ubuf__ uint32_t *allCellOff  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 73472U);
    __ubuf__ uint32_t *allJP32     = reinterpret_cast<__ubuf__ uint32_t *>(ub + 82944U);
    __ubuf__ int16_t  *allJP16     = reinterpret_cast<__ubuf__ int16_t *>(ub + 92416U);

    __ubuf__ uint8_t  *rowMaskLo   = reinterpret_cast<__ubuf__ uint8_t *>(ub + 137728U);
    __ubuf__ uint8_t  *rowMaskHi   = reinterpret_cast<__ubuf__ uint8_t *>(ub + 139776U);
    __ubuf__ uint8_t  *colMaskLo   = reinterpret_cast<__ubuf__ uint8_t *>(ub + 141824U);
    __ubuf__ uint8_t  *colMaskHi   = reinterpret_cast<__ubuf__ uint8_t *>(ub + 143872U);
    __ubuf__ uint8_t  *cellMaskBuf = reinterpret_cast<__ubuf__ uint8_t *>(ub + 145920U);

    const uint32_t x0BaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(x0));
    const uint32_t x1BaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(x1));

    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    for (uint32_t by = 0U; by < nBktY; ++by) {
        if (by == 0U && nBktY == 1U) {
            vector_dup(reinterpret_cast<__ubuf__ int32_t *>(rowMaskLo), static_cast<int32_t>(-1), 1, 1, 1, 8, 8);
        } else if (by == 0U) {
            float byHi = minX1 + cell1 + margin1;
            vcmpvs_le(rowMaskLo + by * 256U, x1, byHi, repX0, 1, 1, 1, 8);
        } else if (by + 1U == nBktY) {
            float byLo = minX1 + static_cast<float>(static_cast<int32_t>(by)) * cell1 - margin1;
            vcmpvs_ge(rowMaskLo + by * 256U, x1, byLo, repX0, 1, 1, 1, 8);
        } else {
            float byLo = minX1 + static_cast<float>(static_cast<int32_t>(by)) * cell1 - margin1;
            float byHi = minX1 + static_cast<float>(static_cast<int32_t>(by + 1U)) * cell1 + margin1;
            vcmpvs_ge(rowMaskLo + by * 256U, x1, byLo, repX0, 1, 1, 1, 8);
            vcmpvs_le(rowMaskHi + by * 256U, x1, byHi, repX0, 1, 1, 1, 8);
        }
    }
    for (uint32_t bx = 0U; bx < nBktX; ++bx) {
        if (bx == 0U && nBktX == 1U) {
            vector_dup(reinterpret_cast<__ubuf__ int32_t *>(colMaskLo), static_cast<int32_t>(-1), 1, 1, 1, 8, 8);
        } else if (bx == 0U) {
            float bxHi = minX0 + cell0 + margin0;
            vcmpvs_le(colMaskLo + bx * 256U, x0, bxHi, repX0, 1, 1, 1, 8);
        } else if (bx + 1U == nBktX) {
            float bxLo = minX0 + static_cast<float>(static_cast<int32_t>(bx)) * cell0 - margin0;
            vcmpvs_ge(colMaskLo + bx * 256U, x0, bxLo, repX0, 1, 1, 1, 8);
        } else {
            float bxLo = minX0 + static_cast<float>(static_cast<int32_t>(bx)) * cell0 - margin0;
            float bxHi = minX0 + static_cast<float>(static_cast<int32_t>(bx + 1U)) * cell0 + margin0;
            vcmpvs_ge(colMaskLo + bx * 256U, x0, bxLo, repX0, 1, 1, 1, 8);
            vcmpvs_le(colMaskHi + bx * 256U, x0, bxHi, repX0, 1, 1, 1, 8);
        }
    }
    pipe_barrier(PIPE_V);
    if (nBktY > 2U) {
        vand(reinterpret_cast<__ubuf__ int16_t *>(rowMaskLo + 256U), reinterpret_cast<__ubuf__ int16_t *>(rowMaskLo + 256U), reinterpret_cast<__ubuf__ int16_t *>(rowMaskHi + 256U), static_cast<uint8_t>(nBktY - 2U), 1, 1, 1, 8, 8, 8);
    }
    if (nBktX > 2U) {
        vand(reinterpret_cast<__ubuf__ int16_t *>(colMaskLo + 256U), reinterpret_cast<__ubuf__ int16_t *>(colMaskLo + 256U), reinterpret_cast<__ubuf__ int16_t *>(colMaskHi + 256U), static_cast<uint8_t>(nBktX - 2U), 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);

    const uint8_t bxRep = static_cast<uint8_t>(nBktX);
    for (uint32_t by = 0U; by < nBktY; ++by) {
        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vand(reinterpret_cast<__ubuf__ int16_t *>(cellMaskBuf),
             reinterpret_cast<__ubuf__ int16_t *>(colMaskLo),
             reinterpret_cast<__ubuf__ int16_t *>(rowMaskLo + by * 256U),
             bxRep, 1, 1, 1, 8, 8, 0);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(tmpOff4Base),       4096, bxRep, 1, 1, 128, 128);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(tmpOff4Base + 64U), 0,    bxRep, 1, 1, 128, 128);
        pipe_barrier(PIPE_V);

        set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(xCnt0));
        for (uint32_t bx = 0U; bx < nBktX; ++bx) {
            __ubuf__ uint32_t *cm32 = reinterpret_cast<__ubuf__ uint32_t *>(cellMaskBuf + bx * 256U);
            vreducev2(tmpOff4Base + bx * 1024U, sortedOff4, cm32, 1, 1, 0, 8, 0);
        }
        pipe_barrier(PIPE_V);

        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vadds(reinterpret_cast<__ubuf__ int32_t *>(allCellOff + by * nBktX * 64U),
              reinterpret_cast<__ubuf__ int32_t *>(tmpOff4Base), 0, bxRep, 1, 1, 8, 128);
        set_vector_mask(0ULL, 1ULL);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(cellOver + by * nBktX * 8U),
              reinterpret_cast<__ubuf__ int32_t *>(tmpOff4Base + 64U), 0, bxRep, 1, 1, 1, 128);
        pipe_barrier(PIPE_V);
    }

    const uint8_t repCells = static_cast<uint8_t>(totalCells);
    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(cellX01 + 0U),  allCellOff, x0BaseU, 16, repCells);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(cellX01 + 64U), allCellOff, x1BaseU, 16, repCells);
    vshr(allJP32, allCellOff, 2U, repCells, 1, 1, 8, 8, false);
    pipe_barrier(PIPE_V);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(allJP32), reinterpret_cast<__ubuf__ int32_t *>(allJP32), 1, repCells, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_s322s16(allJP16, reinterpret_cast<__ubuf__ int32_t *>(allJP32), repCells, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, static_cast<uint64_t>(-1));
    vadds(cellJP + 0U,  allJP16, 0, repCells, 1, 1, 8, 4);
    vadds(cellJP + 64U, allJP16, 0, repCells, 1, 1, 8, 4);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    pipe_barrier(PIPE_V);


    // =====================================================================
    // PHASE 2: ZERO-CONFLICT 512-Q MEGA-BATCH + EARLY xRawPre MTE2 PREFETCH!
    // =====================================================================
    __ubuf__ uint8_t  *mHitAll      = reinterpret_cast<__ubuf__ uint8_t *>(ub + 56320U);   // 2KB (0 mod 512, 256Q x 8B)
    __ubuf__ int16_t  *c5555        = reinterpret_cast<__ubuf__ int16_t *>(ub + 58368U);   // 256B
    __ubuf__ int16_t  *c3333        = reinterpret_cast<__ubuf__ int16_t *>(ub + 58624U);   // 256B
    __ubuf__ int16_t  *c0F0F        = reinterpret_cast<__ubuf__ int16_t *>(ub + 58880U);   // 256B
    __ubuf__ int16_t  *c001F        = reinterpret_cast<__ubuf__ int16_t *>(ub + 59136U);   // 256B
    __ubuf__ uint32_t *psOff0       = reinterpret_cast<__ubuf__ uint32_t *>(ub + 59392U);  // 1KB
    __ubuf__ uint32_t *psOff1       = reinterpret_cast<__ubuf__ uint32_t *>(ub + 60416U);  // 1KB
    __ubuf__ uint32_t *psOff2       = reinterpret_cast<__ubuf__ uint32_t *>(ub + 61440U);  // 1KB
    __ubuf__ uint32_t *tmp8A        = reinterpret_cast<__ubuf__ uint32_t *>(ub + 62592U);  // 4KB (128 mod 512, 128Q!)
    __ubuf__ uint32_t *tmp8B        = reinterpret_cast<__ubuf__ uint32_t *>(ub + 66688U);  // 4KB (128 mod 512, ends 70784)

    __ubuf__ float    *qX0          = reinterpret_cast<__ubuf__ float *>(ub + 70912U);     // 32KB (256 mod 512, ends 103680)
    __ubuf__ float    *qX1          = reinterpret_cast<__ubuf__ float *>(ub + 103936U);    // 32KB (0 mod 512, ends 136704)
    __ubuf__ uint16_t *jpTile16     = reinterpret_cast<__ubuf__ uint16_t *>(ub + 103936U); // 16KB (0 mod 512)
    __ubuf__ uint16_t *packedHits16 = reinterpret_cast<__ubuf__ uint16_t *>(ub + 136960U); // 32KB + 64B (256 mod 512, ends 169792)
    __ubuf__ float    *xRawPre      = reinterpret_cast<__ubuf__ float *>(ub + 171008U);    // 16KB (0 mod 512, ends 187392!)

    __ubuf__ uint16_t *swT          = reinterpret_cast<__ubuf__ uint16_t *>(ub + 70912U);  // 2KB (256 mod 512 vs mHitAll=0)
    __ubuf__ half     *h0Buf        = reinterpret_cast<__ubuf__ half *>(ub + 72960U);      // 2KB
    __ubuf__ half     *h1Buf        = reinterpret_cast<__ubuf__ half *>(ub + 75008U);      // 1KB
    __ubuf__ half     *h2Buf        = reinterpret_cast<__ubuf__ half *>(ub + 76032U);      // 512B
    __ubuf__ int16_t  *cnt16        = reinterpret_cast<__ubuf__ int16_t *>(ub + 76544U);   // 512B
    __ubuf__ int16_t  *vDiff0_16    = reinterpret_cast<__ubuf__ int16_t *>(ub + 77056U);   // 512B
    __ubuf__ int16_t  *vDiff1_16    = reinterpret_cast<__ubuf__ int16_t *>(ub + 77568U);   // 512B
    __ubuf__ int16_t  *vDiff2_16    = reinterpret_cast<__ubuf__ int16_t *>(ub + 78080U);   // 512B
    __ubuf__ int16_t  *vDiff3_16    = reinterpret_cast<__ubuf__ int16_t *>(ub + 78592U);   // 512B

    __ubuf__ int32_t  *cntBytes     = reinterpret_cast<__ubuf__ int32_t *>(ub + 70912U);   // 1KB
    __ubuf__ int32_t  *padCnt       = reinterpret_cast<__ubuf__ int32_t *>(ub + 71936U);   // 256B zeros + 1KB curPS (72192=0 mod 512)
    __ubuf__ int32_t  *curPS        = padCnt + 64U;
    __ubuf__ int32_t  *tmpPS        = reinterpret_cast<__ubuf__ int32_t *>(ub + 73472U);   // 1KB (256 mod 512 vs curPS=0)
    __ubuf__ int32_t  *baseOffI     = reinterpret_cast<__ubuf__ int32_t *>(ub + 74496U);   // 1KB
    __ubuf__ uint32_t *off1Vec      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 79104U);  // 1KB
    __ubuf__ uint32_t *off2Vec      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 80128U);  // 1KB
    __ubuf__ uint32_t *off3Vec      = reinterpret_cast<__ubuf__ uint32_t *>(ub + 81152U);  // 1KB

    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vector_dup(c5555,  static_cast<int16_t>(0x5555), 1, 1, 1, 8, 8);
    vector_dup(c3333,  static_cast<int16_t>(0x3333), 1, 1, 1, 8, 8);
    vector_dup(c0F0F,  static_cast<int16_t>(0x0F0F), 1, 1, 1, 8, 8);
    vector_dup(c001F,  static_cast<int16_t>(0x001F), 1, 1, 1, 8, 8);
    __ubuf__ int32_t *psArr[3] = {
        reinterpret_cast<__ubuf__ int32_t *>(psOff0),
        reinterpret_cast<__ubuf__ int32_t *>(psOff1),
        reinterpret_cast<__ubuf__ int32_t *>(psOff2)
    };
    const uint32_t dArr[3] = {1U, 2U, 4U};
    for (uint32_t k = 0U; k < 3U; ++k) {
        const uint32_t d = dArr[k];
        const uint64_t loM = (1ULL << d) - 1ULL;
        const int32_t  shB = static_cast<int32_t>((64U - d) * 4U);
        set_vector_mask(0ULL, loM);
        vector_dup(psArr[k], static_cast<int32_t>(0), 4, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, ~loM);
        vadds(psArr[k], reinterpret_cast<__ubuf__ int32_t *>(sortedOff4), shB, 4, 1, 1, 8, 8);
    }
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    uint16_t bktDoneJ[64];
    uint32_t minBktDoneJ = xCnt0;
    for (uint32_t c = 0U; c < totalCells; ++c) {
        const uint32_t flag64 = cellOver[c * 8U];
        const uint32_t last63 = static_cast<uint32_t>(reinterpret_cast<__ubuf__ uint16_t *>(cellJP)[(c << 7) + 63U]);
        const uint32_t dj = (flag64 != 0U) ? last63 : xCnt0;
        bktDoneJ[c] = static_cast<uint16_t>(dj);
        if (dj < minBktDoneJ) minBktDoneJ = dj;
    }

    // ISSUE xRawPre MTE2 PREFETCH IMMEDIATELY BEFORE PHASE 2 -> 100% HIDDEN BEHIND 8.5us OF PHASE 2!
    bool preIssued = false;
    uint32_t preXCnt = 0U;
    if (minBktDoneJ < N) {
        preXCnt = MinU32(PRE_XMAX, N - minBktDoneJ);
        LoadRaw2DK4<DT_X>(xRawPre, xGm, minBktDoneJ, preXCnt);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        preIssued = true;
    }

    const uint32_t packedBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(packedHits16));
    const uint32_t padCntBaseU = static_cast<uint32_t>(reinterpret_cast<uint64_t>(padCnt));

    uint32_t megaBase = 0U;
    uint32_t rCur     = 0U;
    uint32_t curRunEnd = (1U < nRuns) ? rleStarts[1U] : myCnt;
    uint32_t curCid    = runCid[0U];

    while (megaBase < myCnt) {
        const uint32_t megaCnt = MinU32(256U, myCnt - megaBase);
        const uint32_t nSub    = (megaCnt + 127U) >> 7;

        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        if (megaCnt < 256U) {
            vector_dup(reinterpret_cast<__ubuf__ int32_t *>(mHitAll), 0, 8, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }

        for (uint32_t sb = 0U; sb < nSub; ++sb) {
            const uint32_t qBase = megaBase + sb * 128U;
            const uint32_t gCnt  = MinU32(128U, myCnt - qBase);
            const uint32_t qEndB = qBase + gCnt;
            const uint8_t  gRep  = static_cast<uint8_t>(gCnt);

            const uint8_t repB1 = static_cast<uint8_t>((gCnt + 7U) >> 3);
            set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vbrcb(tmp8A, reinterpret_cast<__ubuf__ uint32_t *>(sNy0 + qBase), 1, 8, repB1);
            vbrcb(tmp8B, reinterpret_cast<__ubuf__ uint32_t *>(sNy1 + qBase), 1, 8, repB1);

            __ubuf__ uint16_t *sbCell = reinterpret_cast<__ubuf__ uint16_t *>(ub + 18816U);
            __ubuf__ uint16_t *sbLen  = reinterpret_cast<__ubuf__ uint16_t *>(ub + 19072U);
            uint32_t nSb = 0U;
            uint32_t qPos = qBase;
            while (qPos < qEndB) {
                const uint32_t subEnd = (curRunEnd < qEndB) ? curRunEnd : qEndB;
                sbCell[nSb] = static_cast<uint16_t>(curCid);
                sbLen[nSb]  = static_cast<uint16_t>(subEnd - qPos);
                nSb++;
                qPos = subEnd;
                if (qPos == curRunEnd) {
                    rCur++;
                    if (rCur < nRuns) {
                        curRunEnd = (rCur + 1U < nRuns) ? rleStarts[rCur + 1U] : myCnt;
                        curCid    = runCid[rCur];
                    }
                }
            }
            pipe_barrier(PIPE_V);

            __ubuf__ float *y0B = reinterpret_cast<__ubuf__ float *>(tmp8A);
            __ubuf__ float *y1B = reinterpret_cast<__ubuf__ float *>(tmp8B);

            uint32_t off = 0U;
            for (uint32_t s = 0U; s < nSb; ++s) {
                const uint8_t slR = static_cast<uint8_t>(sbLen[s]);
                vadd(qX0 + off * 64U, cellX01 + (static_cast<uint32_t>(sbCell[s]) << 7), y0B + off * 8U, slR, 1, 1, 0, 8, 0, 1);
                off += sbLen[s];
            }
            pipe_barrier(PIPE_V);
            vmul(qX0, qX0, qX0, gRep, 1, 1, 1, 8, 8, 8);
            off = 0U;
            for (uint32_t s = 0U; s < nSb; ++s) {
                const uint8_t slR = static_cast<uint8_t>(sbLen[s]);
                vadd(qX1 + off * 64U, cellX01 + (static_cast<uint32_t>(sbCell[s]) << 7) + 64U, y1B + off * 8U, slR, 1, 1, 0, 8, 0, 1);
                off += sbLen[s];
            }
            pipe_barrier(PIPE_V);
            vmla(qX0, qX1, qX1, gRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);

            __ubuf__ uint8_t *subMHit = mHitAll + sb * 1024U;
            vcmpvs_le(subMHit, qX0, r2Val, gRep, 1, 1, 1, 8);
            __ubuf__ uint16_t *oddOff  = reinterpret_cast<__ubuf__ uint16_t *>(ub + 19840U);
            __ubuf__ uint16_t *oddCell = reinterpret_cast<__ubuf__ uint16_t *>(ub + 20096U);
            uint32_t nOdd = 0U;
            off = 0U;
            for (uint32_t s = 0U; s < nSb; ++s) {
                const uint32_t sl    = static_cast<uint32_t>(sbLen[s]);
                const uint32_t cid   = static_cast<uint32_t>(sbCell[s]);
                const uint32_t pairs = sl >> 1;
                if (pairs > 0U) {
                    vadds(reinterpret_cast<__ubuf__ int16_t *>(jpTile16 + off * 64U), cellJP + (cid << 7), 0, static_cast<uint8_t>(pairs), 1, 1, 8, 0);
                }
                if ((sl & 1U) != 0U) {
                    oddOff[nOdd]  = static_cast<uint16_t>(off + (pairs << 1));
                    oddCell[nOdd] = static_cast<uint16_t>(cid);
                    nOdd++;
                }
                off += sl;
            }
            if (nOdd > 0U) {
                set_vector_mask(0ULL, static_cast<uint64_t>(-1));
                for (uint32_t o = 0U; o < nOdd; ++o) {
                    vadds(reinterpret_cast<__ubuf__ int16_t *>(jpTile16 + static_cast<uint32_t>(oddOff[o]) * 64U),
                          cellJP + (static_cast<uint32_t>(oddCell[o]) << 7), 0, 1, 1, 1, 8, 8);
                }
                set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            }
            pipe_barrier(PIPE_V);

            if (ignoreSame != 0U && myY0 < xCnt0) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                __ubuf__ uint64_t *subM64 = reinterpret_cast<__ubuf__ uint64_t *>(subMHit);
                for (uint32_t loc = 0U; loc < gCnt; ++loc) {
                    const uint32_t selfJp = myY0 + (permOff[qBase + loc] >> 2) + 1U;
                    if (selfJp <= xCnt0) {
                        uint64_t bits = subM64[loc];
                        uint64_t rem  = bits;
                        while (rem != 0ULL) {
                            const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(rem));
                            rem &= (rem - 1ULL);
                            if (static_cast<uint32_t>(jpTile16[loc * 64U + b]) == selfJp) {
                                bits &= ~(1ULL << b);
                                break;
                            }
                        }
                        subM64[loc] = bits;
                    }
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            }

            const uint32_t c0 = MinU32(64U, gCnt);
            set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(c0 * 64U));
            vreducev2(packedHits16 + (sb * 2U) * 4096U, jpTile16, reinterpret_cast<__ubuf__ uint16_t *>(subMHit), 1, 1, 0, 8, 0);
            if (gCnt > 64U) {
                const uint32_t c1 = gCnt - 64U;
                set_vector_mask(0ULL, static_cast<uint64_t>(c1 * 64U));
                vreducev2(packedHits16 + (sb * 2U + 1U) * 4096U, jpTile16 + 4096U, reinterpret_cast<__ubuf__ uint16_t *>(subMHit + 512U), 1, 1, 0, 8, 0);
            }
            pipe_barrier(PIPE_V);
        }

        set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        __ubuf__ uint16_t *swXU = reinterpret_cast<__ubuf__ uint16_t *>(mHitAll);
        __ubuf__ int16_t  *swXS = reinterpret_cast<__ubuf__ int16_t *>(mHitAll);
        __ubuf__ int16_t  *swTS = reinterpret_cast<__ubuf__ int16_t *>(swT);

        vshr(swT, swXU, 1U, 8, 1, 1, 8, 8, false); pipe_barrier(PIPE_V);
        vand(swTS, swTS, c5555, 8, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
        vsub(swXS, swXS, swTS, 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);

        vshr(swT, swXU, 2U, 8, 1, 1, 8, 8, false); pipe_barrier(PIPE_V);
        vand(swXS, swXS, c3333, 8, 1, 1, 1, 8, 8, 0);
        vand(swTS, swTS, c3333, 8, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
        vadd(swXS, swXS, swTS, 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);

        vshr(swT, swXU, 4U, 8, 1, 1, 8, 8, false); pipe_barrier(PIPE_V);
        vadd(swXS, swXS, swTS, 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vand(swXS, swXS, c0F0F, 8, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);

        vshr(swT, swXU, 8U, 8, 1, 1, 8, 8, false); pipe_barrier(PIPE_V);
        vadd(swXS, swXS, swTS, 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vand(swXS, swXS, c001F, 8, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);

        vconv_s162f16(h0Buf, swXS, 8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vcpadd(h1Buf, h0Buf, 8, 1, 1, 8); pipe_barrier(PIPE_V);
        vcpadd(h2Buf, h1Buf, 4, 1, 1, 8); pipe_barrier(PIPE_V);

        vector_dup(padCnt, static_cast<int32_t>(0), 1, 1, 1, 8, 8);
        vconv_f162s16z(cnt16, h2Buf, 2, 1, 1, 8, 8);
        vconv_f162s32f(cntBytes, h2Buf, 4, 1, 1, 8, 4); pipe_barrier(PIPE_V);
        vshl(reinterpret_cast<__ubuf__ uint32_t *>(curPS),    reinterpret_cast<__ubuf__ uint32_t *>(cntBytes), 1U, 4, 1, 1, 8, 8);
        vshl(reinterpret_cast<__ubuf__ uint32_t *>(cntBytes), reinterpret_cast<__ubuf__ uint32_t *>(cntBytes), 1U, 4, 1, 1, 8, 8); pipe_barrier(PIPE_V);

        vgather(reinterpret_cast<__ubuf__ uint32_t *>(tmpPS), psOff0, padCntBaseU, 8, 4); pipe_barrier(PIPE_V);
        vadd(curPS, curPS, tmpPS, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(tmpPS), psOff1, padCntBaseU, 8, 4); pipe_barrier(PIPE_V);
        vadd(curPS, curPS, tmpPS, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(tmpPS), psOff2, padCntBaseU, 8, 4); pipe_barrier(PIPE_V);
        vadd(curPS, curPS, tmpPS, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, 0xFFULL);
        vadds(tmpPS, curPS, 0, 4, 1, 1, 8, 8);
        set_vector_mask(0ULL, 0x00FFFFFFFFFFFFFFULL);
        vadd(tmpPS + 8U, curPS + 8U, curPS, 4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(curPS, tmpPS, 0, 4, 1, 1, 8, 8);
        set_vector_mask(0ULL, 0x0000FFFFFFFFFFFFULL);
        vadd(curPS + 16U, tmpPS + 16U, tmpPS, 4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(tmpPS, curPS, 0, 4, 1, 1, 8, 8);
        set_vector_mask(0ULL, 0x00000000FFFFFFFFULL);
        vadd(tmpPS + 32U, curPS + 32U, curPS, 4, 1, 1, 1, 8, 8, 8);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        pipe_barrier(PIPE_V);

        const uint8_t repM32 = static_cast<uint8_t>((megaCnt + 63U) >> 6);
        const uint8_t repM16 = static_cast<uint8_t>((megaCnt + 127U) >> 7);

        vsub(baseOffI, tmpPS, cntBytes, 4, 1, 1, 1, 8, 8, 8);
        vadds(vDiff1_16, cnt16, static_cast<int16_t>(-1), repM16, 1, 1, 8, 8);
        vadds(vDiff2_16, cnt16, static_cast<int16_t>(-2), repM16, 1, 1, 8, 8);
        vadds(vDiff3_16, cnt16, static_cast<int16_t>(-3), repM16, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        vadds(baseOffI + 64U,  baseOffI + 64U,  8192,  1, 1, 1, 8, 8);
        vadds(baseOffI + 128U, baseOffI + 128U, 16384, 1, 1, 1, 8, 8);
        vadds(baseOffI + 192U, baseOffI + 192U, 24576, 1, 1, 1, 8, 8);
        vmaxs(vDiff0_16, cnt16,     static_cast<int16_t>(0), repM16, 1, 1, 8, 8);
        vmaxs(vDiff1_16, vDiff1_16, static_cast<int16_t>(0), repM16, 1, 1, 8, 8);
        vmaxs(vDiff2_16, vDiff2_16, static_cast<int16_t>(0), repM16, 1, 1, 8, 8);
        vmaxs(vDiff3_16, vDiff3_16, static_cast<int16_t>(0), repM16, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        vadds(reinterpret_cast<__ubuf__ int32_t *>(off1Vec), baseOffI, 2, repM32, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(off2Vec), baseOffI, 4, repM32, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(off3Vec), baseOffI, 6, repM32, 1, 1, 8, 8);
        vgather(resCol0 + megaBase, reinterpret_cast<__ubuf__ uint32_t *>(baseOffI), packedBaseU, 8, repM16);
        vmins(vDiff0_16, vDiff0_16, static_cast<int16_t>(1), repM16, 1, 1, 8, 8);
        vmins(vDiff1_16, vDiff1_16, static_cast<int16_t>(1), repM16, 1, 1, 8, 8);
        vmins(vDiff2_16, vDiff2_16, static_cast<int16_t>(1), repM16, 1, 1, 8, 8);
        vmins(vDiff3_16, vDiff3_16, static_cast<int16_t>(1), repM16, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        __ubuf__ int16_t *zero16 = reinterpret_cast<__ubuf__ int16_t *>(padCnt);
        vgather(resCol1 + megaBase, off1Vec, packedBaseU, 8, repM16);
        vgather(resCol2 + megaBase, off2Vec, packedBaseU, 8, repM16);
        vgather(resCol3 + megaBase, off3Vec, packedBaseU, 8, repM16);
        vsub(vDiff0_16, zero16, vDiff0_16, repM16, 1, 1, 1, 8, 0, 8);
        vsub(vDiff1_16, zero16, vDiff1_16, repM16, 1, 1, 1, 8, 0, 8);
        vsub(vDiff2_16, zero16, vDiff2_16, repM16, 1, 1, 1, 8, 0, 8);
        vsub(vDiff3_16, zero16, vDiff3_16, repM16, 1, 1, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);

        vand(reinterpret_cast<__ubuf__ int16_t *>(resCol0 + megaBase), reinterpret_cast<__ubuf__ int16_t *>(resCol0 + megaBase), vDiff0_16, repM16, 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ int16_t *>(resCol1 + megaBase), reinterpret_cast<__ubuf__ int16_t *>(resCol1 + megaBase), vDiff1_16, repM16, 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ int16_t *>(resCol2 + megaBase), reinterpret_cast<__ubuf__ int16_t *>(resCol2 + megaBase), vDiff2_16, repM16, 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ int16_t *>(resCol3 + megaBase), reinterpret_cast<__ubuf__ int16_t *>(resCol3 + megaBase), vDiff3_16, repM16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        megaBase += megaCnt;
    }

    // =====================================================================
    // PASS 1+: Active-Query Tail Scan (xRawPre ALREADY IN UB!)
    // =====================================================================
    __ubuf__ float    *res3F      = reinterpret_cast<__ubuf__ float *>(ub + 56320U);
    __ubuf__ uint32_t *missMask   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 60416U);
    __ubuf__ uint32_t *actListUb  = reinterpret_cast<__ubuf__ uint32_t *>(ub + 60672U);

    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vconv_s162f32(res3F, reinterpret_cast<__ubuf__ int16_t *>(resCol3), repY, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vcmpvs_eq(reinterpret_cast<__ubuf__ uint8_t *>(missMask), res3F, 0.0f, repY, 1, 1, 1, 8);
    pipe_barrier(PIPE_V);
    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(myCnt));
    vreducev2(actListUb, qSeqP1, missMask, 1, 1, 0, 8, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint32_t activeCnt = static_cast<uint32_t>(get_rsvd_cnt());

    if (activeCnt > 0U && minBktDoneJ < N) {
        __ubuf__ float    *xRawP    = reinterpret_cast<__ubuf__ float *>(ub + 171008U);   // 16KB (shares xRawPre!)
        __ubuf__ uint16_t *actQ     = reinterpret_cast<__ubuf__ uint16_t *>(ub + 65024U); // 2KB
        __ubuf__ uint16_t *actDone  = reinterpret_cast<__ubuf__ uint16_t *>(ub + 67072U); // 2KB
        __ubuf__ uint8_t  *actK     = reinterpret_cast<__ubuf__ uint8_t *>(ub + 69120U);  // 1KB
        __ubuf__ float    *actNy0   = reinterpret_cast<__ubuf__ float *>(ub + 70144U);    // 256B (16Q tile)
        __ubuf__ float    *actNy1   = reinterpret_cast<__ubuf__ float *>(ub + 70400U);    // 256B
        __ubuf__ float    *y0B_p    = reinterpret_cast<__ubuf__ float *>(ub + 70656U);    // 512B (16Q x 8)
        __ubuf__ float    *y1B_p    = reinterpret_cast<__ubuf__ float *>(ub + 71168U);    // 512B
        __ubuf__ float    *px0      = reinterpret_cast<__ubuf__ float *>(ub + 72192U);    // 8KB
        __ubuf__ float    *px1      = reinterpret_cast<__ubuf__ float *>(ub + 80384U);    // 8KB
        __ubuf__ float    *pd0      = reinterpret_cast<__ubuf__ float *>(ub + 88576U);    // 16KB (16Q x 256)
        __ubuf__ float    *pd1      = reinterpret_cast<__ubuf__ float *>(ub + 104960U);   // 16KB (16Q x 256)
        __ubuf__ uint64_t *pmHit64  = reinterpret_cast<__ubuf__ uint64_t *>(ub + 121344U);// 512B (16Q x 4 u64)

        uint32_t newActive = 0U;
        for (uint32_t i = 0U; i < activeCnt; ++i) {
            const uint32_t s  = actListUb[i] - 1U;
            const uint32_t dj = static_cast<uint32_t>(bktDoneJ[sYBkt16[s]]);
            if (dj >= N) continue;
            uint8_t k = 0U;
            if      (resCol2[s] != 0U) k = 3U;
            else if (resCol1[s] != 0U) k = 2U;
            else if (resCol0[s] != 0U) k = 1U;
            actQ[newActive]    = static_cast<uint16_t>(s);
            actDone[newActive] = static_cast<uint16_t>(dj);
            actK[newActive]    = k;
            newActive++;
        }
        activeCnt = newActive;

        uint32_t xPos = minBktDoneJ;
        while (xPos < N && activeCnt > 0U) {
            uint32_t curXCnt = 0U;
            if (preIssued && xPos == minBktDoneJ) {
                curXCnt = preXCnt;
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
                preIssued = false;
            } else {
                curXCnt = MinU32(2048U, N - xPos);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                LoadRaw2DK4<DT_X>(xRawP, xGm, xPos, curXCnt);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            }

            set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            Deinterleave2DK4<DT_X>(px0, px1, xRawP, curXCnt, 2048U);
            pipe_barrier(PIPE_V);

            newActive = 0U;
            for (uint32_t ab = 0U; ab < activeCnt; ab += 16U) {
                const uint32_t qn = MinU32(16U, activeCnt - ab);
                uint32_t minDj = 0xFFFFFFFFU;
                for (uint32_t g = 0U; g < qn; ++g) {
                    const uint32_t dj = static_cast<uint32_t>(actDone[ab + g]);
                    if (dj < minDj) minDj = dj;
                }
                if (minDj >= xPos + curXCnt) {
                    for (uint32_t g = 0U; g < qn; ++g) {
                        actQ[newActive]    = actQ[ab + g];
                        actDone[newActive] = actDone[ab + g];
                        actK[newActive]    = actK[ab + g];
                        newActive++;
                    }
                    continue;
                }
                for (uint32_t g = 0U; g < qn; ++g) {
                    const uint32_t s = static_cast<uint32_t>(actQ[ab + g]);
                    actNy0[g] = sNy0[s];
                    actNy1[g] = sNy1[s];
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                const uint8_t bRepP = static_cast<uint8_t>((qn + 7U) >> 3);
                const uint8_t qn8   = static_cast<uint8_t>(qn);
                set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y0B_p), reinterpret_cast<__ubuf__ uint32_t *>(actNy0), 1, 8, bRepP);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(y1B_p), reinterpret_cast<__ubuf__ uint32_t *>(actNy1), 1, 8, bRepP);
                pipe_barrier(PIPE_V);

                const uint32_t tileStart = ((minDj > xPos) ? (minDj - xPos) : 0U) & ~255U;
                for (uint32_t tile = tileStart; tile < curXCnt; tile += 256U) {
                    const uint32_t tLen   = MinU32(256U, curXCnt - tile);
                    const uint32_t tWords = (tLen + 63U) >> 6;
                    const uint8_t  tBlk   = static_cast<uint8_t>(tWords << 3);
                    const uint8_t  totR   = static_cast<uint8_t>(qn * tWords);
                    const uint64_t tMask  = ((tLen & 63U) == 0U) ? ~0ULL : ((1ULL << (tLen & 63U)) - 1ULL);

                    for (uint32_t r = 0U; r < tWords; ++r) {
                        vadd(pd0 + r * 64U, px0 + tile + r * 64U, y0B_p, qn8, 1, 1, 0, tBlk, 0, 1);
                    }
                    pipe_barrier(PIPE_V);
                    vmul(pd0, pd0, pd0, totR, 1, 1, 1, 8, 8, 8);
                    for (uint32_t r = 0U; r < tWords; ++r) {
                        vadd(pd1 + r * 64U, px1 + tile + r * 64U, y1B_p, qn8, 1, 1, 0, tBlk, 0, 1);
                    }
                    pipe_barrier(PIPE_V);
                    vmla(pd0, pd1, pd1, totR, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vcmpvs_le(reinterpret_cast<__ubuf__ uint8_t *>(pmHit64), pd0, r2Val, totR, 1, 1, 1, 8);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

                    bool anyStillAlive = false;
                    for (uint32_t g = 0U; g < qn; ++g) {
                        uint8_t k = actK[ab + g];
                        if (k >= 4U) continue;
                        const uint32_t dj = static_cast<uint32_t>(actDone[ab + g]);
                        if (dj >= xPos + tile + tLen) { anyStillAlive = true; continue; }
                        const uint32_t s = static_cast<uint32_t>(actQ[ab + g]);
                        const uint32_t selfJp = (ignoreSame != 0U) ? (myY0 + (permOff[s] >> 2) + 1U) : 0U;
                        const uint32_t jSkipT = (dj > xPos + tile) ? (dj - (xPos + tile)) : 0U;
                        const uint32_t w0T = jSkipT >> 6;
                        for (uint32_t w = w0T; w < tWords && k < 4U; ++w) {
                            uint64_t bits = pmHit64[g * tWords + w];
                            if (w == w0T && (jSkipT & 63U) != 0U) bits &= (~0ULL << (jSkipT & 63U));
                            if (w + 1U == tWords) bits &= tMask;
                            while (bits != 0ULL && k < 4U) {
                                const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                                bits &= (bits - 1ULL);
                                const uint32_t jp32 = xPos + tile + (w << 6) + b + 1U;
                                if (jp32 == selfJp) continue;
                                const uint16_t jp = static_cast<uint16_t>(jp32);
                                if      (k == 0U) resCol0[s] = jp;
                                else if (k == 1U) resCol1[s] = jp;
                                else if (k == 2U) resCol2[s] = jp;
                                else              resCol3[s] = jp;
                                k++;
                            }
                        }
                        actK[ab + g] = k;
                        if (k < 4U) anyStillAlive = true;
                    }
                    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                    if (!anyStillAlive) break;
                }

                for (uint32_t g = 0U; g < qn; ++g) {
                    if (actK[ab + g] < 4U) {
                        actQ[newActive]    = actQ[ab + g];
                        actDone[newActive] = actDone[ab + g];
                        actK[newActive]    = actK[ab + g];
                        newActive++;
                    }
                }
            }
            activeCnt = newActive;
            xPos     += curXCnt;
        }
    }
    if (preIssued) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        preIssued = false;
    }


    // =====================================================================
    // STAGE C + FLUSH FUSED: Reuses sortedOff4 & extractOff directly!
    // =====================================================================
    __ubuf__ float    *keyF32C     = reinterpret_cast<__ubuf__ float *>(ub + 64512U);
    __ubuf__ float    *propAC      = reinterpret_cast<__ubuf__ float *>(ub + 69120U);
    __ubuf__ float    *propBC      = reinterpret_cast<__ubuf__ float *>(ub + 77568U);
    __ubuf__ uint32_t *invRowOff   = reinterpret_cast<__ubuf__ uint32_t *>(ub + 86016U);

    __ubuf__ int16_t  *uCol0       = reinterpret_cast<__ubuf__ int16_t *>(ub + 90112U);
    __ubuf__ int16_t  *uCol1       = reinterpret_cast<__ubuf__ int16_t *>(ub + 92160U);
    __ubuf__ int16_t  *uCol2       = reinterpret_cast<__ubuf__ int16_t *>(ub + 94208U);
    __ubuf__ int16_t  *uCol3       = reinterpret_cast<__ubuf__ int16_t *>(ub + 96256U);
    __ubuf__ int16_t  *sCol0       = reinterpret_cast<__ubuf__ int16_t *>(ub + 98560U);
    __ubuf__ int16_t  *sCol1       = reinterpret_cast<__ubuf__ int16_t *>(ub + 100608U);
    __ubuf__ int16_t  *sCol2       = reinterpret_cast<__ubuf__ int16_t *>(ub + 102656U);
    __ubuf__ int16_t  *sCol3       = reinterpret_cast<__ubuf__ int16_t *>(ub + 104704U);

    __ubuf__ int32_t  *qIdx32      = reinterpret_cast<__ubuf__ int32_t *>(ub + 107008U);
    __ubuf__ int16_t  *qLo16       = reinterpret_cast<__ubuf__ int16_t *>(ub + 111104U);
    __ubuf__ int16_t  *qHi16       = reinterpret_cast<__ubuf__ int16_t *>(ub + 113152U);
    __ubuf__ int16_t  *r0Lo0       = reinterpret_cast<__ubuf__ int16_t *>(ub + 115200U);
    __ubuf__ int16_t  *r0Lo1       = reinterpret_cast<__ubuf__ int16_t *>(ub + 117248U);
    __ubuf__ int16_t  *r0Lo2       = reinterpret_cast<__ubuf__ int16_t *>(ub + 119296U);
    __ubuf__ int16_t  *r0Lo3       = reinterpret_cast<__ubuf__ int16_t *>(ub + 121344U);
    __ubuf__ int16_t  *r0Hi0       = reinterpret_cast<__ubuf__ int16_t *>(ub + 123392U);
    __ubuf__ int16_t  *r0Hi1       = reinterpret_cast<__ubuf__ int16_t *>(ub + 125440U);
    __ubuf__ int16_t  *r0Hi2       = reinterpret_cast<__ubuf__ int16_t *>(ub + 127488U);
    __ubuf__ int16_t  *r0Hi3       = reinterpret_cast<__ubuf__ int16_t *>(ub + 129536U);
    __ubuf__ int64_t  *outBuf1     = reinterpret_cast<__ubuf__ int64_t *>(ub + 131584U);  // 32256B (ends 163840)
    __ubuf__ int64_t  *outBuf0     = reinterpret_cast<__ubuf__ int64_t *>(ub + 56320U);   // 32256B (ends 88576)

    set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vconv_s322f32(keyF32C, reinterpret_cast<__ubuf__ int32_t *>(permOff), repY, 1, 1, 8, 8);
    vadds(qIdx32, reinterpret_cast<__ubuf__ int32_t *>(qSeqP1), static_cast<int32_t>(myY0) - 1, repY, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(keyF32C, keyF32C, -1.0f, repY, 1, 1, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(qLo16),
              reinterpret_cast<__ubuf__ uint16_t *>(qIdx32),
              reinterpret_cast<__ubuf__ uint16_t *>(qIdx32),
              repY, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    HardwareSortPerm1024(myCnt, keyF32C, sortedOff4, extractOff, propAC, propBC, invRowOff);

    const uint8_t repY16 = static_cast<uint8_t>((myCnt + 127U) >> 7);
    vshr(invRowOff, invRowOff, 1U, repY, 1, 1, 8, 8, false);
    if (static_cast<uint32_t>(repY) < static_cast<uint32_t>(repY16) * 2U) {
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(invRowOff + (static_cast<uint32_t>(repY) << 6)), 0, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);

    vgather(reinterpret_cast<__ubuf__ uint16_t *>(uCol0), invRowOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(resCol0)), 8, repY16);
    vgather(reinterpret_cast<__ubuf__ uint16_t *>(uCol1), invRowOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(resCol1)), 8, repY16);
    vgather(reinterpret_cast<__ubuf__ uint16_t *>(uCol2), invRowOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(resCol2)), 8, repY16);
    vgather(reinterpret_cast<__ubuf__ uint16_t *>(uCol3), invRowOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(resCol3)), 8, repY16);
    pipe_barrier(PIPE_V);

    vadds(uCol0, uCol0, static_cast<int16_t>(-1), repY16, 1, 1, 8, 8);
    vadds(uCol1, uCol1, static_cast<int16_t>(-1), repY16, 1, 1, 8, 8);
    vadds(uCol2, uCol2, static_cast<int16_t>(-1), repY16, 1, 1, 8, 8);
    vadds(uCol3, uCol3, static_cast<int16_t>(-1), repY16, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmins(sCol0, uCol0, static_cast<int16_t>(0), repY16, 1, 1, 8, 8);
    vmins(sCol1, uCol1, static_cast<int16_t>(0), repY16, 1, 1, 8, 8);
    vmins(sCol2, uCol2, static_cast<int16_t>(0), repY16, 1, 1, 8, 8);
    vmins(sCol3, uCol3, static_cast<int16_t>(0), repY16, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);


    const uint8_t repT = static_cast<uint8_t>((myCnt + 15U) >> 4);
    const uint16_t dstStT = (repT == 1U) ? 0U : 16U;
    const uint16_t srcStT = (repT == 1U) ? 0U : 1U;
    uint64_t dstVa1[16], srcVa1[16];
    for (uint32_t i = 0U; i < 16U; ++i) dstVa1[i] = reinterpret_cast<uint64_t>(outBuf1) + i * 32ULL;
    srcVa1[0]  = reinterpret_cast<uint64_t>(uCol0); srcVa1[1]  = reinterpret_cast<uint64_t>(sCol0);
    srcVa1[2]  = reinterpret_cast<uint64_t>(sCol0); srcVa1[3]  = reinterpret_cast<uint64_t>(sCol0);
    srcVa1[4]  = reinterpret_cast<uint64_t>(uCol1); srcVa1[5]  = reinterpret_cast<uint64_t>(sCol1);
    srcVa1[6]  = reinterpret_cast<uint64_t>(sCol1); srcVa1[7]  = reinterpret_cast<uint64_t>(sCol1);
    srcVa1[8]  = reinterpret_cast<uint64_t>(uCol2); srcVa1[9]  = reinterpret_cast<uint64_t>(sCol2);
    srcVa1[10] = reinterpret_cast<uint64_t>(sCol2); srcVa1[11] = reinterpret_cast<uint64_t>(sCol2);
    srcVa1[12] = reinterpret_cast<uint64_t>(uCol3); srcVa1[13] = reinterpret_cast<uint64_t>(sCol3);
    srcVa1[14] = reinterpret_cast<uint64_t>(sCol3); srcVa1[15] = reinterpret_cast<uint64_t>(sCol3);
    set_va_reg_sb(VA0, dstVa1);
    set_va_reg_sb(VA1, dstVa1 + 8);
    set_va_reg_sb(VA2, srcVa1);
    set_va_reg_sb(VA3, srcVa1 + 8);
    scatter_vnchwconv_b16(VA0, VA2, repT, dstStT, srcStT);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);

    const uint64_t gmOff = static_cast<uint64_t>(myY0) * 4ULL;
    const uint16_t outBlks = static_cast<uint16_t>(myCnt);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
    copy_ubuf_to_gm(outRow1 + gmOff, outBuf1, 0, 1, outBlks, 0, 0);

    vor(r0Lo0, qLo16, sCol0, repY16, 1, 1, 1, 8, 8, 8);
    vor(r0Lo1, qLo16, sCol1, repY16, 1, 1, 1, 8, 8, 8);
    vor(r0Lo2, qLo16, sCol2, repY16, 1, 1, 1, 8, 8, 8);
    vor(r0Lo3, qLo16, sCol3, repY16, 1, 1, 1, 8, 8, 8);
    uint64_t dstVa0[16], srcVa0[16];
    for (uint32_t i = 0U; i < 16U; ++i) dstVa0[i] = reinterpret_cast<uint64_t>(outBuf0) + i * 32ULL;
    if (myY0 + myCnt <= 65536U) {
        srcVa0[0]  = reinterpret_cast<uint64_t>(r0Lo0); srcVa0[1]  = reinterpret_cast<uint64_t>(sCol0);
        srcVa0[2]  = reinterpret_cast<uint64_t>(sCol0); srcVa0[3]  = reinterpret_cast<uint64_t>(sCol0);
        srcVa0[4]  = reinterpret_cast<uint64_t>(r0Lo1); srcVa0[5]  = reinterpret_cast<uint64_t>(sCol1);
        srcVa0[6]  = reinterpret_cast<uint64_t>(sCol1); srcVa0[7]  = reinterpret_cast<uint64_t>(sCol1);
        srcVa0[8]  = reinterpret_cast<uint64_t>(r0Lo2); srcVa0[9]  = reinterpret_cast<uint64_t>(sCol2);
        srcVa0[10] = reinterpret_cast<uint64_t>(sCol2); srcVa0[11] = reinterpret_cast<uint64_t>(sCol2);
        srcVa0[12] = reinterpret_cast<uint64_t>(r0Lo3); srcVa0[13] = reinterpret_cast<uint64_t>(sCol3);
        srcVa0[14] = reinterpret_cast<uint64_t>(sCol3); srcVa0[15] = reinterpret_cast<uint64_t>(sCol3);
    } else {
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(qHi16),
                  reinterpret_cast<__ubuf__ uint16_t *>(qIdx32),
                  reinterpret_cast<__ubuf__ uint16_t *>(qIdx32),
                  repY, 1, 2, 8, 8);
        pipe_barrier(PIPE_V);
        vor(r0Hi0, qHi16, sCol0, repY16, 1, 1, 1, 8, 8, 8);
        vor(r0Hi1, qHi16, sCol1, repY16, 1, 1, 1, 8, 8, 8);
        vor(r0Hi2, qHi16, sCol2, repY16, 1, 1, 1, 8, 8, 8);
        vor(r0Hi3, qHi16, sCol3, repY16, 1, 1, 1, 8, 8, 8);
        srcVa0[0]  = reinterpret_cast<uint64_t>(r0Lo0); srcVa0[1]  = reinterpret_cast<uint64_t>(r0Hi0);
        srcVa0[2]  = reinterpret_cast<uint64_t>(sCol0); srcVa0[3]  = reinterpret_cast<uint64_t>(sCol0);
        srcVa0[4]  = reinterpret_cast<uint64_t>(r0Lo1); srcVa0[5]  = reinterpret_cast<uint64_t>(r0Hi1);
        srcVa0[6]  = reinterpret_cast<uint64_t>(sCol1); srcVa0[7]  = reinterpret_cast<uint64_t>(sCol1);
        srcVa0[8]  = reinterpret_cast<uint64_t>(r0Lo2); srcVa0[9]  = reinterpret_cast<uint64_t>(r0Hi2);
        srcVa0[10] = reinterpret_cast<uint64_t>(sCol2); srcVa0[11] = reinterpret_cast<uint64_t>(sCol2);
        srcVa0[12] = reinterpret_cast<uint64_t>(r0Lo3); srcVa0[13] = reinterpret_cast<uint64_t>(r0Hi3);
        srcVa0[14] = reinterpret_cast<uint64_t>(sCol3); srcVa0[15] = reinterpret_cast<uint64_t>(sCol3);
    }
    pipe_barrier(PIPE_V);
    set_va_reg_sb(VA0, dstVa0);
    set_va_reg_sb(VA1, dstVa0 + 8);
    set_va_reg_sb(VA2, srcVa0);
    set_va_reg_sb(VA3, srcVa0 + 8);
    scatter_vnchwconv_b16(VA0, VA2, repT, dstStT, srcStT);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    copy_ubuf_to_gm(outRow0 + gmOff, outBuf0, 0, 1, outBlks, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);

}
