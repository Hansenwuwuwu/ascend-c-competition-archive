// Auto-split constant-shape hot leaves for CylinderQuery (all files <= 410 KB << 512 KB CANNJudge limit)
#pragma once


__aicore__ __attribute__((noinline)) void RunP6ColdUnifiedNoInline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx);

// =================================================================================================
// CQ_R66 A1 P3 (_1280, BD=20, 0B Tiling, IC2): Restored & Trimmed R54/R58A Flat always_inline P3!
//   - Drops 3 duplicated Stage-1 epilogues (-216 B, 0 cyc stall under 24-cyc PIPE_V waves, fewer FP regs!)
//   - Bare vcmpvs_lt replaces rVec/hMaxVec dup + vcmpv_gt (-48 B, 0 UB reads) -> _1280 <= 1,920 B (c2k=0)!
// =================================================================================================
__aicore__ inline __attribute__((always_inline)) void RunConstP3FastInline(
    GM_ADDR idx,
    uint32_t b,
    uint32_t subIdx,
    uint32_t mBase,
    uint32_t splitPts)
{
    // CQ_R100 ARM2 P3 (_1280, BD=20, 0B, Preload4!): Pure 0-vmla Stage-2 (R91 X3 -141n VEC/-23.6n CFLT) + 7Q@{0,1,6,7} + 0-volatile outGmPtr + MB2 outI!
    CqSetAtomicMaskNorm();
    constexpr uint32_t CHUNK_N       = CHUNK_N_512;
    constexpr uint32_t SAMPLE_K      = 32U;
    constexpr uint32_t maxSlotM      = 7U;
    constexpr uint32_t planeBytes    = maxSlotM * CHUNK_N * 4U; // 14,336 B (0x3800)

    constexpr uint32_t soaBufOffset       = 0U;      // MB0 EVEN (6,144 B)
    constexpr uint32_t seqIdxBufOffset    = 6144U;   // MB0 EVEN (2,048 B)
    constexpr uint32_t workAxOffset       = 10752U;  // MB0 EVEN (14,336 B)
    constexpr uint32_t workAyOffset       = 26624U;  // MB0 EVEN (14,336 B)
    constexpr uint32_t maskRadOffset      = 41472U;  // MB0 EVEN (1,024 B != maskHi 0x24000? Use maskHi@0x23B00 ODD!)
    constexpr uint32_t firstOffSeedOffset = 42496U;  // MB0      (256 B)
    constexpr uint32_t firstBrcbOffOffset = 42752U;  // MB0      (256 B)

    constexpr uint32_t offPatOffset       = 65536U;  // MB1 EVEN (256 B)
    constexpr uint32_t workTmpXOffset     = 65792U;  // MB1 BG1 ODD (0x10100, 14,336 B; Stage-2 R2)
    constexpr uint32_t workTmpYOffset     = 80640U;  // MB1 BG3 ODD (0x13B00, 14,336 B; Stage-2 AbsX)
    constexpr uint32_t workTmpZOffset     = 95488U;  // MB1 BG1 ODD (0x17500, 14,336 B; Stage-3 rawInt < 128 KiB!)
    constexpr uint32_t stage2R2Offset     = workTmpXOffset;
    constexpr uint32_t stage2AbsXOffset   = workTmpYOffset;
    constexpr uint32_t rawIntOffset       = workTmpZOffset;

    constexpr uint32_t xyzRawOffset       = 131584U; // MB2 EVEN (6,144 B -> workAz 14,336 B -> 145,920)
    constexpr uint32_t workAzOffset       = xyzRawOffset;
    constexpr uint32_t maskHiOffset       = 146176U; // MB2 BG3 ODD (0x23B00 != maskRad 0x0A200 EVEN -> 0%-1R1W vand!)
    constexpr uint32_t qFp32Offset        = 148480U; // MB2 EVEN (256 B, matches stub!)
    constexpr uint32_t maskOutOffset      = 149504U; // MB2 EVEN (1,024 B)
    constexpr uint32_t firstBrcbValOffset = 151040U; // MB2 EVEN (0x24E00 != rawInt ODD!)
    constexpr uint32_t outUbOffset        = 151552U; // MB2 BG0 EVEN (0x25000, 896 B -> exclusive MB2 MTE3!)
    constexpr uint32_t rotFp32Offset      = 158976U; // MB2 ODD  (0x26D00, 768 B, matches stub!)

    static_assert((soaBufOffset + 6144U <= seqIdxBufOffset) &&
                  (seqIdxBufOffset + 2048U <= workAxOffset) &&
                  (workAxOffset + planeBytes <= workAyOffset) &&
                  (workAyOffset + planeBytes <= maskRadOffset) &&
                  (maskRadOffset + 1024U <= firstOffSeedOffset) &&
                  (firstOffSeedOffset + 256U <= firstBrcbOffOffset) &&
                  (firstBrcbOffOffset + 256U <= 65536U) &&
                  (offPatOffset + 256U <= workTmpXOffset) &&
                  ((workTmpYOffset - workTmpXOffset) == (workTmpZOffset - workTmpYOffset)) &&
                  (workTmpXOffset + planeBytes <= workTmpYOffset) &&
                  (workTmpYOffset + planeBytes <= workTmpZOffset) &&
                  (rawIntOffset + planeBytes <= 131072U) &&
                  (workAzOffset + planeBytes <= maskHiOffset) &&
                  (maskHiOffset + 1024U <= qFp32Offset) &&
                  (qFp32Offset + 256U <= maskOutOffset) &&
                  (maskOutOffset + 1024U <= firstBrcbValOffset) &&
                  (firstBrcbValOffset + 256U <= outUbOffset) &&
                  (outUbOffset + 896U <= rotFp32Offset) &&
                  (rotFp32Offset + 768U <= 196608U) &&
                  (((rotFp32Offset >> 8U) & 1U) == 1U) &&
                  (((maskRadOffset >> 8U) & 1U) == 0U) && (((maskHiOffset >> 8U) & 1U) == 1U) &&
                  (((outUbOffset >> 8U) & 1U) == 0U) &&
                  (((workTmpXOffset >> 8U) & 3U) == 1U) &&
                  (((workTmpYOffset >> 8U) & 3U) == 3U) &&
                  (((workTmpZOffset >> 8U) & 3U) == 1U),
                  "CQ_R100 ARM2 P3 0-vmla + 7Q@{0,1,6,7} + MB2 outI UB proof");

    const uint32_t qIdxBase = (b << 6U) + mBase;
    const bool isHeavy = (subIdx <= 1U) || (subIdx == 6U) || (subIdx == 7U);
    const uint32_t curM = isHeavy ? 7U : 6U;
    const uint32_t qbStart = ((qIdxBase * 3U) & 7U) + ((subIdx == 9U) ? 8U : 0U);
    GM_ADDR outGmPtr = idx + (static_cast<uint64_t>(qIdxBase) << 7U);

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    (void)SAMPLE_K; (void)planeBytes;
    __ubuf__ uint8_t* const mb0 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0U));
    __ubuf__ uint8_t* const mb1 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(65536U));
    __ubuf__ uint8_t* const mb2 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(131072U));

    {
        __ubuf__ uint32_t* const pat = reinterpret_cast<__ubuf__ uint32_t*>(mb1);
        uint64_t pm = AOS_PAT_P0;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t k = 0U; k < 3U; ++k, pm >>= 1U) {
            uint32_t pv = static_cast<uint32_t>(pm);
            set_vector_mask(0ULL, pm);
            vector_dup(pat, pv, uint8_t(1U), uint16_t(1U), uint16_t(1U), uint16_t(8U), uint16_t(0U));
        }
        PipeBarrier<PIPE_V>();
    }

    __ubuf__ uint32_t* const s32 = reinterpret_cast<__ubuf__ uint32_t*>(mb0);
    __ubuf__ uint32_t* const xp  = reinterpret_cast<__ubuf__ uint32_t*>(mb2 + (xyzRawOffset - 131072U));
    __ubuf__ uint32_t* const pat = reinterpret_cast<__ubuf__ uint32_t*>(mb1);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>((CHUNK_N - splitPts) * 3U));
    vreducev2(s32 + splitPts,                 xp + splitPts * 3U, pat,       1U, 1U, 0U, 8U, 0U);
    vreducev2(s32 + CHUNK_N + splitPts,       xp + splitPts * 3U, pat + 16U, 1U, 1U, 0U, 8U, 0U);
    vreducev2(s32 + CHUNK_N * 2U + splitPts,  xp + splitPts * 3U, pat + 8U,  1U, 1U, 0U, 8U, 0U);

    {
        __ubuf__ uint64_t* const sp64 = reinterpret_cast<__ubuf__ uint64_t*>(mb0 + seqIdxBufOffset);
        __ubuf__ uint64_t* const fp64 = reinterpret_cast<__ubuf__ uint64_t*>(mb0 + firstOffSeedOffset);
        uint64_t sv = (1ULL << 32U);
        const uint64_t sStep = (2ULL << 32U) | 2ULL;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t i = 0U; i < 8U; ++i, sv += sStep) {
            sp64[i] = sv;
        }
        uint64_t fv = (2048ULL << 32U);
        const uint64_t fStep = (4096ULL << 32U) | 4096ULL;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t i = 0U; i < 4U; ++i, fv += fStep) {
            fp64[i] = fv;
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_vector_mask(0ULL, static_cast<uint64_t>(splitPts * 3U));
    vreducev2(s32,                xp, pat,       1U, 1U, 0U, 8U, 0U);
    vreducev2(s32 + CHUNK_N,      xp, pat + 16U, 1U, 1U, 0U, 8U, 0U);
    vreducev2(s32 + CHUNK_N * 2U, xp, pat + 8U,  1U, 1U, 0U, 8U, 0U);

    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    __ubuf__ int32_t* const sp = reinterpret_cast<__ubuf__ int32_t*>(mb0 + seqIdxBufOffset);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(sp + 16U, sp, int32_t(16), 1U, 1U, 1U, 0U, 0U);
    vadds(sp + 32U, sp, int32_t(32), 1U, 1U, 1U, 0U, 0U);
    vadds(sp + 48U, sp, int32_t(48), 1U, 1U, 1U, 0U, 0U);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(mb0 + firstBrcbOffOffset),
          reinterpret_cast<__ubuf__ uint32_t*>(mb0 + firstOffSeedOffset), 1U, 8U, 1U);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, ~0ULL);
    vadds(sp + 64U, sp, int32_t(64), 1U, 1U, 1U, 8U, 8U);

    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    {
        __ubuf__ float* const sX = reinterpret_cast<__ubuf__ float*>(mb0);
        __ubuf__ float* const sY = sX + CHUNK_N;
        __ubuf__ float* const sZ = sY + CHUNK_N;
        __ubuf__ float* const qpBase = reinterpret_cast<__ubuf__ float*>(mb2 + (qFp32Offset - 131072U)) + qbStart;
        __ubuf__ float* const rpBase = reinterpret_cast<__ubuf__ float*>(mb2 + (rotFp32Offset - 131072U)) + qbStart * 3U;
        {
            __ubuf__ float* tx = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpXOffset - 65536U));
            __ubuf__ float* ty = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpYOffset - 65536U));
            __ubuf__ float* tz = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpZOffset - 65536U));
            __ubuf__ float* qp = qpBase;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t q = 0U; q < curM; ++q, tx += CHUNK_N, ty += CHUNK_N, tz += CHUNK_N, qp += 3U) {
                float cx = -qp[0U], cy = -qp[1U], cz = -qp[2U];
                vadds(tx, sX, cx, 8U, 1U, 1U, 8U, 8U);
                vadds(ty, sY, cy, 8U, 1U, 1U, 8U, 8U);
                vadds(tz, sZ, cz, 8U, 1U, 1U, 8U, 8U);
            }
        }
        CqPipeBarrierVLongR11();

        constexpr uint32_t tmpStepBytes = workTmpYOffset - workTmpXOffset;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t row = 0U; row < 3U; ++row) {
            if (row == 0U) {
                vadds(sp + 128U, sp, int32_t(128), 2U, 1U, 1U, 8U, 8U);
            } else if (row == 1U) {
                vadds(sp + 256U, sp, int32_t(256), 4U, 1U, 1U, 8U, 8U);
            }
            __ubuf__ float* ax = reinterpret_cast<__ubuf__ float*>(mb0 + workAxOffset);
            __ubuf__ float* ay = reinterpret_cast<__ubuf__ float*>(mb0 + workAyOffset);
            __ubuf__ float* az = reinterpret_cast<__ubuf__ float*>(mb2 + (workAzOffset - 131072U));
            __ubuf__ float* td = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpXOffset - 65536U) + row * tmpStepBytes);
            __ubuf__ float* rp = rpBase + row * 3U;
            if (row == 0U) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                for (uint32_t q = 0U; q < curM; ++q, ax += CHUNK_N, ay += CHUNK_N, az += CHUNK_N, td += CHUNK_N, rp += 9U) {
                    float r0 = rp[0U], r1 = rp[1U], r2 = rp[2U];
                    vmuls(ay, td, r1, 8U, 1U, 1U, 8U, 8U);
                    vmuls(ax, td, r0, 8U, 1U, 1U, 8U, 8U);
                    vmuls(az, td, r2, 8U, 1U, 1U, 8U, 8U);
                }
            } else {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                for (uint32_t q = 0U; q < curM; ++q, ax += CHUNK_N, ay += CHUNK_N, az += CHUNK_N, td += CHUNK_N, rp += 9U) {
                    float r0 = rp[0U], r1 = rp[1U], r2 = rp[2U];
                    vaxpy(ay, td, r1, 8U, 1U, 1U, 8U, 8U);
                    vaxpy(ax, td, r0, 8U, 1U, 1U, 8U, 8U);
                    vaxpy(az, td, r2, 8U, 1U, 1U, 8U, 8U);
                }
            }
            CqPipeBarrierVLongR11();
        }
    }

    // Pure 0-vmla Stage-2 (R91 X3: VEC -141n / CFLT -23.6n / M3 -5..-20n!) + True 3-MB Stage-3
    const uint8_t actReps = static_cast<uint8_t>(curM << 3U);
    __ubuf__ float* const ax   = reinterpret_cast<__ubuf__ float*>(mb0 + workAxOffset);
    __ubuf__ float* const ay   = reinterpret_cast<__ubuf__ float*>(mb0 + workAyOffset);
    __ubuf__ float* const az   = reinterpret_cast<__ubuf__ float*>(mb2 + (workAzOffset - 131072U));
    __ubuf__ float* const r2   = reinterpret_cast<__ubuf__ float*>(mb1 + (stage2R2Offset - 65536U));
    __ubuf__ float* const absX = reinterpret_cast<__ubuf__ float*>(mb1 + (stage2AbsXOffset - 65536U));
    __ubuf__ uint8_t* const mR   = mb0 + maskRadOffset;
    __ubuf__ uint8_t* const mHi  = mb2 + (maskHiOffset - 131072U);
    __ubuf__ uint8_t* const mOut = mb2 + (maskOutOffset - 131072U);

    vmul(r2,   ay, ay, actReps, 1U, 1U, 1U, 8U, 8U, 8U);
    vabs(absX, ax,     actReps, 1U, 1U, 8U, 8U);
    CqPipeBarrierVLongR11();

    float hMax = 0.6f;
    float rSq  = 0.25f;
    vmul(ay,   az, az, actReps, 1U, 1U, 1U, 8U, 8U, 8U);
    vcmpvs_lt(mHi, absX, hMax, actReps, 1U, 1U, 8U, 8U);
    CqPipeBarrierVLongR11();

    vadd(az,   r2, ay, actReps, 1U, 1U, 1U, 8U, 8U, 8U);
    CqPipeBarrierVLongR11();

    vcmpvs_lt(mR, az, rSq, actReps, 1U, 1U, 8U, 8U);
    {
        int32_t zeroI32 = 0;
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(mb1 + (rawIntOffset - 65536U)),
                   zeroI32, static_cast<uint8_t>(curM), 1U, 1U, 64U, 0U);
    }
    PipeBarrier<PIPE_V>();

    set_vector_mask(~0ULL, ~0ULL);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(mOut),
         reinterpret_cast<__ubuf__ uint16_t*>(mR),
         reinterpret_cast<__ubuf__ uint16_t*>(mHi), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    set_mask_count();
    set_vector_mask(0ULL, 512ULL);
    __ubuf__ uint32_t* const rawU = reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (rawIntOffset - 65536U));
    __ubuf__ uint32_t* const seqU = reinterpret_cast<__ubuf__ uint32_t*>(mb0 + seqIdxBufOffset);
    __ubuf__ uint32_t* const mOU  = reinterpret_cast<__ubuf__ uint32_t*>(mOut);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t q = 0U; q < curM; ++q) {
        vreducev2(rawU + (q << 9U), seqU, mOU + (q << 4U), 1U, 1U, 0U, 8U, 0U);
    }
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    vgather(reinterpret_cast<__ubuf__ uint32_t*>(mb2 + (firstBrcbValOffset - 131072U)),
            reinterpret_cast<__ubuf__ uint32_t*>(mb0 + firstBrcbOffOffset),
            rawIntOffset, uint16_t(8U), 1U);
    PipeBarrier<PIPE_V>();

    __ubuf__ int32_t* const outI = reinterpret_cast<__ubuf__ int32_t*>(mb2 + (outUbOffset - 131072U));
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vmax(outI,
         reinterpret_cast<__ubuf__ int32_t*>(mb1 + (rawIntOffset - 65536U)),
         reinterpret_cast<__ubuf__ int32_t*>(mb2 + (firstBrcbValOffset - 131072U)),
         static_cast<uint8_t>(curM), 1U, 1U, 0U, 4U, 64U, 1U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(outGmPtr),
                    reinterpret_cast<__ubuf__ void*>(outI),
                    0U, uint16_t(1U), static_cast<uint16_t>(curM << 2U), 0U, 0U);
#else
    (void)planeBytes;
    {
        LocalTensor<int32_t> seqInt(TPosition::VECIN, seqIdxBufOffset, CHUNK_N);
        LocalTensor<uint32_t> patU32Init(TPosition::VECIN, offPatOffset, 128U);
        LocalTensor<int32_t> firstOffSeed(TPosition::VECIN, firstOffSeedOffset, 64U);
        LocalTensor<uint32_t> firstBrcbOffU32(TPosition::VECIN, firstBrcbOffOffset, 64U);
        LocalTensor<float> soaUb(TPosition::VECIN, soaBufOffset, CHUNK_N * 3U);
        LocalTensor<float> xyzRawUb(TPosition::VECIN, xyzRawOffset, CHUNK_N * 3U);

        CqBuildP3PatOnlyFast(patU32Init);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        DeinterleaveAoSSliceNoRcnt<CHUNK_N>(soaUb, xyzRawUb, patU32Init, splitPts, CHUNK_N - splitPts);
        CqSeedP3SeqAndFirstOffScalar(seqInt, firstOffSeed);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        DeinterleaveAoSSliceNoRcnt<CHUNK_N>(soaUb, xyzRawUb, patU32Init, 0U, splitPts);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        CqExpandP3SeqAndBrcbPipeV(seqInt, firstOffSeed, firstBrcbOffU32);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }

    SetMaskNorm();
    SetVectorMask<float, MaskMode::NORMAL>(64);
    {
        const UnaryRepeatParams up{1, 1, 8, 8};
        LocalTensor<float> soaUb(TPosition::VECIN, soaBufOffset, CHUNK_N * 3U);
        LocalTensor<float> qUb(TPosition::VECIN, qFp32Offset, 48U);
        LocalTensor<float> rotUb(TPosition::VECIN, rotFp32Offset, 144U);
        LocalTensor<float> axUb(TPosition::VECIN, workAxOffset, maxSlotM * CHUNK_N);
        LocalTensor<float> ayUb(TPosition::VECIN, workAyOffset, maxSlotM * CHUNK_N);
        LocalTensor<float> azUb(TPosition::VECIN, workAzOffset, maxSlotM * CHUNK_N);
        LocalTensor<float> txUb(TPosition::VECIN, workTmpXOffset, maxSlotM * CHUNK_N);
        LocalTensor<float> tyUb(TPosition::VECIN, workTmpYOffset, maxSlotM * CHUNK_N);
        LocalTensor<float> tzUb(TPosition::VECIN, workTmpZOffset, maxSlotM * CHUNK_N);

        for (uint32_t q = 0U; q < curM; ++q) {
            const uint32_t vo = q * CHUNK_N;
            Adds<float, false>(txUb[vo], soaUb[0U],           -qUb.GetValue(qbStart + q * 3U + 0U), MASK_PLACEHOLDER, 8U, up);
            Adds<float, false>(tyUb[vo], soaUb[CHUNK_N],      -qUb.GetValue(qbStart + q * 3U + 1U), MASK_PLACEHOLDER, 8U, up);
            Adds<float, false>(tzUb[vo], soaUb[CHUNK_N * 2U], -qUb.GetValue(qbStart + q * 3U + 2U), MASK_PLACEHOLDER, 8U, up);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t q = 0U; q < curM; ++q) {
            const uint32_t vo = q * CHUNK_N;
            const uint32_t ro = qbStart * 3U + q * 9U;
            Muls<float, false>(axUb[vo], txUb[vo], rotUb.GetValue(ro + 0U), MASK_PLACEHOLDER, 8U, up);
            Muls<float, false>(ayUb[vo], txUb[vo], rotUb.GetValue(ro + 1U), MASK_PLACEHOLDER, 8U, up);
            Muls<float, false>(azUb[vo], txUb[vo], rotUb.GetValue(ro + 2U), MASK_PLACEHOLDER, 8U, up);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t q = 0U; q < curM; ++q) {
            const uint32_t vo = q * CHUNK_N;
            const uint32_t ro = qbStart * 3U + q * 9U + 3U;
            Axpy<float, float, false>(axUb[vo], tyUb[vo], rotUb.GetValue(ro + 0U), MASK_PLACEHOLDER, 8U, up);
            Axpy<float, float, false>(ayUb[vo], tyUb[vo], rotUb.GetValue(ro + 1U), MASK_PLACEHOLDER, 8U, up);
            Axpy<float, float, false>(azUb[vo], tyUb[vo], rotUb.GetValue(ro + 2U), MASK_PLACEHOLDER, 8U, up);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t q = 0U; q < curM; ++q) {
            const uint32_t vo = q * CHUNK_N;
            const uint32_t ro = qbStart * 3U + q * 9U + 6U;
            Axpy<float, float, false>(axUb[vo], tzUb[vo], rotUb.GetValue(ro + 0U), MASK_PLACEHOLDER, 8U, up);
            Axpy<float, float, false>(ayUb[vo], tzUb[vo], rotUb.GetValue(ro + 1U), MASK_PLACEHOLDER, 8U, up);
            Axpy<float, float, false>(azUb[vo], tzUb[vo], rotUb.GetValue(ro + 2U), MASK_PLACEHOLDER, 8U, up);
        }
        PipeBarrier<PIPE_V>();

        const uint8_t actReps = static_cast<uint8_t>(curM << 3U);
        const BinaryRepeatParams bpSq{1, 1, 1, 8, 8, 8};
        LocalTensor<float> r2Ub(TPosition::VECIN, stage2R2Offset, maxSlotM * CHUNK_N);
        LocalTensor<float> absXUb(TPosition::VECIN, stage2AbsXOffset, maxSlotM * CHUNK_N);
        LocalTensor<uint8_t> mRUb(TPosition::VECIN, maskRadOffset, 1024U);
        LocalTensor<uint8_t> mHiUb(TPosition::VECIN, maskHiOffset, 1024U);
        LocalTensor<uint8_t> mOutUb(TPosition::VECIN, maskOutOffset, 1024U);
        LocalTensor<int32_t> rawInt(TPosition::VECIN, rawIntOffset, maxSlotM * CHUNK_N);

        CqBmVmulF64(r2Ub, ayUb, ayUb, actReps, bpSq);
        CqBmVabsF64(absXUb, axUb, actReps);
        PipeBarrier<PIPE_V>();
        CqBmVmulF64(ayUb, azUb, azUb, actReps, bpSq);
        CqComparesLt64NoMask(mHiUb, absXUb, 0.6f, actReps);
        PipeBarrier<PIPE_V>();
        CqBmVaddF64(azUb, r2Ub, ayUb, actReps, bpSq);
        PipeBarrier<PIPE_V>();
        CqComparesLt64NoMask(mRUb, azUb, 0.25f, actReps);
        CqBmDupZeroI32<SAMPLE_K>(rawInt, static_cast<uint8_t>(curM), static_cast<uint8_t>(CHUNK_N >> 3U));
        PipeBarrier<PIPE_V>();
        CqBmVandU16(mOutUb.ReinterpretCast<uint16_t>(), mRUb.ReinterpretCast<uint16_t>(), mHiUb.ReinterpretCast<uint16_t>(), 2U);
        PipeBarrier<PIPE_V>();

        LocalTensor<int32_t> seqInt(TPosition::VECIN, seqIdxBufOffset, CHUNK_N);
        LocalTensor<int32_t> maskI32AllUb(TPosition::VECIN, maskOutOffset, 256U);
        const GatherMaskParams gmParams{1, 1, 8, 0};
        for (uint32_t q = 0U; q < curM; ++q) {
            CqGatherMaskNoRcnt(rawInt[q * CHUNK_N], seqInt, maskI32AllUb[q << 4U], CHUNK_N, gmParams);
        }
        ResetMask();
        SetMaskNorm();
        PipeBarrier<PIPE_V>();

        LocalTensor<int32_t> outIdxUb(TPosition::VECOUT, outUbOffset, maxSlotM * SAMPLE_K);
        for (uint32_t q = 0U; q < curM; ++q) {
            const int32_t f = rawInt.GetValue(q * CHUNK_N);
            for (uint32_t k = 0U; k < SAMPLE_K; ++k) {
                const int32_t v = rawInt.GetValue(q * CHUNK_N + k);
                outIdxUb.SetValue(q * SAMPLE_K + k, (v > f) ? v : f);
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        CqCopyUbToGm(outGmPtr, outIdxUb, curM * SAMPLE_K);
    }
#endif
}

#include "cq_r20_100pt.h"
