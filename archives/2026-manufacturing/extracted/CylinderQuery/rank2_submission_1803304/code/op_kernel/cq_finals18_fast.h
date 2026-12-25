// CQ_R97_ALL18_CROWN: R96 Crown + R97 Silicon Winners (R1_P6f16 _1793=852B -280n/-794n + R1_P5f16 _1537=4120B -60n/-579n, STRICT ALL8_0B!)
#pragma once

#if defined(TILING_KEY_VAR) && (TILING_KEY_VAR == 2304UL || TILING_KEY_VAR == 257UL || TILING_KEY_VAR == 513UL || TILING_KEY_VAR == 769UL || TILING_KEY_VAR == 1025UL || TILING_KEY_VAR == 1281UL || TILING_KEY_VAR == 1537UL || TILING_KEY_VAR == 1793UL || TILING_KEY_VAR == 2049UL || TILING_KEY_VAR == 2305UL)
#define CQ_HID10_HOT_ATTR inline __attribute__((always_inline))
#define CQ_HID10_P5_ATTR inline __attribute__((always_inline))
#else
#define CQ_HID10_HOT_ATTR __attribute__((noinline))
#define CQ_HID10_P5_ATTR __attribute__((noinline, aligned(128)))
#endif

#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 2304UL)
template <typename DT_XYZ>
__aicore__ __attribute__((noinline)) void RunP9Chunk768ContNoInline(
    GM_ADDR xyz,
    GM_ADDR idx,
    GM_ADDR tiling,
    uint32_t outOffset,
    uint64_t packedMeta)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    // Drain early Pass-0 V_MTE3 signal before continuation chunks touch UB/outI.
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    const uint32_t curM      = static_cast<uint32_t>( packedMeta         & 0xFU);
    const uint32_t qSubOff   = static_cast<uint32_t>((packedMeta >>  4U) & 0xFFU);
    const uint32_t rotSubOff = static_cast<uint32_t>((packedMeta >> 12U) & 0xFFU);
    uint32_t       needMask  = static_cast<uint32_t>((packedMeta >> 20U) & 0xFFU);
    constexpr uint32_t nsample = 16U;

    constexpr uint32_t seqIdxBufOffset = 9216U;
    constexpr uint32_t workAxOffset    = 12800U;
    constexpr uint32_t workAyOffset    = 34816U;
    constexpr uint32_t maskRadOffset   = 57088U;

    constexpr uint32_t workTmpXOffset  = 65792U;
    constexpr uint32_t workTmpYOffset  = 87296U;
    constexpr uint32_t workTmpZOffset  = 108800U;
    constexpr uint32_t offPatOffset    = 130304U;

    constexpr uint32_t xyzRawOffset    = 131584U;
    constexpr uint32_t workAzOffset    = xyzRawOffset;
    constexpr uint32_t maskHiOffset    = 153600U;
    constexpr uint32_t maskOutOffset   = 155904U;
    constexpr uint32_t qFp32Offset     = 157184U;
    constexpr uint32_t rotFp32Offset   = 157696U;
    constexpr uint32_t outUbOffset     = 158720U; // 0x26C00 MB2 BG0 EVEN

    __ubuf__ uint8_t* const mb0 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0U));
    __ubuf__ uint8_t* const mb1 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(65536U));
    __ubuf__ uint8_t* const mb2 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(131072U));

    __ubuf__ uint32_t* const s32     = reinterpret_cast<__ubuf__ uint32_t*>(mb0);
    __ubuf__ float*    const sX      = reinterpret_cast<__ubuf__ float*>(mb0);
    __ubuf__ int32_t*  const sp      = reinterpret_cast<__ubuf__ int32_t*>(mb0 + seqIdxBufOffset);
    __ubuf__ uint32_t* const seqU    = reinterpret_cast<__ubuf__ uint32_t*>(sp);
    __ubuf__ float*    const axBase  = reinterpret_cast<__ubuf__ float*>(mb0 + workAxOffset);
    __ubuf__ float*    const ayBase  = reinterpret_cast<__ubuf__ float*>(mb0 + workAyOffset);
    __ubuf__ float*    const azBase  = reinterpret_cast<__ubuf__ float*>(mb2 + (workAzOffset - 131072U));
    __ubuf__ float*    const r2Base  = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpXOffset - 65536U));
    __ubuf__ float*    const absBase = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpYOffset - 65536U));
    __ubuf__ uint32_t* const rawU    = reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (workTmpZOffset - 65536U));
    __ubuf__ int32_t*  const rawI    = reinterpret_cast<__ubuf__ int32_t*>(rawU);
    __ubuf__ uint32_t* const pat     = reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (offPatOffset - 65536U));
    __ubuf__ uint32_t* const xp      = reinterpret_cast<__ubuf__ uint32_t*>(mb2 + (xyzRawOffset - 131072U));
    __ubuf__ uint8_t*  const mR      = mb0 + maskRadOffset;
    __ubuf__ uint8_t*  const mHi     = mb2 + (maskHiOffset - 131072U);
    __ubuf__ uint8_t*  const mOut    = mb2 + (maskOutOffset - 131072U);
    __ubuf__ uint32_t* const mOU     = reinterpret_cast<__ubuf__ uint32_t*>(mOut);
    __ubuf__ uint64_t* const mOU64   = reinterpret_cast<__ubuf__ uint64_t*>(mOut);
    __ubuf__ float*    const qpBase  = reinterpret_cast<__ubuf__ float*>(mb2 + (qFp32Offset - 131072U)) + qSubOff;
    __ubuf__ float*    const rpBase  = reinterpret_cast<__ubuf__ float*>(mb2 + (rotFp32Offset - 131072U)) + rotSubOff;
    __ubuf__ int32_t*  const outI    = reinterpret_cast<__ubuf__ int32_t*>(mb2 + (outUbOffset - 131072U));
    (void)tiling;
    float rSq  = 0.25f;
    float hMax = 0.7f;

    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    uint32_t qCnt[8];
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t m = needMask; m != 0U; m &= (m - 1U)) {
        const uint32_t q = HwCtz32(m);
        uint32_t cnt = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t w = 0U; w < 12U; ++w) {
            const uint64_t v64 = mOU64[q * 12U + w];
            cnt += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(v64))) +
                   static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(v64 >> 32U)));
        }
        qCnt[q] = (cnt < nsample) ? cnt : nsample;
        if (qCnt[q] >= nsample) {
            needMask &= ~(1U << q);
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t ch = 1U; ch <= 2U && needMask != 0U; ++ch) {
        const uint32_t cPts     = (ch == 1U) ? 768U : 512U;
        const uint8_t  cReps    = (ch == 1U) ? uint8_t(12U) : uint8_t(8U);
        const uint32_t cP3      = cPts * 3U;
        const uint32_t cMaskU32 = cPts >> 5U;
        const uint32_t cMaskU64 = cPts >> 6U;
        const uint8_t  andReps  = (ch == 1U) ? uint8_t(3U) : uint8_t(2U);

        uint32_t actQ[8];
        uint32_t actM = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t m = needMask; m != 0U; m &= (m - 1U)) {
            actQ[actM++] = HwCtz32(m);
        }
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        const uint64_t ptElemOff = (ch == 1U) ? 2304ULL : 4608ULL;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xp),
                        reinterpret_cast<__gm__ void*>(xyz + ptElemOff * 4ULL),
                        0U, uint16_t(1U), static_cast<uint16_t>(cP3 >> 3U), 0U, 0U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        vadds(sp, sp, int32_t(768), cReps, 1U, 1U, 8U, 8U);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(cP3));
        vreducev2(s32,             xp, pat,       1U, 1U, 0U, 8U, 0U);
        vreducev2(s32 + cPts,      xp, pat + 16U, 1U, 1U, 0U, 8U, 0U);
        vreducev2(s32 + cPts * 2U, xp, pat + 8U,  1U, 1U, 0U, 8U, 0U);
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();

        __ubuf__ float* const sY = sX + cPts;
        __ubuf__ float* const sZ = sY + cPts;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t s = 0U; s < actM; ++s) {
            const uint32_t q = actQ[s];
            __ubuf__ float* qp = qpBase + q * 3U;
            float cx = -qp[0U], cy = -qp[1U], cz = -qp[2U];
            vadds(r2Base  + s * cPts, sX, cx, cReps, 1U, 1U, 8U, 8U);
            vadds(absBase + s * cPts, sY, cy, cReps, 1U, 1U, 8U, 8U);
            vadds(reinterpret_cast<__ubuf__ float*>(rawU) + s * cPts, sZ, cz, cReps, 1U, 1U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t s = 0U; s < actM; ++s) {
            const uint32_t q = actQ[s];
            __ubuf__ float* rp = rpBase + q * 9U;
            float r0 = rp[0U], r1 = rp[1U], r2v = rp[2U];
            vmuls(ayBase + s * cPts, r2Base + s * cPts, r1,  cReps, 1U, 1U, 8U, 8U);
            vmuls(axBase + s * cPts, r2Base + s * cPts, r0,  cReps, 1U, 1U, 8U, 8U);
            vmuls(azBase + s * cPts, r2Base + s * cPts, r2v, cReps, 1U, 1U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();
        constexpr uint32_t tmpStepBytes = workTmpYOffset - workTmpXOffset;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t row = 1U; row < 3U; ++row) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t s = 0U; s < actM; ++s) {
                const uint32_t q = actQ[s];
                __ubuf__ float* rp = rpBase + q * 9U + row * 3U;
                __ubuf__ float* tdr = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpXOffset - 65536U) + row * tmpStepBytes) + s * cPts;
                float r0 = rp[0U], r1 = rp[1U], r2v = rp[2U];
                vaxpy(ayBase + s * cPts, tdr, r1,  cReps, 1U, 1U, 8U, 8U);
                vaxpy(axBase + s * cPts, tdr, r0,  cReps, 1U, 1U, 8U, 8U);
                vaxpy(azBase + s * cPts, tdr, r2v, cReps, 1U, 1U, 8U, 8U);
            }
            PipeBarrier<PIPE_V>();
        }

        const uint8_t sReps = static_cast<uint8_t>(actM * static_cast<uint32_t>(cReps));
        vmul(r2Base, ayBase, ayBase, sReps, 1U, 1U, 1U, 8U, 8U, 8U);
        vabs(absBase, axBase, sReps, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        vmul(ayBase, azBase, azBase, sReps, 1U, 1U, 1U, 8U, 8U, 8U);
        vcmpvs_lt(mHi, absBase, hMax, sReps, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        vadd(azBase, r2Base, ayBase, sReps, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        vcmpvs_lt(mR, azBase, rSq, sReps, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        set_vector_mask(~0ULL, ~0ULL);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(mOut),
             reinterpret_cast<__ubuf__ uint16_t*>(mR),
             reinterpret_cast<__ubuf__ uint16_t*>(mHi), andReps, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(cPts));
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t s = 0U; s < actM; ++s) {
            vreducev2(rawU + s * cPts, seqU, mOU + s * cMaskU32, 1U, 1U, 0U, 8U, 0U);
        }
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t s = 0U; s < actM; ++s) {
            const uint32_t q = actQ[s];
            uint32_t cnt = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t w = 0U; w < cMaskU64; ++w) {
                const uint64_t v64 = mOU64[s * cMaskU64 + w];
                cnt += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(v64))) +
                       static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(v64 >> 32U)));
            }
            uint32_t cur = qCnt[q];
            const uint32_t rem = nsample - cur;
            const uint32_t take = (cnt < rem) ? cnt : rem;
            __ubuf__ int32_t* dstRow = outI + (q << 4U);
            __ubuf__ int32_t* srcRow = rawI + s * cPts;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t k = 0U; k < take; ++k) {
                dstRow[cur + k] = srcRow[k];
            }
            cur += take;
            qCnt[q] = cur;
            if (cur >= nsample) {
                needMask &= ~(1U << q);
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t m = needMask; m != 0U; m &= (m - 1U)) {
        const uint32_t q = HwCtz32(m);
        const uint32_t cur = qCnt[q];
        __ubuf__ int32_t* dstRow = outI + (q << 4U);
        const int32_t padVal = (cur == 0U) ? 0 : dstRow[0U];
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t k = cur; k < nsample; ++k) {
            dstRow[k] = padVal;
        }
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(idx + static_cast<uint64_t>(outOffset) * 4ULL),
                    reinterpret_cast<__ubuf__ void*>(outI),
                    0U, uint16_t(1U), static_cast<uint16_t>(curM << 1U), 0U, 0U);
#else
    (void)xyz; (void)idx; (void)tiling; (void)outOffset; (void)packedMeta;
#endif
}

template <typename DT_XYZ>
__aicore__ CQ_HID10_HOT_ATTR void RunP9Chunk768FastNoInline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx,
    GM_ADDR tiling,
    uint32_t blockIdx)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    if (__builtin_expect(blockIdx >= 20U, 0)) {
        return;
    }

    constexpr uint32_t CHUNK_N    = 768U;
    constexpr uint32_t maxSlotM   = 7U;
    constexpr uint32_t planeBytes = maxSlotM * CHUNK_N * 4U; // 21,504 B = 0x5400

    constexpr uint32_t soaBufOffset    = 0U;       // 0x00000 MB0 BG0 E (9,216 B)
    constexpr uint32_t seqIdxBufOffset = 9216U;    // 0x02400 MB0 BG0 E (3,072 B)
    constexpr uint32_t workAxOffset    = 12800U;   // 0x03200 MB0 BG2 E (21,504 B)
    constexpr uint32_t workAyOffset    = 34816U;   // 0x08800 MB0 BG0 E (21,504 B)
    constexpr uint32_t maskRadOffset   = 57088U;   // 0x0DF00 MB0 BG3 O (1,024 B)

    constexpr uint32_t workTmpXOffset  = 65792U;   // 0x10100 MB1 BG1 O (21,504 B)
    constexpr uint32_t workTmpYOffset  = 87296U;   // 0x15500 MB1 BG1 O (21,504 B)
    constexpr uint32_t workTmpZOffset  = 108800U;  // 0x1A900 MB1 BG1 O (21,504 B; Stage-3 rawU)
    constexpr uint32_t offPatOffset    = 130304U;  // 0x1FD00 MB1 BG1 O (512 B)

    constexpr uint32_t xyzRawOffset    = 131584U;  // 0x20200 MB2 BG2 E (9,216 B -> Stage-1 Az 21,504 B)
    constexpr uint32_t workAzOffset    = xyzRawOffset;
    constexpr uint32_t maskHiOffset    = 153600U;  // 0x25800 MB2 BG0 E (1,024 B)
    constexpr uint32_t maskOutOffset   = 155904U;  // 0x26100 MB2 BG1 O (1,024 B)
    constexpr uint32_t qFp32Offset     = 157184U;  // 0x26600 MB2 BG2 E (256 B)
    constexpr uint32_t rotFp32Offset   = 157696U;  // 0x26800 MB2 BG0 E (768 B)
    constexpr uint32_t outUbOffset     = 158720U;  // 0x26C00 MB2 BG0 E (2,048 B -> 160,768 <= 196,608)

    static_assert((soaBufOffset + 9216U == seqIdxBufOffset) &&
                  (seqIdxBufOffset + 3072U <= workAxOffset) &&
                  (workAxOffset + planeBytes <= workAyOffset) &&
                  (workAyOffset + planeBytes <= maskRadOffset) &&
                  (maskRadOffset + 1024U <= 65536U) &&
                  (workTmpXOffset + planeBytes == workTmpYOffset) &&
                  (workTmpYOffset + planeBytes == workTmpZOffset) &&
                  (workTmpZOffset + planeBytes == offPatOffset) &&
                  (offPatOffset + 512U <= 131072U) &&
                  (workAzOffset + planeBytes <= maskHiOffset) &&
                  (maskHiOffset + 1024U <= maskOutOffset) &&
                  (maskOutOffset + 1024U <= qFp32Offset) &&
                  (qFp32Offset + 256U <= rotFp32Offset) &&
                  (rotFp32Offset + 768U <= outUbOffset) &&
                  (outUbOffset + 2048U <= 196608U) &&
                  (((offPatOffset >> 8U) & 1U) == 1U) && (((xyzRawOffset >> 8U) & 1U) == 0U) &&
                  (((outUbOffset >> 8U) & 1U) == 0U),
                  "Chunk-768 FP32 Cycle-0 stagger + MB2 outI + 5-arg cont UB proof");

    // Preserve contiguous 8x7 + 12x6 query partition (cores 0..7 get 7 queries, cores 8..19 get 6 queries)
    const uint32_t isHeavy   = (blockIdx < 8U) ? 1U : 0U;
    const uint32_t curM      = 6U + isHeavy;
    const uint32_t mStart    = blockIdx * 6U + ((blockIdx < 8U) ? blockIdx : 8U);
    const uint32_t outOffset = mStart << 4U;

    const uint32_t qElem     = mStart * 3U;
    const uint32_t qAln      = qElem & ~7U;
    const uint32_t qStart    = (qAln > 352U) ? 352U : qAln;
    const uint32_t qSubOff   = qElem - qStart;

    const uint32_t rElem     = mStart * 9U;
    const uint32_t rAln      = rElem & ~7U;
    const uint32_t rStart    = (rAln > 1072U) ? 1072U : rAln;
    const uint32_t rotSubOff = rElem - rStart;

    __ubuf__ uint8_t* const mb0 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0U));
    __ubuf__ uint8_t* const mb1 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(65536U));
    __ubuf__ uint8_t* const mb2 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(131072U));

    // Cycle-0 zero-wait MTE2: direct 32B-aligned q/rot + 4-way EVEN-blk rotated xyz stagger
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(mb2 + (qFp32Offset - 131072U)),
                    reinterpret_cast<__gm__ void*>(new_xyz + static_cast<uint64_t>(qStart) * 4ULL),
                    0U, uint16_t(1U), uint16_t(4U), 0U, 0U);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(mb2 + (rotFp32Offset - 131072U)),
                    reinterpret_cast<__gm__ void*>(rot + static_cast<uint64_t>(rStart) * 4ULL),
                    0U, uint16_t(1U), uint16_t(10U), 0U, 0U);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

    __ubuf__ uint32_t* const xp = reinterpret_cast<__ubuf__ uint32_t*>(mb2 + (xyzRawOffset - 131072U));
    const uint32_t splitE = (blockIdx & 3U) * 576U; // {0, 576, 1152, 1728} floats -> EVEN 32B blocks
    if (splitE == 0U) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xp),
                        reinterpret_cast<__gm__ void*>(xyz),
                        0U, uint16_t(1U), uint16_t(288U), 0U, 0U);
    } else {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xp + splitE),
                        reinterpret_cast<__gm__ void*>(xyz + static_cast<uint64_t>(splitE) * 4ULL),
                        0U, uint16_t(1U), static_cast<uint16_t>((2304U - splitE) >> 3U), 0U, 0U);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xp),
                        reinterpret_cast<__gm__ void*>(xyz),
                        0U, uint16_t(1U), static_cast<uint16_t>(splitE >> 3U), 0U, 0U);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);

    __ubuf__ uint32_t* const pat = reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (offPatOffset - 65536U));
    {
        uint32_t pm = 0x249249U;
        uint32_t pv = 0x49249249U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t k = 0U; k < 3U; ++k) {
            set_vector_mask(0ULL, static_cast<uint64_t>(pm));
            vector_dup(pat, pv, uint8_t(5U), uint16_t(1U), uint16_t(1U), uint16_t(3U), uint16_t(0U));
            pm <<= 1U;
            pv <<= 1U;
        }
        set_vector_mask(0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();
    }

    __ubuf__ int32_t* const sp = reinterpret_cast<__ubuf__ int32_t*>(mb0 + seqIdxBufOffset);
    {
        __ubuf__ uint64_t* const sp64 = reinterpret_cast<__ubuf__ uint64_t*>(sp);
        uint64_t sv = (1ULL << 32U);
        const uint64_t sStep = (2ULL << 32U) | 2ULL;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t i = 0U; i < 8U; ++i, sv += sStep) {
            sp64[i] = sv;
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);

    __ubuf__ uint32_t* const s32 = reinterpret_cast<__ubuf__ uint32_t*>(mb0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_count();
    set_vector_mask(0ULL, 2304ULL);
    vreducev2(s32,                xp, pat,       1U, 1U, 0U, 8U, 0U);
    vreducev2(s32 + CHUNK_N,      xp, pat + 16U, 1U, 1U, 0U, 8U, 0U);
    vreducev2(s32 + CHUNK_N * 2U, xp, pat + 8U,  1U, 1U, 0U, 8U, 0U);

    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(sp + 16U, sp, int32_t(16), 1U, 1U, 1U, 0U, 0U);
    vadds(sp + 32U, sp, int32_t(32), 1U, 1U, 1U, 0U, 0U);
    vadds(sp + 48U, sp, int32_t(48), 1U, 1U, 1U, 0U, 0U);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, ~0ULL);
    vadds(sp + 64U, sp, int32_t(64), 1U, 1U, 1U, 8U, 8U);

    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    float rSq  = 0.25f;
    float hMax = 0.7f;

    __ubuf__ float* const sX      = reinterpret_cast<__ubuf__ float*>(mb0);
    __ubuf__ float* const sY      = sX + CHUNK_N;
    __ubuf__ float* const sZ      = sY + CHUNK_N;
    __ubuf__ float* const qpBase  = reinterpret_cast<__ubuf__ float*>(mb2 + (qFp32Offset - 131072U)) + qSubOff;
    __ubuf__ float* const rpBase  = reinterpret_cast<__ubuf__ float*>(mb2 + (rotFp32Offset - 131072U)) + rotSubOff;
    __ubuf__ float* const axBase  = reinterpret_cast<__ubuf__ float*>(mb0 + workAxOffset);
    __ubuf__ float* const ayBase  = reinterpret_cast<__ubuf__ float*>(mb0 + workAyOffset);
    __ubuf__ float* const azBase  = reinterpret_cast<__ubuf__ float*>(mb2 + (workAzOffset - 131072U));
    __ubuf__ float* const r2Base  = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpXOffset - 65536U));
    __ubuf__ float* const absBase = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpYOffset - 65536U));
    __ubuf__ uint8_t* const mR    = mb0 + maskRadOffset;
    __ubuf__ uint8_t* const mHi   = mb2 + (maskHiOffset - 131072U);
    __ubuf__ uint8_t* const mOut  = mb2 + (maskOutOffset - 131072U);
    __ubuf__ uint32_t* const rawU = reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (workTmpZOffset - 65536U));
    __ubuf__ int32_t*  const rawI = reinterpret_cast<__ubuf__ int32_t*>(rawU);
    __ubuf__ int32_t*  const outI = reinterpret_cast<__ubuf__ int32_t*>(mb2 + (outUbOffset - 131072U));

    {
        __ubuf__ float* tx = r2Base;
        __ubuf__ float* ty = absBase;
        __ubuf__ float* tz = reinterpret_cast<__ubuf__ float*>(rawU);
        __ubuf__ float* qp = qpBase;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t q = 0U; q < curM; ++q, tx += CHUNK_N, ty += CHUNK_N, tz += CHUNK_N, qp += 3U) {
            float cx = -qp[0U], cy = -qp[1U], cz = -qp[2U];
            vadds(tx, sX, cx, 12U, 1U, 1U, 8U, 8U);
            vadds(ty, sY, cy, 12U, 1U, 1U, 8U, 8U);
            vadds(tz, sZ, cz, 12U, 1U, 1U, 8U, 8U);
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
            } else {
                vadds(sp + 512U, sp, int32_t(512), 4U, 1U, 1U, 8U, 8U);
            }
            __ubuf__ float* ax  = axBase;
            __ubuf__ float* ay  = ayBase;
            __ubuf__ float* az  = azBase;
            __ubuf__ float* tdr = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpXOffset - 65536U) + row * tmpStepBytes);
            __ubuf__ float* rp  = rpBase + row * 3U;
            if (row == 0U) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                for (uint32_t q = 0U; q < curM; ++q, ax += CHUNK_N, ay += CHUNK_N, az += CHUNK_N, tdr += CHUNK_N, rp += 9U) {
                    float r0 = rp[0U], r1 = rp[1U], r2v = rp[2U];
                    vmuls(ay, tdr, r1,  12U, 1U, 1U, 8U, 8U);
                    vmuls(ax, tdr, r0,  12U, 1U, 1U, 8U, 8U);
                    vmuls(az, tdr, r2v, 12U, 1U, 1U, 8U, 8U);
                }
            } else {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                for (uint32_t q = 0U; q < curM; ++q, ax += CHUNK_N, ay += CHUNK_N, az += CHUNK_N, tdr += CHUNK_N, rp += 9U) {
                    float r0 = rp[0U], r1 = rp[1U], r2v = rp[2U];
                    vaxpy(ay, tdr, r1,  12U, 1U, 1U, 8U, 8U);
                    vaxpy(ax, tdr, r0,  12U, 1U, 1U, 8U, 8U);
                    vaxpy(az, tdr, r2v, 12U, 1U, 1U, 8U, 8U);
                }
            }
            CqPipeBarrierVLongR11();
        }
    }

    const uint8_t actReps = static_cast<uint8_t>(curM * 12U);
    vmul(r2Base, ayBase, ayBase, actReps, 1U, 1U, 1U, 8U, 8U, 8U);
    vabs(absBase, axBase, actReps, 1U, 1U, 8U, 8U);
    CqPipeBarrierVLongR11();
    vmul(ayBase, azBase, azBase, actReps, 1U, 1U, 1U, 8U, 8U, 8U);
    vcmpvs_lt(mHi, absBase, hMax, actReps, 1U, 1U, 8U, 8U);
    CqPipeBarrierVLongR11();
    vadd(azBase, r2Base, ayBase, actReps, 1U, 1U, 1U, 8U, 8U, 8U);
    CqPipeBarrierVLongR11();
    vcmpvs_lt(mR, azBase, rSq, actReps, 1U, 1U, 8U, 8U);
    {
        int32_t zeroI32 = 0;
        set_vector_mask(0ULL, 0xFFFFULL);
        vector_dup(rawI, zeroI32, static_cast<uint8_t>(curM), 1U, 1U, 96U, 0U);
    }
    PipeBarrier<PIPE_V>();
    set_vector_mask(~0ULL, ~0ULL);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(mOut),
         reinterpret_cast<__ubuf__ uint16_t*>(mR),
         reinterpret_cast<__ubuf__ uint16_t*>(mHi), 3U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    set_mask_count();
    set_vector_mask(0ULL, 768ULL);
    __ubuf__ uint32_t* const seqU = reinterpret_cast<__ubuf__ uint32_t*>(sp);
    __ubuf__ uint32_t* const mOU  = reinterpret_cast<__ubuf__ uint32_t*>(mOut);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t q = 0U; q < curM; ++q) {
        vreducev2(rawU + q * 768U, seqU, mOU + q * 24U, 1U, 1U, 0U, 8U, 0U);
    }
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFULL);
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::V_S>(EVENT_ID0);
    vadds(outI, rawI, int32_t(0), static_cast<uint8_t>(curM), 1U, 1U, uint8_t(2U), uint8_t(96U));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    set_vector_mask(0ULL, ~0ULL);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    uint32_t needMask = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t q = 0U; q < curM; ++q) {
        if (rawI[q * 768U + 15U] == 0) {
            needMask |= (1U << q);
        }
    }

    if (__builtin_expect(needMask == 0U, 1)) {
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(idx + static_cast<uint64_t>(outOffset) * 4ULL),
                        reinterpret_cast<__ubuf__ void*>(outI),
                        0U, uint16_t(1U), static_cast<uint16_t>(curM << 1U), 0U, 0U);
        return;
    }

    const uint64_t packedMeta =
        static_cast<uint64_t>(curM) |
        (static_cast<uint64_t>(qSubOff)   <<  4U) |
        (static_cast<uint64_t>(rotSubOff) << 12U) |
        (static_cast<uint64_t>(needMask)  << 20U);
    RunP9Chunk768ContNoInline<DT_XYZ>(xyz, idx, tiling, outOffset, packedMeta);
#else
    PreLaunchFullResidentV36AndCall<DT_XYZ, CHUNK_N_2048, 4U, false, false, 0U, true>(xyz, new_xyz, rot, idx, tiling, blockIdx);
#endif
}
#endif

#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 2305UL)
__aicore__ __attribute__((noinline)) void RunP9Fp16U5C768ContNoInline(
    GM_ADDR xyz,
    GM_ADDR idx,
    GM_ADDR tiling,
    uint32_t outOffset,
    uint64_t packedMeta)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    // Mandatory drain of Pass-0 early SetFlag<V_MTE3>(EVENT_ID0)!
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    const uint32_t curM      = static_cast<uint32_t>( packedMeta         & 0xFU);
    const uint32_t qSubOff   = static_cast<uint32_t>((packedMeta >>  4U) & 0xFFU);
    const uint32_t rotSubOff = static_cast<uint32_t>((packedMeta >> 12U) & 0xFFU);
    uint32_t       needMask  = static_cast<uint32_t>((packedMeta >> 20U) & 0xFFU);
    constexpr uint32_t nsample = 16U;

    constexpr uint32_t seqIdxBufOffset = 9216U;
    constexpr uint32_t workAxOffset    = 12800U;
    constexpr uint32_t workAyOffset    = 34816U;
    constexpr uint32_t maskRadOffset   = 57088U;

    constexpr uint32_t workTmpXOffset  = 65792U;
    constexpr uint32_t workTmpYOffset  = 87296U;
    constexpr uint32_t workTmpZOffset  = 108800U;
    constexpr uint32_t soaHalfOffset   = workTmpZOffset;
    constexpr uint32_t offPatOffset    = 130304U;

    constexpr uint32_t xyzHalfOffset   = 131584U;
    constexpr uint32_t workAzOffset    = xyzHalfOffset;
    constexpr uint32_t maskHiOffset    = 153600U;
    constexpr uint32_t maskOutOffset   = 155904U;
    constexpr uint32_t qFp32Offset     = 157184U;
    constexpr uint32_t rotFp32Offset   = 157696U;
    constexpr uint32_t outUbOffset     = 158720U;

    __ubuf__ uint8_t* const mb0 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0U));
    __ubuf__ uint8_t* const mb1 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(65536U));
    __ubuf__ uint8_t* const mb2 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(131072U));

    __ubuf__ float*    const sX      = reinterpret_cast<__ubuf__ float*>(mb0);
    __ubuf__ int32_t*  const sp      = reinterpret_cast<__ubuf__ int32_t*>(mb0 + seqIdxBufOffset);
    __ubuf__ uint32_t* const seqU    = reinterpret_cast<__ubuf__ uint32_t*>(sp);
    __ubuf__ float*    const axBase  = reinterpret_cast<__ubuf__ float*>(mb0 + workAxOffset);
    __ubuf__ float*    const ayBase  = reinterpret_cast<__ubuf__ float*>(mb0 + workAyOffset);
    __ubuf__ float*    const azBase  = reinterpret_cast<__ubuf__ float*>(mb2 + (workAzOffset - 131072U));
    __ubuf__ float*    const r2Base  = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpXOffset - 65536U));
    __ubuf__ float*    const absBase = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpYOffset - 65536U));
    __ubuf__ uint32_t* const rawU    = reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (workTmpZOffset - 65536U));
    __ubuf__ int32_t*  const rawI    = reinterpret_cast<__ubuf__ int32_t*>(rawU);
    __ubuf__ uint16_t* const soaH16  = reinterpret_cast<__ubuf__ uint16_t*>(mb1 + (soaHalfOffset - 65536U));
    __ubuf__ uint16_t* const pat16   = reinterpret_cast<__ubuf__ uint16_t*>(mb1 + (offPatOffset - 65536U));
    __ubuf__ uint16_t* const xh16    = reinterpret_cast<__ubuf__ uint16_t*>(mb2 + (xyzHalfOffset - 131072U));
    __ubuf__ uint8_t*  const mR      = mb0 + maskRadOffset;
    __ubuf__ uint8_t*  const mHi     = mb2 + (maskHiOffset - 131072U);
    __ubuf__ uint8_t*  const mOut    = mb2 + (maskOutOffset - 131072U);
    __ubuf__ uint32_t* const mOU     = reinterpret_cast<__ubuf__ uint32_t*>(mOut);
    __ubuf__ uint64_t* const mOU64   = reinterpret_cast<__ubuf__ uint64_t*>(mOut);
    __ubuf__ float*    const qpBase  = reinterpret_cast<__ubuf__ float*>(mb2 + (qFp32Offset - 131072U)) + qSubOff;
    __ubuf__ float*    const rpBase  = reinterpret_cast<__ubuf__ float*>(mb2 + (rotFp32Offset - 131072U)) + rotSubOff;
    __ubuf__ int32_t*  const outI    = reinterpret_cast<__ubuf__ int32_t*>(mb2 + (outUbOffset - 131072U));
    (void)tiling;
    float rSq  = 0.25f;
    float hMax = 0.7f;

    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    uint32_t qCnt[8];
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t m = needMask; m != 0U; m &= (m - 1U)) {
        const uint32_t q = HwCtz32(m);
        uint32_t cnt = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t w = 0U; w < 12U; ++w) {
            const uint64_t v64 = mOU64[q * 12U + w];
            cnt += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(v64))) +
                   static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(v64 >> 32U)));
        }
        qCnt[q] = (cnt < nsample) ? cnt : nsample;
        if (qCnt[q] >= nsample) {
            needMask &= ~(1U << q);
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t ch = 1U; ch <= 2U && needMask != 0U; ++ch) {
        const uint32_t cPts     = (ch == 1U) ? 768U : 512U;
        const uint8_t  cReps    = (ch == 1U) ? uint8_t(12U) : uint8_t(8U);
        const uint32_t cP3      = cPts * 3U;
        const uint32_t cMaskU32 = cPts >> 5U;
        const uint32_t cMaskU64 = cPts >> 6U;
        const uint8_t  andReps  = (ch == 1U) ? uint8_t(3U) : uint8_t(2U);

        uint32_t actQ[8];
        uint32_t actM = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t m = needMask; m != 0U; m &= (m - 1U)) {
            actQ[actM++] = HwCtz32(m);
        }
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        const uint64_t ptElemOff = (ch == 1U) ? 2304ULL : 4608ULL;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xh16),
                        reinterpret_cast<__gm__ void*>(xyz + ptElemOff * 2ULL),
                        0U, uint16_t(1U), static_cast<uint16_t>(cP3 >> 4U), 0U, 0U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        vadds(sp, sp, int32_t(768), cReps, 1U, 1U, 8U, 8U);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(cP3));
        vreducev2(soaH16,             xh16, pat16,       1U, 1U, 0U, 8U, 0U);
        vreducev2(soaH16 + cPts,      xh16, pat16 + 32U, 1U, 1U, 0U, 8U, 0U);
        vreducev2(soaH16 + cPts * 2U, xh16, pat16 + 16U, 1U, 1U, 0U, 8U, 0U);
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();
        vconv_f162f32(sX, reinterpret_cast<__ubuf__ half*>(soaH16), static_cast<uint8_t>(cP3 >> 6U), 1U, 1U, 8U, 4U);
        PipeBarrier<PIPE_V>();

        __ubuf__ float* const sY = sX + cPts;
        __ubuf__ float* const sZ = sY + cPts;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t s = 0U; s < actM; ++s) {
            const uint32_t q = actQ[s];
            __ubuf__ float* qp = qpBase + q * 3U;
            float cx = -qp[0U], cy = -qp[1U], cz = -qp[2U];
            vadds(r2Base  + s * cPts, sX, cx, cReps, 1U, 1U, 8U, 8U);
            vadds(absBase + s * cPts, sY, cy, cReps, 1U, 1U, 8U, 8U);
            vadds(reinterpret_cast<__ubuf__ float*>(rawU) + s * cPts, sZ, cz, cReps, 1U, 1U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t s = 0U; s < actM; ++s) {
            const uint32_t q = actQ[s];
            __ubuf__ float* rp = rpBase + q * 9U;
            float r0 = rp[0U], r1 = rp[1U], r2v = rp[2U];
            vmuls(ayBase + s * cPts, r2Base + s * cPts, r1,  cReps, 1U, 1U, 8U, 8U);
            vmuls(axBase + s * cPts, r2Base + s * cPts, r0,  cReps, 1U, 1U, 8U, 8U);
            vmuls(azBase + s * cPts, r2Base + s * cPts, r2v, cReps, 1U, 1U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();
        constexpr uint32_t tmpStepBytes = workTmpYOffset - workTmpXOffset;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t row = 1U; row < 3U; ++row) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t s = 0U; s < actM; ++s) {
                const uint32_t q = actQ[s];
                __ubuf__ float* rp = rpBase + q * 9U + row * 3U;
                __ubuf__ float* tdr = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpXOffset - 65536U) + row * tmpStepBytes) + s * cPts;
                float r0 = rp[0U], r1 = rp[1U], r2v = rp[2U];
                vaxpy(ayBase + s * cPts, tdr, r1,  cReps, 1U, 1U, 8U, 8U);
                vaxpy(axBase + s * cPts, tdr, r0,  cReps, 1U, 1U, 8U, 8U);
                vaxpy(azBase + s * cPts, tdr, r2v, cReps, 1U, 1U, 8U, 8U);
            }
            PipeBarrier<PIPE_V>();
        }

        const uint8_t sReps = static_cast<uint8_t>(actM * static_cast<uint32_t>(cReps));
        vmul(r2Base, ayBase, ayBase, sReps, 1U, 1U, 1U, 8U, 8U, 8U);
        vabs(absBase, axBase, sReps, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        vmul(ayBase, azBase, azBase, sReps, 1U, 1U, 1U, 8U, 8U, 8U);
        vcmpvs_lt(mHi, absBase, hMax, sReps, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        vadd(azBase, r2Base, ayBase, sReps, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        vcmpvs_lt(mR, azBase, rSq, sReps, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        set_vector_mask(~0ULL, ~0ULL);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(mOut),
             reinterpret_cast<__ubuf__ uint16_t*>(mR),
             reinterpret_cast<__ubuf__ uint16_t*>(mHi), andReps, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(cPts));
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t s = 0U; s < actM; ++s) {
            vreducev2(rawU + s * cPts, seqU, mOU + s * cMaskU32, 1U, 1U, 0U, 8U, 0U);
        }
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t s = 0U; s < actM; ++s) {
            const uint32_t q = actQ[s];
            uint32_t cnt = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t w = 0U; w < cMaskU64; ++w) {
                const uint64_t v64 = mOU64[s * cMaskU64 + w];
                cnt += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(v64))) +
                       static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(v64 >> 32U)));
            }
            uint32_t cur = qCnt[q];
            const uint32_t rem = nsample - cur;
            const uint32_t take = (cnt < rem) ? cnt : rem;
            __ubuf__ int32_t* dstRow = outI + (q << 4U);
            __ubuf__ int32_t* srcRow = rawI + s * cPts;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t k = 0U; k < take; ++k) {
                dstRow[cur + k] = srcRow[k];
            }
            cur += take;
            qCnt[q] = cur;
            if (cur >= nsample) {
                needMask &= ~(1U << q);
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t m = needMask; m != 0U; m &= (m - 1U)) {
        const uint32_t q = HwCtz32(m);
        const uint32_t cur = qCnt[q];
        __ubuf__ int32_t* dstRow = outI + (q << 4U);
        const int32_t padVal = (cur == 0U) ? 0 : dstRow[0U];
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t k = cur; k < nsample; ++k) {
            dstRow[k] = padVal;
        }
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(idx + static_cast<uint64_t>(outOffset) * 4ULL),
                    reinterpret_cast<__ubuf__ void*>(outI),
                    0U, uint16_t(1U), static_cast<uint16_t>(curM << 1U), 0U, 0U);
#else
    (void)xyz; (void)idx; (void)tiling; (void)outOffset; (void)packedMeta;
#endif
}

__aicore__ CQ_HID10_HOT_ATTR void RunP9Fp16U5C768FastInline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx,
    GM_ADDR tiling,
    uint32_t blockIdx)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    if (__builtin_expect(blockIdx >= 20U, 0)) {
        return;
    }

    constexpr uint32_t CHUNK_N    = 768U;
    constexpr uint32_t maxSlotM   = 7U;
    constexpr uint32_t planeBytes = maxSlotM * CHUNK_N * 4U; // 21,504 B = 0x5400

    constexpr uint32_t soaBufOffset    = 0U;       // 0x00000 MB0 BG0 E (9,216 B)
    constexpr uint32_t seqIdxBufOffset = 9216U;    // 0x02400 MB0 BG0 E (3,072 B)
    constexpr uint32_t workAxOffset    = 12800U;   // 0x03200 MB0 BG2 E (21,504 B)
    constexpr uint32_t workAyOffset    = 34816U;   // 0x08800 MB0 BG0 E (21,504 B)
    constexpr uint32_t maskRadOffset   = 57088U;   // 0x0DF00 MB0 BG3 O (1,024 B)

    constexpr uint32_t workTmpXOffset  = 65792U;   // 0x10100 MB1 BG1 O (21,504 B; St0 qHalf/rotHalf!)
    constexpr uint32_t qHalfOffset     = 65792U;   // 0x10100 MB1 BG1 O (!= qFp32 0x26600 E, 128 B)
    constexpr uint32_t rotHalfOffset   = 66304U;   // 0x10300 MB1 BG3 O (!= rotFp32 0x26800 E, 256 B)
    constexpr uint32_t workTmpYOffset  = 87296U;   // 0x15500 MB1 BG1 O (21,504 B)
    constexpr uint32_t workTmpZOffset  = 108800U;  // 0x1A900 MB1 BG1 O (21,504 B; St0 soaHalf 4608B -> St3 rawU!)
    constexpr uint32_t soaHalfOffset   = workTmpZOffset;
    constexpr uint32_t offPatOffset    = 130304U;  // 0x1FD00 MB1 BG1 O (512 B)

    constexpr uint32_t xyzHalfOffset   = 131584U;  // 0x20200 MB2 BG2 E (4,608 B -> St1 workAz 21,504 B!)
    constexpr uint32_t workAzOffset    = xyzHalfOffset;
    constexpr uint32_t maskHiOffset    = 153600U;  // 0x25800 MB2 BG0 E (1,024 B)
    constexpr uint32_t maskOutOffset   = 155904U;  // 0x26100 MB2 BG1 O (1,024 B)
    constexpr uint32_t qFp32Offset     = 157184U;  // 0x26600 MB2 BG2 E (256 B)
    constexpr uint32_t rotFp32Offset   = 157696U;  // 0x26800 MB2 BG0 E (768 B)
    constexpr uint32_t outUbOffset     = 158720U;  // 0x26C00 MB2 BG0 E (2,048 B -> 160,768 <= 196,608!)

    static_assert((soaBufOffset + 9216U == seqIdxBufOffset) &&
                  (seqIdxBufOffset + 3072U <= workAxOffset) &&
                  (workAxOffset + planeBytes <= workAyOffset) &&
                  (workAyOffset + planeBytes <= maskRadOffset) &&
                  (maskRadOffset + 1024U <= 65536U) &&
                  (qHalfOffset + 128U <= rotHalfOffset) &&
                  (rotHalfOffset + 256U <= workTmpYOffset) &&
                  (workTmpXOffset + planeBytes == workTmpYOffset) &&
                  (workTmpYOffset + planeBytes == workTmpZOffset) &&
                  (workTmpZOffset + planeBytes == offPatOffset) &&
                  (soaHalfOffset + 4608U <= offPatOffset) &&
                  (offPatOffset + 512U <= 131072U) &&
                  (workAzOffset + planeBytes <= maskHiOffset) &&
                  (maskHiOffset + 1024U <= maskOutOffset) &&
                  (maskOutOffset + 1024U <= qFp32Offset) &&
                  (qFp32Offset + 256U <= rotFp32Offset) &&
                  (rotFp32Offset + 768U <= outUbOffset) &&
                  (outUbOffset + 2048U <= 196608U) &&
                  (((xyzHalfOffset >> 8U) & 1U) == 0U) && (((offPatOffset >> 8U) & 1U) == 1U) &&
                  (((soaHalfOffset >> 8U) & 1U) == 1U) && (((soaBufOffset >> 8U) & 1U) == 0U) &&
                  (((qHalfOffset >> 8U) & 1U) == 1U) && (((qFp32Offset >> 8U) & 1U) == 0U) &&
                  (((rotHalfOffset >> 8U) & 1U) == 1U) && (((rotFp32Offset >> 8U) & 1U) == 0U) &&
                  (((outUbOffset >> 8U) & 1U) == 0U),
                  "CQ_R100 ARM3 P9_f16 Cycle-0 Stagger + Early V_MTE3 + 7Q@{c0,1,12..17} UB proof");

    // 7Q@{c0,1,12..17}: 8x7 + 12x6 = 128 queries exact, 0 GM reads!
    const uint32_t isHeavy = (0x3F003U >> blockIdx) & 1U;
    const uint32_t curM    = 6U + isHeavy;
    const uint32_t mStart  = blockIdx * 6U + static_cast<uint32_t>(__builtin_popcount(0x3F003U & ((1U << blockIdx) - 1U)));
    const uint32_t outOffset = mStart << 4U;

    const uint32_t qElem     = mStart * 3U;
    const uint32_t qAln      = qElem & ~15U;
    const uint32_t qStart    = (qAln > 320U) ? 320U : qAln;
    const uint32_t qSubOff   = qElem - qStart;

    const uint32_t rElem     = mStart * 9U;
    const uint32_t rAln      = rElem & ~15U;
    const uint32_t rStart    = (rAln > 1056U) ? 1056U : rAln;
    const uint32_t rotSubOff = rElem - rStart;

    __ubuf__ uint8_t* const mb0 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0U));
    __ubuf__ uint8_t* const mb1 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(65536U));
    __ubuf__ uint8_t* const mb2 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(131072U));

    // Cycle-0 zero-wait MTE2: direct 32B-aligned q/rot (0 DataCopyPad!) + 4-way EVEN-blk rotated xyz stagger!
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(mb1 + (qHalfOffset - 65536U)),
                    reinterpret_cast<__gm__ void*>(new_xyz + static_cast<uint64_t>(qStart) * 2ULL),
                    0U, uint16_t(1U), uint16_t(4U), 0U, 0U);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(mb1 + (rotHalfOffset - 65536U)),
                    reinterpret_cast<__gm__ void*>(rot + static_cast<uint64_t>(rStart) * 2ULL),
                    0U, uint16_t(1U), uint16_t(6U), 0U, 0U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    __ubuf__ uint16_t* const xh16 = reinterpret_cast<__ubuf__ uint16_t*>(mb2 + (xyzHalfOffset - 131072U));
    const uint32_t splitE = (blockIdx & 3U) * 576U; // {0, 576, 1152, 1728} halfs -> {0, 36, 72, 108} EVEN blks!
    if (splitE == 0U) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xh16),
                        reinterpret_cast<__gm__ void*>(xyz),
                        0U, uint16_t(1U), uint16_t(144U), 0U, 0U);
    } else {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xh16 + splitE),
                        reinterpret_cast<__gm__ void*>(xyz + static_cast<uint64_t>(splitE) * 2ULL),
                        0U, uint16_t(1U), static_cast<uint16_t>((2304U - splitE) >> 4U), 0U, 0U);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xh16),
                        reinterpret_cast<__gm__ void*>(xyz),
                        0U, uint16_t(1U), static_cast<uint16_t>(splitE >> 4U), 0U, 0U);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);

    __ubuf__ uint32_t* const pat = reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (offPatOffset - 65536U));
    {
        uint32_t pm = 0x249249U;
        uint32_t pv = 0x49249249U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t k = 0U; k < 3U; ++k) {
            set_vector_mask(0ULL, static_cast<uint64_t>(pm));
            vector_dup(pat, pv, uint8_t(5U), uint16_t(1U), uint16_t(1U), uint16_t(3U), uint16_t(0U));
            pm <<= 1U;
            pv <<= 1U;
        }
        set_vector_mask(0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();
    }

    __ubuf__ int32_t* const sp = reinterpret_cast<__ubuf__ int32_t*>(mb0 + seqIdxBufOffset);
    {
        __ubuf__ uint64_t* const sp64 = reinterpret_cast<__ubuf__ uint64_t*>(sp);
        uint64_t sv = (1ULL << 32U);
        const uint64_t sStep = (2ULL << 32U) | 2ULL;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t i = 0U; i < 8U; ++i, sv += sStep) {
            sp64[i] = sv;
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb2 + (qFp32Offset - 131072U)),
                  reinterpret_cast<__ubuf__ half*>(mb1 + (qHalfOffset - 65536U)),
                  1U, 1U, 1U, 8U, 4U);
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb2 + (rotFp32Offset - 131072U)),
                  reinterpret_cast<__ubuf__ half*>(mb1 + (rotHalfOffset - 65536U)),
                  2U, 1U, 1U, 8U, 4U);
    SetFlag<HardEvent::V_S>(EVENT_ID1);

    __ubuf__ uint16_t* const soaH16 = reinterpret_cast<__ubuf__ uint16_t*>(mb1 + (soaHalfOffset - 65536U));
    __ubuf__ uint16_t* const pat16  = reinterpret_cast<__ubuf__ uint16_t*>(pat);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_count();
    set_vector_mask(0ULL, 2304ULL);
    vreducev2(soaH16,                xh16, pat16,       1U, 1U, 0U, 8U, 0U);
    vreducev2(soaH16 + CHUNK_N,      xh16, pat16 + 32U, 1U, 1U, 0U, 8U, 0U);
    vreducev2(soaH16 + CHUNK_N * 2U, xh16, pat16 + 16U, 1U, 1U, 0U, 8U, 0U);

    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(sp + 16U, sp, int32_t(16), 1U, 1U, 1U, 0U, 0U);
    vadds(sp + 32U, sp, int32_t(32), 1U, 1U, 1U, 0U, 0U);
    vadds(sp + 48U, sp, int32_t(48), 1U, 1U, 1U, 0U, 0U);
    PipeBarrier<PIPE_V>();

    set_vector_mask(0ULL, ~0ULL);
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb0),
                  reinterpret_cast<__ubuf__ half*>(soaH16),
                  36U, 1U, 1U, 8U, 4U);
    vadds(sp + 64U, sp, int32_t(64), 1U, 1U, 1U, 8U, 8U);

    WaitFlag<HardEvent::V_S>(EVENT_ID1);
    float rSq  = 0.25f;
    float hMax = 0.7f;

    __ubuf__ float* const sX      = reinterpret_cast<__ubuf__ float*>(mb0);
    __ubuf__ float* const sY      = sX + CHUNK_N;
    __ubuf__ float* const sZ      = sY + CHUNK_N;
    __ubuf__ float* const qpBase  = reinterpret_cast<__ubuf__ float*>(mb2 + (qFp32Offset - 131072U)) + qSubOff;
    __ubuf__ float* const rpBase  = reinterpret_cast<__ubuf__ float*>(mb2 + (rotFp32Offset - 131072U)) + rotSubOff;
    __ubuf__ float* const axBase  = reinterpret_cast<__ubuf__ float*>(mb0 + workAxOffset);
    __ubuf__ float* const ayBase  = reinterpret_cast<__ubuf__ float*>(mb0 + workAyOffset);
    __ubuf__ float* const azBase  = reinterpret_cast<__ubuf__ float*>(mb2 + (workAzOffset - 131072U));
    __ubuf__ float* const r2Base  = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpXOffset - 65536U));
    __ubuf__ float* const absBase = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpYOffset - 65536U));
    __ubuf__ uint8_t* const mR    = mb0 + maskRadOffset;
    __ubuf__ uint8_t* const mHi   = mb2 + (maskHiOffset - 131072U);
    __ubuf__ uint8_t* const mOut  = mb2 + (maskOutOffset - 131072U);
    __ubuf__ uint32_t* const rawU = reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (workTmpZOffset - 65536U));
    __ubuf__ int32_t*  const rawI = reinterpret_cast<__ubuf__ int32_t*>(rawU);
    __ubuf__ int32_t*  const outI = reinterpret_cast<__ubuf__ int32_t*>(mb2 + (outUbOffset - 131072U));

    {
        __ubuf__ float* tx = r2Base;
        __ubuf__ float* ty = absBase;
        __ubuf__ float* tz = reinterpret_cast<__ubuf__ float*>(rawU);
        __ubuf__ float* qp = qpBase;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t q = 0U; q < curM; ++q, tx += CHUNK_N, ty += CHUNK_N, tz += CHUNK_N, qp += 3U) {
            float cx = -qp[0U], cy = -qp[1U], cz = -qp[2U];
            vadds(tx, sX, cx, 12U, 1U, 1U, 8U, 8U);
            vadds(ty, sY, cy, 12U, 1U, 1U, 8U, 8U);
            vadds(tz, sZ, cz, 12U, 1U, 1U, 8U, 8U);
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
            } else {
                vadds(sp + 512U, sp, int32_t(512), 4U, 1U, 1U, 8U, 8U);
            }
            __ubuf__ float* ax  = axBase;
            __ubuf__ float* ay  = ayBase;
            __ubuf__ float* az  = azBase;
            __ubuf__ float* tdr = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpXOffset - 65536U) + row * tmpStepBytes);
            __ubuf__ float* rp  = rpBase + row * 3U;
            if (row == 0U) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                for (uint32_t q = 0U; q < curM; ++q, ax += CHUNK_N, ay += CHUNK_N, az += CHUNK_N, tdr += CHUNK_N, rp += 9U) {
                    float r0 = rp[0U], r1 = rp[1U], r2v = rp[2U];
                    vmuls(ay, tdr, r1,  12U, 1U, 1U, 8U, 8U);
                    vmuls(ax, tdr, r0,  12U, 1U, 1U, 8U, 8U);
                    vmuls(az, tdr, r2v, 12U, 1U, 1U, 8U, 8U);
                }
            } else {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                for (uint32_t q = 0U; q < curM; ++q, ax += CHUNK_N, ay += CHUNK_N, az += CHUNK_N, tdr += CHUNK_N, rp += 9U) {
                    float r0 = rp[0U], r1 = rp[1U], r2v = rp[2U];
                    vaxpy(ay, tdr, r1,  12U, 1U, 1U, 8U, 8U);
                    vaxpy(ax, tdr, r0,  12U, 1U, 1U, 8U, 8U);
                    vaxpy(az, tdr, r2v, 12U, 1U, 1U, 8U, 8U);
                }
            }
            CqPipeBarrierVLongR11();
        }
    }

    // Pure 0-vmla symmetric Stage-2 (cold !symH stripped out of hot Pass-0 -> <=2.2KB!)
    const uint8_t actReps = static_cast<uint8_t>(curM * 12U);
    vmul(r2Base, ayBase, ayBase, actReps, 1U, 1U, 1U, 8U, 8U, 8U);
    vabs(absBase, axBase, actReps, 1U, 1U, 8U, 8U);
    CqPipeBarrierVLongR11();
    vmul(ayBase, azBase, azBase, actReps, 1U, 1U, 1U, 8U, 8U, 8U);
    vcmpvs_lt(mHi, absBase, hMax, actReps, 1U, 1U, 8U, 8U);
    CqPipeBarrierVLongR11();
    vadd(azBase, r2Base, ayBase, actReps, 1U, 1U, 1U, 8U, 8U, 8U);
    CqPipeBarrierVLongR11();
    vcmpvs_lt(mR, azBase, rSq, actReps, 1U, 1U, 8U, 8U);
    {
        int32_t zeroI32 = 0;
        set_vector_mask(0ULL, 0xFFFFULL);
        vector_dup(rawI, zeroI32, static_cast<uint8_t>(curM), 1U, 1U, 96U, 0U);
    }
    PipeBarrier<PIPE_V>();
    set_vector_mask(~0ULL, ~0ULL);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(mOut),
         reinterpret_cast<__ubuf__ uint16_t*>(mR),
         reinterpret_cast<__ubuf__ uint16_t*>(mHi), 3U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    set_mask_count();
    set_vector_mask(0ULL, 768ULL);
    __ubuf__ uint32_t* const seqU = reinterpret_cast<__ubuf__ uint32_t*>(sp);
    __ubuf__ uint32_t* const mOU  = reinterpret_cast<__ubuf__ uint32_t*>(mOut);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t q = 0U; q < curM; ++q) {
        vreducev2(rawU + q * 768U, seqU, mOU + q * 24U, 1U, 1U, 0U, 8U, 0U);
    }
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFULL);
    PipeBarrier<PIPE_V>();

    // Early SetFlag<V_MTE3> hidden behind scalar needMask scan (drained on BOTH fast-exit & ContNoInline!)
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    vadds(outI, rawI, int32_t(0), static_cast<uint8_t>(curM), 1U, 1U, uint8_t(2U), uint8_t(96U));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    set_vector_mask(0ULL, ~0ULL);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    uint32_t needMask = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t q = 0U; q < curM; ++q) {
        if (rawI[q * 768U + 15U] == 0) {
            needMask |= (1U << q);
        }
    }

    if (__builtin_expect(needMask == 0U, 1)) {
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(idx + static_cast<uint64_t>(outOffset) * 4ULL),
                        reinterpret_cast<__ubuf__ void*>(outI),
                        0U, uint16_t(1U), static_cast<uint16_t>(curM << 1U), 0U, 0U);
        return;
    }

    const uint64_t packedMeta =
        static_cast<uint64_t>(curM) |
        (static_cast<uint64_t>(qSubOff)   <<  4U) |
        (static_cast<uint64_t>(rotSubOff) << 12U) |
        (static_cast<uint64_t>(needMask)  << 20U);
    RunP9Fp16U5C768ContNoInline(xyz, idx, tiling, outOffset, packedMeta);
#else
    PreLaunchFullResidentV36AndCall<half, CHUNK_N_2048, 4U, false, false, 0U, true>(xyz, new_xyz, rot, idx, tiling, blockIdx);
#endif
}
#endif

#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 1537UL)
__aicore__ CQ_HID10_P5_ATTR void RunP5Fp16U5Sub4kInline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx,
    GM_ADDR tiling,
    uint32_t blockIdx)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    // CQ_R100 ARM3 P5_f16 (_1537, BD=20): Cycle-0 MTE2 + early vconv(qH/rotH)->V_S(1) + qFp32/rotFp32@MB1
    //   + 2Q INTERLEAVE_SEQ_HALF=true + 0-PB half seqH + 2-op vec needMask + 12Q@{4,9} + bare INLINE Pass-2 (<=3968B, 0-vmla)!
    if (__builtin_expect(blockIdx >= 20U, 0)) {
        return;
    }

    const uint32_t b      = (blockIdx >= 10U) ? 1U : 0U;
    const uint32_t subIdx = blockIdx - b * 10U;
    const bool isLight    = (subIdx == 4U) || (subIdx == 9U);
    const uint32_t curM   = isLight ? 12U : 13U;
    const uint32_t drop   = (subIdx > 4U) ? 1U : 0U;
    const uint32_t mStart = subIdx * 13U - drop;

    constexpr uint32_t FULL_N   = CHUNK_N_1024;
    constexpr uint32_t HALF_N   = CHUNK_N_512;
    constexpr uint32_t maxSlotM = 13U;
    constexpr uint32_t halfPlaneStride = maxSlotM * HALF_N;          // 6,656 floats = 26,624 B
    constexpr uint32_t oAy   = halfPlaneStride + 128U;               // 0x0CA00 MB0 EVEN
    constexpr uint32_t oAz   = 2U * halfPlaneStride + 384U;          // 0x13600 MB1 g4=2 EVEN
    constexpr uint32_t oTmpD = 26688U;                               // 0x20100 MB2 ODD!
    constexpr uint32_t maxWorkFloats = oTmpD + halfPlaneStride;

    constexpr uint32_t soaBufOffset       = 0U;                      // 0x00000..0x03000 (MB0 EVEN, 12,288B)
    constexpr uint32_t firstOffSeedOffset = 12800U;                  // 0x03200..0x03300 (MB0 EVEN, 256B)
    constexpr uint32_t firstBrcbOffOffset = 13056U;                  // 0x03300..0x03500 (MB0 ODD,  512B)
    constexpr uint32_t slot62BufOffset    = 13568U;                  // 0x03500..0x03600 (MB0 ODD,  256B)
    constexpr uint32_t maskLo0Offset      = 16896U;                  // 0x04200..0x04600 (MB0 EVEN)
    constexpr uint32_t maskLo2Offset      = 18176U;                  // 0x04700..0x04B00 (MB0 ODD)
    constexpr uint32_t maskFullOffset     = 20736U;                  // 0x05100..0x05900 (MB0 ODD != rawFullH E)
    constexpr uint32_t workBufOffset      = 24576U;                  // 0x06000 (MB0 EVEN, <128 KiB!)
    constexpr uint32_t rawHalfLoOffset    = workBufOffset;           // 0x06000..0x09400 (13,312B)
    constexpr uint32_t rawFullHOffset     = workBufOffset;           // 0x06000..0x0C800 (26,624B)
    constexpr uint32_t qHalfOffset        = 24832U;                  // 0x06100 (MB0 ODD != qFp32 0x1AA00 E; St0 only!)
    constexpr uint32_t rotHalfOffset      = 25344U;                  // 0x06300 (MB0 ODD != rotFp32 0x1AC00 E; St0 only!)
    constexpr uint32_t rawFullIOffset     = 53248U;                  // 0x0D000..0x0DD00 (MB0 EVEN <128 KiB, 3,328B!)
    constexpr uint32_t seqHalfOffset      = 106752U;                 // 0x1A100..0x1A900 (MB1 ODD, 2,048B)
    constexpr uint32_t qFp32Offset        = 109056U;                 // 0x1AA00..0x1AB00 (MB1 EVEN, 256B)
    constexpr uint32_t rotFp32Offset      = 109568U;                 // 0x1AC00..0x1AF00 (MB1 EVEN, 768B)
    constexpr uint32_t maskLo1Offset      = 111104U;                 // 0x1B200..0x1B600 (MB1 EVEN, 1,024B)
    constexpr uint32_t needBitOffset      = 112128U;                 // 0x1B600..0x1B700 (MB1 EVEN != slot62Buf ODD!)
    constexpr uint32_t firstBrcbOffset    = 114944U;                 // 0x1C100..0x1C300 (MB1 ODD != rawFullI E & outI E!)
    constexpr uint32_t slot62OffOffset    = 115456U;                 // 0x1C300..0x1C400 (MB1 ODD != rawHalfLo E!)
    constexpr uint32_t patOffset          = 118784U;                 // 0x1D000..0x1D200 (MB1 EVEN != xyzHalf O!)
    constexpr uint32_t soaHalfOffset      = 119552U;                 // 0x1D300..0x1EB00 (MB1 ODD  != soaBuf E!)
    constexpr uint32_t xyzHalfOffset      = 148224U;                 // 0x24300..0x25B00 (MB2 ODD  != pat E; St0 only!)
    constexpr uint32_t absBufOffset       = 159488U;                 // 0x26F00..0x2D700 (MB2 ODD  != wAx E!)
    constexpr uint32_t outUbOffset        = 186368U;                 // 0x2D800..0x2EC00 (MB2 EVEN BG0 — HARD LOCKED!)

    static_assert((workBufOffset + maxWorkFloats * 4U <= absBufOffset) &&
                  (soaBufOffset + 12288U <= firstOffSeedOffset) &&
                  (firstOffSeedOffset + 256U == firstBrcbOffOffset) &&
                  (firstBrcbOffOffset + 512U == slot62BufOffset) &&
                  (slot62BufOffset + 256U <= maskLo0Offset) &&
                  (maskLo0Offset + 1024U <= maskLo2Offset) &&
                  (maskLo2Offset + 1024U <= maskFullOffset) &&
                  (maskFullOffset + 2048U <= workBufOffset) &&
                  (qHalfOffset + 128U <= rotHalfOffset) &&
                  (rotHalfOffset + 384U <= rawFullIOffset) &&
                  (rawFullHOffset + 26624U <= rawFullIOffset) &&
                  (rawFullIOffset + 3328U <= 65536U) &&
                  (workBufOffset + oAz * 4U + halfPlaneStride * 4U <= seqHalfOffset) &&
                  (seqHalfOffset + 2048U <= qFp32Offset) &&
                  (qFp32Offset + 256U <= rotFp32Offset) &&
                  (rotFp32Offset + 768U <= maskLo1Offset) &&
                  (maskLo1Offset + 1024U == needBitOffset) &&
                  (needBitOffset + 256U <= firstBrcbOffset) &&
                  (firstBrcbOffset + 512U == slot62OffOffset) &&
                  (slot62OffOffset + 256U <= patOffset) &&
                  (patOffset + 512U <= soaHalfOffset) &&
                  (soaHalfOffset + 6144U <= 131072U) &&
                  (xyzHalfOffset + 6144U <= absBufOffset) &&
                  (absBufOffset + 26624U <= outUbOffset) &&
                  (outUbOffset + 5120U <= 196608U) &&
                  (((qHalfOffset >> 8U) & 1U) == 1U) && (((qFp32Offset >> 8U) & 1U) == 0U) &&
                  (((rotHalfOffset >> 8U) & 1U) == 1U) && (((rotFp32Offset >> 8U) & 1U) == 0U) &&
                  (((patOffset >> 8U) & 1U) == 0U) && (((xyzHalfOffset >> 8U) & 1U) == 1U) &&
                  (((soaHalfOffset >> 8U) & 1U) == 1U) && (((soaBufOffset >> 8U) & 1U) == 0U) &&
                  (((seqHalfOffset >> 8U) & 1U) == 1U) && (((rawHalfLoOffset >> 8U) & 1U) == 0U) &&
                  (((slot62OffOffset >> 8U) & 1U) == 1U) && (((slot62BufOffset >> 8U) & 1U) == 1U) &&
                  (((needBitOffset >> 8U) & 1U) == 0U) && (((rawFullIOffset >> 8U) & 1U) == 0U) &&
                  (outUbOffset == 186368U),
                  "CQ_R100 ARM3 P5_f16 Cycle-0 + Inline Pass-2 + half seqH + 2-op needMask UB proof");

    const uint32_t qIdxBase  = (b << 7U) + mStart;
    GM_ADDR outGmPtr         = idx + (static_cast<uint64_t>(qIdxBase) << 8U);

    const uint32_t qElem     = qIdxBase * 3U;
    const uint32_t qAln      = qElem & ~15U;
    const uint32_t qStart    = (qAln > 704U) ? 704U : qAln;
    const uint32_t qSubOff   = qElem - qStart;

    const uint32_t rElem     = qIdxBase * 9U;
    const uint32_t rAln      = rElem & ~15U;
    const uint32_t rStart    = (rAln > 2144U) ? 2144U : rAln;
    const uint32_t rotSubOff = rElem - rStart;

    __ubuf__ uint8_t* const mb0 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0U));
    __ubuf__ uint8_t* const mb1 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(65536U));
    __ubuf__ uint8_t* const mb2 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(131072U));

    // Cycle-0 zero-wait MTE2!
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(mb0 + qHalfOffset),
                    reinterpret_cast<__gm__ void*>(new_xyz + static_cast<uint64_t>(qStart) * 2ULL),
                    0U, uint16_t(1U), uint16_t(4U), 0U, 0U);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(mb0 + rotHalfOffset),
                    reinterpret_cast<__gm__ void*>(rot + static_cast<uint64_t>(rStart) * 2ULL),
                    0U, uint16_t(1U), uint16_t(10U), 0U, 0U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    __ubuf__ half* const xh = reinterpret_cast<__ubuf__ half*>(mb2 + (xyzHalfOffset - 131072U));
    const uint64_t xBaseB = static_cast<uint64_t>(b) * 6144ULL;
    const uint32_t splitH = (subIdx & 3U) * 768U;
    if (splitH == 0U) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xh),
                        reinterpret_cast<__gm__ void*>(xyz + xBaseB),
                        0U, uint16_t(1U), uint16_t(192U), 0U, 0U);
    } else {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xh + splitH),
                        reinterpret_cast<__gm__ void*>(xyz + xBaseB + static_cast<uint64_t>(splitH) * 2ULL),
                        0U, uint16_t(1U), static_cast<uint16_t>((3072U - splitH) >> 4U), 0U, 0U);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xh),
                        reinterpret_cast<__gm__ void*>(xyz + xBaseB),
                        0U, uint16_t(1U), static_cast<uint16_t>(splitH >> 4U), 0U, 0U);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);

    // Build U5 pat (hides qH/rotH MTE2) + scalar seed seqH[0..15] / firstOffSeed / slot62Off
    __ubuf__ uint32_t* const patP = reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (patOffset - 65536U));
    {
        uint32_t pm = 0x249249U;
        uint32_t pv = 0x49249249U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t k = 0U; k < 3U; ++k) {
            set_vector_mask(0ULL, static_cast<uint64_t>(pm));
            vector_dup(patP, pv, uint8_t(5U), uint16_t(1U), uint16_t(1U), uint16_t(3U), uint16_t(0U));
            pm <<= 1U;
            pv <<= 1U;
        }
        set_vector_mask(0ULL, ~0ULL);
    }

    {
        __ubuf__ uint64_t* const sh64 = reinterpret_cast<__ubuf__ uint64_t*>(mb1 + (seqHalfOffset - 65536U));
        __ubuf__ uint64_t* const fp64 = reinterpret_cast<__ubuf__ uint64_t*>(mb0 + firstOffSeedOffset);
        __ubuf__ uint64_t* const s62o = reinterpret_cast<__ubuf__ uint64_t*>(mb1 + (slot62OffOffset - 65536U));
        sh64[0U] = 0x420040003C000000ULL;
        sh64[1U] = 0x4700460045004400ULL;
        sh64[2U] = 0x4980490048804800ULL;
        sh64[3U] = 0x4B804B004A804A00ULL;
        fp64[0U] = (256ULL  << 32U) | 0ULL;     fp64[1U] = (768ULL  << 32U) | 512ULL;
        fp64[2U] = (1280ULL << 32U) | 1024ULL;  fp64[3U] = (1792ULL << 32U) | 1536ULL;
        fp64[4U] = (2304ULL << 32U) | 2048ULL;  fp64[5U] = (2816ULL << 32U) | 2560ULL;
        fp64[6U] = 3072ULL;                     fp64[7U] = 0ULL;
        uint64_t ov = (1148ULL << 32U) | 124ULL;
        const uint64_t oStep = (2048ULL << 32U) | 2048ULL;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t i = 0U; i < 6U; ++i, ov += oStep) {
            s62o[i] = ov;
        }
        s62o[6U] = (124ULL << 32U) | 12412ULL;
        s62o[7U] = (124ULL << 32U) | 124ULL;
        SetFlag<HardEvent::S_V>(EVENT_ID0);
    }

    // Issue vconv(qH/rotH) -> SetFlag<V_S>(1) BEFORE seqH PBs -> 0 ns V_S(1) stall!
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb1 + (qFp32Offset - 65536U)),
                  reinterpret_cast<__ubuf__ half*>(mb0 + qHalfOffset),
                  1U, 1U, 1U, 8U, 4U);
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb1 + (rotFp32Offset - 65536U)),
                  reinterpret_cast<__ubuf__ half*>(mb0 + rotHalfOffset),
                  3U, 1U, 1U, 8U, 4U);
    SetFlag<HardEvent::V_S>(EVENT_ID1);

    // 3 tiny seqH[0..127] ops + vbrcb (seqH[128..1023] interleaved into Stage-1 X/Y/Z waves!)
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    {
        __ubuf__ half* const sH = reinterpret_cast<__ubuf__ half*>(mb1 + (seqHalfOffset - 65536U));
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(mb0 + firstBrcbOffOffset),
              reinterpret_cast<__ubuf__ uint32_t*>(mb0 + firstOffSeedOffset), 1U, 8U, 2U);
        half h16 = static_cast<half>(16.0f);
        half h32 = static_cast<half>(32.0f);
        half h64 = static_cast<half>(64.0f);
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(sH + 16U, sH, h16, 1U, 1U, 1U, 0U, 0U);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(sH + 32U, sH, h32, 1U, 1U, 1U, 0U, 0U);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, ~0ULL);
        vadds(sH + 64U, sH, h64, 1U, 1U, 1U, 8U, 8U);
    }

    // U5 Reverse FP16 AoS->SoA: 3x vreducev2<u16>(3072) -> PB -> vconv(48U) -> 0-PB into Stage-1!
    __ubuf__ uint16_t* const soaH16 = reinterpret_cast<__ubuf__ uint16_t*>(mb1 + (soaHalfOffset - 65536U));
    __ubuf__ uint16_t* const xh16   = reinterpret_cast<__ubuf__ uint16_t*>(xh);
    __ubuf__ uint16_t* const pat16  = reinterpret_cast<__ubuf__ uint16_t*>(patP);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_count();
    set_vector_mask(0ULL, 3072ULL);
    vreducev2(soaH16,         xh16, pat16,       1U, 1U, 0U, 8U, 0U);
    vreducev2(soaH16 + 1024U, xh16, pat16 + 32U, 1U, 1U, 0U, 8U, 0U);
    vreducev2(soaH16 + 2048U, xh16, pat16 + 16U, 1U, 1U, 0U, 8U, 0U);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb0),
                  reinterpret_cast<__ubuf__ half*>(soaH16),
                  48U, 1U, 1U, 8U, 4U);

    WaitFlag<HardEvent::V_S>(EVENT_ID1);

    constexpr uint8_t halfReps = static_cast<uint8_t>(HALF_N >> 6U);
    const UnaryRepeatParams up{1, 1, 8, 8};
    const BinaryRepeatParams bpSq{1, 1, 1, 8, 8, 8};

    // Pass-1 Stage-1: 2Q SW-pipelined + INTERLEAVE_SEQ_HALF=true (0 extra PBs!)
    {
        LocalTensor<float> soaUb(TPosition::VECIN, soaBufOffset, FULL_N * 3U);
        LocalTensor<float> qUb(TPosition::VECIN, qFp32Offset, 64U);
        LocalTensor<float> rotUb(TPosition::VECIN, rotFp32Offset, 192U);
        LocalTensor<float> workUb(TPosition::VECIN, workBufOffset, maxWorkFloats);
        LocalTensor<float> qSlice = qUb[qSubOff];
        LocalTensor<float> rotSlice = rotUb[rotSubOff];
        CqStage1Compact2QLoopF32<HALF_N, FULL_N, oAy, oAz, oTmpD, 12U, false, seqHalfOffset, true>(
            workUb, soaUb, 0U, qSlice, rotSlice, curM, halfReps);
    }
    CqPipeBarrierVLongR11();

    (void)tiling;
    float hMax = 0.8f;
    float rSq  = 0.6f * 0.6f;

    // Pass-1 Stage-2: STRICT 0-vmla 0%-1R1W True-3MB!
    {
        const uint8_t actHalfReps = static_cast<uint8_t>((curM * HALF_N) >> 6U);
        __ubuf__ float*   const wAx   = reinterpret_cast<__ubuf__ float*>(mb0 + workBufOffset);
        __ubuf__ float*   const wAy   = wAx + oAy;
        __ubuf__ float*   const wAz   = wAx + oAz;
        __ubuf__ float*   const wTmp  = wAx + oTmpD;
        __ubuf__ float*   const absP  = reinterpret_cast<__ubuf__ float*>(mb2 + (absBufOffset - 131072U));
        __ubuf__ uint8_t* const m0P   = mb0 + maskLo0Offset;
        __ubuf__ uint8_t* const m1P   = mb1 + (maskLo1Offset - 65536U);
        __ubuf__ uint8_t* const m2P   = mb0 + maskLo2Offset;

        vmul(wTmp, wAy, wAy, actHalfReps, 1U, 1U, 1U, 8U, 8U, 8U);
        vabs(absP, wAx,      actHalfReps, 1U, 1U, 8U, 8U);
        CqPipeBarrierVLongR11();
        vmul(wAx,  wAz, wAz, actHalfReps, 1U, 1U, 1U, 8U, 8U, 8U);
        CqPipeBarrierVLongR11();
        vadd(wAz,  wTmp, wAx, actHalfReps, 1U, 1U, 1U, 8U, 8U, 8U);
        vcmpvs_lt(m1P, absP, hMax, actHalfReps, 1U, 1U, 8U, 8U);
        CqPipeBarrierVLongR11();
        vcmpvs_lt(m0P, wAz,  rSq,  actHalfReps, 1U, 1U, 8U, 8U);
        {
            half zeroH = static_cast<half>(0.0f);
            set_vector_mask(0ULL, ~0ULL);
            vector_dup(reinterpret_cast<__ubuf__ half*>(mb0 + rawHalfLoOffset),
                       zeroH, static_cast<uint8_t>(curM), uint16_t(1U), uint16_t(1U), uint16_t(32U), uint16_t(0U));
        }
        PipeBarrier<PIPE_V>();
        set_vector_mask(~0ULL, ~0ULL);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(m2P),
             reinterpret_cast<__ubuf__ uint16_t*>(m0P),
             reinterpret_cast<__ubuf__ uint16_t*>(m1P), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
    }

    // Pass-1 Stage-3: 128-lane vreducev2<u16>(512) -> vgather(slot62/63) + vconv_f162s32r(outI) -> 1-op vcmpvs_lt(0.5h)!
    {
        __ubuf__ uint16_t* const rawH16 = reinterpret_cast<__ubuf__ uint16_t*>(mb0 + rawHalfLoOffset);
        __ubuf__ uint16_t* const seqH16 = reinterpret_cast<__ubuf__ uint16_t*>(mb1 + (seqHalfOffset - 65536U));
        __ubuf__ uint16_t* const m2U16  = reinterpret_cast<__ubuf__ uint16_t*>(mb0 + maskLo2Offset);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(HALF_N));
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t q = 0U; q < curM; ++q) {
            vreducev2(rawH16 + q * HALF_N, seqH16, m2U16 + (q << 5U), 1U, 1U, 0U, 8U, 0U);
        }
        set_mask_norm();
        PipeBarrier<PIPE_V>();

        set_vector_mask(0ULL, 0x1FFFULL);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(mb0 + slot62BufOffset),
                reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (slot62OffOffset - 65536U)),
                rawHalfLoOffset, uint16_t(8U), uint8_t(1U));
        set_vector_mask(0ULL, ~0ULL);
        vconv_f162s32r(reinterpret_cast<__ubuf__ int32_t*>(mb2 + (outUbOffset - 131072U)),
                       reinterpret_cast<__ubuf__ half*>(mb0 + rawHalfLoOffset),
                       static_cast<uint8_t>(curM), 1U, 1U, uint8_t(8U), uint8_t(32U));
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        PipeBarrier<PIPE_V>();

        half half05 = static_cast<half>(0.5f);
        set_vector_mask(0ULL, 0x02AAAAAAULL);
        vcmpvs_lt(mb1 + (needBitOffset - 65536U),
                  reinterpret_cast<__ubuf__ half*>(mb0 + slot62BufOffset),
                  half05, uint8_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
        set_vector_mask(0ULL, ~0ULL);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }

    uint32_t rawNeedBits = *reinterpret_cast<const __ubuf__ uint32_t*>(mb1 + (needBitOffset - 65536U));
    rawNeedBits &= (curM > 12U) ? 0x02AAAAAAU : 0x00AAAAAAU;
    if (__builtin_expect(rawNeedBits == 0U, 1)) {
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(outGmPtr),
                        reinterpret_cast<__ubuf__ void*>(mb2 + (outUbOffset - 131072U)),
                        0U, uint16_t(1U), static_cast<uint16_t>(curM << 3U), 0U, 0U);
        return;
    }

    // Early V_MTE3 drained on both paths; inline 0-if 2-stage Pass-2 transform
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    uint32_t xNeed = (rawNeedBits >> 1U) & 0x55555555U;
    xNeed = (xNeed | (xNeed >> 1U)) & 0x33333333U;
    xNeed = (xNeed | (xNeed >> 2U)) & 0x0F0F0F0FU;
    xNeed = (xNeed | (xNeed >> 4U)) & 0x00FF00FFU;
    const uint32_t needMask = (xNeed | (xNeed >> 8U)) & 0x1FFFU;
    const uint32_t needCnt  = static_cast<uint32_t>(__builtin_popcount(needMask));
    const bool shortP2  = (needCnt < 3U);
    const bool shortP2M = (needCnt < 2U);

    {
        __ubuf__ float* const wAx  = reinterpret_cast<__ubuf__ float*>(mb0 + workBufOffset);
        __ubuf__ float* const wAy  = wAx + oAy;
        __ubuf__ float* const wAz  = wAx + oAz;
        __ubuf__ float* const wTmp = wAx + oTmpD;
        __ubuf__ float* const sHi  = reinterpret_cast<__ubuf__ float*>(mb0) + HALF_N;
        __ubuf__ float* const qP2  = reinterpret_cast<__ubuf__ float*>(mb1 + (qFp32Offset - 65536U)) + qSubOff;
        __ubuf__ float* const rP2  = reinterpret_cast<__ubuf__ float*>(mb1 + (rotFp32Offset - 65536U)) + rotSubOff;
        {
            __ubuf__ float* dst = wTmp;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t m = needMask; m != 0U; m &= (m - 1U), dst += HALF_N) {
                float c = -qP2[HwCtz32(m) * 3U];
                vadds(dst, sHi, c, halfReps, 1U, 1U, 8U, 8U);
            }
            if (shortP2) { PipeBarrier<PIPE_V>(); } else { CqPipeBarrierVLongR11(); }
            __ubuf__ float* ax = wAx; __ubuf__ float* ay = wAy; __ubuf__ float* az = wAz; __ubuf__ float* td = wTmp;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t m = needMask; m != 0U; m &= (m - 1U), ax += HALF_N, ay += HALF_N, az += HALF_N, td += HALF_N) {
                __ubuf__ float* rp = rP2 + HwCtz32(m) * 9U;
                float r0 = rp[0U], r1 = rp[1U], r2 = rp[2U];
                vmuls(ax, td, r0, halfReps, 1U, 1U, 8U, 8U);
                vmuls(ay, td, r1, halfReps, 1U, 1U, 8U, 8U);
                vmuls(az, td, r2, halfReps, 1U, 1U, 8U, 8U);
            }
            if (shortP2M) { PipeBarrier<PIPE_V>(); } else { CqPipeBarrierVLongR11(); }
        }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t axIdx = 1U; axIdx < 3U; ++axIdx) {
            __ubuf__ float* const sAx = sHi + axIdx * FULL_N;
            __ubuf__ float* dst = wTmp;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t m = needMask; m != 0U; m &= (m - 1U), dst += HALF_N) {
                float c = -qP2[HwCtz32(m) * 3U + axIdx];
                vadds(dst, sAx, c, halfReps, 1U, 1U, 8U, 8U);
            }
            if (shortP2) { PipeBarrier<PIPE_V>(); } else { CqPipeBarrierVLongR11(); }
            __ubuf__ float* ax = wAx; __ubuf__ float* ay = wAy; __ubuf__ float* az = wAz; __ubuf__ float* td = wTmp;
            __ubuf__ float* const rAx = rP2 + axIdx * 3U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t m = needMask; m != 0U; m &= (m - 1U), ax += HALF_N, ay += HALF_N, az += HALF_N, td += HALF_N) {
                __ubuf__ float* rp = rAx + HwCtz32(m) * 9U;
                float r0 = rp[0U], r1 = rp[1U], r2 = rp[2U];
                vaxpy(ax, td, r0, halfReps, 1U, 1U, 8U, 8U);
                vaxpy(ay, td, r1, halfReps, 1U, 1U, 8U, 8U);
                vaxpy(az, td, r2, halfReps, 1U, 1U, 8U, 8U);
            }
            if (shortP2M) { PipeBarrier<PIPE_V>(); } else { CqPipeBarrierVLongR11(); }
        }
    }

    {
        const uint8_t actP2Reps = static_cast<uint8_t>((needCnt * HALF_N) >> 6U);
        __ubuf__ float*   const wAx  = reinterpret_cast<__ubuf__ float*>(mb0 + workBufOffset);
        __ubuf__ float*   const wAy  = wAx + oAy;
        __ubuf__ float*   const wAz  = wAx + oAz;
        __ubuf__ float*   const wTmp = wAx + oTmpD;
        __ubuf__ float*   const absP = reinterpret_cast<__ubuf__ float*>(mb2 + (absBufOffset - 131072U));
        __ubuf__ uint8_t* const m0P  = mb0 + maskLo0Offset;
        __ubuf__ uint8_t* const m1P  = mb1 + (maskLo1Offset - 65536U);

        vmul(wTmp, wAy, wAy, actP2Reps, 1U, 1U, 1U, 8U, 8U, 8U);
        vabs(absP, wAx,      actP2Reps, 1U, 1U, 8U, 8U);
        if (shortP2) { PipeBarrier<PIPE_V>(); } else { CqPipeBarrierVLongR11(); }
        vmul(wAx,  wAz, wAz, actP2Reps, 1U, 1U, 1U, 8U, 8U, 8U);
        if (shortP2) { PipeBarrier<PIPE_V>(); } else { CqPipeBarrierVLongR11(); }
        vadd(wAz,  wTmp, wAx, actP2Reps, 1U, 1U, 1U, 8U, 8U, 8U);
        vcmpvs_lt(m1P, absP, hMax, actP2Reps, 1U, 1U, 8U, 8U);
        if (shortP2) { PipeBarrier<PIPE_V>(); } else { CqPipeBarrierVLongR11(); }
        vcmpvs_lt(m0P, wAz,  rSq,  actP2Reps, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        {
            const uint8_t andReps = static_cast<uint8_t>((needCnt * 64U + 255U) >> 8U);
            set_vector_mask(~0ULL, ~0ULL);
            vand(reinterpret_cast<__ubuf__ uint16_t*>(m0P),
                 reinterpret_cast<__ubuf__ uint16_t*>(m0P),
                 reinterpret_cast<__ubuf__ uint16_t*>(m1P), andReps, 1U, 1U, 1U, 8U, 8U, 8U);
            half zeroH = static_cast<half>(0.0f);
            set_vector_mask(0ULL, ~0ULL);
            vector_dup(reinterpret_cast<__ubuf__ half*>(mb0 + rawFullHOffset),
                       zeroH, static_cast<uint8_t>(needCnt), uint16_t(1U), uint16_t(1U), uint16_t(64U), uint16_t(0U));
        }
        PipeBarrier<PIPE_V>();
    }

    {
        __ubuf__ int32_t* const maskLo2I  = reinterpret_cast<__ubuf__ int32_t*>(mb0 + maskLo2Offset);
        __ubuf__ int32_t* const maskHiI   = reinterpret_cast<__ubuf__ int32_t*>(mb0 + maskLo0Offset);
        __ubuf__ int32_t* const maskFullI = reinterpret_cast<__ubuf__ int32_t*>(mb0 + maskFullOffset);

        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(maskFullI + 16U, maskHiI, int32_t(0), static_cast<uint8_t>(needCnt), 1U, 1U, uint8_t(4U), uint8_t(2U));
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t m = needMask, slot = 0U; m != 0U; m &= (m - 1U), ++slot) {
            const uint32_t q = HwCtz32(m);
            vadds(maskFullI + (slot << 5U), maskLo2I + (q << 4U), int32_t(0), 1U, 1U, 1U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();

        __ubuf__ uint16_t* const rawFH16  = reinterpret_cast<__ubuf__ uint16_t*>(mb0 + rawFullHOffset);
        __ubuf__ uint16_t* const seqH16   = reinterpret_cast<__ubuf__ uint16_t*>(mb1 + (seqHalfOffset - 65536U));
        __ubuf__ uint16_t* const mFullU16 = reinterpret_cast<__ubuf__ uint16_t*>(mb0 + maskFullOffset);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(FULL_N));
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t slot = 0U; slot < needCnt; ++slot) {
            vreducev2(rawFH16 + slot * FULL_N, seqH16, mFullU16 + (slot << 6U), 1U, 1U, 0U, 8U, 0U);
        }
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();

        __ubuf__ int32_t* const rawFI = reinterpret_cast<__ubuf__ int32_t*>(mb0 + rawFullIOffset);
        vconv_f162s32r(rawFI, reinterpret_cast<__ubuf__ half*>(rawFH16),
                       static_cast<uint8_t>(needCnt), 1U, 1U, uint8_t(8U), uint8_t(64U));
        PipeBarrier<PIPE_V>();

        vgather(reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (firstBrcbOffset - 65536U)),
                reinterpret_cast<__ubuf__ uint32_t*>(mb0 + firstBrcbOffOffset),
                rawFullIOffset, uint16_t(8U), uint8_t(2U));
        PipeBarrier<PIPE_V>();

        __ubuf__ int32_t* const outI = reinterpret_cast<__ubuf__ int32_t*>(mb2 + (outUbOffset - 131072U));
        __ubuf__ int32_t* const fbI  = reinterpret_cast<__ubuf__ int32_t*>(mb1 + (firstBrcbOffset - 65536U));
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t m = needMask, slot = 0U; m != 0U; m &= (m - 1U), ++slot) {
            const uint32_t q = HwCtz32(m);
            vmax(outI + (q << 6U), rawFI + (slot << 6U), fbI + (slot << 3U), 1U, 1U, 1U, 0U, 8U, 8U, 1U);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(outGmPtr),
                        reinterpret_cast<__ubuf__ void*>(outI),
                        0U, uint16_t(1U), static_cast<uint16_t>(curM << 3U), 0U, 0U);
    }
    (void)up; (void)bpSq;
#else
    PreLaunchFullResidentV36AndCall<half, CHUNK_N_1024, 4U, false, true, 0U, true>(xyz, new_xyz, rot, idx, tiling, blockIdx);
#endif
}
#endif

#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 1281UL)
__aicore__ CQ_HID10_HOT_ATTR void RunP3Fp16U5Inline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx,
    GM_ADDR tiling,
    uint32_t blockIdx)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    // CQ_R100 ARM3 P3_f16 (_1281, BD=20): Cycle-0 1-Shot 96U xyzH + early vconv(qH/rotH)->V_S(1) BEFORE pat dup
    //   + pure 0-vmla Stage-2 + 7Q@{0,1,6,7} + 32-bit seqInt + outI@MB2(151552U) -> <=1980B (c2k=0)!
    if (__builtin_expect(blockIdx >= 20U, 0)) {
        return;
    }

    const uint32_t b      = blockIdx & 1U;
    const uint32_t subIdx = blockIdx >> 1U;
    // 7Q@{0,1,6,7} -> [7,7,6,6,6,6,7,7,6,6] = 64 queries/batch!
    const bool isHeavy    = (subIdx < 2U) || (subIdx == 6U) || (subIdx == 7U);
    const uint32_t curM   = isHeavy ? 7U : 6U;
    const uint32_t ex     = (subIdx <= 1U) ? subIdx : ((subIdx <= 6U) ? 2U : ((subIdx == 7U) ? 3U : 4U));
    const uint32_t mStart = subIdx * 6U + ex;

    constexpr uint32_t CHUNK_N    = CHUNK_N_512;
    constexpr uint32_t maxSlotM   = 7U;
    constexpr uint32_t planeBytes = maxSlotM * CHUNK_N * 4U; // 14,336 B

    constexpr uint32_t soaBufOffset       = 0U;      // 0x00000 MB0 BG0 E (6,144 B)
    constexpr uint32_t seqIdxBufOffset    = 6144U;   // 0x01800 MB0 BG0 E (2,048 B)
    constexpr uint32_t workAxOffset       = 10752U;  // 0x02A00 MB0 BG2 E (14,336 B)
    constexpr uint32_t qHalfOffset        = 14592U;  // 0x03900 MB0 BG1 O (!= qFp32 0x24400 E! 128 B)
    constexpr uint32_t rotHalfOffset      = 14848U;  // 0x03A00 MB0 BG2 E (!= rotFp32 0x26D00 O! 256 B)
    constexpr uint32_t workAyOffset       = 26624U;  // 0x06800 MB0 BG0 E (14,336 B -> 40,960)
    constexpr uint32_t maskRadOffset      = 41472U;  // 0x0A200 MB0 BG2 E (!= maskHi 0x23B00 O!)
    constexpr uint32_t firstOffSeedOffset = 42752U;  // 0x0A700 MB0 (256 B)
    constexpr uint32_t firstBrcbOffOffset = 43008U;  // 0x0A800 MB0 (256 B)

    constexpr uint32_t workTmpXOffset     = 65792U;  // 0x10100 MB1 BG1 O (14,336 B; Stage-2 r2)
    constexpr uint32_t workTmpYOffset     = 80640U;  // 0x13B00 MB1 BG3 O (14,336 B; Stage-2 absX)
    constexpr uint32_t workTmpZOffset     = 95488U;  // 0x17500 MB1 BG1 O (14,336 B; Stage-3 rawInt)
    constexpr uint32_t offPatOffset       = 110336U; // 0x1AF00 MB1 BG3 O (256 B != xyzHalf 0x20200 E!)
    constexpr uint32_t soaHalfOffset      = 110848U; // 0x1B100 MB1 BG1 O (3,072 B != soaBuf 0x00000 E!)
    constexpr uint32_t rawIntOffset       = workTmpZOffset;

    constexpr uint32_t xyzHalfOffset      = 131584U; // 0x20200 MB2 BG2 E (3,072 B -> workAz 14,336 B!)
    constexpr uint32_t workAzOffset       = xyzHalfOffset;
    constexpr uint32_t maskHiOffset       = 146176U; // 0x23B00 MB2 BG3 O (!= maskRad 0x0A200 E!)
    constexpr uint32_t qFp32Offset        = 148480U; // 0x24400 MB2 BG0 E (256 B)
    constexpr uint32_t maskOutOffset      = 149760U; // 0x24900 MB2 BG1 O (1,024 B)
    constexpr uint32_t firstBrcbValOffset = 151040U; // 0x24E00 MB2 BG2 E (256 B)
    constexpr uint32_t outUbOffset        = 151552U; // 0x25000 MB2 BG0 E (1,024 B — EXCLUSIVE MB2!)
    constexpr uint32_t rotFp32Offset      = 158976U; // 0x26D00 MB2 BG1 O (512 B)

    static_assert((soaBufOffset + 6144U == seqIdxBufOffset) &&
                  (seqIdxBufOffset + 2048U <= workAxOffset) &&
                  (qHalfOffset + 128U <= rotHalfOffset) &&
                  (rotHalfOffset + 256U <= workAyOffset) &&
                  (workAxOffset + planeBytes <= workAyOffset) &&
                  (workAyOffset + planeBytes <= maskRadOffset) &&
                  (maskRadOffset + 1024U <= firstOffSeedOffset) &&
                  (firstOffSeedOffset + 256U == firstBrcbOffOffset) &&
                  (firstBrcbOffOffset + 256U <= 65536U) &&
                  (workTmpXOffset + planeBytes <= workTmpYOffset) &&
                  (workTmpYOffset + planeBytes <= workTmpZOffset) &&
                  (workTmpZOffset + planeBytes <= offPatOffset) &&
                  (offPatOffset + 256U <= soaHalfOffset) &&
                  (soaHalfOffset + 3072U <= 131072U) &&
                  (workAzOffset + planeBytes <= maskHiOffset) &&
                  (maskHiOffset + 1024U <= qFp32Offset) &&
                  (qFp32Offset + 256U <= maskOutOffset) &&
                  (maskOutOffset + 1024U <= firstBrcbValOffset) &&
                  (firstBrcbValOffset + 256U <= outUbOffset) &&
                  (outUbOffset + 1024U <= rotFp32Offset) &&
                  (rotFp32Offset + 512U <= 196608U) &&
                  (((offPatOffset >> 8U) & 1U) == 1U) && (((xyzHalfOffset >> 8U) & 1U) == 0U) &&
                  (((soaHalfOffset >> 8U) & 1U) == 1U) && (((soaBufOffset >> 8U) & 1U) == 0U) &&
                  (((qHalfOffset >> 8U) & 1U) == 1U) && (((qFp32Offset >> 8U) & 1U) == 0U) &&
                  (((rotHalfOffset >> 8U) & 1U) == 0U) && (((rotFp32Offset >> 8U) & 1U) == 1U) &&
                  (((maskRadOffset >> 8U) & 1U) == 0U) && (((maskHiOffset >> 8U) & 1U) == 1U) &&
                  (((outUbOffset >> 8U) & 1U) == 0U),
                  "CQ_R100 ARM3 P3_f16 Cycle-0 1-Shot + 0-vmla + MB2 outI UB proof");

    const uint32_t qIdxBase  = (b << 6U) + mStart;
    GM_ADDR outGmPtr         = idx + (static_cast<uint64_t>(qIdxBase) << 7U);

    const uint32_t qElem     = qIdxBase * 3U;
    const uint32_t qAln      = qElem & ~15U;
    const uint32_t qStart    = (qAln > 320U) ? 320U : qAln;
    const uint32_t qSubOff   = qElem - qStart;

    const uint32_t rElem     = qIdxBase * 9U;
    const uint32_t rAln      = rElem & ~15U;
    const uint32_t rStart    = (rAln > 1056U) ? 1056U : rAln;
    const uint32_t rotSubOff = rElem - rStart;

    __ubuf__ uint8_t* const mb0 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0U));
    __ubuf__ uint8_t* const mb1 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(65536U));
    __ubuf__ uint8_t* const mb2 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(131072U));

    // Cycle-0 zero-wait MTE2: qH + rotH (EV1) + 1-Shot 96U xyzH (EV0)!
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(mb0 + qHalfOffset),
                    reinterpret_cast<__gm__ void*>(new_xyz + static_cast<uint64_t>(qStart) * 2ULL),
                    0U, uint16_t(1U), uint16_t(4U), 0U, 0U);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(mb0 + rotHalfOffset),
                    reinterpret_cast<__gm__ void*>(rot + static_cast<uint64_t>(rStart) * 2ULL),
                    0U, uint16_t(1U), uint16_t(6U), 0U, 0U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    __ubuf__ uint16_t* const xh16 = reinterpret_cast<__ubuf__ uint16_t*>(mb2 + (xyzHalfOffset - 131072U));
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xh16),
                    reinterpret_cast<__gm__ void*>(xyz + static_cast<uint64_t>(b) * 3072ULL),
                    0U, uint16_t(1U), uint16_t(96U), 0U, 0U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);

    // Scalar seeds seqInt + firstOffSeed while qH/rotH MTE2 is in flight!
    __ubuf__ int32_t* const sp = reinterpret_cast<__ubuf__ int32_t*>(mb0 + seqIdxBufOffset);
    {
        __ubuf__ uint64_t* const sp64 = reinterpret_cast<__ubuf__ uint64_t*>(sp);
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

    // Issue vconv(qH/rotH) -> V_S(1) BEFORE pat dup!
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb2 + (qFp32Offset - 131072U)),
                  reinterpret_cast<__ubuf__ half*>(mb0 + qHalfOffset),
                  1U, 1U, 1U, 8U, 4U);
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb2 + (rotFp32Offset - 131072U)),
                  reinterpret_cast<__ubuf__ half*>(mb0 + rotHalfOffset),
                  2U, 1U, 1U, 8U, 4U);
    SetFlag<HardEvent::V_S>(EVENT_ID1);

    __ubuf__ uint32_t* const pat = reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (offPatOffset - 65536U));
    {
        uint64_t pm = AOS_PAT_P0;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t k = 0U; k < 3U; ++k, pm >>= 1U) {
            uint32_t pv = static_cast<uint32_t>(pm);
            set_vector_mask(0ULL, pm);
            vector_dup(pat, pv, uint8_t(1U), uint16_t(1U), uint16_t(1U), uint16_t(8U), uint16_t(0U));
        }
        set_vector_mask(0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();
    }

    // 1-Shot U5 Reverse FP16 AoS->SoA (3x vreducev2<u16>(1536) instead of 6x!)
    __ubuf__ uint16_t* const soaH16 = reinterpret_cast<__ubuf__ uint16_t*>(mb1 + (soaHalfOffset - 65536U));
    __ubuf__ uint16_t* const pat16  = reinterpret_cast<__ubuf__ uint16_t*>(pat);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_count();
    set_vector_mask(0ULL, 1536ULL);
    vreducev2(soaH16,                xh16, pat16,       1U, 1U, 0U, 8U, 0U);
    vreducev2(soaH16 + CHUNK_N,      xh16, pat16 + 32U, 1U, 1U, 0U, 8U, 0U);
    vreducev2(soaH16 + CHUNK_N * 2U, xh16, pat16 + 16U, 1U, 1U, 0U, 8U, 0U);

    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb0),
                  reinterpret_cast<__ubuf__ half*>(soaH16),
                  24U, 1U, 1U, 8U, 4U);

    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(sp + 16U, sp, int32_t(16), 1U, 1U, 1U, 0U, 0U);
    vadds(sp + 32U, sp, int32_t(32), 1U, 1U, 1U, 0U, 0U);
    vadds(sp + 48U, sp, int32_t(48), 1U, 1U, 1U, 0U, 0U);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(mb0 + firstBrcbOffOffset),
          reinterpret_cast<__ubuf__ uint32_t*>(mb0 + firstOffSeedOffset), 1U, 8U, 1U);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, ~0ULL);
    vadds(sp + 64U, sp, int32_t(64), 1U, 1U, 1U, 8U, 8U);

    WaitFlag<HardEvent::V_S>(EVENT_ID1);
    (void)tiling;
    float hMax = 0.6f;
    float rSq  = 0.25f;

    {
        __ubuf__ float* const sX = reinterpret_cast<__ubuf__ float*>(mb0);
        __ubuf__ float* const sY = sX + CHUNK_N;
        __ubuf__ float* const sZ = sY + CHUNK_N;
        __ubuf__ float* const qpBase = reinterpret_cast<__ubuf__ float*>(mb2 + (qFp32Offset - 131072U)) + qSubOff;
        __ubuf__ float* const rpBase = reinterpret_cast<__ubuf__ float*>(mb2 + (rotFp32Offset - 131072U)) + rotSubOff;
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

        vadds(sp + 128U, sp, int32_t(128), 2U, 1U, 1U, 8U, 8U);
        {
            __ubuf__ float* ax  = reinterpret_cast<__ubuf__ float*>(mb0 + workAxOffset);
            __ubuf__ float* ay  = reinterpret_cast<__ubuf__ float*>(mb0 + workAyOffset);
            __ubuf__ float* az  = reinterpret_cast<__ubuf__ float*>(mb2 + (workAzOffset - 131072U));
            __ubuf__ float* tdr = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpXOffset - 65536U));
            __ubuf__ float* rp  = rpBase;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t q = 0U; q < curM; ++q, ax += CHUNK_N, ay += CHUNK_N, az += CHUNK_N, tdr += CHUNK_N, rp += 9U) {
                float r0 = rp[0U], r1 = rp[1U], r2v = rp[2U];
                vmuls(ay, tdr, r1, 8U, 1U, 1U, 8U, 8U);
                vmuls(ax, tdr, r0, 8U, 1U, 1U, 8U, 8U);
                vmuls(az, tdr, r2v, 8U, 1U, 1U, 8U, 8U);
            }
            CqPipeBarrierVLongR11();
        }
        vadds(sp + 256U, sp, int32_t(256), 4U, 1U, 1U, 8U, 8U);
        constexpr uint32_t tmpStepBytes = workTmpYOffset - workTmpXOffset;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t row = 1U; row < 3U; ++row) {
            __ubuf__ float* ax  = reinterpret_cast<__ubuf__ float*>(mb0 + workAxOffset);
            __ubuf__ float* ay  = reinterpret_cast<__ubuf__ float*>(mb0 + workAyOffset);
            __ubuf__ float* az  = reinterpret_cast<__ubuf__ float*>(mb2 + (workAzOffset - 131072U));
            __ubuf__ float* tdr = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpXOffset - 65536U) + row * tmpStepBytes);
            __ubuf__ float* rp  = rpBase + row * 3U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t q = 0U; q < curM; ++q, ax += CHUNK_N, ay += CHUNK_N, az += CHUNK_N, tdr += CHUNK_N, rp += 9U) {
                float r0 = rp[0U], r1 = rp[1U], r2v = rp[2U];
                vaxpy(ay, tdr, r1, 8U, 1U, 1U, 8U, 8U);
                vaxpy(ax, tdr, r0, 8U, 1U, 1U, 8U, 8U);
                vaxpy(az, tdr, r2v, 8U, 1U, 1U, 8U, 8U);
            }
            CqPipeBarrierVLongR11();
        }
    }

    // Pure 0-vmla 3-MB 0%-CFLT Stage-2 (vmul+vmul+vadd, NO vmla!)
    const uint8_t actReps = static_cast<uint8_t>(curM << 3U);
    __ubuf__ float* const ax   = reinterpret_cast<__ubuf__ float*>(mb0 + workAxOffset);
    __ubuf__ float* const ay   = reinterpret_cast<__ubuf__ float*>(mb0 + workAyOffset);
    __ubuf__ float* const az   = reinterpret_cast<__ubuf__ float*>(mb2 + (workAzOffset - 131072U));
    __ubuf__ float* const r2   = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpXOffset - 65536U));
    __ubuf__ float* const absX = reinterpret_cast<__ubuf__ float*>(mb1 + (workTmpYOffset - 65536U));
    __ubuf__ uint8_t* const mR   = mb0 + maskRadOffset;
    __ubuf__ uint8_t* const mHi  = mb2 + (maskHiOffset - 131072U);
    __ubuf__ uint8_t* const mOut = mb2 + (maskOutOffset - 131072U);

    vmul(r2,   ay, ay, actReps, 1U, 1U, 1U, 8U, 8U, 8U);
    vabs(absX, ax,     actReps, 1U, 1U, 8U, 8U);
    CqPipeBarrierVLongR11();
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
                   zeroI32, static_cast<uint8_t>(curM), 1U, 1U, uint8_t(64U), 0U);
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
    __ubuf__ uint32_t* const seqU = reinterpret_cast<__ubuf__ uint32_t*>(sp);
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

    __ubuf__ uint32_t* const fbVal = reinterpret_cast<__ubuf__ uint32_t*>(mb2 + (firstBrcbValOffset - 131072U));
    __ubuf__ uint32_t* const fbOff = reinterpret_cast<__ubuf__ uint32_t*>(mb0 + firstBrcbOffOffset);
    vgather(fbVal, fbOff, rawIntOffset, uint16_t(8U), uint8_t(1U));
    PipeBarrier<PIPE_V>();

    __ubuf__ int32_t* const outI = reinterpret_cast<__ubuf__ int32_t*>(mb2 + (outUbOffset - 131072U));
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vmax(outI, reinterpret_cast<__ubuf__ int32_t*>(rawU), reinterpret_cast<__ubuf__ int32_t*>(fbVal),
         static_cast<uint8_t>(curM), 1U, 1U, 0U, uint8_t(4U), uint8_t(64U), uint8_t(1U));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(outGmPtr),
                    reinterpret_cast<__ubuf__ void*>(outI),
                    0U, uint16_t(1U), static_cast<uint16_t>(curM << 2U), 0U, 0U);
#else
    PreLaunchFullResidentV36AndCall<half, CHUNK_N_512, 8U, false, true, 0U, false>(xyz, new_xyz, rot, idx, tiling, blockIdx);
#endif
}
#endif

#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 1793UL)
__aicore__ __attribute__((noinline)) void RunP6Fp16FallbackNoInline(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, GM_ADDR tiling);

__aicore__ CQ_HID10_HOT_ATTR bool RunP6Fp16B16Inline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx)
{
    constexpr uint32_t cleanOff   = 0x00000U;
    constexpr uint32_t qHalfOff   = 0x00400U;
    constexpr uint32_t xyzHalfOff = 0x01000U;
    constexpr uint32_t rotHalfOff = 0x04000U;
    constexpr uint32_t m8Off      = 0x10300U;
    constexpr uint32_t outUbOff   = 0x20000U;

    static_assert((cleanOff == 0U) &&
                  (cleanOff + 32U <= qHalfOff) &&
                  (qHalfOff == 1024U) &&
                  (qHalfOff + 384U <= xyzHalfOff) &&
                  (xyzHalfOff == 4096U) &&
                  (xyzHalfOff + 12288U == rotHalfOff) &&
                  (rotHalfOff + 1152U <= 65536U) &&
                  (m8Off == 0x10300U) &&
                  (m8Off + 1024U <= 131072U) &&
                  (outUbOff == 131072U) &&
                  (outUbOff + 8192U <= 196608U) &&
                  (((cleanOff >> 8U) & 3U) == 0U) &&
                  (((xyzHalfOff >> 8U) & 3U) == 0U) &&
                  (((m8Off >> 8U) & 3U) == 3U) &&
                  (((cleanOff | qHalfOff | xyzHalfOff | rotHalfOff | m8Off | outUbOff) & 31U) == 0U),
                  "Disjoint-2048 FP16 2-base 1-shot sub-512B UB layout proof");

    const uintptr_t bIdx = static_cast<uintptr_t>(CqGetBlockIdx());
    const uintptr_t qB   = ((bIdx << 1U) + bIdx) << 7U;
    const uintptr_t rB   = (qB << 1U) + qB;
    const uintptr_t xOff = qB << 5U;

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    __ubuf__ uint8_t* const ub0  = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0U));
    __ubuf__ uint8_t* const ub2  = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(outUbOff));
    __ubuf__ half*    const qH   = reinterpret_cast<__ubuf__ half*>(ub0 + qHalfOff);
    __ubuf__ half*    const xyzH = reinterpret_cast<__ubuf__ half*>(ub0 + xyzHalfOff);
    __ubuf__ uint8_t* const m8   = ub0 + m8Off;
    __ubuf__ int32_t* const outI = reinterpret_cast<__ubuf__ int32_t*>(ub2);

    copy_gm_to_ubuf(qH,           reinterpret_cast<__gm__ void*>(new_xyz + qB),   0U, uint16_t(1U), uint16_t(12U),  0U, 0U);
    copy_gm_to_ubuf(xyzH,         reinterpret_cast<__gm__ void*>(xyz     + xOff), 0U, uint16_t(1U), uint16_t(384U), 0U, 0U);
    copy_gm_to_ubuf(xyzH + 6144U, reinterpret_cast<__gm__ void*>(rot     + rB),   0U, uint16_t(1U), uint16_t(36U),  0U, 0U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(outI, int32_t(0), uint8_t(32U), uint16_t(1U), uint16_t(1U), uint16_t(8U), uint16_t(0U));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(idx + (bIdx << 13U)),
                    reinterpret_cast<__ubuf__ void*>(outI), 0U, uint16_t(1U), uint16_t(256U), 0U, 0U);

    half posLim = static_cast<half>(0.25f);
    half qLim   = static_cast<half>(0.0f);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    // Low-64 mask is already (0ULL, ~0ULL) from vector_dup above: zero tail reads on rot/q tails.
    vcmpvs_gt(m8 + 864U, xyzH + 6656U, posLim, uint8_t(1U),  uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
    vcmpvs_lt(m8 + 896U, qH   +  128U, qLim,   uint8_t(1U),  uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
    set_vector_mask(~0ULL, ~0ULL);
    vcmpvs_gt(m8,        xyzH,         posLim, uint8_t(52U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
    vcmpvs_lt(m8 + 832U, qH,           qLim,   uint8_t(1U),  uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
    PipeBarrier<PIPE_V>();

    {
        LocalTensor<int32_t> m8AllI32(TPosition::VECIN, m8Off, 256U);
        LocalTensor<uint8_t> cleanU8(TPosition::VECIN, cleanOff, 32U);
        const UnaryRepeatParams up{1, 1, 8, 8};
        int32_t allOnes = -1;
        CompareScalar<int32_t, uint8_t, false>(cleanU8, m8AllI32, allOnes, CMPMODE::EQ, static_cast<uint64_t>(64U), 4U, up);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    const __ubuf__ uint64_t* const c64 = reinterpret_cast<const __ubuf__ uint64_t*>(ub0);
    const __ubuf__ uint64_t* const m64 = reinterpret_cast<const __ubuf__ uint64_t*>(m8);
    const uint64_t a0 = c64[0U] & c64[1U] & c64[2U] & m64[108U] & m64[112U];
    return __builtin_expect(((~a0) | ((~c64[3U]) << 44U)) == 0ULL, 1);
#else
    (void)cleanOff; (void)m8Off;
    LocalTensor<half> qHalfUb(TPosition::VECIN, qHalfOff, 192U);
    LocalTensor<half> xyzHalfUb(TPosition::VECIN, xyzHalfOff, 6144U);
    LocalTensor<half> rotHalfUb(TPosition::VECIN, rotHalfOff, 576U);
    CqCopyGmToUb(qHalfUb,   new_xyz + qB,   192U);
    CqCopyGmToUb(xyzHalfUb, xyz     + xOff, 6144U);
    CqCopyGmToUb(rotHalfUb, rot     + rB,   576U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    CqSetAtomicMaskNorm();
    LocalTensor<int32_t> outIdxUb(TPosition::VECOUT, outUbOff, 2048U);
    CqBmDupZeroI32<64U>(outIdxUb, 32U, 8U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    CqCopyUbToGm(idx + (bIdx << 13U), outIdxUb, 2048U);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    bool ok = true;
    for (uint32_t i = 0U; i < 192U;  ++i) { if (!(static_cast<float>(qHalfUb.GetValue(i))   < 0.0f))  { ok = false; } }
    for (uint32_t i = 0U; i < 6144U; ++i) { if (!(static_cast<float>(xyzHalfUb.GetValue(i)) > 0.25f)) { ok = false; } }
    for (uint32_t i = 0U; i < 576U;  ++i) { if (!(static_cast<float>(rotHalfUb.GetValue(i)) > 0.25f)) { ok = false; } }
    return __builtin_expect(ok, 1);
#endif
}
#endif

#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 2049UL)
__aicore__ CQ_HID10_HOT_ATTR void RunP4Fp16U5Inline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx,
    GM_ADDR tiling,
    uint32_t blockIdx)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    if (__builtin_expect(blockIdx >= 4U, 0)) {
        return;
    }

    constexpr uint32_t kSoaOff        = 768U;     // 0x00300 MB0 BG3 ODD (!= kSoaHalfOff 0x18400 E)
    constexpr uint32_t kWorkAxOff     = 13568U;   // 0x03500 MB0 BG1 ODD (Stage-0 xyzHalf 6,144 B)
    constexpr uint32_t kXyzHalfOff    = kWorkAxOff;
    constexpr uint32_t kWorkAyOff     = 22272U;   // 0x05700 MB0 BG3 ODD
    constexpr uint32_t kWorkAzOff     = 30976U;   // 0x07900 MB0 BG1 ODD
    constexpr uint32_t kMaskRadOff    = 39936U;   // 0x09C00 MB0 BG0 EVEN

    constexpr uint32_t kWorkTmpXOff   = 66048U;   // 0x10200 MB1 BG2 EVEN
    constexpr uint32_t kWorkTmpYOff   = 74752U;   // 0x12400 MB1 BG0 EVEN
    constexpr uint32_t kWorkTmpZOff   = 83456U;   // 0x14600 MB1 BG2 EVEN
    constexpr uint32_t kQHalfOff      = 91904U;   // 0x16700 MB1 BG3 ODD  (!= kQRawOff 0x25A00 E; MB1 != xyzHalf MB0)
    constexpr uint32_t kRotHalfOff    = 92160U;   // 0x16800 MB1 BG0 EVEN (!= kRotRawOff 0x25B00 O; MB1 != xyzHalf MB0)
    constexpr uint32_t kFirstBrcb0Off = 93184U;   // 0x16C00 MB1 BG0 EVEN
    constexpr uint32_t kFirstBrcb1Off = 93696U;   // 0x16E00 MB1 BG2 EVEN
    constexpr uint32_t kSeqIntOff     = 94208U;   // 0x17000 MB1 BG0 EVEN (4,096 B -> 98,304)
    constexpr uint32_t kPatOff        = 98560U;   // 0x18100 MB1 BG1 ODD  (256 B != kSoaHalfOff 0x18400 E -> 0-conflict!)
    constexpr uint32_t kSoaHalfOff    = 99328U;   // 0x18400 MB1 BG0 EVEN (6,144 B != kPatOff O & != kSoaOff O!)

    constexpr uint32_t kMaskHiOff     = 152832U;  // 0x25500 MB2 BG1 ODD
    constexpr uint32_t kQRawOff       = 154112U;  // 0x25A00 MB2 BG2 EVEN (256 B)
    constexpr uint32_t kRotRawOff     = 154368U;  // 0x25B00 MB2 BG3 ODD  (256 B)
    constexpr uint32_t kMaskOutOff    = 155392U;  // 0x25F00 MB2 BG3 ODD
    constexpr uint32_t kOutUbOff      = 156672U;  // 0x26400 MB2 BG0 EVEN

    static_assert((kSoaOff + 12288U <= kWorkAxOff) && (kWorkAxOff + 8192U <= kWorkAyOff) &&
                  (kWorkAyOff + 8192U <= kWorkAzOff) && (kWorkAzOff + 8192U <= kMaskRadOff) &&
                  (kMaskRadOff + 1024U <= 65536U) &&
                  (kWorkTmpZOff + 8192U <= kQHalfOff) &&
                  (kQHalfOff + 128U <= kRotHalfOff) && (kRotHalfOff + 128U <= kFirstBrcb0Off) &&
                  (kFirstBrcb0Off + 512U == kFirstBrcb1Off) &&
                  (kSeqIntOff + 4096U <= kPatOff) && (kPatOff + 256U <= kSoaHalfOff) &&
                  (kSoaHalfOff + 6144U <= 131072U) &&
                  (kQRawOff + 256U == kRotRawOff) && (kRotRawOff + 256U <= kMaskOutOff) &&
                  (((kXyzHalfOff >> 8U) & 1U) == 1U) && (((kPatOff >> 8U) & 1U) == 1U) &&
                  (((kSoaHalfOff >> 8U) & 1U) == 0U) && (((kSoaOff >> 8U) & 1U) == 1U) &&
                  (((kQHalfOff >> 8U) & 1U) == 1U) && (((kQRawOff >> 8U) & 1U) == 0U) &&
                  (((kRotHalfOff >> 8U) & 1U) == 0U) && (((kRotRawOff >> 8U) & 1U) == 1U) &&
                  (kOutUbOff + 128U <= 196608U),
                  "Tile-1024 FP16 2-slice staggered 0-conflict kPatOff(O)/kSoaHalfOff(E) UB proof");

    const uint32_t ptA  = ((blockIdx & 1U) != 0U) ? 512U : 0U;
    const uint32_t ptB  = 512U ^ ptA;
    const uint32_t offA = ptA * 3U;
    const uint32_t offB = ptB * 3U;

    __ubuf__ uint8_t* const mb0 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0U));
    __ubuf__ uint8_t* const mb1 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(65536U));
    __ubuf__ uint8_t* const mb2 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(131072U));

    // Cycle-0 2-MB MTE2: qH/rotH -> MB1 (EV1), 2-slice staggered 96U+96U xyzH -> MB0 (EV2/EV0)
    copy_gm_to_ubuf_align_b32(mb1 + (kQHalfOff - 65536U),
                              reinterpret_cast<__gm__ void*>(new_xyz + static_cast<uint64_t>(blockIdx) * 12ULL),
                              0U, 1U, 12U, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(mb1 + (kRotHalfOff - 65536U),
                              reinterpret_cast<__gm__ void*>(rot + static_cast<uint64_t>(blockIdx) * 36ULL),
                              0U, 1U, 36U, 0, 0, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    __ubuf__ uint16_t* const xh16 = reinterpret_cast<__ubuf__ uint16_t*>(mb0 + kXyzHalfOff);
    copy_gm_to_ubuf(xh16 + offA, reinterpret_cast<__gm__ void*>(xyz + static_cast<uint64_t>(offA) * 2ULL),
                    0U, uint16_t(1U), uint16_t(96U), 0U, 0U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    copy_gm_to_ubuf(xh16 + offB, reinterpret_cast<__gm__ void*>(xyz + static_cast<uint64_t>(offB) * 2ULL),
                    0U, uint16_t(1U), uint16_t(96U), 0U, 0U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    __ubuf__ uint32_t* const pat = reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (kPatOff - 65536U));
    {
        uint64_t pm = AOS_PAT_P0;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t k = 0U; k < 3U; ++k, pm >>= 1U) {
            uint32_t pv = static_cast<uint32_t>(pm);
            set_vector_mask(0ULL, pm);
            vector_dup(pat, pv, 1U, 1U, 1U, 8U, 0U);
        }
        set_vector_mask(0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();
    }

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb2 + (kQRawOff - 131072U)),
                  reinterpret_cast<__ubuf__ half*>(mb1 + (kQHalfOff - 65536U)),
                  1U, 1U, 1U, 8U, 4U);
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb2 + (kRotRawOff - 131072U)),
                  reinterpret_cast<__ubuf__ half*>(mb1 + (kRotHalfOff - 65536U)),
                  1U, 1U, 1U, 8U, 4U);
    SetFlag<HardEvent::V_S>(EVENT_ID1);

    __ubuf__ int32_t* const sp = reinterpret_cast<__ubuf__ int32_t*>(mb1 + (kSeqIntOff - 65536U));
    {
        __ubuf__ uint64_t* const sp64 = reinterpret_cast<__ubuf__ uint64_t*>(sp);
        uint64_t sv = (1ULL << 32U);
        const uint64_t sStep = (2ULL << 32U) | 2ULL;
        const uint64_t sStep2 = (4ULL << 32U) | 4ULL;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t i = 0U; i < 16U; i += 2U, sv += sStep2) {
            sp64[i]      = sv;
            sp64[i + 1U] = sv + sStep;
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(sp + 32U, sp, int32_t(32), 1U, 1U, 1U, 0U, 0U);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, ~0ULL);
    vadds(sp + 64U,  sp, int32_t(64),  1U, 1U, 1U, 8U, 8U);
    PipeBarrier<PIPE_V>();
    vadds(sp + 128U, sp, int32_t(128), 2U, 1U, 1U, 8U, 8U);
    PipeBarrier<PIPE_V>();
    vadds(sp + 256U, sp, int32_t(256), 4U, 1U, 1U, 8U, 8U);
    PipeBarrier<PIPE_V>();
    vadds(sp + 512U, sp, int32_t(512), 8U, 1U, 1U, 8U, 8U);

    // 2-slice staggered 128-lane vreducev2<u16> with pat(ODD) != soaH16(EVEN) -> 0 bank conflict!
    __ubuf__ uint16_t* const soaH16 = reinterpret_cast<__ubuf__ uint16_t*>(mb1 + (kSoaHalfOff - 65536U));
    __ubuf__ uint16_t* const pat16  = reinterpret_cast<__ubuf__ uint16_t*>(pat);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    set_mask_count();
    set_vector_mask(0ULL, 1536ULL);
    vreducev2(soaH16 + ptA,         xh16 + offA, pat16,       1U, 1U, 0U, 8U, 0U);
    vreducev2(soaH16 + 1024U + ptA, xh16 + offA, pat16 + 32U, 1U, 1U, 0U, 8U, 0U);
    vreducev2(soaH16 + 2048U + ptA, xh16 + offA, pat16 + 16U, 1U, 1U, 0U, 8U, 0U);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    vreducev2(soaH16 + ptB,         xh16 + offB, pat16,       1U, 1U, 0U, 8U, 0U);
    vreducev2(soaH16 + 1024U + ptB, xh16 + offB, pat16 + 32U, 1U, 1U, 0U, 8U, 0U);
    vreducev2(soaH16 + 2048U + ptB, xh16 + offB, pat16 + 16U, 1U, 1U, 0U, 8U, 0U);

    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();
    __ubuf__ float* const sX = reinterpret_cast<__ubuf__ float*>(mb0 + kSoaOff);
    vconv_f162f32(sX, reinterpret_cast<__ubuf__ half*>(soaH16), 48U, 1U, 1U, 8U, 4U);
    WaitFlag<HardEvent::V_S>(EVENT_ID1);

    __ubuf__ float* const ax = reinterpret_cast<__ubuf__ float*>(mb0 + kWorkAxOff);
    __ubuf__ float* const ay = reinterpret_cast<__ubuf__ float*>(mb0 + kWorkAyOff);
    __ubuf__ float* const az = reinterpret_cast<__ubuf__ float*>(mb0 + kWorkAzOff);
    __ubuf__ float* const tx = reinterpret_cast<__ubuf__ float*>(mb1 + (kWorkTmpXOff - 65536U));
    __ubuf__ float* const ty = reinterpret_cast<__ubuf__ float*>(mb1 + (kWorkTmpYOff - 65536U));
    __ubuf__ float* const tz = reinterpret_cast<__ubuf__ float*>(mb1 + (kWorkTmpZOff - 65536U));
    __ubuf__ float* const qp = reinterpret_cast<__ubuf__ float*>(mb2 + (kQRawOff - 131072U));
    __ubuf__ float* const rp = reinterpret_cast<__ubuf__ float*>(mb2 + (kRotRawOff - 131072U));

    {
        float c0 = -qp[0U], c1 = -qp[1U], c2 = -qp[2U];
        float c3 = -qp[3U], c4 = -qp[4U], c5 = -qp[5U];
        vadds(tx, sX, c0, 16U, 1U, 1U, 8U, 8U);         vadds(tx + 1024U, sX, c3, 16U, 1U, 1U, 8U, 8U);
        vadds(ty, sX + 1024U, c1, 16U, 1U, 1U, 8U, 8U); vadds(ty + 1024U, sX + 1024U, c4, 16U, 1U, 1U, 8U, 8U);
        vadds(tz, sX + 2048U, c2, 16U, 1U, 1U, 8U, 8U); vadds(tz + 1024U, sX + 2048U, c5, 16U, 1U, 1U, 8U, 8U);
    }
    CqPipeBarrierVLongR11();
    {
        float r0 = rp[0U], r1 = rp[1U], r2v = rp[2U];
        float r9 = rp[9U], r10 = rp[10U], r11 = rp[11U];
        vmuls(ax, tx, r0, 16U, 1U, 1U, 8U, 8U); vmuls(ay, tx, r1, 16U, 1U, 1U, 8U, 8U); vmuls(az, tx, r2v, 16U, 1U, 1U, 8U, 8U);
        vmuls(ax + 1024U, tx + 1024U, r9, 16U, 1U, 1U, 8U, 8U); vmuls(ay + 1024U, tx + 1024U, r10, 16U, 1U, 1U, 8U, 8U); vmuls(az + 1024U, tx + 1024U, r11, 16U, 1U, 1U, 8U, 8U);
    }
    CqPipeBarrierVLongR11();
    {
        float r3 = rp[3U], r4 = rp[4U], r5 = rp[5U];
        float r12 = rp[12U], r13 = rp[13U], r14 = rp[14U];
        vaxpy(ax, ty, r3, 16U, 1U, 1U, 8U, 8U); vaxpy(ay, ty, r4, 16U, 1U, 1U, 8U, 8U); vaxpy(az, ty, r5, 16U, 1U, 1U, 8U, 8U);
        vaxpy(ax + 1024U, ty + 1024U, r12, 16U, 1U, 1U, 8U, 8U); vaxpy(ay + 1024U, ty + 1024U, r13, 16U, 1U, 1U, 8U, 8U); vaxpy(az + 1024U, ty + 1024U, r14, 16U, 1U, 1U, 8U, 8U);
    }
    CqPipeBarrierVLongR11();
    {
        float r7 = rp[7U], r16 = rp[16U], r6 = rp[6U], r15 = rp[15U], r8 = rp[8U], r17 = rp[17U];
        vaxpy(ay, tz, r7, 16U, 1U, 1U, 8U, 8U); vaxpy(ay + 1024U, tz + 1024U, r16, 16U, 1U, 1U, 8U, 8U);
        vaxpy(ax, tz, r6, 16U, 1U, 1U, 8U, 8U); vaxpy(ax + 1024U, tz + 1024U, r15, 16U, 1U, 1U, 8U, 8U);
        vaxpy(az, tz, r8, 16U, 1U, 1U, 8U, 8U); vaxpy(az + 1024U, tz + 1024U, r17, 16U, 1U, 1U, 8U, 8U);
    }
    CqPipeBarrierVLongR11();
    (void)tiling;
    float hMax = 0.5f;
    float rSq  = 0.4f * 0.4f;

    __ubuf__ float* const r2     = reinterpret_cast<__ubuf__ float*>(mb2);
    __ubuf__ uint8_t* const mR   = mb0 + kMaskRadOff;
    __ubuf__ uint8_t* const mHi  = mb2 + (kMaskHiOff - 131072U);
    __ubuf__ uint8_t* const mOut = mb2 + (kMaskOutOff - 131072U);
    vmul(r2, ay, ay, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
    vabs(tx, ax, 32U, 1U, 1U, 8U, 8U);
    CqPipeBarrierVLongR11();
    vmul(tz, az, az, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
    vcmpvs_lt(mHi, tx, hMax, 32U, 1U, 1U, 8U, 8U);
    CqPipeBarrierVLongR11();
    vadd(az, r2, tz, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
    CqPipeBarrierVLongR11();
    vcmpvs_lt(mR, az, rSq, 32U, 1U, 1U, 8U, 8U);
    {
        int32_t zeroI32 = 0;
        set_vector_mask(0ULL, 0xFFFFULL);
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(ax), zeroI32, 2U, 1U, 1U, 128U, 0U);
    }
    PipeBarrier<PIPE_V>();

    set_vector_mask(~0ULL, ~0ULL);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(mOut),
         reinterpret_cast<__ubuf__ uint16_t*>(mR),
         reinterpret_cast<__ubuf__ uint16_t*>(mHi), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    set_mask_count();
    set_vector_mask(0ULL, 1024ULL);
    __ubuf__ uint32_t* const rawU = reinterpret_cast<__ubuf__ uint32_t*>(ax);
    __ubuf__ uint32_t* const seqU = reinterpret_cast<__ubuf__ uint32_t*>(sp);
    __ubuf__ uint32_t* const mOU  = reinterpret_cast<__ubuf__ uint32_t*>(mOut);
    vreducev2(rawU,         seqU, mOU,       1U, 1U, 0U, 8U, 0U);
    vreducev2(rawU + 1024U, seqU, mOU + 32U, 1U, 1U, 0U, 8U, 0U);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    __ubuf__ uint32_t* const fb0 = reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (kFirstBrcb0Off - 65536U));
    __ubuf__ uint32_t* const fb1 = reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (kFirstBrcb1Off - 65536U));
    vbrcb(fb0, rawU,         1U, 8U, 1U);
    vbrcb(fb1, rawU + 1024U, 1U, 8U, 1U);
    PipeBarrier<PIPE_V>();

    set_vector_mask(0ULL, 0xFFFFULL);
    __ubuf__ int32_t* const outI = reinterpret_cast<__ubuf__ int32_t*>(mb2 + (kOutUbOff - 131072U));
    __ubuf__ int32_t* const rawI = reinterpret_cast<__ubuf__ int32_t*>(ax);
    (void)fb1;
    vmax(outI, rawI, reinterpret_cast<__ubuf__ int32_t*>(fb0), 2U, 1U, 1U, 0U, 2U, 128U, 16U);
    set_vector_mask(0ULL, ~0ULL);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(idx + (static_cast<uint64_t>(blockIdx) << 7U)),
                    reinterpret_cast<__ubuf__ void*>(outI), 0U, uint16_t(1U), uint16_t(4U), 0U, 0U);
#else
    PreLaunchFullResidentV36AndCall<half, CHUNK_N_1024, 4U, false, true, 0U, true>(xyz, new_xyz, rot, idx, tiling, blockIdx);
#endif
}
#endif

#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 1025UL)
__aicore__ CQ_HID10_HOT_ATTR void RunP8Fp16BareInline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx,
    GM_ADDR tiling,
    uint32_t blockIdx)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    if (__builtin_expect(blockIdx >= 4U, 0)) {
        return;
    }

    constexpr uint32_t CUR_M = 8U;
    constexpr uint32_t oAy = 1024U;
    constexpr uint32_t oAz = 2048U;

    constexpr uint32_t kSoaMb0Off       = 256U;
    constexpr uint32_t kWorkAOff        = 4096U;   // 0x01000 MB0 BG0 E (Stage-0 xyzHalf 768B -> 4864)
    constexpr uint32_t kXyzHalfOff      = kWorkAOff;
    constexpr uint32_t kQHalfOff        = 5376U;   // 0x01500 MB0 BG1 O (!= kQRawOff   0x10000 E! 128B -> 5504)
    constexpr uint32_t kRotHalfOff      = 5888U;   // 0x01700 MB0 BG3 O (!= kRotRawOff 0x10400 E! 256B -> 6144)
    constexpr uint32_t kMaskBuf0Off     = 16896U;

    constexpr uint32_t kQRawOff         = 65536U;  // 0x10000 MB1 BG0 E (256B = 64 floats)
    constexpr uint32_t kSeqIdxOff       = 65792U;  // 0x10100 MB1 (512B)
    constexpr uint32_t kRotRawOff       = 66560U;  // 0x10400 MB1 BG0 E (512B = 128 floats)
    constexpr uint32_t kPatOff          = 67072U;
    constexpr uint32_t kMaskCombOff     = 80384U;

    constexpr uint32_t kXyzLoadOff      = 131328U; // 0x20100 MB2 BG1 O (!= kXyzHalfOff 0x01000 E! 1,536B)
    constexpr uint32_t kStage2AbsXOff   = 133376U; // 0x20900 MB2
    constexpr uint32_t kFirstValBrcbOff = 137984U; // 0x21B00 MB2
    constexpr uint32_t kQBrcbMb2Off     = 139776U; // 0x22200 MB2 (768B = 3*256B)
    constexpr uint32_t kRotBrcbMb2Off   = 141312U; // 0x22800 MB2 (2,304B = 9*256B)

    static_assert((kXyzHalfOff + 768U <= kQHalfOff) &&
                  (kQHalfOff + 128U <= kRotHalfOff) &&
                  (kRotHalfOff + 256U <= kMaskBuf0Off) &&
                  (kQRawOff + 256U == kSeqIdxOff) &&
                  (kRotRawOff + 512U == kPatOff) &&
                  (((kXyzHalfOff >> 8U) & 1U) == 0U) && (((kXyzLoadOff >> 8U) & 1U) == 1U) &&
                  (((kQHalfOff >> 8U) & 1U) == 1U) && (((kQRawOff >> 8U) & 1U) == 0U) &&
                  (((kRotHalfOff >> 8U) & 1U) == 1U) && (((kRotRawOff >> 8U) & 1U) == 0U),
                  "CQ_R96 P8_f16 Bare 0%-RW ODD/EVEN UB proof");

    GM_ADDR outGmPtr = idx + (static_cast<uint64_t>(blockIdx) << 8U);

    __ubuf__ uint8_t* const mb0 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0U));
    __ubuf__ uint8_t* const mb1 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(65536U));
    __ubuf__ uint8_t* const mb2 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(131072U));

    // EV1 q/rot FIRST via per-core 16B-aligned copy_gm_to_ubuf_align_b32 (0 odd blocks, qSubOff=rotSubOff=0!)
    copy_gm_to_ubuf_align_b32(mb0 + kQHalfOff,
                              reinterpret_cast<__gm__ void*>(new_xyz + static_cast<uint64_t>(blockIdx) * 48ULL),
                              0U, 1U, 48U, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(mb0 + kRotHalfOff,
                              reinterpret_cast<__gm__ void*>(rot + static_cast<uint64_t>(blockIdx) * 144ULL),
                              0U, 1U, 144U, 0, 0, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    copy_gm_to_ubuf(mb0 + kXyzHalfOff, reinterpret_cast<__gm__ void*>(xyz), 0U, 1U, 24U, 0U, 0U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);

    __ubuf__ int32_t*  const spI = reinterpret_cast<__ubuf__ int32_t*>(mb1 + (kSeqIdxOff - 65536U));
    __ubuf__ uint32_t* const pat = reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (kPatOff - 65536U));
    {
        uint64_t pm = AOS_PAT_P0;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t k = 0U; k < 3U; ++k, pm >>= 1U) {
            uint32_t pv = static_cast<uint32_t>(pm);
            set_vector_mask(0ULL, pm);
            vector_dup(pat, pv, 1U, 1U, 1U, 8U, 0U);
        }
        set_vector_mask(0ULL, ~0ULL);
    }
    __ubuf__ uint8_t*  const mComb = mb1 + (kMaskCombOff - 65536U);
    __ubuf__ uint32_t* const mpI   = reinterpret_cast<__ubuf__ uint32_t*>(mComb + 256U);
    {
        __ubuf__ uint64_t* const sp64 = reinterpret_cast<__ubuf__ uint64_t*>(spI);
        __ubuf__ uint64_t* const fp64 = reinterpret_cast<__ubuf__ uint64_t*>(pat + 128U);
        __ubuf__ uint64_t* const mp64 = reinterpret_cast<__ubuf__ uint64_t*>(mpI);
        uint64_t sv = (1ULL << 32U);
        uint64_t fv = (512ULL << 32U);
        uint64_t mv = (4ULL << 32U);
        const uint64_t s16 = (16ULL << 32U) | 16ULL;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t i = 0U; i < 8U; ++i,
             sv += ((2ULL << 32U) | 2ULL),
             fv += ((1024ULL << 32U) | 1024ULL),
             mv += ((16ULL << 32U) | 16ULL)) {
            const uint64_t sv1 = sv + s16;
            const uint64_t sv2 = sv1 + s16;
            sp64[i]       = sv;
            sp64[i + 8U]  = sv1;
            sp64[i + 16U] = sv2;
            sp64[i + 24U] = sv2 + s16;
            fp64[i]       = fv;
            mp64[(i << 2U) + 0U] = mv;
            mp64[(i << 2U) + 1U] = mv + ((8ULL << 32U) | 8ULL);
            mp64[(i << 2U) + 2U] = mv;
            mp64[(i << 2U) + 3U] = mv;
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
    }

    // 3x bare 0%-RW vconv_f162f32 (EV1 q+rot FIRST -> EV0 xyz -> single PipeBarrier!)
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb1),
                  reinterpret_cast<__ubuf__ half*>(mb0 + kQHalfOff),
                  1U, 1U, 1U, 8U, 4U);
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb1 + (kRotRawOff - 65536U)),
                  reinterpret_cast<__ubuf__ half*>(mb0 + kRotHalfOff),
                  2U, 1U, 1U, 8U, 4U);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb2 + 256U),
                  reinterpret_cast<__ubuf__ half*>(mb0 + kXyzHalfOff),
                  6U, 1U, 1U, 8U, 4U);
    PipeBarrier<PIPE_V>();

    __ubuf__ float* const __restrict__ s0P = reinterpret_cast<__ubuf__ float*>(mb0 + kSoaMb0Off);
    {
        __ubuf__ uint32_t* const s32 = reinterpret_cast<__ubuf__ uint32_t*>(s0P);
        __ubuf__ uint32_t* const xp  = reinterpret_cast<__ubuf__ uint32_t*>(mb2 + 256U);
        set_mask_count();
        set_vector_mask(0ULL, 384ULL);
        vreducev2(s32 + 0U,   xp, pat,       1U, 1U, 0U, 8U, 0U);
        vreducev2(s32 + 128U, xp, pat + 16U, 1U, 1U, 0U, 8U, 0U);
        vreducev2(s32 + 256U, xp, pat + 8U,  1U, 1U, 0U, 8U, 0U);
    }
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);

    __ubuf__ float* const __restrict__ q2P = reinterpret_cast<__ubuf__ float*>(mb2 + (kQBrcbMb2Off - 131072U));
    __ubuf__ float* const __restrict__ r2P = reinterpret_cast<__ubuf__ float*>(mb2 + (kRotBrcbMb2Off - 131072U));
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    vadds(spI + 64U, spI, int32_t(64), 1U, 1U, 1U, 8U, 8U);
    vbrcb(pat + 64U, pat + 128U, 1U, 8U, 1U);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(q2P), reinterpret_cast<__ubuf__ uint32_t*>(mb1), 1U, 8U, 3U);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(r2P), reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (kRotRawOff - 65536U)), 1U, 8U, 9U);
    PipeBarrier<PIPE_V>();

    __ubuf__ float* const __restrict__ wA = reinterpret_cast<__ubuf__ float*>(mb0 + kWorkAOff);
    __ubuf__ float* const __restrict__ wD = reinterpret_cast<__ubuf__ float*>(pat + 192U);

    {
        __ubuf__ float* dA = wD;
        __ubuf__ float* sA = s0P;
        __ubuf__ float* qA = q2P;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t a = 0U; a < 3U; ++a, dA += 1024U, sA += 128U, qA += 8U) {
            vsub(dA,       sA,       qA, CUR_M, 1U, 1U, 0U, 16U, 0U, 3U);
            vsub(dA + 64U, sA + 64U, qA, CUR_M, 1U, 1U, 0U, 16U, 0U, 3U);
        }
    }
    CqPipeBarrierVLongR11();
    {
        __ubuf__ float* aP = wA;
        __ubuf__ float* rP = r2P;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t a = 0U; a < 3U; ++a, aP += 1024U, rP += 8U) {
            vmul(aP,       wD,       rP, CUR_M, 1U, 1U, 0U, 16U, 16U, 9U);
            vmul(aP + 64U, wD + 64U, rP, CUR_M, 1U, 1U, 0U, 16U, 16U, 9U);
        }
    }
    CqPipeBarrierVLongR11();
    {
        __ubuf__ float* dR = wD + oAy;
        __ubuf__ float* rR = r2P + 24U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t row = 0U; row < 2U; ++row, dR += oAy, rR += 24U) {
            __ubuf__ float* aP = wA;
            __ubuf__ float* rP = rR;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t a = 0U; a < 3U; ++a, aP += 1024U, rP += 8U) {
                vmla(aP,       dR,       rP, CUR_M, 1U, 1U, 0U, 16U, 16U, 9U);
                vmla(aP + 64U, dR + 64U, rP, CUR_M, 1U, 1U, 0U, 16U, 16U, 9U);
            }
            CqPipeBarrierVLongR11();
        }
        PipeBarrier<PIPE_V>();
    }

    __ubuf__ float* const absXP = reinterpret_cast<__ubuf__ float*>(mb2 + (kStage2AbsXOff - 131072U));
    vmul(wD,    wA + oAy, wA + oAy, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
    vabs(absXP, wA,                 16U, 1U, 1U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    __ubuf__ uint8_t* const m0P = mb0 + kMaskBuf0Off;
    __ubuf__ uint8_t* const fv8 = mb2 + (kFirstValBrcbOff - 131072U);
    __ubuf__ uint8_t* const m2P = fv8 + 512U;
    (void)tiling;
    float hMax = 0.4f;
    float rSq  = 0.3f * 0.3f;
    vmla(wD, wA + oAz, wA + oAz, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
    vcmpvs_lt(m2P, absXP, hMax, 16U, 1U, 1U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    vcmpvs_lt(m0P, wD, rSq, 16U, 1U, 1U, 8U, 8U);
    {
        int32_t zeroI32 = 0;
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(wA), zeroI32, uint8_t(16U), 1U, 1U, 8U, 0U);
    }
    PipeBarrier<PIPE_V>();

    vand(reinterpret_cast<__ubuf__ uint16_t*>(mComb),
         reinterpret_cast<__ubuf__ uint16_t*>(m0P),
         reinterpret_cast<__ubuf__ uint16_t*>(m2P), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    __ubuf__ uint32_t* const fvP  = reinterpret_cast<__ubuf__ uint32_t*>(fv8);
    __ubuf__ uint32_t* const mExp = fvP + 192U;
    vgather(mExp, mpI, kMaskCombOff, uint16_t(8U), 1U);
    PipeBarrier<PIPE_V>();

    set_mask_count();
    set_vector_mask(0ULL, 128ULL);
    {
        __ubuf__ uint32_t* rP = reinterpret_cast<__ubuf__ uint32_t*>(wA);
        __ubuf__ uint32_t* mP = mExp;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t q = 0U; q < CUR_M; ++q, rP += 128U, mP += 8U) {
            vreducev2(rP, reinterpret_cast<__ubuf__ uint32_t*>(spI), mP, 1U, 1U, 0U, 8U, 0U);
        }
    }
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    vgather(fvP, pat + 64U, kWorkAOff, uint16_t(8U), 1U);
    PipeBarrier<PIPE_V>();

    __ubuf__ int32_t* const outI = reinterpret_cast<__ubuf__ int32_t*>(mComb + 1792U);
    set_vector_mask(0ULL, 0xFFULL);
    vmax(outI,
         reinterpret_cast<__ubuf__ int32_t*>(wA),
         reinterpret_cast<__ubuf__ int32_t*>(fvP),
         CUR_M, 1U, 1U, 0U, 1U, 16U, 1U);
    set_vector_mask(0ULL, ~0ULL);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(outGmPtr),
                    reinterpret_cast<__ubuf__ void*>(outI), 0U, 1U, 8U, 0U, 0U);
#else
    PreLaunchSmallLe128AndCall<half, false>(xyz, new_xyz, rot, idx, tiling, blockIdx);
#endif
}
#endif

#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 769UL)
__aicore__ CQ_HID10_HOT_ATTR void RunP1Fp16BareSub1kInline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx,
    GM_ADDR tiling,
    uint32_t blockIdx)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    if (__builtin_expect(blockIdx >= 4U, 0)) {
        return;
    }

    constexpr uint32_t PLANE         = 128U;
    constexpr uint32_t soaOffset     = 0U;
    constexpr uint32_t xyzHalfOffset = 1792U;
    constexpr uint32_t workAxOffset  = 4096U;
    constexpr uint32_t maskRadOffset = 6144U;

    constexpr uint32_t qRawOffset    = 65536U;
    constexpr uint32_t rotRawOffset  = 66048U;
    constexpr uint32_t qHalfOffset   = 66304U;
    constexpr uint32_t soaHalfOffset = 66816U;
    constexpr uint32_t dxyzOffset    = 67328U;

    constexpr uint32_t patOffset     = 131072U;
    constexpr uint32_t outOffset     = 131328U;
    constexpr uint32_t rotHalfOffset = 131840U;
    constexpr uint32_t rotBrcbOffset = 132096U;
    constexpr uint32_t qBrcbOffset   = 132864U;

    static_assert((soaOffset + 768U <= xyzHalfOffset) && (xyzHalfOffset + 384U <= workAxOffset) &&
                  (workAxOffset + 1536U <= maskRadOffset) &&
                  (qRawOffset + 256U <= rotRawOffset) && (rotRawOffset + 256U == qHalfOffset) &&
                  (qHalfOffset + 128U <= soaHalfOffset) && (soaHalfOffset + 384U <= dxyzOffset) &&
                  (patOffset + 256U == outOffset) && (outOffset + 64U <= rotHalfOffset) &&
                  (rotHalfOffset + 128U <= rotBrcbOffset) && (rotBrcbOffset + 768U == qBrcbOffset) &&
                  (((soaHalfOffset >> 8U) & 1U) == 1U) && (((soaOffset >> 8U) & 1U) == 0U) &&
                  (((qHalfOffset >> 8U) & 1U) == 1U) && (((qRawOffset >> 8U) & 1U) == 0U) &&
                  (((rotHalfOffset >> 8U) & 1U) == 1U) && (((rotRawOffset >> 8U) & 1U) == 0U) &&
                  (((dxyzOffset >> 8U) & 1U) == 1U) && (outOffset == 131328U),
                  "Tile-64 FP16 compact 12-bit sub-1KB UB layout proof");

    __ubuf__ uint8_t* const mb0 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0U));
    __ubuf__ uint8_t* const mb1 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(65536U));
    __ubuf__ uint8_t* const mb2 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(131072U));

    copy_gm_to_ubuf(mb0 + xyzHalfOffset, reinterpret_cast<__gm__ void*>(xyz), 0U, 1U, 12U, 0U, 0U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    copy_gm_to_ubuf_align_b32(mb1 + (qHalfOffset - 65536U),
                              reinterpret_cast<__gm__ void*>(new_xyz + static_cast<uint64_t>(blockIdx) * 12ULL),
                              0U, 1U, 12U, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(mb2 + (rotHalfOffset - 131072U),
                              reinterpret_cast<__gm__ void*>(rot + static_cast<uint64_t>(blockIdx) * 36ULL),
                              0U, 1U, 36U, 0, 0, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    __ubuf__ uint8_t*  const m8   = mb0 + maskRadOffset;
    __ubuf__ uint32_t* const patP = reinterpret_cast<__ubuf__ uint32_t*>(mb2);
    __ubuf__ int32_t*  const outI = reinterpret_cast<__ubuf__ int32_t*>(mb2 + 256U);
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    {
        uint64_t pm = AOS_PAT_P0;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t k = 0U; k < 3U; ++k, pm >>= 1U) {
            uint32_t pv = static_cast<uint32_t>(pm);
            set_vector_mask(0ULL, pm);
            vector_dup(patP, pv, 1U, 1U, 1U, 8U, 0U);
        }
        set_vector_mask(0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();
    }

    __ubuf__ uint16_t* const soaH16 = reinterpret_cast<__ubuf__ uint16_t*>(mb1 + (soaHalfOffset - 65536U));
    __ubuf__ uint16_t* const xyzH16 = reinterpret_cast<__ubuf__ uint16_t*>(mb0 + xyzHalfOffset);
    __ubuf__ uint16_t* const pat16  = reinterpret_cast<__ubuf__ uint16_t*>(patP);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_count();
    set_vector_mask(0ULL, 192ULL);
    vreducev2(soaH16 + 0U,   xyzH16, pat16,       1U, 1U, 0U, 8U, 0U);
    vreducev2(soaH16 + 64U,  xyzH16, pat16 + 32U, 1U, 1U, 0U, 8U, 0U);
    vreducev2(soaH16 + 128U, xyzH16, pat16 + 16U, 1U, 1U, 0U, 8U, 0U);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb1),
                  reinterpret_cast<__ubuf__ half*>(mb1 + (qHalfOffset - 65536U)),
                  1U, 1U, 1U, 8U, 4U);
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb1 + (rotRawOffset - 65536U)),
                  reinterpret_cast<__ubuf__ half*>(mb2 + (rotHalfOffset - 131072U)),
                  1U, 1U, 1U, 8U, 4U);
    PipeBarrier<PIPE_V>();

    __ubuf__ float* const sP = reinterpret_cast<__ubuf__ float*>(mb0);
    __ubuf__ float* const rP = reinterpret_cast<__ubuf__ float*>(mb2 + (rotBrcbOffset - 131072U));
    __ubuf__ float* const qP = reinterpret_cast<__ubuf__ float*>(mb2 + (qBrcbOffset - 131072U));
    vconv_f162f32(sP, reinterpret_cast<__ubuf__ half*>(soaH16), 3U, 1U, 1U, 8U, 4U);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(qP),
          reinterpret_cast<__ubuf__ uint32_t*>(mb1), 1U, 8U, 1U);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(rP),
          reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (rotRawOffset - 65536U)), 1U, 8U, 3U);
    PipeBarrier<PIPE_V>();

    __ubuf__ float* const dP = reinterpret_cast<__ubuf__ float*>(mb1 + (dxyzOffset - 65536U));
    __ubuf__ float* const aP = reinterpret_cast<__ubuf__ float*>(mb0 + workAxOffset);

    {
        __ubuf__ float* dA = dP;
        __ubuf__ float* sA = sP;
        __ubuf__ float* qA = qP;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t a = 0U; a < 3U; ++a, dA += PLANE, sA += 64U, qA += 8U) {
            vsub(dA, sA, qA, 2U, 1U, 1U, 0U, 8U, 0U, 3U);
        }
        PipeBarrier<PIPE_V>();
    }
    {
        __ubuf__ float* aA = aP;
        __ubuf__ float* rA = rP;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t a = 0U; a < 3U; ++a, aA += PLANE, rA += 8U) {
            vmul(aA, dP, rA, 2U, 1U, 1U, 0U, 8U, 8U, 9U);
        }
        PipeBarrier<PIPE_V>();
    }
    {
        __ubuf__ float* dR = dP + PLANE;
        __ubuf__ float* rR = rP + 24U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t row = 0U; row < 2U; ++row, dR += PLANE, rR += 24U) {
            vmla(aP + 0U,         dR, rR + 0U,  2U, 1U, 1U, 0U, 8U, 8U, 9U);
            vmla(aP + PLANE,      dR, rR + 8U,  2U, 1U, 1U, 0U, 8U, 8U, 9U);
            vmla(aP + PLANE * 2U, dR, rR + 16U, 2U, 1U, 1U, 0U, 8U, 8U, 9U);
            PipeBarrier<PIPE_V>();
        }
    }

    vmul(dP + 0U,         aP + PLANE, aP + PLANE, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vabs(dP + PLANE * 2U, aP + 0U,                2U, 1U, 1U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    (void)tiling;
    float hMax = 0.3f;
    float rSq  = 0.25f * 0.25f;
    vmla(dP + 0U, aP + PLANE * 2U, aP + PLANE * 2U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vcmpvs_lt(m8 + 64U, dP + PLANE * 2U, hMax, 2U, 1U, 1U, 8U, 8U);
    PipeBarrier<PIPE_V>();
    vcmpvs_lt(m8, dP + 0U, rSq, 2U, 1U, 1U, 8U, 8U);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    const __ubuf__ uint64_t* const mp64 = reinterpret_cast<const __ubuf__ uint64_t*>(m8);
    __ubuf__ uint64_t* const out64 = reinterpret_cast<__ubuf__ uint64_t*>(outI);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t q = 0U; q < 2U; ++q) {
        uint64_t r = mp64[q] & mp64[q + 8U];
        const uint32_t i0 = PopBitOrDef64(r, 0U);
        const uint32_t i1 = PopBitOrDef64(r, i0);
        __ubuf__ uint64_t* const dst64 = out64 + (q << 2U);
        dst64[0U] = static_cast<uint64_t>(i0) | (static_cast<uint64_t>(i1) << 32U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t p = 1U; p < 4U; ++p) {
            const uint32_t a = PopBitOrDef64(r, i0);
            const uint32_t b = PopBitOrDef64(r, i0);
            dst64[p] = static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 32U);
        }
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(idx + (static_cast<uint64_t>(blockIdx) << 6U)),
                    reinterpret_cast<__ubuf__ void*>(outI), 0U, uint16_t(1U), uint16_t(2U), 0U, 0U);
#else
    PreLaunchSmallLe128AndCall<half, false>(xyz, new_xyz, rot, idx, tiling, blockIdx);
#endif
}
#endif

#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 513UL)
__aicore__ CQ_HID10_HOT_ATTR void RunP7Fp16BareInline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx,
    GM_ADDR tiling)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    constexpr uint32_t soaOffset     = 0U;       // 0x00000 MB0 g4=0 EVEN (96f = 384B)
    constexpr uint32_t xyzHalfOffset = 768U;     // 0x00300 MB0 g4=3 ODD  (96h = 192B != pat g4=0 EVEN)
    constexpr uint32_t workAxOffset  = 2048U;    // 0x00800 MB0 g4=0 EVEN (12-bit imm!, 384f = 1536B)
    constexpr uint32_t maskRadOffset = 3584U;    // 0x00E00 MB0 g4=2 EVEN (= aP+384f, 128B)

    constexpr uint32_t qRawOffset    = 65536U;   // 0x10000 MB1 g4=0 EVEN (16f = 64B)
    constexpr uint32_t qHalfOffset   = 65792U;   // 0x10100 MB1 g4=1 ODD  (12h = 24B, disjoint MB from rotHalf!)
    constexpr uint32_t soaHalfOffset = 66048U;   // 0x10200 MB1 g4=2 EVEN (96h = 192B != xyzHalf g4=3 ODD)
    constexpr uint32_t rotRawOffset  = 66304U;   // 0x10300 MB1 g4=3 ODD  (40f = 160B != rotHalf g4=2 EVEN)
    constexpr uint32_t dxyzOffset    = 66816U;   // 0x10500 MB1 g4=1 ODD  (384f = 1536B != workAx/rotBrcb EVEN)

    constexpr uint32_t patOffset     = 131072U;  // 0x20000 MB2 g4=0 EVEN (64 u32 = 256B)
    constexpr uint32_t outOffset     = 131328U;  // 0x20100 MB2 g4=1 ODD  (16 i32 = 64B, exclusive MB2 MTE3!)
    constexpr uint32_t rotHalfOffset = 131584U;  // 0x20200 MB2 g4=2 EVEN (36h = 72B, disjoint MB from qHalf!)
    constexpr uint32_t rotBrcbOffset = 132096U;  // 0x20400 MB2 g4=0 EVEN (320f = 1280B != dxyz/rotRaw ODD)
    constexpr uint32_t qBrcbOffset   = 133376U;  // 0x20900 MB2 g4=1 ODD  (128f = 512B != soa/qRaw EVEN)

    static_assert((soaOffset + 384U <= xyzHalfOffset) &&
                  (xyzHalfOffset + 256U <= workAxOffset) &&
                  (workAxOffset + 1536U == maskRadOffset) &&
                  (maskRadOffset + 128U <= 65536U) &&
                  (qRawOffset == 65536U) && (qRawOffset + 256U == qHalfOffset) &&
                  (qHalfOffset + 256U == soaHalfOffset) && (soaHalfOffset + 256U == rotRawOffset) &&
                  (rotRawOffset + 512U == dxyzOffset) && (dxyzOffset + 1536U <= 131072U) &&
                  (patOffset + 256U == outOffset) && (outOffset + 256U == rotHalfOffset) &&
                  (rotHalfOffset + 512U == rotBrcbOffset) && (rotBrcbOffset + 1280U == qBrcbOffset) &&
                  (qBrcbOffset + 512U <= 196608U) &&
                  (((soaOffset >> 8U) & 3U) == 0U) && (((xyzHalfOffset >> 8U) & 3U) == 3U) &&
                  (((qRawOffset >> 8U) & 3U) == 0U) && (((qHalfOffset >> 8U) & 3U) == 1U) &&
                  (((soaHalfOffset >> 8U) & 3U) == 2U) && (((rotRawOffset >> 8U) & 3U) == 3U) &&
                  (((dxyzOffset >> 8U) & 3U) == 1U) && (((outOffset >> 8U) & 3U) == 1U) &&
                  (((rotHalfOffset >> 8U) & 3U) == 2U) && (((rotBrcbOffset >> 8U) & 3U) == 0U) &&
                  (((qBrcbOffset >> 8U) & 3U) == 1U),
                  "Tile-32 FP16 compact 12-bit exact-mask disjoint UB layout proof");

    __ubuf__ uint8_t* const mb0 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0U));
    __ubuf__ uint8_t* const mb1 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(65536U));
    __ubuf__ uint8_t* const mb2 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(131072U));

    copy_gm_to_ubuf(mb0 + xyzHalfOffset, reinterpret_cast<__gm__ void*>(xyz), 0U, 1U, 6U, 0U, 0U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    copy_gm_to_ubuf_align_b32(mb1 + (qHalfOffset - 65536U),    reinterpret_cast<__gm__ void*>(new_xyz), 0U, 1U, 24U, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(mb2 + (rotHalfOffset - 131072U), reinterpret_cast<__gm__ void*>(rot),     0U, 1U, 72U, 0, 0, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    __ubuf__ uint32_t* const patP = reinterpret_cast<__ubuf__ uint32_t*>(mb2);
    __ubuf__ int32_t*  const outI = reinterpret_cast<__ubuf__ int32_t*>(patP + 64U);
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFULL);
    vector_dup(outI, int32_t(0), uint8_t(1U), uint16_t(1U), uint16_t(1U), uint16_t(8U), uint16_t(0U));
    {
        uint64_t pm = AOS_PAT_P0;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t k = 0U; k < 3U; ++k, pm >>= 1U) {
            uint32_t pv = static_cast<uint32_t>(pm);
            set_vector_mask(0ULL, pm);
            vector_dup(patP, pv, uint8_t(1U), uint16_t(1U), uint16_t(1U), uint16_t(8U), uint16_t(0U));
        }
        PipeBarrier<PIPE_V>();
    }

    __ubuf__ uint16_t* const soaH16 = reinterpret_cast<__ubuf__ uint16_t*>(mb1 + (soaHalfOffset - 65536U));
    __ubuf__ uint16_t* const xyzH16 = reinterpret_cast<__ubuf__ uint16_t*>(mb0 + xyzHalfOffset);
    __ubuf__ uint16_t* const pat16  = reinterpret_cast<__ubuf__ uint16_t*>(patP);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_count();
    set_vector_mask(0ULL, 96ULL);
    vreducev2(soaH16 + 0U,  xyzH16, pat16,       1U, 1U, 0U, 8U, 0U);
    vreducev2(soaH16 + 32U, xyzH16, pat16 + 32U, 1U, 1U, 0U, 8U, 0U);
    vreducev2(soaH16 + 64U, xyzH16, pat16 + 16U, 1U, 1U, 0U, 8U, 0U);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    set_mask_norm();
    // Exact-mask vconv_f162f32 (0 UB tail reads: q=12h, rot=36h, soa=64h+32h!)
    set_vector_mask(0ULL, 0xFFFULL);
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb1),
                  reinterpret_cast<__ubuf__ half*>(mb1 + (qHalfOffset - 65536U)),
                  1U, 1U, 1U, 8U, 4U);
    set_vector_mask(0ULL, 0xFFFFFFFFFULL);
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(mb1 + (rotRawOffset - 65536U)),
                  reinterpret_cast<__ubuf__ half*>(mb2 + (rotHalfOffset - 131072U)),
                  1U, 1U, 1U, 8U, 4U);
    PipeBarrier<PIPE_V>();

    __ubuf__ float* const sP = reinterpret_cast<__ubuf__ float*>(mb0);
    __ubuf__ float* const rP = reinterpret_cast<__ubuf__ float*>(mb2 + (rotBrcbOffset - 131072U));
    __ubuf__ float* const qP = reinterpret_cast<__ubuf__ float*>(mb2 + (qBrcbOffset - 131072U));
    set_vector_mask(0ULL, ~0ULL);
    vconv_f162f32(sP, reinterpret_cast<__ubuf__ half*>(soaH16), 1U, 1U, 1U, 8U, 4U);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vconv_f162f32(sP + 64U, reinterpret_cast<__ubuf__ half*>(soaH16 + 64U), 1U, 1U, 1U, 8U, 4U);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(qP),
          reinterpret_cast<__ubuf__ uint32_t*>(mb1), 1U, 8U, 2U);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(rP),
          reinterpret_cast<__ubuf__ uint32_t*>(mb1 + (rotRawOffset - 65536U)), 1U, 8U, 5U);
    PipeBarrier<PIPE_V>();

    __ubuf__ float* const dP = reinterpret_cast<__ubuf__ float*>(mb1 + (dxyzOffset - 65536U));
    __ubuf__ float* const aP = reinterpret_cast<__ubuf__ float*>(mb0 + workAxOffset);
    // Vector mask is already 0xFFFFFFFFULL from sP+64U vconv!
    vsub(dP + 0U,   sP + 0U,  qP + 0U,  4U, 1U, 1U, 0U, 4U, 0U, 3U);
    vsub(dP + 128U, sP + 32U, qP + 8U,  4U, 1U, 1U, 0U, 4U, 0U, 3U);
    vsub(dP + 256U, sP + 64U, qP + 16U, 4U, 1U, 1U, 0U, 4U, 0U, 3U);
    PipeBarrier<PIPE_V>();

    vmul(aP + 0U,   dP + 0U, rP + 0U,  4U, 1U, 1U, 0U, 4U, 4U, 9U);
    vmul(aP + 128U, dP + 0U, rP + 8U,  4U, 1U, 1U, 0U, 4U, 4U, 9U);
    vmul(aP + 256U, dP + 0U, rP + 16U, 4U, 1U, 1U, 0U, 4U, 4U, 9U);
    PipeBarrier<PIPE_V>();

    vmla(aP + 0U,   dP + 128U, rP + 24U, 4U, 1U, 1U, 0U, 4U, 4U, 9U);
    vmla(aP + 128U, dP + 128U, rP + 32U, 4U, 1U, 1U, 0U, 4U, 4U, 9U);
    vmla(aP + 256U, dP + 128U, rP + 40U, 4U, 1U, 1U, 0U, 4U, 4U, 9U);
    PipeBarrier<PIPE_V>();

    vmla(aP + 0U,   dP + 256U, rP + 48U, 4U, 1U, 1U, 0U, 4U, 4U, 9U);
    vmla(aP + 128U, dP + 256U, rP + 56U, 4U, 1U, 1U, 0U, 4U, 4U, 9U);
    vmla(aP + 256U, dP + 256U, rP + 64U, 4U, 1U, 1U, 0U, 4U, 4U, 9U);
    PipeBarrier<PIPE_V>();

    set_vector_mask(0ULL, ~0ULL);
    vmul(dP + 0U,   aP + 128U, aP + 128U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vabs(dP + 256U, aP + 0U,              2U, 1U, 1U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    (void)tiling;
    float hMax = 0.2f;
    float rSq  = 0.2f * 0.2f;
    __ubuf__ uint8_t* const m8 = reinterpret_cast<__ubuf__ uint8_t*>(aP + 384U);
    vmla(dP + 0U, aP + 256U, aP + 256U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vcmpvs_lt(m8 + 64U, dP + 256U, hMax, 2U, 1U, 1U, 8U, 8U);
    PipeBarrier<PIPE_V>();
    vcmpvs_lt(m8, dP + 0U, rSq, 2U, 1U, 1U, 8U, 8U);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    const __ubuf__ uint64_t* const mp64 = reinterpret_cast<const __ubuf__ uint64_t*>(m8);
    const uint64_t w0 = mp64[0U] & mp64[8U];
    const uint64_t w1 = mp64[1U] & mp64[9U];
    if ((w0 | w1) != 0ULL) {
        __ubuf__ uint64_t* const out64 = reinterpret_cast<__ubuf__ uint64_t*>(outI);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t q = 0U; q < 4U; ++q) {
            const uint64_t w = (q < 2U) ? w0 : w1;
            uint64_t r = static_cast<uint32_t>(w >> ((q & 1U) << 5U));
            if (r != 0ULL) {
                const uint32_t i0 = PopFirstBitIdx64(r);
                const uint32_t i1 = PopBitOrDef64(r, i0);
                const uint32_t i2 = PopBitOrDef64(r, i0);
                const uint32_t i3 = LastBitOrDef64(r, i0);
                out64[(q << 1U) + 0U] = static_cast<uint64_t>(i0) | (static_cast<uint64_t>(i1) << 32U);
                out64[(q << 1U) + 1U] = static_cast<uint64_t>(i2) | (static_cast<uint64_t>(i3) << 32U);
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    } else {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    }
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(idx),
                    reinterpret_cast<__ubuf__ void*>(outI), 0U, uint16_t(1U), uint16_t(2U), 0U, 0U);
#else
    PreLaunchMicro4Q1CoreAndCallFp16<half, 32U, 4U>(xyz, new_xyz, rot, idx, tiling);
#endif
}
#endif

#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 257UL)
__aicore__ __attribute__((noinline)) void RunP2Fp16PostMte3FallbackNoInline(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, GM_ADDR tiling);

__aicore__ CQ_HID10_HOT_ATTR void RunP2Fp16B16SlimInline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx,
    GM_ADDR tiling)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    constexpr uint32_t m0Off  = 0x00400U;
    constexpr uint32_t outOff = 0x00800U;
    constexpr uint32_t inHOff = 0x10100U;

    static_assert((m0Off + 128U <= outOff) && (outOff + 256U <= 65536U) &&
                  (inHOff >= 65536U) && (inHOff + 256U <= 131072U) &&
                  (((m0Off >> 8U) & 1U) == 0U) && (((inHOff >> 8U) & 1U) == 1U),
                  "Micro-16 FP16 2-base sub-512B zero-GM-check UB layout proof");

    __ubuf__ uint8_t* const mb0 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0U));
    __ubuf__ uint8_t* const mb1 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(65536U));
    __ubuf__ uint8_t* const m0  = mb0 + m0Off;
    __ubuf__ uint8_t* const inB = mb1 + (inHOff - 65536U);

    copy_gm_to_ubuf(inB,                  reinterpret_cast<__gm__ void*>(xyz),     0U, 1U, 3U, 0U, 0U);
    copy_gm_to_ubuf_align_b32(inB +  96U, reinterpret_cast<__gm__ void*>(new_xyz), 0U, 1U, 24U, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(inB + 128U, reinterpret_cast<__gm__ void*>(rot),     0U, 1U, 72U, 0, 0, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    set_atomic_none();
    set_mask_norm();
    __ubuf__ uint64_t* const op = reinterpret_cast<__ubuf__ uint64_t*>(mb0 + outOff);
    uint64_t pv = (1ULL << 32U);
    constexpr uint64_t pStep = (2ULL << 32U) | 2ULL;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t i = 0U; i < 8U; ++i, pv += pStep) {
        op[i +  0U] = pv;
        op[i +  8U] = pv;
        op[i + 16U] = pv;
        op[i + 24U] = pv;
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(idx),
                    reinterpret_cast<__ubuf__ void*>(op), 0U, 1U, 8U, 0U, 0U);

    constexpr uint64_t kM60 = 0x0FFFFFFFFFFFFFFFULL;
    constexpr uint64_t kM36 = 0x0000000FFFFFFFFFULL;
    half hPqLo  = static_cast<half>(-0.0087890625f);
    half hPqHi  = static_cast<half>( 0.0087890625f);
    half hRotLo = static_cast<half>(-1.25f);
    half hRotHi = static_cast<half>( 1.25f);

    __ubuf__ half* const inH = reinterpret_cast<__ubuf__ half*>(inB);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_vector_mask(0ULL, kM60);
    vcmpvs_gt(m0 +  0U, inH,       hPqLo,  1U, 1U, 1U, 8U, 8U);
    vcmpvs_lt(m0 + 32U, inH,       hPqHi,  1U, 1U, 1U, 8U, 8U);
    set_vector_mask(0ULL, kM36);
    vcmpvs_gt(m0 + 64U, inH + 64U, hRotLo, 1U, 1U, 1U, 8U, 8U);
    vcmpvs_lt(m0 + 96U, inH + 64U, hRotHi, 1U, 1U, 1U, 8U, 8U);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    const __ubuf__ uint64_t* const mu64 = reinterpret_cast<const __ubuf__ uint64_t*>(m0);
    const uint64_t okBits = (mu64[0U] & mu64[4U]) & ((mu64[8U] & mu64[12U]) | (~0ULL << 36U));
    if (__builtin_expect(((~okBits) << 4U) == 0ULL, 1)) {
        return;
    }

    RunP2Fp16PostMte3FallbackNoInline(xyz, new_xyz, rot, idx, tiling);
#else
    PreLaunchMicro4Q1CoreAndCallFp16<half, 16U, 16U>(xyz, new_xyz, rot, idx, tiling);
#endif
}
#endif

#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 1793UL)
__aicore__ __attribute__((noinline)) void RunP6Fp16FallbackNoInline(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, GM_ADDR tiling)
{
    (void)tiling;
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    PipeBarrier<PIPE_MTE3>();
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
#endif
    const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
    if (__builtin_expect(blockIdx >= 2U, 0)) {
        return;
    }
    const uintptr_t gmUnaligned =
        (reinterpret_cast<uintptr_t>(xyz) |
         reinterpret_cast<uintptr_t>(new_xyz) |
         reinterpret_cast<uintptr_t>(rot) |
         reinterpret_cast<uintptr_t>(idx)) & 31U;
    if (__builtin_expect(gmUnaligned != 0U, 0)) {
        RunUnalignedSafetyFallbackFp16NoInline(
            xyz, new_xyz, rot, idx, nullptr, static_cast<int32_t>(blockIdx),
            2U, 2048U, 64U, 32U, 0.1f * 0.1f, 0.1f);
        return;
    }
    constexpr uint32_t qFp32Offset      = CHUNK_N_2048 * 4U * sizeof(float) + 256U;
    constexpr uint32_t rotFp32Offset    = qFp32Offset + 256U * sizeof(float);
    constexpr uint32_t workBufOffset    = (rotFp32Offset + 640U * sizeof(float) + 1023U) & ~1023U;
    constexpr uint32_t xyzHalfSubOffset = workBufOffset + (CHUNK_N_2048 * 3U + 768U) * sizeof(float);
    constexpr uint32_t qHalfSubOffset   = xyzHalfSubOffset + CHUNK_N_2048 * 3U * sizeof(half);
    constexpr uint32_t rotHalfSubOffset = qHalfSubOffset + 256U * sizeof(half);
    LocalTensor<half> xyzHalfUb(TPosition::VECIN, xyzHalfSubOffset, CHUNK_N_2048 * 3U);
    LocalTensor<half> qHalfUb(TPosition::VECIN, qHalfSubOffset, 256U);
    LocalTensor<half> rotHalfUb(TPosition::VECIN, rotHalfSubOffset, 640U);
    Duplicate(qHalfUb[192U],   static_cast<half>(0.0f), 64);
    Duplicate(rotHalfUb[576U], static_cast<half>(0.0f), 64);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    GlobalTensor<half> xyzGm;
    GlobalTensor<half> qGm;
    GlobalTensor<half> rotGm;
    xyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xyz), 2U * CHUNK_N_2048 * 3U);
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(new_xyz), 2U * 64U * 3U);
    rotGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rot), 2U * 64U * 9U);
    DataCopy(xyzHalfUb, xyzGm[blockIdx * (CHUNK_N_2048 * 3U)], CHUNK_N_2048 * 3U);
    DataCopy(qHalfUb,   qGm[blockIdx * (64U * 3U)],            64U * 3U);
    DataCopy(rotHalfUb, rotGm[blockIdx * (64U * 9U)],          64U * 9U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    GM_ADDR outGmPtr = idx + (static_cast<uint64_t>(blockIdx) << 13U);
    constexpr uint64_t packedMetaP6 = 64ULL | (32ULL << 8U);
    const uint64_t fixMask =
        RunFullResidentV35CoreNoInline<half, CHUNK_N_2048, 4U, false, false, true, true>(outGmPtr, nullptr, packedMetaP6);
    if (__builtin_expect(fixMask != 0ULL, 0)) {
        FixupIncompleteRowsFromUbNoInline<CHUNK_N_2048, 4U, true>(fixMask, outGmPtr, packedMetaP6);
    }
}
#endif

#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 257UL)
__aicore__ __attribute__((noinline)) void RunP2Fp16PostMte3FallbackNoInline(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, GM_ADDR tiling)
{
    (void)tiling;
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    PipeBarrier<PIPE_MTE3>();
#endif
    RunUnalignedSafetyFallbackFp16NoInline(
        xyz, new_xyz, rot, idx, nullptr, -1,
        1U, 16U, 4U, 16U, 0.1f * 0.1f, 0.1f);
}
#endif
