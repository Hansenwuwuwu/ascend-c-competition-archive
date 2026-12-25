#pragma once
#ifndef FPS_FINALS18_HIDDEN_H_
#define FPS_FINALS18_HIDDEN_H_
// ============================================================================
// Extended FP32 (N=2048 K=128) and FP16 specialized kernel module
//   Included inside `namespace FpsKernelShared { inline namespace ColdGen { ... } }`
//   Split out of `op_kernel/furthest_point_sample.cpp` so every source file stays
//   modularized for fast parallel compilation and clean I-cache isolation.
// ============================================================================



#if defined(FPS_V276_P1_LIVENESS_COUNTERS)
struct FpsV276P1Stats {
    uint64_t e1_1537VmaxFoldHits;
    uint64_t e1_1537VmaxFoldFb;
    uint64_t e1_257PipeHits;
    uint64_t e1_257PipeFb;
    uint64_t e2_c5Rot4qCalls;
    uint64_t e2_c5Rot4qFp1;
    uint64_t e2_c5Rot4qFp2;
    uint64_t e2_c5Rot4qSlow;
    uint64_t e2_c5Rot4qRescan;
    uint64_t e2_c5Rot4qHandoff;
    uint64_t e2_c5Rot4qFb;
    uint64_t e3_c3Cmp64Hits;
    uint64_t e3_c3Cmp64Res;
    uint64_t e3_c3Cmp64U64Pairs;
};
inline FpsV276P1Stats& FpsV276P1StatsRef() { static FpsV276P1Stats s{}; return s; }
#define FPS_V276_P1_INC(field) (++FpsKernelShared::FpsV276P1StatsRef().field)
#else
#define FPS_V276_P1_INC(field) ((void)0)
#endif


#ifndef FPS_V277_INC
#ifdef FPS_V277_LIVENESS_COUNTERS
struct FpsV277Stats {
    uint64_t f1_257Sub1kHits  = 0ULL;
    uint64_t f1_257Sub1kFb    = 0ULL;
    uint64_t f1_k16Sub1kHits  = 0ULL;
    uint64_t f1_k16Sub1kFb    = 0ULL;
    uint64_t f2_c5ShortkHits  = 0ULL;
    uint64_t f2_c5C128Hits    = 0ULL;
    uint64_t f2_c5ResumeCalls = 0ULL;
    uint64_t f3_c9Rot4qCalls  = 0ULL;
    uint64_t f3_c9Mid512Hits  = 0ULL;
    uint64_t f3_c9C128Hits    = 0ULL;
    uint64_t f3_c9ResumeCalls = 0ULL;
};
inline FpsV277Stats& FpsV277GetStats() { static FpsV277Stats s; return s; }
#define FPS_V277_INC(field) (++FpsKernelShared::FpsV277GetStats().field)
#else
#define FPS_V277_INC(field) ((void)0)
#endif
#endif

#ifndef FPS_V260_INC

#ifdef FPS_V260_LIVENESS_COUNTERS
struct FpsV260Stats {
    uint64_t c5Cmp128Calls    = 0ULL;
    uint64_t c5Cmp128Done     = 0ULL;
    uint64_t c5Cmp128Res      = 0ULL;
    uint64_t c5ReplayPts      = 0ULL;
    uint64_t c9Cmp128Calls    = 0ULL;
    uint64_t c9Cmp128Done     = 0ULL;
    uint64_t c9Cmp128Res      = 0ULL;
    uint64_t c9ReplayPts      = 0ULL;
    uint64_t c9Vs1Fp1         = 0ULL;
    uint64_t c9Vs1Fp2         = 0ULL;
    uint64_t c9Vs1Slow        = 0ULL;
};
inline FpsV260Stats& FpsV260GetStats() { static FpsV260Stats s; return s; }
#define FPS_V260_INC(field) (++FpsV260GetStats().field)
#define FPS_V260_ADD(field, v) (FpsV260GetStats().field += (v))
#else
#define FPS_V260_INC(field) ((void)0)
#define FPS_V260_ADD(field, v) ((void)0)
#endif

#endif


#ifdef FPS_V261_LIVENESS_COUNTERS
struct FpsV261Stats {
    uint64_t modeB_c9f32     = 0ULL;
    uint64_t modeB_f16Flat   = 0ULL;
    uint64_t modeB_f16Long   = 0ULL;
    uint64_t f16NoBarC128    = 0ULL;
    uint64_t c9f32NoBarC128  = 0ULL;
    uint64_t pruneC9F16      = 0ULL;
    uint64_t pruneC9F16_S2   = 0ULL;
    uint64_t pruneC5F16      = 0ULL;
    uint64_t pruneC9F32      = 0ULL;
    uint64_t pruneFb         = 0ULL;
    uint64_t c5IterCalls     = 0ULL;
    uint64_t c5IterPasses    = 0ULL;
    uint64_t c5IterReplays   = 0ULL;
    uint64_t c5IterDone      = 0ULL;
    uint64_t c5IterRes       = 0ULL;
};
inline FpsV261Stats& FpsV261GetStats() { static FpsV261Stats s; return s; }
#define FPS_V261_INC(field) (++FpsKernelShared::FpsV261GetStats().field)
#define FPS_V261_ADD(field, v) (FpsKernelShared::FpsV261GetStats().field += (v))
#else
#define FPS_V261_INC(field) ((void)0)
#define FPS_V261_ADD(field, v) ((void)0)
#endif


#ifdef FPS_V262_LIVENESS_COUNTERS
struct FpsV262Stats {
    uint64_t modeB_c2f16Zero   = 0ULL;
    uint64_t modeB_c2f16Fb     = 0ULL;
    uint64_t modeB_smallNoBar  = 0ULL;
    uint64_t f16FlatFolded     = 0ULL;
    uint64_t f16C128BmStep3    = 0ULL;
    uint64_t f16C128U64Pairs   = 0ULL;
    uint64_t c9f32P1Hoist      = 0ULL;
    uint64_t c9f32WinQ2Skip    = 0ULL;
    uint64_t p1f1StreamSync    = 0ULL;
    uint64_t f16Rot4qCalls     = 0ULL;
    uint64_t f16Rot4qFp1       = 0ULL;
    uint64_t f16Rot4qFp2       = 0ULL;
    uint64_t f16Rot4qSlow      = 0ULL;
    uint64_t f16Rot4qRescan    = 0ULL;
    uint64_t f16Rot4qHandoff   = 0ULL;
    uint64_t f16Rot4qFb        = 0ULL;
};
inline FpsV262Stats& FpsV262GetStats() { static FpsV262Stats s; return s; }
#define FPS_V262_INC(field) (++FpsKernelShared::FpsV262GetStats().field)
#define FPS_V262_ADD(field, v) (FpsKernelShared::FpsV262GetStats().field += (v))
#else
#define FPS_V262_INC(field) ((void)0)
#define FPS_V262_ADD(field, v) ((void)0)
#endif


#ifndef FPS_V276_INC
#ifdef FPS_V276_LIVENESS_COUNTERS
struct FpsV276Stats {
    uint64_t e4VmaxFoldCalls = 0ULL;
    uint64_t e4TieCertHits   = 0ULL;
    uint64_t e4TieResFixes   = 0ULL;
    uint64_t e4Mid512Calls   = 0ULL;
    uint64_t e4Mid512Hits    = 0ULL;
    uint64_t e4C128Hits      = 0ULL;
    uint64_t e4ResumeCalls   = 0ULL;
    uint64_t e5P1Calls       = 0ULL;
    uint64_t e5Mid1024Calls  = 0ULL;
    uint64_t e5MidRot4qFp1   = 0ULL;
    uint64_t e5Mid1024Hits   = 0ULL;
    uint64_t e5C128Hits      = 0ULL;
    uint64_t e5ZeroRedmaFb   = 0ULL;
};
inline FpsV276Stats& FpsV276GetStats() { static FpsV276Stats s; return s; }
#define FPS_V276_INC(field) (++FpsKernelShared::FpsV276GetStats().field)
#else
#define FPS_V276_INC(field) ((void)0)
#endif
#endif

#ifndef FPS_V263_INC
#ifdef FPS_V263_LIVENESS_COUNTERS
struct FpsV263Stats {
    uint64_t opt3C4C6TailCold  = 0ULL;
    uint64_t c5P1SinkP5        = 0ULL;
    uint64_t c5ZcIncReplayPts  = 0ULL;
    uint64_t c5ZcIncCalls      = 0ULL;
    uint64_t c5ZcDynRows       = 0ULL;
    uint64_t c9f32SplitVmin    = 0ULL;
    uint64_t c9f32DynChunk3    = 0ULL;
    uint64_t c9f16NoWrapRot4q  = 0ULL;
    uint64_t f16Small2Way      = 0ULL;
    uint64_t f16FlatR0Direct   = 0ULL;
    uint64_t f16C128DynRows    = 0ULL;
    uint64_t f16Rot2hCalls     = 0ULL;
    uint64_t f16Rot2hFp1       = 0ULL;
    uint64_t f16Rot2hFp2       = 0ULL;
    uint64_t f16Rot2hSlow      = 0ULL;
    uint64_t f16Rot2hRescan    = 0ULL;
    uint64_t f16Rot2hHandoff   = 0ULL;
    uint64_t f16Rot2hFb        = 0ULL;
};
inline FpsV263Stats& FpsV263GetStats() { static FpsV263Stats s; return s; }
#define FPS_V263_INC(field) (++FpsKernelShared::FpsV263GetStats().field)
#define FPS_V263_ADD(field, v) (FpsKernelShared::FpsV263GetStats().field += (v))
#else
#define FPS_V263_INC(field) ((void)0)
#define FPS_V263_ADD(field, v) ((void)0)
#endif
#endif

// V263 Dynamic-Row Bare-Metal Helpers (100% 0-CFLT, RAW >= 16c, 0 lambdas!)
__aicore__ inline __attribute__((always_inline)) void FpsBmV263VsubMat128xNHalf(
    uint32_t dstOff, uint32_t xyz128AxisOff, uint32_t qBrcbAxisOff, uint8_t dRows)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vsub(
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(xyz128AxisOff)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(qBrcbAxisOff)),
        dRows, uint16_t(1U), uint16_t(1U), uint16_t(0U), uint8_t(8U), uint8_t(0U), uint8_t(1U));
#else
    const BinaryRepeatParams subP{1, 1, 0, 8, 0, 1};
    Sub<half, false>(
        LocalTensor<half>(TPosition::VECCALC, dstOff, static_cast<uint32_t>(dRows) * 128U),
        LocalTensor<half>(TPosition::VECCALC, xyz128AxisOff, 128U),
        LocalTensor<half>(TPosition::VECCALC, qBrcbAxisOff, 2048U), uint64_t(128U), dRows, subP);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmV263VbrcbNF32(
    uint32_t dstOff, uint32_t srcOff, uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vbrcb(
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(srcOff)),
        uint16_t(1U), uint16_t(8U), reps);
#else
    const BrcbRepeatParams brp{1, 8};
    LocalTensor<float> dst(TPosition::VECCALC, dstOff, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<float> src(TPosition::VECCALC, srcOff, static_cast<uint32_t>(reps) * 8U);
    Brcb(dst, src, reps, brp);
    SetMaskNorm();
    SetVectorMask<float, MaskMode::NORMAL>(64);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmV263VsubMatNx128F32(
    uint32_t dstOff, uint32_t xyz128AxisOff, uint32_t qBrcbAxisOff, uint8_t rows)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    auto* const d = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(dstOff));
    auto* const s = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(xyz128AxisOff));
    auto* const q = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(qBrcbAxisOff));
    vsub(d,       s,       q, rows, uint16_t(1U), uint16_t(1U), uint16_t(0U), uint8_t(16U), uint8_t(0U), uint8_t(1U));
    vsub(d + 64U, s + 64U, q, rows, uint16_t(1U), uint16_t(1U), uint16_t(0U), uint8_t(16U), uint8_t(0U), uint8_t(1U));
#else
    const BinaryRepeatParams bp{1, 1, 0, 16, 0, 1};
    Sub<float, false>(
        LocalTensor<float>(TPosition::VECCALC, dstOff, static_cast<uint32_t>(rows) * 128U),
        LocalTensor<float>(TPosition::VECCALC, xyz128AxisOff, 64U),
        LocalTensor<float>(TPosition::VECCALC, qBrcbAxisOff, 256U), MASK_PLACEHOLDER, rows, bp);
    Sub<float, false>(
        LocalTensor<float>(TPosition::VECCALC, dstOff + 256U, static_cast<uint32_t>(rows) * 128U),
        LocalTensor<float>(TPosition::VECCALC, xyz128AxisOff + 256U, 64U),
        LocalTensor<float>(TPosition::VECCALC, qBrcbAxisOff, 256U), MASK_PLACEHOLDER, rows, bp);
#endif
}


// ============================================================================
// V262A Pure Bare-Metal C220 Half Helpers (ZERO LocalTensor -> 0/0 Spills, BAR=2..4!)
// ============================================================================
__aicore__ inline __attribute__((always_inline)) void FpsBmV262VbrcbHalf(
    uint32_t dstOff, uint32_t srcOff, uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vbrcb(
        reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(srcOff)),
        uint16_t(1U), uint16_t(8U), reps);
#else
    const BrcbRepeatParams brp{1, 8};
    LocalTensor<half> dst(TPosition::VECCALC, dstOff, static_cast<uint32_t>(reps) * 128U);
    LocalTensor<half> src(TPosition::VECCALC, srcOff, static_cast<uint32_t>(reps) * 8U);
    Brcb(dst, src, reps, brp);
    SetMaskNorm();
    SetVectorMask<half, MaskMode::NORMAL>(128);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmV262VsubMat128x128Half(
    uint32_t dstOff, uint32_t xyz128AxisOff, uint32_t qBrcbAxisOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vsub(
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(xyz128AxisOff)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(qBrcbAxisOff)),
        uint8_t(128U), uint16_t(1U), uint16_t(1U), uint16_t(0U), uint8_t(8U), uint8_t(0U), uint8_t(1U));
#else
    const BinaryRepeatParams subP{1, 1, 0, 8, 0, 1};
    Sub<half, false>(
        LocalTensor<half>(TPosition::VECCALC, dstOff, 16384U),
        LocalTensor<half>(TPosition::VECCALC, xyz128AxisOff, 128U),
        LocalTensor<half>(TPosition::VECCALC, qBrcbAxisOff, 2048U), uint64_t(128U), 128U, subP);
#endif
}

// 64-lane 16-BG broadcast add-bias (fills 16 copies @ dst+0x000..0xF00 in 16c -> 0 BAR before vcmax(1)!)
__aicore__ inline __attribute__((always_inline)) void FpsBmV262VaddsBias16BgHalf64(
    uint32_t dstOff, uint32_t srcOff, int16_t bias)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    int16_t b = bias;
    vadds(
        reinterpret_cast<__ubuf__ int16_t*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ int16_t*>(static_cast<uintptr_t>(srcOff)),
        b, uint8_t(16U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(0U));
#else
    LocalTensor<uint16_t> dstU16(TPosition::VECCALC, dstOff, 2048U);
    LocalTensor<uint16_t> srcU16(TPosition::VECCALC, srcOff, 64U);
    for (uint32_t r = 0U; r < 16U; ++r) {
        const uint64_t c = AscendC::Hw().vecCycle++;
        AscendC::SimVecCheckReadBlock(srcOff, c, "VaddsBias16BgHalf64");
        for (uint32_t lane = 0U; lane < 64U; ++lane) {
            const int16_t sv = static_cast<int16_t>(srcU16.VecReadElem(lane));
            dstU16.VecWriteElem(r * 128U + lane, static_cast<uint16_t>(static_cast<int16_t>(sv + bias)));
        }
        AscendC::SimVecRecordWriteBlock(dstOff + (r << 8U), c, AscendC::Hw().vecPipeLatency);
    }
#endif
}

// 64-lane 0-BAR 0.00%-CFLT 3-MB/4-BG Vmin16NoBarHalf64 (`dBias` row stride = 128B -> BG = (win64>>1)&3!)
__aicore__ inline __attribute__((always_inline)) void FpsBmV262Vmin16NoBarHalf64(
    uint32_t dstOff, uint32_t src0BaseOff, uint32_t dBiasBaseOff, uint32_t win64)
{
    const uint32_t s0Off = src0BaseOff + ((((win64 >> 1U) ^ 1U) & 3U) << 8U);
    const uint32_t s1Off = dBiasBaseOff + (win64 << 7U);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vmin(
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(s0Off)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(s1Off)),
        uint8_t(16U), uint16_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(0U), uint8_t(0U));
#else
    const BinaryRepeatParams bp{1, 1, 1, 8, 0, 0};
    LocalTensor<half> dst(TPosition::VECCALC, dstOff, 2048U);
    LocalTensor<half> src0(TPosition::VECCALC, s0Off, 64U);
    LocalTensor<half> src1(TPosition::VECCALC, s1Off, 64U);
    Min<half, false>(dst, src0, src1, uint64_t(64U), 16U, bp);
#endif
}

// V261 0-BAR Half Copy-16-BG & Vmin16NoBarHalf (0.00% Global-4-BG CFLT, 0.00% RW CFLT, 16c RAW-exact, 0 BAR!)
__aicore__ inline __attribute__((always_inline)) void FpsBmV261Copy16BgHalf(
    uint32_t dstOff, uint32_t srcOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    int16_t z = 0;
    vadds(
        reinterpret_cast<__ubuf__ int16_t*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ int16_t*>(static_cast<uintptr_t>(srcOff)),
        z, uint8_t(16U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(0U));
#else
    LocalTensor<uint16_t> dstU16(TPosition::VECCALC, dstOff, 2048U);
    LocalTensor<uint16_t> srcU16(TPosition::VECCALC, srcOff, 128U);
    for (uint32_t r = 0U; r < 16U; ++r) {
        const uint64_t c = AscendC::Hw().vecCycle++;
        AscendC::SimVecCheckReadBlock(srcOff, c, "VaddsCopy16BgHalf");
        for (uint32_t lane = 0U; lane < 128U; ++lane) {
            dstU16.VecWriteElem(r * 128U + lane, srcU16.VecReadElem(lane));
        }
        AscendC::SimVecRecordWriteBlock(dstOff + (r << 8U), c, AscendC::Hw().vecPipeLatency);
    }
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmV261Vmin16NoBarHalf(
    uint32_t dstOff, uint32_t src0BaseOff, uint32_t dMatBaseOff, uint32_t localWin)
{
    const uint32_t s0Off = src0BaseOff + (((localWin ^ 1U) & 3U) << 8U);
    const uint32_t s1Off = dMatBaseOff + ((localWin & 127U) << 8U);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vmin(
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(s0Off)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(s1Off)),
        uint8_t(16U), uint16_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(0U), uint8_t(0U));
#else
    const BinaryRepeatParams bp{1, 1, 1, 8, 0, 0};
    LocalTensor<half> dst(TPosition::VECCALC, dstOff, 2048U);
    LocalTensor<half> src0(TPosition::VECCALC, s0Off, 128U);
    LocalTensor<half> src1(TPosition::VECCALC, s1Off, 128U);
    Min<half, false>(dst, src0, src1, MASK_PLACEHOLDER, 16U, bp);
#endif
}

// V260 FP32 Compact-128 Shared Bare-Metal C220 Helpers (0 lambdas, 0 CFLT, 0 B16 bounce!)
__aicore__ inline __attribute__((always_inline)) void FpsBmV260Vbrcb4F32(
    uint32_t dstOff, uint32_t srcOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vbrcb(
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(srcOff)),
        uint16_t(1U), uint16_t(8U), uint8_t(4U));
#else
    const BrcbRepeatParams brp{1, 8};
    LocalTensor<float> dst(TPosition::VECCALC, dstOff, 256U);
    LocalTensor<float> src(TPosition::VECCALC, srcOff, 32U);
    Brcb(dst, src, 4U, brp);
    SetMaskNorm();
    SetVectorMask<float, MaskMode::NORMAL>(64);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmV260VsubMat32x128F32(
    uint32_t dstOff, uint32_t xyz128AxisOff, uint32_t qBrcbAxis32Off)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    auto* const d = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(dstOff));
    auto* const s = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(xyz128AxisOff));
    auto* const q = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(qBrcbAxis32Off));
    vsub(d,       s,       q, uint8_t(32U), uint16_t(1U), uint16_t(1U), uint16_t(0U), uint8_t(16U), uint8_t(0U), uint8_t(1U));
    vsub(d + 64U, s + 64U, q, uint8_t(32U), uint16_t(1U), uint16_t(1U), uint16_t(0U), uint8_t(16U), uint8_t(0U), uint8_t(1U));
#else
    const BinaryRepeatParams bp{1, 1, 0, 16, 0, 1};
    Sub<float, false>(
        LocalTensor<float>(TPosition::VECCALC, dstOff, 4096U),
        LocalTensor<float>(TPosition::VECCALC, xyz128AxisOff, 64U),
        LocalTensor<float>(TPosition::VECCALC, qBrcbAxis32Off, 256U), MASK_PLACEHOLDER, 32U, bp);
    Sub<float, false>(
        LocalTensor<float>(TPosition::VECCALC, dstOff + 256U, 4032U),
        LocalTensor<float>(TPosition::VECCALC, xyz128AxisOff + 256U, 64U),
        LocalTensor<float>(TPosition::VECCALC, qBrcbAxis32Off, 256U), MASK_PLACEHOLDER, 32U, bp);
#endif
}

template <uint32_t SRC_N>
__aicore__ inline __attribute__((always_inline)) void FpsBmV260ReduceF32To128Off(
    uint32_t dstOff, uint32_t srcOff, uint32_t maskOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vreducev2(
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(srcOff)),
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskOff)),
        1, 1, 0, 8, 0);
#else
    const GatherMaskParams gm{1, 1, 8, 0};
    uint64_t rsvd = 0ULL;
    LocalTensor<uint32_t> mUb(TPosition::VECCALC, maskOff, (SRC_N + 31U) >> 5U);
    GatherMask(
        LocalTensor<uint32_t>(TPosition::VECCALC, dstOff, 128U),
        LocalTensor<uint32_t>(TPosition::VECCALC, srcOff, SRC_N),
        mUb, true, SRC_N, gm, rsvd);
#if defined(STRICT_SIM_KERNEL_OPERATOR_H)
    assert(rsvd <= 128ULL && "V260 ReduceF32To128Off overflow!");
#endif
#endif
}

__aicore__ inline __attribute__((always_inline)) bool FpsV260TieBad128(uint32_t maskOff)
{
    const uint64_t lo = FpsBmM1LoadUbU64(maskOff);
    const uint64_t hi = FpsBmM1LoadUbU64(maskOff + 8U);
    return ((lo | hi) == 0ULL) || ((lo != 0ULL) && (hi != 0ULL)) || (((lo & (lo - 1ULL)) | (hi & (hi - 1ULL))) != 0ULL);
}

// 8-Step 3-Color 0.00%-CFLT 128x128 FP32 Distance Matrix Builder (writes 64 KiB `dMat128` into MB1 `0x10000..0x1FFFF`!):
//   - Precondition: `XYZ0_OFF` (MB0, 1.5 KiB) holds compacted X,Y,Z (512 B each).
//   - Uses `DIFF_OFF` (MB0 BG0, 16 KiB), `SQ_OFF` (MB2 BG1, 16 KiB), `QBRCB_OFF` (MB2, 3 KiB), `XYZ2_OFF` (MB2, 1.5 KiB).
template <uint32_t XYZ0_OFF, uint32_t DIFF_OFF, uint32_t DMAT_OFF, uint32_t SQ_OFF, uint32_t QBRCB_OFF, uint32_t XYZ2_OFF>
__aicore__ inline __attribute__((always_inline)) void FpsV260BuildDmat128InMb1(uint32_t bestC = 128U)
{
    static_assert((XYZ0_OFF >> 16) == 0U && (DIFF_OFF >> 16) == 0U &&
                  (DMAT_OFF >> 16) == 1U &&
                  (SQ_OFF >> 16) == 2U && (QBRCB_OFF >> 16) == 2U && (XYZ2_OFF >> 16) == 2U,
                  "V260BuildDmat128 3-MB");
    static_assert((((DIFF_OFF >> 8U) & 3U) == 0U) && (((DMAT_OFF >> 8U) & 3U) == 0U) &&
                  (((SQ_OFF >> 8U) & 3U) == 1U), "V260BuildDmat128 0-CFLT BGs");
    FpsBmFnVcopyI32Off(XYZ2_OFF, XYZ0_OFF, 6U);
    const uint32_t nChunks = (bestC <= 96U) ? 3U : 4U;
    if (bestC < 128U) { FPS_V263_INC(c9f32DynChunk3); }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t c = 0U; c < nChunks; ++c) {
        const uint32_t qSrcDelta = c << 7U;
        const uint32_t dmChunk   = DMAT_OFF + (c << 14U);
        uint32_t rows = 32U;
        if (c == 3U && bestC < 128U) {
            const uint32_t rem = bestC - 96U;
            rows = (rem < 16U) ? 16U : rem; // 2-call VsubMatNx128 writes d+256 at t=rows -> 2*rows+1 >= rows+16 => rows>=15!
        }
        const uint8_t brcbReps = static_cast<uint8_t>((rows + 7U) >> 3U);
        const uint8_t r8 = static_cast<uint8_t>(rows);
        const uint8_t r2 = static_cast<uint8_t>(rows << 1U);
        FpsBmV263VbrcbNF32(QBRCB_OFF,          XYZ0_OFF + qSrcDelta,          brcbReps);
        FpsBmV263VbrcbNF32(QBRCB_OFF + 1024U,  XYZ0_OFF + 512U + qSrcDelta,   brcbReps);
        FpsBmV263VbrcbNF32(QBRCB_OFF + 2048U,  XYZ0_OFF + 1024U + qSrcDelta,  brcbReps);
        VecBarrier();
        FpsBmV263VsubMatNx128F32(DIFF_OFF, XYZ2_OFF,         QBRCB_OFF,         r8);
        FpsBmM1VmulF32(dmChunk, DIFF_OFF, DIFF_OFF, r2);
        FpsBmV263VsubMatNx128F32(DIFF_OFF, XYZ2_OFF + 512U,  QBRCB_OFF + 1024U, r8);
        FpsBmM1VmulF32(SQ_OFF, DIFF_OFF, DIFF_OFF, r2);
        FpsBmM1VaddF32(DIFF_OFF, dmChunk, SQ_OFF, r2);
        FpsBmV263VsubMatNx128F32(dmChunk,  XYZ0_OFF + 1024U, QBRCB_OFF + 2048U, r8);
        FpsBmM1VmulF32(SQ_OFF, dmChunk, dmChunk, r2);
        FpsBmM1VaddF32(dmChunk, DIFF_OFF, SQ_OFF, r2);
    }
}

// V256 Proper `__aicore__` Half-Dup Helper (0 C++ lambdas — 100% Bisheng ccec safe!):
__aicore__ inline __attribute__((always_inline)) void FpsBmDupHalfBitsOff(
    uint32_t dstOff, uint16_t bits16, uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(dstOff)),
               bits16, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(0U));
#else
    LocalTensor<half> dst(TPosition::VECCALC, dstOff, static_cast<uint32_t>(reps) * 128U);
    Duplicate<half, false>(dst, SharedBits16ToHalf(bits16), MASK_PLACEHOLDER, reps, 1, 8);
#endif
}

// V259 T1 Helper: Deferred Minimal AIV SOC Init (3-bit ctrl clear: AtomicNone[6:7] + MaskNorm[56], hidden in MTE2 shadow!)
__aicore__ inline __attribute__((always_inline)) void FpsDeferredMinimalSocInitAiv()
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    uint64_t ctrl = get_ctrl();
    ctrl &= ~(1ULL << 6U);
    ctrl &= ~(1ULL << 7U);
    ctrl &= ~(1ULL << 56U);
    set_ctrl(ctrl);
#else
    SetMaskNorm();
#endif
}

// V259 T1 Helper: Fast 32B-Aligned Output Flush (`npoint % 8 == 0`, 0 BL!) with Cold Fallback for Unaligned/Odd K!
__aicore__ inline __attribute__((always_inline)) void FpsFastOutFlushU32(
    __gm__ int32_t* outPtr, uint32_t ubOff, uint32_t npoint)
{
    SyncEvent0<HardEvent::S_MTE3>();
    if (__builtin_expect(((reinterpret_cast<uintptr_t>(outPtr) & 31U) == 0U) && ((npoint & 7U) == 0U), 1)) {
        FpsBmCopyUbToGm32B<int32_t>(outPtr, ubOff, npoint);
    } else {
        StoreIdxAutoAddr<0>(outPtr, ubOff, npoint);
    }
}

// V259 T2 Helper 1: 64-Lane Zero-Conflict Tail Zero-Pad (`raw[192..255]` = 128 B @ `rawOff+384U`, 0 MTE2 overlap!)
__aicore__ inline __attribute__((always_inline)) void FpsBmDupHalf64ZeroOff(uint32_t dstOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    uint16_t z16 = 0U;
    vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(dstOff)),
               z16, uint8_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(0U));
    set_vector_mask(~0ULL, ~0ULL);
#else
    SetMaskNorm();
    SetVectorMask<half, MaskMode::NORMAL>(64);
    LocalTensor<half> dst(TPosition::VECCALC, dstOff, 64U);
    Duplicate<half, false>(dst, SharedBits16ToHalf(0x0000U), MASK_PLACEHOLDER, 1U, 1, 8);
    SetVectorMask<half, MaskMode::NORMAL>(128);
#endif
}

// V259 T2 Helper 2: Bare-Metal C220 `vabs(__ubuf__ half*)` (clears sign bit 15, preserves NaN payload for vcmax!)
__aicore__ inline __attribute__((always_inline)) void FpsBmGenVabsHalfOff(
    uint32_t dstOff, uint32_t srcOff, uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vabs(
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(srcOff)),
        reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
#else
    LocalTensor<uint16_t> dstU16(TPosition::VECCALC, dstOff, static_cast<uint32_t>(reps) * 128U);
    LocalTensor<uint16_t> srcU16(TPosition::VECCALC, srcOff, static_cast<uint32_t>(reps) * 128U);
    for (uint32_t r = 0U; r < static_cast<uint32_t>(reps); ++r) {
        const uint64_t c = AscendC::Hw().vecCycle++;
        AscendC::SimVecCheckReadBlock(srcOff + r * 256U, c, "VabsHalf");
        for (uint32_t lane = 0U; lane < 128U; ++lane) {
            dstU16.VecWriteElem(r * 128U + lane, static_cast<uint16_t>(srcU16.VecReadElem(r * 128U + lane) & 0x7FFFU));
        }
        AscendC::SimVecRecordWriteBlock(dstOff + r * 256U, c, AscendC::Hw().vecPipeLatency);
    }
#endif
}

// V259 T2/T3 Helper 3: Inline Bare-Metal AoS Pattern Builder (replaces cold `-Os` BuildAoSPatternDynamic BL!)
template <uint32_t SPAN_N>
__aicore__ inline __attribute__((always_inline)) void FpsBmHalfBuildPatOff(uint32_t patOff)
{
    constexpr uint8_t patTriples =
        (SPAN_N <= 64U) ? uint8_t(1U) : static_cast<uint8_t>(((SPAN_N + 255U) >> 8U) + 1U);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    __ubuf__ uint32_t* const patPtr = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(patOff));
    uint32_t p0 = 0x49249249U;
    uint32_t p1 = 0x92492492U;
    uint32_t p2 = 0x24924924U;
    set_mask_norm();
    set_vector_mask(0ULL, 0x00249249ULL);
    vector_dup(patPtr, p0, patTriples, uint16_t(1U), uint16_t(1U), uint8_t(3U), uint8_t(0U));
    set_vector_mask(0ULL, 0x00492492ULL);
    vector_dup(patPtr, p1, patTriples, uint16_t(1U), uint16_t(1U), uint8_t(3U), uint8_t(0U));
    set_vector_mask(0ULL, 0x00924924ULL);
    vector_dup(patPtr, p2, patTriples, uint16_t(1U), uint16_t(1U), uint8_t(3U), uint8_t(0U));
    set_vector_mask(~0ULL, ~0ULL);
    pipe_barrier(PIPE_V);
#else
    constexpr uint32_t patU32Len = AlignUpU32(static_cast<uint32_t>(patTriples) * 24U, 64U);
    LocalTensor<int32_t> patI32(TPosition::VECCALC, patOff, patU32Len);
    SetMaskNorm();
    uint32_t p = 0x49249249U;
    uint64_t m = 0x00249249ULL;
    for (uint32_t k = 0U; k < 3U; ++k) {
        SetVectorMask<int32_t>(0ULL, m);
        Duplicate<int32_t, false>(patI32, static_cast<int32_t>(p), MASK_PLACEHOLDER, patTriples, 1, 3);
        p <<= 1U;
        m <<= 1U;
    }
    ResetMask();
    VecBarrier();
#endif
}

template <uint32_t SPAN_N>
__aicore__ inline __attribute__((always_inline)) void FpsBmHalfBuildPatOffV263(uint32_t patOff)
{
    constexpr uint8_t patTriples =
        (SPAN_N <= 64U) ? uint8_t(1U) : static_cast<uint8_t>(((SPAN_N + 255U) >> 8U) + 1U);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    __ubuf__ uint32_t* const patPtr = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(patOff));
    uint32_t p = 0x49249249U;
    uint64_t m = 0x00249249ULL;
    set_mask_norm();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t k = 0U; k < 3U; ++k) {
        set_vector_mask(0ULL, m);
        vector_dup(patPtr, p, patTriples, uint16_t(1U), uint16_t(1U), uint8_t(3U), uint8_t(0U));
        p <<= 1U;
        m <<= 1U;
    }
    set_vector_mask(~0ULL, ~0ULL);
    pipe_barrier(PIPE_V);
#else
    constexpr uint32_t patU32Len = AlignUpU32(static_cast<uint32_t>(patTriples) * 24U, 64U);
    LocalTensor<int32_t> patI32(TPosition::VECCALC, patOff, patU32Len);
    SetMaskNorm();
    uint32_t p = 0x49249249U;
    uint64_t m = 0x00249249ULL;
    for (uint32_t k = 0U; k < 3U; ++k) {
        SetVectorMask<int32_t>(0ULL, m);
        Duplicate<int32_t, false>(patI32, static_cast<int32_t>(p), MASK_PLACEHOLDER, patTriples, 1, 3);
        p <<= 1U;
        m <<= 1U;
    }
    ResetMask();
    VecBarrier();
#endif
}

// V259 T2/T3 Helper 4: Inline Bare-Metal 3-Plane Half AoS Deinterleave (replaces cold `-Os` DeinterleaveAoS3GeneralCore BL!)
template <uint32_t ELEMS_3N>
__aicore__ inline __attribute__((always_inline)) void FpsBmHalfDeint3Off(
    uint32_t dstXOff, uint32_t dstYOff, uint32_t dstZOff, uint32_t rawAoSOff, uint32_t patOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(ELEMS_3N));
    auto* const rawPtr = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(rawAoSOff));
    auto* const patPtr = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(patOff));
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(dstXOff)), rawPtr, patPtr,       1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(dstYOff)), rawPtr, patPtr + 32U, 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(dstZOff)), rawPtr, patPtr + 16U, 1, 1, 0, 8, 0);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
#else
    constexpr uint32_t spanN = ELEMS_3N / 3U;
    constexpr uint32_t patTriples = (spanN <= 64U) ? 1U : (((spanN + 255U) >> 8U) + 1U);
    constexpr uint32_t nPad = AlignUpU32(spanN, 128U);
    const GatherMaskParams gmAoS{1, 1, 8, 0};
    uint64_t rsvdCnt = 0ULL;
    LocalTensor<uint32_t> pat(TPosition::VECCALC, patOff, AlignUpU32(patTriples * 24U, 64U));
    LocalTensor<half> dstX(TPosition::VECCALC, dstXOff, nPad);
    LocalTensor<half> dstY(TPosition::VECCALC, dstYOff, nPad);
    LocalTensor<half> dstZ(TPosition::VECCALC, dstZOff, nPad);
    LocalTensor<half> raw(TPosition::VECCALC, rawAoSOff, AlignUpU32(ELEMS_3N, 128U));
    GatherMask(dstX, raw, pat,      true, ELEMS_3N, gmAoS, rsvdCnt);
    GatherMask(dstY, raw, pat[16U], true, ELEMS_3N, gmAoS, rsvdCnt);
    GatherMask(dstZ, raw, pat[8U],  true, ELEMS_3N, gmAoS, rsvdCnt);
    SetMaskNorm();
    ResetMask();
#endif
}

// V259 T2 Helper 5: Bare-Metal 64-Lane Half Matrix & Reduction Ops (ZERO LocalTensor in SmallHalfMatrix hot path!)
__aicore__ inline __attribute__((always_inline)) void FpsBmHalfVsubMat64Off(
    uint32_t dstOff, uint32_t coordOff, uint32_t qOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vsub(
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(coordOff)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(qOff)),
        uint8_t(64U), uint16_t(1U), uint16_t(1U), uint16_t(0U), uint8_t(4U), uint8_t(0U), uint8_t(1U));
#else
    const BinaryRepeatParams sp{1, 1, 0, 4, 0, 1};
    Sub(LocalTensor<half>(TPosition::VECCALC, dstOff, 4096U),
        LocalTensor<half>(TPosition::VECCALC, coordOff, 64U),
        LocalTensor<half>(TPosition::VECCALC, qOff, 1024U), uint64_t(64U), 64U, sp);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmHalfVmulMat64Off(
    uint32_t dstOff, uint32_t srcOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vmul(
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(srcOff)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(srcOff)),
        uint8_t(64U), uint16_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(4U), uint8_t(4U), uint8_t(4U));
#else
    const BinaryRepeatParams rp{1, 1, 1, 4, 4, 4};
    LocalTensor<half> s(TPosition::VECCALC, srcOff, 4096U);
    Mul(LocalTensor<half>(TPosition::VECCALC, dstOff, 4096U), s, s, uint64_t(64U), 64U, rp);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmHalfVaddMat64Off(
    uint32_t dstOff, uint32_t s0Off, uint32_t s1Off)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vadd(
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(s0Off)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(s1Off)),
        uint8_t(64U), uint16_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(4U), uint8_t(4U), uint8_t(4U));
#else
    const BinaryRepeatParams rp{1, 1, 1, 4, 4, 4};
    Add(LocalTensor<half>(TPosition::VECCALC, dstOff, 4096U),
        LocalTensor<half>(TPosition::VECCALC, s0Off, 4096U),
        LocalTensor<half>(TPosition::VECCALC, s1Off, 4096U), uint64_t(64U), 64U, rp);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmHalfVaddsBias64Off(
    uint32_t dstOff, uint32_t srcOff, int16_t bias, uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    int16_t b = bias;
    vadds(
        reinterpret_cast<__ubuf__ int16_t*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ int16_t*>(static_cast<uintptr_t>(srcOff)),
        b, reps, uint16_t(1U), uint16_t(1U), uint8_t(4U), uint8_t(4U));
#else
    const UnaryRepeatParams bp{1, 1, 4, 4};
    Adds(LocalTensor<int16_t>(TPosition::VECCALC, dstOff, static_cast<uint32_t>(reps) * 64U),
         LocalTensor<int16_t>(TPosition::VECCALC, srcOff, static_cast<uint32_t>(reps) * 64U),
         bias, uint64_t(64U), reps, bp);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmHalfVmin64Off(
    uint32_t dstOff, uint32_t s0Off, uint32_t s1Off)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vmin(
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(s0Off)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(s1Off)),
        uint8_t(1U), uint16_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(4U), uint8_t(4U), uint8_t(4U));
#else
    const BinaryRepeatParams rp{1, 1, 1, 4, 4, 4};
    Min(LocalTensor<half>(TPosition::VECCALC, dstOff, 64U),
        LocalTensor<half>(TPosition::VECCALC, s0Off, 64U),
        LocalTensor<half>(TPosition::VECCALC, s1Off, 64U), uint64_t(64U), 1U, rp);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmHalfVcmax64Off(
    uint32_t dstOff, uint32_t srcOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vcmax(
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(srcOff)),
        1, 1, 1, 4, Order_t::VALUE_INDEX);
#else
    WholeReduceMax(
        LocalTensor<half>(TPosition::VECCALC, dstOff, 16U),
        LocalTensor<half>(TPosition::VECCALC, srcOff, 64U),
        64, 1, 1, 1, 4, ReduceOrder::ORDER_VALUE_INDEX);
#endif
}

// V258 P0-3 FIX A: TBAA-Safe `volatile __ubuf__` uint16 -> half UB scratch (0 B16 stack bounce, 0 dead-store elim!)
__aicore__ inline __attribute__((always_inline)) half FpsBmV258BitsToHalfViaUb(uint32_t scratchOff, uint16_t bits)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    *reinterpret_cast<volatile __ubuf__ uint16_t*>(static_cast<uintptr_t>(scratchOff)) = bits;
    return *reinterpret_cast<const volatile __ubuf__ half*>(static_cast<uintptr_t>(scratchOff));
#else
    LocalTensor<uint16_t> u16(TPosition::VECCALC, scratchOff, 2U);
    u16.SetValue(0U, bits);
    LocalTensor<half> h16(TPosition::VECCALC, scratchOff, 2U);
    return h16.GetValue(0U);
#endif
}

// V258 P0-3 FIX B: Bare-Metal C220 `vcmpvs_ge(__ubuf__ half*)` (replaces Compares() -> eliminates 5x B16 stack spills!)
//   Contract: caller MUST have 128-lane MASK_NORM active (`FpsBmGenSetMask128Norm()`).
//   Each repeat compares 128 halfs (256 B) and writes 128 dense mask bits (16 B = 2x U64) to `dstMaskOff`.
__aicore__ inline __attribute__((always_inline)) void FpsBmFnVcmpvsGeHalfOff(
    uint32_t dstMaskOff, uint32_t srcOff, half threshold, uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    half th = threshold;
    vcmpvs_ge(
        reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(dstMaskOff)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(srcOff)),
        th, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
#else
    LocalTensor<half> srcH(TPosition::VECCALC, srcOff, static_cast<uint32_t>(reps) * 128U);
    LocalTensor<uint64_t> dstU64(TPosition::VECCALC, dstMaskOff, static_cast<uint32_t>(reps) * 2U);
#if defined(STRICT_SIM_KERNEL_OPERATOR_H)
    assert(!AscendC::Hw().isCounterMode && "VcmpvsGeHalf called in Counter Mode!");
#endif
    const float thF = AscendC::SimArithTrait<half>::ToMath(threshold);
    const bool thNan = AscendC::SimArithTrait<half>::IsNan(threshold);
    for (uint32_t r = 0U; r < static_cast<uint32_t>(reps); ++r) {
        const uint64_t c = AscendC::Hw().vecCycle++;
        AscendC::SimVecCheckReadBlock(srcOff + r * 256U, c, "VcmpvsGeHalf");
        uint64_t mLo = 0ULL;
        uint64_t mHi = 0ULL;
        for (uint32_t lane = 0U; lane < 128U; ++lane) {
            const half hv = srcH.VecReadElem(r * 128U + lane);
            const bool vNan = AscendC::SimArithTrait<half>::IsNan(hv);
            const float vf = AscendC::SimArithTrait<half>::ToMath(hv);
            if ((!vNan) && (!thNan) && (vf >= thF)) {
                if (lane < 64U) {
                    mLo |= (1ULL << lane);
                } else {
                    mHi |= (1ULL << (lane - 64U));
                }
            }
        }
        dstU64.VecWriteElem(r * 2U + 0U, mLo);
        dstU64.VecWriteElem(r * 2U + 1U, mHi);
        AscendC::SimVecRecordWriteBlock(dstMaskOff + ((r * 16U) & ~255U), c, AscendC::Hw().vecPipeLatency);
    }
#endif
}

// V258 Helper: Count + Compact `uint16_t/half` via C220 `vreducev2(uint16_t)` + `get_rsvd_cnt()`, restoring 128-lane NORMAL mask!
template <uint32_t SRC_N>
__aicore__ inline __attribute__((always_inline)) uint32_t FpsBmV257CountMaskViaVreduceHalf(
    uint32_t dstOff, uint32_t srcOff, uint32_t maskOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(SRC_N));
    vreducev2(
        reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(srcOff)),
        reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskOff)),
        1, 1, 0, 8, 0);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
    return static_cast<uint32_t>(get_rsvd_cnt());
#else
    const GatherMaskParams gm{1, 1, 8, 0};
    uint64_t rsvd = 0ULL;
    LocalTensor<uint32_t> mUb(TPosition::VECCALC, maskOff, (SRC_N + 31U) >> 5U);
    GatherMask(
        LocalTensor<uint16_t>(TPosition::VECCALC, dstOff, SRC_N),
        LocalTensor<uint16_t>(TPosition::VECCALC, srcOff, SRC_N),
        mUb, true, SRC_N, gm, rsvd);
    SetMaskNorm();
    ResetMask();
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
    return static_cast<uint32_t>(rsvd);
#endif
}

template <uint32_t SRC_N>
__aicore__ inline __attribute__((always_inline)) void FpsBmV257ReduceHalfTo128Off(
    uint32_t dstOff, uint32_t srcOff, uint32_t maskOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vreducev2(
        reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(srcOff)),
        reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskOff)),
        1, 1, 0, 8, 0);
#else
    const GatherMaskParams gm{1, 1, 8, 0};
    uint64_t rsvd = 0ULL;
    LocalTensor<uint32_t> mUb(TPosition::VECCALC, maskOff, (SRC_N + 31U) >> 5U);
    GatherMask(
        LocalTensor<uint16_t>(TPosition::VECCALC, dstOff, 128U),
        LocalTensor<uint16_t>(TPosition::VECCALC, srcOff, SRC_N),
        mUb, true, SRC_N, gm, rsvd);
#if defined(STRICT_SIM_KERNEL_OPERATOR_H)
    assert(rsvd <= 128ULL && "V258 ReduceHalfTo128Off overflow!");
#endif
#endif
}

template <uint32_t R_COMP = 96U>
__aicore__
#if defined(__clang__)
__attribute__((noinline, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, aligned(128)))
#else
__attribute__((noinline))
#endif
uint32_t FpsCase9N2048Compact128Leaf();

// V256-P2 Part 1: TRUE-LEAF 0-Spill 0-Barrier Surgical V254-W2 Hot Loop (`VEC_CYC ~ 102k`, `ST/LD <= 4/4`, `BAR <= 2`!)
template <int PRUNE_MODE = 0, uint32_t FIXED_K = 0U>
__aicore__
#if defined(__clang__)
__attribute__((noinline, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, aligned(128)))
#else
__attribute__((noinline))
#endif
uint32_t FpsCase9N2048W2HotLeaf(uint32_t npoint)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    // PERMANENT C220 LAW #2: Explicitly set MASK_NORM + 64 lanes at noinline vector leaf entry!
    FpsBmM1SetMask64Only();

    constexpr uint8_t  rep1      = 32U;
    constexpr uint8_t  repVax    = 32U;
    constexpr int32_t  VCG_REPS  = 52;
    constexpr int32_t  redReps   = 4;
    constexpr uint32_t kTieGuard = 32U;

    // Exact real-910B4-proven V254 W2 0.00%-CFLT 3-MB UB Map (+ free MB1 padMb1Off = 0x12200U):
    constexpr uint32_t outIdxOff     = 0x0C00U;
    constexpr uint32_t xShiftOff     = 0x2000U;
    constexpr uint32_t yShiftOff     = 0x4000U;
    constexpr uint32_t zShiftOff     = 0x6000U;
    constexpr uint32_t minDistOff    = 0x8000U;
    constexpr uint32_t scratchMinOff = 0xA000U;
    constexpr uint32_t sqZOff        = 0xB400U;
    constexpr uint32_t sqYOff        = 0xD400U;

    constexpr uint32_t dOff          = 0x10100U; // MB1 BG1 8 KiB (`0x10100..0x120FF`)
    constexpr uint32_t padMb1Off     = 0x12200U; // MB1 4 KiB (`0x12200..0x131FF`, 0-barrier Q2/Q3 DupZero(4/12)!)
    constexpr uint32_t blkMaxOff     = 0x14500U; // MB1 BG1 2 KiB
    constexpr uint32_t xPosOff       = 0x15000U;
    constexpr uint32_t yPosOff       = 0x17000U;
    constexpr uint32_t zPosOff       = 0x19000U;

    constexpr uint32_t norm2Off      = 0x20200U;
    constexpr uint32_t pairsOff      = 0x22600U;
    constexpr uint32_t rawAoSOff     = 0x23000U;

    static_assert(sqYOff + 8192U <= 0x10000U && scratchMinOff + 20U * 256U <= sqZOff, "P2 C9 MB0");
    static_assert(dOff + 8192U <= padMb1Off && padMb1Off + 4096U <= blkMaxOff && zPosOff + 8192U <= 0x20000U, "P2 C9 MB1");
    static_assert(norm2Off + 8192U <= pairsOff && pairsOff + 512U <= rawAoSOff && rawAoSOff + 24576U <= 194560U, "P2 C9 MB2");

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = 16ULL;
#endif

    float nq0x = 0.0f, nq0y = 0.0f, nq0z = 0.0f;
    FpsBmFnLoadNegPt3Off(rawAoSOff, 0U, nq0x, nq0y, nq0z);
    FpsBmFnVaddsOff(xPosOff, xShiftOff, nq0x, rep1);
    FpsBmFnVaddsOff(yPosOff, yShiftOff, nq0y, rep1);
    FpsBmFnVaddsOff(zPosOff, zShiftOff, nq0z, rep1);
    FpsBmFnVmulOff(norm2Off, xPosOff, xPosOff, rep1);
    FpsBmM1StoreUbU32(outIdxOff, 0U);
    FpsBmFnVmulOff(sqYOff,   yPosOff, yPosOff, rep1);
    FpsBmFnVmulOff(sqZOff,   zPosOff, zPosOff, rep1);
    FpsBmFnVaddOff(dOff,     norm2Off, sqYOff, rep1);
    FpsBmFnVmulsOff(xShiftOff, xPosOff, -2.0f, rep1);
    FpsBmFnVaddOff(norm2Off, dOff,     sqZOff, rep1);
    FpsBmFnVmulsOff(yShiftOff, yPosOff, -2.0f, rep1);
    FpsBmFnVaddsOff(minDistOff, norm2Off, 0.0f, rep1);
    FpsBmFnVmulsOff(zShiftOff, zPosOff, -2.0f, rep1);

    (void)PRUNE_MODE;
    const uint32_t effNpoint = (FIXED_K != 0U) ? FIXED_K : npoint;
    const uint32_t kHybEnd = (FIXED_K == 128U) ? 36U : ((effNpoint > 44U) ? 36U : (effNpoint - 1U));
    uint32_t eMin = 0U;

    // ===== V263 PHASE 1: FIXED_K=128 + 1-GPR eMin (kills LD X7 x26!) + pairsOff hoisted into 3xVaxpy shadow! =====
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = 1U; r <= kHybEnd; ++r) {
        FpsBmFnVcgmaxOff(blkMaxOff, minDistOff, VCG_REPS);
        FpsBmFnVcmaxOff(pairsOff, blkMaxOff, redReps);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));

        uint32_t bestBits = 0U, winBlk8 = 0U;
        ReadReduceSpr<float>(bestBits, winBlk8);
        const uint32_t winIdx = FpsBmFnResolveBlk8SffOff(minDistOff, winBlk8 & 255U, bestBits);
        const bool isLast = (FIXED_K == 128U) ? false : (r == (effNpoint - 1U));
        if (__builtin_expect(!isLast, 1)) {
            const uint32_t ptB = winIdx << 2U;
            const float nq = FpsBmLoadUbF32(norm2Off + ptB);
            const float qx = FpsBmLoadUbF32(xPosOff  + ptB);
            const float qy = FpsBmLoadUbF32(yPosOff  + ptB);
            const float qz = FpsBmLoadUbF32(zPosOff  + ptB);
            FpsBmFnVaddsOff(dOff, norm2Off, nq, rep1);
            FpsBmFnVaxpyOff(dOff, xShiftOff, qx, repVax);
            FpsBmFnVaxpyOff(dOff, yShiftOff, qy, repVax);
            FpsBmFnVaxpyOff(dOff, zShiftOff, qz, repVax);
        }
        const uint32_t eCur = bestBits >> 23U;
        if (__builtin_expect(eMin == 0U, 0)) {
            if (__builtin_expect((eCur - 21U) > 208U, 0)) {
                if (!isLast) { VecBarrier(); }
                return 1U;
            }
            if (__builtin_expect(!isLast, 1)) {
                FpsBmFnVminOff(minDistOff, minDistOff, dOff, rep1);
            }
            eMin = eCur - 7U;
        } else {
            if (__builtin_expect((eCur < eMin) || (eCur > 254U), 0)) {
                if (!isLast) { VecBarrier(); }
                return 1U;
            }
            if (__builtin_expect(((r == 8U) || (r == 20U)) && (eCur <= (eMin + 2U)), 0)) {
                if (!isLast) { VecBarrier(); }
                return 2U;
            }
            // Read pairsOff[0..3] (MB2) DURING 112c 3xVaxpy shadow BEFORE Vmin(32)!
            uint32_t secondV = 0U;
            const uint32_t winQ = (winBlk8 & 255U) >> 6U;
            for (uint32_t q = 0U; q < 4U; ++q) {
                if (q != winQ) {
                    const uint32_t qv = static_cast<uint32_t>(FpsBmM1LoadUbU64(pairsOff + (q << 3U)));
                    if (qv > secondV) { secondV = qv; }
                }
            }
            if (__builtin_expect((bestBits - secondV) <= kTieGuard, 0)) {
                if (!isLast) { VecBarrier(); }
                return 1U;
            }
            if (__builtin_expect(!isLast, 1)) {
                FpsBmFnVminOff(minDistOff, minDistOff, dOff, rep1);
            }
        }
        FpsBmM1StoreUbU32(outIdxOff + (r << 2U), winIdx);
        FPS_V262_INC(c9f32P1Hoist);
        if constexpr (FIXED_K == 0U) {
            if (__builtin_expect(isLast, 0)) {
                return 0U;
            }
        }
    }

    // ===== PHASE 2 (r = kHybEnd+1 .. R_COMP): V260 V_S(1) Early-Wakeup + FP1 Preload 4Q Lazy Heap! =====
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    AscendC::PreLoadImpl(reinterpret_cast<void*>(&FpsCase9N2048Compact128Leaf<96U>), static_cast<int64_t>(2));
#endif
    constexpr uint32_t qShift  = 9U;
    constexpr int32_t  qBlocks = 8;
    const int32_t eMinBits = static_cast<int32_t>(eMin << 23U);
    uint64_t s0 = 0ULL, s1 = 0ULL, s2 = 0ULL;
    FpsBmFnVcmaxOff(pairsOff, minDistOff, qBlocks);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t q = 0U; q < 3U; ++q) {
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t qb = 0U, qi = 0U;
        ReadReduceSpr<float>(qb, qi);
        if (__builtin_expect((qb & 0x7FFFFFFFU) >= 0x7F800000U, 0)) {
            return 1U;
        }
        if (q == 2U) {
            SetFlag<HardEvent::V_S>(static_cast<event_t>(1));
        }
        FpsBmFnVcmaxOff(pairsOff, minDistOff + ((q + 1U) << 11U), qBlocks);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        const uint32_t preX = static_cast<uint32_t>(static_cast<uint16_t>(~(q << qShift)));
        const uint64_t rq = (static_cast<int32_t>(qb) >= eMinBits)
            ? ((static_cast<uint64_t>(qb) << 32U) | static_cast<uint64_t>((preX ^ (qi & 511U)) << 16U))
            : 0ULL;
        if (rq > s0) { s2 = s1; s1 = s0; s0 = rq; }
        else if (rq > s1) { s2 = s1; s1 = rq; }
        else { s2 = rq; }
    }
    uint32_t curPreXor16 = static_cast<uint32_t>(static_cast<uint16_t>(~(3U << qShift)));
    const uint32_t targetStopR = (FIXED_K == 128U) ? 96U : ((effNpoint == 128U) ? 96U : (effNpoint - 1U));
    const uint32_t stopByte = outIdxOff + (targetStopR << 2U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t outByte = outIdxOff + ((kHybEnd + 1U) << 2U); outByte <= stopByte; outByte += 4U) {
        // V_S(1) Early Wakeup: runs WHILE vcmax(8) executes on MB0 -> hides Pt4 loads + s0IsClean check!
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(1));
        uint32_t winIdx = (~static_cast<uint32_t>(s0 >> 16U)) & 2047U;
        const uint32_t s0PtB = winIdx << 2U;
        float qx = FpsBmLoadUbF32(xPosOff  + s0PtB);
        float qy = FpsBmLoadUbF32(yPosOff  + s0PtB);
        float qz = FpsBmLoadUbF32(zPosOff  + s0PtB);
        float nq = FpsBmLoadUbF32(norm2Off + s0PtB);
        const uint32_t s0Top = static_cast<uint32_t>(s0 >> 32U);
        const uint32_t curS0Bits = FpsRawLoadUbU32(minDistOff + s0PtB);
        const bool s0IsClean = (curS0Bits == s0Top) && (s0Top != 0U);
        const uint32_t s1Top = static_cast<uint32_t>(s1 >> 32U);
        const bool notLast = (outByte != stopByte);
        const uint32_t fp1Thresh = (s0IsClean && ((s0Top - s1Top) > kTieGuard) && notLast)
            ? (s0Top - kTieGuard) : 0U;

        // Wait for vcmax(8) (V_S #0) — BOTH flags consumed before ANY return!
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t hBits = 0U, hIdx = 0U;
        ReadReduceSpr<float>(hBits, hIdx);

        uint64_t n0 = s1, n1 = s2, n2 = 0ULL;
        if (__builtin_expect(hBits < fp1Thresh, 1)) {
            // FP1: fire vadds(32) on Cycle 1 with preloaded (nq,qx,qy,qz)!
            FpsBmFnVaddsOff(dOff, norm2Off, nq, rep1);
            FPS_V260_INC(c9Vs1Fp1);
            n2 = (static_cast<int32_t>(hBits) >= eMinBits)
                ? ((static_cast<uint64_t>(hBits) << 32U) | static_cast<uint64_t>((curPreXor16 ^ (hIdx & 511U)) << 16U))
                : 0ULL;
        } else {
            if (__builtin_expect((hBits & 0x7FFFFFFFU) >= 0x7F800000U, 0)) {
                return 1U;
            }
            const int32_t hBitsS = static_cast<int32_t>(hBits);
            const uint32_t hXor16 = curPreXor16 ^ (hIdx & 511U);
            if (__builtin_expect((hBits > s0Top) && ((hBits - s0Top) > kTieGuard) &&
                                 (hBitsS >= eMinBits) && notLast, 1)) {
                FPS_V260_INC(c9Vs1Fp2);
                winIdx = (~hXor16) & 2047U;
                n2 = s0;
            } else {
                FPS_V260_INC(c9Vs1Slow);
                const uint64_t s0Checked = s0 | static_cast<uint64_t>(s0IsClean);
                uint64_t kCur = (hBitsS >= eMinBits)
                    ? ((static_cast<uint64_t>(hBits) << 32U) | static_cast<uint64_t>((hXor16 << 16U) | 1U))
                    : 0ULL;
                uint64_t bestKey = (kCur > s0Checked) ? kCur : s0Checked;
                n2 = (kCur > s0Checked) ? s0Checked : kCur;
                bool knownDirty = (bestKey == s0Checked) && (s0Checked != 0ULL) && ((s0Checked & 1ULL) == 0ULL);
                while ((bestKey > 0ULL) && ((bestKey & 1ULL) == 0ULL)) {
                    const uint32_t candIdx = (~static_cast<uint32_t>(bestKey >> 16U)) & 2047U;
                    if (!knownDirty) {
                        const uint32_t candTop = static_cast<uint32_t>(bestKey >> 32U);
                        if (FpsRawLoadUbU32(minDistOff + (candIdx << 2U)) == candTop) {
                            bestKey |= 1ULL;
                            break;
                        }
                    }
                    knownDirty = false;
                    const uint32_t gDirty = (candIdx >> qShift) & 3U;
                    FpsBmFnVcmaxOff(pairsOff, minDistOff + (gDirty << 11U), qBlocks);
                    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
                    const uint32_t dirtyPreX = static_cast<uint32_t>(static_cast<uint16_t>(~(gDirty << qShift)));
                    uint64_t m0k = n0;
                    if (n2 > n0) { m0k = n2; }
                    else if (n2 > n1) { n0 = n2; }
                    else { n0 = n1; n1 = n2; }
                    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
                    uint32_t dBits = 0U, dIdx = 0U;
                    ReadReduceSpr<float>(dBits, dIdx);
                    if (__builtin_expect((dBits & 0x7FFFFFFFU) >= 0x7F800000U, 0)) {
                        return 1U;
                    }
                    kCur = (static_cast<int32_t>(dBits) >= eMinBits)
                        ? ((static_cast<uint64_t>(dBits) << 32U) | static_cast<uint64_t>(((dirtyPreX ^ (dIdx & 511U)) << 16U) | 1U))
                        : 0ULL;
                    bestKey = (kCur > m0k) ? kCur : m0k;
                    n2      = (kCur > m0k) ? m0k : kCur;
                }
                if (__builtin_expect(bestKey == 0ULL, 0)) {
                    return 1U;
                }
                const uint32_t topBits = static_cast<uint32_t>(bestKey >> 32U);
                const uint64_t runK = (n2 > n0) ? n2 : n0;
                const uint32_t runBits = static_cast<uint32_t>(runK >> 32U);
                if (__builtin_expect((topBits - runBits) <= kTieGuard, 0)) {
                    return 1U;
                }
                if (!notLast) {
                    if (__builtin_expect((FIXED_K == 128U) || (effNpoint == 128U), 1)) {
                        const uint64_t handoff = (static_cast<uint64_t>(static_cast<uint32_t>(eMinBits)) << 32U) |
                                                 static_cast<uint64_t>(topBits);
                        FpsBmM1StoreUbU64(0x1B400U, handoff);
                        return 3U;
                    }
                    const uint32_t lastWin = (~static_cast<uint32_t>(bestKey >> 16U)) & 2047U;
                    FpsBmM1StoreUbU32(outByte, lastWin);
                    return 0U;
                }
                winIdx = (~static_cast<uint32_t>(bestKey >> 16U)) & 2047U;
                n0 &= ~1ULL; n1 &= ~1ULL; n2 &= ~1ULL;
            }
            const uint32_t ptB = winIdx << 2U;
            nq = FpsBmLoadUbF32(norm2Off + ptB);
            qx = FpsBmLoadUbF32(xPosOff  + ptB);
            qy = FpsBmLoadUbF32(yPosOff  + ptB);
            qz = FpsBmLoadUbF32(zPosOff  + ptB);
            FpsBmFnVaddsOff(dOff, norm2Off, nq, rep1);
        }

        FpsBmFnVaxpyOff(dOff, xShiftOff, qx, repVax);
        FpsBmFnVaxpyOff(dOff, yShiftOff, qy, repVax);
        FpsBmFnVaxpyOff(dOff, zShiftOff, qz, repVax);
        const uint32_t winQ = (winIdx >> qShift) & 3U;
        if (__builtin_expect(winQ == 3U, 0)) {
            // V263 12+8+12 split Vmin: kills winQ==3 DupZero(8U), ALL dOff & minDist RAW >= 16c!
            FpsBmFnVminOff(minDistOff,          minDistOff,          dOff,          12U);
            FpsBmFnVminOff(minDistOff + 0x1800U, minDistOff + 0x1800U, dOff + 0x1800U, 8U);
            FpsBmFnVminOff(minDistOff + 0x0C00U, minDistOff + 0x0C00U, dOff + 0x0C00U, 12U);
            FPS_V263_INC(c9f32SplitVmin);
        } else {
            FpsBmFnVminOff(minDistOff, minDistOff, dOff, rep1);
            if (winQ == 2U) { FPS_V262_INC(c9f32WinQ2Skip); }
        }
        SetFlag<HardEvent::V_S>(static_cast<event_t>(1));
        FpsBmFnVcmaxOff(pairsOff, minDistOff + (winQ << 11U), qBlocks);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        // V263: FP1 n2 already built directly inside Vadds(32) shadow!
        FpsBmM1StoreUbU32(outByte, winIdx);
        curPreXor16 = static_cast<uint32_t>(static_cast<uint16_t>(~(winQ << qShift)));
        uint64_t m0 = n0, m1 = n1, m2 = n2;
        if (n2 > n0) { m0 = n2; m1 = n0; m2 = n1; }
        else if (n2 > n1) { m1 = n2; m2 = n1; }
        s0 = m0; s1 = m1; s2 = m2;
    }
    return 0U;
}

// FP32 N=2048 K=128 Part 2: zero-conflict 3-MB/4-BG Compact-128 dMat128 leaf (`R_COMP=96 -> 32 rounds`)
//   - Preserves `outIdx, xShift, yShift, zShift, minDist, norm2`; `xPos/yPos/zPos` recovered bit-exact via `vmuls(-0.5f)` on fallback!
//   - Returns: `0U` (done), or `r_safe` (`R_COMP..127` -> cold tail replay)
template <uint32_t R_COMP>
__aicore__
#if defined(__clang__)
__attribute__((noinline, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, aligned(128)))
#else
__attribute__((noinline))
#endif
uint32_t FpsCase9N2048Compact128Leaf()
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    // PERMANENT C220 LAW #2: Explicit MASK_NORM + 64 lanes at noinline vector leaf entry!
    FpsBmM1SetMask64Only();

    constexpr uint32_t FIXED_N         = 2048U;
    constexpr uint32_t kTieGuard       = 32U;
    constexpr uint32_t kTargetLo       = 118U;
    constexpr uint32_t kSpanLo         = 0x00520000U;
    constexpr uint32_t kSpanHi         = 0x001E0000U;

    // 100%-Recoverable 3-MB + ODD-BG 0.00%-CFLT UB Map:
    constexpr uint32_t scratchStep4Off = 0x00000U; // MB0 (64 B: Step-4 tieTh scratch)
    constexpr uint32_t savedMaskOff    = 0x00100U; // MB0 (256 B = 2048 bits)
    constexpr uint32_t origIdx128Off   = 0x00200U; // MB0 (512 B = 128 x u32: 0x00200..0x003FF)
    constexpr uint32_t minDist128AOff  = 0x00500U; // MB0 BG1..2 ODD parity (0x00500..0x006FF)!
    constexpr uint32_t redOutAOff      = 0x00700U; // MB0 BG3 (+0x200U)
    constexpr uint32_t tieMaskAOff     = 0x00800U; // MB0 BG0 (+0x300U: 0x00800..0x008FF)
    constexpr uint32_t outIdxOff       = 0x00C00U; // MB0 (1 KiB — PRESERVED!)
    constexpr uint32_t minDistInOff    = 0x08000U; // MB0 (8 KiB — PRESERVED!)
    constexpr uint32_t diffBufOff      = 0x0A000U; // MB0 BG0 (16 KiB: 0x0A000..0x0DFFF)
    constexpr uint32_t xyz0Off         = 0x0E000U; // MB0 (1.5 KiB: 0x0E000..0x0E5FF <= 0x10000!)

    constexpr uint32_t dMat128Off      = 0x10000U; // MB1 BG0 (64 KiB: ENTIRE MB1 0x10000..0x1FFFF!)
    constexpr uint32_t xPosInOff       = 0x15000U; // MB1 (Step-2 input ONLY; recovered via vmuls(-0.5f) on fallback!)
    constexpr uint32_t maskAOff        = 0x1B000U; // MB1 (Step-1 ONLY, 256 B)
    constexpr uint32_t maskBOff        = 0x1B100U; // MB1 (Step-1 ONLY, A^B == 0x100U)
    constexpr uint32_t handoffOff      = 0x1B400U; // MB1 (+0: topBits, +4: eMinBits from W2HotLeaf!)

    constexpr uint32_t norm2InOff      = 0x20200U; // MB2 (8 KiB — PRESERVED!)
    constexpr uint32_t sqTmpOff        = 0x23100U; // MB2 BG1 (16 KiB: 0x23100..0x270FF)
    constexpr uint32_t tmpMinAOff      = 0x24000U; // MB2 (8 KiB, Step-1 ONLY!)
    constexpr uint32_t tmpMinBOff      = 0x26000U; // MB2 (8 KiB, Step-1 ONLY, A^B == 0x2000U!)
    constexpr uint32_t qBrcbOff        = 0x28000U; // MB2 (3 KiB: 0x28000..0x28BFF, Step-3 ONLY!)
    constexpr uint32_t xyz2Off         = 0x29000U; // MB2 (1.5 KiB: 0x29000..0x295FF, Step-3 ONLY!)
    constexpr uint32_t minDist128BOff  = 0x2E500U; // MB2 BG1..2 ODD parity (Step-4 ONLY, A^B == 0x2E000U!)
    constexpr uint32_t tieMaskBOff     = 0x2E800U; // MB2 BG0 (+0x300U -> 0x2E8FF <= 0x2F800!)

    static_assert(scratchStep4Off + 64U <= savedMaskOff && savedMaskOff + 256U <= origIdx128Off &&
                  origIdx128Off + 512U <= minDist128AOff && tieMaskAOff + 512U <= outIdxOff &&
                  minDistInOff + 8192U <= diffBufOff && diffBufOff + 16384U <= xyz0Off &&
                  xyz0Off + 1536U <= 0x10000U, "V260 C9 MB0");
    static_assert(norm2InOff + 8192U <= sqTmpOff && sqTmpOff + 16384U <= qBrcbOff &&
                  tmpMinAOff >= sqTmpOff && tmpMinBOff + 8192U <= qBrcbOff &&
                  qBrcbOff + 3072U <= xyz2Off && xyz2Off + 1536U <= minDist128BOff &&
                  (minDist128AOff ^ minDist128BOff) == 0x2E000U &&
                  (tieMaskAOff ^ tieMaskBOff) == 0x2E000U && tieMaskBOff + 512U <= 194560U, "V260 C9 MB2");
    static_assert((maskAOff ^ maskBOff) == 0x100U && (tmpMinAOff ^ tmpMinBOff) == 0x2000U, "V260 C9 pingpong");
    static_assert((((minDist128AOff >> 8U) & 3U) == 1U) && (((minDist128BOff >> 8U) & 3U) == 1U) &&
                  (redOutAOff == minDist128AOff + 0x200U) && (tieMaskAOff == minDist128AOff + 0x300U), "V260 C9 ODD-BG");

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = 16ULL;
#endif

    FPS_V260_INC(c9Cmp128Calls);
    const uint64_t handoff  = FpsBmM1LoadUbU64(handoffOff);
    const uint32_t topBits  = static_cast<uint32_t>(handoff);
    const uint32_t eMinBits = static_cast<uint32_t>(handoff >> 32U);
    if (__builtin_expect((topBits - 0x01200001U) >= (0x7F800000U - 0x01200001U), 0)) {
        SetFlag<HardEvent::S_V>(static_cast<event_t>(0));
        WaitFlag<HardEvent::S_V>(static_cast<event_t>(0));
        FPS_V260_INC(c9Cmp128Res);
        FPS_V259_INC(c9Cmp64Res); FPS_V258_INC(c9Cmp64Res);
        return R_COMP;
    }

    FpsBmFnDupZeroOff(origIdx128Off, 2U);
    FpsBmFnDupZeroOff(xyz0Off, 6U);

    // Step 1: Adaptive 6-Step Binary Search (`kTargetLo = 118`)
    uint32_t lo = (topBits > (0x01200001U + kSpanLo)) ? (topBits - kSpanLo) : 0x01200001U;
    uint32_t hi = (topBits > (0x01200001U + kSpanHi)) ? (topBits - kSpanHi) : topBits;
    if (hi <= lo) { hi = topBits; }
    uint32_t bestT = 0U;
    uint32_t bestC = 0U;
    uint32_t curMaskOff = maskAOff;
    uint32_t curMinDst  = tmpMinAOff;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t step = 0U; step < 6U; ++step) {
        const uint32_t mid = lo + ((hi - lo) >> 1U);
        FpsBmV245StoreScratchU32(scratchStep4Off, mid);
        FpsBmFnDupZeroOff(curMinDst, 2U);
        const float thF = FpsBmV245LoadScratchF32(scratchStep4Off);
        FpsBmFnVcmpvsGeOff(curMaskOff, minDistInOff, thF, 32U);
        VecBarrier();
        const uint32_t nAct = FpsBmV245CountMaskViaVreduce<FIXED_N>(curMinDst, minDistInOff, curMaskOff);
        if ((step == 0U) && (nAct < kTargetLo)) {
            constexpr uint32_t wideSpan = kSpanLo * 3U;
            lo = (topBits > (0x01200001U + wideSpan)) ? (topBits - wideSpan) : 0x01200001U;
        }
        if (nAct > 128U) {
            lo = mid + 1U;
        } else {
            if ((nAct >= bestC) && (nAct > 0U)) {
                bestC = nAct;
                bestT = mid;
                curMaskOff ^= 0x100U;
                curMinDst  ^= 0x2000U;
            }
            hi = (mid > 0x01200001U) ? (mid - 1U) : 0x01200001U;
            if (nAct >= kTargetLo) {
                break;
            }
        }
    }
    if (__builtin_expect((bestT == 0U) || (bestC < (128U - R_COMP)), 0)) {
        FpsBmM1StoreUbU32(handoffOff + 4U, eMinBits);
        SetFlag<HardEvent::S_V>(static_cast<event_t>(0));
        WaitFlag<HardEvent::S_V>(static_cast<event_t>(0));
        FPS_V260_INC(c9Cmp128Res);
        FPS_V259_INC(c9Cmp64Res); FPS_V258_INC(c9Cmp64Res);
        return R_COMP;
    }
    const uint32_t bestMaskOff = curMaskOff ^ 0x100U;
    const uint32_t bestMinDst  = curMinDst  ^ 0x2000U;

    // Step 2: Drain prior W2HotLeaf scalar store to handoffOff (S->V) + copy bestMask->savedMask & signal V_S(1) BEFORE 3x vreducev2!
    SetFlag<HardEvent::S_V>(static_cast<event_t>(0));
    WaitFlag<HardEvent::S_V>(static_cast<event_t>(0));
    FpsBmFnVcopyI32Off(savedMaskOff, bestMaskOff, 1U);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(1));
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(FIXED_N));
#endif
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t k = 0U; k < 3U; ++k) {
        FpsBmV260ReduceF32To128Off<FIXED_N>(xyz0Off + (k << 9U), xPosInOff + (k << 13U), bestMaskOff);
    }
    DeinterleaveAoS3RawEndBmFp32();
    FpsBmFnVcopyI32Off(minDist128AOff, bestMinDst, 2U);
    VecBarrier();

    // Step 3: 8-Step 3-Color 0.00%-CFLT 128x128 FP32 dMat in MB1 + Queue First Vcmax(2) + Sync savedMask(V_S #1) + Hide 32-word Mask Decode!
    FpsV260BuildDmat128InMb1<xyz0Off, diffBufOff, dMat128Off, sqTmpOff, qBrcbOff, xyz2Off>(bestC);
    FpsBmFnVcmaxOff(redOutAOff, minDist128AOff, 2);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_S>(static_cast<event_t>(1));
    FpsBmV245DecodeMaskToOrig64<32U>(origIdx128Off, savedMaskOff);

    // Step 4: 4-Slot Cycle-3 Early-Fire Exact Guard Loop (`R_COMP..127` -> 32 rounds!)
    const uint32_t tMinPlus   = bestT + kTieGuard;
    const uint32_t tGuardBits = (tMinPlus > eMinBits) ? tMinPlus : eMinBits;
    const uint32_t tGuardSpan = 0x7F800000U - tGuardBits;
    constexpr uint32_t startOutByte = outIdxOff + (R_COMP << 2U);
    constexpr uint32_t lastOutByte  = outIdxOff + (127U << 2U);
    uint32_t curSrc = minDist128AOff;

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t outByte = startOutByte; outByte <= lastOutByte; outByte += 4U) {
        const uint32_t curDst = curSrc ^ 0x2E000U;
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t maxBits = 0U, winIdx = 0U;
        ReadReduceSpr<float>(maxBits, winIdx);
        winIdx &= 127U;
        FpsBmV245StoreScratchU32(scratchStep4Off, maxBits - kTieGuard);
        const uint32_t wrSlot = (outByte & 8U) << 5U;
        const float tieTh = FpsBmV245LoadScratchF32(scratchStep4Off);
        const bool hasNext = (outByte != lastOutByte);
        if (__builtin_expect(hasNext, 1)) {
            FpsBmFnVminOff(curDst, curSrc, dMat128Off + (winIdx << 9U), 2U);
            // V261 0-BAR: VcmpvsGe(2c, reads curSrc, writes disjoint 256B slot) + DupZero(14c, dead opposite MB) = 16c!
            FpsBmFnVcmpvsGeOff(curDst + 0x300U + wrSlot, curSrc, tieTh, 2U);
            FpsBmFnDupZeroOff((curDst == minDist128BOff) ? diffBufOff : sqTmpOff, 12U);
            FpsBmFnVcmaxOff(curSrc + 0x200U, curDst, 2);
            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        } else {
            FpsBmFnVcmpvsGeOff(curDst + 0x300U + wrSlot, curSrc, tieTh, 2U);
        }
        bool prevTieBad = false;
        if (__builtin_expect(outByte >= (startOutByte + 8U), 1)) {
            prevTieBad = FpsV260TieBad128(curDst + 0x300U + (wrSlot ^ 0x100U));
        }
        const bool dropBad = ((maxBits - tGuardBits) >= tGuardSpan);
        if (__builtin_expect(prevTieBad || dropBad, 0)) {
            if (hasNext) {
                WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
            }
            VecBarrier();
            FpsBmM1StoreUbU32(handoffOff + 4U, eMinBits);
            SetFlag<HardEvent::S_V>(static_cast<event_t>(0));
            WaitFlag<HardEvent::S_V>(static_cast<event_t>(0));
            const uint32_t curR = (outByte - outIdxOff) >> 2U;
            const uint32_t rSafe = (curR >= (R_COMP + 2U)) ? (curR - 2U) : R_COMP;
            FPS_V260_INC(c9Cmp128Res);
            FPS_V259_INC(c9Cmp64Res); FPS_V258_INC(c9Cmp64Res);
            return rSafe;
        }
        const uint32_t origIdx = FpsRawLoadUbU32(origIdx128Off + (winIdx << 2U));
        FpsBmM1StoreUbU32(outByte, origIdx);
        curSrc = curDst;
    }
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
    if (__builtin_expect(FpsV260TieBad128(curSrc + 0x400U) || FpsV260TieBad128((curSrc ^ 0x2E000U) + 0x400U), 0)) {
        FpsBmM1StoreUbU32(handoffOff + 4U, eMinBits);
        SetFlag<HardEvent::S_V>(static_cast<event_t>(0));
        WaitFlag<HardEvent::S_V>(static_cast<event_t>(0));
        FPS_V260_INC(c9Cmp128Res);
        FPS_V259_INC(c9Cmp64Res); FPS_V258_INC(c9Cmp64Res);
        return 126U;
    }
    FPS_V261_INC(c9f32NoBarC128);
    FPS_V260_INC(c9Cmp128Done);
    FPS_V259_INC(c9Cmp64Hits); FPS_V258_INC(c9Cmp64Hits);
    return 0U;
}

// FP32 N=2048 K=128 Part 3: IEEE-754 bit-exact `vmuls(-0.5f)` xPos recovery + incremental replay
template <uint32_t R_COMP = 96U>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold))
#elif defined(__GNUC__)
__attribute__((noinline, cold))
#else
__attribute__((noinline))
#endif
uint32_t FpsCase9N2048ResumeTailCold(uint32_t rSafe)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    FpsBmM1SetMask64Only();
    constexpr uint8_t  rep1          = 32U;
    constexpr int32_t  VCG_REPS      = 52;
    constexpr int32_t  redReps       = 4;
    constexpr uint32_t kTieGuard     = 32U;
    constexpr uint32_t outIdxOff     = 0x00C00U;
    constexpr uint32_t xShiftOff     = 0x02000U;
    constexpr uint32_t yShiftOff     = 0x04000U;
    constexpr uint32_t zShiftOff     = 0x06000U;
    constexpr uint32_t minDistOff    = 0x08000U;
    constexpr uint32_t scratchMinOff = 0x0A000U;
    constexpr uint32_t dOff          = 0x10100U;
    constexpr uint32_t blkMaxOff     = 0x14500U;
    constexpr uint32_t xPosOff       = 0x15000U;
    constexpr uint32_t yPosOff       = 0x17000U;
    constexpr uint32_t zPosOff       = 0x19000U;
    constexpr uint32_t tieMaskOff    = 0x1B000U;
    constexpr uint32_t scratchOff    = 0x1B400U;
    constexpr uint32_t norm2Off      = 0x20200U;
    constexpr uint32_t pairsOff      = 0x22600U;

    const uint32_t eMinBits = FpsRawLoadUbU32(scratchOff + 4U);
    // Recover xPos/yPos/zPos bit-exact (`-0.5f * (-2.0f * x) == x` for all finite normal floats!) in 96 cycles (~50 ns):
    FpsBmFnVmulsOff(xPosOff, xShiftOff, -0.5f, rep1);
    FpsBmFnVmulsOff(yPosOff, yShiftOff, -0.5f, rep1);
    FpsBmFnVmulsOff(zPosOff, zShiftOff, -0.5f, rep1);
    FpsBmFnDupZeroOff(scratchMinOff, 20U);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));

    // Phase A: Zero-V_S, Zero-vcmax fast replay of proven-exact `outIdx[R_COMP .. rSafe-1]`!
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = R_COMP; r < rSafe; ++r) {
        const uint32_t winIdx = FpsRawLoadUbU32(outIdxOff + (r << 2U));
        const uint32_t ptB = winIdx << 2U;
        const float nq = FpsBmLoadUbF32(norm2Off + ptB);
        const float qx = FpsBmLoadUbF32(xPosOff  + ptB);
        const float qy = FpsBmLoadUbF32(yPosOff  + ptB);
        const float qz = FpsBmLoadUbF32(zPosOff  + ptB);
        FpsBmFnVaddsOff(dOff, norm2Off, nq, rep1);
        FpsBmFnVaxpyOff(dOff, xShiftOff, qx, rep1);
        FpsBmFnVaxpyOff(dOff, yShiftOff, qy, rep1);
        FpsBmFnVaxpyOff(dOff, zShiftOff, qz, rep1);
        FpsBmFnVminOff(minDistOff, minDistOff, dOff, rep1);
        FPS_V260_INC(c9ReplayPts);
    }
    VecBarrier();

    // Phase B: Finish only the remaining `rSafe .. 127` rounds with exact tie-checked ALGO=5!
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = rSafe; r < 128U; ++r) {
        FpsBmFnVcgmaxOff(blkMaxOff, minDistOff, VCG_REPS);
        FpsBmFnVcmaxOff(pairsOff, blkMaxOff, redReps);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t bestBits = 0U, winBlk8 = 0U;
        ReadReduceSpr<float>(bestBits, winBlk8);
        if (__builtin_expect((bestBits < eMinBits) || (bestBits >= 0x7F800000U), 0)) {
            return 1U;
        }
        FpsBmV245StoreScratchU32(scratchOff, bestBits - kTieGuard);
        const float tieTh = FpsBmV245LoadScratchF32(scratchOff);
        FpsBmFnVcmpvsGeOff(tieMaskOff, minDistOff, tieTh, 32U);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t hits = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t w = 0U; w < 32U; ++w) {
            const uint64_t m = FpsBmM1LoadUbU64(tieMaskOff + (w << 3U));
            if (m != 0ULL) {
                if ((m & (m - 1ULL)) != 0ULL || (++hits > 1U)) {
                    return 1U;
                }
            }
        }
        const uint32_t winIdx = FpsBmFnResolveBlk8SffOff(minDistOff, winBlk8 & 255U, bestBits);
        FpsBmM1StoreUbU32(outIdxOff + (r << 2U), winIdx);
        if (r == 127U) {
            return 0U;
        }
        const uint32_t ptB = winIdx << 2U;
        const float nq = FpsBmLoadUbF32(norm2Off + ptB);
        const float qx = FpsBmLoadUbF32(xPosOff  + ptB);
        const float qy = FpsBmLoadUbF32(yPosOff  + ptB);
        const float qz = FpsBmLoadUbF32(zPosOff  + ptB);
        FpsBmFnVaddsOff(dOff, norm2Off, nq, rep1);
        FpsBmFnVaxpyOff(dOff, xShiftOff, qx, rep1);
        FpsBmFnVaxpyOff(dOff, yShiftOff, qy, rep1);
        FpsBmFnVaxpyOff(dOff, zShiftOff, qz, rep1);
        FpsBmFnVminOff(minDistOff, minDistOff, dOff, rep1);
    }
    return 0U;
}

// FP32 N=2048 K=128 Part 3B: zero-reDMA in-UB exact-Euclidean resume (`rawAoS@0x23000` preserved in MB2)
//   - Triggered ONLY when `W2HotLeaf` directly returns `st == 1U || st == 2U` (BEFORE `Compact-64` ever touches MB2!).
//   - Re-deinterleaves POSITIVE raw AoS in UB using fresh zeroed `patOff = 0x0E400U` in MB0 (NEVER overlaps yPos!).
//   - Runs 0-BAR, 0.00%-CFLT, 0-spill exact 10-op Euclidean FP32 + `Vcgmax(52)+Vcmax(4)+SFF-SWAR` (100% bit-exact atol=0!).
//   - Delegates NaN/Inf/subnormal/coincident (`bestBits < 0x00800000U || bestBits >= 0x7F800000U`) safely to ColdGen!
template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold))
#elif defined(__GNUC__)
__attribute__((noinline, cold))
#else
__attribute__((noinline))
#endif
uint32_t FpsCase9N2048ZeroRedmaExactCold(uint32_t npoint)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    // PERMANENT C220 LAW #2: Explicitly set MASK_NORM + 64 lanes at leaf entry!
    FpsBmM1SetMask64Only();

    constexpr uint32_t halfN        = 1024U;
    constexpr uint32_t halfAoSElems = halfN * 3U;
    constexpr uint8_t  rep1         = 32U;
    constexpr int32_t  VCG_REPS     = 52;
    constexpr int32_t  redReps      = 4;

    // 100%-Disjoint 3-MB + Global-4-BG 0.00%-CFLT UB Map preserving `rawAoS@0x23000..0x28FFF`:
    constexpr uint32_t outIdxOff     = 0x00C00U; // MB0 (1 KiB)
    constexpr uint32_t negXOff       = 0x02000U; // MB0 BG0 (8 KiB, -x)
    constexpr uint32_t negYOff       = 0x04000U; // MB0 BG0 (8 KiB, -y)
    constexpr uint32_t sqZOff        = 0x06000U; // MB0 BG0 (8 KiB)
    constexpr uint32_t minDistOff    = 0x08000U; // MB0 BG0 (8 KiB)
    constexpr uint32_t scratchMinOff = 0x0A000U; // MB0 BG0 (5 KiB: 20 zero reps for Vcgmax(52)!)
    constexpr uint32_t patOff        = 0x0E400U; // MB0 BG0 (1.5 KiB: fresh zeroed pat, dead after deint!)

    constexpr uint32_t diffXOff      = 0x10100U; // MB1 BG1 (8 KiB)
    constexpr uint32_t diffYOff      = 0x12200U; // MB1 BG2 (8 KiB)
    constexpr uint32_t blkMaxOff     = 0x14500U; // MB1 BG1 (2 KiB: 52 x 32 B = 1,664 B)
    constexpr uint32_t diffZOff      = 0x16300U; // MB1 BG3 (8 KiB)

    constexpr uint32_t sqXOff        = 0x20100U; // MB2 BG1 (8 KiB, also dSum)
    constexpr uint32_t pairsOff      = 0x22600U; // MB2 BG2 (512 B)
    constexpr uint32_t rawAoSOff     = 0x23000U; // MB2 (24 KiB: 0x23000..0x28FFF, INTACT POSITIVE raw AoS!)
    constexpr uint32_t sqYOff        = 0x29200U; // MB2 BG2 (8 KiB)
    constexpr uint32_t negZOff       = 0x2B400U; // MB2 BG0 (8 KiB, -z -> ends 0x2D3FF <= 0x2F800!)

    static_assert(outIdxOff + 1024U <= negXOff && negXOff + 8192U <= negYOff &&
                  negYOff + 8192U <= sqZOff && sqZOff + 8192U <= minDistOff &&
                  minDistOff + 8192U <= scratchMinOff && scratchMinOff + 5120U <= patOff &&
                  patOff + 1536U <= 0x10000U, "S3 ZeroRedma MB0");
    static_assert(diffXOff + 8192U <= diffYOff && diffYOff + 8192U <= blkMaxOff &&
                  blkMaxOff + 2048U <= diffZOff && diffZOff + 8192U <= 0x20000U, "S3 ZeroRedma MB1");
    static_assert(sqXOff + 8192U <= pairsOff && pairsOff + 512U <= rawAoSOff &&
                  rawAoSOff + 24576U <= sqYOff && sqYOff + 8192U <= negZOff &&
                  negZOff + 8192U <= 194560U, "S3 ZeroRedma MB2");
    static_assert((diffXOff >> 16) != (negXOff >> 16) && (diffYOff >> 16) != (negYOff >> 16) && (diffZOff >> 16) != (negZOff >> 16), "S3 Vadds MB");
    static_assert((sqXOff >> 16) != (diffXOff >> 16) && (sqYOff >> 16) != (diffYOff >> 16) && (sqZOff >> 16) != (diffZOff >> 16), "S3 Vmul MB");
    static_assert((diffXOff >> 16) != (sqXOff >> 16) && (diffXOff >> 16) != (sqYOff >> 16) && (((sqXOff >> 8) & 3U) != ((sqYOff >> 8) & 3U)), "S3 Vadd1 MB/BG");
    static_assert((sqXOff >> 16) != (diffXOff >> 16) && (sqXOff >> 16) != (sqZOff >> 16) && (((diffXOff >> 8) & 3U) != ((sqZOff >> 8) & 3U)), "S3 Vadd2 MB/BG");
    static_assert((minDistOff >> 16) != (sqXOff >> 16) && (((minDistOff >> 8) & 3U) != ((sqXOff >> 8) & 3U)), "S3 Vmin MB/BG");
    static_assert((blkMaxOff >> 16) != (minDistOff >> 16) && (pairsOff >> 16) != (blkMaxOff >> 16), "S3 Red 3-MB");

    // Step A: Re-zero scratchMinOff (20 reps) + fresh patOff (6 reps in MB0), rebuild AoS pat, deinterleave rawAoS into MB1, negate into MB0/MB2!
    FpsBmFnDupZeroOff(scratchMinOff, 20U);
    FpsBmFnDupZeroOff(patOff, 6U);
    VecBarrier();
    FpsBmFnBuildPatOff<halfN>(patOff);
    FpsBmFnDeinterleaveBeginOff<halfAoSElems>(diffXOff, diffYOff, diffZOff, rawAoSOff, patOff);
    FpsBmFnDeinterleaveContOff<halfAoSElems>(
        diffXOff + halfN * 4U, diffYOff + halfN * 4U, diffZOff + halfN * 4U,
        rawAoSOff + halfAoSElems * 4U, patOff);
    DeinterleaveAoS3RawEndBmFp32();
    VecBarrier();

    FpsBmFnVmulsOff(negXOff, diffXOff, -1.0f, rep1);
    FpsBmFnVmulsOff(negYOff, diffYOff, -1.0f, rep1);
    FpsBmFnVmulsOff(negZOff, diffZOff, -1.0f, rep1);
    VecBarrier();

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = 20ULL;
#endif

    FpsBmM1StoreUbU32(outIdxOff, 0U);
    if (__builtin_expect(npoint <= 1U, 0)) {
        FPS_V259_INC(c9ZeroRedmaHits); FPS_V258_INC(c9ZeroRedmaHits);
        return 0U;
    }

    uint32_t ptIdx = 0U;
    const uint32_t lastR = npoint - 1U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = 0U; r < lastR; ++r) {
        float qx = 0.0f, qy = 0.0f, qz = 0.0f;
        FpsBmFnLoadPt3Off(rawAoSOff, ptIdx, qx, qy, qz);
        FpsBmFnVaddsOff(diffXOff, negXOff, qx, rep1);
        FpsBmFnVaddsOff(diffYOff, negYOff, qy, rep1);
        FpsBmFnVaddsOff(diffZOff, negZOff, qz, rep1);
        FpsBmFnVmulOff(sqXOff, diffXOff, diffXOff, rep1);
        FpsBmFnVmulOff(sqYOff, diffYOff, diffYOff, rep1);
        FpsBmFnVmulOff(sqZOff, diffZOff, diffZOff, rep1);
        FpsBmFnVaddOff(diffXOff, sqXOff, sqYOff, rep1);
        FpsBmFnVaddOff(sqXOff, diffXOff, sqZOff, rep1);
        if (__builtin_expect(r == 0U, 0)) {
            FpsBmFnVaddsOff(minDistOff, sqXOff, 0.0f, rep1);
        } else {
            FpsBmFnVminOff(minDistOff, minDistOff, sqXOff, rep1);
        }
        FpsBmFnVcgmaxOff(blkMaxOff, minDistOff, VCG_REPS);
        FpsBmFnVcmaxOff(pairsOff, blkMaxOff, redReps);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t bestBits = 0U, winBlk8 = 0U;
        ReadReduceSpr<float>(bestBits, winBlk8);
        if (__builtin_expect(bestBits == 0U, 0)) {
            // Exact subnormal/NaN-safe zero-certificate: check all 2048 minDist bits == 0x00000000U (voxel exhaustion / coinc)!
            uint64_t anyNz = 0ULL;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (uint32_t w = 0U; w < 1024U; ++w) {
                anyNz |= FpsBmM1LoadUbU64(minDistOff + (w << 3U));
            }
            if (__builtin_expect(anyNz != 0ULL, 0)) {
                FPS_V259_INC(c9ZeroRedmaFb); FPS_V258_INC(c9ZeroRedmaFb);
                return 1U;
            }
            for (uint32_t z = r + 1U; z < npoint; ++z) {
                FpsBmM1StoreUbU32(outIdxOff + (z << 2U), 0U);
            }
            FPS_V259_INC(c9ZeroRedmaHits); FPS_V258_INC(c9ZeroRedmaHits);
            return 0U;
        }
        if (__builtin_expect((bestBits < 0x00800000U) || (bestBits >= 0x7F800000U), 0)) {
            FPS_V259_INC(c9ZeroRedmaFb); FPS_V258_INC(c9ZeroRedmaFb);
            return 1U;
        }
        ptIdx = FpsBmFnResolveBlk8SffOff(minDistOff, winBlk8 & 255U, bestBits);
        FpsBmM1StoreUbU32(outIdxOff + ((r + 1U) << 2U), ptIdx);
    }
    FPS_V259_INC(c9ZeroRedmaHits); FPS_V258_INC(c9ZeroRedmaHits);
    return 0U;
}

// V256-P2 Part 2: Lean DMA + Deint + MTE3 Wrapper (keeps StoreIdxAutoAddr BL OUTSIDE W2HotLeaf!)
template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold))
#elif defined(__GNUC__)
__attribute__((noinline, cold))
#else
__attribute__((noinline))
#endif
bool FpsCase9N2048FastFp32(
    GM_ADDR pointsAddr, GM_ADDR idxAddr, uint32_t batchIdx, uint32_t npoint)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr uint32_t FIXED_N      = 2048U;
    constexpr uint32_t halfN        = 1024U;
    constexpr uint32_t halfAoSElems = halfN * 3U;
    constexpr uint32_t outIdxOff    = 0x0C00U;
    constexpr uint32_t xShiftOff    = 0x2000U;
    constexpr uint32_t yShiftOff    = 0x4000U;
    constexpr uint32_t zShiftOff    = 0x6000U;
    constexpr uint32_t scratchMinOff = 0xA000U;
    constexpr uint32_t patOff       = 0x14500U;
    constexpr uint32_t rawAoSOff    = 0x23000U;

    const __gm__ float* const ptsPtr =
        reinterpret_cast<const __gm__ float*>(pointsAddr) + static_cast<uint64_t>(batchIdx) * (FIXED_N * 3ULL);
    FpsBmCopyGmToUb32B<float>(rawAoSOff, ptsPtr, halfAoSElems);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
    FpsBmCopyGmToUb32B<float>(rawAoSOff + halfAoSElems * 4U, ptsPtr + halfAoSElems, halfAoSElems);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));

    FpsDeferredMinimalSocInitAiv();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    AscendC::PreLoadImpl(reinterpret_cast<void*>(&FpsCase9N2048W2HotLeaf<0>), static_cast<int64_t>(3));
#endif
    FpsBmFnBuildPatOff<halfN>(patOff);
    FpsBmM1SetMask64Only();
    FpsBmFnDupZeroOff(scratchMinOff, 20U);

    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    FpsBmFnDeinterleaveBeginOff<halfAoSElems>(xShiftOff, yShiftOff, zShiftOff, rawAoSOff, patOff);
    WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
    FpsBmFnDeinterleaveContOff<halfAoSElems>(
        xShiftOff + halfN * 4U, yShiftOff + halfN * 4U, zShiftOff + halfN * 4U,
        rawAoSOff + halfAoSElems * 4U, patOff);
    DeinterleaveAoS3RawEndBmFp32();
    VecBarrier();

    uint32_t st = FpsCase9N2048W2HotLeaf<0>(npoint);
    if (st == 3U) {
        st = FpsCase9N2048Compact128Leaf<96U>();
        if (__builtin_expect(st >= 96U, 0)) {
            st = FpsCase9N2048ResumeTailCold<96U>(st);
        }
    } else if (__builtin_expect((st == 1U) || (st == 2U), 0)) {
        if (st == 2U) { FPS_V256_INC(c9ShdwBail); }
        // S3: rawAoS@0x23000 is 100% intact (Compact-64 has NOT run!) -> Zero-ReDMA exact in-UB resume!
        st = FpsCase9N2048ZeroRedmaExactCold<0>(npoint);
    }
    if (__builtin_expect(st != 0U, 0)) {
        FPS_V256_INC(c9FastFb);
        PipeBarrier<PIPE_ALL>();
        return false;
    }
    __gm__ int32_t* const outPtr =
        reinterpret_cast<__gm__ int32_t*>(idxAddr) + static_cast<uint64_t>(batchIdx) * npoint;
    FpsFastOutFlushU32(outPtr, outIdxOff, npoint);
    FPS_V256_INC(c9FastHits);
    return true;
}

// FP16 Part 1: bare-metal native half 64x64 pairwise matrix kernel (`N=64, K=16`)
//   - Zero-conflict 64-lane tail zero-pad (`raw[192..255]` @ `rawOff+384U`) hidden in MTE2 shadow (0 MTE2 overlap!).
//   - Speculative `MTE3` zero-store (`outZeroOff@0x0000`) hidden in MTE2 shadow when `npoint==16 && aligned32`!
//   - `vabs_h(2) + vcmax_h(2)`: `<= 0x016AU` early exit for near-zero clouds, `> 0x5000U` safe fallback (NaN-propagating).
//   - Inline `BuildPat<64U>` + `Deint3<192U>` + bare-metal 3-MB/4-BG 0-CFLT matrix + Cycle-2 Early-Fire (0 dead R16!).
template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, cold, aligned(128)))
#else
__attribute__((noinline))
#endif
bool FpsSmallHalfMatrix(
    GM_ADDR pointsAddr, GM_ADDR idxAddr, uint32_t batchIdx, uint32_t npoint)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    // 100%-Disjoint 3-MB + 4-BG Zero-Conflict Small-Half UB Map (static_assert verified!):
    constexpr uint32_t outZeroOff = 0x00000U; // MB0 (256 B: dedicated read-only zeros for speculative MTE3!)
    constexpr uint32_t outIdxOff  = 0x00200U; // MB0 (256 B: active output indices — 0 MTE3/S hazard vs outZeroOff!)
    constexpr uint32_t patternOff = 0x00500U; // MB0 (256 B: built in MTE2 shadow!)
    constexpr uint32_t xyOff      = 0x00800U; // MB0 BG0/1/2 (768 B: x@0x800, y@0x900, z@0xA00)
    constexpr uint32_t syOff      = 0x01100U; // MB0 BG1 (8 KiB: 0x01100..0x030FF)
    constexpr uint32_t dmatOff    = 0x06000U; // MB0 BG0 (8 KiB: 0x06000..0x07FFF)
    constexpr uint32_t minAOff    = 0x0A100U; // MB0 BG1 (128 B)

    constexpr uint32_t diffOff    = 0x10500U; // MB1 BG1 (8 KiB: 0x10500..0x124FF)
    constexpr uint32_t dBiasOff   = 0x14000U; // MB1 BG0 (8 KiB: 0x14000..0x15FFF — FINAL biased dMat!)
    constexpr uint32_t rawOff     = 0x1C000U; // MB1 (512 B: [0..383] MTE2, [384..511] 64-lane zero-pad!)
    constexpr uint32_t redOff     = 0x1C800U; // MB1 BG0 (64 B: vcmax dst — NEVER clashes with absOff/minA/minB!)

    constexpr uint32_t sxOff      = 0x20000U; // MB2 BG0 (8 KiB: 0x20000..0x21FFF; also absOff[0..511] before matrix!)
    constexpr uint32_t szOff      = 0x24200U; // MB2 BG2 (8 KiB: 0x24200..0x261FF; BG2 != diffOff BG1!)
    constexpr uint32_t qOff       = 0x28300U; // MB2 BG3 (6 KiB: 0x28300..0x29AFF; BG3 != xyOff BG0/1/2!)
    constexpr uint32_t minBOff    = 0x2D300U; // MB2 BG3 (128 B)

    constexpr uint32_t matrixBytes = 4096U * sizeof(half);
    static_assert(outZeroOff + 256U <= outIdxOff && outIdxOff + 256U <= patternOff &&
                  xyOff + 768U <= syOff && syOff + matrixBytes <= dmatOff &&
                  dmatOff + matrixBytes <= minAOff && minAOff + 128U <= 0x10000U, "SmallHalf T2 MB0");
    static_assert(diffOff + matrixBytes <= dBiasOff && dBiasOff + matrixBytes <= rawOff &&
                  rawOff + 512U <= redOff && redOff + 64U <= 0x20000U, "SmallHalf T2 MB1");
    static_assert(sxOff + matrixBytes <= szOff && szOff + matrixBytes <= qOff &&
                  qOff + 6144U <= minBOff && minBOff + 128U <= 194560U, "SmallHalf T2 MB2");
    static_assert((((qOff >> 8U) & 3U) == 3U) && (((szOff >> 8U) & 3U) == 2U) &&
                  (((diffOff >> 8U) & 3U) == 1U) && (((sxOff >> 8U) & 3U) == 0U) &&
                  (((syOff >> 8U) & 3U) == 1U) && (((dmatOff >> 8U) & 3U) == 0U), "SmallHalf T2 4-BG 0-CFLT");
    static_assert((dBiasOff >> 16) != (minAOff >> 16) && (dBiasOff >> 16) != (minBOff >> 16) &&
                  (minAOff >> 16) != (minBOff >> 16) && (redOff >> 16) != (minAOff >> 16) &&
                  (redOff >> 16) != (minBOff >> 16) && (sxOff >> 16) != (rawOff >> 16) &&
                  (redOff >> 16) != (sxOff >> 16), "SmallHalf T2 3-MB");

    const __gm__ uint8_t* const ptGm = pointsAddr + static_cast<uint64_t>(batchIdx) * 384ULL;
    __gm__ int32_t* const outPtr =
        reinterpret_cast<__gm__ int32_t*>(idxAddr) + static_cast<uint64_t>(batchIdx) * npoint;
    const bool outAl32 = ((reinterpret_cast<uintptr_t>(outPtr) & 31U) == 0U);
    if (__builtin_expect((reinterpret_cast<uintptr_t>(ptGm) & 31U) == 0U, 1)) {
        FpsBmCopyGmToUb32B<half>(rawOff, reinterpret_cast<const __gm__ half*>(ptGm), 192U);
    } else {
        LoadGmAutoAddrU16<0>(rawOff, ptGm, 192U);
    }
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));

    // === MTE2 SHADOW: Deferred SOC init + zero-conflict raw[192..255] tail clear + speculative MTE3 + BuildPat<64U>! ===
    FpsDeferredMinimalSocInitAiv();
    FpsBmDupHalf64ZeroOff(rawOff + 384U);
    FpsBmDupHalfBitsOff(outZeroOff, 0x0000U, 1U);
    const bool specMte3 = (npoint == 16U) && outAl32;
    if (__builtin_expect(specMte3, 1)) {
        SyncEvent0<HardEvent::V_MTE3>();
        FpsBmCopyUbToGm32B<int32_t>(outPtr, outZeroOff, 16U);
    }
    FpsBmDupHalfBitsOff(outIdxOff, 0x0000U, 1U);
    FpsBmHalfBuildPatOff<64U>(patternOff);

    // === 1-V_S UNIFIED ZERO-CERTIFIER & ADMISSION GUARD (`vabs_h(2) + vcmax_h(2)`, C220 NaN-propagating!) ===
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    FpsBmGenVabsHalfOff(sxOff, rawOff, 2U);
    VecBarrier();
    FpsBmGenVcmaxOff<half>(redOff, sxOff, 2);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
    uint16_t maxAbs16 = 0U;
    uint32_t maxAbsIdx = 0U;
    SharedReadReduceSprHalf(maxAbs16, maxAbsIdx);

    if (__builtin_expect(maxAbs16 <= 0x016AU, 0)) {
        // Every |c_i| <= 362*2^-24 => (c_i - c_j)^2 <= 2^-29 == +0.0h in FP16!
        if (__builtin_expect(!specMte3, 0)) {
            FlushOutTailCold<0>(outPtr, outZeroOff, 0U, npoint);
        }
        FPS_V259_INC(fp16C2ZeroHits);
        FPS_V258_INC(fp16C2ZeroHits);
        FPS_V256_INC(fp16SmallHits);
        return true;
    }
    if (__builtin_expect(maxAbs16 > 0x5000U, 0)) {
        // Covers |c_i| > 32.0h, +Inf (0x7C00), and C220-propagated NaN (> 0x7C00)!
        if (__builtin_expect(specMte3, 1)) {
            PipeBarrier<PIPE_ALL>();
        }
        FPS_V259_INC(fp16VabsMatFb);
        FPS_V256_INC(fp16SmallFb);
        return false;
    }

    // === INLINE DEINTERLEAVE + BRCB + BARE-METAL 0-CFLT 64x64 MATRIX ===
    FpsBmHalfDeint3Off<192U>(xyOff, xyOff + 256U, xyOff + 512U, rawOff, patternOff);
    VecBarrier();
    const BrcbRepeatParams broadcastParams{1, 8};
    for (uint32_t axis = 0U; axis < 3U; ++axis) {
        LocalTensor<half> coords(TPosition::VECCALC, xyOff + axis * 256U, 64U);
        LocalTensor<half> queries(TPosition::VECCALC, qOff + axis * 2048U, 1024U);
        Brcb(queries, coords, 8U, broadcastParams);
    }
    VecBarrier();

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = 16ULL;
#endif
    FpsBmM1SetMask64Only();
    FpsBmHalfVsubMat64Off(diffOff, xyOff,        qOff);
    FpsBmHalfVmulMat64Off(sxOff,   diffOff);
    FpsBmHalfVsubMat64Off(diffOff, xyOff + 256U, qOff + 2048U);
    FpsBmHalfVmulMat64Off(syOff,   diffOff);
    FpsBmHalfVsubMat64Off(diffOff, xyOff + 512U, qOff + 4096U);
    FpsBmHalfVmulMat64Off(szOff,   diffOff);
    FpsBmHalfVaddMat64Off(diffOff, sxOff, syOff);
    FpsBmHalfVaddMat64Off(dmatOff, diffOff, szOff);
    FpsBmHalfVaddsBias64Off(dBiasOff, dmatOff, int16_t(0x0400), 64U);
    FpsBmHalfVaddsBias64Off(minBOff,  dmatOff, int16_t(0x0400), 1U);
    VecBarrier();

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceGlobal4BgReadCflt = false;
#endif
    // === CYCLE-2 EARLY-FIRE BARE-METAL LOOP (0 DEAD R16, 2x-UNROLLED StoreUbU64 FOR K==16!) ===
    FpsBmHalfVcmax64Off(redOff, minBOff);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));

    if (__builtin_expect(npoint == 16U, 1)) {
        uint32_t winEven = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t outByte = 0U; outByte <= 56U; outByte += 8U) {
            WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
            uint16_t vOdd = 0U;
            uint32_t wOdd = 0U;
            SharedReadReduceSprHalf(vOdd, wOdd);
            wOdd &= 63U;
            const bool isLastPair = (outByte == 56U);
            if (__builtin_expect(!isLastPair, 1)) {
                FpsBmHalfVmin64Off(minAOff, minBOff, dBiasOff + (wOdd << 7U));
                VecBarrier();
                FpsBmHalfVcmax64Off(redOff, minAOff);
                SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
            }
            if (__builtin_expect(vOdd == 0x0400U, 0)) {
                FpsBmM1StoreUbU32(outIdxOff + outByte, winEven);
                if (!isLastPair) {
                    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
                }
                break;
            }
            FpsBmM1StoreUbU64(outIdxOff + outByte, (static_cast<uint64_t>(wOdd) << 32U) | static_cast<uint64_t>(winEven));
            if (__builtin_expect(isLastPair, 0)) {
                break;
            }
            WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
            uint16_t vEven = 0U;
            uint32_t wEven = 0U;
            SharedReadReduceSprHalf(vEven, wEven);
            wEven &= 63U;
            FpsBmHalfVmin64Off(minBOff, minAOff, dBiasOff + (wEven << 7U));
            VecBarrier();
            FpsBmHalfVcmax64Off(redOff, minBOff);
            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
            if (__builtin_expect(vEven == 0x0400U, 0)) {
                WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
                break;
            }
            winEven = wEven;
        }
    } else {
        uint32_t curOff = minBOff;
        uint32_t nextOff = minAOff;
        const uint32_t lastR = npoint - 1U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t r = 1U; r <= lastR; ++r) {
            WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
            uint16_t valueBits = 0U;
            uint32_t winner = 0U;
            SharedReadReduceSprHalf(valueBits, winner);
            winner &= 63U;
            const bool hasNext = (r < lastR);
            if (__builtin_expect(hasNext, 1)) {
                FpsBmHalfVmin64Off(nextOff, curOff, dBiasOff + (winner << 7U));
                VecBarrier();
                FpsBmHalfVcmax64Off(redOff, nextOff);
                SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
            }
            if (__builtin_expect(valueBits == 0x0400U, 0)) {
                if (hasNext) {
                    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
                }
                break;
            }
            FpsBmM1StoreUbU32(outIdxOff + (r << 2U), winner);
            const uint32_t tmp = curOff;
            curOff = nextOff;
            nextOff = tmp;
        }
    }
    FpsFastOutFlushU32(outPtr, outIdxOff, npoint);
    FPS_V259_INC(fp16VabsMatHits);
    FPS_V256_INC(fp16SmallHits);
    return true;
}

// V259-T3 FP16 Part 2A: TRUE-LEAF 0-BAR, 0-Spill, 0.01%-CFLT Native Half Loop + Unrolled Zero-DupInf/Zero-Vmin Round 0!
template <uint32_t FIXED_N>
__aicore__
#if defined(__clang__)
__attribute__((noinline, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, aligned(128)))
#else
__attribute__((noinline))
#endif
uint32_t FpsFastHalfCompact128Leaf(uint32_t npoint, uint32_t rCmp);

template <uint32_t FIXED_N>
__aicore__
#if defined(__clang__)
__attribute__((noinline, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, aligned(128)))
#else
__attribute__((noinline))
#endif
uint32_t FpsFastHalfShortKLeaf(uint32_t npoint, uint32_t stopR)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    // PERMANENT C220 LAW #2: Explicitly set MASK_NORM + 128 half lanes at leaf entry!
    FpsBmGenSetMask128Norm();

    constexpr uint8_t rep1      = static_cast<uint8_t>(FIXED_N >> 7U); // 4, 8, or 16
    constexpr uint8_t repVaddYZ = (rep1 < 8U) ? uint8_t(6U) : rep1;    // V263: N=512 4+6+6=16c Vadds (diffY/Z[6..7] zeroed!)
    constexpr uint8_t repYZ     = (rep1 < 8U) ? uint8_t(8U) : rep1;
    constexpr uint8_t repAdd = 16U;

    constexpr uint32_t negXOff    = 0x00000U; // MB0 BG0 (4 KiB, -x)
    constexpr uint32_t negYOff    = 0x01000U; // MB0 BG0 (4 KiB, -y)
    constexpr uint32_t minDistOff = 0x02000U; // MB0 BG0 (4 KiB)
    constexpr uint32_t sqZOff     = 0x03000U; // MB0 BG0 (4 KiB; reused as sqY_r0 on Round 0!)

    constexpr uint32_t diffXOff   = 0x10300U; // MB1 BG3 (4 KiB)
    constexpr uint32_t diffYOff   = 0x11500U; // MB1 BG1 (4 KiB)
    constexpr uint32_t diffZOff   = 0x12700U; // MB1 BG3 (4 KiB)
    constexpr uint32_t pairsOff   = 0x1E200U; // MB1 BG2 (512 B)
    constexpr uint32_t outIdxOff  = 0x1F000U; // MB1 BG0 (1 KiB)

    constexpr uint32_t sqXOff     = 0x20100U; // MB2 BG1 (4 KiB, also dSum)
    constexpr uint32_t sqYOff     = 0x21200U; // MB2 BG2 (4 KiB; reused as sqZ_r0 on Round 0!)
    constexpr uint32_t negZOff    = 0x22200U; // MB2 BG2 (4 KiB, -z)
    constexpr uint32_t rawAoSOff  = 0x23200U; // MB2 (12 KiB, POSITIVE raw AoS!)

    static_assert((diffXOff >> 16) != (negXOff >> 16) && (diffYOff >> 16) != (negYOff >> 16) && (diffZOff >> 16) != (negZOff >> 16), "Vadds MB");
    static_assert((sqXOff >> 16) != (diffXOff >> 16) && (sqYOff >> 16) != (diffYOff >> 16) && (sqZOff >> 16) != (diffZOff >> 16), "Vmul MB");
    static_assert((diffXOff >> 16) != (sqXOff >> 16) && (diffXOff >> 16) != (sqYOff >> 16) && (((sqXOff >> 8) & 3U) != ((sqYOff >> 8) & 3U)), "Vadd1 MB/BG");
    static_assert((sqXOff >> 16) != (diffXOff >> 16) && (sqXOff >> 16) != (sqZOff >> 16) && (diffXOff >> 16) != (sqZOff >> 16), "Vadd2 3-MB");
    static_assert((minDistOff >> 16) != (sqXOff >> 16) && (pairsOff >> 16) != (minDistOff >> 16), "Vmin/Vcmax MB");
    static_assert((minDistOff >> 16) != (diffXOff >> 16) && (minDistOff >> 16) != (sqYOff >> 16) && (((diffXOff >> 8) & 3U) != ((sqYOff >> 8) & 3U)), "R0 Vadd2 3-MB/BG");
    static_assert(rawAoSOff + 12288U <= 194560U, "MB2 bounds");

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = 16ULL;
#endif

    const uint32_t lastR = npoint - 1U;

    // === T3 UNROLLED ROUND 0: 0 DupInf + 0 Vmin(16)! Writes directly `Vadd(minDist[MB0], diffX[MB1], sqZ_r0[MB2])`! ===
    {
        half qx0, qy0, qz0;
        FpsBmGenLoadPt3Off<half>(rawAoSOff, 0U, qx0, qy0, qz0);
        FpsBmGenVaddsOff<half>(diffXOff, negXOff, qx0, rep1);
        FpsBmGenVaddsOff<half>(diffYOff, negYOff, qy0, repVaddYZ);
        FpsBmGenVaddsOff<half>(diffZOff, negZOff, qz0, repVaddYZ);
        FpsBmGenVmulOff<half>(sqXOff, diffXOff, diffXOff, rep1);
        FpsBmM1StoreUbU32(outIdxOff, 0U);
        FpsBmGenVmulOff<half>(sqZOff, diffYOff, diffYOff, repYZ);    // sqY_r0 in MB0 BG0!
        FpsBmGenVmulOff<half>(sqYOff, diffZOff, diffZOff, repYZ);    // sqZ_r0 in MB2 BG2!
        FpsBmGenVaddOff<half>(diffXOff, sqXOff, sqZOff, repAdd);     // MB1 <- MB2(BG1) + MB0(BG0)!
        FpsBmGenVaddOff<half>(minDistOff, diffXOff, sqYOff, repAdd); // MB0 <- MB1(BG3) + MB2(BG2) — 0 Vmin!
        FpsBmGenVcmaxOff<half>(pairsOff, minDistOff, static_cast<int32_t>(rep1));
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
    }
    uint16_t prevBits16 = 0U;
    uint32_t winIdx0 = 0U;
    SharedReadReduceSprHalf(prevBits16, winIdx0);
    uint32_t ptIdx = winIdx0 & (FIXED_N - 1U);

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = 1U; r < stopR; ++r) {
        half qx, qy, qz;
        FpsBmGenLoadPt3Off<half>(rawAoSOff, ptIdx, qx, qy, qz);
        FpsBmGenVaddsOff<half>(diffXOff, negXOff, qx, rep1);
        FpsBmGenVaddsOff<half>(diffYOff, negYOff, qy, repVaddYZ);
        FpsBmGenVaddsOff<half>(diffZOff, negZOff, qz, repVaddYZ);
        FpsBmGenVmulOff<half>(sqXOff, diffXOff, diffXOff, rep1);
        if (__builtin_expect(IsNotPosNormOrInfHalf(prevBits16), 0)) {
            VecBarrier();
            return 1U;
        }
        FpsBmM1StoreUbU32(outIdxOff + (r << 2U), ptIdx);
        FpsBmGenVmulOff<half>(sqYOff, diffYOff, diffYOff, repYZ);
        FpsBmGenVmulOff<half>(sqZOff, diffZOff, diffZOff, repYZ);
        FpsBmGenVaddOff<half>(diffXOff, sqXOff, sqYOff, repAdd);
        FpsBmGenVaddOff<half>(sqXOff, diffXOff, sqZOff, repAdd);
        FpsBmGenVminOff<half>(minDistOff, minDistOff, sqXOff, repAdd);
        FpsBmGenVcmaxOff<half>(pairsOff, minDistOff, static_cast<int32_t>(rep1));
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));

        uint32_t winIdx = 0U;
        SharedReadReduceSprHalf(prevBits16, winIdx);
        ptIdx = winIdx & (FIXED_N - 1U);
    }
    if (__builtin_expect(IsNotPosNormOrInfHalf(prevBits16), 0)) {
        return 1U;
    }
    FpsBmM1StoreUbU32(outIdxOff + (stopR << 2U), ptIdx);
    if (stopR == lastR) {
        return 0U;
    }
    half qx, qy, qz;
    FpsBmGenLoadPt3Off<half>(rawAoSOff, ptIdx, qx, qy, qz);
    FpsBmGenVaddsOff<half>(diffXOff, negXOff, qx, rep1);
    FpsBmGenVaddsOff<half>(diffYOff, negYOff, qy, repVaddYZ);
    FpsBmGenVaddsOff<half>(diffZOff, negZOff, qz, repVaddYZ);
    FpsBmGenVmulOff<half>(sqXOff, diffXOff, diffXOff, rep1);
    FpsBmGenVmulOff<half>(sqYOff, diffYOff, diffYOff, repYZ);
    FpsBmGenVmulOff<half>(sqZOff, diffZOff, diffZOff, repYZ);
    FpsBmGenVaddOff<half>(diffXOff, sqXOff, sqYOff, repAdd);
    FpsBmGenVaddOff<half>(sqXOff, diffXOff, sqZOff, repAdd);
    FpsBmGenVminOff<half>(minDistOff, minDistOff, sqXOff, repAdd);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    AscendC::PreLoadImpl(reinterpret_cast<void*>(&FpsFastHalfCompact128Leaf<FIXED_N>), static_cast<int64_t>(2));
#endif
    FpsBmGenVcmaxOff<half>(pairsOff, minDistOff, static_cast<int32_t>(rep1));
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
    uint16_t topBits = 0U;
    uint32_t topIdx  = 0U;
    SharedReadReduceSprHalf(topBits, topIdx);
    if (__builtin_expect(IsNotPosNormOrInfHalf(topBits) || (topBits >= 0x7C00U), 0)) {
        return 1U;
    }
    FpsBmM1StoreUbU32(0x1E000U, static_cast<uint32_t>(topBits));
    return 2U;
}


// ============================================================================
// V262A-W4B (H3 ONLY): 0-Loop-Spill 1-Base Exact-Euclidean FP16 Rot4Q + V_S(1) Early-Wakeup!
//   - Used by FP16 `N=1024, K=128` and `N=2048, K=128` -> hands off at round 96 to Compact-128
//   - 100% Native FP16 Exact Euclidean distance (atol=0, ZERO tie-guard approx, exact ~globalIdx tie-breaking!)
//   - Single-base stepping (`mb0P = minDist + 0x2000 + gB`, 3 MB bases + 6 loop scalars = 9 live GPRs -> 0 loop spills!)
//   - Preserves `negX@0x00000, negY@0x01000, minDist@0x02000, outIdx@0x1F000, negZ@0x22200, rawAoS@0x23200` 100% untouched!
// ============================================================================
template <uint32_t FIXED_N>
__aicore__
#if defined(__clang__)
__attribute__((noinline, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, aligned(128)))
#else
__attribute__((noinline))
#endif
uint32_t FpsFastHalfRot4QLeaf(uint32_t npoint, uint32_t stopR)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert((FIXED_N == 1024U) || (FIXED_N == 2048U), "Rot4QLeaf targets N=1024 / N=2048 FP16");
    // PERMANENT C220 LAW #2: Explicitly set MASK_NORM + 128 half lanes at leaf entry!
    FpsBmGenSetMask128Norm();

    constexpr uint8_t  rep1       = static_cast<uint8_t>(FIXED_N >> 7U); // 8 or 16
    constexpr uint8_t  repVec     = rep1;                                // 8 or 16
    constexpr uint8_t  repAdd     = 16U;
    constexpr uint8_t  wrapReps   = static_cast<uint8_t>(rep1 - (rep1 >> 2U)); // 6 or 12
    constexpr uint32_t planeBytes = FIXED_N << 1U;                       // 2048 or 4096 B
    constexpr uint32_t qShift     = (FIXED_N == 1024U) ? 8U : 9U;
    constexpr int32_t  qBlocks    = static_cast<int32_t>(rep1 >> 2U);    // 2 or 4
    constexpr uint32_t qMask      = (1U << qShift) - 1U;
    constexpr uint32_t kDirectEnd = 10U;

    // 100%-Disjoint 3-MB + 4-BG 0.00%-CFLT UB Map (preserves negX/negY/minDist/negZ/rawAoS/outIdx!):
    constexpr uint32_t negXOff    = 0x00000U; // MB0 BG0 (4 KiB — PRESERVED!)
    constexpr uint32_t negYOff    = 0x01000U; // MB0 BG0 (4 KiB — PRESERVED!)
    constexpr uint32_t minDistOff = 0x02000U; // MB0 BG0 (4 KiB — PRESERVED!)
    constexpr uint32_t wNegXOff   = 0x04000U; // MB0 BG0 (7 KiB wrapped: +0x2000 from minDist)
    constexpr uint32_t wNegYOff   = 0x06000U; // MB0 BG0 (7 KiB wrapped: +0x4000 from minDist)
    constexpr uint32_t sqZOff     = 0x08000U; // MB0 BG0 (4 KiB: +0x6000 from minDist)

    constexpr uint32_t diffXOff   = 0x10300U; // MB1 BG3 (4 KiB)
    constexpr uint32_t diffYOff   = 0x11500U; // MB1 BG1 (4 KiB: +0x1200)
    constexpr uint32_t diffZOff   = 0x12700U; // MB1 BG3 (4 KiB: +0x2400)
    constexpr uint32_t padMb1Off  = 0x14000U; // MB1 BG0 (2 KiB: N=1024 8c Vmin pad, +0x3D00)
    constexpr uint32_t handoffOff = 0x1E000U; // MB1 BG0 (topBits handoff to Compact-128!)
    constexpr uint32_t pairsOff   = 0x1E100U; // MB1 BG1 (512 B: +0xDE00)
    constexpr uint32_t outIdxOff  = 0x1F000U; // MB1 BG0 (1 KiB — PRESERVED!)

    constexpr uint32_t sqXOff     = 0x20100U; // MB2 BG1 (4 KiB)
    constexpr uint32_t sqYOff     = 0x21200U; // MB2 BG2 (4 KiB: +0x1100)
    constexpr uint32_t negZOff    = 0x22200U; // MB2 BG2 (4 KiB — PRESERVED!)
    constexpr uint32_t rawAoSOff  = 0x23200U; // MB2 BG2 (12 KiB — PRESERVED!, +0x3100 from sqX)
    constexpr uint32_t wNegZOff   = 0x27200U; // MB2 BG2 (7 KiB wrapped: +0x7100 from sqX)

    static_assert(minDistOff + 4096U <= wNegXOff && wNegXOff + 7168U <= wNegYOff &&
                  wNegYOff + 7168U <= sqZOff && sqZOff + 4096U <= 0x10000U, "Rot4Q MB0");
    static_assert(diffZOff + 4096U <= padMb1Off && padMb1Off + 2048U <= handoffOff &&
                  pairsOff + 512U <= outIdxOff, "Rot4Q MB1");
    static_assert(rawAoSOff + 12288U <= wNegZOff && wNegZOff + 7168U <= 194560U, "Rot4Q MB2");
    static_assert(((sqXOff >> 8U) & 3U) == 1U && ((sqYOff >> 8U) & 3U) == 2U &&
                  ((minDistOff >> 8U) & 3U) == 0U && ((wNegZOff >> 8U) & 3U) == 2U, "Rot4Q 4-BG");

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = 16ULL;
#endif
    FPS_V262_INC(f16Rot4qCalls);

    if constexpr (repVec < repAdd) {
        FpsBmDupHalfBitsOff(sqZOff + (static_cast<uint32_t>(repVec) << 8U), 0x0000U, static_cast<uint8_t>(repAdd - repVec));
        VecBarrier();
    }

    // ===== PHASE 1 (r = 0 .. kDirectEnd): Direct 10-Op Exact Half (unrolled 0-Vmin R0!) =====
    {
        {
            half qx0, qy0, qz0;
            FpsBmGenLoadPt3Off<half>(rawAoSOff, 0U, qx0, qy0, qz0);
            FpsBmGenVaddsOff<half>(diffXOff, negXOff, qx0, repVec);
            FpsBmGenVaddsOff<half>(diffYOff, negYOff, qy0, repVec);
            FpsBmGenVaddsOff<half>(diffZOff, negZOff, qz0, repVec);
            FpsBmGenVmulOff<half>(sqXOff, diffXOff, diffXOff, repVec);
            FpsBmM1StoreUbU32(outIdxOff, 0U);
            FpsBmGenVmulOff<half>(sqZOff, diffYOff, diffYOff, repVec);
            FpsBmGenVmulOff<half>(sqYOff, diffZOff, diffZOff, repVec);
            FpsBmGenVaddOff<half>(diffXOff, sqXOff, sqZOff, repAdd);
            FpsBmGenVaddOff<half>(minDistOff, diffXOff, sqYOff, repAdd);
            FpsBmGenVcmaxOff<half>(pairsOff, minDistOff, static_cast<int32_t>(rep1));
            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
            WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        }
        uint16_t prevBits16 = 0U;
        uint32_t winIdx0 = 0U;
        SharedReadReduceSprHalf(prevBits16, winIdx0);
        uint32_t ptIdx = winIdx0 & (FIXED_N - 1U);

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t r = 1U; r <= kDirectEnd; ++r) {
            half qx, qy, qz;
            FpsBmGenLoadPt3Off<half>(rawAoSOff, ptIdx, qx, qy, qz);
            FpsBmGenVaddsOff<half>(diffXOff, negXOff, qx, repVec);
            FpsBmGenVaddsOff<half>(diffYOff, negYOff, qy, repVec);
            FpsBmGenVaddsOff<half>(diffZOff, negZOff, qz, repVec);
            FpsBmGenVmulOff<half>(sqXOff, diffXOff, diffXOff, repVec);
            if (__builtin_expect(IsNotPosNormOrInfHalf(prevBits16), 0)) {
                VecBarrier();
                FPS_V262_INC(f16Rot4qFb);
                return 1U;
            }
            FpsBmM1StoreUbU32(outIdxOff + (r << 2U), ptIdx);
            FpsBmGenVmulOff<half>(sqYOff, diffYOff, diffYOff, repVec);
            FpsBmGenVmulOff<half>(sqZOff, diffZOff, diffZOff, repVec);
            FpsBmGenVaddOff<half>(diffXOff, sqXOff, sqYOff, repAdd);
            FpsBmGenVaddOff<half>(sqXOff, diffXOff, sqZOff, repAdd);
            FpsBmGenVminOff<half>(minDistOff, minDistOff, sqXOff, repAdd);
            if (__builtin_expect(r < kDirectEnd, 1)) {
                FpsBmGenVcmaxOff<half>(pairsOff, minDistOff, static_cast<int32_t>(rep1));
                SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
                WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
                uint32_t winIdx = 0U;
                SharedReadReduceSprHalf(prevBits16, winIdx);
                ptIdx = winIdx & (FIXED_N - 1U);
            }
        }
    }

    // ===== ONE-TIME BIT-EXACT 3-QUARTER WRAP COPY (MB0/MB2 -> MB1 -> MB0/MB2, 0.00% CFLT, ~45ns!) =====
    {
        FpsBmVaddsI16Off(diffXOff, negXOff, int16_t(0), rep1);
        FpsBmVaddsI16Off(diffYOff, negYOff, int16_t(0), rep1);
        FpsBmVaddsI16Off(diffZOff, negZOff, int16_t(0), rep1);
        VecBarrier();
        FpsBmVaddsI16Off(wNegXOff,              diffXOff, int16_t(0), rep1);
        FpsBmVaddsI16Off(wNegXOff + planeBytes, diffXOff, int16_t(0), wrapReps);
        FpsBmVaddsI16Off(wNegYOff,              diffYOff, int16_t(0), rep1);
        FpsBmVaddsI16Off(wNegYOff + planeBytes, diffYOff, int16_t(0), wrapReps);
        FpsBmVaddsI16Off(wNegZOff,              diffZOff, int16_t(0), rep1);
        FpsBmVaddsI16Off(wNegZOff + planeBytes, diffZOff, int16_t(0), wrapReps);
        VecBarrier();
    }

    // ===== PHASE 2 (r = kDirectEnd+1 .. stopR+1): 0-Loop-Spill 1-Base Rot4Q + V_S(1) Early-Wakeup! =====
    {
        uint64_t s0 = 0ULL, s1 = 0ULL, s2 = 0ULL;
        FpsBmGenVcmaxOff<half>(pairsOff, minDistOff, qBlocks);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t q = 0U; q < 3U; ++q) {
            WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
            uint16_t qb = 0U;
            uint32_t qi = 0U;
            SharedReadReduceSprHalf(qb, qi);
            if (__builtin_expect((qb & 0x7FFFU) >= 0x7C00U || (qb & 0x8000U) != 0U, 0)) {
                FPS_V262_INC(f16Rot4qFb);
                return 1U;
            }
            if (q == 2U) {
                SetFlag<HardEvent::V_S>(static_cast<event_t>(1));
            }
            FpsBmGenVcmaxOff<half>(pairsOff, minDistOff + ((q + 1U) << (qShift + 1U)), qBlocks);
            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
            const uint32_t preX = static_cast<uint32_t>(static_cast<uint16_t>(~(q << qShift)));
            const uint64_t rq = (qb >= 0x0400U)
                ? ((static_cast<uint64_t>(qb) << 32U) | (static_cast<uint64_t>(preX ^ (qi & qMask)) << 16U))
                : 0ULL;
            if (rq > s0) { s2 = s1; s1 = s0; s0 = rq; }
            else if (rq > s1) { s2 = s1; s1 = rq; }
            else { s2 = rq; }
        }

        uint32_t curPreXor16 = static_cast<uint32_t>(static_cast<uint16_t>(~(3U << qShift)));
        const uint32_t handoffByte = outIdxOff + ((stopR + 1U) << 2U);
        (void)npoint;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t outByte = outIdxOff + ((kDirectEnd + 1U) << 2U); outByte <= handoffByte; outByte += 4U) {
            // Early wakeup hides coordinate loads [MB2] + clean check [MB0] behind Vcmax(qBlocks).
            WaitFlag<HardEvent::V_S>(static_cast<event_t>(1));
            uint32_t winIdx = (~static_cast<uint32_t>(s0 >> 16U)) & (FIXED_N - 1U);
            uint32_t gB = (winIdx >> qShift) << (qShift + 1U);
            half qx, qy, qz;
            FpsBmGenLoadPt3Off<half>(rawAoSOff, winIdx, qx, qy, qz);
            const uint16_t s0Top = static_cast<uint16_t>(s0 >> 32U);
            const uint16_t curS0Bits = FpsRawLoadUbU16(minDistOff + (winIdx << 1U));
            const bool s0IsClean = (curS0Bits == s0Top) && (s0 != 0ULL);
            const uint16_t s1Top = static_cast<uint16_t>(s1 >> 32U);
            const bool notLast = (outByte != handoffByte);
            const uint16_t fp1Thresh = (s0IsClean && (s0Top > s1Top) && notLast) ? s0Top : uint16_t(0U);

            WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
            uint16_t hBits = 0U;
            uint32_t hIdx = 0U;
            SharedReadReduceSprHalf(hBits, hIdx);

            // In-place heap update (s1/s2 directly) + branch-local 3x Vadds -> -5 live registers across merge!
            uint64_t n2 = 0ULL;
            if (__builtin_expect(hBits < fp1Thresh, 1)) {
                FpsBmGenVaddsOff<half>(diffXOff, wNegXOff + gB, qx, repVec);
                FpsBmGenVaddsOff<half>(diffYOff, wNegYOff + gB, qy, repVec);
                FpsBmGenVaddsOff<half>(diffZOff, wNegZOff + gB, qz, repVec);
                FPS_V262_INC(f16Rot4qFp1);
                n2 = (static_cast<uint64_t>(hBits) << 32U) | (static_cast<uint64_t>(hIdx & qMask) << 16U) | 1ULL;
            } else {
                if (__builtin_expect((hBits & 0x7FFFU) >= 0x7C00U || (hBits & 0x8000U) != 0U, 0)) {
                    FPS_V262_INC(f16Rot4qFb);
                    return 1U;
                }
                const uint32_t hXor16 = curPreXor16 ^ (hIdx & qMask);
                if (__builtin_expect((hBits > s0Top) && (hBits >= 0x0400U) && notLast, 1)) {
                    FPS_V262_INC(f16Rot4qFp2);
                    winIdx = (~hXor16) & (FIXED_N - 1U);
                    gB = (winIdx >> qShift) << (qShift + 1U);
                    n2 = s0;
                } else {
                    FPS_V262_INC(f16Rot4qSlow);
                    const uint64_t s0Checked = s0 | static_cast<uint64_t>(s0IsClean);
                    uint64_t kCur = (hBits >= 0x0400U)
                        ? ((static_cast<uint64_t>(hBits) << 32U) | (static_cast<uint64_t>(hXor16) << 16U) | 1ULL)
                        : 0ULL;
                    uint64_t bestKey = (kCur > s0Checked) ? kCur : s0Checked;
                    n2 = (kCur > s0Checked) ? s0Checked : kCur;
                    bool knownDirty = (bestKey == s0Checked) && (s0Checked != 0ULL) && ((s0Checked & 1ULL) == 0ULL);
                    while ((bestKey > 0ULL) && ((bestKey & 1ULL) == 0ULL)) {
                        const uint32_t candIdx = (~static_cast<uint32_t>(bestKey >> 16U)) & (FIXED_N - 1U);
                        if (!knownDirty) {
                            const uint16_t candTop = static_cast<uint16_t>(bestKey >> 32U);
                            if (FpsRawLoadUbU16(minDistOff + (candIdx << 1U)) == candTop) {
                                bestKey |= 1ULL;
                                break;
                            }
                        }
                        knownDirty = false;
                        const uint32_t gDirty = (candIdx >> qShift) & 3U;
                        FpsBmGenVcmaxOff<half>(pairsOff, minDistOff + (gDirty << (qShift + 1U)), qBlocks);
                        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
                        const uint32_t dirtyPreX = static_cast<uint32_t>(static_cast<uint16_t>(~(gDirty << qShift)));
                        uint64_t m0k = s1;
                        if (n2 > s1) { m0k = n2; }
                        else if (n2 > s2) { s1 = n2; }
                        else { s1 = s2; s2 = n2; }
                        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
                        uint16_t dBits = 0U;
                        uint32_t dIdx = 0U;
                        SharedReadReduceSprHalf(dBits, dIdx);
                        FPS_V262_INC(f16Rot4qRescan);
                        if (__builtin_expect((dBits & 0x7FFFU) >= 0x7C00U || (dBits & 0x8000U) != 0U, 0)) {
                            FPS_V262_INC(f16Rot4qFb);
                            return 1U;
                        }
                        kCur = (dBits >= 0x0400U)
                            ? ((static_cast<uint64_t>(dBits) << 32U) | (static_cast<uint64_t>(dirtyPreX ^ (dIdx & qMask)) << 16U) | 1ULL)
                            : 0ULL;
                        bestKey = (kCur > m0k) ? kCur : m0k;
                        n2      = (kCur > m0k) ? m0k : kCur;
                    }
                    if (__builtin_expect(bestKey == 0ULL, 0)) {
                        FPS_V262_INC(f16Rot4qFb);
                        return 1U;
                    }
                    if (!notLast) {
                        const uint16_t topBits = static_cast<uint16_t>(bestKey >> 32U);
                        FpsBmM1StoreUbU32(handoffOff, static_cast<uint32_t>(topBits));
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
                        AscendC::PreLoadImpl(reinterpret_cast<void*>(&FpsFastHalfCompact128Leaf<FIXED_N>), static_cast<int64_t>(4));
#endif
                        FPS_V262_INC(f16Rot4qHandoff);
                        return 2U;
                    }
                    winIdx = (~static_cast<uint32_t>(bestKey >> 16U)) & (FIXED_N - 1U);
                    gB = (winIdx >> qShift) << (qShift + 1U);
                    s1 &= ~1ULL; s2 &= ~1ULL; n2 &= ~1ULL;
                }
                half ex, ey, ez;
                FpsBmGenLoadPt3Off<half>(rawAoSOff, winIdx, ex, ey, ez);
                FpsBmGenVaddsOff<half>(diffXOff, wNegXOff + gB, ex, repVec);
                FpsBmGenVaddsOff<half>(diffYOff, wNegYOff + gB, ey, repVec);
                FpsBmGenVaddsOff<half>(diffZOff, wNegZOff + gB, ez, repVec);
            }

            // Shared compile-time-constant PIPE_V tail (qx/qy/qz already dead before merge!).
            FpsBmGenVmulOff<half>(sqXOff, diffXOff, diffXOff, repVec);
            FpsBmGenVmulOff<half>(sqYOff, diffYOff, diffYOff, repVec);
            FpsBmGenVmulOff<half>(sqZOff, diffZOff, diffZOff, repVec);
            FpsBmGenVaddOff<half>(diffXOff, sqXOff, sqYOff, repAdd);
            FpsBmGenVaddOff<half>(sqXOff, diffXOff, sqZOff, repAdd);
            const uint32_t mb0P   = minDistOff + gB;
            const uint32_t loReps = gB >> 8U;
            const uint32_t hiReps = static_cast<uint32_t>(rep1) - loReps;
            FpsBmGenVminOff<half>(mb0P, mb0P, sqXOff, static_cast<uint8_t>(hiReps));
            if (loReps != 0U) {
                FpsBmGenVminOff<half>(minDistOff, minDistOff, sqXOff + (hiReps << 8U), static_cast<uint8_t>(loReps));
            }
            SetFlag<HardEvent::V_S>(static_cast<event_t>(1));
            if constexpr (rep1 < 16U) {
                FpsBmDupHalfBitsOff(padMb1Off, 0x0000U, static_cast<uint8_t>(16U - rep1));
            }
            FpsBmGenVcmaxOff<half>(pairsOff, mb0P, qBlocks);
            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));

            if (__builtin_expect((n2 & 1ULL) != 0ULL, 1)) {
                const uint16_t hb = static_cast<uint16_t>(n2 >> 32U);
                const uint32_t hi = static_cast<uint32_t>(n2 >> 16U) & qMask;
                n2 = (hb >= 0x0400U)
                    ? ((static_cast<uint64_t>(hb) << 32U) | (static_cast<uint64_t>(curPreXor16 ^ hi) << 16U))
                    : 0ULL;
            }
            FpsBmM1StoreUbU32(outByte, winIdx);
            curPreXor16 = static_cast<uint32_t>(static_cast<uint16_t>(~((winIdx >> qShift) << qShift)));
            uint64_t m0 = s1, m1 = s2, m2 = n2;
            if (n2 > s1) { m0 = n2; m1 = s1; m2 = s2; }
            else if (n2 > s2) { m1 = n2; m2 = s2; }
            s0 = m0; s1 = m1; s2 = m2;
        }
    }
    return 0U;
}

// V258 FP16 Part 2B: 100%-Bit-Exact 128x128 FP16 Compact-128 Leaf (P0-2 + P0-3 FIXED: 0 WAW race, 0 TBAA, 0 B16 spills!)
template <uint32_t FIXED_N>
__aicore__
#if defined(__clang__)
__attribute__((noinline, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, aligned(128)))
#else
__attribute__((noinline))
#endif
uint32_t FpsFastHalfCompact128Leaf(uint32_t npoint, uint32_t rCmp)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    // PERMANENT C220 LAW #2: Explicitly set MASK_NORM + 128 half lanes at leaf entry!
    FpsBmGenSetMask128Norm();
    constexpr uint8_t rep1 = static_cast<uint8_t>(FIXED_N >> 7U); // 4, 8, or 16

    // PRESERVED Phase-1 UB regions (100% UNTOUCHED!):
    constexpr uint32_t negXOff     = 0x00000U; // MB0 (4 KiB)
    constexpr uint32_t negYOff     = 0x01000U; // MB0 (4 KiB)
    constexpr uint32_t minDistOff  = 0x02000U; // MB0 (4 KiB)
    constexpr uint32_t outIdxOff   = 0x1F000U; // MB1 (1 KiB)
    constexpr uint32_t negZOff     = 0x22200U; // MB2 (4 KiB)
    constexpr uint32_t rawAoSOff   = 0x23200U; // MB2 (12 KiB -> 0x261FF)

    // 100%-Disjoint 3-MB + Global-4-BG 0.00%-CFLT Compact-128 Scratch Map (static_assert verified!):
    constexpr uint32_t dMatOff     = 0x04000U; // MB0 BG0 (32 KiB: 0x04000..0x0BFFF -> 128x128 half!)
    constexpr uint32_t qBrcbXOff   = 0x0C100U; // MB0 BG1 (4 KiB: 0x0C100..0x0D0FF; BG1 != x BG0!)
    constexpr uint32_t qBrcbYOff   = 0x0D200U; // MB0 BG2 (4 KiB: 0x0D200..0x0E1FF; BG2 != y BG1!)
    constexpr uint32_t pairsOff    = 0x0E800U; // MB0 BG0 (512 B, Vcmax_h(1) dst!)

    constexpr uint32_t diff128Off  = 0x10100U; // MB1 BG1 (32 KiB: 0x10100..0x180FF)
    constexpr uint32_t qBrcbZOff   = 0x18300U; // MB1 BG3 (4 KiB: 0x18300..0x192FF)
    constexpr uint32_t tmpMinAOff  = 0x1A000U; // MB1 BG0 (4 KiB: 0x1A000..0x1AFFF)
    constexpr uint32_t tmpMinBOff  = 0x1B000U; // MB1 BG0 (4 KiB: 0x1B000..0x1BFFF; A^B == 0x1000U!)
    constexpr uint32_t maskAOff    = 0x1C000U; // MB1 BG0 (256 B)
    constexpr uint32_t maskBOff    = 0x1C100U; // MB1 BG1 (256 B; A^B == 0x100U!)
    constexpr uint32_t origIdxOff  = 0x1CA00U; // V263: MB1 BG2 (512 B: 0x1CA00..0x1CBFF, 0 MB0 dMat clash!)
    constexpr uint32_t minDist128A = 0x1D100U; // MB1 BG1 (256 B)
    constexpr uint32_t scratchOff  = 0x1E000U; // MB1 BG0 (256 B)

    constexpr uint32_t xyz128Off   = 0x20000U; // MB2 BG0..2 (768 B: x@BG0, y@BG1, z@BG2)
    constexpr uint32_t minDist128B = 0x20900U; // MB2 BG1 (256 B)
    constexpr uint32_t sqTmp128Off = 0x26A00U; // MB2 BG2 (32 KiB)

    static_assert(minDistOff + 4096U <= dMatOff && dMatOff + 32768U <= qBrcbXOff &&
                  qBrcbXOff + 4096U <= qBrcbYOff && qBrcbYOff + 4096U <= pairsOff &&
                  pairsOff + 512U <= 0x10000U, "C128 MB0");
    static_assert(diff128Off + 32768U <= qBrcbZOff && qBrcbZOff + 4096U <= tmpMinAOff &&
                  (tmpMinAOff ^ tmpMinBOff) == 0x1000U && tmpMinBOff + 4096U <= maskAOff &&
                  (maskAOff ^ maskBOff) == 0x100U && maskBOff + 256U <= origIdxOff &&
                  origIdxOff + 512U <= minDist128A && minDist128A + 256U <= scratchOff &&
                  scratchOff + 256U <= outIdxOff, "C128 MB1");
    static_assert(xyz128Off + 768U <= minDist128B && minDist128B + 256U <= negZOff &&
                  rawAoSOff + 12288U <= sqTmp128Off && sqTmp128Off + 32768U <= 194560U, "C128 MB2");
    static_assert((diff128Off >> 16) != (xyz128Off >> 16) && (diff128Off >> 16) != (qBrcbXOff >> 16) &&
                  (dMatOff >> 16) != (diff128Off >> 16) && (sqTmp128Off >> 16) != (diff128Off >> 16) &&
                  (dMatOff >> 16) != (sqTmp128Off >> 16) && (minDist128A >> 16) != (minDist128B >> 16) &&
                  (((dMatOff >> 8U) & 3U) == 0U) && (((diff128Off >> 8U) & 3U) == 1U) &&
                  (((sqTmp128Off >> 8U) & 3U) == 2U) && (((minDist128A >> 8U) & 3U) == 1U) &&
                  (((minDist128B >> 8U) & 3U) == 1U), "C128 3-MB+4BG 0-CFLT");

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = 16ULL;
#endif

    const uint32_t topBits = FpsRawLoadUbU32(scratchOff);
    if (__builtin_expect(topBits < 0x0400U || topBits >= 0x7C00U, 0)) {
        FPS_V259_INC(fp16C128Res); FPS_V258_INC(fp16C128Res);
        return rCmp + 1U;
    }

    // P0-2 FIX: Zero `origIdxOff` (512 B = 2 reps) BEFORE Step-1 binary search so Step-1's WaitFlag<V_S> drains PIPE_V
    //           strictly BEFORE PIPE_S `FpsBmV245DecodeMaskToOrig64` writes `origIdxOff` (0 WAW race)!
    FpsBmDupHalfBitsOff(origIdxOff, 0x0000U, 2U);

    // Step 1: Adaptive 6-Step Binary Search over uint16 half bits (bare-metal vcmpvs_ge -> 0 B16 spills!)
    constexpr uint32_t kSpanBits = (FIXED_N == 2048U) ? 0x0500U : ((FIXED_N == 1024U) ? 0x0680U : 0x0700U);
    constexpr uint32_t kSpanHi   = (FIXED_N == 1024U) ? 0x0100U : 0x0000U;
    constexpr uint32_t kTargetLo = (FIXED_N == 2048U) ? 118U    : ((FIXED_N == 1024U) ? 112U : 100U);
    const uint32_t remRounds = npoint - 1U - rCmp;
    uint32_t lo = (topBits > (0x0400U + kSpanBits)) ? (topBits - kSpanBits) : 0x0400U;
    uint32_t hi = (topBits > (0x0400U + kSpanHi))   ? (topBits - kSpanHi)   : topBits;
    if (hi <= lo) { hi = topBits; }
    uint32_t bestThr = 0U;
    uint32_t bestCnt = 0U;
    uint32_t curMaskOff = maskAOff;
    uint32_t curMinDst  = tmpMinAOff;

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t step = 0U; step < 6U; ++step) {
        const uint32_t mid = (lo + hi) >> 1U;
        FpsBmDupHalfBitsOff(curMinDst, 0x0000U, 1U);
        const half thH = FpsBmV258BitsToHalfViaUb(scratchOff, static_cast<uint16_t>(mid));
        FpsBmFnVcmpvsGeHalfOff(curMaskOff, minDistOff, thH, rep1);
        VecBarrier();
        const uint32_t nAct = FpsBmV257CountMaskViaVreduceHalf<FIXED_N>(curMinDst, minDistOff, curMaskOff);
        if ((step == 0U) && (nAct < kTargetLo)) {
            const uint32_t wideSpan = kSpanBits * 3U;
            lo = (topBits > (0x0400U + wideSpan)) ? (topBits - wideSpan) : 0x0400U;
        }
        if (nAct > 128U) {
            lo = mid + 1U;
        } else {
            if ((nAct > bestCnt) && (nAct > 0U)) {
                bestCnt = nAct;
                bestThr = mid;
                curMaskOff ^= 0x100U;
                curMinDst  ^= 0x1000U;
            }
            hi = (mid > 0x0400U) ? (mid - 1U) : 0x0400U;
            if (nAct >= kTargetLo) {
                break;
            }
        }
    }
    if (__builtin_expect((bestThr == 0U) || (bestCnt < remRounds) || (bestCnt > 128U), 0)) {
        FPS_V259_INC(fp16C128Res); FPS_V258_INC(fp16C128Res);
        return rCmp + 1U;
    }
    const uint32_t bestMaskOff = curMaskOff ^ 0x100U;
    const uint32_t bestMinDst  = curMinDst  ^ 0x1000U;

    // Step 2: Compact -x, -y, -z (`<= 128` halfs each, zero-padded to 128) + copy `minDist128A` (256 B)!
    FpsBmDupHalfBitsOff(xyz128Off, 0x0000U, 3U);
    VecBarrier();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(FIXED_N));
#endif
    FpsBmV257ReduceHalfTo128Off<FIXED_N>(xyz128Off,        negXOff, bestMaskOff);
    FpsBmV257ReduceHalfTo128Off<FIXED_N>(xyz128Off + 256U, negYOff, bestMaskOff);
    FpsBmV257ReduceHalfTo128Off<FIXED_N>(xyz128Off + 512U, negZOff, bestMaskOff);
    FpsBmGenSetMask128Norm();
    VecBarrier();

    // V263 Step 3: Dynamic-Row (`dRows = max(16, bestCnt)`) 0-CFLT Bare-Metal FP16 dMat!
    const uint8_t dRows     = (bestCnt < 16U) ? uint8_t(16U) : static_cast<uint8_t>(bestCnt);
    const uint8_t vbrcbReps = static_cast<uint8_t>((static_cast<uint32_t>(dRows) + 7U) >> 3U);
    FPS_V263_ADD(f16C128DynRows, dRows);
    FpsBmV262VbrcbHalf(qBrcbXOff, xyz128Off,        vbrcbReps);
    FpsBmV262VbrcbHalf(qBrcbYOff, xyz128Off + 256U, vbrcbReps);
    FpsBmV262VbrcbHalf(qBrcbZOff, xyz128Off + 512U, vbrcbReps);
    VecBarrier();

    FpsBmV263VsubMat128xNHalf(diff128Off, xyz128Off,        qBrcbXOff, dRows);
    FpsBmGenVmulOff<half>(dMatOff,     diff128Off, diff128Off, dRows);
    FpsBmV263VsubMat128xNHalf(diff128Off, xyz128Off + 256U, qBrcbYOff, dRows);
    FpsBmGenVmulOff<half>(sqTmp128Off, diff128Off, diff128Off, dRows);
    FpsBmGenVaddOff<half>(diff128Off,  dMatOff,    sqTmp128Off, dRows);
    FpsBmV263VsubMat128xNHalf(dMatOff,    xyz128Off + 512U, qBrcbZOff, dRows);
    FpsBmGenVmulOff<half>(sqTmp128Off, dMatOff,    dMatOff,     dRows);
    FpsBmGenVaddOff<half>(dMatOff,     diff128Off, sqTmp128Off, dRows);
    VecBarrier();
    FPS_V262_INC(f16C128BmStep3);

    // V262A-W2 Step 4: Direct bestMinDst [MB1] -> 16-BG Pad + 8B-Aligned 2x-Unroll StoreUbU64 (0-BAR, constant PadA/PadB!)
    constexpr uint32_t minDist128PadA = 0x10400U; // MB1 BG0..3 (4 KiB inside dead diff128Off!)
    constexpr uint32_t minDist128PadB = 0x26C00U; // MB2 BG0..3 (4 KiB inside dead sqTmp128Off!)
    static_assert((minDist128PadA ^ minDist128PadB) == 0x36800U &&
                  (((minDist128PadA >> 8U) & 3U) == 0U) && (((minDist128PadB >> 8U) & 3U) == 0U), "V261 C128 0-BAR pads");
    (void)minDist128A;
    const uint32_t startOutByte = outIdxOff + ((rCmp + 1U) << 2U);
    const uint32_t lastOutByte  = outIdxOff + ((npoint - 1U) << 2U);
    const uint16_t thrU16       = static_cast<uint16_t>(bestThr);
    uint32_t outByte = startOutByte;
    const bool needPeel = ((startOutByte & 4U) != 0U);
    if (__builtin_expect(needPeel, 1)) {
        // Odd start (rCmp+1 = 41 / 97 -> 4 mod 8): copy bestMinDst [MB1] -> PadB [MB2] (0 same-MB RW CFLT!)
        FpsBmV261Copy16BgHalf(minDist128PadB, bestMinDst);
        FpsBmGenVcmaxOff<half>(pairsOff, minDist128PadB, 1);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    } else {
        // Even start (rare general K via _1): copy bestMinDst [MB1] -> PadB [MB2] -> PadA [MB1] (0 same-MB RW CFLT!)
        FpsBmV261Copy16BgHalf(minDist128PadB, bestMinDst);
        VecBarrier();
        FpsBmV261Copy16BgHalf(minDist128PadA, minDist128PadB);
        FpsBmGenVcmaxOff<half>(pairsOff, minDist128PadA, 1);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    }
    constexpr uint32_t kMaskWords = FIXED_N >> 6U; // 8, 16, or 32
    FpsBmV245DecodeMaskToOrig64<kMaskWords>(origIdxOff, bestMaskOff);

    if (__builtin_expect(needPeel, 1)) {
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint16_t maxBits = 0U;
        uint32_t winIdx  = 0U;
        SharedReadReduceSprHalf(maxBits, winIdx);
        if (__builtin_expect((maxBits < thrU16) || (maxBits >= 0x7C00U), 0)) {
            FPS_V259_INC(fp16C128Res); FPS_V258_INC(fp16C128Res);
            return (outByte - outIdxOff) >> 2U;
        }
        const uint32_t localWin = winIdx & 127U;
        if (__builtin_expect(outByte != lastOutByte, 1)) {
            FpsBmV261Vmin16NoBarHalf(minDist128PadA, minDist128PadB, dMatOff, localWin);
            FpsBmGenVcmaxOff<half>(pairsOff, minDist128PadA, 1);
            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        }
        FpsBmM1StoreUbU32(outByte, FpsRawLoadUbU32(origIdxOff + (localWin << 2U)));
        outByte += 4U;
    }

    // Main 8B-aligned 2x-unroll StoreUbU64 loop (outByte % 8 == 0, curSrc ALWAYS == PadA at top!):
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (; (outByte + 4U) <= lastOutByte; outByte += 8U) {
        // Even round (PadA -> PadB)
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint16_t maxE = 0U;
        uint32_t winE = 0U;
        SharedReadReduceSprHalf(maxE, winE);
        if (__builtin_expect((maxE < thrU16) || (maxE >= 0x7C00U), 0)) {
            FPS_V259_INC(fp16C128Res); FPS_V258_INC(fp16C128Res);
            return (outByte - outIdxOff) >> 2U;
        }
        const uint32_t locE = winE & 127U;
        FpsBmV261Vmin16NoBarHalf(minDist128PadB, minDist128PadA, dMatOff, locE);
        FpsBmGenVcmaxOff<half>(pairsOff, minDist128PadB, 1);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        const uint32_t origE = FpsRawLoadUbU32(origIdxOff + (locE << 2U));

        // Odd round (PadB -> PadA)
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint16_t maxO = 0U;
        uint32_t winO = 0U;
        SharedReadReduceSprHalf(maxO, winO);
        if (__builtin_expect((maxO < thrU16) || (maxO >= 0x7C00U), 0)) {
            FpsBmM1StoreUbU32(outByte, origE);
            FPS_V259_INC(fp16C128Res); FPS_V258_INC(fp16C128Res);
            return ((outByte + 4U) - outIdxOff) >> 2U;
        }
        const uint32_t locO = winO & 127U;
        if (__builtin_expect((outByte + 4U) != lastOutByte, 1)) {
            FpsBmV261Vmin16NoBarHalf(minDist128PadA, minDist128PadB, dMatOff, locO);
            FpsBmGenVcmaxOff<half>(pairsOff, minDist128PadA, 1);
            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        }
        const uint32_t origO = FpsRawLoadUbU32(origIdxOff + (locO << 2U));
        FpsBmM1StoreUbU64(outByte, (static_cast<uint64_t>(origO) << 32U) | static_cast<uint64_t>(origE));
        FPS_V262_INC(f16C128U64Pairs);
    }
    if (__builtin_expect(outByte == lastOutByte, 0)) {
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint16_t maxL = 0U;
        uint32_t winL = 0U;
        SharedReadReduceSprHalf(maxL, winL);
        if (__builtin_expect((maxL < thrU16) || (maxL >= 0x7C00U), 0)) {
            FPS_V259_INC(fp16C128Res); FPS_V258_INC(fp16C128Res);
            return (outByte - outIdxOff) >> 2U;
        }
        FpsBmM1StoreUbU32(outByte, FpsRawLoadUbU32(origIdxOff + ((winL & 127U) << 2U)));
    }
    FPS_V261_INC(f16NoBarC128);
    FPS_V259_INC(fp16C128Hits); FPS_V258_INC(fp16C128Hits);
    return 0U;
}

// V258 FP16 Part 2C: Zero-Cliff In-UB Resume Tail (`minDist/negX/negY/negZ/rawAoS` 100% preserved -> NO restart from r=0!)
template <uint32_t FIXED_N>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold))
#elif defined(__GNUC__)
__attribute__((noinline, cold))
#else
__attribute__((noinline))
#endif
uint32_t FpsFastHalfResumeTailCold(uint32_t npoint, uint32_t rCmp, uint32_t rStop)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    FpsBmGenSetMask128Norm();
    constexpr uint8_t rep1   = static_cast<uint8_t>(FIXED_N >> 7U);
    constexpr uint8_t repVec = (rep1 < 8U) ? uint8_t(8U) : rep1;
    constexpr uint8_t repAdd = 16U;

    constexpr uint32_t negXOff    = 0x00000U;
    constexpr uint32_t negYOff    = 0x01000U;
    constexpr uint32_t minDistOff = 0x02000U;
    constexpr uint32_t sqZOff     = 0x03000U;
    constexpr uint32_t diffXOff   = 0x10300U;
    constexpr uint32_t diffYOff   = 0x11500U;
    constexpr uint32_t diffZOff   = 0x12700U;
    constexpr uint32_t pairsOff   = 0x1E200U;
    constexpr uint32_t outIdxOff  = 0x1F000U;
    constexpr uint32_t sqXOff     = 0x20100U;
    constexpr uint32_t sqYOff     = 0x21200U;
    constexpr uint32_t negZOff    = 0x22200U;
    constexpr uint32_t rawAoSOff  = 0x23200U;

    if constexpr (repVec < repAdd) {
        const uint8_t padSq = static_cast<uint8_t>(repAdd - repVec);
        const uint32_t padOff = static_cast<uint32_t>(repVec) << 8U;
        FpsBmDupHalfBitsOff(sqXOff + padOff, 0x0000U, padSq);
        FpsBmDupHalfBitsOff(sqYOff + padOff, 0x0000U, padSq);
        FpsBmDupHalfBitsOff(sqZOff + padOff, 0x0000U, padSq);
        VecBarrier();
    }

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = rCmp + 1U; r < rStop; ++r) {
        const uint32_t ptIdx = FpsRawLoadUbU32(outIdxOff + (r << 2U));
        half qx, qy, qz;
        FpsBmGenLoadPt3Off<half>(rawAoSOff, ptIdx, qx, qy, qz);
        FpsBmGenVaddsOff<half>(diffXOff, negXOff, qx, repVec);
        FpsBmGenVaddsOff<half>(diffYOff, negYOff, qy, repVec);
        FpsBmGenVaddsOff<half>(diffZOff, negZOff, qz, repVec);
        FpsBmGenVmulOff<half>(sqXOff, diffXOff, diffXOff, repVec);
        FpsBmGenVmulOff<half>(sqYOff, diffYOff, diffYOff, repVec);
        FpsBmGenVmulOff<half>(sqZOff, diffZOff, diffZOff, repVec);
        FpsBmGenVaddOff<half>(diffXOff, sqXOff, sqYOff, repAdd);
        FpsBmGenVaddOff<half>(sqXOff, diffXOff, sqZOff, repAdd);
        FpsBmGenVminOff<half>(minDistOff, minDistOff, sqXOff, repAdd);
    }
    const uint32_t lastR = npoint - 1U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = rStop; r <= lastR; ++r) {
        FpsBmGenVcmaxOff<half>(pairsOff, minDistOff, static_cast<int32_t>(rep1));
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint16_t b16 = 0U;
        uint32_t wIdx = 0U;
        SharedReadReduceSprHalf(b16, wIdx);
        if (__builtin_expect(IsNotPosNormOrInfHalf(b16), 0)) {
            return 1U;
        }
        const uint32_t ptIdx = wIdx & (FIXED_N - 1U);
        FpsBmM1StoreUbU32(outIdxOff + (r << 2U), ptIdx);
        if (r == lastR) {
            return 0U;
        }
        half qx, qy, qz;
        FpsBmGenLoadPt3Off<half>(rawAoSOff, ptIdx, qx, qy, qz);
        FpsBmGenVaddsOff<half>(diffXOff, negXOff, qx, repVec);
        FpsBmGenVaddsOff<half>(diffYOff, negYOff, qy, repVec);
        FpsBmGenVaddsOff<half>(diffZOff, negZOff, qz, repVec);
        FpsBmGenVmulOff<half>(sqXOff, diffXOff, diffXOff, repVec);
        FpsBmGenVmulOff<half>(sqYOff, diffYOff, diffYOff, repVec);
        FpsBmGenVmulOff<half>(sqZOff, diffZOff, diffZOff, repVec);
        FpsBmGenVaddOff<half>(diffXOff, sqXOff, sqYOff, repAdd);
        FpsBmGenVaddOff<half>(sqXOff, diffXOff, sqZOff, repAdd);
        FpsBmGenVminOff<half>(minDistOff, minDistOff, sqXOff, repAdd);
    }
    return 0U;
}


template <uint32_t FIXED_N>
__aicore__ inline __attribute__((always_inline)) void FpsFastHalf2WayPrologueInlineFlat(
    const __gm__ half* ptH)
{
    constexpr uint32_t negXOff      = 0x00000U;
    constexpr uint32_t negYOff      = 0x01000U;
    constexpr uint32_t sqZOff       = 0x03000U;
    constexpr uint32_t patOff       = 0x14000U;
    constexpr uint32_t sqXOff       = 0x20100U;
    constexpr uint32_t negZOff      = 0x22200U;
    constexpr uint32_t rawAoSOff    = 0x23200U;
    (void)sqZOff; (void)sqXOff;

    constexpr uint32_t halfN        = FIXED_N >> 1U;
    constexpr uint32_t halfAoSElems = halfN * 3U;
    constexpr uint32_t halfRawBytes = halfAoSElems * 2U;
    constexpr uint32_t halfOutBytes = halfN * 2U;
    constexpr uint8_t  rep1         = static_cast<uint8_t>(FIXED_N >> 7U);

    FpsBmCopyGmToUb32B<half>(rawAoSOff, ptH, halfAoSElems);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    FpsBmCopyGmToUb32B<half>(rawAoSOff + halfRawBytes, ptH + halfAoSElems, halfAoSElems);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
    SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(1));

    FpsDeferredMinimalSocInitAiv();
    FpsBmHalfBuildPatOffV263<halfN>(patOff);
    FpsBmGenSetMask128Norm();
    if constexpr (FIXED_N == 512U) {
        // Straight-line DupHalfBits (NO zp loop, fits 3KiB DMA shadow, covers 4+6+6 diffY/Z[6..7]!):
        FpsBmDupHalfBitsOff(negXOff, 0x0000U, 64U);
        FpsBmDupHalfBitsOff(0x11B00U, 0x0000U, 20U);
        FpsBmDupHalfBitsOff(sqXOff,  0x0000U, 49U);
    } else if constexpr (FIXED_N == 1024U) {
        FpsBmDupHalfBitsOff(sqZOff + 2048U, 0x0000U, 8U);
        FpsBmDupHalfBitsOff(sqXOff + 2048U, 0x0000U, 25U);
    }

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(halfAoSElems));
    auto* const patPtr = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(patOff));
    auto* const raw0   = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(rawAoSOff));
    auto* const raw1   = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(rawAoSOff + halfRawBytes));
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(negXOff)), raw0, patPtr,       1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(negYOff)), raw0, patPtr + 32U, 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(negZOff)), raw0, patPtr + 16U, 1, 1, 0, 8, 0);
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(negXOff + halfOutBytes)), raw1, patPtr,       1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(negYOff + halfOutBytes)), raw1, patPtr + 32U, 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(negZOff + halfOutBytes)), raw1, patPtr + 16U, 1, 1, 0, 8, 0);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
#else
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    FpsBmHalfDeint3Off<halfAoSElems>(negXOff, negYOff, negZOff, rawAoSOff, patOff);
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
    FpsBmHalfDeint3Off<halfAoSElems>(
        negXOff + halfOutBytes, negYOff + halfOutBytes, negZOff + halfOutBytes,
        rawAoSOff + halfRawBytes, patOff);
#endif
    VecBarrier();
    uint32_t np = (static_cast<uint32_t>(negZOff >> 8U) << 20U) |
                  (static_cast<uint32_t>(negYOff >> 8U) << 10U) |
                   static_cast<uint32_t>(negXOff >> 8U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t a = 0U; a < 3U; ++a) {
        const uint32_t o = (np & 0x3FFU) << 8U;
        FpsBmVaddsI16Off(o, o, static_cast<int16_t>(0x8000U), rep1);
        np >>= 10U;
    }
    VecBarrier();
    WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(1));
    FPS_V259_INC(fp16Split2Way);
}

// V259-T3 FP16 Part 2D: Flattened 2-Way Split-Half DMA + Inline Deint/SignFlip + Targeted PreLoad + Fast 32B MTE3!
//   - Collapses 4 cold `-Os` BLs (`Prologue`, `BuildAoSPatternDynamic`, `DeinterleaveAoS3GeneralCore`, `StoreIdxAutoAddr`)!
//   - Overlaps Half-0 `vreducev2(u16)` + `0x8000` sign-flip 100% behind Half-1 MTE2 DMA!
//   - Zero `DupInf(rep1)` (handled by unrolled zero-Vmin Round 0 in ShortKLeaf)!
template <uint32_t FIXED_N>
__aicore__ inline __attribute__((always_inline)) uint32_t FpsFastHalf2WayCore(
    GM_ADDR pointsAddr, uint32_t batchIdx, uint32_t npoint, uint32_t stopR)
{
    constexpr uint32_t negXOff      = 0x00000U;
    constexpr uint32_t negYOff      = 0x01000U;
    constexpr uint32_t sqZOff       = 0x03000U;
    constexpr uint32_t patOff       = 0x14000U;
    constexpr uint32_t sqXOff       = 0x20100U;
    constexpr uint32_t sqYOff       = 0x21200U;
    constexpr uint32_t negZOff      = 0x22200U;
    constexpr uint32_t rawAoSOff    = 0x23200U;

    constexpr uint32_t halfN        = FIXED_N >> 1U;
    constexpr uint32_t halfAoSElems = halfN * 3U;
    constexpr uint32_t halfRawBytes = halfAoSElems * 2U;
    constexpr uint32_t halfOutBytes = halfN * 2U;
    constexpr uint8_t  rep1         = static_cast<uint8_t>(FIXED_N >> 7U);
    constexpr uint8_t  repHalf      = static_cast<uint8_t>(halfN >> 7U);
    constexpr uint8_t  repVec       = (rep1 < 8U) ? uint8_t(8U) : rep1;
    constexpr uint8_t  repAdd       = 16U;

    const __gm__ uint8_t* const ptGm = pointsAddr + static_cast<uint64_t>(batchIdx) * (static_cast<uint64_t>(FIXED_N) * 6ULL);
    if (__builtin_expect((reinterpret_cast<uintptr_t>(ptGm) & 31U) == 0U, 1)) {
        const __gm__ half* const ptH = reinterpret_cast<const __gm__ half*>(ptGm);
        FpsBmCopyGmToUb32B<half>(rawAoSOff, ptH, halfAoSElems);
        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
        SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
        FpsBmCopyGmToUb32B<half>(rawAoSOff + halfRawBytes, ptH + halfAoSElems, halfAoSElems);
        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
        SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(1));
    } else {
        LoadGmAutoAddrU16<0>(rawAoSOff, ptGm, halfAoSElems);
        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
        SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
        LoadGmAutoAddrU16<0>(rawAoSOff + halfRawBytes, ptGm + halfRawBytes, halfAoSElems);
        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
        SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(1));
    }

    // Inside DMA #0 shadow: deferred SOC init + targeted PreLoad(ShortKLeaf) + inline BuildPat<halfN> + zero-pads!
    FpsDeferredMinimalSocInitAiv();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    AscendC::PreLoadImpl(reinterpret_cast<void*>(&FpsFastHalfShortKLeaf<FIXED_N>), static_cast<int64_t>(2));
    AscendC::PreLoadImpl(reinterpret_cast<void*>(&FpsFastHalfCompact128Leaf<FIXED_N>), static_cast<int64_t>(2));
#endif
    FpsBmHalfBuildPatOff<halfN>(patOff);
    FpsBmGenSetMask128Norm();
    if constexpr (rep1 < repVec) {
        constexpr uint8_t padXyz = static_cast<uint8_t>(repVec - rep1);
        constexpr uint32_t padOff = static_cast<uint32_t>(rep1) << 8U;
        FpsBmDupHalfBitsOff(negXOff + padOff, 0x0000U, padXyz);
        FpsBmDupHalfBitsOff(negYOff + padOff, 0x0000U, padXyz);
        FpsBmDupHalfBitsOff(negZOff + padOff, 0x0000U, padXyz);
        FpsBmDupHalfBitsOff(0x11500U + 1536U, 0x0000U, 2U);
        FpsBmDupHalfBitsOff(0x12700U + 1536U, 0x0000U, 2U);
    }
    if constexpr (repVec < repAdd) {
        constexpr uint8_t padSq = static_cast<uint8_t>(repAdd - repVec);
        constexpr uint32_t padOff = static_cast<uint32_t>(repVec) << 8U;
        FpsBmDupHalfBitsOff(sqXOff + ((rep1 < 8U) ? (4U << 8U) : padOff), 0x0000U, (rep1 < 8U) ? uint8_t(12U) : padSq);
        FpsBmDupHalfBitsOff(sqYOff + padOff, 0x0000U, padSq);
        FpsBmDupHalfBitsOff(sqZOff + padOff, 0x0000U, padSq);
    }

    // Overlapped Half-0 Deinterleave + SignFlip (100% hidden behind Half-1 DMA!):
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    FpsBmHalfDeint3Off<halfAoSElems>(negXOff, negYOff, negZOff, rawAoSOff, patOff);
    VecBarrier();
    FpsBmGenSetMask128Norm();
    FpsBmVaddsI16Off(negXOff, negXOff, static_cast<int16_t>(0x8000U), repHalf);
    FpsBmVaddsI16Off(negYOff, negYOff, static_cast<int16_t>(0x8000U), repHalf);
    FpsBmVaddsI16Off(negZOff, negZOff, static_cast<int16_t>(0x8000U), repHalf);

    // Half-1 Deinterleave + SignFlip:
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
    FpsBmHalfDeint3Off<halfAoSElems>(
        negXOff + halfOutBytes, negYOff + halfOutBytes, negZOff + halfOutBytes,
        rawAoSOff + halfRawBytes, patOff);
    VecBarrier();
    FpsBmGenSetMask128Norm();
    FpsBmVaddsI16Off(negXOff + halfOutBytes, negXOff + halfOutBytes, static_cast<int16_t>(0x8000U), repHalf);
    FpsBmVaddsI16Off(negYOff + halfOutBytes, negYOff + halfOutBytes, static_cast<int16_t>(0x8000U), repHalf);
    FpsBmVaddsI16Off(negZOff + halfOutBytes, negZOff + halfOutBytes, static_cast<int16_t>(0x8000U), repHalf);
    VecBarrier();
    WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(1));
    FPS_V259_INC(fp16Split2Way);

    uint32_t st = FpsFastHalfShortKLeaf<FIXED_N>(npoint, stopR);
    if (st == 2U) {
        st = FpsFastHalfCompact128Leaf<FIXED_N>(npoint, stopR);
        if (__builtin_expect(st != 0U, 0)) {
            st = FpsFastHalfResumeTailCold<FIXED_N>(npoint, stopR, st);
        }
    }
    return st;
}

template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, cold, aligned(128)))
#else
__attribute__((noinline))
#endif
bool FpsFastHalfShortKInUb(
    GM_ADDR pointsAddr, GM_ADDR idxAddr, uint32_t batchIdx, uint32_t n, uint32_t npoint)
{
    uint32_t stopR = npoint - 1U;
    if ((n == 512U) && (npoint == 64U)) {
        stopR = 40U;
    } else if ((n == 1024U) && (npoint >= 112U)) {
        stopR = npoint - 32U;
    } else if ((n == 2048U) && (npoint >= 112U)) {
        stopR = npoint - 32U;
    }
    uint32_t st = 1U;
    if (n == 512U) {
        st = FpsFastHalf2WayCore<512U>(pointsAddr, batchIdx, npoint, stopR);
    } else if (n == 1024U) {
        st = FpsFastHalf2WayCore<1024U>(pointsAddr, batchIdx, npoint, stopR);
    } else {
        st = FpsFastHalf2WayCore<2048U>(pointsAddr, batchIdx, npoint, stopR);
    }
    if (__builtin_expect(st != 0U, 0)) {
        FPS_V259_INC(fp16ShortKFb);
        FPS_V258_INC(fp16ShortKFb);
        FPS_V256_INC(fp16ShortKFb);
        PipeBarrier<PIPE_ALL>();
        return false;
    }
    __gm__ int32_t* const outPtr =
        reinterpret_cast<__gm__ int32_t*>(idxAddr) + static_cast<uint64_t>(batchIdx) * npoint;
    FpsFastOutFlushU32(outPtr, 0x1F000U, npoint);
    FPS_V259_INC(fp16ShortKAll);
    FPS_V258_INC(fp16ShortKAll);
    FPS_V256_INC(fp16ShortKHits);
    return true;
}


// Forward declaration of cold general in-UB fallback (defined below):
template <int>
__aicore__ __attribute__((noinline, cold)) void RunGeneralInUbBatchCore(
    bool isHalf, GM_ADDR pointsAddr, GM_ADDR idxAddr, uint32_t batchIdx, uint32_t n, uint32_t npoint);

// ============================================================================
// V261 Mode-B Flat 0/0-Spill Inline Entries (TK=257, 513, 1025, 1537, 769, 1281, 1793, 2048!)
//   - Zero cold tiling GM load, zero middle wrapper, zero `cold` section exile!
// ============================================================================

template <uint32_t FIXED_N, uint32_t FIXED_K>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold))
#elif defined(__GNUC__)
__attribute__((noinline, cold))
#else
__attribute__((noinline))
#endif
void FpsModeBColdGenFbHalf(GM_ADDR pointsAddr, GM_ADDR idxAddr, uint32_t batchIdx)
{
    PipeBarrier<PIPE_ALL>();
    RunGeneralInUbBatchCore<0>(true, pointsAddr, idxAddr, batchIdx, FIXED_N, FIXED_K);
    PipeBarrier<PIPE_ALL>();
}

template <uint32_t FIXED_N, uint32_t FIXED_K>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold))
#elif defined(__GNUC__)
__attribute__((noinline, cold))
#else
__attribute__((noinline))
#endif
void FpsModeBColdGenFbFp32(GM_ADDR pointsAddr, GM_ADDR idxAddr, uint32_t batchIdx)
{
    PipeBarrier<PIPE_ALL>();
    RunGeneralInUbBatchCore<0>(false, pointsAddr, idxAddr, batchIdx, FIXED_N, FIXED_K);
    PipeBarrier<PIPE_ALL>();
}

// Mode-B FP16 MODE=8 (`TK=2049`: N=64, K=16, B==2, flat inline zero-certifier)
template <int = 0>
__aicore__ inline __attribute__((always_inline)) void FpsCase2ZeroCertHalfModeB(
    GM_ADDR pointsAddr, GM_ADDR idxAddr)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint32_t batchIdx = FastModeBatchIdx();
    const uintptr_t unalignedBits =
        (reinterpret_cast<uintptr_t>(pointsAddr) | reinterpret_cast<uintptr_t>(idxAddr)) & 31U;
    if (__builtin_expect(unalignedBits != 0U, 0)) {
        FpsModeBColdGenFbHalf<64U, 16U>(pointsAddr, idxAddr, batchIdx);
        return;
    }

    constexpr uint32_t outZeroOff = 0x00000U;
    constexpr uint32_t redOff     = 0x00200U;
    constexpr uint32_t rawOff     = 0x1C000U;
    constexpr uint32_t absOff     = 0x20000U;

    const __gm__ half* const ptH =
        reinterpret_cast<const __gm__ half*>(pointsAddr) + static_cast<uint64_t>(batchIdx) * 192ULL;
    __gm__ int32_t* const outPtr =
        reinterpret_cast<__gm__ int32_t*>(idxAddr) + (static_cast<uint64_t>(batchIdx) << 4U);
    FpsBmCopyGmToUb32B<half>(rawOff, ptH, 192U);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));

    FpsDeferredMinimalSocInitAiv();
    FpsBmDupHalf64ZeroOff(rawOff + 384U);
    FpsBmDupHalfBitsOff(outZeroOff, 0x0000U, 1U);
    SyncEvent0<HardEvent::V_MTE3>();
    FpsBmCopyUbToGm32B<int32_t>(outPtr, outZeroOff, 16U);

    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    FpsBmGenVabsHalfOff(absOff, rawOff, 2U);
    VecBarrier();
    FpsBmGenVcmaxOff<half>(redOff, absOff, 2);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
    uint16_t maxAbs16 = 0U;
    uint32_t maxAbsIdx = 0U;
    SharedReadReduceSprHalf(maxAbs16, maxAbsIdx);
    if (__builtin_expect(maxAbs16 > 0x016AU, 0)) {
        FPS_V262_INC(modeB_c2f16Fb);
        FpsModeBColdGenFbHalf<64U, 16U>(pointsAddr, idxAddr, batchIdx);
        return;
    }
    FPS_V262_INC(modeB_c2f16Zero);
    FPS_V261_INC(modeB_f16Flat);
    FPS_V259_INC(fp16C2ZeroHits);
    FPS_V258_INC(fp16C2ZeroHits);
    FPS_V256_INC(fp16SmallHits);
}

// Mode-B FP16 MODE=1 (`TK=257`: N=64, K=16, 0/0-spill vbrcb, 0-BAR Vmin16NoBarHalf64)
template <int = 0>
__aicore__ inline __attribute__((always_inline)) void FpsSmallHalfMatrixK16ModeB(
    GM_ADDR pointsAddr, GM_ADDR idxAddr)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint32_t batchIdx = FastModeBatchIdx();
    const uintptr_t unalignedBits =
        (reinterpret_cast<uintptr_t>(pointsAddr) | reinterpret_cast<uintptr_t>(idxAddr)) & 31U;
    if (__builtin_expect(unalignedBits != 0U, 0)) {
        goto cold_fb_257;
    }

    {
        // 3-MB 0.00%-CFLT 128-Lane Matrix UB Map (contiguous 384B xyOff -> single vbrcb(24U) + constant +0x2100 sx/sy/sz!):
        constexpr uint32_t outIdxOff  = 0x00200U; // MB0 (64 B)
        constexpr uint32_t xyOff      = 0x00800U; // MB0 BG0 (384 B contiguous: x@0x800, y@0x880, z@0x900!)
        constexpr uint32_t rawOff     = 0x00A00U; // MB0 BG2 (512 B: [0..383] MTE2, [384..511] tail! 100% disjoint from MB1/MB2!)
        constexpr uint32_t dmatOff    = 0x06000U; // MB0 BG0 (8 KiB: 0x06000..0x07FFF)
        constexpr uint32_t minAOff    = 0x0A000U; // MB0 BG0 (4 KiB = 16 BG copies)

        constexpr uint32_t diffXOff   = 0x10300U; // MB1 BG3 (diffX/Y/Z @ +0x2100 stride: 98 blks 0x10300..0x164FF!)
        constexpr uint32_t dBiasOff   = 0x16800U; // MB1 BG0 (8 KiB: 0x16800..0x187FF)
        constexpr uint32_t redOff     = 0x1C800U; // MB1 BG0 (64 B)

        constexpr uint32_t sxOff      = 0x20000U; // MB2 BG0 (8 KiB: 0x20000..0x21FFF)
        constexpr uint32_t syOff      = 0x22100U; // MB2 BG1 (8 KiB: 0x22100..0x240FF, +0x2100!)
        constexpr uint32_t szOff      = 0x24200U; // MB2 BG2 (8 KiB: 0x24200..0x261FF, +0x2100!)
        constexpr uint32_t patternOff = 0x26200U; // MB2 BG2 (256 B: 100% disjoint from MB0 MTE2 & MB1 DupZero!)
        constexpr uint32_t qOff       = 0x28300U; // MB2 BG3 (6 KiB: 3 x 2048 B)
        constexpr uint32_t minBOff    = 0x2D000U; // MB2 BG0 (4 KiB = 16 BG copies)

        static_assert(xyOff + 384U <= rawOff && rawOff + 512U <= dmatOff &&
                      dmatOff + 8192U <= minAOff && minAOff + 4096U <= 0x10000U, "B3 _257 MB0");
        static_assert(diffXOff + 98U * 256U <= dBiasOff && dBiasOff + 8192U <= redOff &&
                      redOff + 64U <= 0x20000U, "B3 _257 MB1");
        static_assert(sxOff + 98U * 256U == patternOff && patternOff + 256U <= qOff &&
                      sxOff + 8192U <= syOff && syOff + 8192U <= szOff &&
                      qOff + 6144U <= minBOff && minBOff + 4096U <= 194560U, "B3 _257 MB2");
        static_assert(((minAOff >> 8U) & 3U) == 0U && ((minBOff >> 8U) & 3U) == 0U &&
                      ((dBiasOff >> 8U) & 3U) == 0U && ((sxOff >> 8U) & 3U) == 0U &&
                      ((syOff >> 8U) & 3U) == 1U && ((szOff >> 8U) & 3U) == 2U &&
                      ((diffXOff >> 8U) & 3U) == 3U && ((dmatOff >> 8U) & 3U) == 0U, "B3 _257 4-BG");

        const __gm__ half* const ptH =
            reinterpret_cast<const __gm__ half*>(pointsAddr) + static_cast<uint64_t>(batchIdx) * 192ULL;
        FpsBmCopyGmToUb32B<half>(rawOff, ptH, 192U);
        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));

        // V286 B3: 100% 3-MB-DISJOINT MTE2 shadow!
        //   MTE2 -> MB0 (rawOff) | BuildPat<64U> -> MB2 (patternOff) | DupZero(34U) -> MB1 (both Vmul98 gaps!)
        //   ZERO bank contention with live MTE2 DMA (kills +181ns contention!) AND ZERO extra loop!
        FpsDeferredMinimalSocInitAiv();
        FpsBmHalfBuildPatOffV263<64U>(patternOff);
        FpsBmDupHalfBitsOff(diffXOff + 0x2000U, 0x0000U, 34U);

        // Post-MTE2: 1-cycle raw tail zero + Deint3 under SINGLE VecBarrier, then Vabs(2)->vbrcb(24)->Vcmax(2) (DELETES BAR #2!)
        WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
        FpsBmDupHalfBitsOff(rawOff + 384U, 0x0000U, 1U);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
        set_mask_count();
        set_vector_mask(0ULL, 192ULL);
        auto* const rawPtr = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(rawOff));
        auto* const patPtr = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(patternOff));
        uint32_t pPack = 0x102000U;
#pragma clang loop unroll(disable)
        for (uint32_t a = 0U; a < 3U; ++a) {
            vreducev2(
                reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(xyOff + (a << 7U))),
                rawPtr, patPtr + (pPack & 0xFFU), 1, 1, 0, 8, 0);
            pPack >>= 8U;
        }
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
#else
        FpsBmHalfDeint3Off<192U>(xyOff, xyOff + 128U, xyOff + 256U, rawOff, patternOff);
#endif
        VecBarrier();

        FpsBmGenVabsHalfOff(sxOff, rawOff, 2U);
        FpsBmV262VbrcbHalf(qOff, xyOff, 24U); // 24c >= 16c RAW before Vcmax(sxOff)!
        FpsBmGenVcmaxOff<half>(redOff, sxOff, 2);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));

        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint16_t maxAbs16 = 0U;
        uint32_t maxAbsIdx = 0U;
        SharedReadReduceSprHalf(maxAbs16, maxAbsIdx);
        if (__builtin_expect(static_cast<uint32_t>(static_cast<uint16_t>(maxAbs16 - 0x016BU)) > (0x5000U - 0x016BU), 0)) {
            FPS_V277_INC(f1_257Sub1kFb);
            FPS_V259_INC(fp16VabsMatFb);
            FPS_V256_INC(fp16SmallFb);
            goto cold_fb_257;
        }

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
        AscendC::Hw().enforceZeroBgReadCflt = true;
        AscendC::Hw().enforceGlobal4BgReadCflt = true;
        AscendC::Hw().enforceZeroVecRwCflt = true;
        AscendC::Hw().vecPipeLatency = 16ULL;
#endif
        // 64-lane 3x VsubMat64 (+0x2100 stride) -> SINGLE 128-lane Vmul(98U) squares ALL 3 axes + 2x Vadd(32U) + VaddsI16(32U)!
        // Saves -190c (-115ns VEC), drops 2nd loop & 3rd set_vector_mask -> <= 1,000 B (c1k=0) on ccec!
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
        set_vector_mask(0ULL, ~0ULL);
#else
        SetVectorMask<half, MaskMode::NORMAL>(64);
#endif
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t axis = 0U; axis < 3U; ++axis) {
            FpsBmHalfVsubMat64Off(diffXOff + axis * 0x2100U, xyOff + (axis << 7U), qOff + (axis << 11U));
        }
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
        set_vector_mask(~0ULL, ~0ULL);
#else
        SetVectorMask<half, MaskMode::NORMAL>(128);
#endif
        FpsBmGenVmulOff<half>(sxOff, diffXOff, diffXOff, 98U);
        FpsBmGenVaddOff<half>(diffXOff, sxOff, syOff, 32U);
        FpsBmGenVaddOff<half>(dmatOff, diffXOff, szOff, 32U);
        FpsBmVaddsI16Off(dBiasOff, dmatOff, int16_t(0x0400), 32U);

        // Switch to 64-lane for 16-BG bias init + 0-BAR Lean Single-Exit Loop (<= 996 B c1k=0, 0/0 spills!)
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
        set_vector_mask(0ULL, ~0ULL);
#else
        SetVectorMask<half, MaskMode::NORMAL>(64);
#endif
        FpsBmV262VaddsBias16BgHalf64(minBOff, dmatOff, int16_t(0x0400));
        FpsBmHalfVcmax64Off(redOff, minBOff);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        FpsBmM1StoreUbU32(outIdxOff, 0U);
        uint32_t curSrc = minBOff;
        constexpr uint32_t kFlip257 = minAOff ^ minBOff;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t outByte = outIdxOff + 4U;; outByte += 4U) {
            const uint32_t curDst = curSrc ^ kFlip257;
            WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
            uint16_t v = 0U;
            uint32_t w = 0U;
            SharedReadReduceSprHalf(v, w);
            w &= 63U;
            if (__builtin_expect(outByte == (outIdxOff + 60U), 0)) {
                if (__builtin_expect(v == 0x0400U, 0)) {
                    goto cold_fb_257;
                }
                FpsBmM1StoreUbU32(outByte, w);
                break;
            }
            // V286 B3 Cycle-2 Early-Fire: issue Vmin+Vcmax+V_S IMMEDIATELY, hiding StoreUbU32 & v==0x0400!
            FpsBmV262Vmin16NoBarHalf64(curDst, curSrc, dBiasOff, w);
            FpsBmHalfVcmax64Off(redOff, curDst);
            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
            FpsBmM1StoreUbU32(outByte, w);
            if (__builtin_expect(v == 0x0400U, 0)) {
                WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
                goto cold_fb_257;
            }
            curSrc = curDst;
        }
        SyncEvent0<HardEvent::S_MTE3>();
        __gm__ int32_t* const outPtr =
            reinterpret_cast<__gm__ int32_t*>(idxAddr) + (static_cast<uint64_t>(batchIdx) << 4U);
        FpsBmCopyUbToGm32B<int32_t>(outPtr, outIdxOff, 16U);
        FPS_V277_INC(f1_257Sub1kHits);
        FPS_V262_INC(modeB_smallNoBar);
        FPS_V261_INC(modeB_f16Flat);
        FPS_V259_INC(fp16VabsMatHits);
        FPS_V256_INC(fp16SmallHits);
        return;
    }

cold_fb_257:
    FpsModeBColdGenFbHalf<64U, 16U>(pointsAddr, idxAddr, batchIdx);
}

// Mode-B Shared Inline 2-Way Split-Half FP16 Prologue (Folded Half-0/1 loop + optional MTE2-shadow DupInf -> ALL K16 flats <=1KiB c1k=0!)
template <uint32_t FIXED_N, bool INIT_MINDIST_INF = false>
__aicore__ inline __attribute__((always_inline)) void FpsFastHalf2WayPrologueInline(
    const __gm__ half* ptH)
{
    constexpr uint32_t negXOff      = 0x00000U;
    constexpr uint32_t negYOff      = 0x01000U;
    constexpr uint32_t minDistOff   = 0x02000U;
    constexpr uint32_t sqZOff       = 0x03000U;
    constexpr uint32_t patOff       = 0x14000U;
    constexpr uint32_t sqXOff       = 0x20100U;
    constexpr uint32_t negZOff      = 0x22200U;
    constexpr uint32_t rawAoSOff    = 0x23200U;
    (void)minDistOff; (void)sqZOff; (void)sqXOff;

    constexpr uint32_t halfN        = FIXED_N >> 1U;
    constexpr uint32_t halfAoSElems = halfN * 3U;
    constexpr uint32_t halfRawBytes = halfAoSElems * 2U;
    constexpr uint32_t halfOutBytes = halfN * 2U;
    constexpr uint8_t  repHalf      = static_cast<uint8_t>(halfN >> 7U);
    constexpr uint8_t  repAdd       = 16U;
    (void)repAdd;

    FpsBmCopyGmToUb32B<half>(rawAoSOff, ptH, halfAoSElems);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
    FpsBmCopyGmToUb32B<half>(rawAoSOff + halfRawBytes, ptH + halfAoSElems, halfAoSElems);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
    SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(1));

    FpsDeferredMinimalSocInitAiv();
    FpsBmHalfBuildPatOff<halfN>(patOff);
    FpsBmGenSetMask128Norm();
    if constexpr (FIXED_N == 512U) {
        // Coalesced 2-call zero-pad inside MTE2 shadow (`-4` Dup calls -> -90B ccec, zero overlap w/ patOff/rawAoS!)
        // Covers negX[0x0000..0x0FFF], negY[0x1000..0x1FFF], minDist[0x2000..0x2FFF], sqZ[0x3000..0x3FFF]
        // and sqX[0x20100..0x210FF], sqY[0x21200..0x221FF], negZ[0x22200..0x231FF] (stops right at rawAoSOff=0x23200)!
        FpsBmDupHalfBitsOff(negXOff, 0x0000U, 64U);
        FpsBmDupHalfBitsOff(sqXOff,  0x0000U, 49U);
    } else if constexpr (FIXED_N == 1024U) {
        // Coalesced 2-call zero-pad inside MTE2 shadow (`-1` Dup call -> -30B ccec, 33 cycles total!)
        FpsBmDupHalfBitsOff(sqZOff + 2048U, 0x0000U, 8U);
        FpsBmDupHalfBitsOff(sqXOff + 2048U, 0x0000U, 25U);
    }
    if constexpr (INIT_MINDIST_INF) {
        // 100% FREE inside MTE2 DMA shadow -> merges Round-0 into r=0..14 loop (-300B ccec -> ALL <=1KiB c1k=0!)
        FpsBmDupHalfBitsOff(minDistOff, 0x7C00U, repAdd);
    }

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t h = 0U; h < 2U; ++h) {
        if (h == 0U) {
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
        } else {
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
        }
        const uint32_t outDelta = (h != 0U) ? halfOutBytes : 0U;
        const uint32_t rawDelta = (h != 0U) ? halfRawBytes : 0U;
        FpsBmHalfDeint3Off<halfAoSElems>(
            negXOff + outDelta, negYOff + outDelta, negZOff + outDelta,
            rawAoSOff + rawDelta, patOff);
        VecBarrier();
        // FpsBmHalfDeint3Off already restored 128-lane MASK_NORM!
        FpsBmVaddsI16Off(negXOff + outDelta, negXOff + outDelta, static_cast<int16_t>(0x8000U), repHalf);
        FpsBmVaddsI16Off(negYOff + outDelta, negYOff + outDelta, static_cast<int16_t>(0x8000U), repHalf);
        FpsBmVaddsI16Off(negZOff + outDelta, negZOff + outDelta, static_cast<int16_t>(0x8000U), repHalf);
    }
    VecBarrier();
    WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(1));
    FPS_V259_INC(fp16Split2Way);
}

// Mode-B FP16 MODE=2/4/6 (`TK=513/1025/1537`: inline split-half prologue + R0 direct + 4+6+6)
template <uint32_t FIXED_N, bool INIT_MINDIST_INF>
__aicore__ inline __attribute__((always_inline)) void FpsFastHalf2WayPrologueInlineV263(
    const __gm__ half* ptH);

template <uint32_t FIXED_N>
__aicore__ inline __attribute__((always_inline)) void FpsFastHalfK16FlatModeB(
    GM_ADDR pointsAddr, GM_ADDR idxAddr)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint32_t batchIdx = FastModeBatchIdx();
    const uintptr_t unalignedBits =
        (reinterpret_cast<uintptr_t>(pointsAddr) | reinterpret_cast<uintptr_t>(idxAddr)) & 31U;
    if (__builtin_expect(unalignedBits != 0U, 0)) {
        goto cold_fb_k16flat;
    }

    {
        const __gm__ half* const ptH =
            reinterpret_cast<const __gm__ half*>(pointsAddr) +
            static_cast<uint64_t>(batchIdx) * (static_cast<uint64_t>(FIXED_N) * 3ULL);
        // V286 B2: Shared compact PrologueV263<N, true> (INIT_MINDIST_INF=true free in DMA shadow!)
        //          kills isR0 branch (-120B), merges all 3 fallbacks into 1 goto (-96B), sinks outPtr (-2 spills)!
        //          -> ALL 3 keys (_513, _1025, _1537) hit <= 920B (DEEP c1k=0!) & <= 1 spill!
        FpsFastHalf2WayPrologueInlineV263<FIXED_N, true>(ptH);

        constexpr uint8_t rep1      = static_cast<uint8_t>(FIXED_N >> 7U);
        constexpr uint8_t repVaddYZ = (rep1 < 8U) ? uint8_t(6U) : rep1;
        constexpr uint8_t repYZ     = (rep1 < 8U) ? uint8_t(8U) : rep1;
        constexpr uint8_t repAdd    = 16U;
        constexpr uint32_t negXOff    = 0x00000U;
        constexpr uint32_t negYOff    = 0x01000U;
        constexpr uint32_t minDistOff = 0x02000U;
        constexpr uint32_t sqZOff     = 0x03000U;
        constexpr uint32_t diffXOff   = 0x10300U;
        constexpr uint32_t diffYOff   = 0x11500U;
        constexpr uint32_t diffZOff   = 0x12700U;
        constexpr uint32_t pairsOff   = 0x1E200U;
        constexpr uint32_t outIdxOff  = 0x1F000U;
        constexpr uint32_t sqXOff     = 0x20100U;
        constexpr uint32_t sqYOff     = 0x21200U;
        constexpr uint32_t negZOff    = 0x22200U;
        constexpr uint32_t rawAoSOff  = 0x23200U;

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
        AscendC::Hw().enforceZeroBgReadCflt = true;
        AscendC::Hw().enforceGlobal4BgReadCflt = true;
        AscendC::Hw().enforceZeroVecRwCflt = true;
        AscendC::Hw().vecPipeLatency = 16ULL;
#endif
        uint16_t prevBits16 = 0x3C00U;
        uint32_t ptIdx = 0U;

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t r = 0U; r < 15U; ++r) {
            half qx, qy, qz;
            FpsBmGenLoadPt3Off<half>(rawAoSOff, ptIdx, qx, qy, qz);
            FpsBmGenVaddsOff<half>(diffXOff, negXOff, qx, rep1);
            FpsBmGenVaddsOff<half>(diffYOff, negYOff, qy, repVaddYZ);
            FpsBmGenVaddsOff<half>(diffZOff, negZOff, qz, repVaddYZ);
            FpsBmGenVmulOff<half>(sqXOff, diffXOff, diffXOff, rep1);
            if (__builtin_expect(IsNotPosNormOrInfHalf(prevBits16), 0)) {
                VecBarrier();
                goto cold_fb_k16flat;
            }
            FpsBmM1StoreUbU32(outIdxOff + (r << 2U), ptIdx);
            FpsBmGenVmulOff<half>(sqYOff, diffYOff, diffYOff, repYZ);
            FpsBmGenVmulOff<half>(sqZOff, diffZOff, diffZOff, repYZ);
            FpsBmGenVaddOff<half>(diffXOff, sqXOff, sqYOff, repAdd);
            FpsBmGenVaddOff<half>(sqXOff, diffXOff, sqZOff, repAdd);
            FpsBmGenVminOff<half>(minDistOff, minDistOff, sqXOff, repAdd);
            FpsBmGenVcmaxOff<half>(pairsOff, minDistOff, static_cast<int32_t>(rep1));
            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
            WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
            uint32_t winIdx = 0U;
            SharedReadReduceSprHalf(prevBits16, winIdx);
            ptIdx = winIdx & (FIXED_N - 1U);
        }
        if (__builtin_expect(IsNotPosNormOrInfHalf(prevBits16), 0)) {
            goto cold_fb_k16flat;
        }
        FpsBmM1StoreUbU32(outIdxOff + (15U << 2U), ptIdx);
        SyncEvent0<HardEvent::S_MTE3>();
        __gm__ int32_t* const outPtr =
            reinterpret_cast<__gm__ int32_t*>(idxAddr) + (static_cast<uint64_t>(batchIdx) << 4U);
        FpsBmCopyUbToGm32B<int32_t>(outPtr, outIdxOff, 16U);
        FPS_V262_INC(f16FlatFolded);
        FPS_V261_INC(modeB_f16Flat);
        FPS_V259_INC(fp16ShortKAll);
        FPS_V258_INC(fp16ShortKAll);
        FPS_V256_INC(fp16ShortKHits);
        return;
    }
cold_fb_k16flat:
    FPS_V259_INC(fp16ShortKFb);
    FpsModeBColdGenFbHalf<FIXED_N, 16U>(pointsAddr, idxAddr, batchIdx);
}

// V263 Mode-B Shared Inline 2-Way Split-Half FP16 Prologue:
//   - Eliminates `if (h==0)` SimpleLoopUnswitch cloning (-180 B on ALL 6 FP16 N>=512 stubs!)
//   - Packed 45-rep zero-pad for N=512 (pre-zeros diffY/Z[6..7] for 4+6+6=16c Vadds, fits 3KiB DMA shadow!)
//   - Single MTE2_S(1) + single set_mask_count/set_vector_mask + single 3-iter VaddsI16(rep1)!
template <uint32_t FIXED_N, bool INIT_MINDIST_INF = false>
__aicore__ inline __attribute__((always_inline)) void FpsFastHalf2WayPrologueInlineV263(
    const __gm__ half* ptH)
{
    constexpr uint32_t negXOff      = 0x00000U;
    constexpr uint32_t negYOff      = 0x01000U;
    constexpr uint32_t minDistOff   = 0x02000U;
    constexpr uint32_t sqZOff       = 0x03000U;
    constexpr uint32_t patOff       = 0x14000U;
    constexpr uint32_t sqXOff       = 0x20100U;
    constexpr uint32_t negZOff      = 0x22200U;
    constexpr uint32_t rawAoSOff    = 0x23200U;
    (void)minDistOff;

    constexpr uint32_t halfN        = FIXED_N >> 1U;
    constexpr uint32_t halfAoSElems = halfN * 3U;
    constexpr uint32_t halfRawBytes = halfAoSElems * 2U;
    constexpr uint32_t halfOutBytes = halfN * 2U;
    constexpr uint8_t  rep1         = static_cast<uint8_t>(FIXED_N >> 7U);

    FpsBmCopyGmToUb32B<half>(rawAoSOff, ptH, halfAoSElems);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    FpsBmCopyGmToUb32B<half>(rawAoSOff + halfRawBytes, ptH + halfAoSElems, halfAoSElems);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
    SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(1));

    FpsDeferredMinimalSocInitAiv();
    FpsBmHalfBuildPatOffV263<halfN>(patOff);
    FpsBmGenSetMask128Norm();
    if constexpr (FIXED_N == 512U) {
        // Packed 4-entry 64-bit zero-pad loop (-70B ccec -> _513 <= 900B! Fits 3KiB DMA shadow, 0 uninit on ResumeTail<512> & 4+6+6!):
        //   0x004(60): negX[4..15]+negY+minDist+sqZ | 0x11B(20): diffY/Z[6..7] | 0x205(29): sqX[4..15]+sqY | 0x226(4): negZ[4..7]
        uint64_t zp = (static_cast<uint64_t>((4U  << 10U) | 0x226U) << 48U) |
                      (static_cast<uint64_t>((29U << 10U) | 0x205U) << 32U) |
                      (static_cast<uint64_t>((20U << 10U) | 0x11BU) << 16U) |
                       static_cast<uint64_t>((60U << 10U) | 0x004U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t i = 0U; i < 4U; ++i) {
            FpsBmDupHalfBitsOff(static_cast<uint32_t>(zp & 0x3FFU) << 8U, 0x0000U, static_cast<uint8_t>((zp >> 10U) & 0x3FU));
            zp >>= 16U;
        }
    } else if constexpr (FIXED_N == 1024U) {
        FpsBmDupHalfBitsOff(sqZOff + 2048U, 0x0000U, 8U);
        FpsBmDupHalfBitsOff(sqXOff + 2048U, 0x0000U, 25U);
    }
    if constexpr (INIT_MINDIST_INF) {
        FpsBmDupHalfBitsOff(minDistOff, 0x7C00U, 16U);
    }

    // Straight-line Half-0 + Half-1 Deint3 under SINGLE set_mask_count/set_vector_mask (0 SimpleLoopUnswitch!)
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(halfAoSElems));
    auto* const patPtr = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(patOff));
    auto* const raw0   = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(rawAoSOff));
    auto* const raw1   = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(rawAoSOff + halfRawBytes));
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(negXOff)), raw0, patPtr,       1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(negYOff)), raw0, patPtr + 32U, 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(negZOff)), raw0, patPtr + 16U, 1, 1, 0, 8, 0);
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(negXOff + halfOutBytes)), raw1, patPtr,       1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(negYOff + halfOutBytes)), raw1, patPtr + 32U, 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(negZOff + halfOutBytes)), raw1, patPtr + 16U, 1, 1, 0, 8, 0);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
#else
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    FpsBmHalfDeint3Off<halfAoSElems>(negXOff, negYOff, negZOff, rawAoSOff, patOff);
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
    FpsBmHalfDeint3Off<halfAoSElems>(
        negXOff + halfOutBytes, negYOff + halfOutBytes, negZOff + halfOutBytes,
        rawAoSOff + halfRawBytes, patOff);
#endif
    VecBarrier();
    uint32_t np = (static_cast<uint32_t>(negZOff >> 8U) << 20U) |
                  (static_cast<uint32_t>(negYOff >> 8U) << 10U) |
                   static_cast<uint32_t>(negXOff >> 8U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t a = 0U; a < 3U; ++a) {
        const uint32_t o = (np & 0x3FFU) << 8U;
        FpsBmVaddsI16Off(o, o, static_cast<int16_t>(0x8000U), rep1);
        np >>= 10U;
    }
    VecBarrier();
    WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(1));
    FPS_V259_INC(fp16Split2Way);
}


__aicore__ inline __attribute__((always_inline)) void FpsBmHalfVsubMat64DynOff(
    uint32_t dstOff, uint32_t coordOff, uint32_t qOff, uint8_t dRows)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vsub(
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(coordOff)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(qOff)),
        dRows, uint16_t(1U), uint16_t(1U), uint16_t(0U), uint8_t(4U), uint8_t(0U), uint8_t(1U));
#else
    const BinaryRepeatParams sp{1, 1, 0, 4, 0, 1};
    Sub<half, false>(
        LocalTensor<half>(TPosition::VECCALC, dstOff, static_cast<uint32_t>(dRows) * 64U),
        LocalTensor<half>(TPosition::VECCALC, coordOff, 64U),
        LocalTensor<half>(TPosition::VECCALC, qOff, static_cast<uint32_t>(dRows) * 16U),
        MASK_PLACEHOLDER, dRows, sp);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmV276Copy16BgHalf64(
    uint32_t dstOff, uint32_t srcOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    int16_t z = 0;
    vadds(
        reinterpret_cast<__ubuf__ int16_t*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ int16_t*>(static_cast<uintptr_t>(srcOff)),
        z, uint8_t(16U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(0U));
#else
    LocalTensor<uint16_t> dstU16(TPosition::VECCALC, dstOff, 2048U);
    LocalTensor<uint16_t> srcU16(TPosition::VECCALC, srcOff, 64U);
    for (uint32_t r = 0U; r < 16U; ++r) {
        const uint64_t c = AscendC::Hw().vecCycle++;
        AscendC::SimVecCheckReadBlock(srcOff, c, "Copy16BgHalf64");
        for (uint32_t lane = 0U; lane < 64U; ++lane) {
            dstU16.VecWriteElem(r * 128U + lane, srcU16.VecReadElem(lane));
        }
        AscendC::SimVecRecordWriteBlock(dstOff + (r << 8U), c, AscendC::Hw().vecPipeLatency);
    }
#endif
}

template <uint32_t FIXED_N = 512U, uint32_t FIXED_K = 64U, uint32_t R_COMP = 42U>
__aicore__
#if defined(__clang__)
__attribute__((noinline, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, aligned(128)))
#else
__attribute__((noinline))
#endif
uint32_t FpsFastHalfCompact64LeafV276()
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(FIXED_N == 512U && FIXED_K == 64U && R_COMP == 42U, "E3 targets Case3_f16 R_COMP=42");
    FpsBmGenSetMask128Norm();
    constexpr uint8_t rep1 = 4U;

    // PRESERVED Phase-1 UB regions (100% UNTOUCHED for FpsFastHalfResumeTailCold<512U>!)
    constexpr uint32_t negXOff     = 0x00000U; // MB0 (1 KiB, preserve 4 KiB)
    constexpr uint32_t negYOff     = 0x01000U; // MB0 (1 KiB, preserve 4 KiB)
    constexpr uint32_t minDistOff  = 0x02000U; // MB0 (1 KiB, preserve 4 KiB)
    constexpr uint32_t outIdxOff   = 0x1F000U; // MB1 (1 KiB)
    constexpr uint32_t negZOff     = 0x22200U; // MB2 (1 KiB, preserve 4 KiB)
    constexpr uint32_t rawAoSOff   = 0x23200U; // MB2 (3 KiB, preserve 12 KiB)

    // 100%-Disjoint 3-MB + 4-BG 0.00%-CFLT Compact-64 Scratch Map!
    constexpr uint32_t dMat64Off   = 0x04000U; // MB0 BG0 (8 KiB: 64x64 half!)
    constexpr uint32_t sy64Off     = 0x06100U; // MB0 BG1 (8 KiB: 0x06100..0x080FF)
    constexpr uint32_t qBrcbXOff   = 0x09100U; // MB0 BG1 (2 KiB: 0x09100..0x098FF)
    constexpr uint32_t qBrcbYOff   = 0x0A200U; // MB0 BG2 (2 KiB: 0x0A200..0x0A9FF)
    constexpr uint32_t qBrcbZOff   = 0x0B300U; // MB0 BG3 (2 KiB: 0x0B300..0x0BAFF)
    constexpr uint32_t pairsOff    = 0x0E800U; // MB0 BG0 (256 B)

    constexpr uint32_t diffX64Off  = 0x10100U; // MB1 BG1 (8 KiB: 0x10100..0x120FF)
    constexpr uint32_t diffY64Off  = 0x12200U; // MB1 BG2 (8 KiB: 0x12200..0x141FF)
    constexpr uint32_t diffZ64Off  = 0x14300U; // MB1 BG3 (8 KiB: 0x14300..0x162FF)
    constexpr uint32_t min64PadA   = 0x16400U; // MB1 BG0 (4 KiB: 0x16400..0x173FF, 16-BG copies!)
    constexpr uint32_t tmpMinAOff  = 0x1A000U; // MB1 BG0 (1 KiB)
    constexpr uint32_t tmpMinBOff  = 0x1B000U; // MB1 BG0 (1 KiB; A^B == 0x1000U!)
    constexpr uint32_t maskAOff    = 0x1C000U; // MB1 BG0 (256 B)
    constexpr uint32_t maskBOff    = 0x1C100U; // MB1 BG1 (256 B; A^B == 0x100U!)
    constexpr uint32_t origIdxOff  = 0x1CA00U; // MB1 BG2 (256 B: 64 u32)
    constexpr uint32_t scratchOff  = 0x1E000U; // MB1 BG0 (256 B: topBits handoff!)

    constexpr uint32_t xyz64Off    = 0x20000U; // MB2 BG0..2 (768 B: x@BG0, y@BG1, z@BG2)
    constexpr uint32_t sx64Off     = 0x26400U; // MB2 BG0 (8 KiB: 0x26400..0x283FF)
    constexpr uint32_t sz64Off     = 0x28600U; // MB2 BG2 (8 KiB: 0x28600..0x2A5FF)
    constexpr uint32_t min64PadB   = 0x2B000U; // MB2 BG0 (4 KiB: 0x2B000..0x2BFFF, 16-BG copies!)

    static_assert(minDistOff + 4096U <= dMat64Off && dMat64Off + 8192U <= sy64Off &&
                  sy64Off + 8192U <= qBrcbXOff && qBrcbXOff + 2048U <= qBrcbYOff &&
                  qBrcbYOff + 2048U <= qBrcbZOff && qBrcbZOff + 2048U <= pairsOff &&
                  pairsOff + 256U <= 0x10000U, "E3 C64 MB0");
    static_assert(diffX64Off + 8192U <= diffY64Off && diffY64Off + 8192U <= diffZ64Off &&
                  diffZ64Off + 8192U <= min64PadA && min64PadA + 4096U <= tmpMinAOff &&
                  (tmpMinAOff ^ tmpMinBOff) == 0x1000U && (maskAOff ^ maskBOff) == 0x100U &&
                  maskBOff + 256U <= origIdxOff && origIdxOff + 256U <= scratchOff &&
                  scratchOff + 256U <= outIdxOff, "E3 C64 MB1");
    static_assert(xyz64Off + 768U <= negZOff && rawAoSOff + 12288U <= sx64Off &&
                  sx64Off + 8192U <= sz64Off && sz64Off + 8192U <= min64PadB &&
                  min64PadB + 4096U <= 194560U, "E3 C64 MB2");
    static_assert((((dMat64Off >> 8U) & 3U) == 0U) && (((min64PadA >> 8U) & 3U) == 0U) &&
                  (((min64PadB >> 8U) & 3U) == 0U) &&
                  (((sx64Off >> 8U) & 3U) != ((sy64Off >> 8U) & 3U)) &&
                  (((diffX64Off >> 8U) & 3U) != ((sz64Off >> 8U) & 3U)), "E3 C64 0-CFLT");

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = 16ULL;
#endif

    const uint32_t topBits = FpsRawLoadUbU32(scratchOff);
    if (__builtin_expect(topBits < 0x0400U || topBits >= 0x7C00U, 0)) {
        FPS_V276_P1_INC(e3_c3Cmp64Res);
        FPS_V259_INC(fp16C128Res); FPS_V258_INC(fp16C128Res);
        return R_COMP + 1U;
    }

    // Zero origIdxOff (256 B = 1 rep) BEFORE Step-1 bsearch so Step-1 WaitFlag<V_S> drains PIPE_V (0 WAW race)!
    FpsBmDupHalfBitsOff(origIdxOff, 0x0000U, 1U);

    // Step 1: Adaptive Binary Search over uint16 half bits (cap=64, kTargetLo=54U -> 92% uniform full-hit in 2.7 steps!)
    constexpr uint32_t kSpanBits = 0x0420U;
    constexpr uint32_t kSpanHi   = 0x0120U;
    constexpr uint32_t kTargetLo = 54U;
    constexpr uint32_t remRounds = FIXED_K - 1U - R_COMP; // 21
    uint32_t lo = (topBits > (0x0400U + kSpanBits)) ? (topBits - kSpanBits) : 0x0400U;
    uint32_t hi = (topBits > (0x0400U + kSpanHi))   ? (topBits - kSpanHi)   : topBits;
    if (hi <= lo) { hi = topBits; }
    uint32_t bestThr = 0U;
    uint32_t bestCnt = 0U;
    uint32_t curMaskOff = maskAOff;
    uint32_t curMinDst  = tmpMinAOff;

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t step = 0U; step < 6U; ++step) {
        const uint32_t mid = (lo + hi) >> 1U;
        FpsBmDupHalfBitsOff(curMinDst, 0x0000U, 1U);
        const half thH = FpsBmV258BitsToHalfViaUb(scratchOff, static_cast<uint16_t>(mid));
        FpsBmFnVcmpvsGeHalfOff(curMaskOff, minDistOff, thH, rep1);
        VecBarrier();
        const uint32_t nAct = FpsBmV257CountMaskViaVreduceHalf<FIXED_N>(curMinDst, minDistOff, curMaskOff);
        if ((step == 0U) && (nAct < kTargetLo)) {
            constexpr uint32_t wideSpan = kSpanBits * 3U;
            lo = (topBits > (0x0400U + wideSpan)) ? (topBits - wideSpan) : 0x0400U;
        }
        if (nAct > 64U) {
            lo = mid + 1U;
            if ((step == 0U) && (hi < topBits)) { hi = topBits; }
        } else {
            if ((nAct > bestCnt) && (nAct > 0U)) {
                bestCnt = nAct;
                bestThr = mid;
                curMaskOff ^= 0x100U;
                curMinDst  ^= 0x1000U;
            }
            hi = (mid > 0x0400U) ? (mid - 1U) : 0x0400U;
            if (nAct >= kTargetLo) {
                break;
            }
        }
    }
    if (__builtin_expect((bestThr == 0U) || (bestCnt < remRounds) || (bestCnt > 64U), 0)) {
        FPS_V276_P1_INC(e3_c3Cmp64Res);
        FPS_V259_INC(fp16C128Res); FPS_V258_INC(fp16C128Res);
        return R_COMP + 1U;
    }
    const uint32_t bestMaskOff = curMaskOff ^ 0x100U;
    const uint32_t bestMinDst  = curMinDst  ^ 0x1000U;

    // Step 2: Compact -x, -y, -z (<= 64 halfs each, zero-padded!)
    FpsBmDupHalfBitsOff(xyz64Off, 0x0000U, 3U);
    VecBarrier();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(FIXED_N));
#endif
    FpsBmV257ReduceHalfTo128Off<FIXED_N>(xyz64Off,        negXOff, bestMaskOff);
    FpsBmV257ReduceHalfTo128Off<FIXED_N>(xyz64Off + 256U, negYOff, bestMaskOff);
    FpsBmV257ReduceHalfTo128Off<FIXED_N>(xyz64Off + 512U, negZOff, bestMaskOff);
    FpsBmGenSetMask128Norm();
    VecBarrier();

    // Step 3: Ultra-Lean 0-Internal-BAR Dynamic-Row 64x64 dMat64 (`dRows` even in [32,64] -> `halfRows` in [16,32]!)
    const uint32_t dRowsU32 = (bestCnt < 32U) ? 32U : ((bestCnt + 1U) & ~1U);
    const uint8_t  dRows    = static_cast<uint8_t>(dRowsU32);
    const uint8_t  halfRows = static_cast<uint8_t>(dRowsU32 >> 1U);
    const uint8_t  vbrcbRep = static_cast<uint8_t>((dRowsU32 + 7U) >> 3U);
    FpsBmV262VbrcbHalf(qBrcbXOff, xyz64Off,        vbrcbRep);
    FpsBmV262VbrcbHalf(qBrcbYOff, xyz64Off + 256U, vbrcbRep);
    FpsBmV262VbrcbHalf(qBrcbZOff, xyz64Off + 512U, vbrcbRep);
    VecBarrier();

    FpsBmM1SetMask64Only();
    FpsBmHalfVsubMat64DynOff(diffX64Off, xyz64Off,        qBrcbXOff, dRows);
    FpsBmHalfVsubMat64DynOff(diffY64Off, xyz64Off + 256U, qBrcbYOff, dRows);
    FpsBmHalfVsubMat64DynOff(diffZ64Off, xyz64Off + 512U, qBrcbZOff, dRows);
    // 128-lane Vmul/Vadd processes 2 rows/cyc (`halfRows >= 16` -> 0 internal VecBarrier!)
    FpsBmGenSetMask128Norm();
    FpsBmGenVmulOff<half>(sx64Off,    diffX64Off, diffX64Off, halfRows);
    FpsBmGenVmulOff<half>(sy64Off,    diffY64Off, diffY64Off, halfRows);
    FpsBmGenVmulOff<half>(sz64Off,    diffZ64Off, diffZ64Off, halfRows);
    FpsBmGenVaddOff<half>(diffX64Off, sx64Off,    sy64Off,    halfRows);
    FpsBmGenVaddOff<half>(dMat64Off,  diffX64Off, sz64Off,    halfRows);
    VecBarrier();

    // Step 4: 0-BAR 64-Lane Vmin16NoBarHalf64 + Vcmax64 + Peel (r=43) + 10x StoreUbU64 Pairs (r=44..63)!
    FpsBmM1SetMask64Only();
    FpsBmV276Copy16BgHalf64(min64PadB, bestMinDst);
    FpsBmHalfVcmax64Off(pairsOff, min64PadB);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));

    // Hidden 100% behind Copy16BgHalf64 [16c] + Vcmax64 [30c]:
    FpsBmV245DecodeMaskToOrig64<8U>(origIdxOff, bestMaskOff);

    const uint16_t thrU16 = static_cast<uint16_t>(bestThr);
    constexpr uint32_t kStartByte = outIdxOff + ((R_COMP + 1U) << 2U); // r=43 (odd: 4 mod 8)
    constexpr uint32_t kLastByte  = outIdxOff + ((FIXED_K - 1U) << 2U); // r=63

    // Peel r=43 (PadB -> PadA)
    {
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint16_t maxBits = 0U;
        uint32_t winIdx  = 0U;
        SharedReadReduceSprHalf(maxBits, winIdx);
        if (__builtin_expect((maxBits < thrU16) || (maxBits >= 0x7C00U), 0)) {
            FPS_V276_P1_INC(e3_c3Cmp64Res);
            FPS_V259_INC(fp16C128Res); FPS_V258_INC(fp16C128Res);
            return R_COMP + 1U;
        }
        const uint32_t localWin = winIdx & 63U;
        FpsBmV262Vmin16NoBarHalf64(min64PadA, min64PadB, dMat64Off, localWin);
        FpsBmHalfVcmax64Off(pairsOff, min64PadA);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        FpsBmM1StoreUbU32(kStartByte, FpsRawLoadUbU32(origIdxOff + (localWin << 2U)));
    }

    // Main 8B-aligned 2x-unroll StoreUbU64 loop: r = 44..63 (exact 10 pairs!)
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t outByte = kStartByte + 4U; (outByte + 4U) <= kLastByte; outByte += 8U) {
        // Even round (PadA -> PadB)
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint16_t maxE = 0U;
        uint32_t winE = 0U;
        SharedReadReduceSprHalf(maxE, winE);
        if (__builtin_expect((maxE < thrU16) || (maxE >= 0x7C00U), 0)) {
            FPS_V276_P1_INC(e3_c3Cmp64Res);
            FPS_V259_INC(fp16C128Res); FPS_V258_INC(fp16C128Res);
            return (outByte - outIdxOff) >> 2U;
        }
        const uint32_t locE = winE & 63U;
        FpsBmV262Vmin16NoBarHalf64(min64PadB, min64PadA, dMat64Off, locE);
        FpsBmHalfVcmax64Off(pairsOff, min64PadB);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        const uint32_t origE = FpsRawLoadUbU32(origIdxOff + (locE << 2U));

        // Odd round (PadB -> PadA)
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint16_t maxO = 0U;
        uint32_t winO = 0U;
        SharedReadReduceSprHalf(maxO, winO);
        if (__builtin_expect((maxO < thrU16) || (maxO >= 0x7C00U), 0)) {
            FpsBmM1StoreUbU32(outByte, origE);
            FPS_V276_P1_INC(e3_c3Cmp64Res);
            FPS_V259_INC(fp16C128Res); FPS_V258_INC(fp16C128Res);
            return ((outByte + 4U) - outIdxOff) >> 2U;
        }
        const uint32_t locO = winO & 63U;
        if (__builtin_expect((outByte + 4U) != kLastByte, 1)) {
            FpsBmV262Vmin16NoBarHalf64(min64PadA, min64PadB, dMat64Off, locO);
            FpsBmHalfVcmax64Off(pairsOff, min64PadA);
            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        }
        const uint32_t origO = FpsRawLoadUbU32(origIdxOff + (locO << 2U));
        FpsBmM1StoreUbU64(outByte, (static_cast<uint64_t>(origO) << 32U) | static_cast<uint64_t>(origE));
        FPS_V276_P1_INC(e3_c3Cmp64U64Pairs);
        FPS_V262_INC(f16C128U64Pairs);
    }
    FPS_V276_P1_INC(e3_c3Cmp64Hits);
    FPS_V261_INC(f16NoBarC128);
    FPS_V259_INC(fp16C128Hits); FPS_V258_INC(fp16C128Hits);
    return 0U;
}

// Mode-B FP16 MODE=3/5/7 (`TK=769/1281/1793`: N=512/1024/2048, K=64/128 inline DMA/Deint/MTE3)

template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, aligned(128)))
#else
__attribute__((noinline))
#endif
uint32_t FpsCase5F16C128LeafV277();

// F2 Part 1: 0-Spill 0-Rot4Q ShortK<1024> Leaf (`r = 0..stopR`, R_EARLY=90 w/ heavy-tail 96 guard, PreLoad=4 to C128!)
template <uint32_t R_EARLY>
__aicore__
#if defined(__clang__)
__attribute__((noinline, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, aligned(128)))
#else
__attribute__((noinline))
#endif
uint32_t FpsCase5F16ShortKV277()
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert((R_EARLY & 1U) == 0U && R_EARLY >= 86U && R_EARLY <= 96U, "F2 R_EARLY even");
    FpsBmGenSetMask128Norm();
    constexpr uint32_t FIXED_N = 1024U;
    constexpr uint8_t  rep1    = 8U;
    constexpr uint8_t  repAdd  = 16U;

    constexpr uint32_t negXOff    = 0x00000U; // MB0 BG0
    constexpr uint32_t negYOff    = 0x01000U; // MB0 BG0
    constexpr uint32_t minDistOff = 0x02000U; // MB0 BG0
    constexpr uint32_t sqZOff     = 0x03000U; // MB0 BG0
    constexpr uint32_t diffXOff   = 0x10300U; // MB1 BG3
    constexpr uint32_t diffYOff   = 0x11500U; // MB1 BG1
    constexpr uint32_t diffZOff   = 0x12700U; // MB1 BG3
    constexpr uint32_t handoffOff = 0x1E000U; // MB1 BG0 (topBits@+0, rCmp@+32!)
    constexpr uint32_t rCmpOff    = 0x1E020U; // MB1 BG0 (separate 32B block from scratchOff@0x1E000!)
    constexpr uint32_t pairsOff   = 0x1E200U; // MB1 BG2
    constexpr uint32_t outIdxOff  = 0x1F000U; // MB1 BG0
    constexpr uint32_t sqXOff     = 0x20100U; // MB2 BG1
    constexpr uint32_t sqYOff     = 0x21200U; // MB2 BG2
    constexpr uint32_t negZOff    = 0x22200U; // MB2 BG2
    constexpr uint32_t rawAoSOff  = 0x23200U; // MB2

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = 16ULL;
#endif
    // Unrolled Round 0 (0 DupInf, 0 Vmin):
    {
        half qx0, qy0, qz0;
        FpsBmGenLoadPt3Off<half>(rawAoSOff, 0U, qx0, qy0, qz0);
        FpsBmGenVaddsOff<half>(diffXOff, negXOff, qx0, rep1);
        FpsBmGenVaddsOff<half>(diffYOff, negYOff, qy0, rep1);
        FpsBmGenVaddsOff<half>(diffZOff, negZOff, qz0, rep1);
        FpsBmGenVmulOff<half>(sqXOff, diffXOff, diffXOff, rep1);
        FpsBmM1StoreUbU32(outIdxOff, 0U);
        FpsBmGenVmulOff<half>(sqZOff, diffYOff, diffYOff, rep1);
        FpsBmGenVmulOff<half>(sqYOff, diffZOff, diffZOff, rep1);
        FpsBmGenVaddOff<half>(diffXOff, sqXOff, sqZOff, repAdd);
        FpsBmGenVaddOff<half>(minDistOff, diffXOff, sqYOff, repAdd);
        FpsBmGenVcmaxOff<half>(pairsOff, minDistOff, static_cast<int32_t>(rep1));
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
    }
    uint16_t prevBits16 = 0U;
    uint32_t winIdx0 = 0U;
    SharedReadReduceSprHalf(prevBits16, winIdx0);
    const uint32_t r0TopBits = static_cast<uint32_t>(prevBits16);
    uint32_t ptIdx = winIdx0 & (FIXED_N - 1U);

    uint32_t stopR = R_EARLY;
    constexpr uint32_t earlyCheckByte = outIdxOff + ((R_EARLY - 1U) << 2U);
    uint32_t stopOutByte = earlyCheckByte;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t outByte = outIdxOff + 4U; outByte <= stopOutByte; outByte += 4U) {
        half qx, qy, qz;
        FpsBmGenLoadPt3Off<half>(rawAoSOff, ptIdx, qx, qy, qz);
        FpsBmGenVaddsOff<half>(diffXOff, negXOff, qx, rep1);
        FpsBmGenVaddsOff<half>(diffYOff, negYOff, qy, rep1);
        FpsBmGenVaddsOff<half>(diffZOff, negZOff, qz, rep1);
        FpsBmGenVmulOff<half>(sqXOff, diffXOff, diffXOff, rep1);
        if (__builtin_expect(IsNotPosNormOrInfHalf(prevBits16), 0)) {
            VecBarrier();
            return 1U;
        }
        FpsBmM1StoreUbU32(outByte, ptIdx);
        FpsBmGenVmulOff<half>(sqYOff, diffYOff, diffYOff, rep1);
        FpsBmGenVmulOff<half>(sqZOff, diffZOff, diffZOff, rep1);
        FpsBmGenVaddOff<half>(diffXOff, sqXOff, sqYOff, repAdd);
        FpsBmGenVaddOff<half>(sqXOff, diffXOff, sqZOff, repAdd);
        FpsBmGenVminOff<half>(minDistOff, minDistOff, sqXOff, repAdd);
        FpsBmGenVcmaxOff<half>(pairsOff, minDistOff, static_cast<int32_t>(rep1));
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t winIdx = 0U;
        SharedReadReduceSprHalf(prevBits16, winIdx);
        ptIdx = winIdx & (FIXED_N - 1U);
        // Adaptive heavy-tail cluster guard (0 false positives on uniform/randn_N01/voxel; upgrades tight clusters to 96U!):
        if (__builtin_expect(outByte == earlyCheckByte, 0)) {
            const uint32_t curB = static_cast<uint32_t>(prevBits16);
            if ((r0TopBits > curB) && ((r0TopBits - curB) >= 0x2100U)) {
                stopR = 96U;
                stopOutByte = outIdxOff + (95U << 2U);
            }
        }
    }
    if (__builtin_expect(IsNotPosNormOrInfHalf(prevBits16), 0)) {
        return 1U;
    }
    FpsBmM1StoreUbU32(outIdxOff + (stopR << 2U), ptIdx);
    half qx, qy, qz;
    FpsBmGenLoadPt3Off<half>(rawAoSOff, ptIdx, qx, qy, qz);
    FpsBmGenVaddsOff<half>(diffXOff, negXOff, qx, rep1);
    FpsBmGenVaddsOff<half>(diffYOff, negYOff, qy, rep1);
    FpsBmGenVaddsOff<half>(diffZOff, negZOff, qz, rep1);
    FpsBmGenVmulOff<half>(sqXOff, diffXOff, diffXOff, rep1);
    FpsBmGenVmulOff<half>(sqYOff, diffYOff, diffYOff, rep1);
    FpsBmGenVmulOff<half>(sqZOff, diffZOff, diffZOff, rep1);
    FpsBmGenVaddOff<half>(diffXOff, sqXOff, sqYOff, repAdd);
    FpsBmGenVaddOff<half>(sqXOff, diffXOff, sqZOff, repAdd);
    FpsBmGenVminOff<half>(minDistOff, minDistOff, sqXOff, repAdd);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    AscendC::PreLoadImpl(reinterpret_cast<void*>(&FpsCase5F16C128LeafV277<0>), static_cast<int64_t>(4));
#endif
    FpsBmGenVcmaxOff<half>(pairsOff, minDistOff, static_cast<int32_t>(rep1));
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
    uint16_t topBits = 0U;
    uint32_t topIdx  = 0U;
    SharedReadReduceSprHalf(topBits, topIdx);
    if (__builtin_expect(IsNotPosNormOrInfHalf(topBits) || (topBits >= 0x7C00U), 0)) {
        return 1U;
    }
    FpsBmM1StoreUbU32(handoffOff, static_cast<uint32_t>(topBits));
    FpsBmM1StoreUbU32(rCmpOff, stopR);
    FPS_V277_INC(f2_c5ShortkHits);
    return 2U;
}

// F2 Part 2: Calibrated Tight Bsearch + 0-BAR Step-3->4 + 0-BAR Odd Peel Compact-128 (`N=1024, K=128`, rCmp=90 or 96!)
//   - Preserves negX@0x00000, negY@0x01000, minDist@0x02000, outIdx@0x1F000, negZ@0x22200, rawAoS@0x23200!
template <int>
__aicore__
#if defined(__clang__)
__attribute__((noinline, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, aligned(128)))
#else
__attribute__((noinline))
#endif
uint32_t FpsCase5F16C128LeafV277()
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    FpsBmGenSetMask128Norm();
    constexpr uint32_t FIXED_N = 1024U;
    constexpr uint32_t FIXED_K = 128U;
    constexpr uint8_t  rep1    = 8U;

    // PRESERVED Phase-1 UB regions (100% UNTOUCHED for FpsFastHalfResumeTailCold<1024U>!):
    constexpr uint32_t negXOff     = 0x00000U; // MB0 (4 KiB)
    constexpr uint32_t negYOff     = 0x01000U; // MB0 (4 KiB)
    constexpr uint32_t minDistOff  = 0x02000U; // MB0 (4 KiB)
    constexpr uint32_t outIdxOff   = 0x1F000U; // MB1 (1 KiB)
    constexpr uint32_t negZOff     = 0x22200U; // MB2 (4 KiB)
    constexpr uint32_t rawAoSOff   = 0x23200U; // MB2 (12 KiB -> 0x261FF)

    // 100%-Disjoint 3-MB + 4-BG 0.00%-CFLT Compact-128 Scratch Map:
    constexpr uint32_t dMatOff     = 0x04000U; // MB0 BG0 (32 KiB)
    constexpr uint32_t qBrcbXOff   = 0x0C100U; // MB0 BG1 (4 KiB)
    constexpr uint32_t qBrcbYOff   = 0x0D200U; // MB0 BG2 (4 KiB)
    constexpr uint32_t pairsOff    = 0x0E800U; // MB0 BG0 (512 B)

    constexpr uint32_t diff128Off  = 0x10100U; // MB1 BG1 (32 KiB)
    constexpr uint32_t qBrcbZOff   = 0x18300U; // MB1 BG3 (4 KiB)
    constexpr uint32_t tmpMinAOff  = 0x1A000U; // MB1 BG0 (4 KiB)
    constexpr uint32_t tmpMinBOff  = 0x1B000U; // MB1 BG0 (4 KiB, A^B == 0x1000U)
    constexpr uint32_t maskAOff    = 0x1C000U; // MB1 BG0 (256 B)
    constexpr uint32_t maskBOff    = 0x1C100U; // MB1 BG1 (256 B, A^B == 0x100U)
    constexpr uint32_t origIdxOff  = 0x1CA00U; // MB1 BG2 (512 B)
    constexpr uint32_t scratchOff  = 0x1E000U; // MB1 BG0 (32 B)
    constexpr uint32_t rCmpOff     = 0x1E020U; // MB1 BG0 (32 B — untouched by BitsToHalf@scratchOff!)

    constexpr uint32_t xyz128Off   = 0x20000U; // MB2 BG0..2 (768 B)
    constexpr uint32_t sqTmp128Off = 0x26A00U; // MB2 BG2 (32 KiB)

    static_assert(minDistOff + 4096U <= dMatOff && dMatOff + 32768U <= qBrcbXOff &&
                  qBrcbYOff + 4096U <= pairsOff && pairsOff + 512U <= 0x10000U, "F2 C128 MB0");
    static_assert(diff128Off + 32768U <= qBrcbZOff && (tmpMinAOff ^ tmpMinBOff) == 0x1000U &&
                  (maskAOff ^ maskBOff) == 0x100U && origIdxOff + 512U <= scratchOff &&
                  rCmpOff + 32U <= outIdxOff, "F2 C128 MB1");
    static_assert(xyz128Off + 768U <= negZOff &&
                  rawAoSOff + 12288U <= sqTmp128Off && sqTmp128Off + 32768U <= 194560U, "F2 C128 MB2");

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = 16ULL;
#endif
    const uint32_t topBits = FpsRawLoadUbU32(scratchOff);
    const uint32_t rCmp    = FpsRawLoadUbU32(rCmpOff);
    if (__builtin_expect((topBits < 0x0400U) || (topBits >= 0x7C00U), 0)) {
        FPS_V259_INC(fp16C128Res); FPS_V258_INC(fp16C128Res);
        return rCmp + 1U;
    }

    FpsBmDupHalfBitsOff(origIdxOff, 0x0000U, 2U);
    FpsBmDupHalfBitsOff(xyz128Off, 0x0000U, 3U);

    // Step 1: Calibrated R_EARLY=88(92) Bsearch (71/72 = 98.6% C128 across 6/6 dists, 0 shadow cliff!)
    constexpr uint32_t kSpanBits = 0x02C0U;
    constexpr uint32_t kSpanHi   = 0x01A0U;
    constexpr uint32_t kWideSpan = 0x0900U;
    constexpr uint32_t kTargetLo = 120U;
    const uint32_t remRounds = FIXED_K - 1U - rCmp;
    uint32_t lo = (topBits > (0x0400U + kSpanBits)) ? (topBits - kSpanBits) : 0x0400U;
    uint32_t hi = (topBits > (0x0400U + kSpanHi))   ? (topBits - kSpanHi)   : topBits;
    if (hi <= lo) { hi = topBits; }
    uint32_t bestThr = 0U;
    uint32_t bestCnt = 0U;
    uint32_t curMaskOff = maskAOff;
    uint32_t curMinDst  = tmpMinAOff;

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t step = 0U; step < 7U; ++step) {
        const uint32_t mid = (lo + hi) >> 1U;
        FpsBmDupHalfBitsOff(curMinDst, 0x0000U, 1U);
        const half thH = FpsBmV258BitsToHalfViaUb(scratchOff, static_cast<uint16_t>(mid));
        FpsBmFnVcmpvsGeHalfOff(curMaskOff, minDistOff, thH, rep1);
        VecBarrier();
        const uint32_t nAct = FpsBmV257CountMaskViaVreduceHalf<FIXED_N>(curMinDst, minDistOff, curMaskOff);
        if (step == 0U) {
            if (nAct < kTargetLo) {
                lo = (topBits > (0x0400U + kWideSpan)) ? (topBits - kWideSpan) : 0x0400U;
            } else if (nAct > 128U) {
                hi = topBits;
            }
        }
        if (nAct > 128U) {
            lo = mid + 1U;
        } else {
            if ((nAct > bestCnt) && (nAct > 0U)) {
                bestCnt = nAct;
                bestThr = mid;
                curMaskOff ^= 0x100U;
                curMinDst  ^= 0x1000U;
            }
            hi = (mid > 0x0400U) ? (mid - 1U) : 0x0400U;
            if (nAct >= kTargetLo) {
                break;
            }
        }
    }
    if (__builtin_expect((bestThr == 0U) || (bestCnt < remRounds) || (bestCnt > 128U), 0)) {
        FPS_V259_INC(fp16C128Res); FPS_V258_INC(fp16C128Res);
        return rCmp + 1U;
    }
    const uint32_t bestMaskOff = curMaskOff ^ 0x100U;
    const uint32_t bestMinDst  = curMinDst  ^ 0x1000U;

    // Step 2: Compact -x, -y, -z (xyz128Off hoisted before Step-1 -> -1 BAR!)
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(FIXED_N));
#endif
    FpsBmV257ReduceHalfTo128Off<FIXED_N>(xyz128Off,        negXOff, bestMaskOff);
    FpsBmV257ReduceHalfTo128Off<FIXED_N>(xyz128Off + 256U, negYOff, bestMaskOff);
    FpsBmV257ReduceHalfTo128Off<FIXED_N>(xyz128Off + 512U, negZOff, bestMaskOff);
    FpsBmGenSetMask128Norm();
    VecBarrier();

    // Step 3: Dynamic-Row 0-CFLT Bare-Metal FP16 dMat128 (0 BAR after Vadd(dMat) -> Copy16Bg+Vcmax(1) >= 37c!)
    const uint8_t dRows     = (bestCnt < 16U) ? uint8_t(16U) : static_cast<uint8_t>(bestCnt);
    const uint8_t vbrcbReps = static_cast<uint8_t>((static_cast<uint32_t>(dRows) + 7U) >> 3U);
    FPS_V263_ADD(f16C128DynRows, dRows);
    FpsBmV262VbrcbHalf(qBrcbXOff, xyz128Off,        vbrcbReps);
    FpsBmV262VbrcbHalf(qBrcbYOff, xyz128Off + 256U, vbrcbReps);
    FpsBmV262VbrcbHalf(qBrcbZOff, xyz128Off + 512U, vbrcbReps);
    VecBarrier();

    FpsBmV263VsubMat128xNHalf(diff128Off, xyz128Off,        qBrcbXOff, dRows);
    FpsBmGenVmulOff<half>(dMatOff,     diff128Off, diff128Off, dRows);
    FpsBmV263VsubMat128xNHalf(diff128Off, xyz128Off + 256U, qBrcbYOff, dRows);
    FpsBmGenVmulOff<half>(sqTmp128Off, diff128Off, diff128Off, dRows);
    FpsBmGenVaddOff<half>(diff128Off,  dMatOff,    sqTmp128Off, dRows);
    FpsBmV263VsubMat128xNHalf(dMatOff,    xyz128Off + 512U, qBrcbZOff, dRows);
    FpsBmGenVmulOff<half>(sqTmp128Off, dMatOff,    dMatOff,     dRows);
    FpsBmGenVaddOff<half>(dMatOff,     diff128Off, sqTmp128Off, dRows);
    FPS_V262_INC(f16C128BmStep3);

    // Step 4: 0-BAR Odd Peel (`rCmp in {90, 96}` -> BOTH even -> `startOutByte` ALWAYS 4 mod 8!) + Exact StoreUbU64 Pairs!
    constexpr uint32_t minDist128PadA = 0x10400U; // MB1 BG0..3 (dead diff128Off)
    constexpr uint32_t minDist128PadB = 0x26C00U; // MB2 BG0..3 (dead sqTmp128Off)
    const uint32_t startOutByte       = outIdxOff + ((rCmp + 1U) << 2U);
    constexpr uint32_t lastOutByte    = outIdxOff + ((FIXED_K - 1U) << 2U);
    const uint16_t thrU16 = static_cast<uint16_t>(bestThr);

    FpsBmV261Copy16BgHalf(minDist128PadB, bestMinDst);
    FpsBmGenVcmaxOff<half>(pairsOff, minDist128PadB, 1);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    FpsBmV245DecodeMaskToOrig64<16U>(origIdxOff, bestMaskOff);

    // Peel round `rCmp + 1` (always odd):
    {
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint16_t maxBits = 0U;
        uint32_t winIdx  = 0U;
        SharedReadReduceSprHalf(maxBits, winIdx);
        if (__builtin_expect((maxBits < thrU16) || (maxBits >= 0x7C00U), 0)) {
            FPS_V259_INC(fp16C128Res); FPS_V258_INC(fp16C128Res);
            return rCmp + 1U;
        }
        const uint32_t localWin = winIdx & 127U;
        FpsBmV261Vmin16NoBarHalf(minDist128PadA, minDist128PadB, dMatOff, localWin);
        FpsBmGenVcmaxOff<half>(pairsOff, minDist128PadA, 1);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        FpsBmM1StoreUbU32(startOutByte, FpsRawLoadUbU32(origIdxOff + (localWin << 2U)));
    }

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t outByte = startOutByte + 4U; (outByte + 4U) <= lastOutByte; outByte += 8U) {
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint16_t maxE = 0U;
        uint32_t winE = 0U;
        SharedReadReduceSprHalf(maxE, winE);
        if (__builtin_expect((maxE < thrU16) || (maxE >= 0x7C00U), 0)) {
            FPS_V259_INC(fp16C128Res); FPS_V258_INC(fp16C128Res);
            return (outByte - outIdxOff) >> 2U;
        }
        const uint32_t locE = winE & 127U;
        FpsBmV261Vmin16NoBarHalf(minDist128PadB, minDist128PadA, dMatOff, locE);
        FpsBmGenVcmaxOff<half>(pairsOff, minDist128PadB, 1);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        const uint32_t origE = FpsRawLoadUbU32(origIdxOff + (locE << 2U));

        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint16_t maxO = 0U;
        uint32_t winO = 0U;
        SharedReadReduceSprHalf(maxO, winO);
        if (__builtin_expect((maxO < thrU16) || (maxO >= 0x7C00U), 0)) {
            FpsBmM1StoreUbU32(outByte, origE);
            FPS_V259_INC(fp16C128Res); FPS_V258_INC(fp16C128Res);
            return ((outByte + 4U) - outIdxOff) >> 2U;
        }
        const uint32_t locO = winO & 127U;
        if (__builtin_expect((outByte + 4U) != lastOutByte, 1)) {
            FpsBmV261Vmin16NoBarHalf(minDist128PadA, minDist128PadB, dMatOff, locO);
            FpsBmGenVcmaxOff<half>(pairsOff, minDist128PadA, 1);
            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        }
        const uint32_t origO = FpsRawLoadUbU32(origIdxOff + (locO << 2U));
        FpsBmM1StoreUbU64(outByte, (static_cast<uint64_t>(origO) << 32U) | static_cast<uint64_t>(origE));
        FPS_V262_INC(f16C128U64Pairs);
    }
    FPS_V277_INC(f2_c5C128Hits);
    FPS_V261_INC(f16NoBarC128);
    FPS_V259_INC(fp16C128Hits); FPS_V258_INC(fp16C128Hits);
    return 0U;
}

template <uint32_t FIXED_N, uint32_t FIXED_K, uint32_t STOP_R>
__aicore__ inline __attribute__((always_inline)) void FpsFastHalfLongKModeB_N1(
    GM_ADDR pointsAddr, GM_ADDR idxAddr)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if constexpr (FIXED_N == 2048U) {
    const uint32_t batchIdx = FastModeBatchIdx();
    const uintptr_t unalignedBits =
        (reinterpret_cast<uintptr_t>(pointsAddr) | reinterpret_cast<uintptr_t>(idxAddr)) & 31U;
    if (__builtin_expect(unalignedBits != 0U, 0)) {
        InitSocState();
        RunGeneralInUbBatchCore<0>(true, pointsAddr, idxAddr, batchIdx, FIXED_N, FIXED_K);
        PipeBarrier<PIPE_ALL>();
        return;
    }
    const __gm__ half* const ptH =
        reinterpret_cast<const __gm__ half*>(pointsAddr) +
        static_cast<uint64_t>(batchIdx) * (static_cast<uint64_t>(FIXED_N) * 3ULL);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    if constexpr (FIXED_N == 2048U) {
        AscendC::PreLoadImpl(reinterpret_cast<void*>(&FpsFastHalfRot4QLeaf<FIXED_N>), static_cast<int64_t>(3));
    } else {
        AscendC::PreLoadImpl(reinterpret_cast<void*>(&FpsFastHalfShortKLeaf<FIXED_N>), static_cast<int64_t>(2));
    }
    AscendC::PreLoadImpl(reinterpret_cast<void*>(&FpsFastHalfCompact128Leaf<FIXED_N>), static_cast<int64_t>(2));
#endif
    FpsFastHalf2WayPrologueInline<FIXED_N>(ptH);
    uint32_t st = 1U;
    if constexpr (FIXED_N == 2048U) {
        st = FpsFastHalfRot4QLeaf<FIXED_N>(FIXED_K, STOP_R);
    } else {
        st = FpsFastHalfShortKLeaf<FIXED_N>(FIXED_K, STOP_R);
    }
    if (st == 2U) {
        st = FpsFastHalfCompact128Leaf<FIXED_N>(FIXED_K, STOP_R);
        if (__builtin_expect(st != 0U, 0)) {
            st = FpsFastHalfResumeTailCold<FIXED_N>(FIXED_K, STOP_R, st);
        }
    }
    if (__builtin_expect(st != 0U, 0)) {
        FPS_V259_INC(fp16ShortKFb);
        FPS_V258_INC(fp16ShortKFb);
        FPS_V256_INC(fp16ShortKFb);
        PipeBarrier<PIPE_ALL>();
        RunGeneralInUbBatchCore<0>(true, pointsAddr, idxAddr, batchIdx, FIXED_N, FIXED_K);
        PipeBarrier<PIPE_ALL>();
        return;
    }
    SyncEvent0<HardEvent::S_MTE3>();
    __gm__ int32_t* const outPtr =
        reinterpret_cast<__gm__ int32_t*>(idxAddr) + static_cast<uint64_t>(batchIdx) * FIXED_K;
    FpsBmCopyUbToGm32B<int32_t>(outPtr, 0x1F000U, FIXED_K);
    FPS_V261_INC(modeB_f16Long);
    FPS_V259_INC(fp16ShortKAll);
    FPS_V258_INC(fp16ShortKAll);
    FPS_V256_INC(fp16ShortKHits);
    } else {
    const uint32_t batchIdx = FastModeBatchIdx();
    const uintptr_t unalignedBits =
        (reinterpret_cast<uintptr_t>(pointsAddr) | reinterpret_cast<uintptr_t>(idxAddr)) & 31U;
    if (__builtin_expect(unalignedBits != 0U, 0)) {
        FpsModeBColdGenFbHalf<FIXED_N, FIXED_K>(pointsAddr, idxAddr, batchIdx);
        return;
    }
    const __gm__ half* const ptH =
        reinterpret_cast<const __gm__ half*>(pointsAddr) +
        static_cast<uint64_t>(batchIdx) * (static_cast<uint64_t>(FIXED_N) * 3ULL);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    if constexpr (FIXED_N == 1024U) {
        AscendC::PreLoadImpl(reinterpret_cast<void*>(&FpsCase5F16ShortKV277<90U>), static_cast<int64_t>(4));
    } else {
        AscendC::PreLoadImpl(reinterpret_cast<void*>(&FpsFastHalfShortKLeaf<FIXED_N>), static_cast<int64_t>(2));
    }
#endif
    FpsFastHalf2WayPrologueInlineV263<FIXED_N>(ptH);
    uint32_t st = 1U;
    if constexpr (FIXED_N == 512U) {
        constexpr uint32_t kRCmp64 = 42U;
        st = FpsFastHalfShortKLeaf<512U>(FIXED_K, kRCmp64);
        if (st == 2U) {
            st = FpsFastHalfCompact64LeafV276<512U, 64U, kRCmp64>();
            if (__builtin_expect(st != 0U, 0)) {
                st = FpsFastHalfResumeTailCold<512U>(FIXED_K, kRCmp64, st);
            }
        }
    } else {
        st = FpsCase5F16ShortKV277<90U>();
        if (st == 2U) {
            st = FpsCase5F16C128LeafV277<0>();
            if (__builtin_expect(st != 0U, 0)) {
                const uint32_t rCmp5 = FpsRawLoadUbU32(0x1E020U);
                FPS_V277_INC(f2_c5ResumeCalls);
                st = FpsFastHalfResumeTailCold<1024U>(FIXED_K, rCmp5, st);
            }
        }
    }
    if (__builtin_expect(st != 0U, 0)) {
        FPS_V259_INC(fp16ShortKFb);
        FPS_V258_INC(fp16ShortKFb);
        FPS_V256_INC(fp16ShortKFb);
        FpsModeBColdGenFbHalf<FIXED_N, FIXED_K>(pointsAddr, idxAddr, batchIdx);
        return;
    }
    SyncEvent0<HardEvent::S_MTE3>();
    __gm__ int32_t* const outPtr =
        reinterpret_cast<__gm__ int32_t*>(idxAddr) + static_cast<uint64_t>(batchIdx) * FIXED_K;
    FpsBmCopyUbToGm32B<int32_t>(outPtr, 0x1F000U, FIXED_K);
    FPS_V261_INC(modeB_f16Long);
    FPS_V259_INC(fp16ShortKAll);
    FPS_V258_INC(fp16ShortKAll);
    FPS_V256_INC(fp16ShortKHits);
    }
}

__aicore__ inline __attribute__((always_inline)) void FpsBmVaddsI32V276Off(
    uint32_t dstOff, uint32_t srcOff, int32_t scalar, uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    int32_t s = scalar;
    vadds(
        reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(srcOff)),
        s, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
#else
    LocalTensor<uint32_t> dstU32(TPosition::VECCALC, dstOff, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<uint32_t> srcU32(TPosition::VECCALC, srcOff, static_cast<uint32_t>(reps) * 64U);
    const uint32_t sU32 = static_cast<uint32_t>(scalar);
    for (uint32_t r = 0U; r < static_cast<uint32_t>(reps); ++r) {
        const uint64_t c = AscendC::Hw().vecCycle++;
        AscendC::SimVecCheckReadBlock(srcOff + r * 256U, c, "VaddsI32V276");
        for (uint32_t lane = 0U; lane < 64U; ++lane) {
            dstU32.VecWriteElem(r * 64U + lane, srcU32.VecReadElem(r * 64U + lane) + sU32);
        }
        AscendC::SimVecRecordWriteBlock(dstOff + r * 256U, c, AscendC::Hw().vecPipeLatency);
    }
#endif
}

template <uint32_t SRC_N, uint32_t MID_N>
__aicore__ inline __attribute__((always_inline)) void FpsBmV276ReduceU32ToMidOff(
    uint32_t dstOff, uint32_t srcOff, uint32_t maskOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vreducev2(
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(srcOff)),
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskOff)),
        1, 1, 0, 8, 0);
#else
    const GatherMaskParams gm{1, 1, 8, 0};
    uint64_t rsvd = 0ULL;
    LocalTensor<uint32_t> mUb(TPosition::VECCALC, maskOff, (SRC_N + 31U) >> 5U);
    GatherMask(
        LocalTensor<uint32_t>(TPosition::VECCALC, dstOff, MID_N),
        LocalTensor<uint32_t>(TPosition::VECCALC, srcOff, SRC_N),
        mUb, true, SRC_N, gm, rsvd);
#if defined(STRICT_SIM_KERNEL_OPERATOR_H)
    assert(rsvd <= static_cast<uint64_t>(MID_N) && "V276 ReduceU32ToMidOff overflow!");
#endif
#endif
}

template <uint32_t R_COMP>
__aicore__
#if defined(__clang__)
__attribute__((noinline, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, aligned(128)))
#else
__attribute__((noinline))
#endif
uint32_t FpsCase9C128FromMidLeafV276();

template <uint32_t R_MID, uint32_t R_COMP>
__aicore__
#if defined(__clang__)
__attribute__((noinline, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, aligned(128)))
#else
__attribute__((noinline))
#endif
uint32_t FpsCase9Mid1024Rot4QLeafV276();

// E5 Part 1 Upgraded: VCG_REPS=32 (-1,000 VEC cyc!) + Hoisted Vmin(32U) + Adaptive R_MID=46(50) / R_COMP=96(98)!
template <uint32_t R_MID, uint32_t R_COMP>
__aicore__
#if defined(__clang__)
__attribute__((noinline, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, aligned(128)))
#else
__attribute__((noinline))
#endif
uint32_t FpsCase9P1ZeroSpillLeafV276()
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    FpsBmM1SetMask64Only();
    constexpr uint8_t  rep1      = 32U;
    constexpr uint8_t  repVax    = 32U;
    constexpr int32_t  VCG_REPS  = 32;   // Live-proven N=2048 kVcg=32 (22..25c RAW gap via 7c/rep vcmax!)
    constexpr int32_t  redReps   = 4;
    constexpr uint32_t kTieGuard = 32U;

    constexpr uint32_t outIdxOff     = 0x0C00U;
    constexpr uint32_t xShiftOff     = 0x2000U;
    constexpr uint32_t yShiftOff     = 0x4000U;
    constexpr uint32_t zShiftOff     = 0x6000U;
    constexpr uint32_t minDistOff    = 0x8000U;
    constexpr uint32_t sqZOff        = 0xB400U;
    constexpr uint32_t sqYOff        = 0xD400U;
    constexpr uint32_t dOff          = 0x10100U;
    constexpr uint32_t blkMaxOff     = 0x14500U;
    constexpr uint32_t xPosOff       = 0x15000U;
    constexpr uint32_t yPosOff       = 0x17000U;
    constexpr uint32_t zPosOff       = 0x19000U;
    constexpr uint32_t handoffOff    = 0x1B400U;
    constexpr uint32_t norm2Off      = 0x20200U;
    constexpr uint32_t pairsOff      = 0x22600U;
    constexpr uint32_t rawAoSOff     = 0x23000U;

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = 16ULL;
#endif
    FPS_V276_INC(e5P1Calls);

    float nq0x = 0.0f, nq0y = 0.0f, nq0z = 0.0f;
    FpsBmFnLoadNegPt3Off(rawAoSOff, 0U, nq0x, nq0y, nq0z);
    FpsBmFnVaddsOff(xPosOff, xShiftOff, nq0x, rep1);
    FpsBmFnVaddsOff(yPosOff, yShiftOff, nq0y, rep1);
    FpsBmFnVaddsOff(zPosOff, zShiftOff, nq0z, rep1);
    FpsBmFnVmulOff(norm2Off, xPosOff, xPosOff, rep1);
    FpsBmM1StoreUbU32(outIdxOff, 0U);
    FpsBmFnVmulOff(sqYOff,   yPosOff, yPosOff, rep1);
    FpsBmFnVmulOff(sqZOff,   zPosOff, zPosOff, rep1);
    FpsBmFnVaddOff(dOff,     norm2Off, sqYOff, rep1);
    FpsBmFnVmulsOff(xShiftOff, xPosOff, -2.0f, rep1);
    FpsBmFnVaddOff(norm2Off, dOff,     sqZOff, rep1);
    FpsBmFnVmulsOff(yShiftOff, yPosOff, -2.0f, rep1);
    FpsBmFnVaddsOff(minDistOff, norm2Off, 0.0f, rep1);
    FpsBmFnVmulsOff(zShiftOff, zPosOff, -2.0f, rep1);

    uint32_t eMin = 0U;
    uint32_t loE  = 21U;
    uint32_t spanE = 208U;
    constexpr uint32_t stopOutByte = outIdxOff + ((R_MID - 1U) << 2U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t outByte = outIdxOff + 4U; outByte <= stopOutByte; outByte += 4U) {
        const uint32_t base0 = outByte & 0xFFFFFC00U;
        const uint32_t mb1D  = base0 + 0x0F500U;
        const uint32_t mb2N  = base0 + 0x1F600U;

        FpsBmFnVcgmaxOff(mb1D + 0x4400U, base0 + 0x7400U, VCG_REPS);
#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
        VecBarrier();
#endif
        FpsBmFnVcmaxOff(mb2N + 0x2400U, mb1D + 0x4400U, redReps);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));

        uint32_t bestBits = 0U, winBlk8 = 0U;
        ReadReduceSpr<float>(bestBits, winBlk8);
        const uint32_t winIdx = FpsBmFnResolveBlk8SffOff(base0 + 0x7400U, winBlk8 & 255U, bestBits);
        const uint32_t ptB = winIdx << 2U;
        const float nq = FpsBmLoadUbF32(mb2N + ptB);
        const float qx = FpsBmLoadUbF32(mb1D + 0x4F00U + ptB);
        const float qy = FpsBmLoadUbF32(mb1D + 0x6F00U + ptB);
        const float qz = FpsBmLoadUbF32(mb1D + 0x8F00U + ptB);
        FpsBmFnVaddsOff(mb1D, mb2N, nq, rep1);
        uint32_t mb0P = base0 + 0x1400U;
        FpsBmFnVaxpyOff(mb1D, mb0P, qx, repVax);
        mb0P += 0x2000U;
        FpsBmFnVaxpyOff(mb1D, mb0P, qy, repVax);
        mb0P += 0x2000U;
        FpsBmFnVaxpyOff(mb1D, mb0P, qz, repVax);
        mb0P += 0x2000U;

        const uint32_t eCur = bestBits >> 23U;
        if (__builtin_expect((eCur - loE) > spanE, 0)) {
            VecBarrier();
            return 1U;
        }
        // Hoist Vmin(32U) BEFORE eMin/secondV check so 4-quarter scan runs completely inside Vmin shadow!
        FpsBmFnVminOff(mb0P, mb0P, mb1D, rep1);
        if (__builtin_expect(eMin == 0U, 0)) {
            eMin = eCur - 7U;
            loE = eMin;
            spanE = 254U - eMin;
        } else {
            const uint32_t r = (outByte - base0) >> 2U;
            if (__builtin_expect(((r == 8U) || (r == 20U)) && (eCur <= (eMin + 2U)), 0)) {
                VecBarrier();
                return 2U;
            }
            uint32_t secondV = 0U;
            const uint32_t winQ = (winBlk8 & 255U) >> 6U;
            for (uint32_t q = 0U; q < 4U; ++q) {
                if (q != winQ) {
                    const uint32_t qv = static_cast<uint32_t>(FpsBmM1LoadUbU64(mb2N + 0x2400U + (q << 3U)));
                    if (qv > secondV) { secondV = qv; }
                }
            }
            if (__builtin_expect((bestBits - secondV) <= kTieGuard, 0)) {
                VecBarrier();
                return 1U;
            }
        }
        FpsBmM1StoreUbU32(outByte, winIdx);
    }

    FpsBmFnVcgmaxOff(blkMaxOff, minDistOff, VCG_REPS);
#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    VecBarrier();
#endif
    FpsBmFnVcmaxOff(pairsOff, blkMaxOff, redReps);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
    uint32_t topBits = 0U, topBlk = 0U;
    ReadReduceSpr<float>(topBits, topBlk);
    const uint32_t eTop = topBits >> 23U;
    if (__builtin_expect((eTop < eMin) || (eTop > 254U), 0)) {
        return 1U;
    }
    const uint64_t handoff64 = (static_cast<uint64_t>(eMin << 23U) << 32U) | static_cast<uint64_t>(topBits);
    FpsBmM1StoreUbU64(handoffOff, handoff64);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    AscendC::PreLoadImpl(reinterpret_cast<void*>(&FpsCase9Mid1024Rot4QLeafV276<R_MID, R_COMP>), static_cast<int64_t>(4));
#endif
    return 3U;
}

// E5 Part 2: 2-BAR Lean Mid-1024 Compaction + 0-Spill 5-Op Rot4Q<1024> (`r = R_MID .. R_COMP-1`)
//   - Kills D3's 4 redundant BARs (6->2!), 32-rep Vcopy(norm2), 90-rep DupZero, and scalar BuildIota32 stall!
//   - Replaces flat Mid-1024 (214c/rd) with proven 0-spill Rot4Q<1024> (143c VEC + V_S(1) early-wakeup)!
//   - Preserves outIdx@0x00C00 & rawAoS@0x23000..0x28FFF 100% UNTOUCHED -> ZeroRedmaExactCold on any bail!
template <uint32_t R_MID, uint32_t R_COMP>
__aicore__
#if defined(__clang__)
__attribute__((noinline, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, aligned(128)))
#else
__attribute__((noinline))
#endif
uint32_t FpsCase9Mid1024Rot4QLeafV276()
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    FpsBmM1SetMask64Only();
    constexpr uint32_t SRC_N      = 2048U;
    constexpr uint32_t MID_N      = 1024U;
    constexpr uint8_t  repMid     = 16U;
    constexpr uint8_t  repVax     = 20U;
    constexpr uint32_t planeBytes = 0x2000U; // 8 KiB = 32 reps (16 valid + 16 mirror -> 0 DupZero, 0 UB poison!)
    constexpr uint32_t kTieGuard  = 32U;

    // 100%-Disjoint 3-MB/4-BG 0.00%-CFLT UB Map (preserves outIdx@0x00C00 & rawAoS@0x23000..0x28FFF!):
    constexpr uint32_t scratchOff   = 0x00000U; // MB0 (64 B)
    constexpr uint32_t maskMb0Off   = 0x00400U; // MB0 (256 B)
    constexpr uint32_t outIdxOff    = 0x00C00U; // MB0 (1 KiB — PRESERVED!)
    constexpr uint32_t midNeg2XOff  = 0x01000U; // MB0 BG0 (8 KiB: 16 valid + 16 mirror)
    constexpr uint32_t midNeg2YOff  = 0x03000U; // MB0 BG0 (8 KiB: +0x2000U)
    constexpr uint32_t midNeg2ZOff  = 0x05000U; // MB0 BG0 (8 KiB: +0x2000U)
    constexpr uint32_t midMinOff    = 0x07000U; // MB0 BG0 (4 KiB: +0x2000U — PRESERVED for C128!)
    constexpr uint32_t minDistInOff = 0x08000U; // MB0 (8 KiB input -> reused as iota32Off in Step 2!)
    constexpr uint32_t iota32Off    = 0x08000U; // MB0 (8 KiB Step-2 ONLY!)
    constexpr uint32_t tmpNorm2Off  = 0x0A200U; // MB0 BG2 (4 KiB Step-2 ONLY: 3-MB vreducev2 dst for norm2In!)

    constexpr uint32_t tmpMinAOff   = 0x10000U; // MB1 (8 KiB Step-1 ONLY)
    constexpr uint32_t tmpMinBOff   = 0x12000U; // MB1 (8 KiB Step-1 ONLY, A^B == 0x2000U)
    constexpr uint32_t dOff         = 0x10100U; // MB1 BG1 (5 KiB: 20 reps, Step-3 ONLY!)
    constexpr uint32_t pairsOff     = 0x12300U; // MB1 BG3 (512 B, Step-3 ONLY!)
    constexpr uint32_t seedOff      = 0x14000U; // MB1 (256 B Step-2 iota32 seed)
    constexpr uint32_t maskMb1Off   = 0x14400U; // MB1 (256 B Step-2 mask copy for norm2In!)
    constexpr uint32_t xPosInOff    = 0x15000U; // MB1 (8 KiB input)
    constexpr uint32_t yPosInOff    = 0x17000U; // MB1 (8 KiB input)
    constexpr uint32_t zPosInOff    = 0x19000U; // MB1 (8 KiB input)
    constexpr uint32_t handoffOff   = 0x1B400U; // MB1 (256 B — PRESERVED for C128!)
    constexpr uint32_t midIdx32Off  = 0x1C000U; // MB1 (4 KiB — PRESERVED for C128!)

    constexpr uint32_t norm2InOff   = 0x20200U; // MB2 BG2 (8 KiB input — read directly by vreducev2!)
    constexpr uint32_t rawAoSOff    = 0x23000U; // MB2 (24 KiB -> 0x28FFF — UNTOUCHED FOREVER!)
    constexpr uint32_t maskAOff     = 0x29000U; // MB2 (256 B Step-1/2)
    constexpr uint32_t maskBOff     = 0x29100U; // MB2 (256 B A^B == 0x100U)
    constexpr uint32_t midXPosOff   = 0x29400U; // MB2 (4 KiB — PRESERVED for C128!)
    constexpr uint32_t midYPosOff   = 0x2A400U; // MB2 (4 KiB — PRESERVED for C128!)
    constexpr uint32_t midZPosOff   = 0x2B400U; // MB2 (4 KiB — PRESERVED for C128!)
    constexpr uint32_t midNorm2Off  = 0x2C600U; // MB2 BG2 (7 KiB: 16 valid + 12 mirror -> 0x2E1FF!)

    static_assert(outIdxOff + 1024U == midNeg2XOff &&
                  midNeg2XOff + planeBytes == midNeg2YOff &&
                  midNeg2YOff + planeBytes == midNeg2ZOff &&
                  midNeg2ZOff + planeBytes == midMinOff &&
                  midMinOff + 4096U == minDistInOff &&
                  minDistInOff + 8192U <= tmpNorm2Off && tmpNorm2Off + 4096U <= 0x10000U, "E5 MidRot4Q MB0");
    static_assert((tmpMinAOff ^ tmpMinBOff) == 0x2000U && tmpMinBOff + 8192U <= seedOff &&
                  seedOff + 256U <= maskMb1Off && maskMb1Off + 256U <= xPosInOff &&
                  zPosInOff + 8192U <= handoffOff && handoffOff + 256U <= midIdx32Off &&
                  midIdx32Off + 4096U <= 0x20000U && dOff + 20U * 256U <= pairsOff, "E5 MidRot4Q MB1");
    static_assert(rawAoSOff + 24576U <= maskAOff && (maskAOff ^ maskBOff) == 0x100U &&
                  maskBOff + 256U <= midXPosOff && midXPosOff + 4096U == midYPosOff &&
                  midYPosOff + 4096U == midZPosOff && midZPosOff + 4096U <= midNorm2Off &&
                  midNorm2Off + 28U * 256U <= 194560U, "E5 MidRot4Q MB2");
    static_assert(((midNeg2XOff >> 8U) & 3U) == 0U && ((dOff >> 8U) & 3U) == 1U &&
                  ((midNorm2Off >> 8U) & 3U) == 2U && ((pairsOff >> 8U) & 3U) == 3U, "E5 MidRot4Q 4-BG");

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = 16ULL;
#endif
    FPS_V276_INC(e5Mid1024Calls);

    const uint64_t handoff64 = FpsBmM1LoadUbU64(handoffOff);
    const uint32_t topBits   = static_cast<uint32_t>(handoff64);
    const uint32_t eMinBits  = static_cast<uint32_t>(handoff64 >> 32U);
    if (__builtin_expect((topBits - 0x01200001U) >= (0x7F800000U - 0x01200001U), 0)) {
        return 1U;
    }

    // Step 1: Calibrated Fast Bsearch (`cap = 1024`, Step-0 mid = topBits - 0x00A00000 -> 1-2 BAR hit!)
    constexpr uint32_t kSpanLo   = 0x00E00000U;
    constexpr uint32_t kSpanHi   = 0x00600000U;
    constexpr uint32_t kTargetLo = 928U;
    uint32_t lo = (topBits > (0x01200001U + kSpanLo)) ? (topBits - kSpanLo) : 0x01200001U;
    uint32_t hi = (topBits > (0x01200001U + kSpanHi)) ? (topBits - kSpanHi) : topBits;
    if (hi <= lo) { hi = topBits; }
    uint32_t bestT = 0U;
    uint32_t bestC = 0U;
    uint32_t curMaskOff = maskAOff;
    uint32_t curMinDst  = tmpMinAOff;

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t step = 0U; step < 5U; ++step) {
        const uint32_t mid = lo + ((hi - lo) >> 1U);
        FpsBmV245StoreScratchU32(scratchOff, mid);
        FpsBmFnDupZeroOff(curMinDst, repMid);
        const float thF = FpsBmV245LoadScratchF32(scratchOff);
        FpsBmFnVcmpvsGeOff(curMaskOff, minDistInOff, thF, 32U);
        VecBarrier();
        const uint32_t nAct = FpsBmV245CountMaskViaVreduce<SRC_N>(curMinDst, minDistInOff, curMaskOff);
        if (step == 0U) {
            if (nAct < kTargetLo) {
                const uint32_t wideSpan = kSpanLo * 3U;
                lo = (topBits > (0x01200001U + wideSpan)) ? (topBits - wideSpan) : 0x01200001U;
            } else if (nAct > MID_N) {
                hi = topBits;
            }
        }
        if (nAct > MID_N) {
            lo = mid + 1U;
        } else {
            if ((nAct >= bestC) && (nAct > 0U)) {
                bestC = nAct;
                bestT = mid;
                curMaskOff ^= 0x100U;
                curMinDst  ^= 0x2000U;
            }
            hi = (mid > 0x01200001U) ? (mid - 1U) : 0x01200001U;
            if (nAct >= kTargetLo) {
                break;
            }
        }
    }
    if (__builtin_expect((bestT == 0U) || (bestC < (128U - R_MID)) || (bestC > MID_N), 0)) {
        return 1U;
    }
    const uint32_t bestMaskOff = curMaskOff ^ 0x100U;
    const uint32_t bestMinDst  = curMinDst  ^ 0x2000U;

    // Step 2: 2-BAR Lean Hardware Compaction (0 Vcopy(norm2,32), 0 DupZero(midNeg2/midMin), hidden iota32 seed!)
    FpsBmFnDupZeroOff(midXPosOff,  16U);
    FpsBmFnDupZeroOff(midYPosOff,  16U);
    FpsBmFnDupZeroOff(midZPosOff,  16U);
    FpsBmFnDupZeroOff(midIdx32Off, 16U);
    FpsBmFnDupZeroOff(tmpNorm2Off, 16U);
    FpsBmFnVcopyI32Off(maskMb0Off, bestMaskOff, 1U);
    FpsBmFnVcopyI32Off(maskMb1Off, bestMaskOff, 1U);
    FpsBmFnVcopyI32Off(midMinOff,  bestMinDst, repMid);
    // Scalar seed stores run completely hidden inside the 98c PIPE_V wave above:
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t w = 0U; w < 32U; ++w) {
        const uint32_t b = w << 1U;
        FpsBmM1StoreUbU64(seedOff + (w << 3U), static_cast<uint64_t>(b) | (static_cast<uint64_t>(b + 1U) << 32U));
    }
    SyncEvent0<HardEvent::S_V>();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = 0U; r < 32U; ++r) {
        FpsBmVaddsI32V276Off(iota32Off + (r << 8U), seedOff, static_cast<int32_t>(r << 6U), 1U);
    }
    VecBarrier(); // BAR #1 of Step 2

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(SRC_N));
#endif
    FpsBmV276ReduceU32ToMidOff<SRC_N, MID_N>(midXPosOff,  xPosInOff,  maskMb0Off);
    FpsBmV276ReduceU32ToMidOff<SRC_N, MID_N>(midYPosOff,  yPosInOff,  maskMb0Off);
    FpsBmV276ReduceU32ToMidOff<SRC_N, MID_N>(midZPosOff,  zPosInOff,  maskMb0Off);
    FpsBmV276ReduceU32ToMidOff<SRC_N, MID_N>(tmpNorm2Off, norm2InOff, maskMb1Off);
    FpsBmV276ReduceU32ToMidOff<SRC_N, MID_N>(midIdx32Off, iota32Off,  bestMaskOff);
    DeinterleaveAoS3RawEndBmFp32();
    FpsBmFnDupZeroOff(dOff + 0x1000U, 4U); // zero dOff[16..19] for repVax=20 (0 extra BAR!)
    VecBarrier(); // BAR #2 of Step 2

    // Build circular mirrored midNeg2X/Y/Z (32 reps = 8 KiB) + midNorm2 (28 reps = 7 KiB) — 0 BAR needed after!
    FpsBmFnVmulsOff(midNeg2XOff,           midXPosOff, -2.0f, repMid);
    FpsBmFnVmulsOff(midNeg2XOff + 0x1000U, midXPosOff, -2.0f, repMid);
    FpsBmFnVmulsOff(midNeg2YOff,           midYPosOff, -2.0f, repMid);
    FpsBmFnVmulsOff(midNeg2YOff + 0x1000U, midYPosOff, -2.0f, repMid);
    FpsBmFnVmulsOff(midNeg2ZOff,           midZPosOff, -2.0f, repMid);
    FpsBmFnVmulsOff(midNeg2ZOff + 0x1000U, midZPosOff, -2.0f, repMid);
    FpsBmFnVcopyI32Off(midNorm2Off,           tmpNorm2Off, repMid);
    FpsBmFnVcopyI32Off(midNorm2Off + 0x1000U, tmpNorm2Off, 12U);

    // Step 3: 0-Spill 5-Op Rot4Q<1024> + V_S(1) Early Wakeup (`r = R_MID .. R_COMP-1`)!
    // (4 quarter Vcmax(4) scans take ~204c on midMinOff [MB0], guaranteeing >>16c RAW before Vadds/Vaxpy read midNeg2/midNorm2!)
    const uint32_t midThrPlus = bestT + kTieGuard;
    const uint32_t tGuardBits = (midThrPlus > eMinBits) ? midThrPlus : eMinBits;
    const int32_t  tGuardS    = static_cast<int32_t>(tGuardBits);
    constexpr uint32_t qShift  = 8U;
    constexpr int32_t  qBlocks = 4;

    uint64_t s0 = 0ULL, s1 = 0ULL, s2 = 0ULL;
    FpsBmFnVcmaxOff(pairsOff, midMinOff, qBlocks);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t q = 0U; q < 3U; ++q) {
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t qb = 0U, qi = 0U;
        ReadReduceSpr<float>(qb, qi);
        if (__builtin_expect((qb & 0x7FFFFFFFU) >= 0x7F800000U, 0)) {
            return 1U;
        }
        if (q == 2U) {
            SetFlag<HardEvent::V_S>(static_cast<event_t>(1));
        }
        FpsBmFnVcmaxOff(pairsOff, midMinOff + ((q + 1U) << 10U), qBlocks);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));

        const uint32_t preX = static_cast<uint32_t>(static_cast<uint16_t>(~(q << qShift)));
        const uint64_t rq = (static_cast<int32_t>(qb) >= tGuardS)
            ? ((static_cast<uint64_t>(qb) << 32U) | static_cast<uint64_t>((preX ^ (qi & 255U)) << 16U))
            : 0ULL;
        if (rq > s0) { s2 = s1; s1 = s0; s0 = rq; }
        else if (rq > s1) { s2 = s1; s1 = rq; }
        else { s2 = rq; }
    }

    uint32_t curPreXor16 = static_cast<uint32_t>(static_cast<uint16_t>(~(3U << qShift)));
    constexpr uint32_t startOutByte = outIdxOff + (R_MID << 2U);
    constexpr uint32_t stopOutByte  = outIdxOff + (R_COMP << 2U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t outByte = startOutByte; outByte <= stopOutByte; outByte += 4U) {
        // V_S(1) early wakeup: hides 4x MB2 Pt4 loads + MB0 clean check behind Vcmax(4) (~51c)!
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(1));
        uint32_t winIdx = (~static_cast<uint32_t>(s0 >> 16U)) & 1023U;
        const uint32_t s0PtB = winIdx << 2U;
        uint32_t gB = (winIdx & 0x300U) << 2U;
        float nq = FpsBmLoadUbF32(midNorm2Off + s0PtB);
        float qx = FpsBmLoadUbF32(midXPosOff  + s0PtB);
        float qy = FpsBmLoadUbF32(midYPosOff  + s0PtB);
        float qz = FpsBmLoadUbF32(midZPosOff  + s0PtB);
        const uint32_t s0Top = static_cast<uint32_t>(s0 >> 32U);
        const uint32_t curS0Bits = FpsRawLoadUbU32(midMinOff + s0PtB);
        const bool s0IsClean = (curS0Bits == s0Top) && (s0 != 0ULL);
        const uint32_t s1Top = static_cast<uint32_t>(s1 >> 32U);
        const bool notLast = (outByte != stopOutByte);
        const uint32_t fp1Thresh = (s0IsClean && (s0Top > s1Top) && ((s0Top - s1Top) > kTieGuard) && notLast)
            ? (s0Top - kTieGuard) : 0U;

        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t hBits = 0U, hIdx = 0U;
        ReadReduceSpr<float>(hBits, hIdx);

        uint64_t n0 = s1, n1 = s2, n2 = 0ULL;
        if (__builtin_expect(hBits < fp1Thresh, 1)) {
            FpsBmFnVaddsOff(dOff, midNorm2Off + gB, nq, repMid);
            FPS_V276_INC(e5MidRot4qFp1);
            n2 = (static_cast<uint64_t>(hBits) << 32U) | (static_cast<uint64_t>(hIdx & 255U) << 16U) | 1ULL;
        } else {
            if (__builtin_expect((hBits & 0x7FFFFFFFU) >= 0x7F800000U, 0)) {
                return 1U;
            }
            const int32_t hBitsS = static_cast<int32_t>(hBits);
            const uint32_t hXor16 = curPreXor16 ^ (hIdx & 255U);
            if (__builtin_expect((hBits > s0Top) && ((hBits - s0Top) > kTieGuard) &&
                                 (hBitsS >= tGuardS) && notLast, 1)) {
                winIdx = (~hXor16) & 1023U;
                n2 = s0;
            } else {
                const uint64_t s0Checked = s0 | static_cast<uint64_t>(s0IsClean);
                uint64_t kCur = (hBitsS >= tGuardS)
                    ? ((static_cast<uint64_t>(hBits) << 32U) | static_cast<uint64_t>((hXor16 << 16U) | 1U))
                    : 0ULL;
                uint64_t bestKey = (kCur > s0Checked) ? kCur : s0Checked;
                n2 = (kCur > s0Checked) ? s0Checked : kCur;
                bool knownDirty = (bestKey == s0Checked) && (s0Checked != 0ULL) && ((s0Checked & 1ULL) == 0ULL);
                while ((bestKey > 0ULL) && ((bestKey & 1ULL) == 0ULL)) {
                    const uint32_t candIdx = (~static_cast<uint32_t>(bestKey >> 16U)) & 1023U;
                    if (!knownDirty) {
                        const uint32_t candTop = static_cast<uint32_t>(bestKey >> 32U);
                        if (FpsRawLoadUbU32(midMinOff + (candIdx << 2U)) == candTop) {
                            bestKey |= 1ULL;
                            break;
                        }
                    }
                    knownDirty = false;
                    const uint32_t gDirty = (candIdx >> qShift) & 3U;
                    FpsBmFnVcmaxOff(pairsOff, midMinOff + (gDirty << 10U), qBlocks);
                    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
                    const uint32_t dirtyPreXor16 = static_cast<uint32_t>(static_cast<uint16_t>(~(gDirty << qShift)));
                    uint64_t m0k = n0;
                    if (n2 > n0) { m0k = n2; }
                    else if (n2 > n1) { n0 = n2; }
                    else { n0 = n1; n1 = n2; }
                    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
                    uint32_t dBits = 0U, dIdx = 0U;
                    ReadReduceSpr<float>(dBits, dIdx);
                    if (__builtin_expect((dBits & 0x7FFFFFFFU) >= 0x7F800000U, 0)) {
                        return 1U;
                    }
                    kCur = (static_cast<int32_t>(dBits) >= tGuardS)
                        ? ((static_cast<uint64_t>(dBits) << 32U) | static_cast<uint64_t>(((dirtyPreXor16 ^ (dIdx & 255U)) << 16U) | 1U))
                        : 0ULL;
                    bestKey = (kCur > m0k) ? kCur : m0k;
                    n2      = (kCur > m0k) ? m0k : kCur;
                }
                if (__builtin_expect(bestKey == 0ULL, 0)) {
                    return 1U;
                }
                const uint32_t topBits2 = static_cast<uint32_t>(bestKey >> 32U);
                const uint64_t runK = (n2 > n0) ? n2 : n0;
                const uint32_t runBits = static_cast<uint32_t>(runK >> 32U);
                if (__builtin_expect((topBits2 < tGuardBits) || ((topBits2 - runBits) <= kTieGuard), 0)) {
                    return 1U;
                }
                if (!notLast) {
                    FpsBmM1StoreUbU32(handoffOff + 0U, topBits2);
                    FpsBmM1StoreUbU32(handoffOff + 4U, eMinBits);
                    FpsBmM1StoreUbU32(handoffOff + 8U, bestT);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
                    AscendC::PreLoadImpl(reinterpret_cast<void*>(&FpsCase9C128FromMidLeafV276<R_COMP>), static_cast<int64_t>(4));
#endif
                    FPS_V276_INC(e5Mid1024Hits);
                    return 3U;
                }
                winIdx = (~static_cast<uint32_t>(bestKey >> 16U)) & 1023U;
                n0 &= ~1ULL; n1 &= ~1ULL; n2 &= ~1ULL;
            }
            const uint32_t ptB = winIdx << 2U;
            gB = (winIdx & 0x300U) << 2U;
            nq = FpsBmLoadUbF32(midNorm2Off + ptB);
            qx = FpsBmLoadUbF32(midXPosOff  + ptB);
            qy = FpsBmLoadUbF32(midYPosOff  + ptB);
            qz = FpsBmLoadUbF32(midZPosOff  + ptB);
            FpsBmFnVaddsOff(dOff, midNorm2Off + gB, nq, repMid);
        }

        // Single-base MB0 stepping PIPE_V tail (blocks LICM spills -> 0 loop spills!):
        uint32_t mb0P = gB + midNeg2XOff;
        FpsBmFnVaxpyOff(dOff, mb0P, qx, repVax);
        mb0P += planeBytes;
        FpsBmFnVaxpyOff(dOff, mb0P, qy, repVax);
        mb0P += planeBytes;
        FpsBmFnVaxpyOff(dOff, mb0P, qz, repVax);
        mb0P += planeBytes;
        const uint32_t loReps = gB >> 8U;
        const uint32_t hiReps = 16U - loReps;
        FpsBmFnVminOff(mb0P, mb0P, dOff, static_cast<uint8_t>(hiReps));
        if (loReps != 0U) {
            FpsBmFnVminOff(midMinOff, midMinOff, dOff + (hiReps << 8U), static_cast<uint8_t>(loReps));
        }
        SetFlag<HardEvent::V_S>(static_cast<event_t>(1));
        FpsBmFnVcmaxOff(pairsOff, mb0P, qBlocks);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));

        if (__builtin_expect((n2 & 1ULL) != 0ULL, 1)) {
            const uint32_t hb = static_cast<uint32_t>(n2 >> 32U);
            const uint32_t hi = static_cast<uint32_t>(n2 >> 16U) & 255U;
            n2 = (static_cast<int32_t>(hb) >= tGuardS)
                ? ((static_cast<uint64_t>(hb) << 32U) | static_cast<uint64_t>((curPreXor16 ^ hi) << 16U))
                : 0ULL;
        }
        const uint32_t origPt = FpsRawLoadUbU32(midIdx32Off + (winIdx << 2U));
        FpsBmM1StoreUbU32(outByte, origPt);
        curPreXor16 = static_cast<uint32_t>(static_cast<uint16_t>(~(winIdx & 0x300U)));

        uint64_t m0 = n0, m1 = n1, m2 = n2;
        if (n2 > n0) { m0 = n2; m1 = n0; m2 = n1; }
        else if (n2 > n1) { m1 = n2; m2 = n1; }
        s0 = m0; s1 = m1; s2 = m2;
    }
    return 1U;
}

// E5 Part 3: Lean 0-Spill Compact-128 Directly From Mid-1024 (`r = R_COMP .. 127`)
template <uint32_t R_COMP>
__aicore__
#if defined(__clang__)
__attribute__((noinline, aligned(128)))
#elif defined(__GNUC__)
__attribute__((noinline, aligned(128)))
#else
__attribute__((noinline))
#endif
uint32_t FpsCase9C128FromMidLeafV276()
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    FpsBmM1SetMask64Only();
    constexpr uint32_t MID_N     = 1024U;
    constexpr uint32_t kTieGuard = 32U;
    constexpr uint32_t kTargetLo = 118U;
    constexpr uint32_t kSpanLo   = 0x00580000U;
    constexpr uint32_t kSpanHi   = 0x001C0000U;

    // 100%-Disjoint 3-MB + ODD-BG 0.00%-CFLT UB Map (matches Mid1024Rot4Q outputs!):
    constexpr uint32_t scratchStep4Off = 0x00000U;
    constexpr uint32_t origIdx128Off   = 0x00200U; // MB0 (512 B: 128 x u32)
    constexpr uint32_t minDist128AOff  = 0x00500U; // MB0 BG1..2 ODD
    constexpr uint32_t redOutAOff      = 0x00700U; // MB0 BG3
    constexpr uint32_t tieMaskAOff     = 0x00800U; // MB0 BG0
    constexpr uint32_t outIdxOff       = 0x00C00U; // MB0 (1 KiB — PRESERVED!)
    constexpr uint32_t midMinOff       = 0x07000U; // MB0 (4 KiB input from Rot4Q<1024>, Step-1 ONLY)
    constexpr uint32_t diffBufOff      = 0x0A000U; // MB0 BG0 (16 KiB: 0x0A000..0x0DFFF)
    constexpr uint32_t xyz0Off         = 0x0E000U; // MB0 (1.5 KiB: 0x0E000..0x0E5FF)

    constexpr uint32_t dMat128Off      = 0x10000U; // MB1 BG0 (64 KiB, Step-3/4 ONLY!)
    constexpr uint32_t handoffOff      = 0x1B400U; // MB1 (read at entry BEFORE Step 3!)
    constexpr uint32_t midIdx32Off     = 0x1C000U; // MB1 (4 KiB input, Step-2 ONLY!)
    constexpr uint32_t maskAOff        = 0x1E000U; // MB1 (256 B, Step-1/2)
    constexpr uint32_t maskBOff        = 0x1E100U; // MB1 (256 B, A^B == 0x100U)

    constexpr uint32_t sqTmpOff        = 0x23100U; // MB2 BG1 (16 KiB: 0x23100..0x270FF, Step-3 ONLY!)
    constexpr uint32_t tmpMinAOff      = 0x24000U; // MB2 (4 KiB, Step-1/2 ONLY)
    constexpr uint32_t tmpMinBOff      = 0x25000U; // MB2 (4 KiB, Step-1/2 ONLY, A^B == 0x1000U)
    constexpr uint32_t qBrcbOff        = 0x27400U; // MB2 BG0 (3 KiB: 0x27400..0x27FFF, Step-3 ONLY)
    constexpr uint32_t xyz2Off         = 0x28400U; // MB2 BG0 (1.5 KiB: 0x28400..0x289FF, Step-3 ONLY)
    constexpr uint32_t maskMb2Off      = 0x28C00U; // MB2 (256 B, Step-2 ONLY)
    constexpr uint32_t midXPosOff      = 0x29400U; // MB2 (4 KiB input, Step-2 ONLY)
    constexpr uint32_t midYPosOff      = 0x2A400U; // MB2 (4 KiB input, Step-2 ONLY)
    constexpr uint32_t midZPosOff      = 0x2B400U; // MB2 (4 KiB input, Step-2 ONLY)
    constexpr uint32_t minDist128BOff  = 0x2E500U; // MB2 BG1..2 ODD (A^B == 0x2E000U!)
    constexpr uint32_t tieMaskBOff     = 0x2E800U; // MB2 BG0

    static_assert(origIdx128Off + 512U <= minDist128AOff && tieMaskAOff + 512U <= outIdxOff &&
                  midMinOff + 4096U <= diffBufOff && diffBufOff + 16384U == xyz0Off &&
                  xyz0Off + 1536U <= 0x10000U, "E5 C128Mid MB0");
    static_assert(sqTmpOff + 16384U <= qBrcbOff && qBrcbOff + 3072U <= xyz2Off &&
                  xyz2Off + 1536U <= maskMb2Off && maskMb2Off + 256U <= midXPosOff &&
                  midZPosOff + 4096U <= minDist128BOff && tieMaskBOff + 512U <= 194560U &&
                  (minDist128AOff ^ minDist128BOff) == 0x2E000U &&
                  (tieMaskAOff ^ tieMaskBOff) == 0x2E000U, "E5 C128Mid MB2");

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = 16ULL;
#endif

    const uint32_t topBits  = FpsRawLoadUbU32(handoffOff + 0U);
    const uint32_t eMinBits = FpsRawLoadUbU32(handoffOff + 4U);
    const uint32_t midThr   = FpsRawLoadUbU32(handoffOff + 8U);
    SyncEvent0<HardEvent::S_V>();
    if (__builtin_expect((topBits - 0x01200001U) >= (0x7F800000U - 0x01200001U), 0)) {
        return 4U;
    }

    FpsBmFnDupZeroOff(origIdx128Off, 2U);
    FpsBmFnDupZeroOff(xyz0Off, 6U);

    // Step 1: Calibrated Fast Bsearch on MID_N=1024 (16 reps -> 1-2 BAR hit!)
    uint32_t lo = (topBits > (0x01200001U + kSpanLo)) ? (topBits - kSpanLo) : 0x01200001U;
    uint32_t hi = (topBits > (0x01200001U + kSpanHi)) ? (topBits - kSpanHi) : topBits;
    if (hi <= lo) { hi = topBits; }
    uint32_t bestT = 0U;
    uint32_t bestC = 0U;
    uint32_t curMaskOff = maskAOff;
    uint32_t curMinDst  = tmpMinAOff;

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t step = 0U; step < 6U; ++step) {
        const uint32_t mid = lo + ((hi - lo) >> 1U);
        FpsBmV245StoreScratchU32(scratchStep4Off, mid);
        FpsBmFnDupZeroOff(curMinDst, 2U);
        const float thF = FpsBmV245LoadScratchF32(scratchStep4Off);
        FpsBmFnVcmpvsGeOff(curMaskOff, midMinOff, thF, 16U);
        VecBarrier();
        const uint32_t nAct = FpsBmV245CountMaskViaVreduce<MID_N>(curMinDst, midMinOff, curMaskOff);
        if (step == 0U) {
            if (nAct < kTargetLo) {
                const uint32_t wideSpan = kSpanLo * 3U;
                lo = (topBits > (0x01200001U + wideSpan)) ? (topBits - wideSpan) : 0x01200001U;
            } else if (nAct > 128U) {
                hi = topBits;
            }
        }
        if (nAct > 128U) {
            lo = mid + 1U;
        } else {
            if ((nAct >= bestC) && (nAct > 0U)) {
                bestC = nAct;
                bestT = mid;
                curMaskOff ^= 0x100U;
                curMinDst  ^= 0x1000U;
            }
            hi = (mid > 0x01200001U) ? (mid - 1U) : 0x01200001U;
            if (nAct >= kTargetLo) {
                break;
            }
        }
    }
    if (__builtin_expect((bestT == 0U) || (bestC < (128U - R_COMP)), 0)) {
        return 4U;
    }
    const uint32_t bestMaskOff = curMaskOff ^ 0x100U;
    const uint32_t bestMinDst  = curMinDst  ^ 0x1000U;

    // Step 2: 0-Scalar Compaction (`vreducev2<u32>`, 2 BARs)
    FpsBmFnVcopyI32Off(maskMb2Off, bestMaskOff, 1U);
    VecBarrier();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(MID_N));
#endif
    FpsBmV260ReduceF32To128Off<MID_N>(xyz0Off + 0U,    midXPosOff,  bestMaskOff);
    FpsBmV260ReduceF32To128Off<MID_N>(xyz0Off + 512U,  midYPosOff,  bestMaskOff);
    FpsBmV260ReduceF32To128Off<MID_N>(xyz0Off + 1024U, midZPosOff,  bestMaskOff);
    FpsBmV260ReduceF32To128Off<MID_N>(origIdx128Off,   midIdx32Off, maskMb2Off);
    DeinterleaveAoS3RawEndBmFp32();
    FpsBmFnVcopyI32Off(minDist128AOff, bestMinDst, 2U);
    VecBarrier();

    // Step 3: 0-BAR Hoisted-Vbrcb 3-MB 0.00%-CFLT Dynamic-Row dMat128 (-4 BARs, 0 xyz2 Vcopy!):
    constexpr uint32_t qBrcbHoistOff = 0x27600U;
    static_assert(sqTmpOff + 16384U <= qBrcbHoistOff &&
                  qBrcbHoistOff + 2U * 0x1200U + 4096U <= minDist128BOff, "0-BAR dMat128 qBrcbHoist layout");
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t a = 0U; a < 3U; ++a) {
        FpsBmV263VbrcbNF32(qBrcbHoistOff + a * 0x1200U, xyz0Off + (a << 9U), 16U);
    }
    const uint32_t nChunks = (bestC + 31U) >> 5U;
    if (bestC < 128U) { FPS_V263_INC(c9f32DynChunk3); }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t c = 0U; c < nChunks; ++c) {
        const uint32_t rem = bestC - (c << 5U);
        const uint8_t r8 = (rem >= 32U) ? uint8_t(32U) : ((rem < 16U) ? uint8_t(16U) : static_cast<uint8_t>(rem));
        const uint8_t r2 = static_cast<uint8_t>(r8 << 1U);
        const uint32_t dmChunk = dMat128Off + (c << 14U);
        const uint32_t qOffC   = qBrcbHoistOff + (c << 10U);
        uint32_t mulDst = diffBufOff;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t a = 0U; a < 3U; ++a) {
            FpsBmV263VsubMatNx128F32(dmChunk, xyz0Off + (a << 9U), qOffC + a * 0x1200U, r8);
            FpsBmM1VmulF32(mulDst, dmChunk, dmChunk, r2);
            if (a != 0U) {
                FpsBmM1VaddF32((a == 2U) ? dmChunk : diffBufOff, diffBufOff, sqTmpOff, r2);
            }
            mulDst = sqTmpOff;
        }
    }
    FpsBmFnVcmaxOff(minDist128BOff + 0x200U, minDist128AOff, 2);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));

    // Step 4: 0-BAR 4-Slot Cycle-3 Early-Fire Exact Guard Loop (`R_COMP..127`)
    const uint32_t tMinPlus   = bestT + kTieGuard;
    const uint32_t midPlus    = midThr + kTieGuard;
    uint32_t tGuardBits       = (tMinPlus > midPlus) ? tMinPlus : midPlus;
    if (eMinBits > tGuardBits) { tGuardBits = eMinBits; }
    const uint32_t tGuardSpan = 0x7F800000U - tGuardBits;
    constexpr uint32_t startOutByte = outIdxOff + (R_COMP << 2U);
    constexpr uint32_t lastOutByte  = outIdxOff + (127U << 2U);
    uint32_t curSrc = minDist128AOff;

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t outByte = startOutByte; outByte <= lastOutByte; outByte += 4U) {
        const uint32_t curDst = curSrc ^ 0x2E000U;
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t maxBits = 0U, winIdx = 0U;
        ReadReduceSpr<float>(maxBits, winIdx);
        winIdx &= 127U;
        FpsBmV245StoreScratchU32(scratchStep4Off, maxBits - kTieGuard);
        const bool hasNext = (outByte != lastOutByte);
        if (__builtin_expect(hasNext, 1)) {
            FpsBmFnVminOff(curDst, curSrc, dMat128Off + (winIdx << 9U), 2U);
        }
        const uint32_t wrSlot = (outByte & 8U) << 5U;
        const float tieTh = FpsBmV245LoadScratchF32(scratchStep4Off);
        FpsBmFnVcmpvsGeOff(curDst + 0x300U + wrSlot, curSrc, tieTh, 2U);
        if (__builtin_expect(hasNext, 1)) {
            FpsBmFnDupZeroOff((curDst == minDist128BOff) ? diffBufOff : sqTmpOff, 12U);
            FpsBmFnVcmaxOff(curSrc + 0x200U, curDst, 2);
            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        }
        bool prevTieBad = false;
        if (__builtin_expect(outByte >= (startOutByte + 8U), 1)) {
            prevTieBad = FpsV260TieBad128(curDst + 0x300U + (wrSlot ^ 0x100U));
        }
        const bool dropBad = ((maxBits - tGuardBits) >= tGuardSpan);
        if (__builtin_expect(prevTieBad || dropBad, 0)) {
            if (hasNext) {
                WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
            }
            VecBarrier();
            return 4U;
        }
        FpsBmM1StoreUbU32(outByte, FpsRawLoadUbU32(origIdx128Off + (winIdx << 2U)));
        curSrc = curDst;
    }

    VecBarrier();
    const uint32_t lastSlot = (lastOutByte & 8U) << 5U;
    const uint32_t prevSlot = lastSlot ^ 0x100U;
    const uint32_t lastTieBase = (curSrc ^ 0x2E000U) + 0x300U;
    const uint32_t prevTieBase = curSrc + 0x300U;
    if (__builtin_expect(FpsV260TieBad128(prevTieBase + prevSlot) || FpsV260TieBad128(lastTieBase + lastSlot), 0)) {
        return 4U;
    }
    FPS_V276_INC(e5C128Hits);
    return 0U;
}

// Mode-B FP32 MODE=8 (`TK=2048`: N=2048, K=128, W2HotLeaf + shared cold trampoline)
template <int = 0>
__aicore__ inline __attribute__((always_inline)) void FpsCase9N2048ModeB_N1(
    GM_ADDR pointsAddr, GM_ADDR idxAddr)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint32_t batchIdx = FastModeBatchIdx();
    const uintptr_t unalignedBits =
        (reinterpret_cast<uintptr_t>(pointsAddr) | reinterpret_cast<uintptr_t>(idxAddr)) & 31U;
    if (__builtin_expect(unalignedBits != 0U, 0)) {
        FpsModeBColdGenFbFp32<2048U, 128U>(pointsAddr, idxAddr, batchIdx);
        return;
    }
    constexpr uint32_t FIXED_N       = 2048U;
    constexpr uint32_t halfN         = 1024U;
    constexpr uint32_t halfAoSElems  = halfN * 3U;
    constexpr uint32_t outIdxOff     = 0x0C00U;
    constexpr uint32_t xShiftOff     = 0x2000U;
    constexpr uint32_t yShiftOff     = 0x4000U;
    constexpr uint32_t zShiftOff     = 0x6000U;
    constexpr uint32_t scratchMinOff = 0xA000U;
    constexpr uint32_t patOff        = 0x14500U;
    constexpr uint32_t rawAoSOff     = 0x23000U;

    const __gm__ float* const ptsPtr =
        reinterpret_cast<const __gm__ float*>(pointsAddr) + static_cast<uint64_t>(batchIdx) * (FIXED_N * 3ULL);
    FpsBmCopyGmToUb32B<float>(rawAoSOff, ptsPtr, halfAoSElems);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
    FpsBmCopyGmToUb32B<float>(rawAoSOff + halfAoSElems * 4U, ptsPtr + halfAoSElems, halfAoSElems);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));

    FpsDeferredMinimalSocInitAiv();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    AscendC::PreLoadImpl(reinterpret_cast<void*>(&FpsCase9P1ZeroSpillLeafV276<50U, 98U>), static_cast<int64_t>(4));
#endif
    FpsBmFnBuildPatOff<halfN>(patOff);
    (void)scratchMinOff;

    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    FpsBmFnDeinterleaveBeginOff<halfAoSElems>(xShiftOff, yShiftOff, zShiftOff, rawAoSOff, patOff);
    WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
    FpsBmFnDeinterleaveContOff<halfAoSElems>(
        xShiftOff + halfN * 4U, yShiftOff + halfN * 4U, zShiftOff + halfN * 4U,
        rawAoSOff + halfAoSElems * 4U, patOff);
    DeinterleaveAoS3RawEndBmFp32();
    VecBarrier();

    uint32_t st = FpsCase9P1ZeroSpillLeafV276<50U, 98U>();
    if (st == 3U) {
        st = FpsCase9Mid1024Rot4QLeafV276<50U, 98U>();
        if (st == 3U) {
            st = FpsCase9C128FromMidLeafV276<98U>();
        }
    }
    if (__builtin_expect((st == 1U) || (st == 2U), 0)) {
        if (st == 2U) { FPS_V256_INC(c9ShdwBail); }
        FPS_V276_INC(e5ZeroRedmaFb);
        st = FpsCase9N2048ZeroRedmaExactCold<0>(128U);
    }
    if (__builtin_expect(st != 0U, 0)) {
        FPS_V256_INC(c9FastFb);
        FpsModeBColdGenFbFp32<2048U, 128U>(pointsAddr, idxAddr, batchIdx);
        return;
    }
    SyncEvent0<HardEvent::S_MTE3>();
    __gm__ int32_t* const outPtr =
        reinterpret_cast<__gm__ int32_t*>(idxAddr) + (static_cast<uint64_t>(batchIdx) << 7U);
    FpsBmCopyUbToGm32B<int32_t>(outPtr, outIdxOff, 128U);
    FPS_V261_INC(modeB_c9f32);
    FPS_V256_INC(c9FastHits);
}

#endif  // end extended specialized kernel module
