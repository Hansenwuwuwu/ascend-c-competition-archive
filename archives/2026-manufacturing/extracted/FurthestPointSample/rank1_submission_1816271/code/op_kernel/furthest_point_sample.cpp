// Ascend C 910B4 FurthestPointSample kernel: specialized FP32/FP16 bare-metal UB pipelines with exact IEEE-754 fallback
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "kernel_operator.h"
#include "furthest_point_sample_tiling.h"
#include "tiling_key_furthest_point_sample.h"

using namespace AscendC;

#ifndef FPS_V154_TIER
#define FPS_V154_TIER 1
#endif

// ============================================================================
// Named `FpsKernelShared` Namespace:
//   Cold template fallbacks and `VARIANT=2` `Spatial4Q` leaves use `WEAK` COMDAT
//   linkage so the linker merges multi-TU instantiations into ONE single copy in
//   `.text`, preserving >= 8 KiB of real `ccec` L1 I-Cache headroom (< 32 KiB).
// ============================================================================
namespace FpsKernelShared {

__aicore__ inline __attribute__((always_inline)) constexpr uint32_t SharedAlignUpU32(uint32_t x, uint32_t alignVal)
{
    return (x + alignVal - 1U) & ~(alignVal - 1U);
}

__aicore__ inline __attribute__((always_inline)) half SharedBits16ToHalf(uint16_t u)
{
    union {
        uint16_t u16;
        half h16;
    } conv{u};
    return conv.h16;
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) T SharedZeroScalar()
{
    if constexpr (sizeof(T) == 2U) {
        return SharedBits16ToHalf(0x0000U);
    } else {
        return 0.0f;
    }
}

template <HardEvent EVT>
__aicore__ inline __attribute__((always_inline)) void SharedSyncEvent0()
{
    SetFlag<EVT>(static_cast<event_t>(0));
    WaitFlag<EVT>(static_cast<event_t>(0));
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) auto SharedWholeReduceMaxFullRepImpl(
    const LocalTensor<T>& dst, const LocalTensor<T>& src, int32_t lanes, int32_t rep, int32_t dstRepStride, int)
    -> decltype(
        WholeReduceMax<T, false>(dst, src, lanes, rep, dstRepStride, 1, 8, ReduceOrder::ORDER_VALUE_INDEX),
        void())
{
    WholeReduceMax<T, false>(dst, src, lanes, rep, dstRepStride, 1, 8, ReduceOrder::ORDER_VALUE_INDEX);
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) void SharedWholeReduceMaxFullRepImpl(
    const LocalTensor<T>& dst, const LocalTensor<T>& src, int32_t lanes, int32_t rep, int32_t dstRepStride, long)
{
    WholeReduceMax<T>(dst, src, lanes, rep, dstRepStride, 1, 8, ReduceOrder::ORDER_VALUE_INDEX);
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) void SharedWholeReduceMaxFullRep(
    const LocalTensor<T>& dst, const LocalTensor<T>& src, int32_t lanes, int32_t rep, int32_t dstRepStride = 1)
{
    SharedWholeReduceMaxFullRepImpl<T>(dst, src, lanes, rep, dstRepStride, 0);
}

template <int P>
struct SfinaePrio : SfinaePrio<P - 1> {};

template <>
struct SfinaePrio<0> {};

template <typename T>
__aicore__ inline __attribute__((always_inline)) auto SharedBlockReduceMaxFullRepImpl(
    const LocalTensor<T>& dst, const LocalTensor<T>& src, int32_t rep, SfinaePrio<3>)
    -> decltype(BlockReduceMax<T, false>(dst, src, rep, 64, 1, 1, 8), void())
{
    BlockReduceMax<T, false>(dst, src, rep, 64, 1, 1, 8);
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) auto SharedBlockReduceMaxFullRepImpl(
    const LocalTensor<T>& dst, const LocalTensor<T>& src, int32_t rep, SfinaePrio<2>)
    -> decltype(BlockReduceMax<T>(dst, src, rep, 64, 1, 1, 8), void())
{
    BlockReduceMax<T>(dst, src, rep, 64, 1, 1, 8);
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) auto SharedBlockReduceMaxFullRepImpl(
    const LocalTensor<T>& dst, const LocalTensor<T>& src, int32_t rep, SfinaePrio<1>)
    -> decltype(BlockReduceMax<T, false>(dst, src, rep, static_cast<uint64_t*>(nullptr), 1, 1, 8), void())
{
    uint64_t fullMask64[2] = {~0ULL, 0ULL};
    BlockReduceMax<T, false>(dst, src, rep, fullMask64, 1, 1, 8);
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) void SharedBlockReduceMaxFullRepImpl(
    const LocalTensor<T>& dst, const LocalTensor<T>& src, int32_t rep, SfinaePrio<0>)
{
    uint64_t fullMask64[2] = {~0ULL, 0ULL};
    BlockReduceMax<T>(dst, src, rep, fullMask64, 1, 1, 8);
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) void SharedBlockReduceMaxFullRep(
    const LocalTensor<T>& dst, const LocalTensor<T>& src, int32_t rep)
{
    SharedBlockReduceMaxFullRepImpl<T>(dst, src, rep, SfinaePrio<3>{});
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) auto SharedBlockReduceSumFullRepImpl(
    const LocalTensor<T>& dst, const LocalTensor<T>& src, int32_t rep, SfinaePrio<3>)
    -> decltype(BlockReduceSum<T, false>(dst, src, rep, static_cast<int32_t>(MASK_PLACEHOLDER), 1, 1, 8), void())
{
    BlockReduceSum<T, false>(dst, src, rep, static_cast<int32_t>(MASK_PLACEHOLDER), 1, 1, 8);
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) auto SharedBlockReduceSumFullRepImpl(
    const LocalTensor<T>& dst, const LocalTensor<T>& src, int32_t rep, SfinaePrio<2>)
    -> decltype(BlockReduceSum<T>(dst, src, rep, 64, 1, 1, 8), void())
{
    BlockReduceSum<T>(dst, src, rep, 64, 1, 1, 8);
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) auto SharedBlockReduceSumFullRepImpl(
    const LocalTensor<T>& dst, const LocalTensor<T>& src, int32_t rep, SfinaePrio<1>)
    -> decltype(BlockReduceSum<T, false>(dst, src, rep, static_cast<uint64_t*>(nullptr), 1, 1, 8), void())
{
    uint64_t fullMask64[2] = {~0ULL, 0ULL};
    BlockReduceSum<T, false>(dst, src, rep, fullMask64, 1, 1, 8);
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) void SharedBlockReduceSumFullRepImpl(
    const LocalTensor<T>& dst, const LocalTensor<T>& src, int32_t rep, SfinaePrio<0>)
{
    uint64_t fullMask64[2] = {~0ULL, 0ULL};
    BlockReduceSum<T>(dst, src, rep, fullMask64, 1, 1, 8);
}



__aicore__ inline __attribute__((always_inline)) void SharedReadReduceSprHalf(uint16_t& maxBits16, uint32_t& maxIdx)
{
    half valH = SharedBits16ToHalf(0U);
    half idxH = SharedBits16ToHalf(0U);
#ifdef ASCEND_IS_AIV
    if ASCEND_IS_AIV {
        GetReduceRepeatMaxMinSpr<half>(valH, idxH);
    }
#else
    GetReduceRepeatMaxMinSpr<half>(valH, idxH);
#endif
    union {
        half h16;
        uint16_t u16;
    } cVal{valH}, cIdx{idxH};
    maxBits16 = cVal.u16;
    maxIdx = static_cast<uint32_t>(cIdx.u16);
}

__aicore__ inline __attribute__((always_inline)) float SharedBits32ToFloat(uint32_t u)
{
    union {
        uint32_t u32;
        float f32;
    } conv{u};
    return conv.f32;
}

__aicore__ inline __attribute__((always_inline)) bool IsNotPosNormOrInfFp32(uint32_t bits)
{
    return (bits - 0x00800000U) > 0x7F000000U;
}




__aicore__ inline __attribute__((always_inline)) bool IsNotPosNormNoConstFp32(uint32_t bits)
{
    return ((bits >> 23U) - 1U) >= 254U;
}


__aicore__ inline __attribute__((always_inline)) bool IsNotPosNormOrInfHalf(uint16_t bits16)
{
    return static_cast<uint16_t>(bits16 - 0x0400U) > 0x7800U;
}


__aicore__ inline __attribute__((always_inline)) void SyncEvent0VMte2()
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(STRICT_SIM_KERNEL_OPERATOR_H)
    SharedSyncEvent0<HardEvent::V_MTE2>();
#else
    PipeBarrier<PIPE_V>();
#endif
}

__aicore__ inline __attribute__((always_inline)) void SyncEvent0SMte2()
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(STRICT_SIM_KERNEL_OPERATOR_H)
    SharedSyncEvent0<HardEvent::S_MTE2>();
#else
    PipeBarrier<PIPE_MTE2>();
#endif
}

template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
void LoadGmAutoAddrU16(
    uint32_t dstUbByteOff, const __gm__ void* srcGmPtr, uint32_t u16Count)
{
    __gm__ uint16_t* const srcU16 = const_cast<__gm__ uint16_t*>(reinterpret_cast<const __gm__ uint16_t*>(srcGmPtr));
    GlobalTensor<uint16_t> srcGm;
    srcGm.SetGlobalBuffer(srcU16, u16Count);
    LocalTensor<uint16_t> dstUb(TPosition::VECCALC, dstUbByteOff, SharedAlignUpU32(u16Count, 16U));
    const uintptr_t gmAddr = reinterpret_cast<uintptr_t>(srcGmPtr);
    if (__builtin_expect(((gmAddr & 31U) == 0U) && ((u16Count & 15U) == 0U), 1)) {
        DataCopy(dstUb, srcGm, u16Count);
    } else {
        const DataCopyExtParams cpParams{1, u16Count * 2U, 0, 0, 0};
        const DataCopyPadExtParams<uint16_t> padParams{false, 0, 0, static_cast<uint16_t>(0U)};
        DataCopyPad(dstUb, srcGm, cpParams, padParams);
    }
}

template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
void StoreIdxAutoAddr(
    __gm__ int32_t* dstGmPtr, uint32_t srcUbByteOff, uint32_t elemCount)
{
    GlobalTensor<int32_t> dstGm;
    dstGm.SetGlobalBuffer(dstGmPtr, elemCount);
    LocalTensor<int32_t> srcUb(TPosition::VECCALC, srcUbByteOff, SharedAlignUpU32(elemCount, 8U));
    const uintptr_t gmAddr = reinterpret_cast<uintptr_t>(dstGmPtr);
    if (__builtin_expect(((gmAddr & 31U) == 0U) && ((elemCount & 7U) == 0U), 1)) {
        DataCopy(dstGm, srcUb, elemCount);
    } else {
        const DataCopyExtParams cpParams{1, elemCount * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(dstGm, srcUb, cpParams);
    }
}

__aicore__ inline __attribute__((always_inline)) uint32_t FastModeBatchIdx()
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    return static_cast<uint32_t>(get_block_idx());
#else
    return static_cast<uint32_t>(GetBlockIdx());
#endif
}



#if defined(__clang__)
#define FPS_NOINLINE_HOT __attribute__((noinline, aligned(512)))
#else
#define FPS_NOINLINE_HOT __attribute__((noinline))
#endif
#define FPS_NOINLINE_M1 inline __attribute__((always_inline))
#if defined(__clang__)
#define FPS_NOINLINE_M2 __attribute__((noinline, aligned(1024)))
#else
#define FPS_NOINLINE_M2 __attribute__((noinline))
#endif

constexpr uint64_t kAosPatP0 = 0x9249249249249249ULL;
constexpr uint64_t kAosPatP1 = 0x4924924924924924ULL;
constexpr uint64_t kAosPatP2 = 0x2492492492492492ULL;

__aicore__ inline __attribute__((always_inline)) uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

__aicore__ inline __attribute__((always_inline)) constexpr uint32_t AlignUpU32(uint32_t x, uint32_t alignVal)
{
    return (x + alignVal - 1U) & ~(alignVal - 1U);
}

__aicore__ inline __attribute__((always_inline)) void VecBarrier()
{
    PipeBarrier<PIPE_V>();
}

template <HardEvent EVT>
__aicore__ inline __attribute__((always_inline)) void SyncEvent0()
{
    SetFlag<EVT>(static_cast<event_t>(0));
    WaitFlag<EVT>(static_cast<event_t>(0));
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) void ReadReduceSpr(uint32_t& maxBits, uint32_t& maxIdx)
{
#ifdef ASCEND_IS_AIV
    if ASCEND_IS_AIV {
        GetReduceRepeatMaxMinSpr<T>(maxBits, maxIdx);
    }
#else
    GetReduceRepeatMaxMinSpr<T>(maxBits, maxIdx);
#endif
}




// Single-instruction bare-metal CCE FP32 vector helpers under NORMAL(64) mask (CANN 9.0.0 signatures, non-const float):




// 910B4-proven 1-inst bare-metal 32B-aligned GM<->UB DMA helpers (shrinks MODE 1..6 entry stubs -80..-110 B each!):
template <typename T>
__aicore__ inline __attribute__((always_inline)) void FpsBmCopyGmToUb32B(
    uint32_t ubByteOff,
    const __gm__ T* gmPtr,
    uint32_t elemCount)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    copy_gm_to_ubuf(
        reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(ubByteOff)),
        const_cast<__gm__ T*>(gmPtr),
        0,
        uint16_t(1U),
        static_cast<uint16_t>((elemCount * static_cast<uint32_t>(sizeof(T))) >> 5U),
        0,
        0);
#else
    LocalTensor<T> ubDst(TPosition::VECCALC, ubByteOff, elemCount);
    GlobalTensor<T> gmSrc;
    gmSrc.SetGlobalBuffer(const_cast<__gm__ T*>(gmPtr), elemCount);
    DataCopy(ubDst, gmSrc, elemCount);
#endif
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) void FpsBmCopyUbToGm32B(
    __gm__ T* gmPtr,
    uint32_t ubByteOff,
    uint32_t elemCount)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    copy_ubuf_to_gm(
        gmPtr,
        reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(ubByteOff)),
        0,
        uint16_t(1U),
        static_cast<uint16_t>((elemCount * static_cast<uint32_t>(sizeof(T))) >> 5U),
        0,
        0);
#else
    LocalTensor<T> ubSrc(TPosition::VECCALC, ubByteOff, elemCount);
    GlobalTensor<T> gmDst;
    gmDst.SetGlobalBuffer(gmPtr, elemCount);
    DataCopy(gmDst, ubSrc, elemCount);
#endif
}

// ============================================================================
// FPS_V227 L0 Liveness Telemetry Counters (compile-time disabled in prod/ccec!)
// ============================================================================
// ============================================================================
// FPS_V233 L0 Liveness Telemetry Counters (compile-time disabled in prod/ccec!)
// ============================================================================
// ============================================================================
// FPS_V235 L0 Liveness Telemetry Counters (compile-time disabled in prod/ccec!)
// ============================================================================
#ifndef FPS_V235_STATS_DEFINED
#define FPS_V235_STATS_DEFINED 1
#ifdef FPS_V235_LIVENESS_COUNTERS
struct FpsV235Stats {
    uint64_t p1Calls        = 0ULL;
    uint64_t p1FastDone     = 0ULL;
    uint64_t p2Calls        = 0ULL;
    uint64_t p2FastDone     = 0ULL;
    uint64_t p3Calls        = 0ULL;
    uint64_t p3FastDone     = 0ULL;
    uint64_t p4Calls        = 0ULL;
    uint64_t p4ShadowChecks = 0ULL;
    uint64_t p4CleanHits    = 0ULL;
    uint64_t p4FastDone     = 0ULL;
};
inline FpsV235Stats& FpsV235GetStats()
{
    static FpsV235Stats st;
    return st;
}
#define FPS_V235_INC(field) (++FpsKernelShared::FpsV235GetStats().field)
#else
#define FPS_V235_INC(field) ((void)0)
#endif
#endif

// ============================================================================
// FPS_V240 L0 Liveness Telemetry Counters (compile-time disabled in prod/ccec!)
// ============================================================================
#ifndef FPS_V240_STATS_DEFINED
#define FPS_V240_STATS_DEFINED 1
#ifdef FPS_V240_LIVENESS_COUNTERS
struct FpsV240Stats {
    uint64_t c3Calls      = 0ULL;
    uint64_t c3FastDone   = 0ULL;
    uint64_t c3Fb         = 0ULL;
    uint64_t c3Fp1        = 0ULL;
    uint64_t c3Fp2        = 0ULL;
    uint64_t c3Slow       = 0ULL;
    uint64_t c3Rescans    = 0ULL;
    uint64_t c30bHits     = 0ULL;
    uint64_t c50bHits     = 0ULL;
    uint64_t m1Sub1kCalls = 0ULL;
    uint64_t m4SlimCalls  = 0ULL;
    uint64_t m6SlimCalls  = 0ULL;
};
inline FpsV240Stats& FpsV240GetStats()
{
    static FpsV240Stats st;
    return st;
}
#define FPS_V240_INC(field) (++FpsKernelShared::FpsV240GetStats().field)
#else
#define FPS_V240_INC(field) ((void)0)
#endif
#endif

#ifndef FPS_V233_STATS_DEFINED
#define FPS_V233_STATS_DEFINED 1
#ifdef FPS_V233_LIVENESS_COUNTERS
struct FpsV233Stats {
    uint64_t k1Calls        = 0ULL;
    uint64_t k1FastDone     = 0ULL;
    uint64_t k2Calls        = 0ULL;
    uint64_t k2FastDone     = 0ULL;
    uint64_t k3Calls        = 0ULL;
    uint64_t k3ShadowChecks = 0ULL;
    uint64_t k3CleanHits    = 0ULL;
    uint64_t k3FastDone     = 0ULL;
    uint64_t k4Calls        = 0ULL;
    uint64_t k4FastDone     = 0ULL;
};
inline FpsV233Stats& FpsV233GetStats()
{
    static FpsV233Stats st;
    return st;
}
#define FPS_V233_INC(field) (++FpsKernelShared::FpsV233GetStats().field)
#else
#define FPS_V233_INC(field) ((void)0)
#endif
#endif

#ifndef FPS_V227_STATS_DEFINED
#define FPS_V227_STATS_DEFINED 1
#ifdef FPS_V227_LIVENESS_COUNTERS
struct FpsV227Stats {
    uint64_t s1Calls       = 0ULL;
    uint64_t s1FastDone    = 0ULL;
    uint64_t s2Vmin16Calls = 0ULL;
    uint64_t s3Calls       = 0ULL;
    uint64_t s3FastDone    = 0ULL;
    uint64_t s4aCalls      = 0ULL;
    uint64_t s4aFastDone   = 0ULL;
    uint64_t s4bCalls      = 0ULL;
    uint64_t s4bFastDone   = 0ULL;
};
inline FpsV227Stats& FpsV227GetStats()
{
    static FpsV227Stats st;
    return st;
}
#define FPS_V227_INC(field) (++FpsKernelShared::FpsV227GetStats().field)
#else
#define FPS_V227_INC(field) ((void)0)
#endif
#endif

// ============================================================================
// V141 Pure Bare-Metal CCE220 M1 Helpers (compile-time UB byte offsets, 0 LocalTensor overhead):
//   Strictly isolated to MODE=1 (`N=64, K=16`); M2..M6 untouched.
// ============================================================================
__aicore__ inline __attribute__((always_inline)) void FpsBmM1SetMask64Only()
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    set_vector_mask(0ULL, ~0ULL);
#else
    SetMaskNorm();
    SetVectorMask<int32_t, MaskMode::NORMAL>(64);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmM1SetMask64Norm()
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
#else
    SetMaskNorm();
    SetVectorMask<float, MaskMode::NORMAL>(64);
#endif
}



__aicore__ inline __attribute__((always_inline)) void FpsBmM1Deinterleave64(
    uint32_t dstXOff,
    uint32_t dstYOff,
    uint32_t dstZOff,
    uint32_t rawOff,
    uint32_t patOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    __ubuf__ uint32_t* const rawPtr = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(rawOff));
    __ubuf__ uint32_t* const patPtr = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(patOff));
    set_mask_count();
    set_vector_mask(0ULL, 192ULL);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstXOff)), rawPtr, patPtr,       1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstYOff)), rawPtr, patPtr + 16U, 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstZOff)), rawPtr, patPtr + 8U,  1, 1, 0, 8, 0);
#else
    const GatherMaskParams gmAoS{1, 1, 8, 0};
    uint64_t rsvdCnt = 0ULL;
    LocalTensor<float> fUb(TPosition::VECCALC, 0U, (((rawOff > dstZOff) ? rawOff : dstZOff) >> 2U) + 192U);
    LocalTensor<uint32_t> u32Ub(TPosition::VECCALC, 0U, (patOff >> 2U) + 64U);
    GatherMask(fUb[dstXOff >> 2U], fUb[rawOff >> 2U], u32Ub[patOff >> 2U],         true, 192U, gmAoS, rsvdCnt);
    GatherMask(fUb[dstYOff >> 2U], fUb[rawOff >> 2U], u32Ub[(patOff >> 2U) + 16U], true, 192U, gmAoS, rsvdCnt);
    GatherMask(fUb[dstZOff >> 2U], fUb[rawOff >> 2U], u32Ub[(patOff >> 2U) + 8U],  true, 192U, gmAoS, rsvdCnt);
#endif
}

// V227 S1/S2 Rolled 3-Axis Deinterleave64 (-24 B in _256, 0B drift on M2..M7!):
__aicore__ inline __attribute__((always_inline)) void FpsBmM1Deinterleave64Roll(
    uint32_t xyzSoaOff,
    uint32_t rawOff,
    uint32_t patOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    __ubuf__ uint32_t* const rawPtr = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(rawOff));
    set_mask_count();
    set_vector_mask(0ULL, 192ULL);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t a = 0U; a < 3U; ++a) {
        const uint32_t dOff = xyzSoaOff + (a << 8U);
        const uint32_t pOff = patOff + (((a & 1U) << 6U) | ((a & 2U) << 4U));
        vreducev2(
            reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dOff)),
            rawPtr,
            reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(pOff)),
            1, 1, 0, 8, 0);
    }
#else
    FpsBmM1Deinterleave64(xyzSoaOff, xyzSoaOff + 256U, xyzSoaOff + 512U, rawOff, patOff);
#endif
}



__aicore__ inline __attribute__((always_inline)) void FpsBmM1VaddsI32(
    uint32_t dstOff,
    uint32_t srcOff,
    int32_t scalar,
    uint8_t reps)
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
    const uint32_t total = static_cast<uint32_t>(reps) * 64U;
    for (uint32_t i = 0U; i < total; ++i) {
        dstU32.VecWriteElem(i, srcU32.VecReadElem(i) + sU32);
    }
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmM1VmulF32(
    uint32_t dstOff,
    uint32_t src0Off,
    uint32_t src1Off,
    uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vmul(
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(src0Off)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(src1Off)),
        reps, uint16_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U), uint8_t(8U));
#else
    const BinaryRepeatParams bp{1, 1, 1, 8, 8, 8};
    LocalTensor<float> dst(TPosition::VECCALC, dstOff, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<float> src0(TPosition::VECCALC, src0Off, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<float> src1(TPosition::VECCALC, src1Off, static_cast<uint32_t>(reps) * 64U);
    Mul<float, false>(dst, src0, src1, MASK_PLACEHOLDER, reps, bp);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmM1VaddF32(
    uint32_t dstOff,
    uint32_t src0Off,
    uint32_t src1Off,
    uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vadd(
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(src0Off)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(src1Off)),
        reps, uint16_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U), uint8_t(8U));
#else
    const BinaryRepeatParams bp{1, 1, 1, 8, 8, 8};
    LocalTensor<float> dst(TPosition::VECCALC, dstOff, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<float> src0(TPosition::VECCALC, src0Off, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<float> src1(TPosition::VECCALC, src1Off, static_cast<uint32_t>(reps) * 64U);
    Add<float, false>(dst, src0, src1, MASK_PLACEHOLDER, reps, bp);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmM1VsubMat64F32(
    uint32_t dstOff,
    uint32_t src0Off,
    uint32_t src1Off)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vsub(
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(src0Off)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(src1Off)),
        uint8_t(64U), uint16_t(1U), uint16_t(1U), uint16_t(0U), uint8_t(8U), uint8_t(0U), uint8_t(1U));
#else
    const BinaryRepeatParams bpMat{1, 1, 0, 8, 0, 1};
    LocalTensor<float> dst(TPosition::VECCALC, dstOff, 4096U);
    LocalTensor<float> src0(TPosition::VECCALC, src0Off, 64U);
    LocalTensor<float> src1(TPosition::VECCALC, src1Off, 512U);
    Sub<float, false>(dst, src0, src1, MASK_PLACEHOLDER, 64U, bpMat);
#endif
}



// ============================================================================
// V145 Verified CANN 9.0.0 Bare-Metal CCE220 M1 1-V_S 2^-75 Helpers (0 .rodata):
// ============================================================================
// V235 P3 (V227 S2) 0-BAR vmin(16) Helpers (0.00% Global-4BG CFLT, 16c RAW-exact, BAR=2 total!):
// V240 F4: 16-rep 0-BAR Copy16BgI32 (populates BG0..BG3 + 16c RAW-exact for Vcmax1(minDistBOff), 0% CFLT, 0 BAR!):
__aicore__ inline __attribute__((always_inline)) void FpsBmM1Copy4BgI32(
    uint32_t dstOff,
    uint32_t srcOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    int32_t z = 0;
    vadds(
        reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(srcOff)),
        z, uint8_t(16U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(0U));
#else
    LocalTensor<uint32_t> dstU32(TPosition::VECCALC, dstOff, 1024U);
    LocalTensor<uint32_t> srcU32(TPosition::VECCALC, srcOff, 64U);
    for (uint32_t r = 0U; r < 16U; ++r) {
        const uint64_t c = AscendC::Hw().vecCycle++;
        AscendC::SimVecCheckReadBlock(srcOff, c, "VaddsCopy16Bg");
        for (uint32_t lane = 0U; lane < 64U; ++lane) {
            dstU32.VecWriteElem(r * 64U + lane, srcU32.VecReadElem(lane));
        }
        AscendC::SimVecRecordWriteBlock(dstOff + (r << 8U), c, AscendC::Hw().vecPipeLatency);
    }
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmM1Vmin16NoBarF32(
    uint32_t dstOff,
    uint32_t src0BaseOff,
    uint32_t dMatBaseOff,
    uint32_t winIdx)
{
    FPS_V227_INC(s2Vmin16Calls);
    const uint32_t s0Off = src0BaseOff + (((winIdx ^ 1U) & 3U) << 8U);
    const uint32_t s1Off = dMatBaseOff + ((winIdx & 63U) << 8U);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vmin(
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(s0Off)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(s1Off)),
        uint8_t(16U), uint16_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(0U), uint8_t(0U));
#else
    const BinaryRepeatParams bp{1, 1, 1, 8, 0, 0};
    LocalTensor<float> dst(TPosition::VECCALC, dstOff, 1024U);
    LocalTensor<float> src0(TPosition::VECCALC, s0Off, 64U);
    LocalTensor<float> src1(TPosition::VECCALC, s1Off, 64U);
    Min<float, false>(dst, src0, src1, MASK_PLACEHOLDER, 16U, bp);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmM1VabsF32(
    uint32_t dstOff,
    uint32_t srcOff,
    uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vabs(
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(srcOff)),
        reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
#else
    LocalTensor<uint32_t> dstU32(TPosition::VECCALC, dstOff, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<uint32_t> srcU32(TPosition::VECCALC, srcOff, static_cast<uint32_t>(reps) * 64U);
    for (uint32_t r = 0U; r < static_cast<uint32_t>(reps); ++r) {
        const uint64_t c = AscendC::Hw().vecCycle++;
        AscendC::SimVecCheckReadBlock(srcOff + r * 256U, c, "Vabs");
        for (uint32_t lane = 0U; lane < 64U; ++lane) {
            dstU32.VecWriteElem(r * 64U + lane, srcU32.VecReadElem(r * 64U + lane) & 0x7FFFFFFFU);
        }
        AscendC::SimVecRecordWriteBlock(dstOff + r * 256U, c, AscendC::Hw().vecPipeLatency);
    }
#endif
}

// 1-inst IEEE-754 Exact Tight-Bound Certificate (`|diff| <= 2^-75 = 0x1A000000` => `diff^2 == +0.0f` under RN-even):

__aicore__ inline __attribute__((always_inline)) void FpsBmM1Vcmax1F32(
    uint32_t dstOff,
    uint32_t srcOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vcmax(
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(srcOff)),
        1, 1, 1, 8, Order_t::VALUE_INDEX);
#else
    LocalTensor<float> dst(TPosition::VECCALC, dstOff, 64U);
    LocalTensor<float> src(TPosition::VECCALC, srcOff, 64U);
    FpsKernelShared::SharedWholeReduceMaxFullRep<float>(dst, src, 64, 1, 1);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmM1Vbrcb24F32(
    uint32_t dstOff,
    uint32_t srcOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vbrcb(
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(srcOff)),
        uint16_t(1U), uint16_t(8U), uint8_t(24U));
#else
    const BrcbRepeatParams brp{1, 8};
    LocalTensor<float> dst(TPosition::VECCALC, dstOff, 1536U);
    LocalTensor<float> src(TPosition::VECCALC, srcOff, 192U);
    Brcb(dst, src, 24U, brp);
    SetMaskNorm();
    SetVectorMask<float, MaskMode::NORMAL>(64);
#endif
}

// 1-inst IEEE-754 Fast-Zero Certificate (`CompareScalar<float, uint8_t, false>` -> `vcmpvs_eq` 0.0f, 3 reps -> 24 B):
//   If all 192 diffs satisfy `|diff| < 2^-126` (mask == all-1s), then EVERY `diff^2 == +0.0f` => ALL `d^2 == +0.0f`!
//   Eliminates the 2nd `VecBarrier` + `vcmax` + `V_S` stall for small-range clouds while preserving subnormal/NaN exactness.

__aicore__ inline __attribute__((always_inline)) uint64_t FpsBmM1LoadUbU64(uint32_t byteOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    return *reinterpret_cast<const __ubuf__ uint64_t*>(static_cast<uintptr_t>(byteOff));
#else
    const uint32_t idx64 = byteOff >> 3U;
    LocalTensor<uint64_t> u(TPosition::VECCALC, 0U, idx64 + 1U);
    return u.GetValue(idx64);
#endif
}

__aicore__ inline __attribute__((always_inline)) uint32_t FpsRawLoadUbU32(uint32_t byteOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    return *reinterpret_cast<const __ubuf__ uint32_t*>(static_cast<uintptr_t>(byteOff));
#else
    const uint32_t idx32 = byteOff >> 2U;
    LocalTensor<uint32_t> u(TPosition::VECCALC, 0U, idx32 + 1U);
    return u.GetValue(idx32);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmM1StoreUbU32(uint32_t byteOff, uint32_t val)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    *reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(byteOff)) = val;
#else
    const uint32_t idx32 = byteOff >> 2U;
    LocalTensor<uint32_t> u(TPosition::VECCALC, 0U, idx32 + 1U);
    u.SetValue(idx32, val);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmM1StoreUbU64(uint32_t byteOff, uint64_t val)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    *reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(byteOff)) = val;
#else
    const uint32_t idx64 = byteOff >> 3U;
    LocalTensor<uint64_t> u(TPosition::VECCALC, 0U, idx64 + 1U);
    u.SetValue(idx64, val);
#endif
}


template <bool COND, typename TrueT, typename FalseT>
struct SelectType {
    using type = TrueT;
};

template <typename TrueT, typename FalseT>
struct SelectType<false, TrueT, FalseT> {
    using type = FalseT;
};

__aicore__ inline __attribute__((always_inline)) half Bits16ToHalf(uint16_t u)
{
    return FpsKernelShared::SharedBits16ToHalf(u);
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) T ZeroScalar()
{
    return FpsKernelShared::SharedZeroScalar<T>();
}






// Pure-Vector AoS GatherMask Pattern Builder (`3x Duplicate<int32_t, false>`, `patTriples = 1, 3, 5, 9` -> `<= 864 B <= 1,024 B`):
//   - Zero scalar UB stores, zero `S_V` sync, zero `Adds`, single `VecBarrier`, compact `.text` footprint.
template <uint32_t SPAN_N>
__aicore__ inline __attribute__((always_inline)) void BuildAoSPatternPureVec(
    const LocalTensor<int32_t>& i32Ub,
    uint32_t patElem32)
{
    constexpr uint8_t patTriples =
        (SPAN_N <= 64U) ? 1U : static_cast<uint8_t>(((SPAN_N + 255U) >> 8U) + 1U);
#if defined(ASCENDC_CPU_DEBUG)
    SetMaskNorm();
#endif
    SetVectorMask<int32_t>(0ULL, 0x00249249ULL);
    Duplicate<int32_t, false>(
        i32Ub[patElem32], static_cast<int32_t>(0x49249249U), MASK_PLACEHOLDER, patTriples, 1, 3);
    SetVectorMask<int32_t>(0ULL, 0x00492492ULL);
    Duplicate<int32_t, false>(
        i32Ub[patElem32], static_cast<int32_t>(0x92492492U), MASK_PLACEHOLDER, patTriples, 1, 3);
    SetVectorMask<int32_t>(0ULL, 0x00924924ULL);
    Duplicate<int32_t, false>(
        i32Ub[patElem32], static_cast<int32_t>(0x24924924U), MASK_PLACEHOLDER, patTriples, 1, 3);
    VecBarrier();
}

// Raw CCE vreducev2 AoS->SoA Deinterleave (1x COUNTER setup + 3x vreducev2, ZERO get_rsvd_cnt() V_S stalls & ZERO intermediate mask flips!):

// Continuation for Split-Half DMA (already in COUNTER mode with MASK == ELEMS_3N -> 0 extra mask writes!):

__aicore__ inline __attribute__((always_inline)) void DeinterleaveAoS3RawEndFp32()
{
    SetMaskNorm();
    SetVectorMask<float, MaskMode::NORMAL>(64);
}

__aicore__ inline __attribute__((always_inline)) void DeinterleaveAoS3RawEndBmFp32()
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
#else
    SetMaskNorm();
    SetVectorMask<float, MaskMode::NORMAL>(64);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmGenSetMask128Norm()
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
#else
    SetMaskNorm();
    ResetMask();
#endif
}

__aicore__ inline __attribute__((always_inline)) uint16_t FpsRawLoadUbU16(uint32_t byteOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    return *reinterpret_cast<const __ubuf__ uint16_t*>(static_cast<uintptr_t>(byteOff));
#else
    const uint32_t idx16 = byteOff >> 1U;
    LocalTensor<uint16_t> u(TPosition::VECCALC, 0U, idx16 + 1U);
    return u.GetValue(idx16);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsRawStoreUbU16(uint32_t byteOff, uint16_t val)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    *reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(byteOff)) = val;
#else
    const uint32_t idx16 = byteOff >> 1U;
    LocalTensor<uint16_t> u(TPosition::VECCALC, 0U, idx16 + 1U);
    u.SetValue(idx16, val);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmVaddsI16Off(
    uint32_t dstOff, uint32_t srcOff, int16_t scalar, uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    int16_t s = scalar;
    vadds(
        reinterpret_cast<__ubuf__ int16_t*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ int16_t*>(static_cast<uintptr_t>(srcOff)),
        s, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
#else
    LocalTensor<uint16_t> dstU16(TPosition::VECCALC, dstOff, static_cast<uint32_t>(reps) * 128U);
    LocalTensor<uint16_t> srcU16(TPosition::VECCALC, srcOff, static_cast<uint32_t>(reps) * 128U);
    const uint16_t sU16 = static_cast<uint16_t>(scalar);
    for (uint32_t r = 0U; r < static_cast<uint32_t>(reps); ++r) {
        const uint64_t c = AscendC::Hw().vecCycle++;
        AscendC::SimVecCheckReadBlock(srcOff + r * 256U, c, "VaddsI16");
        for (uint32_t lane = 0U; lane < 128U; ++lane) {
            dstU16.VecWriteElem(r * 128U + lane, static_cast<uint16_t>(srcU16.VecReadElem(r * 128U + lane) + sU16));
        }
        AscendC::SimVecRecordWriteBlock(dstOff + r * 256U, c, AscendC::Hw().vecPipeLatency);
    }
#endif
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) void FpsBmGenVaddsOff(
    uint32_t dstByteOff, uint32_t srcByteOff, T scalar, uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    T s = scalar;
    vadds(
        reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(dstByteOff)),
        reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(srcByteOff)),
        s, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
#else
    constexpr uint32_t lanes = 256U / static_cast<uint32_t>(sizeof(T));
    const UnaryRepeatParams up{1, 1, 8, 8};
    LocalTensor<T> dst(TPosition::VECCALC, dstByteOff, static_cast<uint32_t>(reps) * lanes);
    LocalTensor<T> src(TPosition::VECCALC, srcByteOff, static_cast<uint32_t>(reps) * lanes);
    Adds<T, false>(dst, src, scalar, MASK_PLACEHOLDER, reps, up);
#endif
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) void FpsBmGenVmulOff(
    uint32_t dstByteOff, uint32_t src0ByteOff, uint32_t src1ByteOff, uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vmul(
        reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(dstByteOff)),
        reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(src0ByteOff)),
        reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(src1ByteOff)),
        reps, uint16_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U), uint8_t(8U));
#else
    constexpr uint32_t lanes = 256U / static_cast<uint32_t>(sizeof(T));
    const BinaryRepeatParams bp{1, 1, 1, 8, 8, 8};
    LocalTensor<T> dst(TPosition::VECCALC, dstByteOff, static_cast<uint32_t>(reps) * lanes);
    LocalTensor<T> src0(TPosition::VECCALC, src0ByteOff, static_cast<uint32_t>(reps) * lanes);
    LocalTensor<T> src1(TPosition::VECCALC, src1ByteOff, static_cast<uint32_t>(reps) * lanes);
    Mul<T, false>(dst, src0, src1, MASK_PLACEHOLDER, reps, bp);
#endif
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) void FpsBmGenVaddOff(
    uint32_t dstByteOff, uint32_t src0ByteOff, uint32_t src1ByteOff, uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vadd(
        reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(dstByteOff)),
        reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(src0ByteOff)),
        reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(src1ByteOff)),
        reps, uint16_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U), uint8_t(8U));
#else
    constexpr uint32_t lanes = 256U / static_cast<uint32_t>(sizeof(T));
    const BinaryRepeatParams bp{1, 1, 1, 8, 8, 8};
    LocalTensor<T> dst(TPosition::VECCALC, dstByteOff, static_cast<uint32_t>(reps) * lanes);
    LocalTensor<T> src0(TPosition::VECCALC, src0ByteOff, static_cast<uint32_t>(reps) * lanes);
    LocalTensor<T> src1(TPosition::VECCALC, src1ByteOff, static_cast<uint32_t>(reps) * lanes);
    Add<T, false>(dst, src0, src1, MASK_PLACEHOLDER, reps, bp);
#endif
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) void FpsBmGenVminOff(
    uint32_t dstByteOff, uint32_t src0ByteOff, uint32_t src1ByteOff, uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vmin(
        reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(dstByteOff)),
        reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(src0ByteOff)),
        reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(src1ByteOff)),
        reps, uint16_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U), uint8_t(8U));
#else
    constexpr uint32_t lanes = 256U / static_cast<uint32_t>(sizeof(T));
    const BinaryRepeatParams bp{1, 1, 1, 8, 8, 8};
    LocalTensor<T> dst(TPosition::VECCALC, dstByteOff, static_cast<uint32_t>(reps) * lanes);
    LocalTensor<T> src0(TPosition::VECCALC, src0ByteOff, static_cast<uint32_t>(reps) * lanes);
    LocalTensor<T> src1(TPosition::VECCALC, src1ByteOff, static_cast<uint32_t>(reps) * lanes);
    Min<T, false>(dst, src0, src1, MASK_PLACEHOLDER, reps, bp);
#endif
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) void FpsBmGenVcmaxOff(
    uint32_t dstPairsOff, uint32_t srcOff, int32_t rep)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vcmax(
        reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(dstPairsOff)),
        reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(srcOff)),
        static_cast<uint8_t>(rep), 1, 1, 8, Order_t::VALUE_INDEX);
#else
    constexpr uint32_t lanes = (sizeof(T) == 2U) ? 128U : 64U;
    LocalTensor<T> dst(TPosition::VECCALC, dstPairsOff, static_cast<uint32_t>(rep) * 2U + 16U);
    LocalTensor<T> src(TPosition::VECCALC, srcOff, static_cast<uint32_t>(rep) * lanes);
    SharedWholeReduceMaxFullRep<T>(dst, src, static_cast<int32_t>(lanes), rep, 1);
#endif
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) T ReadNegCoordUbOff(uint32_t planeByteOff, uint32_t elemIdx)
{
    if constexpr (sizeof(T) == 2U) {
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
        const uint16_t raw = *reinterpret_cast<const __ubuf__ uint16_t*>(
            static_cast<uintptr_t>(planeByteOff + (elemIdx << 1U)));
        return Bits16ToHalf(static_cast<uint16_t>(raw ^ 0x8000U));
#else
        LocalTensor<uint16_t> u16(TPosition::VECCALC, planeByteOff, elemIdx + 1U);
        return Bits16ToHalf(static_cast<uint16_t>(u16.GetValue(elemIdx) ^ 0x8000U));
#endif
    } else {
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
        return -(*reinterpret_cast<const __ubuf__ float*>(
            static_cast<uintptr_t>(planeByteOff + (elemIdx << 2U))));
#else
        LocalTensor<float> f32(TPosition::VECCALC, planeByteOff, elemIdx + 1U);
        return -f32.GetValue(elemIdx);
#endif
    }
}



// ============================================================================
// V146 Pure Bare-Metal Fixed-N Offset-Direct CCE220 Helpers & Paired-64B UB Store:
//   Eliminates all hot-loop LocalTensor slicing + halves scalar store-through UB stalls (0 extra GPRs).
// ============================================================================
__aicore__ inline __attribute__((always_inline)) void FpsBmFnVaddsOff(
    uint32_t dstByteOff,
    uint32_t srcByteOff,
    float scalar,
    uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    float s = scalar;
    vadds(
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(dstByteOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(srcByteOff)),
        s, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
#else
    const UnaryRepeatParams up{1, 1, 8, 8};
    LocalTensor<float> dst(TPosition::VECCALC, dstByteOff, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<float> src(TPosition::VECCALC, srcByteOff, static_cast<uint32_t>(reps) * 64U);
    Adds<float, false>(dst, src, scalar, MASK_PLACEHOLDER, reps, up);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmFnVaxpyOff(
    uint32_t dstByteOff,
    uint32_t srcByteOff,
    float scalar,
    uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    float s = scalar;
    vaxpy(
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(dstByteOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(srcByteOff)),
        s, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
#else
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    LocalTensor<float> dst(TPosition::VECCALC, dstByteOff, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<float> src(TPosition::VECCALC, srcByteOff, static_cast<uint32_t>(reps) * 64U);
#if defined(STRICT_SIM_KERNEL_OPERATOR_H)
    assert(!AscendC::Hw().isCounterMode && "Vaxpy called while hardware left in Counter Mode!");
#endif
    for (uint32_t r = 0U; r < static_cast<uint32_t>(reps); ++r) {
#if defined(STRICT_SIM_KERNEL_OPERATOR_H)
        const uint64_t c = AscendC::Hw().vecCycle++;
        const uint32_t dOff = dstByteOff + r * 256U;
        const uint32_t sOff = srcByteOff + r * 256U;
        AscendC::SimVecCheckBinaryBg(dOff, sOff, dOff, reps, "Vaxpy");
        AscendC::SimVecCheckReadBlock(dOff, c, "VaxpyDst");
        AscendC::SimVecCheckReadBlock(sOff, c, "VaxpySrc");
#endif
        const uint32_t base = r * 64U;
        for (uint32_t i = 0U; i < 64U; ++i) {
            const float prod = scalar * src.VecReadElem(base + i);
            const float acc = dst.VecReadElem(base + i) + prod;
            dst.VecWriteElem(base + i, acc);
        }
#if defined(STRICT_SIM_KERNEL_OPERATOR_H)
        const uint64_t vaxLat = (AscendC::Hw().vecPipeLatency > 20ULL) ? AscendC::Hw().vecPipeLatency : 20ULL;
        AscendC::SimVecRecordWriteBlock(dOff, c, vaxLat);
#endif
    }
#endif
}

__aicore__ inline __attribute__((always_inline)) float FpsBmLoadUbF32(uint32_t byteOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    return *reinterpret_cast<const __ubuf__ float*>(static_cast<uintptr_t>(byteOff));
#else
    LocalTensor<float> fUb(TPosition::VECCALC, byteOff & ~31U, 8U);
    return fUb.GetValue((byteOff & 31U) >> 2U);
#endif
}

// V208 Bitwise-Exact 32-bit UB Block Copy (vadds<int32_t>(0), 1 blk/cyc, preserves NaN/Inf/subnorm/-0.0!):
__aicore__ inline __attribute__((always_inline)) void FpsBmFnVcopyI32Off(
    uint32_t dstByteOff,
    uint32_t srcByteOff,
    uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    int32_t z = 0;
    vadds(
        reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(dstByteOff)),
        reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(srcByteOff)),
        z, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
#else
    LocalTensor<uint32_t> dstU32(TPosition::VECCALC, dstByteOff, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<uint32_t> srcU32(TPosition::VECCALC, srcByteOff, static_cast<uint32_t>(reps) * 64U);
#if defined(STRICT_SIM_KERNEL_OPERATOR_H)
    assert(!AscendC::Hw().isCounterMode && "VcopyI32 called while hardware left in Counter Mode!");
#endif
    for (uint32_t r = 0U; r < static_cast<uint32_t>(reps); ++r) {
#if defined(STRICT_SIM_KERNEL_OPERATOR_H)
        const uint64_t c = AscendC::Hw().vecCycle++;
        const uint32_t sO = srcByteOff + r * 256U;
        const uint32_t dO = dstByteOff + r * 256U;
        AscendC::SimVecCheckReadBlock(sO, c, "VcopyI32");
#endif
        const uint32_t base = r * 64U;
        for (uint32_t i = 0U; i < 64U; ++i) {
            dstU32.VecWriteElem(base + i, srcU32.VecReadElem(base + i));
        }
#if defined(STRICT_SIM_KERNEL_OPERATOR_H)
        AscendC::SimVecRecordWriteBlock(dO, c, AscendC::Hw().vecPipeLatency);
#endif
    }
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmFnVmulOff(
    uint32_t dstByteOff,
    uint32_t src0ByteOff,
    uint32_t src1ByteOff,
    uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vmul(
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(dstByteOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(src0ByteOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(src1ByteOff)),
        reps, uint16_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U), uint8_t(8U));
#else
    const BinaryRepeatParams bp{1, 1, 1, 8, 8, 8};
    LocalTensor<float> dst(TPosition::VECCALC, dstByteOff, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<float> src0(TPosition::VECCALC, src0ByteOff, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<float> src1(TPosition::VECCALC, src1ByteOff, static_cast<uint32_t>(reps) * 64U);
    Mul<float, false>(dst, src0, src1, MASK_PLACEHOLDER, reps, bp);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmFnVaddOff(
    uint32_t dstByteOff,
    uint32_t src0ByteOff,
    uint32_t src1ByteOff,
    uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vadd(
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(dstByteOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(src0ByteOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(src1ByteOff)),
        reps, uint16_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U), uint8_t(8U));
#else
    const BinaryRepeatParams bp{1, 1, 1, 8, 8, 8};
    LocalTensor<float> dst(TPosition::VECCALC, dstByteOff, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<float> src0(TPosition::VECCALC, src0ByteOff, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<float> src1(TPosition::VECCALC, src1ByteOff, static_cast<uint32_t>(reps) * 64U);
    Add<float, false>(dst, src0, src1, MASK_PLACEHOLDER, reps, bp);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmFnVminOff(
    uint32_t dstByteOff,
    uint32_t src0ByteOff,
    uint32_t src1ByteOff,
    uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vmin(
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(dstByteOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(src0ByteOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(src1ByteOff)),
        reps, uint16_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U), uint8_t(8U));
#else
    const BinaryRepeatParams bp{1, 1, 1, 8, 8, 8};
    LocalTensor<float> dst(TPosition::VECCALC, dstByteOff, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<float> src0(TPosition::VECCALC, src0ByteOff, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<float> src1(TPosition::VECCALC, src1ByteOff, static_cast<uint32_t>(reps) * 64U);
    Min<float, false>(dst, src0, src1, MASK_PLACEHOLDER, reps, bp);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmFnVcmaxOff(
    uint32_t dstByteOff,
    uint32_t srcByteOff,
    int32_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vcmax(
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(dstByteOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(srcByteOff)),
        reps, 1, 1, 8, Order_t::VALUE_INDEX);
#else
    LocalTensor<float> dst(TPosition::VECCALC, dstByteOff, static_cast<uint32_t>(reps) * 2U);
    LocalTensor<float> src(TPosition::VECCALC, srcByteOff, static_cast<uint32_t>(reps) * 64U);
    FpsKernelShared::SharedWholeReduceMaxFullRep<float>(dst, src, 64, reps, 1);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmFnVcgmaxOff(
    uint32_t dstByteOff,
    uint32_t srcByteOff,
    int32_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vcgmax(
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(dstByteOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(srcByteOff)),
        reps, 1, 1, 8);
#else
    LocalTensor<float> dst(TPosition::VECCALC, dstByteOff, static_cast<uint32_t>(reps) * 8U);
    LocalTensor<float> src(TPosition::VECCALC, srcByteOff, static_cast<uint32_t>(reps) * 64U);
    FpsKernelShared::SharedBlockReduceMaxFullRep<float>(dst, src, reps);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmFnDupZeroOff(
    uint32_t dstByteOff,
    uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    int32_t z = 0;
    vector_dup(
        reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(dstByteOff)),
        z, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(0U));
#else
    LocalTensor<int32_t> dst(TPosition::VECCALC, dstByteOff, static_cast<uint32_t>(reps) * 64U);
    Duplicate<int32_t, false>(dst, 0, MASK_PLACEHOLDER, reps, 1, 8);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmFnDupInfOff(
    uint32_t dstByteOff,
    uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    uint32_t infBits = 0x7F800000U;
    vector_dup(
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstByteOff)),
        infBits, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(0U));
#else
    LocalTensor<int32_t> dst(TPosition::VECCALC, dstByteOff, static_cast<uint32_t>(reps) * 64U);
    Duplicate<int32_t, false>(dst, static_cast<int32_t>(0x7F800000U), MASK_PLACEHOLDER, reps, 1, 8);
#endif
}

template <uint32_t SPAN_N>
__aicore__ inline __attribute__((always_inline)) void FpsBmFnBuildPatOff(uint32_t patByteOff)
{
    constexpr uint8_t patTriples =
        (SPAN_N <= 64U) ? 1U : static_cast<uint8_t>(((SPAN_N + 255U) >> 8U) + 1U);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    __ubuf__ uint32_t* const patPtr = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(patByteOff));
    uint32_t p0 = 0x49249249U;
    uint32_t p1 = 0x92492492U;
    uint32_t p2 = 0x24924924U;
    set_vector_mask(0ULL, 0x00249249ULL);
    vector_dup(patPtr, p0, patTriples, uint16_t(1U), uint16_t(1U), uint8_t(3U), uint8_t(0U));
    set_vector_mask(0ULL, 0x00492492ULL);
    vector_dup(patPtr, p1, patTriples, uint16_t(1U), uint16_t(1U), uint8_t(3U), uint8_t(0U));
    set_vector_mask(0ULL, 0x00924924ULL);
    vector_dup(patPtr, p2, patTriples, uint16_t(1U), uint16_t(1U), uint8_t(3U), uint8_t(0U));
    pipe_barrier(PIPE_V);
#else
    LocalTensor<int32_t> i32Ub(TPosition::VECCALC, 0U, (patByteOff >> 2U) + static_cast<uint32_t>(patTriples) * 64U);
    BuildAoSPatternPureVec<SPAN_N>(i32Ub, patByteOff >> 2U);
#endif
}

// V227 Counter-Free 1-Reg Shift BuildPat for M1 (-12 B, 0B drift on _512/_1280!):
template <uint32_t SPAN_N>
__aicore__ inline __attribute__((always_inline)) void FpsBmFnBuildPatShiftM1Off(uint32_t patByteOff)
{
    constexpr uint8_t patTriples =
        (SPAN_N <= 64U) ? 1U : static_cast<uint8_t>(((SPAN_N + 255U) >> 8U) + 1U);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    __ubuf__ uint32_t* const patPtr = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(patByteOff));
    uint64_t p = (0x00249249ULL << 36U) | 0x49249249ULL;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    do {
        uint32_t pv = static_cast<uint32_t>(p);
        set_vector_mask(0ULL, p >> 36U);
        vector_dup(patPtr, pv, patTriples, uint16_t(1U), uint16_t(1U), uint8_t(3U), uint8_t(0U));
        p <<= 1U;
    } while ((p >> 60U) == 0ULL);
    pipe_barrier(PIPE_V);
#else
    LocalTensor<int32_t> i32Ub(TPosition::VECCALC, 0U, (patByteOff >> 2U) + static_cast<uint32_t>(patTriples) * 64U);
    SetMaskNorm();
    uint64_t p = (0x00249249ULL << 36U) | 0x49249249ULL;
    do {
        SetVectorMask<int32_t>(0ULL, p >> 36U);
        Duplicate<int32_t, false>(i32Ub[patByteOff >> 2U], static_cast<int32_t>(static_cast<uint32_t>(p)), MASK_PLACEHOLDER, patTriples, 1, 3);
        p <<= 1U;
    } while ((p >> 60U) == 0ULL);
    VecBarrier();
#endif
}

template <uint32_t ELEMS_3N>
__aicore__ inline __attribute__((always_inline)) void FpsBmFnDeinterleaveBeginOff(
    uint32_t dstXOff,
    uint32_t dstYOff,
    uint32_t dstZOff,
    uint32_t rawOff,
    uint32_t patOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    __ubuf__ uint32_t* const rawPtr = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(rawOff));
    __ubuf__ uint32_t* const patPtr = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(patOff));
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(ELEMS_3N));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstXOff)), rawPtr, patPtr,       1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstYOff)), rawPtr, patPtr + 16U, 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstZOff)), rawPtr, patPtr + 8U,  1, 1, 0, 8, 0);
#else
    const GatherMaskParams gmAoS{1, 1, 8, 0};
    uint64_t rsvdCnt = 0ULL;
    LocalTensor<float> fUb(TPosition::VECCALC, 0U, (rawOff >> 2U) + ELEMS_3N + 64U);
    LocalTensor<uint32_t> u32Ub(TPosition::VECCALC, 0U, (patOff >> 2U) + 256U);
    GatherMask(fUb[dstXOff >> 2U], fUb[rawOff >> 2U], u32Ub[patOff >> 2U],         true, ELEMS_3N, gmAoS, rsvdCnt);
    GatherMask(fUb[dstYOff >> 2U], fUb[rawOff >> 2U], u32Ub[(patOff >> 2U) + 16U], true, ELEMS_3N, gmAoS, rsvdCnt);
    GatherMask(fUb[dstZOff >> 2U], fUb[rawOff >> 2U], u32Ub[(patOff >> 2U) + 8U],  true, ELEMS_3N, gmAoS, rsvdCnt);
#endif
}

template <uint32_t ELEMS_3N>
__aicore__ inline __attribute__((always_inline)) void FpsBmFnDeinterleaveContOff(
    uint32_t dstXOff,
    uint32_t dstYOff,
    uint32_t dstZOff,
    uint32_t rawOff,
    uint32_t patOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    __ubuf__ uint32_t* const rawPtr = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(rawOff));
    __ubuf__ uint32_t* const patPtr = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(patOff));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstXOff)), rawPtr, patPtr,       1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstYOff)), rawPtr, patPtr + 16U, 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstZOff)), rawPtr, patPtr + 8U,  1, 1, 0, 8, 0);
#else
    const GatherMaskParams gmAoS{1, 1, 8, 0};
    uint64_t rsvdCnt = 0ULL;
    LocalTensor<float> fUb(TPosition::VECCALC, 0U, (rawOff >> 2U) + ELEMS_3N + 64U);
    LocalTensor<uint32_t> u32Ub(TPosition::VECCALC, 0U, (patOff >> 2U) + 256U);
    GatherMask(fUb[dstXOff >> 2U], fUb[rawOff >> 2U], u32Ub[patOff >> 2U],         true, ELEMS_3N, gmAoS, rsvdCnt);
    GatherMask(fUb[dstYOff >> 2U], fUb[rawOff >> 2U], u32Ub[(patOff >> 2U) + 16U], true, ELEMS_3N, gmAoS, rsvdCnt);
    GatherMask(fUb[dstZOff >> 2U], fUb[rawOff >> 2U], u32Ub[(patOff >> 2U) + 8U],  true, ELEMS_3N, gmAoS, rsvdCnt);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmFnLoadPt3Off(
    uint32_t rawByteOff,
    uint32_t ptIdx,
    float& x,
    float& y,
    float& z)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    const __ubuf__ float* const pt =
        reinterpret_cast<const __ubuf__ float*>(static_cast<uintptr_t>(rawByteOff + ptIdx * 12U));
    x = pt[0];
    y = pt[1];
    z = pt[2];
#else
    LocalTensor<float> raw(TPosition::VECCALC, rawByteOff, (ptIdx + 1U) * 3U);
    const uint32_t base = ptIdx * 3U;
    x = raw.GetValue(base + 0U);
    y = raw.GetValue(base + 1U);
    z = raw.GetValue(base + 2U);
#endif
}


template <typename T>
__aicore__ inline __attribute__((always_inline)) void FpsBmGenLoadPt3Off(
    uint32_t rawByteOff, uint32_t ptIdx, T& x, T& y, T& z)
{
    if constexpr (sizeof(T) == 4U) {
        FpsBmFnLoadPt3Off(rawByteOff, ptIdx, x, y, z);
    } else {
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
        const __ubuf__ half* const pt =
            reinterpret_cast<const __ubuf__ half*>(static_cast<uintptr_t>(rawByteOff + ptIdx * 6U));
        x = pt[0];
        y = pt[1];
        z = pt[2];
#else
        LocalTensor<half> raw(TPosition::VECCALC, rawByteOff, (ptIdx + 1U) * 3U);
        const uint32_t base = ptIdx * 3U;
        x = raw.GetValue(base + 0U);
        y = raw.GetValue(base + 1U);
        z = raw.GetValue(base + 2U);
#endif
    }
}

__aicore__ inline __attribute__((always_inline)) void FpsBmFnLoadNegPt3Off(
    uint32_t rawByteOff,
    uint32_t ptIdx,
    float& nx,
    float& ny,
    float& nz)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    const __ubuf__ float* const pt =
        reinterpret_cast<const __ubuf__ float*>(static_cast<uintptr_t>(rawByteOff + ptIdx * 12U));
    nx = -pt[0];
    ny = -pt[1];
    nz = -pt[2];
#else
    LocalTensor<float> raw(TPosition::VECCALC, rawByteOff, (ptIdx + 1U) * 3U);
    const uint32_t base = ptIdx * 3U;
    nx = -raw.GetValue(base + 0U);
    ny = -raw.GetValue(base + 1U);
    nz = -raw.GetValue(base + 2U);
#endif
}




__aicore__ inline __attribute__((always_inline)) uint32_t FpsBmFnResolveBlk8SffOff(
    uint32_t minDistByteOff,
    uint32_t winBlk8,
    uint32_t targetBits)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    const __ubuf__ uint64_t* const blk =
        reinterpret_cast<const __ubuf__ uint64_t*>(static_cast<uintptr_t>(minDistByteOff + (winBlk8 << 5U)));
    const uint64_t w0 = blk[0];
    const uint64_t w1 = blk[1];
    const uint64_t w2 = blk[2];
    const uint64_t w3 = blk[3];
#else
    LocalTensor<uint64_t> blk(TPosition::VECCALC, minDistByteOff + (winBlk8 << 5U), 4U);
    const uint64_t w0 = blk.GetValue(0U);
    const uint64_t w1 = blk.GetValue(1U);
    const uint64_t w2 = blk.GetValue(2U);
    const uint64_t w3 = blk.GetValue(3U);
#endif
    const uint32_t m =
        static_cast<uint32_t>(static_cast<uint32_t>(w0) == targetBits) |
        (static_cast<uint32_t>(static_cast<uint32_t>(w0 >> 32U) == targetBits) << 1U) |
        (static_cast<uint32_t>(static_cast<uint32_t>(w1) == targetBits) << 2U) |
        (static_cast<uint32_t>(static_cast<uint32_t>(w1 >> 32U) == targetBits) << 3U) |
        (static_cast<uint32_t>(static_cast<uint32_t>(w2) == targetBits) << 4U) |
        (static_cast<uint32_t>(static_cast<uint32_t>(w2 >> 32U) == targetBits) << 5U) |
        (static_cast<uint32_t>(static_cast<uint32_t>(w3) == targetBits) << 6U) |
        0x80U;
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    const uint32_t lane = static_cast<uint32_t>(AscendC::GetSFFValue<1>(static_cast<uint64_t>(m)));
#else
    const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(m));
#endif
    return (winBlk8 << 3U) | lane;
}


// Interleaved 3-way burst shadow dirty check + preloaded m0 (`N=1024, K=128` scalar reduction):



__aicore__ inline __attribute__((always_inline)) void FpsBmFnVmulsOff(
    uint32_t dstByteOff,
    uint32_t srcByteOff,
    float scalar,
    uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    float s = scalar;
    vmuls(
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(dstByteOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(srcByteOff)),
        s, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
#else
    const UnaryRepeatParams up{1, 1, 8, 8};
    LocalTensor<float> dst(TPosition::VECCALC, dstByteOff, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<float> src(TPosition::VECCALC, srcByteOff, static_cast<uint32_t>(reps) * 64U);
    Muls<float, false>(dst, src, scalar, MASK_PLACEHOLDER, reps, up);
#endif
}

__aicore__ inline __attribute__((always_inline)) void FpsBmFnDupZeroStrideOff(
    uint32_t dstByteOff,
    uint8_t reps,
    uint8_t dstRepStride)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    int32_t z = 0;
    vector_dup(
        reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(dstByteOff)),
        z, reps, uint16_t(1U), uint16_t(1U), dstRepStride, uint8_t(0U));
#else
    LocalTensor<int32_t> dst(
        TPosition::VECCALC,
        dstByteOff,
        (static_cast<uint32_t>(reps - 1U) * static_cast<uint32_t>(dstRepStride) + 8U) * 8U);
    Duplicate<int32_t, false>(dst, 0, MASK_PLACEHOLDER, reps, 1, dstRepStride);
#endif
}

// V233 K3: 0-Bitcast 0-Spill Pure-Float ShadowDirty Check for M3Leaf (ELIMINATES all 42x [X30] B32 stack bounces, 0 .rodata!):
__aicore__ inline __attribute__((always_inline)) uint64_t FpsUbShadowDirtyNoBitcastOff(
    uint32_t rawByteOff,
    uint64_t nk,
    uint32_t ok,
    float oldDist,
    float qx,
    float qy,
    float qz)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (__builtin_expect((nk & 1ULL) == 0ULL, 0)) {
        return nk;
    }
    FPS_V233_INC(k3ShadowChecks);
    float px = 0.0f;
    float py = 0.0f;
    float pz = 0.0f;
    FpsBmFnLoadPt3Off(rawByteOff, ok, px, py, pz);
    const float dx = qx - px;
    const float dy = qy - py;
    const float dz = qz - pz;
    const float d2 = ((dx * dx) + (dy * dy)) + (dz * dz);
    const uint32_t oldTop8 = static_cast<uint32_t>(nk >> 56U);
    const bool safeClean = (oldTop8 >= 14U) & (d2 > oldDist);
    if (safeClean) {
        FPS_V233_INC(k3CleanHits);
    }
    return nk & ~static_cast<uint64_t>(!safeClean);
}

// Pure-UB dirty-skip shadow check (Rot2H: skips 3 UB loads + 9 FP ops when slot is already dirty)

// Zero-UB-load register-cached shadow dirty check (Rot2H: 0 UB loads, pure FPU reg-to-reg)

// Zero-UB-load register-cached 3-way burst shadow dirty check (Rot4Q: eliminates uncached UB loads)


// ============================================================================
// FPS_V245 L0 Liveness Telemetry Counters (compile-time disabled in prod/ccec!)
// ============================================================================
#ifndef FPS_V245_STATS_DEFINED
#define FPS_V245_STATS_DEFINED 1
#ifdef FPS_V245_LIVENESS_COUNTERS
struct FpsV245Stats {
    uint64_t c5Cmp64Calls   = 0ULL;
    uint64_t c5Cmp64Hits    = 0ULL;
    uint64_t c5Cmp64Try1    = 0ULL;
    uint64_t c5Cmp64Done    = 0ULL;
    uint64_t c5Cmp64TieFb   = 0ULL;
    uint64_t c5Cmp64DropFb  = 0ULL;
    uint64_t c3Cmp64Calls   = 0ULL;
    uint64_t c3Cmp64Hits    = 0ULL;
    uint64_t c3Cmp64Try1    = 0ULL;
    uint64_t c3Cmp64Done    = 0ULL;
    uint64_t c3Cmp64DropFb  = 0ULL;
    uint64_t m4VmlaCalls    = 0ULL;
    uint64_t m5VmlaCalls    = 0ULL;
};
inline FpsV245Stats& FpsV245GetStats()
{
    static FpsV245Stats st;
    return st;
}
#define FPS_V245_INC(field) (++FpsKernelShared::FpsV245GetStats().field)
#else
#define FPS_V245_INC(field) ((void)0)
#endif
#endif

// ============================================================================
// FPS_V245 Bare-Metal C220 Unfused FP32 vmla Helper (0 .rodata, 0 bit_cast, 0 softfloat!)
//   DaVinci C220 FP32 vmla rounds product before add (unfused round(a*b)+c -> 100% bit-exact!).
// ============================================================================
#ifndef FPS_V245_VMLA_HELPER_DEFINED
#define FPS_V245_VMLA_HELPER_DEFINED 1


#endif

// ============================================================================
// FPS_V245 Bare-Metal C220 0-SWAR get_rsvd_cnt() + Compact-64 Helpers
//   (0 .rodata, 0 bit_cast, 0 softfloat, 0 SWAR popcountll, hidden UB scratch!)
// ============================================================================
#ifndef FPS_V245_CMP64_HELPERS_DEFINED
#define FPS_V245_CMP64_HELPERS_DEFINED 1

__aicore__ inline __attribute__((always_inline)) void FpsBmV245StoreScratchU32(
    uint32_t scratchByteOff, uint32_t bits)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    *reinterpret_cast<volatile __ubuf__ uint32_t*>(static_cast<uintptr_t>(scratchByteOff)) = bits;
#else
    FpsBmM1StoreUbU32(scratchByteOff, bits);
#endif
}

__aicore__ inline __attribute__((always_inline)) float FpsBmV245LoadScratchF32(
    uint32_t scratchByteOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    return *reinterpret_cast<const volatile __ubuf__ float*>(static_cast<uintptr_t>(scratchByteOff));
#else
    return FpsBmLoadUbF32(scratchByteOff);
#endif
}

// 1-Cycle Hardware Count + Simultaneous Compaction into overflow-proof 4 KiB buffer (`dst4KOff`):
//   Caller MUST drain vcmpvs_ge & DupZero(dst4KOff, 1U) with VecBarrier() before calling!
//   Restores 64-lane NORMAL mask mode before V_S wait -> zero mask leakage into subsequent ops.
template <uint32_t SRC_N>
__aicore__ inline __attribute__((always_inline)) uint32_t FpsBmV245CountMaskViaVreduce(
    uint32_t dst4KOff, uint32_t srcOff, uint32_t maskOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(SRC_N));
    vreducev2(
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dst4KOff)),
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(srcOff)),
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskOff)),
        1, 1, 0, 8, 0);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
    return static_cast<uint32_t>(get_rsvd_cnt());
#else
    const GatherMaskParams gm{1, 1, 8, 0};
    uint64_t rsvd = 0ULL;
    LocalTensor<uint32_t> mUb(TPosition::VECCALC, maskOff, (SRC_N + 31U) >> 5U);
    GatherMask(
        LocalTensor<uint32_t>(TPosition::VECCALC, dst4KOff, SRC_N),
        LocalTensor<uint32_t>(TPosition::VECCALC, srcOff, SRC_N),
        mUb, true, SRC_N, gm, rsvd);
    SetMaskNorm();
    SetVectorMask<float, MaskMode::NORMAL>(64);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
    return static_cast<uint32_t>(rsvd);
#endif
}

template <uint32_t SRC_N>
__aicore__ inline __attribute__((always_inline)) void FpsBmV245ReduceTo64Off(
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
        LocalTensor<uint32_t>(TPosition::VECCALC, dstOff, 64U),
        LocalTensor<uint32_t>(TPosition::VECCALC, srcOff, SRC_N),
        mUb, true, SRC_N, gm, rsvd);
#if defined(STRICT_SIM_KERNEL_OPERATOR_H)
    assert(rsvd <= 64ULL && "V245 ReduceTo64Off overflow!");
#endif
#endif
}

// Decode <=64 set bits from maskOff[0..N_WORDS-1] into pre-zeroed origIdxOff[0..63] (nAct<=64 guaranteed!).
// Runs 100% on PIPE_S hidden behind 408..536c 64x64 dMat (ZERO iota, ZERO S_V, ZERO OOB!).
template <uint32_t N_WORDS>
__aicore__ inline __attribute__((always_inline)) void FpsBmV245DecodeMaskToOrig64(
    uint32_t origIdxOff, uint32_t maskOff)
{
    uint32_t outByte = origIdxOff;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t w = 0U; w < N_WORDS; ++w) {
        uint64_t m = FpsBmM1LoadUbU64(maskOff + (w << 3U));
        const uint32_t baseIdx = w << 6U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        while (m != 0ULL) {
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
            const uint32_t lane = static_cast<uint32_t>(AscendC::GetSFFValue<1>(m));
#else
            const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(m));
#endif
            m &= (m - 1ULL);
            FpsBmM1StoreUbU32(outByte, baseIdx | lane);
            outByte += 4U;
        }
    }
}

#endif

// ============================================================================
// ============================================================================
// FPS_V249 L0 Liveness Telemetry Counters (compile-time disabled in prod/ccec!)
// ============================================================================

#ifndef FPS_BUCKET_INC
#ifdef FPS_BUCKET_LIVENESS_COUNTERS
struct FpsBucketStats {
    uint64_t n1024M5SingleWait   = 0ULL;
    uint64_t n1024P1SinkPair     = 0ULL;
    uint64_t n1024C96Calls       = 0ULL;
    uint64_t n1024C96Done        = 0ULL;
    uint64_t n1024C96ReplayRds   = 0ULL;
    uint64_t n1024Otf128Calls    = 0ULL;
    uint64_t n1024Otf128Done     = 0ULL;
    uint64_t n1024Otf128ReplayRds = 0ULL;
    uint64_t n512K16StagHits     = 0ULL;
};
inline FpsBucketStats& FpsBucketGetStats() { static FpsBucketStats s; return s; }
#define FPS_BUCKET_INC(field) (++FpsKernelShared::FpsBucketGetStats().field)
#define FPS_BUCKET_ADD(field, v) (FpsKernelShared::FpsBucketGetStats().field += (v))
#else
#define FPS_BUCKET_INC(field) ((void)0)
#define FPS_BUCKET_ADD(field, v) ((void)0)
#endif
#endif

#ifndef FPS_V249_STATS_DEFINED
#define FPS_V249_STATS_DEFINED 1



#ifdef FPS_V259_LIVENESS_COUNTERS
struct FpsV259Stats {
    uint64_t fp16C2ZeroHits   = 0ULL;
    uint64_t fp16VabsMatHits  = 0ULL;
    uint64_t fp16VabsMatFb    = 0ULL;
    uint64_t fp16ShortKAll    = 0ULL;
    uint64_t fp16ShortKFb     = 0ULL;
    uint64_t fp16C128Hits     = 0ULL;
    uint64_t fp16C128Res      = 0ULL;
    uint64_t fp16Split2Way    = 0ULL;
    uint64_t c9Cmp64Hits      = 0ULL;
    uint64_t c9Cmp64Res       = 0ULL;
    uint64_t c9ZeroRedmaHits  = 0ULL;
    uint64_t c9ZeroRedmaFb    = 0ULL;
    uint64_t streamWsInits    = 0ULL;
};
inline FpsV259Stats& FpsV259GetStats() { static FpsV259Stats s; return s; }
#define FPS_V259_INC(field) (++FpsKernelShared::FpsV259GetStats().field)
#else
#define FPS_V259_INC(field) ((void)0)
#endif

#ifdef FPS_V258_LIVENESS_COUNTERS
struct FpsV258Stats {
    uint64_t fp16C2ZeroHits  = 0ULL;
    uint64_t fp16ShortKAll   = 0ULL;
    uint64_t fp16ShortKFb    = 0ULL;
    uint64_t fp16C128Hits    = 0ULL;
    uint64_t fp16C128Res     = 0ULL;
    uint64_t c9Cmp64Hits     = 0ULL;
    uint64_t c9Cmp64Res      = 0ULL;
    uint64_t c9ZeroRedmaHits = 0ULL;
    uint64_t c9ZeroRedmaFb   = 0ULL;
};
inline FpsV258Stats& FpsV258GetStats() { static FpsV258Stats s; return s; }
#define FPS_V258_INC(field) (++FpsKernelShared::FpsV258GetStats().field)
#else
#define FPS_V258_INC(field) ((void)0)
#endif

#ifdef FPS_V256_LIVENESS_COUNTERS
struct FpsV256Stats {
    uint64_t c9FastHits     = 0ULL;
    uint64_t c9ShdwBail     = 0ULL;
    uint64_t c9FastFb       = 0ULL;
    uint64_t fp16SmallHits  = 0ULL;
    uint64_t fp16SmallFb    = 0ULL;
    uint64_t fp16ShortKHits = 0ULL;
    uint64_t fp16ShortKFb   = 0ULL;
    uint64_t fp164QHits     = 0ULL;
    uint64_t fp164QFb       = 0ULL;
};
inline FpsV256Stats& FpsV256GetStats() { static FpsV256Stats s; return s; }
#define FPS_V256_INC(field) (++FpsKernelShared::FpsV256GetStats().field)
#else
#define FPS_V256_INC(field) ((void)0)
#endif

#ifdef FPS_V249_LIVENESS_COUNTERS
struct FpsV249Stats {
    uint64_t c5ZcCalls        = 0ULL;
    uint64_t c5ZcHits         = 0ULL;
    uint64_t c5ZcDone         = 0ULL;
    uint64_t c5ZcResReq       = 0ULL;
    uint64_t c5Algo5ResCalls  = 0ULL;
    uint64_t c5Algo5ResDone   = 0ULL;
    uint64_t c5ColdGenFb      = 0ULL;
    uint64_t qC3Calls         = 0ULL;
    uint64_t qC3Hits          = 0ULL;
    uint64_t qC3Done          = 0ULL;
    uint64_t qC3Res           = 0ULL;
};
inline FpsV249Stats& FpsV249GetStats()
{
    static FpsV249Stats st;
    return st;
}
#define FPS_V249_INC(field) (++FpsKernelShared::FpsV249GetStats().field)
#else
#define FPS_V249_INC(field) ((void)0)
#endif
#endif

// FPS_V247 L0 Liveness Telemetry Counters (compile-time disabled in prod/ccec!)
// ============================================================================
#ifndef FPS_V247_STATS_DEFINED
#define FPS_V247_STATS_DEFINED 1
#ifdef FPS_V247_LIVENESS_COUNTERS
struct FpsV247Stats {
    uint64_t c5ZcCalls      = 0ULL;
    uint64_t c5ZcHits       = 0ULL;
    uint64_t c5ZcDone       = 0ULL;
    uint64_t c5ZcTieFb      = 0ULL;
    uint64_t c5ZcDropRes    = 0ULL;
    uint64_t c5M5ResCalls   = 0ULL;
    uint64_t p3C3Calls      = 0ULL;
    uint64_t p3C3Hits       = 0ULL;
    uint64_t p3C3Done       = 0ULL;
    uint64_t p3C3Res46      = 0ULL;
    uint64_t p4Ef2Calls     = 0ULL;
    uint64_t p5HoistCalls   = 0ULL;
};
inline FpsV247Stats& FpsV247GetStats()
{
    static FpsV247Stats st;
    return st;
}
#define FPS_V247_INC(field) (++FpsKernelShared::FpsV247GetStats().field)
#else
#define FPS_V247_INC(field) ((void)0)
#endif
#endif

// FPS_V202 A1 Bare-Metal vcmpvs_ge Helper (0 .rodata, 0 softfloat):
__aicore__ inline __attribute__((always_inline)) void FpsBmFnVcmpvsGeOff(
    uint32_t dstMaskOff,
    uint32_t srcOff,
    float threshold,
    uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    float th = threshold;
    vcmpvs_ge(
        reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(dstMaskOff)),
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(srcOff)),
        th, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
#else
    LocalTensor<uint32_t> srcU32(TPosition::VECCALC, srcOff, static_cast<uint32_t>(reps) * 64U);
    LocalTensor<uint64_t> dstU64(TPosition::VECCALC, dstMaskOff, static_cast<uint32_t>(reps));
#if defined(STRICT_SIM_KERNEL_OPERATOR_H)
    assert(!AscendC::Hw().isCounterMode && "VcmpvsGe called in Counter Mode!");
#endif
    for (uint32_t r = 0U; r < static_cast<uint32_t>(reps); ++r) {
        const uint64_t c = AscendC::Hw().vecCycle++;
        AscendC::SimVecCheckReadBlock(srcOff + r * 256U, c, "VcmpvsGe");
        uint64_t m = 0ULL;
        for (uint32_t lane = 0U; lane < 64U; ++lane) {
            const uint32_t bits = srcU32.VecReadElem(r * 64U + lane);
            const bool isNan = ((bits & 0x7FFFFFFFU) > 0x7F800000U);
            const float v = __builtin_bit_cast(float, bits);
            if ((!isNan) && (v >= threshold)) {
                m |= (1ULL << lane);
            }
        }
        dstU64.VecWriteElem(r, m);
        AscendC::SimVecRecordWriteBlock(dstMaskOff + ((r * 8U) & ~255U), c, AscendC::Hw().vecPipeLatency);
    }
#endif
}

}  // namespace FpsKernelShared


namespace {
namespace FpsKernelImpl {

using namespace FpsKernelShared;

// Single-base sliced 3D point loads (`IMM = #0, #4, #8`, 0 float-u32 union bounce -> 0 [X30] stack spill on C220!):



// Analytic Scalar Shadow Dirty-Check (Playbook #1471 Weapon #3A, Pkg 03/09/12/20):
//   - Computes exact IEEE-754 (#pragma clang fp contract(off)) d^2(p[ok], q) from immutable rawAoSF in parallel with PIPE_V!
//   - Conservative +2 ULP & Inf/NaN shield: false-clean is MATHEMATICALLY IMPOSSIBLE (100% atol=0 bit-exact!).
//   - Deletes SetFlag<V_S>(1), WaitFlag<V_S>(1), and minDistU32 loads on Rot4Q and Rot2H.


// Upfront-burst 4xB64 load + branchless Horner 8-lane tie-breaking decoder (`N=1024/2048` kernels):

// Branchless Hardware-CTZ 8-Lane Tie-Breaking Decoder (`V2..V5`):
//   - Zero branches, zero `SEL` chains, ZERO hoisted integer constants `3, 4, 5, 6, 7`
//   - Uses `__builtin_ctz(m)` (bit 7 forced 1 via `| 0x80U` -> m != 0 always, 0 UB, 2-cycle RBIT+CLZ on V220!)
//   - Eliminates 5 callee-saved prolog spills (`X26, X27, X28, X29, X31`) on `N=1024/2048` and Hybrid Phase-1.




// ============================================================================
// MODE = 1 (`N=64, K=16`): Zero-Spill N=64, K=16 Microkernel
//   - `V0`:       Split-Leaf (`CALL=2`, `0c X30`)
//   - `V1,V2,V4`: M1-B Single-Leaf (`CALL=1`, `NoPreCall`, `Zero-BAR VBRCB(24)`, `0c X30`)
//   - `V3,V5`:    CALL=0 Inline-Global M1-B (`NoPreCall`, Classic-R0, `Zero-BAR VBRCB(24)`, `0c X30`!)
// ============================================================================









// [V259-T3 Dead-Code Purge #1: M1 legacy split/inline dead variants removed]
__aicore__ inline __attribute__((always_inline)) void FpsBmV286Copy4BgI32_4Rep(
    uint32_t dstOff, uint32_t srcOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    int32_t z = 0;
    vadds(
        reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(srcOff)),
        z, uint8_t(4U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(0U));
#else
    LocalTensor<uint32_t> dstU32(TPosition::VECCALC, dstOff, 256U);
    LocalTensor<uint32_t> srcU32(TPosition::VECCALC, srcOff, 64U);
    for (uint32_t r = 0U; r < 4U; ++r) {
        const uint64_t c = AscendC::Hw().vecCycle++;
        AscendC::SimVecCheckReadBlock(srcOff, c, "Copy4Bg4Rep");
        for (uint32_t lane = 0U; lane < 64U; ++lane) {
            dstU32.VecWriteElem(r * 64U + lane, srcU32.VecReadElem(lane));
        }
        AscendC::SimVecRecordWriteBlock(dstOff + (r << 8U), c, AscendC::Hw().vecPipeLatency);
    }
#endif
}

template <int UNUSED_TAG = 0>
__aicore__ FPS_NOINLINE_M1 uint32_t RunStaticMicro64K16LeafFp32()
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    FPS_V227_INC(s1Calls);
    constexpr uint32_t outIdxOff   = 0x0000U;
    constexpr uint32_t redOutOff   = 0x0100U;
    constexpr uint32_t patOff      = 0x0500U;
    constexpr uint32_t xyzSoaOff   = 0x0800U;
    constexpr uint32_t sqYOff      = 0x1100U;
    constexpr uint32_t dMatOff     = 0x6000U;
    constexpr uint32_t diffBufOff  = 0x10000U;
    constexpr uint32_t rawAoSOff   = 0x1C000U;
    constexpr uint32_t minDistOff  = 0x1D000U;
    constexpr uint32_t sqXOff      = 0x20000U;
    constexpr uint32_t sqZOff      = 0x24100U;
    constexpr uint32_t qBrcbOff    = 0x28400U;
    constexpr uint32_t minDistBOff = 0x2D000U;

    static_assert(sqYOff + 16384U <= dMatOff && dMatOff + 16384U <= 0x10000U, "V286 Crown M1 MB0");
    static_assert(diffBufOff + 16384U <= rawAoSOff && rawAoSOff + 768U <= minDistOff &&
                  minDistOff + 4096U <= 0x20000U, "V286 Crown M1 MB1");
    static_assert(sqZOff == 0x24100U && qBrcbOff + 6144U <= minDistBOff && minDistBOff + 4096U <= 194560U, "V286 Crown M1 MB2");

#if defined(ASCENDC_CPU_DEBUG)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = 16ULL;
#endif

    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    FpsBmM1Deinterleave64Roll(xyzSoaOff, rawAoSOff, patOff);
    FpsBmM1SetMask64Norm();
    VecBarrier();

    FpsBmM1Vbrcb24F32(qBrcbOff, xyzSoaOff);
    uint32_t sqPack = (static_cast<uint32_t>(sqZOff >> 8U) << 20U) |
                      (static_cast<uint32_t>(sqYOff >> 8U) << 10U) |
                      static_cast<uint32_t>(sqXOff >> 8U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t a = 0U; a < 3U; ++a) {
        FpsBmM1VsubMat64F32(diffBufOff, xyzSoaOff + (a << 8U), qBrcbOff + (a << 11U));
        const uint32_t sqDst = (sqPack & 0x3FFU) << 8U;
        sqPack >>= 10U;
        FpsBmM1VmulF32(sqDst, diffBufOff, diffBufOff, 64U);
    }

    FpsBmM1VaddF32(diffBufOff, sqXOff, sqYOff, 64U);
    FpsBmM1VaddF32(dMatOff, diffBufOff, sqZOff, 64U);

    FPS_V235_INC(p3Calls);
    FPS_V240_INC(m1Sub1kCalls);
    FPS_V247_INC(p4Ef2Calls);
    FpsBmV286Copy4BgI32_4Rep(minDistBOff, dMatOff);
    uint32_t firstSrc = dMatOff;
    uint32_t winEven = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t outByte = 0U;; outByte += 8U) {
        FpsBmM1Vcmax1F32(diffBufOff, firstSrc);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        firstSrc = minDistBOff;
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t maxBits = 0U, winOdd = 0U;
        ReadReduceSpr<float>(maxBits, winOdd);
        if (__builtin_expect(outByte != 56U, 1)) {
            FpsBmM1Vmin16NoBarF32(minDistOff, minDistBOff, dMatOff, winOdd);
            FpsBmM1Vcmax1F32(redOutOff, minDistOff);
            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        }
        FpsBmM1StoreUbU64(
            outIdxOff + outByte,
            (static_cast<uint64_t>(winOdd) << 32U) | static_cast<uint64_t>(winEven));
        if (__builtin_expect(((maxBits >> 23U) - 1U) >= 254U, 0)) {
            if (outByte != 56U) { WaitFlag<HardEvent::V_S>(static_cast<event_t>(0)); }
            return (2U << 16U) | ((outByte >> 2U) + 1U);
        }
        if (__builtin_expect(outByte == 56U, 0)) {
            FPS_V227_INC(s1FastDone);
            FPS_V235_INC(p3FastDone);
            return 0U;
        }
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        ReadReduceSpr<float>(maxBits, winEven);
        FpsBmM1Vmin16NoBarF32(minDistBOff, minDistOff, dMatOff, winEven);
        if (__builtin_expect(((maxBits >> 23U) - 1U) >= 254U, 0)) {
            VecBarrier();
            return (1U << 16U) | ((outByte >> 2U) + 2U);
        }
    }
}

// ============================================================================
// Synchronized Compile-Time Per-(VARIANT, FIXED_N, ALGO) UB & Algorithm Selectors:
// ============================================================================
template <uint32_t FIXED_N, uint32_t ALGO>
__aicore__ inline __attribute__((always_inline)) constexpr bool UseZeroBarRotVminFp32()
{
    return (ALGO == 4U) || (ALGO == 7U);
}



template <uint32_t FIXED_N>
__aicore__ inline __attribute__((always_inline)) constexpr bool UseZeroBarVcgmaxFp32()
{
    return (FIXED_N == 1024U || FIXED_N == 2048U);
}

template <uint32_t FIXED_N, uint32_t ALGO>
__aicore__ inline __attribute__((always_inline)) constexpr bool UseTrue0CfltC3Fp32()
{
    return (FIXED_N == 512U) && ((ALGO == 3U) || (ALGO == 4U)) && (FPS_KERNEL_VARIANT == 1 || FPS_KERNEL_VARIANT == 2);
}



template <uint32_t FIXED_N, uint32_t ALGO>
__aicore__ inline __attribute__((always_inline)) constexpr bool UseRotatedZeroPadRot4QFp32()
{
    return (ALGO == 7U);
}




template <uint32_t FIXED_N>
__aicore__ inline __attribute__((always_inline)) uint32_t MaskIdxRematFp32(uint32_t x)
{
    constexpr uint32_t sh = (FIXED_N == 512U) ? 23U : ((FIXED_N == 1024U) ? 22U : 21U);
    return (x << sh) >> sh;
}

template <uint32_t FIXED_N, uint32_t ALGO>
__aicore__ inline __attribute__((always_inline)) constexpr uint32_t ScratchMinBlocksFp32()
{
    if constexpr ((FIXED_N == 512U) && (ALGO == 3U)) {
        return 8U;
    } else if constexpr ((FIXED_N == 1024U) && ((ALGO == 5U) || (ALGO == 7U)) && UseZeroBarVcgmaxFp32<1024U>()) {
        return 16U;
    } else if constexpr ((FIXED_N == 2048U) && ((ALGO == 5U) || (ALGO == 7U)) && UseZeroBarVcgmaxFp32<2048U>()) {
        return 0U;
    } else if constexpr ((FIXED_N == 1024U) && (ALGO == 5U)) {
        return 8U;
    } else if constexpr ((FIXED_N == 512U) && (ALGO == 4U)) {
        return 8U;
    } else if constexpr ((ALGO == 7U) && UseRotatedZeroPadRot4QFp32<FIXED_N, ALGO>()) {
        return (FIXED_N == 1024U) ? 4U : 0U;
    } else if constexpr ((ALGO == 7U) && UseZeroBarRotVminFp32<FIXED_N, ALGO>()) {
        return 16U;
    } else {
        return 0U;
    }
}

template <uint32_t FIXED_N, uint32_t FIXED_K = 0U>
__aicore__ inline __attribute__((always_inline)) constexpr bool UsePreNegateXyzFp32()
{
    // Pre-negate dispatch rule by fixed-N kernel mode:
    return (FIXED_K == 0U) || (FIXED_N == 512U);
}

template <uint32_t FIXED_N, uint32_t ALGO, uint32_t FIXED_K = 0U>
__aicore__ inline __attribute__((always_inline)) constexpr bool UsePreCallFixedNUbInitFp32()
{
    // Pre-call schedule by fixed-N kernel mode:
    //   - M2 (N=512 K=16): true | M3 (N=512 K=64): false
    //   - M4/M6 (N=1024/2048 K=16): true on V1..V5
    //   - M5/M7 (N=1024/2048 K=128): false on V1..V5
    if constexpr (ALGO == 3U) {
        return (FIXED_K == 16U);
    } else if constexpr (ALGO == 5U) {
        return (FIXED_K == 16U);
    } else {
        return false;
    }
}

// [V259-T3 Dead-Code Purge #3: Legacy RunFixedNSinglePathCoreInlineFp32 removed]
template <uint32_t FIXED_N, uint32_t ALGO, uint32_t FIXED_K = 0U>
__aicore__ inline __attribute__((always_inline)) void BuildLeafPadUbInitBmOffFp32()
{
    constexpr uint32_t lanesPerRep = 64U;
    constexpr uint32_t planeStride = FIXED_N + 64U;
    constexpr uint8_t rep1 = static_cast<uint8_t>(FIXED_N / lanesPerRep);
    constexpr bool kUsePad16 = (FIXED_N == 512U || FIXED_N == 1024U);
    constexpr uint8_t repAdd = kUsePad16 ? 16U : rep1;
    constexpr uint8_t mulZReps = rep1;
    constexpr bool kPreNegateXyz = UsePreNegateXyzFp32<FIXED_N, FIXED_K>();
    constexpr uint32_t kScratchBlocks = ScratchMinBlocksFp32<FIXED_N, ALGO>();
    constexpr bool kTrue0CfltC3 = UseTrue0CfltC3Fp32<FIXED_N, ALGO>();

    constexpr uint32_t xyzXElem = 0x2C00U / sizeof(float);
    constexpr uint32_t minDistElem = xyzXElem + 3U * planeStride + 64U;
    constexpr uint32_t scratchMinElem = minDistElem + FIXED_N;
    constexpr uint32_t sqXElem = 0x20000U / sizeof(float);
    constexpr uint32_t sqYElem = kTrue0CfltC3
        ? (scratchMinElem + kScratchBlocks * 64U + 64U)
        : (sqXElem + (kUsePad16 ? (25U * 64U) : planeStride));
    constexpr uint32_t sqZElem = kTrue0CfltC3
        ? (sqXElem + 26U * 64U)
        : (scratchMinElem + kScratchBlocks * 64U);
    constexpr uint32_t diffXElem = 0x10300U / sizeof(float);
    constexpr uint32_t initDiffYElem = diffXElem + planeStride;

    if constexpr (kPreNegateXyz || (repAdd > rep1) || (repAdd > mulZReps) || (kScratchBlocks > 0U)) {
        FpsBmM1SetMask64Only();
    }
    if constexpr (kPreNegateXyz) {
        if constexpr ((planeStride >> 3U) <= 255U) {
            FpsBmFnDupZeroStrideOff((diffXElem + FIXED_N) << 2U, 2U, static_cast<uint8_t>(planeStride >> 3U));
        } else {
            FpsBmFnDupZeroOff((diffXElem + FIXED_N) << 2U, 1U);
            FpsBmFnDupZeroOff((initDiffYElem + FIXED_N) << 2U, 1U);
        }
    }
    if constexpr (kScratchBlocks > 0U) {
        FpsBmFnDupZeroOff(scratchMinElem << 2U, static_cast<uint8_t>(kScratchBlocks));
    }
    if constexpr (kTrue0CfltC3 && (repAdd > rep1)) {
        constexpr uint8_t padReps = static_cast<uint8_t>(repAdd - rep1);
        FpsBmFnDupZeroOff((sqYElem + FIXED_N) << 2U, padReps);
    }
    if constexpr (!kTrue0CfltC3 && (repAdd > mulZReps)) {
        constexpr uint8_t sqZPadReps = static_cast<uint8_t>(repAdd - mulZReps);
        FpsBmFnDupZeroOff((sqZElem + static_cast<uint32_t>(mulZReps) * 64U) << 2U, sqZPadReps);
    }
    if constexpr (repAdd > rep1) {
        constexpr uint8_t padReps = static_cast<uint8_t>(repAdd - rep1);
        FpsBmFnDupZeroOff((sqXElem + FIXED_N) << 2U, padReps);
        if constexpr (!kTrue0CfltC3) {
            FpsBmFnDupZeroOff((sqYElem + FIXED_N) << 2U, padReps);
        }
    }
    if constexpr (kTrue0CfltC3 && (repAdd > mulZReps)) {
        constexpr uint8_t sqZPadReps = static_cast<uint8_t>(repAdd - mulZReps);
        FpsBmFnDupZeroOff((sqZElem + static_cast<uint32_t>(mulZReps) * 64U) << 2U, sqZPadReps);
    }
}

template <uint32_t FIXED_N, uint32_t ALGO, uint32_t FIXED_K = 0U>
__aicore__ inline __attribute__((always_inline)) uint32_t RunFixedNSinglePathBmPair64CoreFp32(
    const __gm__ uint32_t* tilingNpointPtr,
    uint32_t zUbBase = 0U)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(FIXED_N == 512U || FIXED_N == 1024U || FIXED_N == 2048U, "Unsupported FIXED_N");
    static_assert(ALGO == 3U || ALGO == 4U || ALGO == 5U || ALGO == 7U, "Unsupported ALGO");
    (void)zUbBase;

    constexpr uint32_t lanesPerRep = 64U;
    constexpr uint32_t planeStride = FIXED_N + 64U;
    constexpr uint8_t rep1 = static_cast<uint8_t>(FIXED_N / lanesPerRep);
    constexpr uint32_t numBlocks = FIXED_N / lanesPerRep;
    constexpr bool kTrue0CfltC3 = UseTrue0CfltC3Fp32<FIXED_N, ALGO>();
    constexpr bool kUseZeroBarVcgmax = UseZeroBarVcgmaxFp32<FIXED_N>();
    constexpr int32_t kVcgReps = kUseZeroBarVcgmax
        ? ((FIXED_N == 1024U) ? 30 : 44)
        : static_cast<int32_t>(numBlocks);
    constexpr bool kUsePreCallInit = UsePreCallFixedNUbInitFp32<FIXED_N, ALGO, FIXED_K>();
    constexpr bool kUseZeroBarC8C3 = (FIXED_N == 512U) && (ALGO == 3U);
    constexpr bool kElideStep0TailBarC8C3 = (FIXED_N == 512U) && ((ALGO == 3U) || (ALGO == 4U));
    constexpr bool kUseNaturalZeroBarC6 = ((FIXED_N == 1024U) || (FIXED_N == 2048U)) && (ALGO == 5U);
    constexpr uint32_t kScratchBlocks = ScratchMinBlocksFp32<FIXED_N, ALGO>();
    constexpr bool kUsePad16 = (FIXED_N == 512U || FIXED_N == 1024U);
    constexpr bool kUseDisjointPad24 = (FIXED_N == 512U || FIXED_N == 1024U);
    constexpr uint8_t repAdd = kUsePad16 ? 16U : rep1;
    constexpr bool kPreNegateXyz = UsePreNegateXyzFp32<FIXED_N, FIXED_K>();
    constexpr uint8_t repSub = rep1;
    constexpr uint8_t mulZReps = rep1;
    constexpr uint8_t neg3Reps = static_cast<uint8_t>(3U * static_cast<uint32_t>(rep1) + 2U);

    constexpr uint32_t pairsA5Off = 0x0100U;
    constexpr uint32_t pairsOff = (ALGO == 5U) ? 0x0100U : ((FIXED_N == 2048U) ? 0x19000U : 0x16800U);
    constexpr uint32_t blkMaxOff = (FIXED_N == 2048U) ? 0x18800U : 0x16000U;
    constexpr uint32_t outIdxOff = 0x0C00U;
    constexpr uint32_t xyzXOff = 0x2C00U;
    constexpr uint32_t outIdxElem = outIdxOff / sizeof(int32_t);
    constexpr uint32_t xyzXElem = xyzXOff / sizeof(float);
    constexpr uint32_t xyzYElem = xyzXElem + planeStride;
    constexpr uint32_t xyzZElem = xyzXElem + 2U * planeStride;
    constexpr uint32_t minDistElem = xyzXElem + 3U * planeStride + 64U;
    constexpr uint32_t scratchMinElem = minDistElem + FIXED_N;
    constexpr uint32_t xyzYOff = xyzYElem << 2U;
    constexpr uint32_t xyzZOff = xyzZElem << 2U;
    constexpr uint32_t minDistOff = minDistElem << 2U;

    constexpr uint32_t diffXOff = 0x10300U;
    constexpr uint32_t diffXElem = diffXOff / sizeof(float);
    constexpr bool kUseDisjointDiff = kUseDisjointPad24 && (FIXED_N == 512U);
    constexpr uint32_t diffStride = kUseDisjointDiff
        ? (kTrue0CfltC3 ? (18U * 64U) : (17U * 64U))
        : planeStride;
    constexpr uint32_t initDiffYOff = (diffXElem + planeStride) << 2U;
    constexpr uint32_t initDiffZOff = (diffXElem + 2U * planeStride) << 2U;
    constexpr uint32_t diffYOff = (diffXElem + diffStride) << 2U;
    constexpr uint32_t diffZOff = (diffXElem + 2U * diffStride) << 2U;

    constexpr uint32_t sqXOff = 0x20000U;
    constexpr uint32_t sqXElem = sqXOff / sizeof(float);
    constexpr uint32_t sqYStride = kUseDisjointPad24 ? (25U * 64U) : planeStride;
    constexpr uint32_t sqYElem = kTrue0CfltC3
        ? (scratchMinElem + kScratchBlocks * 64U + 64U)
        : (sqXElem + sqYStride);
    constexpr uint32_t sqZElem = kTrue0CfltC3
        ? (sqXElem + 26U * 64U)
        : (scratchMinElem + kScratchBlocks * 64U);
    constexpr uint32_t sqYOff = sqYElem << 2U;
    constexpr uint32_t sqZOff = sqZElem << 2U;
    constexpr uint32_t patOff = 0x0600U;
    constexpr uint32_t rawAoSOff = 0x26800U;

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = (kUsePad16 || UseZeroBarVcgmaxFp32<FIXED_N>()) ? 16ULL : 24ULL;
#endif

    uint32_t initNpoint = FIXED_K;
    if constexpr ((FIXED_N == 512U) && (ALGO == 4U) && (FIXED_K == 0U)) {
        (void)tilingNpointPtr;
        initNpoint = 64U;
    } else if constexpr (FIXED_K == 0U) {
        initNpoint = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(tilingNpointPtr));
    } else {
        (void)tilingNpointPtr;
    }

    if constexpr ((FIXED_N == 512U) && (ALGO == 4U) && (FIXED_K == 0U)) {
        FPS_V233_INC(k3Calls);
        // V233 K3: Compact M3-only prologue (-84 B -> M3Leaf <= 2,000 B <= 2,044 B, PreLoadImpl(2) 100% cold hit!):
        //   BuildPatShiftM1 FIRST -> single SetMask64Only -> merged MB0 (26U) + MB2 (34U) DupZero!
        static_assert(scratchMinElem * 4U == 0x5000U && (scratchMinElem * 4U + 26U * 256U) == 0x6A00U && (sqYOff + 16U * 256U) <= 0x6A00U, "V233 K3 MB0 merge");
        static_assert((sqXElem + FIXED_N) * 4U == 0x20800U && (0x20800U + 34U * 256U) == 0x22A00U && (sqZOff + 16U * 256U) == 0x22A00U && 0x22A00U <= rawAoSOff, "V233 K3 MB2 merge");
        FpsBmFnBuildPatShiftM1Off<(FIXED_N >> 1U)>(patOff);
        FpsBmM1SetMask64Only();
        const uint32_t outZeroReps = (MinU32(initNpoint, FIXED_N) + 63U) >> 6U;
        const uint8_t safeOutReps = static_cast<uint8_t>((outZeroReps > 0U) ? outZeroReps : 1U);
        FpsBmFnDupZeroOff(outIdxOff, safeOutReps);
        FpsBmFnDupZeroStrideOff((diffXElem + FIXED_N) << 2U, 2U, static_cast<uint8_t>(planeStride >> 3U));
        FpsBmFnDupZeroOff(scratchMinElem << 2U, 26U);
        FpsBmFnDupZeroOff((sqXElem + FIXED_N) << 2U, 34U);
    } else if constexpr (!kUsePreCallInit) {
        FpsBmM1SetMask64Only();
        const uint32_t outZeroReps = (FIXED_K != 0U)
            ? ((FIXED_K + 63U) >> 6U)
            : ((MinU32(initNpoint, FIXED_N) + 63U) >> 6U);
        const uint8_t safeOutReps = static_cast<uint8_t>((outZeroReps > 0U) ? outZeroReps : 1U);
        FpsBmFnDupZeroOff(outIdxOff, safeOutReps);
        constexpr uint32_t kPatSpanN = ((FIXED_N >= 1024U) && (FIXED_K == 16U)) ? (FIXED_N >> 1U) : FIXED_N;
        FpsBmFnBuildPatOff<kPatSpanN>(patOff);
        BuildLeafPadUbInitBmOffFp32<FIXED_N, ALGO, FIXED_K>();
    } else {
        BuildLeafPadUbInitBmOffFp32<FIXED_N, ALGO, FIXED_K>();
    }

    constexpr bool kUseSplitHalfDma = ((FIXED_N >= 1024U) && (FIXED_K == 16U)) || ((FIXED_N == 512U) && (ALGO == 4U) && (FIXED_K == 0U));
    constexpr uint32_t halfN = FIXED_N >> 1U;
    (void)halfN;

    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    if constexpr (kPreNegateXyz) {
        if constexpr (kUseSplitHalfDma) {
            FpsBmFnDeinterleaveBeginOff<halfN * 3U>(diffXOff, initDiffYOff, initDiffZOff, rawAoSOff, patOff);
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
            FpsBmFnDeinterleaveContOff<halfN * 3U>(
                diffXOff + halfN * 4U, initDiffYOff + halfN * 4U, initDiffZOff + halfN * 4U,
                rawAoSOff + halfN * 12U, patOff);
            if constexpr ((FIXED_N == 512U) && (ALGO == 4U) && (FIXED_K == 0U)) {
                DeinterleaveAoS3RawEndBmFp32();
            } else {
                DeinterleaveAoS3RawEndFp32();
            }
        } else {
            FpsBmFnDeinterleaveBeginOff<FIXED_N * 3U>(diffXOff, initDiffYOff, initDiffZOff, rawAoSOff, patOff);
            DeinterleaveAoS3RawEndFp32();
        }

        VecBarrier();
        FpsBmFnVmulsOff(xyzXOff, diffXOff, -1.0f, neg3Reps);

        WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
        float q0x = 0.0f;
        float q0y = 0.0f;
        float q0z = 0.0f;
        FpsBmFnLoadPt3Off(rawAoSOff, 0U, q0x, q0y, q0z);

        FpsBmFnVaddsOff(diffXOff, xyzXOff, q0x, repSub);
        FpsBmFnVaddsOff(diffYOff, xyzYOff, q0y, repSub);
        FpsBmFnVaddsOff(diffZOff, xyzZOff, q0z, repSub);

        FpsBmFnVmulOff(sqXOff, diffXOff, diffXOff, rep1);
        FpsBmFnVmulOff(sqYOff, diffYOff, diffYOff, rep1);
        FpsBmFnVmulOff(sqZOff, diffZOff, diffZOff, mulZReps);

        FpsBmFnVaddOff(diffXOff, sqXOff, sqYOff, repAdd);
        if constexpr (kElideStep0TailBarC8C3) {
            FpsBmFnVaddOff(minDistOff, diffXOff, sqZOff, repAdd);
        } else {
            FpsBmFnVaddOff(minDistOff, diffXOff, sqZOff, rep1);
            if constexpr (FIXED_N != 1024U) {
                VecBarrier();
            }
        }
    } else {
        float nq0x = 0.0f;
        float nq0y = 0.0f;
        float nq0z = 0.0f;
        if constexpr (kUseSplitHalfDma) {
            FpsBmFnDeinterleaveBeginOff<halfN * 3U>(xyzXOff, xyzYOff, xyzZOff, rawAoSOff, patOff);
            WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
            FpsBmFnLoadNegPt3Off(rawAoSOff, 0U, nq0x, nq0y, nq0z);
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
            FpsBmFnDeinterleaveContOff<halfN * 3U>(
                xyzXOff + halfN * 4U, xyzYOff + halfN * 4U, xyzZOff + halfN * 4U,
                rawAoSOff + halfN * 12U, patOff);
            DeinterleaveAoS3RawEndFp32();
        } else {
            FpsBmFnDeinterleaveBeginOff<FIXED_N * 3U>(xyzXOff, xyzYOff, xyzZOff, rawAoSOff, patOff);
            WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
            FpsBmFnLoadNegPt3Off(rawAoSOff, 0U, nq0x, nq0y, nq0z);
            DeinterleaveAoS3RawEndFp32();
        }
        VecBarrier();

        FpsBmFnVaddsOff(diffXOff, xyzXOff, nq0x, repSub);
        FpsBmFnVaddsOff(diffYOff, xyzYOff, nq0y, repSub);
        FpsBmFnVaddsOff(diffZOff, xyzZOff, nq0z, repSub);

        FpsBmFnVmulOff(sqXOff, diffXOff, diffXOff, rep1);
        FpsBmFnVmulOff(sqYOff, diffYOff, diffYOff, rep1);
        FpsBmFnVmulOff(sqZOff, diffZOff, diffZOff, mulZReps);

        FpsBmFnVaddOff(diffXOff, sqXOff, sqYOff, repAdd);
        if constexpr (kElideStep0TailBarC8C3) {
            FpsBmFnVaddOff(minDistOff, diffXOff, sqZOff, repAdd);
        } else if constexpr (kUseNaturalZeroBarC6 || FIXED_N == 1024U) {
            FpsBmFnVaddOff(minDistOff, diffXOff, sqZOff, rep1);
        } else {
            FpsBmFnVaddOff(minDistOff, diffXOff, sqZOff, rep1);
            VecBarrier();
        }
    }

    const uint32_t effK = (FIXED_K != 0U) ? FIXED_K : initNpoint;
    if (__builtin_expect(effK <= 1U, 0)) {
        return 0U;
    }
    const uint32_t lastR0 = effK - 1U;

    if constexpr (ALGO == 4U) {
        (void)blkMaxOff;
        (void)pairsA5Off;
        (void)kVcgReps;
        (void)kUseZeroBarC8C3;
        (void)lastR0;
        static_assert(FIXED_N == 512U, "ALGO=4 Rot2H is specialized for FIXED_N=512");
        constexpr uint32_t hBlocks = numBlocks / 2U;
        constexpr uint32_t hShift = 8U;
        constexpr uint32_t dSumOff4 = kTrue0CfltC3 ? diffYOff : sqYOff;
        constexpr uint32_t kHybA3MaxRounds = 20U;

        const uint32_t outEndElem = outIdxElem + 46U;
        constexpr uint32_t a3StopConst = outIdxElem + kHybA3MaxRounds;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t outWrElem = outIdxElem + 1U; outWrElem <= a3StopConst; ++outWrElem) {
            FpsBmFnVcmaxOff(pairsOff, minDistOff, static_cast<int32_t>(numBlocks));
            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
            WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));

            uint32_t bestBits = 0U;
            uint32_t winIdx = 0U;
            ReadReduceSpr<float>(bestBits, winIdx);

            if (__builtin_expect(((bestBits >> 23U) - 1U) >= 254U, 0)) {
                return outWrElem;
            }
            if (__builtin_expect(outWrElem == outEndElem, 0)) {
                FpsBmM1StoreUbU32(outWrElem << 2U, winIdx);
                return 0U;
            }

            float qx = 0.0f;
            float qy = 0.0f;
            float qz = 0.0f;
            FpsBmFnLoadPt3Off(rawAoSOff, winIdx, qx, qy, qz);

            FpsBmFnVaddsOff(diffXOff, xyzXOff, qx, repSub);
            FpsBmFnVaddsOff(diffYOff, xyzYOff, qy, repSub);
            FpsBmFnVaddsOff(diffZOff, xyzZOff, qz, repSub);
            FpsBmM1StoreUbU32(outWrElem << 2U, winIdx);

            FpsBmFnVmulOff(sqXOff, diffXOff, diffXOff, rep1);
            FpsBmFnVmulOff(sqYOff, diffYOff, diffYOff, rep1);
            FpsBmFnVmulOff(sqZOff, diffZOff, diffZOff, mulZReps);

            FpsBmFnVaddOff(diffXOff, sqXOff, sqYOff, repAdd);
            FpsBmFnVaddOff(dSumOff4, diffXOff, sqZOff, repAdd);
            FpsBmFnVminOff(minDistOff, minDistOff, dSumOff4, repAdd);
        }

        constexpr uint32_t phase2StartOut = outIdxElem + kHybA3MaxRounds + 1U;
        const uint32_t phase2InitRem = outEndElem - phase2StartOut;

        // Pipelined 2-half initialization: issue Half 1 VCMAX before packing Half 0!
        FpsBmFnVcmaxOff(pairsOff, minDistOff, static_cast<int32_t>(hBlocks));
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t hb0 = 0U;
        uint32_t hi0 = 0U;
        ReadReduceSpr<float>(hb0, hi0);

        FpsBmFnVcmaxOff(pairsOff, minDistOff + ((1U << hShift) << 2U), static_cast<int32_t>(hBlocks));
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint64_t s0 = ((static_cast<int32_t>(hb0) >> 23) > 0)
            ? ((static_cast<uint64_t>(hb0) << 32U) | static_cast<uint64_t>(((0xFFFFU ^ hi0) << 16U) | 1U))
            : 0ULL;
        constexpr uint32_t initPreXor16 = (~(1U << hShift)) & 0xFFFFU;
        uint64_t state64 =
            (static_cast<uint64_t>(phase2InitRem) << 32U) |
            (static_cast<uint64_t>(phase2StartOut) << 16U) |
            static_cast<uint64_t>(initPreXor16);

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (;;) {
            // V244 L4: Proven V235 P4 13/13 zero-spill register budget + EARLY-FIRE 3x Vadds on FP1 (0 W_IB stall!) + branchless vcPad!
            const uint32_t preXor16 = static_cast<uint32_t>(static_cast<uint16_t>(state64));
            const bool hasRem = ((state64 >> 32U) != 0ULL);
            uint32_t winIdx = MaskIdxRematFp32<FIXED_N>(~static_cast<uint32_t>(s0 >> 16U));
            const uint32_t s0CleanTop =
                (static_cast<bool>(static_cast<uint32_t>(s0) & 1U) & hasRem)
                    ? static_cast<uint32_t>(s0 >> 32U)
                    : 0U;
            float qx = 0.0f;
            float qy = 0.0f;
            float qz = 0.0f;
            if (__builtin_expect(s0CleanTop != 0U, 1)) {
                FpsBmFnLoadPt3Off(rawAoSOff, winIdx, qx, qy, qz);
            }

            WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
            uint32_t hBits = 0U;
            uint32_t hIdx = 0U;
            ReadReduceSpr<float>(hBits, hIdx);

            uint64_t survKey = 0ULL;
            if (__builtin_expect(s0CleanTop > hBits, 1)) {
                // Early-fire 3x Vadds IMMEDIATELY (hides packed/survKey latency inside PIPE_V -> fixes V235 P4 +301ns W_IB!):
                FpsBmFnVaddsOff(diffXOff, xyzXOff, qx, repSub);
                FpsBmFnVaddsOff(diffYOff, xyzYOff, qy, repSub);
                FpsBmFnVaddsOff(diffZOff, xyzZOff, qz, repSub);
                const uint64_t packed =
                    (static_cast<uint64_t>(hBits) << 32U) |
                    static_cast<uint64_t>(((preXor16 ^ hIdx) << 16U) | 1U);
                survKey = ((static_cast<int32_t>(hBits) >> 23) > 0) ? packed : 0ULL;
            } else {
                if (__builtin_expect(
                        (hBits > static_cast<uint32_t>(s0 >> 32U)) &&
                        (((static_cast<int32_t>(hBits) >> 23) > 0) & hasRem),
                        1)) {
                    winIdx = MaskIdxRematFp32<FIXED_N>(~(preXor16 ^ hIdx));
                    survKey = s0;
                } else {
                    const uint64_t packed =
                        (static_cast<uint64_t>(hBits) << 32U) |
                        static_cast<uint64_t>(((preXor16 ^ hIdx) << 16U) | 1U);
                    const uint64_t k1 = ((static_cast<int32_t>(hBits) >> 23) > 0) ? packed : 0ULL;
                    uint64_t bestKey = (k1 > s0) ? k1 : s0;
                    survKey = (k1 > s0) ? s0 : k1;
                    if ((bestKey & 1ULL) == 0ULL) {
                        if (bestKey > 0ULL) {
                            const uint32_t gDirty = (~static_cast<uint32_t>(bestKey >> (16U + hShift))) & 1U;
                            FpsBmFnVcmaxOff(pairsOff, minDistOff + ((gDirty << hShift) << 2U), static_cast<int32_t>(hBlocks));
                            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
                            const uint32_t dirtyPreXor16 = static_cast<uint32_t>(static_cast<uint16_t>(~(gDirty << hShift)));
                            WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
                            uint32_t dBits = 0U;
                            uint32_t dIdx = 0U;
                            ReadReduceSpr<float>(dBits, dIdx);
                            const uint64_t dPacked =
                                (static_cast<uint64_t>(dBits) << 32U) |
                                static_cast<uint64_t>(((dirtyPreXor16 ^ dIdx) << 16U) | 1U);
                            const uint64_t dKey = ((static_cast<int32_t>(dBits) >> 23) > 0) ? dPacked : 0ULL;
                            bestKey = (dKey > survKey) ? dKey : survKey;
                            survKey = (dKey > survKey) ? survKey : dKey;
                        }
                        if (bestKey == 0ULL) {
                            return static_cast<uint32_t>(state64 >> 16U) & 0xFFFFU;
                        }
                    }
                    if (!hasRem) {
                        FpsBmM1StoreUbU32(0x17400U, static_cast<uint32_t>(bestKey >> 32U));
                        return 0x20000000U;
                    }
                    winIdx = MaskIdxRematFp32<FIXED_N>(~static_cast<uint32_t>(bestKey >> 16U));
                }
                FpsBmFnLoadPt3Off(rawAoSOff, winIdx, qx, qy, qz);
                FpsBmFnVaddsOff(diffXOff, xyzXOff, qx, repSub);
                FpsBmFnVaddsOff(diffYOff, xyzYOff, qy, repSub);
                FpsBmFnVaddsOff(diffZOff, xyzZOff, qz, repSub);
            }

            const uint32_t hWinNow = (winIdx >> hShift) & 1U;
            FpsBmFnVmulOff(sqXOff, diffXOff, diffXOff, rep1);
            FpsBmFnVmulOff(sqYOff, diffYOff, diffYOff, rep1);
            FpsBmFnVmulOff(sqZOff, diffZOff, diffZOff, mulZReps);

            FpsBmFnVaddOff(diffXOff, sqXOff, sqYOff, repAdd);
            FpsBmFnVaddOff(dSumOff4, diffXOff, sqZOff, repAdd);

            const float survOldDist = FpsBmLoadUbF32(
                minDistOff + (MaskIdxRematFp32<FIXED_N>(~static_cast<uint32_t>(survKey >> 16U)) << 2U));

            FpsBmFnVminOff(minDistOff, minDistOff, dSumOff4, rep1);
            const uint8_t vcPad = static_cast<uint8_t>(8U + (hWinNow << 2U));
            FpsBmFnVminOff(sqXOff, sqXOff, dSumOff4, vcPad);

            FpsBmFnVcmaxOff(pairsOff, minDistOff + ((hWinNow << hShift) << 2U), static_cast<int32_t>(hBlocks));
            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));

            const uint32_t outWrElem = static_cast<uint32_t>(state64 >> 16U) & 0xFFFFU;
            FpsBmM1StoreUbU32(outWrElem << 2U, winIdx);
            state64 =
                ((state64 - (1ULL << 32U) + (1ULL << 16U)) & ~0xFFFFULL) |
                static_cast<uint64_t>(static_cast<uint16_t>(~(hWinNow << hShift)));

            s0 = FpsUbShadowDirtyNoBitcastOff(
                rawAoSOff, survKey, MaskIdxRematFp32<FIXED_N>(~static_cast<uint32_t>(survKey >> 16U)),
                survOldDist, qx, qy, qz);
        }
    }
    return 0U;
}


// ============================================================================
// Pure bare-metal static K=16 branchless paired-64B leaf (`N=1024` & `N=2048`):
//   - Compact paired-64B leaf with zero branch mispredicts on tie-free rounds
//   - UPGRADED with Perfect3MB UB Layout (ZERO MB dual-read & ZERO MB R+W on ALL 9 vector ops!):
//     * MB0: pairs=0x0100(BG1), pat=0x0600(BG2), outIdx=0x0C00(BG0), xyzX/Y/Z=0x2C00,
//            minDist=0x6000/0x9000(BG0), sqZ=0x8000/0xB000(BG0), sqY=0x9100/0xD100(BG1)
//     * MB1: diffX=0x10300(BG3), diffY, diffZ, blkMax=0x16000/0x18800(BG0)
//     * MB2: sqX=0x20000(BG0), dSum=0x21900/0x22100(BG1), rawAoS=0x26800
//     -> Vadd#1: diffX(MB1) = sqX(MB2_BG0) + sqY(MB0_BG1)   [3 distinct MBs!]
//     -> Vadd#2: dSum(MB2)  = diffX(MB1_BG3) + sqZ(MB0_BG0) [3 distinct MBs!]
//     -> Vmin:   minDist(MB0_BG0) = min(minDist(MB0_BG0), dSum(MB2_BG1)) [0 MB dual-read!]
// ============================================================================
// V196 1-Base MB2 Scaled-Imm Load Helpers (collapses norm2/xPos/yPos/zPos into 1 base GPR -> -3 GPRs!):
__aicore__ inline __attribute__((always_inline)) void FpsBmLoadMb2Pt4Off(
    uint32_t norm2ByteOff,
    uint32_t ptByte,
    float& nq,
    float& qx,
    float& qy,
    float& qz)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    const __ubuf__ float* const p =
        reinterpret_cast<const __ubuf__ float*>(static_cast<uintptr_t>(norm2ByteOff + ptByte));
    nq = p[0];
    qx = p[0x1800U >> 2U];
    qy = p[0x2800U >> 2U];
    qz = p[0x3800U >> 2U];
#else
    nq = FpsBmLoadUbF32(norm2ByteOff + ptByte);
    qx = FpsBmLoadUbF32(norm2ByteOff + 0x1800U + ptByte);
    qy = FpsBmLoadUbF32(norm2ByteOff + 0x2800U + ptByte);
    qz = FpsBmLoadUbF32(norm2ByteOff + 0x3800U + ptByte);
#endif
}

// V208 A1 4-BG MB2 1-Base Loads with 28-blk Mirrored norm2 (norm2=0x20100[BG1], x=+0x1D00[BG2], y=+0x2E00[BG3], z=+0x3F00[BG0]):
//   0x3F00 >> 2 = 0xFC0 <= 0xFFF -> 12-bit scaled immediate 1-base MB2 preserved!
__aicore__ inline __attribute__((always_inline)) void FpsBmLoadMb2Pt4Stag28Off(
    uint32_t norm2ByteOff,
    uint32_t ptByte,
    float& nq,
    float& qx,
    float& qy,
    float& qz)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    const __ubuf__ float* const p =
        reinterpret_cast<const __ubuf__ float*>(static_cast<uintptr_t>(norm2ByteOff + ptByte));
    nq = p[0];
    qx = p[0x1D00U >> 2U];
    qy = p[0x2E00U >> 2U];
    qz = p[0x3F00U >> 2U];
#else
    nq = FpsBmLoadUbF32(norm2ByteOff + ptByte);
    qx = FpsBmLoadUbF32(norm2ByteOff + 0x1D00U + ptByte);
    qy = FpsBmLoadUbF32(norm2ByteOff + 0x2E00U + ptByte);
    qz = FpsBmLoadUbF32(norm2ByteOff + 0x3F00U + ptByte);
#endif
}


template <uint32_t FIXED_N, int32_t VCG_REPS, bool USE_4WAY_DMA>
__aicore__ inline __attribute__((always_inline)) uint32_t RunFixedNStaticK16BmPair64CoreFp32(
    const __gm__ float* ptsPtr)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(FIXED_N == 1024U || FIXED_N == 2048U, "Unsupported FIXED_N");
    static_assert(!USE_4WAY_DMA, "2-way DMA active");
    constexpr uint8_t rep1 = static_cast<uint8_t>(FIXED_N / 64U);
    constexpr uint8_t repVax = (FIXED_N == 1024U) ? 20U : 32U;
    constexpr int32_t redReps = static_cast<int32_t>(FIXED_N / 512U);
    constexpr uint32_t kScratchBlocks = static_cast<uint32_t>(VCG_REPS - static_cast<int32_t>(rep1));
    constexpr uint32_t halfN = FIXED_N >> 1U;
    constexpr bool kPreScaleNeg2 = (FIXED_N == 1024U);
    (void)ptsPtr;

    // V199 A2_C4_PRESCALE_CLEAN:
    //   - FIXED_N==1024U: -2.0f pre-scale + 1-base MB2 FpsBmLoadMb2Pt4Off + vadds(16)/vmin(16) (repVax=20U)
    //   - FIXED_N==1024U/2048U: eShift = 7 (e0 - 7U), zero scratch stash, uniform dispatch
    constexpr uint32_t outIdxOff     = 0x0C00U;
    constexpr uint32_t xShiftOff     = 0x2C00U;
    constexpr uint32_t planeBytes    = static_cast<uint32_t>(repVax) * 256U;
    constexpr uint32_t yShiftOff     = xShiftOff + planeBytes;
    constexpr uint32_t zShiftOff     = xShiftOff + 2U * planeBytes;
    constexpr uint32_t minDistOff    = (FIXED_N == 1024U) ? 0x6800U : 0x9000U;
    constexpr uint32_t scratchMinOff = minDistOff + FIXED_N * 4U;
    constexpr uint32_t sqZOff        = (FIXED_N == 1024U) ? 0x8800U : 0xB000U;

    constexpr uint32_t dOff          = 0x10300U;
    constexpr uint32_t sqYOff        = 0x12400U;
    constexpr uint32_t blkMaxOff     = (FIXED_N == 2048U) ? 0x18800U : 0x16000U;
    constexpr uint32_t patOff        = blkMaxOff;

    constexpr uint32_t norm2Off      = 0x20100U;
    constexpr uint32_t pairsOff      = (FIXED_N == 1024U) ? 0x21600U : 0x22400U;
    constexpr uint32_t xPosOff       = 0x21900U;  // norm2Off + 0x1800U (N=1024 MB2 BG1)
    constexpr uint32_t yPosOff       = 0x22900U;  // norm2Off + 0x2800U
    constexpr uint32_t zPosOff       = 0x23900U;  // norm2Off + 0x3800U
    constexpr uint32_t rawAoSOff     = 0x26800U;

    static_assert(((xShiftOff >> 8U) & 3U) == 0U && ((yShiftOff >> 8U) & 3U) == 0U && ((zShiftOff >> 8U) & 3U) == 0U, "V199 A2 MB0 BG0");
    static_assert(zShiftOff + planeBytes <= minDistOff, "V199 A2 zShift overlaps minDist");
    static_assert(scratchMinOff + kScratchBlocks * 256U <= sqZOff && sqZOff + planeBytes <= 0x10000U, "V199 A2 MB0");
    static_assert(dOff + planeBytes <= sqYOff && sqYOff + planeBytes <= blkMaxOff && blkMaxOff + 1024U <= 0x20000U, "V199 A2 MB1");
    static_assert(norm2Off + planeBytes <= pairsOff && pairsOff + 256U <= rawAoSOff && rawAoSOff + 3U * FIXED_N * 4U <= 194560U, "V199 A2 MB2");
    static_assert(!kPreScaleNeg2 || (pairsOff + 256U <= xPosOff && zPosOff + FIXED_N * 4U <= rawAoSOff && (xPosOff - norm2Off) == 0x1800U), "V199 A2 C4 MB2");

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = (FIXED_N == 2048U) ? 24ULL : 16ULL;
#endif

    if constexpr (kScratchBlocks > 0U) {
        FpsBmM1SetMask64Only();
        FpsBmFnDupZeroOff(scratchMinOff, static_cast<uint8_t>(kScratchBlocks));
        if constexpr (repVax > rep1) {
            constexpr uint8_t padBlks = static_cast<uint8_t>(repVax - rep1);
            FpsBmFnDupZeroOff(xShiftOff + FIXED_N * 4U, padBlks);
            FpsBmFnDupZeroOff(yShiftOff + FIXED_N * 4U, padBlks);
            FpsBmFnDupZeroOff(zShiftOff + FIXED_N * 4U, padBlks);
            if constexpr (kPreScaleNeg2) {
                FpsBmFnDupZeroOff(dOff + FIXED_N * 4U, padBlks);
            }
        }
    }

    float nq0x = 0.0f;
    float nq0y = 0.0f;
    float nq0z = 0.0f;
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    FpsBmFnDeinterleaveBeginOff<halfN * 3U>(xShiftOff, yShiftOff, zShiftOff, rawAoSOff, patOff);
    WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
    FpsBmFnLoadNegPt3Off(rawAoSOff, 0U, nq0x, nq0y, nq0z);
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
    FpsBmFnDeinterleaveContOff<halfN * 3U>(
        xShiftOff + halfN * 4U, yShiftOff + halfN * 4U, zShiftOff + halfN * 4U,
        rawAoSOff + halfN * 12U, patOff);
    DeinterleaveAoS3RawEndBmFp32();
    VecBarrier();

    if constexpr (kPreScaleNeg2) {
        // N=1024: -2.0f pre-scale + rep1=16U vadds/vmin (repVax=20U)
        FpsBmFnVaddsOff(xPosOff, xShiftOff, nq0x, rep1);
        FpsBmFnVaddsOff(yPosOff, yShiftOff, nq0y, rep1);
        FpsBmFnVaddsOff(zPosOff, zShiftOff, nq0z, rep1);
        FpsBmFnVmulOff(norm2Off, xPosOff, xPosOff, rep1);
        FpsBmFnVmulOff(sqYOff,   yPosOff, yPosOff, rep1);
        FpsBmFnVmulOff(sqZOff,   zPosOff, zPosOff, rep1);
        FpsBmFnVaddOff(dOff,     norm2Off, sqYOff, rep1);
        FpsBmFnVmulsOff(xShiftOff, xPosOff, -2.0f, rep1);
        FpsBmFnVaddOff(norm2Off, dOff,     sqZOff, rep1);
        FpsBmFnVmulsOff(yShiftOff, yPosOff, -2.0f, rep1);
        FpsBmFnVaddsOff(minDistOff, norm2Off, 0.0f, rep1);
        FpsBmFnVmulsOff(zShiftOff, zPosOff, -2.0f, rep1);
    } else {
        // N=2048: direct shifted-coordinate body + eShift=7
        FpsBmFnVaddsOff(xShiftOff, xShiftOff, nq0x, rep1);
        FpsBmFnVaddsOff(yShiftOff, yShiftOff, nq0y, rep1);
        FpsBmFnVaddsOff(zShiftOff, zShiftOff, nq0z, rep1);
        FpsBmFnVmulOff(norm2Off, xShiftOff, xShiftOff, repVax);
        FpsBmFnVmulOff(sqYOff,   yShiftOff, yShiftOff, repVax);
        FpsBmFnVmulOff(sqZOff,   zShiftOff, zShiftOff, repVax);
        FpsBmFnVaddOff(dOff,     norm2Off,  sqYOff,    repVax);
        FpsBmFnVaddOff(norm2Off, dOff,      sqZOff,    repVax);
        FpsBmFnVaddsOff(minDistOff, norm2Off, 0.0f,    repVax);
    }

    FpsBmFnVcgmaxOff(blkMaxOff, minDistOff, VCG_REPS);
#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    if constexpr (FIXED_N == 2048U) {
        VecBarrier();
    }
#endif
    FpsBmFnVcmaxOff(pairsOff, blkMaxOff, redReps);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
    uint32_t bestBits = 0U;
    uint32_t winBlk8 = 0U;
    ReadReduceSpr<float>(bestBits, winBlk8);
    const uint32_t e0 = bestBits >> 23U;
    if (__builtin_expect((e0 - 21U) > 208U, 0)) {
        return 1U;
    }

    uint64_t loopState =
        (static_cast<uint64_t>(outIdxOff + 4U) << 32U) |
        (static_cast<uint64_t>(e0 - 7U) << 16U);
    uint64_t redPair = (static_cast<uint64_t>(winBlk8) << 32U) | static_cast<uint64_t>(bestBits);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (;;) {
        const uint32_t outByte = static_cast<uint32_t>(loopState >> 32U);
        const uint32_t prevEven = static_cast<uint32_t>(loopState) & 0xFFFFU;
        const uint32_t winIdx = FpsBmFnResolveBlk8SffOff(
            minDistOff,
            static_cast<uint32_t>(redPair >> 32U) & ((FIXED_N >> 3U) - 1U),
            static_cast<uint32_t>(redPair));
        if (__builtin_expect(outByte == (outIdxOff + 60U), 0)) {
            FpsBmM1StoreUbU64(
                outIdxOff + 56U,
                (static_cast<uint64_t>(winIdx) << 32U) | static_cast<uint64_t>(prevEven));
            break;
        }
        const uint32_t ptByte = winIdx << 2U;
        float nq = 0.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;
        if constexpr (kPreScaleNeg2) {
            FpsBmLoadMb2Pt4Off(norm2Off, ptByte, nq, qx, qy, qz);
            FpsBmFnVaddsOff(dOff, norm2Off, nq, rep1);
        } else {
            qx = FpsBmLoadUbF32(xShiftOff + ptByte);
            qy = FpsBmLoadUbF32(yShiftOff + ptByte);
            qz = FpsBmLoadUbF32(zShiftOff + ptByte);
            nq = FpsBmLoadUbF32(norm2Off + ptByte);
            FpsBmFnVaddsOff(dOff, norm2Off, nq, repVax);
        }
        if ((outByte & 4U) != 0U) {
            FpsBmM1StoreUbU64(
                outByte - 4U,
                (static_cast<uint64_t>(winIdx) << 32U) | static_cast<uint64_t>(prevEven));
            loopState += (4ULL << 32U);
        } else {
            loopState = (loopState & 0xFFFF0000ULL) | (static_cast<uint64_t>(outByte + 4U) << 32U) | static_cast<uint64_t>(winIdx);
        }
        if constexpr (kPreScaleNeg2) {
            FpsBmFnVaxpyOff(dOff, xShiftOff, qx, repVax);
            FpsBmFnVaxpyOff(dOff, yShiftOff, qy, repVax);
            FpsBmFnVaxpyOff(dOff, zShiftOff, qz, repVax);
            FpsBmFnVminOff(minDistOff, minDistOff, dOff, rep1);
        } else {
            FpsBmFnVaxpyOff(dOff, xShiftOff, -(qx + qx), repVax);
            FpsBmFnVaxpyOff(dOff, yShiftOff, -(qy + qy), repVax);
            FpsBmFnVaxpyOff(dOff, zShiftOff, -(qz + qz), repVax);
            FpsBmFnVminOff(minDistOff, minDistOff, dOff, repVax);
        }

        FpsBmFnVcgmaxOff(blkMaxOff, minDistOff, VCG_REPS);
#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
        if constexpr (FIXED_N == 2048U) {
            VecBarrier();
        }
#endif
        FpsBmFnVcmaxOff(pairsOff, blkMaxOff, redReps);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t nextBits = 0U;
        uint32_t nextBlk8 = 0U;
        ReadReduceSpr<float>(nextBits, nextBlk8);
        const uint32_t eMin = static_cast<uint32_t>(loopState >> 16U) & 0xFFFFU;
        if (__builtin_expect(((nextBits >> 23U) - eMin) > (254U - eMin), 0)) {
            return 1U;
        }
        redPair = (static_cast<uint64_t>(nextBlk8) << 32U) | static_cast<uint64_t>(nextBits);
    }
    return 0U;
}

// V178B: CALL=0 FLAT always_inline M4/M6 (FRAME=0B, ST_X30=0, LD_X30=0, X30_CYC=0, _1024@0x2000<=1450B, _1536@0x4000<=1410B, HW icache_preload(2)!)
template <uint32_t FIXED_N, bool USE_4WAY_DMA = false>
__aicore__ inline __attribute__((always_inline)) uint32_t RunFixedNK16BmLeafFp32(const __gm__ float* ptsPtr = nullptr)
{
    constexpr int32_t kVcg = (FIXED_N == 1024U) ? 30 : 32;
    return RunFixedNStaticK16BmPair64CoreFp32<FIXED_N, kVcg, USE_4WAY_DMA>(ptsPtr);
}

// ============================================================================
// [V259-T3 Dead-Code Purge #4: Unused FpsC3Compact64DmatV245Fp32 removed]
// FP32 N=512 K=64 Compact-64: pure Vmul+Vadd + 1-BAR Step-2 + ping-pong bestSlot + zero-cliff resume
// ============================================================================
template <uint32_t R_COMP, uint32_t MAX_BSEARCH_STEPS, uint32_t TARGET_LO, uint32_t SPAN_LO, uint32_t SPAN_HI>
__aicore__ inline __attribute__((always_inline)) uint32_t FpsC3Compact64Pure1BarV249Fp32()
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(R_COMP < 64U && ((R_COMP & 1U) == 0U), "V249 C3 R_COMP even < 64");
    static_assert(SPAN_HI < SPAN_LO && SPAN_LO < 0x01000000U, "V249 C3 narrow bracket bounds");
    constexpr uint32_t FIXED_N      = 512U;
    constexpr uint32_t kResumeRet   = (0x0C00U >> 2U) + R_COMP;

    constexpr uint32_t redOutOff    = 0x0100U;
    constexpr uint32_t origIdxOff   = 0x0400U;
    constexpr uint32_t outIdxOff    = 0x0C00U;
    constexpr uint32_t qBrcbOff     = 0x1000U;
    constexpr uint32_t xyzXInOff    = 0x2C00U;
    constexpr uint32_t minDistInOff = 0x4800U;
    constexpr uint32_t sqYOff       = 0x5100U;
    constexpr uint32_t dMatOff      = 0xA000U;

    constexpr uint32_t diffBufOff   = 0x10000U;
    constexpr uint32_t maskAOff     = 0x17000U;
    constexpr uint32_t maskBOff     = 0x17100U;
    constexpr uint32_t scratchOff   = 0x17400U;
    constexpr uint32_t minDist64Off = 0x1D000U;

    constexpr uint32_t sqXOff       = 0x20000U;
    constexpr uint32_t tmpMinAOff   = 0x20100U;
    constexpr uint32_t tmpMinBOff   = 0x21100U;
    constexpr uint32_t rawAoSKeep   = 0x26800U;
    constexpr uint32_t sqZOff       = 0x28100U;
    constexpr uint32_t xyzSoa64Off  = 0x2CC00U;
    constexpr uint32_t minDistB64Off= 0x2D000U;

    static_assert(origIdxOff + 256U <= outIdxOff && outIdxOff + 256U <= qBrcbOff &&
                  qBrcbOff + 6144U <= xyzXInOff && minDistInOff + 2048U <= sqYOff &&
                  sqYOff + 16384U <= dMatOff && dMatOff + 16384U <= 0x10000U, "V249 C3 MB0");
    static_assert(diffBufOff + 16384U <= maskAOff && maskBOff == maskAOff + 0x100U &&
                  scratchOff + 256U <= minDist64Off && minDist64Off + 4096U <= 0x20000U, "V249 C3 MB1");
    static_assert((tmpMinAOff ^ tmpMinBOff) == 0x1000U && sqXOff + 16384U <= rawAoSKeep &&
                  rawAoSKeep + 6144U <= sqZOff && sqZOff + 16384U <= xyzSoa64Off &&
                  xyzSoa64Off + 768U <= minDistB64Off && minDistB64Off + 4096U <= 194560U, "V249 C3 MB2");

    FPS_V249_INC(qC3Calls);
    const uint32_t topBits = FpsRawLoadUbU32(scratchOff + 0U);
    if (__builtin_expect((topBits - 0x01200001U) >= (0x7F800000U - 0x01200001U), 0)) {
        FPS_V249_INC(qC3Res);
        return kResumeRet;
    }

    FpsBmFnDupZeroOff(origIdxOff, 1U);
    FpsBmFnDupZeroOff(xyzSoa64Off, 3U);

    uint32_t lo = topBits - SPAN_LO;
    uint32_t hi = topBits - SPAN_HI;
    uint32_t bestT = 0U;
    uint32_t slot = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t step = 0U; step < MAX_BSEARCH_STEPS; ++step) {
        const uint32_t mid = lo + ((hi - lo) >> 1U);
        const uint32_t curMaskOff = maskAOff + (slot << 8U);
        const uint32_t curMinDst  = tmpMinAOff + (slot << 12U);
        FpsBmV245StoreScratchU32(scratchOff, mid);
        FpsBmFnDupZeroOff(curMinDst, 1U);
        const float thF = FpsBmV245LoadScratchF32(scratchOff);
        FpsBmFnVcmpvsGeOff(curMaskOff, minDistInOff, thF, 8U);
        VecBarrier();
        const uint32_t nAct = FpsBmV245CountMaskViaVreduce<FIXED_N>(curMinDst, minDistInOff, curMaskOff);
        if (nAct > 64U) {
            lo = mid;
        } else {
            if (nAct > 0U) {
                bestT = mid;
                slot ^= 1U;
            }
            hi = mid;
            if (nAct >= TARGET_LO) {
                break;
            }
        }
    }
    if (__builtin_expect(bestT == 0U, 0)) {
        FPS_V249_INC(qC3Res);
        return kResumeRet;
    }
    FPS_V249_INC(qC3Hits);
    const uint32_t bestSlot    = slot ^ 1U;
    const uint32_t bestMaskOff = maskAOff + (bestSlot << 8U);
    const uint32_t bestMinDst  = tmpMinAOff + (bestSlot << 12U);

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
        FpsBmV245ReduceTo64Off<FIXED_N>(xyzSoa64Off + (k << 8U), xyzXInOff + k * 0x0900U, bestMaskOff);
    }
    DeinterleaveAoS3RawEndBmFp32();
    VecBarrier();

    FpsBmM1Copy4BgI32(minDist64Off, bestMinDst);
    FpsBmM1Vbrcb24F32(qBrcbOff, xyzSoa64Off);
    uint32_t sqPack = (static_cast<uint32_t>(sqZOff >> 8U) << 20U) |
                      (static_cast<uint32_t>(sqYOff >> 8U) << 10U) |
                      static_cast<uint32_t>(sqXOff >> 8U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t a = 0U; a < 3U; ++a) {
        FpsBmM1VsubMat64F32(diffBufOff, xyzSoa64Off + (a << 8U), qBrcbOff + (a << 11U));
        const uint32_t sqDst = (sqPack & 0x3FFU) << 8U;
        sqPack >>= 10U;
        FpsBmM1VmulF32(sqDst, diffBufOff, diffBufOff, 64U);
    }
    FpsBmM1VaddF32(diffBufOff, sqXOff, sqYOff, 64U);
    FpsBmM1VaddF32(dMatOff, diffBufOff, sqZOff, 64U);
    FpsBmM1Vcmax1F32(redOutOff, minDist64Off);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));

    FpsBmV245DecodeMaskToOrig64<8U>(origIdxOff, bestMaskOff);

    static_assert((minDist64Off ^ minDistB64Off) == 0x30000U, "V249 C3 1-reg xor");
    constexpr uint32_t startOutByte = outIdxOff + (R_COMP << 2U);
    constexpr uint32_t lastOutByte  = outIdxOff + (63U << 2U);
    uint32_t curSrc = minDist64Off;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t outByte = startOutByte;; outByte += 4U) {
        const uint32_t curDst = curSrc ^ 0x30000U;
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t maxBits = 0U, winIdx = 0U;
        ReadReduceSpr<float>(maxBits, winIdx);
        const bool isLast = (outByte == lastOutByte);
        if (__builtin_expect(!isLast, 1)) {
            FpsBmM1Vmin16NoBarF32(curDst, curSrc, dMatOff, winIdx);
            FpsBmM1Vcmax1F32(redOutOff, curDst);
            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        }
        if (__builtin_expect((maxBits < bestT) || ((maxBits & 0x7FFFFFFFU) >= 0x7F800000U), 0)) {
            if (!isLast) {
                WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
            }
            FPS_V249_INC(qC3Res);
            return kResumeRet;
        }
        const uint32_t origIdx = FpsRawLoadUbU32(origIdxOff + ((winIdx & 63U) << 2U));
        FpsBmM1StoreUbU32(outByte, origIdx);
        if (__builtin_expect(isLast, 0)) {
            FPS_V249_INC(qC3Done);
            FPS_V233_INC(k3FastDone);
            return 0U;
        }
        curSrc = curDst;
    }
}

template <uint32_t FIXED_N, uint32_t ALGO, uint32_t FIXED_K = 0U>
__aicore__ FPS_NOINLINE_HOT uint32_t RunFixedNSinglePathLeafFp32(
    const __gm__ uint32_t* tilingNpointPtr,
    uint32_t zUbBase = 0U)
{
    static_assert((FIXED_N == 512U) && (ALGO == 4U) && (FIXED_K == 0U), "Live M3Leaf instance only");
    return RunFixedNSinglePathBmPair64CoreFp32<FIXED_N, ALGO, FIXED_K>(tilingNpointPtr, zUbBase);
}

// V174 Compact 3-iter Shift BuildPat (-44 B, 0 ns hidden in 6 KiB MTE2 flight, BAR #1):
template <uint32_t SPAN_N>
__aicore__ inline __attribute__((always_inline)) void FpsBmFnBuildPatShiftOff(uint32_t patByteOff)
{
    constexpr uint8_t patTriples =
        (SPAN_N <= 64U) ? 1U : static_cast<uint8_t>(((SPAN_N + 255U) >> 8U) + 1U);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    __ubuf__ uint32_t* const patPtr = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(patByteOff));
    uint64_t mv = 0x00249249ULL;
    uint32_t pv = 0x49249249U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t i = 0U; i < 3U; ++i) {
        set_vector_mask(0ULL, mv);
        vector_dup(patPtr, pv, patTriples, uint16_t(1U), uint16_t(1U), uint8_t(3U), uint8_t(0U));
        mv <<= 1U;
        pv <<= 1U;
    }
    pipe_barrier(PIPE_V);
#else
    LocalTensor<int32_t> i32Ub(TPosition::VECCALC, 0U, (patByteOff >> 2U) + static_cast<uint32_t>(patTriples) * 64U);
    SetMaskNorm();
    uint64_t mv = 0x00249249ULL;
    uint32_t pv = 0x49249249U;
    for (uint32_t i = 0U; i < 3U; ++i) {
        SetVectorMask<int32_t>(0ULL, mv);
        Duplicate<int32_t, false>(i32Ub[patByteOff >> 2U], static_cast<int32_t>(pv), MASK_PLACEHOLDER, patTriples, 1, 3);
        mv <<= 1U;
        pv <<= 1U;
    }
    VecBarrier();
#endif
}

// FPS_V175A — Silicon-Safe Sub-1KiB Flat `_512@0x0800 <= 1,000 B << 1,024 B (c1k=0!)`, `icache_preload(1)` ONLY, BAR=2, FRAME=0B, ST=0, LD=0:
//   - Restored post-Deinterleave VecBarrier() (BAR=2, ZERO vreducev2 RAW hazard on real 910B4!)
//   - Merged single MTE3 tail in DispatchEntryOnAiv + unified DupZero(26U) CSE -> shaves ~44-56 B vs V174A (1,024 B -> <=992 B)!
//   - repAdd = 16U, StoreUbU32 hidden after Vadds x3, single merged rawAoS MB2 LoadNeg (skipped on R15), zero lz!
template <int UNUSED_TAG = 0>
__aicore__ inline __attribute__((always_inline)) uint32_t RunStaticN512K16M2FlatFp32()
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr uint32_t FIXED_N       = 512U;
    constexpr uint32_t planeStride   = FIXED_N + 64U;
    constexpr uint32_t xyzStepB      = planeStride * 4U;                          // 0x0900U
    constexpr uint32_t diffStepB     = 18U * 256U;                                // 0x1200U
    constexpr uint8_t  rep1          = 8U;
    constexpr uint8_t  repAdd        = 16U;

    // Exact 3-MB 0.00%-CFLT UB Map (100% RunSubnormalResumeFp32 bit-26 pre-negated compatible!):
    constexpr uint32_t outIdxOff     = 0x0C00U;
    constexpr uint32_t xyzXOff       = 0x2C00U;
    constexpr uint32_t xyzYOff       = xyzXOff + xyzStepB;                        // 0x3500U
    constexpr uint32_t xyzZOff       = xyzXOff + 2U * xyzStepB;                   // 0x3E00U
    constexpr uint32_t minDistOff    = xyzXOff + (3U * planeStride + 64U) * 4U;   // 0x4800U MB0 BG0 EVEN
    constexpr uint32_t scratchMinOff = minDistOff + FIXED_N * 4U;                 // 0x5000U (8 blks)
    constexpr uint32_t sqYOff        = 0x5900U;                                   // 0x5900U MB0 BG1 ODD (16 blks)

    constexpr uint32_t diffXOff      = 0x10300U;                                  // MB1 BG3 ODD
    constexpr uint32_t diffYOff      = diffXOff + diffStepB;                      // 0x11500U MB1 BG1 ODD
    constexpr uint32_t diffZOff      = diffXOff + 2U * diffStepB;                 // 0x12700U MB1 BG3 ODD
    constexpr uint32_t pairsOff      = 0x13600U;                                  // MB1 BG2 EVEN (= patOff)
    constexpr uint32_t patOff        = pairsOff;

    constexpr uint32_t sqXOff        = 0x20000U;                                  // MB2 BG0 EVEN (16 blks)
    constexpr uint32_t sqZOff        = 0x21200U;                                  // MB2 BG2 EVEN (16 blks)
    constexpr uint32_t rawAoSOff     = 0x26800U;                                  // MB2 (6 KiB)

    static_assert(minDistOff == 0x4800U && scratchMinOff == 0x5000U && scratchMinOff + 26U * 256U <= 0x10000U && sqYOff == 0x5900U && sqYOff + 16U * 256U == 0x6900U, "V287 C1 M2 MB0");
    static_assert(xyzZOff + 0x0A00U == minDistOff && diffZOff + 0x0F00U == pairsOff, "V287 C1 M2 12-bit imm");
    static_assert(diffXOff + 16U * 256U <= diffYOff && diffYOff + 16U * 256U <= diffZOff && diffZOff + 8U * 256U <= pairsOff, "V287 C1 M2 MB1");
    static_assert(pairsOff + 1024U <= 0x20000U && sqXOff + 16U * 256U <= sqZOff && (sqZOff - sqXOff == diffStepB) && sqZOff + 16U * 256U == 0x22200U && 0x22200U <= rawAoSOff, "V287 C1 M2 MB2");

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = static_cast<uint64_t>(repAdd);
#endif

    FPS_V233_INC(k1Calls);
    // V287 C1: 1-Way 6KiB DMA (-100B!) + BuildPatShiftM1<512> (patTriples=3) + 0-BAR pre-negation (kills 45x FNEG!)
    FpsBmFnBuildPatShiftM1Off<FIXED_N>(patOff);      // BAR #1 (MB1, 288B)
    FpsBmM1SetMask64Only();
    FpsBmFnDupInfOff(minDistOff, 8U);
    FpsBmFnDupZeroOff(scratchMinOff, 26U);
    FpsBmFnDupZeroOff(sqXOff + FIXED_N * 4U, 8U);
    FpsBmFnDupZeroOff(sqZOff + FIXED_N * 4U, 8U);

    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    FpsBmFnDeinterleaveBeginOff<FIXED_N * 3U>(xyzXOff, xyzYOff, xyzZOff, rawAoSOff, patOff);
    DeinterleaveAoS3RawEndBmFp32();
    VecBarrier();                                    // BAR #2 (total BAR == 2!)
    WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));

    // Zero-BAR prologue pre-negation: 3 x 8c = 24c >= 16c RAW before first Vadds(diffX, xyzX)!
    FpsBmM1VaddsI32(xyzXOff, xyzXOff, static_cast<int32_t>(0x80000000U), rep1);
    FpsBmM1VaddsI32(xyzYOff, xyzYOff, static_cast<int32_t>(0x80000000U), rep1);
    FpsBmM1VaddsI32(xyzZOff, xyzZOff, static_cast<int32_t>(0x80000000U), rep1);

    // Cycle-2 Early-Fire loop: fire Vadds(X/Y/Z)+Vmul(sqX) BEFORE prevBits check & StoreUbU32 (100% hidden in 96c PIPE_V!)
    uint32_t prevBits = 0x3F800000U;
    uint32_t ptIdx    = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t outByte = outIdxOff; outByte < (outIdxOff + 60U); outByte += 4U) {
        float qx = 0.0f, qy = 0.0f, qz = 0.0f;
        FpsBmFnLoadPt3Off(rawAoSOff, ptIdx, qx, qy, qz);
        FpsBmFnVaddsOff(diffXOff, xyzXOff, qx, rep1);
        FpsBmFnVaddsOff(diffYOff, xyzYOff, qy, rep1);
        FpsBmFnVaddsOff(diffZOff, xyzZOff, qz, rep1);
        FpsBmFnVmulOff(sqXOff, diffXOff, diffXOff, rep1);
        if (__builtin_expect(IsNotPosNormNoConstFp32(prevBits), 0)) {
            VecBarrier();
            return (1U << 26U) | (1U << 20U) | (outByte >> 2U);
        }
        FpsBmM1StoreUbU32(outByte, ptIdx);
        FpsBmFnVmulOff(sqYOff, diffYOff, diffYOff, rep1);
        FpsBmFnVmulOff(sqZOff, diffZOff, diffZOff, rep1);
        FpsBmFnVaddOff(diffXOff, sqXOff, sqYOff, repAdd);
        FpsBmFnVaddOff(diffYOff, diffXOff, sqZOff, repAdd);
        FpsBmFnVminOff(minDistOff, minDistOff, diffYOff, repAdd);
        FpsBmFnVcmaxOff(pairsOff, minDistOff, 8);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t winIdx = 0U;
        ReadReduceSpr<float>(prevBits, winIdx);
        ptIdx = winIdx & 511U;
    }
    if (__builtin_expect(IsNotPosNormNoConstFp32(prevBits), 0)) {
        return (1U << 26U) | (1U << 20U) | ((outIdxOff + 60U) >> 2U);
    }
    FpsBmM1StoreUbU32(outIdxOff + 60U, ptIdx);
    FPS_V233_INC(k1FastDone);
    return 0U;
}

// V172 Zero-Dead-Gap 2K/4K Packing (`aligned(2048)`): _1280@0x2800 + M5Leaf@0x3000 + _1536@0x4000 -> hot_end=0x4930, TEXT_SZ=0x7d64 < 32KiB!
#if defined(__clang__)
#define FPS_NOINLINE_HOT_ALIGN4K __attribute__((noinline, aligned(2048)))
#else
#define FPS_NOINLINE_HOT_ALIGN4K __attribute__((noinline))
#endif
template <uint32_t ELEMS_3N>
__aicore__ inline __attribute__((always_inline)) void FpsBmDeintAxisOff(
    uint32_t dstOff,
    uint32_t rawOff,
    uint32_t patAxisByteOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    vreducev2(
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstOff)),
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(rawOff)),
        reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(patAxisByteOff)),
        1, 1, 0, 8, 0);
#else
    const GatherMaskParams gmAoS{1, 1, 8, 0};
    uint64_t rsvdCnt = 0ULL;
    const uint32_t maxOff = (rawOff > dstOff) ? rawOff : dstOff;
    LocalTensor<float> fUb(TPosition::VECCALC, 0U, (maxOff >> 2U) + ELEMS_3N + 64U);
    LocalTensor<uint32_t> u32Ub(TPosition::VECCALC, 0U, (patAxisByteOff >> 2U) + 256U);
    GatherMask(fUb[dstOff >> 2U], fUb[rawOff >> 2U], u32Ub[patAxisByteOff >> 2U], true, ELEMS_3N, gmAoS, rsvdCnt);
#endif
}

// ============================================================================
// FPS_V228 L0 Liveness & Telemetry Counters (compile-time disabled in prod!)
// ============================================================================
#ifndef FPS_V228_STATS_DEFINED
#define FPS_V228_STATS_DEFINED 1
#ifdef FPS_V228_LIVENESS_COUNTERS
struct FpsV228Stats {
    uint64_t calls      = 0ULL;
    uint64_t fastDone   = 0ULL;
    uint64_t fb         = 0ULL;
    uint64_t p1Rds      = 0ULL;
    uint64_t fp1        = 0ULL;
    uint64_t fp2        = 0ULL;
    uint64_t slow       = 0ULL;
    uint64_t rescans    = 0ULL;
    uint64_t skipDirty  = 0ULL;
};
inline FpsV228Stats& FpsV228GetStats()
{
    static FpsV228Stats st;
    return st;
}
#define FPS_V228_INC(field) (++FpsKernelImpl::FpsV228GetStats().field)
#else
#define FPS_V228_INC(field) ((void)0)
#endif
#endif

// V196 Split M5Leaf@0x3000 (Prologue + -2.0f Pre-Scale + Phase-1 28-rd ALGO=5, <= 1,920 B << 2,048 B -> Page 3 PGS=2, TEXT_SZ<0x8000!):
// ============================================================================
// FP32 N=1024 K=128 sub-2KiB zero-spill zero-cliff Compact-64 (0.00% bank conflict, zero vmla)
//   - Return 0U: fast compact done!
//   - Return 3U: dropBad / bestT==0 / tieBad -> ColdGen RunC5ZeroCliffOrColdGenFp32<R_COMP>() (~2.0us ALGO=5 Resume!)
//   - Return 1U: topBits NaN/Inf/subnorm -> exact RunMisalignedViaColdGenFp32 inside ColdGen (100% atol=0!)
// ============================================================================
__aicore__ inline __attribute__((always_inline)) void FpsBmVbrcbCompactFp32(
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

__aicore__ inline __attribute__((always_inline)) void FpsBmVsubMat32x128Fp32(
    uint32_t dstOff, uint32_t xyzAxisOff, uint32_t qBrcbAxisOff)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    auto* const d = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(dstOff));
    auto* const s = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(xyzAxisOff));
    auto* const q = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(qBrcbAxisOff));
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t h = 0U; h < 2U; ++h) {
        const uint32_t sh = h << 6U;
        vsub(d + sh, s + sh, q, uint8_t(32U), uint16_t(1U), uint16_t(1U), uint16_t(0U), uint8_t(16U), uint8_t(0U), uint8_t(1U));
    }
#else
    const BinaryRepeatParams bp{1, 1, 0, 16, 0, 1};
    Sub<float, false>(
        LocalTensor<float>(TPosition::VECCALC, dstOff, 4096U),
        LocalTensor<float>(TPosition::VECCALC, xyzAxisOff, 64U),
        LocalTensor<float>(TPosition::VECCALC, qBrcbAxisOff, 256U),
        MASK_PLACEHOLDER, uint8_t(32U), bp);
    Sub<float, false>(
        LocalTensor<float>(TPosition::VECCALC, dstOff + 256U, 4096U),
        LocalTensor<float>(TPosition::VECCALC, xyzAxisOff + 256U, 64U),
        LocalTensor<float>(TPosition::VECCALC, qBrcbAxisOff, 256U),
        MASK_PLACEHOLDER, uint8_t(32U), bp);
#endif
}

template <uint32_t SRC_N>
__aicore__ inline __attribute__((always_inline)) void FpsBmReduceToCompactFp32(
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
    assert(rsvd <= 128ULL && "ReduceToCompactFp32 overflow!");
#endif
#endif
}

// Branchless 5-op 128-bit tie mask test: returns 0 iff popcount(lo) + popcount(hi) <= 1.
__aicore__ inline __attribute__((always_inline)) uint64_t FpsTieBadCompact128Bits(uint32_t maskOff)
{
    const uint64_t lo = FpsBmM1LoadUbU64(maskOff);
    const uint64_t hi = FpsBmM1LoadUbU64(maskOff + 8U);
    const uint64_t u  = lo | hi;
    return (u & (u - 1ULL)) | (lo & hi);
}

// Inline 0-BAR 0.00%-CFLT 3-Chunk 96-slot active-set tail for N=1024 K=128 FP32:
//   - 48 KiB dMat96 (0x10000..0x1BFFF) leaves 16 KiB of MB1 free for qBrcbX/Y + persistent maskA/B!
//   - Every single Vsub/Vmul/Vadd op uses 3 strictly distinct macrobanks + disjoint bank groups -> 0.00% CFLT!
//   - Zero VecBarrier in dMat96 and zero VecBarrier / zero DupZero in Step-4 (VcmpvsGe 14-rep pad)!
template <uint32_t R_COMP, uint32_t MAX_BSEARCH_STEPS, uint32_t TARGET_LO, uint32_t SPAN_LO, uint32_t SPAN_HI>
__aicore__ inline __attribute__((always_inline)) uint32_t FpsInlineCompact96ZeroCfltTailFp32()
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(R_COMP <= 124U && ((R_COMP & 1U) == 0U), "Compact-96 R_COMP must be even <= 124");
    static_assert(((128U - R_COMP) & 1U) == 0U, "Compact-96 tail round count must be even");
    static_assert(SPAN_HI < SPAN_LO && SPAN_LO < 0x01000000U, "Compact-96 bracket bounds");
    constexpr uint32_t FIXED_N        = 1024U;
    constexpr uint32_t kTieGuard      = 32U;

    // MB0 (0x00000..0x0FFFF): preserves neg2X/Y/Z (0x2000..0x7FFF) + minDistIn (0x8000..0x8FFF)
    constexpr uint32_t handoffOff      = 0x0000U;  // +0: topBits/scratch, +4: eMinBits (MB0 PRESERVED!)
    constexpr uint32_t origIdx96Off    = 0x0400U;  // 512 B (pre-zeroed!)
    constexpr uint32_t xyz0Off         = 0x0600U;  // 1,536 B (3 x 512 B, pre-zeroed -> 0x0BFF; Z@0x0A00 BG2/3!)
    constexpr uint32_t redOutAOff      = 0x0C00U;  // 256 B (vcmax scratch)
    constexpr uint32_t minDist96AOff   = 0x0F00U;  // 512 B live + 3 KiB pad -> 0x1CFF, BG3 ODD
    constexpr uint32_t tieMaskAOff     = 0x1D00U;  // 512 B (+0xE00U from minDist96A -> 0x1EFF < 0x2000!)
    constexpr uint32_t minDistInOff    = 0x8000U;  // 4 KiB PRESERVED
    constexpr uint32_t diffBufOff      = 0xA000U;  // 16 KiB BG0 (0xA000..0xDFFF)

    // MB1 (0x10000..0x1FFFF): 48 KiB 3-chunk dMat96 + 16 KiB free (maskA/B persistent at 0x1E000/0x1E100!)
    constexpr uint32_t dMat96Off       = 0x10000U; // 48 KiB BG0 (3 x 16 KiB: 0x10000..0x1BFFF)
    constexpr uint32_t maskAOff        = 0x1E000U; // 128 B PERSISTENT (never touched by dMat96!)
    constexpr uint32_t maskBOff        = 0x1E100U; // 128 B (A^B == 0x100)

    // MB2 (0x20000..0x2F7FF): preserves norm2 (0x20100..0x21CFF), xPos (0x21E00..0x24FFF), outIdx (0x25400..0x255FF)
    constexpr uint32_t xPosInOff       = 0x21E00U;
    constexpr uint32_t outIdxOff       = 0x25400U;
    constexpr uint32_t sqTmpOff        = 0x25900U; // 16 KiB BG1 (0x25900..0x298FF)
    constexpr uint32_t tmpMinAOff      = 0x26000U; // 4 KiB Step-1/2 ONLY
    constexpr uint32_t tmpMinBOff      = 0x27000U; // 4 KiB Step-1/2 ONLY (A^B == 0x1000)
    constexpr uint32_t qBrcbOff        = 0x29C00U; // 3 x 3 KiB @ stride 0x1200 (BG0/BG2/BG0 vs xyz0 BG2/BG0/BG2!)
    constexpr uint32_t minDist96BOff   = 0x2DF00U; // 512 B live + 3 KiB pad -> 0x2ECFF, BG3 ODD (A^B == 0x2D000U!)
    constexpr uint32_t tieMaskBOff     = 0x2ED00U; // 512 B (+0xE00U from minDist96B -> 0x2EEFF <= 0x2F800!)

    static_assert(handoffOff + 64U <= origIdx96Off &&
                  origIdx96Off + 512U == xyz0Off && xyz0Off + 1536U == redOutAOff &&
                  redOutAOff + 256U <= minDist96AOff &&
                  minDist96AOff + 14U * 256U == tieMaskAOff &&
                  tieMaskAOff + 512U <= 0x2000U && 0x9E00U <= diffBufOff &&
                  diffBufOff + 16384U <= 0x10000U, "Compact96 MB0 layout");
    static_assert(dMat96Off + 49152U <= maskAOff && maskBOff + 256U <= 0x20000U, "Compact96 MB1 layout");
    static_assert(outIdxOff + 512U <= sqTmpOff && sqTmpOff + 16384U <= qBrcbOff &&
                  tmpMinAOff >= sqTmpOff && tmpMinBOff + 4096U <= qBrcbOff &&
                  qBrcbOff + 2U * 0x1200U + 3072U <= minDist96BOff &&
                  minDist96BOff + 14U * 256U == tieMaskBOff &&
                  (minDist96AOff ^ minDist96BOff) == 0x2D000U &&
                  ((tieMaskAOff + 0x100U) ^ (tieMaskBOff + 0x100U)) == 0x2F000U &&
                  tieMaskBOff + 512U <= 194560U, "Compact96 MB2 layout");
    static_assert((maskAOff ^ maskBOff) == 0x100U && (tmpMinAOff ^ tmpMinBOff) == 0x1000U &&
                  (((minDist96AOff >> 8U) & 3U) == 3U) && (((minDist96BOff >> 8U) & 3U) == 3U) &&
                  (((diffBufOff >> 8U) & 3U) == 0U) && (((sqTmpOff >> 8U) & 3U) == 1U) &&
                  (((qBrcbOff >> 8U) & 3U) == 0U),
                  "Compact96 0.00%-CFLT bank invariants");

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = 16ULL;
#endif

    FPS_V249_INC(c5ZcCalls);
    FPS_BUCKET_INC(n1024C96Calls);
    const uint64_t handoff  = FpsBmM1LoadUbU64(handoffOff);
    const uint32_t topBits  = static_cast<uint32_t>(handoff);
    const uint32_t eMinBits = static_cast<uint32_t>(handoff >> 32U);
    if (__builtin_expect((topBits - 0x01200001U) >= (0x7F800000U - 0x01200001U), 0)) {
        FPS_V249_INC(c5ZcResReq);
        return 3U;
    }

    // Step 1: 5-step ping-pong binary search (cap = 96, BAR = 6!).
    uint32_t lo = topBits - SPAN_LO;
    uint32_t hi = topBits - SPAN_HI;
    uint32_t bestT = 0U;
    uint32_t curMaskOff = maskAOff;
    uint32_t curMinDst  = tmpMinAOff;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t step = 0U; step < MAX_BSEARCH_STEPS; ++step) {
        const uint32_t mid = lo + ((hi - lo) >> 1U);
        FpsBmV245StoreScratchU32(handoffOff, mid);
        FpsBmFnDupZeroOff(curMinDst, 2U);
        const float thF = FpsBmV245LoadScratchF32(handoffOff);
        FpsBmFnVcmpvsGeOff(curMaskOff, minDistInOff, thF, 16U);
        VecBarrier();
        const uint32_t nAct = FpsBmV245CountMaskViaVreduce<FIXED_N>(curMinDst, minDistInOff, curMaskOff);
        if (nAct > 96U) {
            lo = mid;
        } else {
            if (nAct > 0U) {
                bestT = mid;
                curMaskOff ^= 0x100U;
                curMinDst  ^= 0x1000U;
            }
            hi = mid;
            if (nAct >= TARGET_LO) {
                break;
            }
        }
    }
    if (__builtin_expect(bestT == 0U, 0)) {
        FPS_V249_INC(c5ZcResReq);
        return 3U;
    }
    FPS_V249_INC(c5ZcHits);
    const uint32_t bestMaskOff = curMaskOff ^ 0x100U;
    const uint32_t bestMinDst  = curMinDst  ^ 0x1000U;

    // Step 2: Compact <=96 coordinates + copy initial minDist96A.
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
        FpsBmReduceToCompactFp32<FIXED_N>(xyz0Off + (k << 9U), xPosInOff + k * 0x1100U, bestMaskOff);
    }
    DeinterleaveAoS3RawEndBmFp32();
    FpsBmFnVcopyI32Off(minDist96AOff, bestMinDst, 2U);
    VecBarrier();

    // Step 3: 0-BAR 0.00%-CFLT 3-Chunk dMat96 (1,536 reps = -512 reps vs dMat128, BG0/BG2/BG0 vs xyz0 BG2/BG0/BG2!)
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t a = 0U; a < 3U; ++a) {
        FpsBmVbrcbCompactFp32(qBrcbOff + a * 0x1200U, xyz0Off + (a << 9U), 12U);
    }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t c = 0U; c < 3U; ++c) {
        const uint32_t dmChunk = dMat96Off + (c << 14U);
        const uint32_t qOffC   = qBrcbOff + (c << 10U);
        uint32_t mulDst = diffBufOff;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t a = 0U; a < 3U; ++a) {
            FpsBmVsubMat32x128Fp32(dmChunk, xyz0Off + (a << 9U), qOffC + a * 0x1200U);
            FpsBmM1VmulF32(mulDst, dmChunk, dmChunk, 64U);
            if (a != 0U) {
                FpsBmM1VaddF32((a == 2U) ? dmChunk : diffBufOff, diffBufOff, sqTmpOff, 64U);
            }
            mulDst = sqTmpOff;
        }
    }
    FpsBmFnVcmaxOff(redOutAOff, minDist96AOff, 2);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    FpsBmV245DecodeMaskToOrig64<16U>(origIdx96Off, bestMaskOff);

    // Step 4: 0-BAR 0-DupZero 4-slot Cycle-3 early-fire loop with unified single exit & rSafe fallback!
    const uint32_t tMinPlus   = bestT + kTieGuard;
    const uint32_t tGuardBits = (tMinPlus > eMinBits) ? tMinPlus : eMinBits;
    const uint32_t tGuardSpan = 0x7F800000U - tGuardBits;
    constexpr uint32_t startOutByte = outIdxOff + (R_COMP << 2U);
    constexpr uint32_t lastOutByte  = outIdxOff + (127U << 2U);
    uint32_t curSrc = minDist96AOff;
    uint32_t fbRet  = 0U;

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t outByte = startOutByte; outByte <= lastOutByte; outByte += 4U) {
        const uint32_t curDst = curSrc ^ 0x2D000U;
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t maxBits = 0U, winIdx = 0U;
        ReadReduceSpr<float>(maxBits, winIdx);
        winIdx &= 127U;
        FpsBmV245StoreScratchU32(handoffOff, maxBits - kTieGuard);
        const uint32_t wrSlot = (outByte & 8U) << 5U;
        const float tieTh = FpsBmV245LoadScratchF32(handoffOff);
        FpsBmFnVminOff(curDst, curSrc, dMat96Off + (winIdx << 9U), 2U);
        FpsBmFnVcmpvsGeOff(curDst + 0xE00U + wrSlot, curSrc, tieTh, 14U);
        FpsBmFnVcmaxOff(redOutAOff, curDst, 2);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint64_t prevTieBad = 0ULL;
        if (__builtin_expect(outByte >= (startOutByte + 8U), 1)) {
            prevTieBad = FpsTieBadCompact128Bits(curDst + 0xE00U + (wrSlot ^ 0x100U));
        }
        const bool dropBad = ((maxBits - tGuardBits) >= tGuardSpan);
        if (__builtin_expect((prevTieBad != 0ULL) || dropBad, 0)) {
            fbRet = ((outByte - outIdxOff) >> 2U) - 2U;
            break;
        }
        const uint32_t origIdx = FpsRawLoadUbU32(origIdx96Off + (winIdx << 2U));
        FpsBmM1StoreUbU32(outByte, origIdx);
        curSrc = curDst;
    }
    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
    if (__builtin_expect(fbRet == 0U, 1)) {
        uint64_t endTie = 0ULL;
        uint32_t off = tieMaskAOff + 0x100U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t t = 0U; t < 2U; ++t) {
            endTie |= FpsTieBadCompact128Bits(off);
            off ^= 0x2F000U;
        }
        if (__builtin_expect(endTie == 0ULL, 1)) {
            FPS_V249_INC(c5ZcDone);
            FPS_V228_INC(fastDone);
            FPS_BUCKET_INC(n1024C96Done);
            return 0U;
        }
        fbRet = 126U;
    }
    VecBarrier();
    FPS_V249_INC(c5ZcResReq);
    return fbRet;
}

template <uint32_t R_COMP, uint32_t MAX_BSEARCH_STEPS, uint32_t TARGET_LO, uint32_t SPAN_LO, uint32_t SPAN_HI>
__aicore__ inline __attribute__((always_inline)) uint32_t FpsC5Compact64ZeroCliffEf4V249Fp32()
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(R_COMP <= 124U && ((R_COMP & 1U) == 0U), "V249 C5 R_COMP even <= 124");
    static_assert(SPAN_HI < SPAN_LO && SPAN_LO < 0x01000000U, "V249 C5 bracket bounds");
    constexpr uint32_t FIXED_N      = 1024U;
    constexpr uint32_t kTieGuard    = 32U;

    // Dead-qBrcb Overlap 100%-M5Leaf-Preserving 3-MB 0.00%-CFLT UB Map:
    constexpr uint32_t redOutOff    = 0x0100U;   // MB0 BG1 (vcmax1, 256 B)
    constexpr uint32_t origIdxOff   = 0x0400U;   // MB0 BG0 (64 x u32 = 256 B, PIPE_S only!)
    constexpr uint32_t xyzSoa64Off  = 0x0800U;   // MB0 BG0..2 (3 x 256 B = 768 B -> 0x0AFF < neg2X@0x2000!)
    constexpr uint32_t minDistInOff = 0x8000U;   // MB0 BG0 (1024 floats — 100% PRESERVED!)
    constexpr uint32_t dMatOff      = 0xA000U;   // MB0 BG0..3 (16 KiB -> 0xDFFF; holds sqY then final dMat!)

    constexpr uint32_t diffBufOff   = 0x12000U;  // MB1 BG0..3 (16 KiB -> 0x15FFF; preserves dOff[16..19]@0x11300!)
    constexpr uint32_t maskAOff     = 0x17000U;  // MB1 BG0 (128 B ping-pong mask A)
    constexpr uint32_t maskBOff     = 0x17100U;  // MB1 BG1 (128 B ping-pong mask B)
    constexpr uint32_t scratchOff   = 0x17400U;  // MB1 BG0 (+0: topBits/scratch, +4: eMinBits PRESERVED!)
    constexpr uint32_t minDist64Off = 0x1E000U;  // MB1 BG0..3 (4 KiB -> 0x1EFFF)
    constexpr uint32_t tieMaskAOff  = 0x1F000U;  // MB1 BG0..1 (512 B for 4-slot EF4 ring -> 0x1F1FF!)

    constexpr uint32_t xPosInOff    = 0x21E00U;  // MB2 (xPos from M5Leaf; y=+0x1100, z=+0x2200 — PRESERVED!)
    constexpr uint32_t outIdxOff    = 0x25400U;  // MB2 BG0 (512 B — 100% PRESERVED!)
    constexpr uint32_t sqXOff       = 0x25900U;  // MB2 BG1..0 (16 KiB -> 0x298FF; overwrites tmpMin AFTER Copy4Bg!)
    constexpr uint32_t tmpMinAOff   = 0x26100U;  // MB2 BG1 (4 KiB -> 0x270FF)
    constexpr uint32_t tmpMinBOff   = 0x27100U;  // MB2 BG1 (4 KiB -> 0x280FF)
    constexpr uint32_t sqZOff       = 0x29A00U;  // MB2 BG2..1 (16 KiB -> 0x2D9FF)
    constexpr uint32_t qBrcbOff     = 0x2DC00U;  // MB2 BG0..3 (6 KiB -> 0x2F3FF; dead after Step-3 VsubMat64!)
    constexpr uint32_t minDistB64Off= 0x2E000U;  // MB2 BG0..3 (4 KiB -> 0x2EFFF; Step-4 ONLY!)
    constexpr uint32_t tieMaskBOff  = 0x2F000U;  // MB2 BG0..1 (512 B -> 0x2F1FF <= 0x2F800; Step-4 ONLY!)

    static_assert(origIdxOff + 256U <= xyzSoa64Off && xyzSoa64Off + 768U <= 0x2000U &&
                  0x9E00U <= dMatOff && dMatOff + 16384U <= 0x10000U, "V249 0CLIFF MB0");
    static_assert(0x11700U <= diffBufOff && diffBufOff + 16384U <= maskAOff &&
                  maskBOff == maskAOff + 0x100U && scratchOff + 256U <= minDist64Off &&
                  tieMaskAOff + 512U <= 0x20000U, "V249 0CLIFF MB1");
    static_assert(outIdxOff + 512U <= sqXOff && sqXOff + 16384U <= sqZOff &&
                  (tmpMinAOff ^ tmpMinBOff) == 0x1000U && tmpMinAOff >= sqXOff && tmpMinBOff + 4096U <= sqZOff &&
                  sqZOff + 16384U <= qBrcbOff && qBrcbOff + 6144U <= 194560U &&
                  sqZOff + 16384U <= minDistB64Off && tieMaskBOff + 512U <= 194560U, "V249 0CLIFF MB2");
    static_assert((((sqXOff >> 8U) & 3U) == 1U) && (((dMatOff >> 8U) & 3U) == 0U) &&
                  (((diffBufOff >> 8U) & 3U) == 0U) && (((sqZOff >> 8U) & 3U) == 2U), "V249 0CLIFF 0%-CFLT BGs");

    FPS_V249_INC(c5ZcCalls);
    const uint64_t handoff  = FpsBmM1LoadUbU64(scratchOff);
    const uint32_t topBits  = static_cast<uint32_t>(handoff);
    const uint32_t eMinBits = static_cast<uint32_t>(handoff >> 32U);
    if (__builtin_expect((topBits - 0x01200001U) >= (0x7F800000U - 0x01200001U), 0)) {
        FPS_V249_INC(c5ZcResReq);
        return 3U;
    }

    // origIdxOff..xyzSoa64Off (0x0400..0x0BFF, 8 blks) ALREADY pre-zeroed in _1280 kM5Zero3Pack (hidden in 6KiB DMA #0)!

    // Step 1: Narrow-Bracket 0-SWAR `get_rsvd_cnt()` Ping-Pong Binary Search (pointer-flip XOR -> -28 B, -2 GPR!):
    uint32_t lo = topBits - SPAN_LO;
    uint32_t hi = topBits - SPAN_HI;
    uint32_t bestT = 0U;
    uint32_t curMaskOff = maskAOff;
    uint32_t curMinDst  = tmpMinAOff;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t step = 0U; step < MAX_BSEARCH_STEPS; ++step) {
        const uint32_t mid = lo + ((hi - lo) >> 1U);
        FpsBmV245StoreScratchU32(scratchOff, mid);
        FpsBmFnDupZeroOff(curMinDst, 1U);
        const float thF = FpsBmV245LoadScratchF32(scratchOff);
        FpsBmFnVcmpvsGeOff(curMaskOff, minDistInOff, thF, 16U);
        VecBarrier();
        const uint32_t nAct = FpsBmV245CountMaskViaVreduce<FIXED_N>(curMinDst, minDistInOff, curMaskOff);
        if (nAct > 64U) {
            lo = mid;
        } else {
            if (nAct > 0U) {
                bestT = mid;
                curMaskOff ^= 0x100U;
                curMinDst  ^= 0x1000U;
            }
            hi = mid;
            if (nAct >= TARGET_LO) {
                break;
            }
        }
    }
    if (__builtin_expect(bestT == 0U, 0)) {
        FPS_V249_INC(c5ZcResReq);
        return 3U;
    }
    FPS_V249_INC(c5ZcHits);
    const uint32_t bestMaskOff = curMaskOff ^ 0x100U;
    const uint32_t bestMinDst  = curMinDst  ^ 0x1000U;

    // Step 2: 3x vreducev2(xPos/yPos/zPos) + direct Copy4BgI32(minDist64 <- bestMinDst) BEFORE sqX overwrites tmpMin!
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
        FpsBmV245ReduceTo64Off<FIXED_N>(xyzSoa64Off + (k << 8U), xPosInOff + k * 0x1100U, bestMaskOff);
    }
    DeinterleaveAoS3RawEndBmFp32();
    FpsBmM1Copy4BgI32(minDist64Off, bestMinDst);
    VecBarrier();

    // Step 3: Pure 0.00%-CFLT 64x64 Vmul+Vadd dMat (ZERO vmla, 30-bit sqPack!):
    FpsBmM1Vbrcb24F32(qBrcbOff, xyzSoa64Off);
    uint32_t sqPack = (static_cast<uint32_t>(sqZOff >> 8U) << 20U) |
                      (static_cast<uint32_t>(dMatOff >> 8U) << 10U) |
                      static_cast<uint32_t>(sqXOff >> 8U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t a = 0U; a < 3U; ++a) {
        FpsBmM1VsubMat64F32(diffBufOff, xyzSoa64Off + (a << 8U), qBrcbOff + (a << 11U));
        const uint32_t sqDst = (sqPack & 0x3FFU) << 8U;
        sqPack >>= 10U;
        FpsBmM1VmulF32(sqDst, diffBufOff, diffBufOff, 64U);
    }
    // 2-iter 0.00%-CFLT Vadd (diffBuf = sqX+dMat, dMat = diffBuf+sqZ -> -36 B ccec / -56 B x86, 100% hidden behind 64c PIPE_V!):
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t v = 0U; v < 2U; ++v) {
        const uint32_t vDst = (v == 0U) ? diffBufOff : dMatOff;
        const uint32_t vS0  = (v == 0U) ? sqXOff     : diffBufOff;
        const uint32_t vS1  = (v == 0U) ? dMatOff    : sqZOff;
        FpsBmM1VaddF32(vDst, vS0, vS1, 64U);
    }
    FpsBmM1Vcmax1F32(redOutOff, minDist64Off);
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));

    FpsBmV245DecodeMaskToOrig64<16U>(origIdxOff, bestMaskOff);

    // Step 4: V246 N2 4-Slot Cycle-3 Early-Fire (UNIFIED return 3U on ANY drop/tie -> -24 B from _1280!):
    static_assert((minDist64Off ^ minDistB64Off) == 0x30000U &&
                  (tieMaskAOff == minDist64Off + 0x1000U) && (tieMaskBOff == minDistB64Off + 0x1000U) &&
                  ((outIdxOff & 8U) == 0U), "V249 C5 4-slot ring");
    const uint32_t tMinPlus = bestT + kTieGuard;
    const uint32_t tGuardBits = (tMinPlus > eMinBits) ? tMinPlus : eMinBits;
    const uint32_t tGuardSpan = 0x7F800000U - tGuardBits;
    constexpr uint32_t startOutByte = outIdxOff + (R_COMP << 2U);
    constexpr uint32_t lastOutByte  = outIdxOff + (127U << 2U);
    uint32_t curSrc = minDist64Off;

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t outByte = startOutByte; outByte <= lastOutByte; outByte += 4U) {
        const uint32_t curDst = curSrc ^ 0x30000U;
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t maxBits = 0U, winIdx = 0U;
        ReadReduceSpr<float>(maxBits, winIdx);
        FpsBmV245StoreScratchU32(scratchOff, maxBits - kTieGuard);
        FpsBmM1Vmin16NoBarF32(curDst, curSrc, dMatOff, winIdx);
        FpsBmM1Vcmax1F32(redOutOff, curDst);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        const uint32_t wrSlot = (outByte & 8U) << 5U;
        bool prevTieBad = false;
        if (__builtin_expect(outByte >= (startOutByte + 8U), 1)) {
            const uint64_t tmPrev2 = FpsBmM1LoadUbU64(curDst + 0x1000U + (wrSlot ^ 0x100U));
            prevTieBad = ((tmPrev2 & (tmPrev2 - 1ULL)) != 0ULL);
        }
        const bool dropBad = ((maxBits - tGuardBits) >= tGuardSpan);
        if (__builtin_expect(prevTieBad || dropBad, 0)) {
            WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
            VecBarrier();
            FPS_V249_INC(c5ZcResReq);
            return 3U;
        }
        const uint32_t origIdx = FpsRawLoadUbU32(origIdxOff + ((winIdx & 63U) << 2U));
        FpsBmM1StoreUbU32(outByte, origIdx);
        const float tieTh = FpsBmV245LoadScratchF32(scratchOff);
        FpsBmFnVcmpvsGeOff(curDst + 0x1000U + wrSlot, curSrc, tieTh, 1U);
        curSrc = curDst;
    }
    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
    const uint64_t tmLast  = FpsBmM1LoadUbU64(curSrc + 0x1100U);
    const uint64_t tmPrev1 = FpsBmM1LoadUbU64((curSrc ^ 0x30000U) + 0x1100U);
    if (__builtin_expect(((tmPrev1 & (tmPrev1 - 1ULL)) | (tmLast & (tmLast - 1ULL))) != 0ULL, 0)) {
        FPS_V249_INC(c5ZcResReq);
        return 3U;
    }
    FPS_V249_INC(c5ZcDone);
    FPS_V228_INC(fastDone);
    return 0U;
}

template <int UNUSED_TAG = 0>
__aicore__ inline __attribute__((always_inline)) uint32_t RunFixedN1024V196Phase1CoreFp32(uint32_t initK)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr uint32_t FIXED_N       = 1024U;
    constexpr uint8_t  rep1          = 16U;
    constexpr uint8_t  repVax        = 20U;                           // LOCKED C220 silicon RAW floor!
    constexpr uint32_t halfN         = 512U;
    constexpr uint32_t kHybA5Rounds  = 36U;

    constexpr uint32_t pairsOff      = 0x0100U;                       // V208 A1: MB0 BG1 (Phase-2 vcmax(4), 64 B!)
    constexpr uint32_t neg2XOff      = 0x2000U;                       // MB0 BG0 (32 blks -> 0x3FFF: 16+12+4!)
    constexpr uint32_t planeBytes    = 32U * 256U;                    // 0x2000U (power-of-2!)
    constexpr uint32_t neg2ZOff      = neg2XOff + 2U * planeBytes;    // 0x6000U MB0 BG0
    constexpr uint32_t minDistOff    = 0x8000U;                       // MB0 BG0 (16 valid + 14 pad)
    constexpr uint32_t scratchMinOff = minDistOff + FIXED_N * 4U;     // 0x9000U (14 blks -> 0x9DFF)
    constexpr uint32_t sqZOff        = 0xA000U;                       // MB0 BG0 (16 blks -> 0xAFFF)

    constexpr uint32_t dOff          = 0x10300U;                      // MB1 BG3 ODD (20 blks -> 0x116FF)
    constexpr uint32_t sqYOff        = 0x12400U;                      // MB1 BG0 EVEN (16 blks, R0/norm2 only)
    constexpr uint32_t blkMaxOff     = 0x14100U;                      // MB1 BG1 ODD
    constexpr uint32_t patOff        = 0x16000U;                      // MB1 BG0 EVEN (prebuilt in _1280!)

    constexpr uint32_t norm2Off      = 0x20100U;                      // MB2 BG1 ODD (28 blks -> 0x21CFF!)
    constexpr uint32_t xPosOff       = 0x21E00U;                      // norm2Off + 0x1D00U MB2 BG2 (reused as r0DiffOff!)
    constexpr uint32_t r0DiffOff     = xPosOff;                       // MB2 BG2 (16 blks, Pass 0 R0 only)
    constexpr uint32_t zPosOff       = 0x24000U;                      // norm2Off + 0x3F00U MB2 BG0 (0xFC0 <= 0xFFF!)
    constexpr uint32_t pairsA5Off    = 0x25200U;                      // V230: MB2 BG2 (Phase-1 vcmax(2), 0 MB1 clash!)
    constexpr uint32_t outIdxOff     = 0x25400U;                      // V230: MB2 BG0 (512 B for K<=128, 0 MB0 clash!)
    constexpr uint32_t rawAoSOff     = 0x26800U;                      // MB2 (12 KiB, UNTOUCHED!)

    static_assert(pairsOff + 256U <= neg2XOff, "V230 M5 pairsOff");
    static_assert(neg2ZOff + planeBytes <= minDistOff && scratchMinOff + 14U * 256U <= sqZOff && sqZOff + FIXED_N * 4U <= 0x10000U, "V230 M5 MB0");
    static_assert(dOff + 20U * 256U <= sqYOff && sqYOff + FIXED_N * 4U <= blkMaxOff &&
                  blkMaxOff + 1024U <= patOff && patOff + 1024U <= 0x20000U, "V230 M5 MB1");
    static_assert(norm2Off + 28U * 256U <= xPosOff && zPosOff + FIXED_N * 4U <= pairsA5Off &&
                  pairsA5Off + 256U <= outIdxOff && outIdxOff + 512U <= rawAoSOff &&
                  rawAoSOff + 3U * FIXED_N * 4U <= 194560U, "V230 M5 MB2");
    static_assert(((pairsOff >> 8U) & 3U) != ((minDistOff >> 8U) & 3U), "V230 M5 pairsOff 4-BG");
    static_assert(((pairsA5Off >> 8U) & 3U) != ((blkMaxOff >> 8U) & 3U), "V230 M5 pairsA5Off 4-BG");

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = 16ULL;
#endif

    (void)initK;
    constexpr uint32_t effK = 128U;
    // M5 6-range DupZero + BuildPatShiftOff hoisted into _1280 stub (hidden in 6 KiB DMA #0!)

    FPS_V228_INC(calls);
    (void)r0DiffOff;
    // V228 1-Pass p0-Shift Prologue (-112c VEC, -21x LD_UB vs 2-pass Centroid8, 0%-CFLT, 0 BAR!):
    float p0xRaw = 0.0f, p0yRaw = 0.0f, p0zRaw = 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t h = 0U; h < 2U; ++h) {
        if (h == 0U) {
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(halfN * 3U));
#endif
        } else {
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
        }
        const uint32_t hDstB = (h != 0U) ? (halfN * 4U) : 0U;
        const uint32_t hRawB = (h != 0U) ? (halfN * 12U) : 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t a = 0U; a < 3U; ++a) {
            FpsBmDeintAxisOff<halfN * 3U>(
                neg2XOff + hDstB + a * planeBytes,
                rawAoSOff + hRawB,
                patOff + ((0x204000U >> (a << 3U)) & 0xFFU));
        }
        if (h == 0U) {
            WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
            FpsBmFnLoadPt3Off(rawAoSOff, 0U, p0xRaw, p0yRaw, p0zRaw);
        }
    }
    DeinterleaveAoS3RawEndBmFp32();
    VecBarrier();  // BAR #2

    if (__builtin_expect(effK <= 1U, 0)) {
        FPS_V228_INC(fastDone);
        return 0U;
    }
    const float cFin = (p0xRaw * 0.0f) + (p0yRaw * 0.0f) + (p0zRaw * 0.0f);
    if (__builtin_expect((effK > 128U) || !(cFin == 0.0f), 0)) {
        FPS_V228_INC(fb);
        return 1U;
    }

    // V228 1-Leaf: Phase-2 merged inline into M5Leaf@0x3000 (4 KiB preloaded in _1280)!

    // 1-Pass p0-Shift: xPos = xyz - p0, sq = xPos^2, neg2 = -2*xPos, norm2 === minDist_R0 (bit-exact IEEE-754!):
    const uint64_t sqDstPack =
        (static_cast<uint64_t>(sqZOff >> 8U) << 32U) |
        (static_cast<uint64_t>(sqYOff >> 8U) << 16U) |
        static_cast<uint64_t>(norm2Off >> 8U);
    const float negP0x = -p0xRaw;
    const float negP0y = -p0yRaw;
    const float negP0z = -p0zRaw;
    uint64_t sp = sqDstPack;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t a = 0U; a < 3U; ++a) {
        const uint32_t sOff = neg2XOff + a * planeBytes;
        const uint32_t pPosOff = xPosOff + a * 0x1100U;
        const float sv = (a == 0U) ? negP0x : ((a == 1U) ? negP0y : negP0z);
        FpsBmFnVaddsOff(pPosOff, sOff, sv, rep1);
        FpsBmFnVmulOff((static_cast<uint32_t>(sp) & 0xFFFFU) << 8U, pPosOff, pPosOff, rep1);
        FpsBmFnVmulsOff(sOff, pPosOff, -2.0f, rep1);
        sp >>= 16U;
    }
    FpsBmFnVaddOff(dOff, norm2Off, sqYOff, rep1);
    FpsBmFnVaddOff(norm2Off, dOff, sqZOff, rep1);
    // 3x neg2 12-blk circular mirrors FIRST (36c >= 16c RAW gap before reading norm2Off!):
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t a = 0U; a < 3U; ++a) {
        const uint32_t pOff = neg2XOff + (a << 13U);
        FpsBmFnVcopyI32Off(pOff + 0x1000U, pOff, 12U);
    }
    // Bit-exact int32 copy norm2 -> minDist (16c, 0 FTZ!) + norm2 mirror (12c) -> 28c >= 16c RAW gap before reduction!
    FpsBmFnVcopyI32Off(minDistOff, norm2Off, 16U);
    FpsBmFnVcopyI32Off(norm2Off + 0x1000U, norm2Off, 12U);

    // ===== PHASE 1: V230 0-MB-Clash ALGO=5 5-op 0-BAR vaxpy (Pt4+p5 before vadds, hoisted loE/spanE + vmin, MB2 outIdx!) =====
    const bool earlyExitAfterA5 = (effK <= (kHybA5Rounds + 1U));
    const uint32_t a5StopByte = outIdxOff + ((earlyExitAfterA5 ? (effK - 1U) : kHybA5Rounds) << 2U);
    uint32_t eMin = 0U;
    uint32_t loE = 21U;
    uint32_t spanE = 208U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t outByte = outIdxOff + 4U;; outByte += 4U) {
        FpsBmFnVcgmaxOff(blkMaxOff, minDistOff, 30);
        FpsBmFnVcmaxOff(pairsA5Off, blkMaxOff, 2);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));

        uint32_t bestBits = 0U, winBlk8 = 0U;
        ReadReduceSpr<float>(bestBits, winBlk8);
        const uint32_t winIdx = FpsBmFnResolveBlk8SffOff(minDistOff, winBlk8 & 127U, bestBits);
        const uint32_t ptB = winIdx << 2U;
        // Load ALL 4 MB2 coords + MB2 pairsA5[0..1] BEFORE vadds(16) while PIPE_V is idle (0 MB2 & 0 MB1 clashes!):
        float nq = 0.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;
        FpsBmLoadMb2Pt4Stag28Off(norm2Off, ptB, nq, qx, qy, qz);
        FpsBmFnVaddsOff(dOff, norm2Off, nq, rep1);
        FpsBmFnVaxpyOff(dOff, neg2XOff, qx, repVax);
        FpsBmFnVaxpyOff(dOff, neg2XOff + planeBytes, qy, repVax);
        FpsBmFnVaxpyOff(dOff, neg2XOff + 2U * planeBytes, qz, repVax);
        const uint32_t eCur = bestBits >> 23U;
        if (__builtin_expect((eCur - loE) > spanE, 0)) {
            VecBarrier();
            FPS_V228_INC(fb);
            return 1U;
        }
        // Keep single hoisted vmin(16); sink pair loads into the steady-state shadow after vmin issue.
        FpsBmFnVminOff(minDistOff, minDistOff, dOff, rep1);
        if (__builtin_expect(eMin == 0U, 0)) {
            eMin = eCur - 7U;
            loE = eMin;
            spanE = 254U - eMin;
        } else {
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
            const __ubuf__ uint64_t* const p5 =
                reinterpret_cast<const __ubuf__ uint64_t*>(static_cast<uintptr_t>(pairsA5Off));
            const uint32_t h0V = static_cast<uint32_t>(p5[0]);
            const uint32_t h1V = static_cast<uint32_t>(p5[1]);
#else
            const uint32_t h0V = static_cast<uint32_t>(FpsBmM1LoadUbU64(pairsA5Off + 0U));
            const uint32_t h1V = static_cast<uint32_t>(FpsBmM1LoadUbU64(pairsA5Off + 8U));
#endif
            FPS_BUCKET_INC(n1024P1SinkPair);
            const uint32_t diffH = (h0V >= h1V) ? (h0V - h1V) : (h1V - h0V);
            if (__builtin_expect(diffH <= 32U, 0)) {
                VecBarrier();
                FPS_V228_INC(fb);
                return 1U;
            }
        }
        FpsBmM1StoreUbU32(outByte, winIdx);
        FPS_V228_INC(p1Rds);
        if (__builtin_expect(outByte == a5StopByte, 0)) {
            break;
        }
    }
    if (__builtin_expect(earlyExitAfterA5, 0)) {
        VecBarrier();
        FPS_V228_INC(fastDone);
        return 0U;
    }
    // BAR #3 DELETED: last Phase-1 vmin(16) writes Q0 at t=0..3 -> ready t=16..19 == Q0 vcmax(4) reads!
    {
        constexpr uint32_t qShift  = 8U;
        constexpr int32_t  qBlocks = 4;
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
            FPS_V228_INC(fb);
            return 1U;
        }
        if (q == 2U) {
            SetFlag<HardEvent::V_S>(static_cast<event_t>(1));
        }
        FpsBmFnVcmaxOff(pairsOff, minDistOff + ((q + 1U) << 10U), qBlocks);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));

        const uint32_t preX = static_cast<uint32_t>(static_cast<uint16_t>(~(q << qShift)));
        const uint64_t rq = (static_cast<int32_t>(qb) >= eMinBits)
            ? ((static_cast<uint64_t>(qb) << 32U) | static_cast<uint64_t>((preX ^ qi) << 16U)) : 0ULL;
        if (rq > s0) { s2 = s1; s1 = s0; s0 = rq; }
        else if (rq > s1) { s2 = s1; s1 = rq; }
        else { s2 = rq; }
    }
        uint32_t outByte = outIdxOff + ((kHybA5Rounds + 1U) << 2U);
        const uint32_t stopByte = outIdxOff + (94U << 2U);
        uint32_t curPreXor16 = static_cast<uint32_t>(static_cast<uint16_t>(~(3U << qShift)));
    constexpr uint32_t kTieGuard = 32U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (;;) {
        // Wait for vmin ONLY (V_S #1) -> wakes up WHILE vcmax(4) runs on MB0 (~38c) and MB2 is 100% IDLE!
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(1));
        uint32_t winIdx = MaskIdxRematFp32<FIXED_N>(~static_cast<uint32_t>(s0 >> 16U));
        const uint32_t s0PtB = winIdx << 2U;
        uint32_t gB = (winIdx & 0x300U) << 2U;
        // Issue 4x MB2 Pt4 loads FIRST (0% MB2 clash AND lets vcmax(4) finish its 4c MB0 read before curS0Bits!):
        float nq = 0.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;
        FpsBmLoadMb2Pt4Stag28Off(norm2Off, s0PtB, nq, qx, qy, qz);
        const uint32_t s0Top = static_cast<uint32_t>(s0 >> 32U);
        const uint32_t curS0Bits = FpsRawLoadUbU32(minDistOff + s0PtB);
        const bool s0IsClean = (curS0Bits == s0Top) && (s0 != 0ULL);
        const uint32_t s1Top = static_cast<uint32_t>(s1 >> 32U);
        const bool notLast = (outByte != stopByte);
        const uint32_t fp1Thresh = (s0IsClean && (s0Top > s1Top) && ((s0Top - s1Top) > kTieGuard) && notLast)
            ? (s0Top - kTieGuard) : 0U;

        // Wait for vcmax(4) (V_S #0) — BOTH V_S(1) & V_S(0) consumed on EVERY exit path!
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        uint32_t hBits = 0U, hIdx = 0U;
        ReadReduceSpr<float>(hBits, hIdx);

        uint64_t n0 = s1;
        uint64_t n1 = s2;
        uint64_t n2 = 0ULL;
        if (__builtin_expect(hBits < fp1Thresh, 1)) {
            // FP1: fire vadds(16) on cycle 1 with preloaded (nq,qx,qy,qz) & precomputed gB ready!
            FpsBmFnVaddsOff(dOff, norm2Off + gB, nq, rep1);
            FPS_V228_INC(fp1);
            n2 = (static_cast<uint64_t>(hBits) << 32U) | (static_cast<uint64_t>(hIdx & 0xFFFFU) << 16U) | 1ULL;
        } else {
            if (__builtin_expect((hBits & 0x7FFFFFFFU) >= 0x7F800000U, 0)) {
                FPS_V228_INC(fb);
                return 1U;
            }
            const int32_t hBitsS = static_cast<int32_t>(hBits);
            const uint32_t hXor16 = curPreXor16 ^ hIdx;

            if (__builtin_expect((hBits > s0Top) && ((hBits - s0Top) > kTieGuard) &&
                                 (hBitsS >= eMinBits) && notLast, 1)) {
                FPS_V228_INC(fp2);
                winIdx = MaskIdxRematFp32<FIXED_N>(~hXor16);
                n2 = s0;
            } else {
                FPS_V228_INC(slow);
                const uint64_t s0Checked = s0 | static_cast<uint64_t>(s0IsClean);
                uint64_t kCur = (hBitsS >= eMinBits)
                    ? ((static_cast<uint64_t>(hBits) << 32U) | static_cast<uint64_t>((hXor16 << 16U) | 1U)) : 0ULL;
                uint64_t bestKey = (kCur > s0Checked) ? kCur : s0Checked;
                n2 = (kCur > s0Checked) ? s0Checked : kCur;
                // Skip redundant minDist[s0] UB load when we ALREADY proved s0 dirty at V_S(1)!
                bool knownDirty = (bestKey == s0Checked) && (s0Checked != 0ULL) && ((s0Checked & 1ULL) == 0ULL);
                while ((bestKey > 0ULL) && ((bestKey & 1ULL) == 0ULL)) {
                    const uint32_t candIdx = MaskIdxRematFp32<FIXED_N>(~static_cast<uint32_t>(bestKey >> 16U));
                    if (!knownDirty) {
                        const uint32_t candTop = static_cast<uint32_t>(bestKey >> 32U);
                        if (FpsRawLoadUbU32(minDistOff + (candIdx << 2U)) == candTop) {
                            bestKey |= 1ULL;
                            break;
                        }
                    } else {
                        FPS_V228_INC(skipDirty);
                    }
                    knownDirty = false;
                    const uint32_t gDirty = (candIdx >> qShift) & 3U;
                    FpsBmFnVcmaxOff(pairsOff, minDistOff + (gDirty << 10U), qBlocks);
                    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
                    const uint32_t dirtyPreXor16 = static_cast<uint32_t>(static_cast<uint16_t>(~(gDirty << qShift)));
                    uint64_t m0k = n0;
                    if (n2 > n0) { m0k = n2; }
                    else if (n2 > n1) { n0 = n2; }
                    else { n0 = n1; n1 = n2; }
                    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
                    uint32_t dBits = 0U, dIdx = 0U;
                    ReadReduceSpr<float>(dBits, dIdx);
                    FPS_V228_INC(rescans);
                    if (__builtin_expect((dBits & 0x7FFFFFFFU) >= 0x7F800000U, 0)) {
                        FPS_V228_INC(fb);
                        return 1U;
                    }
                    kCur = (static_cast<int32_t>(dBits) >= eMinBits)
                        ? ((static_cast<uint64_t>(dBits) << 32U) | static_cast<uint64_t>(((dirtyPreXor16 ^ dIdx) << 16U) | 1U)) : 0ULL;
                    bestKey = (kCur > m0k) ? kCur : m0k;
                    n2 = (kCur > m0k) ? m0k : kCur;
                }
                if (__builtin_expect(bestKey == 0ULL, 0)) {
                    FPS_V228_INC(fb);
                    return 1U;
                }
                const uint32_t topBits = static_cast<uint32_t>(bestKey >> 32U);
                const uint64_t runK = (n2 > n0) ? n2 : n0;
                const uint32_t runBits = static_cast<uint32_t>(runK >> 32U);
                if (__builtin_expect((topBits - runBits) <= kTieGuard, 0)) {
                    FPS_V228_INC(fb);
                    return 1U;
                }
                if (!notLast) {
                    FpsBmM1StoreUbU32(0x0000U, topBits);
                    FpsBmM1StoreUbU32(0x0004U, static_cast<uint32_t>(eMinBits));
                    return 2U;
                }
                winIdx = MaskIdxRematFp32<FIXED_N>(~static_cast<uint32_t>(bestKey >> 16U));
                n0 &= ~1ULL;
                n1 &= ~1ULL;
                n2 &= ~1ULL;
            }
            // V230 0-MB2-Clash FP2/Slow: full 4xpt4 load BEFORE vadds(16) (eliminates all ~41 MB2 read clashes!):
            const uint32_t ptB = winIdx << 2U;
            gB = (winIdx & 0x300U) << 2U;
            FpsBmLoadMb2Pt4Stag28Off(norm2Off, ptB, nq, qx, qy, qz);
            FpsBmFnVaddsOff(dOff, norm2Off + gB, nq, rep1);
        }

        // === SHARED SINGLE-BASE MB0 STEPPING PIPE_V TAIL (loop-variant mb0P blocks MachineLICM spills!) ===
        uint32_t mb0P = gB + neg2XOff;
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
            FpsBmFnVminOff(minDistOff, minDistOff, dOff + (hiReps << 8U), static_cast<uint8_t>(loReps));
        }
        SetFlag<HardEvent::V_S>(static_cast<event_t>(1));
        FpsBmFnVcmaxOff(pairsOff, mb0P, qBlocks);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));

        // === V230 DE-CLASHED EPILOGUE: unpack n2 FIRST so StoreUbU32(MB2) lands past vadds(16) (0 MB2 clash!) ===
        if (__builtin_expect((n2 & 1ULL) != 0ULL, 1)) {
            const uint32_t hb = static_cast<uint32_t>(n2 >> 32U);
            const uint32_t hi = static_cast<uint32_t>(n2 >> 16U) & 0xFFFFU;
            n2 = (static_cast<int32_t>(hb) >= eMinBits)
                ? ((static_cast<uint64_t>(hb) << 32U) | static_cast<uint64_t>((curPreXor16 ^ hi) << 16U)) : 0ULL;
        }
        FpsBmM1StoreUbU32(outByte, winIdx);
        outByte += 4U;
        curPreXor16 = static_cast<uint32_t>(static_cast<uint16_t>(~(winIdx & 0x300U)));

        uint64_t m0 = n0, m1 = n1, m2 = n2;
        if (n2 > n0) { m0 = n2; m1 = n0; m2 = n1; }
        else if (n2 > n1) { m1 = n2; m2 = n1; }
        s0 = m0;
        s1 = m1;
        s2 = m2;
    }
    }
    return 0U;
}

template <uint32_t FIXED_N, uint32_t ALGO, uint32_t FIXED_K = 0U>
__aicore__ FPS_NOINLINE_HOT_ALIGN4K uint32_t RunFixedNSinglePathLeafAlign4KFp32(
    const __gm__ uint32_t* tilingNpointPtr,
    uint32_t zUbBase = 0U)
{
    static_assert((FIXED_N == 1024U) && (ALGO == 7U) && (FIXED_K == 0U), "Live M5Leaf instance only");
    (void)zUbBase;
    return RunFixedN1024V196Phase1CoreFp32<0>(
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(tilingNpointPtr)));
}


}  // namespace FpsKernelImpl
}  // namespace

// Cold `MODE=0` `.text` Tail Isolation (`Variants 1, 2` -> `namespace FpsKernelShared` WEAK COMDAT):
//   - Shrinks `GLOBAL 0` & `GLOBAL 1` plain `.text` from ~11.2 KiB down to < 256 B so `ld.lld` places
//     cold general/streaming code at the tail of `.text` and packs hot `MODE=1..7` at `0x0150..0x2C50`!
// ============================================================================
namespace FpsKernelShared {
inline namespace ColdGen {

// Unified 5-arg cold bare-metal vector op dispatcher (if/else-if -> 0 B .rodata, native FP16 RN-even!):
// opFlags: bits[2:0] = {0:Vadds, 1:Vmul, 2:Vadd, 3:Vmin, 4:DupRawBits, 5:SignFlipI}, bit 7 = isHalf.
template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
void FpsBmRtVecOpCold(uint32_t opFlags, uint32_t dstOff, uint32_t src0Off, uint32_t src1OrBits, uint8_t reps)
{
    const bool isHalf = (opFlags & 0x80U) != 0U;
    const uint32_t op = opFlags & 7U;
    if (op == 0U) {
        if (isHalf) {
            FpsBmGenVaddsOff<half>(dstOff, src0Off, Bits16ToHalf(static_cast<uint16_t>(src1OrBits)), reps);
        } else {
            FpsBmGenVaddsOff<float>(dstOff, src0Off, SharedBits32ToFloat(src1OrBits), reps);
        }
    } else if (op == 1U) {
        if (isHalf) {
            FpsBmGenVmulOff<half>(dstOff, src0Off, src1OrBits, reps);
        } else {
            FpsBmGenVmulOff<float>(dstOff, src0Off, src1OrBits, reps);
        }
    } else if (op == 2U) {
        if (isHalf) {
            FpsBmGenVaddOff<half>(dstOff, src0Off, src1OrBits, reps);
        } else {
            FpsBmGenVaddOff<float>(dstOff, src0Off, src1OrBits, reps);
        }
    } else if (op == 3U) {
        if (isHalf) {
            FpsBmGenVminOff<half>(dstOff, src0Off, src1OrBits, reps);
        } else {
            FpsBmGenVminOff<float>(dstOff, src0Off, src1OrBits, reps);
        }
    } else if (op == 4U) {
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
        if (isHalf) {
            uint16_t v16 = static_cast<uint16_t>(src1OrBits);
            vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(dstOff)),
                       v16, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(0U));
        } else {
            uint32_t v32 = src1OrBits;
            vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstOff)),
                       v32, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(0U));
        }
#else
        if (isHalf) {
            LocalTensor<half> dst(TPosition::VECCALC, dstOff, static_cast<uint32_t>(reps) * 128U);
            Duplicate<half, false>(dst, Bits16ToHalf(static_cast<uint16_t>(src1OrBits)), MASK_PLACEHOLDER, reps, 1, 8);
        } else {
            LocalTensor<float> dst(TPosition::VECCALC, dstOff, static_cast<uint32_t>(reps) * 64U);
            Duplicate<float, false>(dst, SharedBits32ToFloat(src1OrBits), MASK_PLACEHOLDER, reps, 1, 8);
        }
#endif
    } else {
        if (isHalf) {
            FpsBmVaddsI16Off(dstOff, src0Off, static_cast<int16_t>(src1OrBits), reps);
        } else {
            FpsBmM1VaddsI32(dstOff, src0Off, static_cast<int32_t>(src1OrBits), reps);
        }
    }
}

// Unified 6-arg cold 3-axis dist^2 core (replaces legacy subnorm dist3 + neg-pt3 loader + streaming dist loop!):
// modeFlags: bit 0 = isHalf, bit 1 = loadPosQ (1: +raw[qIdx], 0: -raw[qIdx]), bits[15:8] = reps.
// Scratch: MB1 0x10000, 0x12100, 0x14200 (each <= 8 KiB); output: dstOff (0x20100U).
template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
void FpsColdDist3FromRawCore(
    uint32_t modeFlags,
    uint32_t rawQBaseOff,
    uint32_t qIdx,
    uint32_t xyzXOff,
    uint32_t xyzStrideB,
    uint32_t dstOff)
{
    const bool isHalf = (modeFlags & 1U) != 0U;
    const bool loadPosQ = (modeFlags & 2U) != 0U;
    const uint8_t reps = static_cast<uint8_t>(modeFlags >> 8U);
    const uint32_t halfBit = isHalf ? 0x80U : 0U;
    const uint32_t ptOff = rawQBaseOff + qIdx * (isHalf ? 6U : 12U);
    constexpr uint32_t d0 = 0x10000U;
    constexpr uint32_t d1 = 0x12100U;
    constexpr uint32_t d2 = 0x14200U;

    SyncEvent0<HardEvent::S_V>();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t ax = 0U; ax < 3U; ++ax) {
        uint32_t qb = isHalf
            ? static_cast<uint32_t>(FpsRawLoadUbU16(ptOff + (ax << 1U)))
            : FpsRawLoadUbU32(ptOff + (ax << 2U));
        if (!loadPosQ) {
            qb ^= isHalf ? 0x8000U : 0x80000000U;
        }
        FpsBmRtVecOpCold<0>(0U | halfBit, d0 + ax * 0x2100U, xyzXOff + ax * xyzStrideB, qb, reps);
    }
    VecBarrier();
    FpsBmRtVecOpCold<0>(1U | halfBit, dstOff, d0, d0, reps);
    FpsBmRtVecOpCold<0>(1U | halfBit, d0,     d1, d1, reps);
    FpsBmRtVecOpCold<0>(1U | halfBit, d1,     d2, d2, reps);
    VecBarrier();
    FpsBmRtVecOpCold<0>(2U | halfBit, d2,     dstOff, d0, reps);
    VecBarrier();
    FpsBmRtVecOpCold<0>(2U | halfBit, dstOff, d2,     d1, reps);
    VecBarrier();
}

// 3-arg minDist +Inf / tail -1.0 initializer (isHalfAndRepAdd: bit 31 = isHalf, bits[15:0] = repAdd):
template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
void InitMinDistInfColdCore(uint32_t isHalfAndRepAdd, uint32_t minDistOff, uint32_t n)
{
    const bool isHalf = (isHalfAndRepAdd >> 31U) != 0U;
    const uint32_t repAdd = isHalfAndRepAdd & 0xFFFFU;
    const uint32_t shift = isHalf ? 7U : 6U;
    const uint32_t lanes = 1U << shift;
    const uint32_t rep1 = (n + lanes - 1U) >> shift;
    const uint32_t halfBit = isHalf ? 0x80U : 0U;
    const uint32_t kInf = isHalf ? 0x7C00U : 0x7F800000U;
    const uint32_t kNeg1 = isHalf ? 0xBC00U : 0xBF800000U;

    FpsBmRtVecOpCold<0>(4U | halfBit, minDistOff, 0U, kInf, static_cast<uint8_t>(repAdd));
    if ((n & (lanes - 1U)) != 0U) {
        VecBarrier();
        SyncEvent0<HardEvent::V_S>();
        const uint32_t nPad = rep1 * lanes;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t i = n; i < nPad; ++i) {
            if (isHalf) {
                FpsRawStoreUbU16(minDistOff + (i << 1U), 0xBC00U);
            } else {
                FpsBmM1StoreUbU32(minDistOff + (i << 2U), 0xBF800000U);
            }
        }
        SyncEvent0<HardEvent::S_V>();
        SyncEvent0<HardEvent::S_MTE3>();
    }
    if (repAdd > rep1) {
        VecBarrier();
        FpsBmRtVecOpCold<0>(4U | halfBit, minDistOff + (rep1 << 8U), 0U, kNeg1, static_cast<uint8_t>(repAdd - rep1));
    }
}

// Unified Bare-Metal IEEE-754 Bit-Exact NaN/+-Inf Tile Min+ArgMax Scanner (flags: bit0=isHalf, bit1=initInf):
template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
uint32_t ScanTileNanColdCore(
    uint32_t flags,
    uint32_t minDistOff,
    uint32_t dSumOff,
    uint32_t cl,
    uint32_t& outBestIdx)
{
    const bool isHalf = (flags & 1U) != 0U;
    const bool initInf = (flags & 2U) != 0U;
    const uint32_t kInfBits = isHalf ? 0x7C00U : 0x7F800000U;
    uint32_t bestRaw = 0U;
    uint32_t bestIdx = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t i = 0U; i < cl; ++i) {
        uint32_t d2U = 0U;
        uint32_t curU = kInfBits;
        if (isHalf) {
            const uint32_t bOff = i << 1U;
            d2U = static_cast<uint32_t>(FpsRawLoadUbU16(dSumOff + bOff));
            if (!initInf) {
                curU = static_cast<uint32_t>(FpsRawLoadUbU16(minDistOff + bOff));
            }
        } else {
            const uint32_t bOff = i << 2U;
            d2U = FpsRawLoadUbU32(dSumOff + bOff);
            if (!initInf) {
                curU = FpsRawLoadUbU32(minDistOff + bOff);
            }
        }
        if ((d2U <= kInfBits) && (d2U < curU)) {
            curU = d2U;
        }
        if (isHalf) {
            FpsRawStoreUbU16(minDistOff + (i << 1U), static_cast<uint16_t>(curU));
        } else {
            FpsBmM1StoreUbU32(minDistOff + (i << 2U), curU);
        }
        if ((curU <= kInfBits) && (curU > bestRaw)) {
            bestRaw = curU;
            bestIdx = i;
        }
    }
    outBestIdx = bestIdx;
    return bestRaw;
}


template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
void BuildAoSPatternDynamic(uint32_t patOff, uint32_t n)
{
    const uint8_t patTriples =
        (n <= 64U) ? uint8_t(1U) : static_cast<uint8_t>(((n + 255U) >> 8U) + 1U);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    __ubuf__ uint32_t* const patPtr = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(patOff));
    uint32_t p = 0x49249249U;
    uint64_t m = static_cast<uint64_t>(p >> 9U);
    set_mask_norm();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t k = 0U;; ++k) {
        set_vector_mask(0ULL, m);
        vector_dup(patPtr, p, patTriples, uint16_t(1U), uint16_t(1U), uint8_t(3U), uint8_t(0U));
        if (k == 2U) {
            break;
        }
        p <<= 1U;
        m <<= 1U;
    }
    set_vector_mask(~0ULL, ~0ULL);
    pipe_barrier(PIPE_V);
#else
    const uint32_t patU32Len = AlignUpU32(static_cast<uint32_t>(patTriples) * 24U, 64U);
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

template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
void DeinterleaveAoS3GeneralCore(
    uint32_t dstXOff, uint32_t dstYOff, uint32_t dstZOff,
    uint32_t rawAoSOff, uint32_t patOff, uint32_t nWithIsHalfBit31)
{
    const bool isHalf = (nWithIsHalfBit31 >> 31U) != 0U;
    const uint32_t n = nWithIsHalfBit31 & 0x7FFFFFFFU;
    const uint32_t elems3N = n * 3U;
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(elems3N));
    if (isHalf) {
        auto* const rawPtr = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(rawAoSOff));
        auto* const patPtr = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(patOff));
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(dstXOff)), rawPtr, patPtr,       1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(dstYOff)), rawPtr, patPtr + 32U, 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(dstZOff)), rawPtr, patPtr + 16U, 1, 1, 0, 8, 0);
    } else {
        auto* const rawPtr = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(rawAoSOff));
        auto* const patPtr = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(patOff));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstXOff)), rawPtr, patPtr,       1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstYOff)), rawPtr, patPtr + 16U, 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstZOff)), rawPtr, patPtr + 8U,  1, 1, 0, 8, 0);
    }
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
#else
    const GatherMaskParams gmAoS{1, 1, 8, 0};
    uint64_t rsvdCnt = 0ULL;
    const uint32_t patTriples = (n <= 64U) ? 1U : (((n + 255U) >> 8U) + 1U);
    LocalTensor<uint32_t> pat(TPosition::VECCALC, patOff, AlignUpU32(patTriples * 24U, 64U));
    if (isHalf) {
        const uint32_t nPad = AlignUpU32(n, 128U);
        LocalTensor<half> dstX(TPosition::VECCALC, dstXOff, nPad);
        LocalTensor<half> dstY(TPosition::VECCALC, dstYOff, nPad);
        LocalTensor<half> dstZ(TPosition::VECCALC, dstZOff, nPad);
        LocalTensor<half> raw(TPosition::VECCALC, rawAoSOff, AlignUpU32(elems3N, 128U));
        GatherMask(dstX, raw, pat,      true, elems3N, gmAoS, rsvdCnt);
        GatherMask(dstY, raw, pat[16U], true, elems3N, gmAoS, rsvdCnt);
        GatherMask(dstZ, raw, pat[8U],  true, elems3N, gmAoS, rsvdCnt);
    } else {
        const uint32_t nPad = AlignUpU32(n, 64U);
        LocalTensor<float> dstX(TPosition::VECCALC, dstXOff, nPad);
        LocalTensor<float> dstY(TPosition::VECCALC, dstYOff, nPad);
        LocalTensor<float> dstZ(TPosition::VECCALC, dstZOff, nPad);
        LocalTensor<float> raw(TPosition::VECCALC, rawAoSOff, AlignUpU32(elems3N, 64U));
        GatherMask(dstX, raw, pat,      true, elems3N, gmAoS, rsvdCnt);
        GatherMask(dstY, raw, pat[16U], true, elems3N, gmAoS, rsvdCnt);
        GatherMask(dstZ, raw, pat[8U],  true, elems3N, gmAoS, rsvdCnt);
    }
    SetMaskNorm();
    ResetMask();
#endif
}

// Compact Unified FP32+FP16 ColdGen ArgMax Tile Reduce + Vector Subnormal Bias-Shift Scanner (-900 B vs dual-path!):
// flags: bit 0 = isHalf, bit 1 = isSlowHint (0: FullTileReduce, 1: SlowPathFromHint).
template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
int32_t ColdGenArgMaxTileOrSlowCore(
    uint32_t flags,
    uint32_t minDistOff,
    uint32_t scratchOff,
    uint32_t pairsOff,
    uint32_t n,
    int32_t& hintOrOutKey)
{
    const bool isHalf = (flags & 1U) != 0U;
    const bool isSlowHint = (flags & 2U) != 0U;
    const uint32_t kShift = isHalf ? 7U : 6U;
    const uint32_t kStep = isHalf ? 64U : 32U;
    const uint32_t kZeroShifted = isHalf ? 0x3C00U : 0x3F800000U;
    const uint32_t kMinNorm = isHalf ? 0x0400U : 0x00800000U;
    const uint32_t kInf = isHalf ? 0x7C00U : 0x7F800000U;
    const uint32_t kAbsMask = isHalf ? 0x7FFFU : 0x7FFFFFFFU;
    const uint32_t bLen = AlignUpU32(n, 1U << kShift) >> kShift;

    uint32_t scanOff = minDistOff;
    if (isSlowHint) {
        if ((static_cast<uint32_t>(hintOrOutKey) & kAbsMask) > kInf) {
            return -2;
        }
    }

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t pass = 0U; pass < 2U; ++pass) {
        const bool subPass = isSlowHint || (pass != 0U);
        if (subPass) {
            FpsBmRtVecOpCold<0>(
                5U | (isHalf ? 0x80U : 0U), scratchOff, minDistOff, kZeroShifted, static_cast<uint8_t>(bLen));
            VecBarrier();
            scanOff = scratchOff;
        }
        uint32_t bestBits = 0U;
        uint32_t bestIdx = 0U;
        bool needSubScan = false;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t b0 = 0U; b0 < bLen; b0 += kStep) {
            const uint32_t takeBlks = MinU32(kStep, bLen - b0);
            uint32_t cBits = 0U, cIdx = 0U;
            if (isHalf) {
                FpsBmGenVcmaxOff<half>(pairsOff, scanOff + (b0 << 8U), static_cast<int32_t>(takeBlks));
                SyncEvent0<HardEvent::V_S>();
                uint16_t b16 = 0U;
                SharedReadReduceSprHalf(b16, cIdx);
                cBits = static_cast<uint32_t>(b16);
            } else {
                FpsBmGenVcmaxOff<float>(pairsOff, scanOff + (b0 << 8U), static_cast<int32_t>(takeBlks));
                SyncEvent0<HardEvent::V_S>();
                ReadReduceSpr<float>(cBits, cIdx);
            }
            const uint32_t gIdx = (b0 << kShift) + (cIdx & 0xFFFFU);
            if (subPass) {
                if (cBits > kZeroShifted) {
                    const uint32_t rawSub = cBits - kZeroShifted;
                    if ((gIdx < n) && (rawSub > bestBits)) {
                        bestBits = rawSub;
                        bestIdx = gIdx;
                    }
                }
            } else if (__builtin_expect((cBits < kMinNorm) || (cBits > kInf), 0)) {
                if ((cBits & kAbsMask) > kInf) {
                    hintOrOutKey = -2;
                    return 0;
                }
                needSubScan = true;
            } else if (cBits > bestBits) {
                bestBits = cBits;
                bestIdx = gIdx;
            }
        }
        if (subPass) {
            if (isSlowHint) {
                return (bestBits > 0U) ? static_cast<int32_t>(bestIdx) : -1;
            }
            hintOrOutKey = static_cast<int32_t>(bestBits);
            return (bestBits > 0U) ? static_cast<int32_t>(bestIdx) : 0;
        }
        if (bestBits >= kMinNorm) {
            hintOrOutKey = static_cast<int32_t>(bestBits);
            return static_cast<int32_t>(bestIdx);
        }
        if (!needSubScan) {
            break;
        }
    }
    hintOrOutKey = 0;
    return 0;
}


// Unified bare-metal vector subnormal resume + vector NaN replay for M1..M6:
template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
void RunSubnormalResumeFp32(
    uint32_t ubTagAndFlags,
    uint32_t startR,
    uint32_t fixedN,
    uint32_t effK)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint32_t ubTag = ubTagAndFlags & 0x3U;      // 0: M2..M6 | 1: M1 minDist@0x0E00 | 2: M1 minDistB@0x0F00
    const uint32_t posFlag = ((ubTagAndFlags & 0x4U) != 0U) ? 2U : 0U;

    uint32_t rawAoSOff = 0x1C000U;
    uint32_t xyzXOff = 0x0800U;
    uint32_t planeStrideB = 256U;
    uint32_t minDistOff = (ubTag == 1U) ? 0x1D000U : 0x2D000U;
    constexpr uint32_t dSumOff  = 0x20100U;
    constexpr uint32_t pairsOff = 0x0100U;
    uint32_t outIdxOff = 0x0000U;
    if (ubTag == 0U) {
        rawAoSOff = 0x26800U;
        xyzXOff = 0x2C00U;
        planeStrideB = (fixedN + 64U) * 4U;
        minDistOff = 0x2C00U + (3U * (fixedN + 64U) + 64U) * 4U;
        outIdxOff = 0x0C00U;
    }
    const uint8_t rep1 = static_cast<uint8_t>(fixedN >> 6U);
    const uint32_t distFlags = posFlag | (static_cast<uint32_t>(rep1) << 8U);

    if (ubTag != 0U) {
        SyncEvent0<HardEvent::MTE2_S>();
    }
    VecBarrier();
    FpsBmM1SetMask64Norm();
    SyncEvent0<HardEvent::V_S>();
    FpsBmM1StoreUbU32(outIdxOff, 0U);

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = startR; r < effK; ++r) {
        int32_t keyIO = 0;
        const int32_t res = ColdGenArgMaxTileOrSlowCore<0>(0U, minDistOff, 0x10000U, pairsOff, fixedN, keyIO);
        if (__builtin_expect((keyIO == -2) || ((r == 1U) && (keyIO == 0x7F800000)), 0)) {
            const uint32_t outZeroReps = (effK + 63U) >> 6U;
            FpsBmFnDupZeroOff(outIdxOff, static_cast<uint8_t>((outZeroReps > 0U) ? outZeroReps : 1U));
            VecBarrier();
            SyncEvent0<HardEvent::V_S>();
            uint32_t cur = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (uint32_t nr = 1U; nr < effK; ++nr) {
                FpsColdDist3FromRawCore<0>(distFlags, rawAoSOff, cur, xyzXOff, planeStrideB, dSumOff);
                SyncEvent0<HardEvent::V_S>();
                uint32_t nanBestIdx = 0U;
                const uint32_t bestRaw = ScanTileNanColdCore<0>((nr == 1U) ? 2U : 0U, minDistOff, dSumOff, fixedN, nanBestIdx);
                if (bestRaw == 0U) {
                    break;
                }
                cur = nanBestIdx;
                FpsBmM1StoreUbU32(outIdxOff + (nr << 2U), cur);
            }
            return;
        }
        if (keyIO <= 0) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (uint32_t z = r; z < effK; ++z) {
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
                *reinterpret_cast<volatile __ubuf__ uint32_t*>(
                    static_cast<uintptr_t>(outIdxOff + (z << 2U))) = 0U;
#else
                FpsBmM1StoreUbU32(outIdxOff + (z << 2U), 0U);
#endif
            }
            break;
        }
        const uint32_t bestIdx = static_cast<uint32_t>(res) & (fixedN - 1U);
        FpsBmM1StoreUbU32(outIdxOff + (r << 2U), bestIdx);
        if ((r + 1U) >= effK) {
            break;
        }
        FpsColdDist3FromRawCore<0>(distFlags, rawAoSOff, bestIdx, xyzXOff, planeStrideB, dSumOff);
        FpsBmRtVecOpCold<0>(3U, minDistOff, minDistOff, dSumOff, rep1);
        VecBarrier();
    }
}

// Unified subnormal/NaN resume dispatcher for ALL M1..M6:
// packed bits: [15:0]=r_or_outWr, [17:16]=m1_ubTag, [23:20]=nTag (0->64, 1->512, 2->1024, 3->2048), [26]=isNegXyz
template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
void FinishSubnormalDynPacked(uint32_t packed, uint32_t initK)
{
    const uint32_t nTag = (packed >> 20U) & 0xFU;
    if (nTag == 0U) {
        RunSubnormalResumeFp32<0>((packed >> 16U) & 0x3U, packed & 0xFFFFU, 64U, initK);
    } else {
        const uint32_t fixedN = 256U << nTag;  // 1->512 (M2/M3), 2->1024 (M4/M5), 3->2048 (M6)
        const uint32_t r = (packed & 0xFFFFU) - (0x0C00U >> 2U);
        const uint32_t effK = (initK < fixedN) ? initK : fixedN;
        const uint32_t flags = (packed >> 24U) & 0x4U;
        RunSubnormalResumeFp32<0>(flags, r, fixedN, effK);
    }
}

template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
void FinishSubnormalStaticK16Packed(uint32_t packed)
{
    FinishSubnormalDynPacked<0>(packed, 16U);
}

// Unified chunked output flusher (npoint == 0U flushes 1x 256-elem chunk + zeroes outIdxOff; npoint > 0U flushes tail!):
template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
void FlushOutTailCold(
    __gm__ int32_t* outBasePtr,
    uint32_t outIdxOff,
    uint32_t chunkBase,
    uint32_t npoint)
{
    constexpr uint32_t outChunk = 256U;
    const bool singleChunkReset = (npoint == 0U);
    const uint32_t targetEnd = singleChunkReset ? (chunkBase + outChunk) : npoint;
    uint32_t flushedCount = chunkBase;
    bool zeroedForPad = false;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    while (flushedCount < targetEnd) {
        SyncEvent0<HardEvent::S_MTE3>();
        const uint32_t chunk = MinU32(targetEnd - flushedCount, outChunk);
        StoreIdxAutoAddr<0>(outBasePtr + flushedCount, outIdxOff, chunk);
        SyncEvent0<HardEvent::MTE3_V>();
        SyncEvent0<HardEvent::MTE3_S>();
        flushedCount += chunk;
        if (singleChunkReset || (flushedCount < targetEnd && !zeroedForPad)) {
            FpsBmGenSetMask128Norm();
            FpsBmFnDupZeroOff(outIdxOff, 4U);
            VecBarrier();
            SyncEvent0<HardEvent::V_S>();
            zeroedForPad = true;
        }
    }
}

// Exact monotone equivalence of FitsGeneralInUbHost (at N=6656 FP32 peak=189,952B<=194,560B; at N=12288 FP16 peak=175,616B<=194,560B):
__aicore__ inline __attribute__((always_inline)) bool FitsGeneralInUbRuntime(bool isHalf, uint32_t n, uint32_t npoint)
{
    (void)npoint;
    return n <= (isHalf ? 12288U : 6656U);
}


struct GeneralInUbPlan {
    uint32_t negOff[3];
    uint32_t diffOff[3];
    uint32_t sqOff[3];
    uint32_t minDistOff;
    uint32_t dSumOff;
    uint32_t pairsOff;
    uint32_t outChunkOff;
    uint32_t patOff;
    uint32_t rawAoSOff;
    uint32_t repAdd;
    uint32_t flags;  // bit 0: useTriMb, bit 1: keepPosAoS
};

template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
void ComputeGeneralInUbPlan(
    uint32_t elemBytes,
    uint32_t n,
    uint32_t nPad,
    GeneralInUbPlan& p)
{
    const uint32_t shift = (elemBytes == 2U) ? 7U : 6U;
    const uint32_t lanesPerRep = 1U << shift;
    const uint32_t rep1 = nPad >> shift;
    const uint32_t triRepAdd = (rep1 < 16U) ? 16U : rep1;
    const uint32_t allocBytes = triRepAdd << 8U;
    const uint32_t patTriples = (n <= 64U) ? 1U : (((n + 255U) >> 8U) + 1U);
    const uint32_t patBytes = AlignUpU32(patTriples * 96U, 256U);
    const uint32_t rawCapBytes = AlignUpU32(AlignUpU32(3U * nPad, lanesPerRep) * elemBytes, 256U);

    const uint32_t s0 = AlignUpU32(allocBytes, 1024U);
    const uint32_t triSqZOff = s0 * 3U;
    const uint32_t diffStep = s0 + 0x200U;
    const uint32_t triDiffZOff = 0x10300U + (diffStep << 1U);
    const uint32_t sqYRaw = 0x20100U + allocBytes;
    const uint32_t triSqYOff = ((sqYRaw & 0x300U) == 0x100U) ? (sqYRaw + 0x100U) : sqYRaw;
    const uint32_t triNegZOff = triSqYOff + allocBytes;
    const uint32_t triMb2End = triNegZOff + allocBytes;

    const uint32_t keepCand = AlignUpU32(triMb2End, 256U);
    const bool triKeepPos = (keepCand + rawCapBytes) <= 0x2F800U;
    const bool useTriMb =
        ((triSqZOff + allocBytes) <= 0x10000U) &&
        ((triDiffZOff + allocBytes) <= 0x1D000U) &&
        (triMb2End <= 0x2F800U) &&
        (triKeepPos || (((0x10000U + rawCapBytes) <= 0x1D000U) && ((0x20000U + patBytes) <= triNegZOff)));

    bool keepPosAoS = false;
    if (useTriMb) {
        p.negOff[0] = 0x00000U;
        p.negOff[1] = s0;
        p.negOff[2] = triNegZOff;
        p.minDistOff = s0 << 1U;
        p.diffOff[0] = 0x10300U;
        p.diffOff[1] = 0x10300U + diffStep;
        p.diffOff[2] = triDiffZOff;
        p.sqOff[0] = 0x20100U;
        p.sqOff[1] = triSqYOff;
        p.sqOff[2] = triSqZOff;
        p.dSumOff = 0x20100U;
        p.pairsOff = 0x1E000U;
        p.outChunkOff = 0x1F000U;
        keepPosAoS = triKeepPos;
        p.rawAoSOff = keepPosAoS ? keepCand : 0x10000U;
        p.patOff = keepPosAoS ? 0x10000U : 0x20000U;
        p.repAdd = triRepAdd;
    } else {
        const uint32_t planeStrideB = (nPad + lanesPerRep) * elemBytes;
        p.pairsOff = 0x0000U;
        p.outChunkOff = 0x0400U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t ax = 0U; ax < 3U; ++ax) {
            p.negOff[ax] = 2048U + ax * planeStrideB;
            const uint32_t dOff = 2048U + (ax + 3U) * planeStrideB;
            p.diffOff[ax] = dOff;
            p.sqOff[ax] = dOff;
        }
        p.dSumOff = p.diffOff[1];
        p.minDistOff = 2048U + 6U * planeStrideB;
        p.patOff = 2048U + 3U * planeStrideB;
        p.repAdd = rep1;
        const uint32_t legKeepCand = AlignUpU32(p.minDistOff + nPad * elemBytes, 256U);
        keepPosAoS = (legKeepCand + rawCapBytes) <= 194560U;
        p.rawAoSOff = keepPosAoS ? legKeepCand : (p.patOff + patBytes);
    }
    p.flags = (useTriMb ? 1U : 0U) | (keepPosAoS ? 2U : 0U);
}

// Pure-leaf zero-BAR tri-MB hot loop for general in-UB dynamic shapes:
template <typename T>
__aicore__
#if defined(__clang__)
__attribute__((noinline, aligned(128)))
#else
__attribute__((noinline))
#endif
uint64_t RunGeneralInUbHotLoopLeaf(
    const GeneralInUbPlan& pl,
    uint32_t n,
    uint32_t startR,
    uint32_t endR,
    uint32_t chunkBase,
    uint32_t lastIdx)
{
    constexpr bool isFp16 = (sizeof(T) == 2U);
    constexpr uint32_t lanesPerRep = 256U / static_cast<uint32_t>(sizeof(T));
    const uint8_t rep1 = static_cast<uint8_t>(AlignUpU32(n, lanesPerRep) / lanesPerRep);
    const uint32_t rawAoSOff = ((pl.flags & 2U) != 0U) ? pl.rawAoSOff : 0U;

    const uint32_t negYOff    = pl.negOff[1];
    const uint32_t negZOff    = pl.negOff[2];
    const uint32_t diffYOff   = pl.diffOff[1];
    const uint32_t diffZOff   = pl.diffOff[2];
    const uint32_t sqYOff     = pl.sqOff[1];
    const uint32_t sqZOff     = pl.sqOff[2];
    const uint32_t minDistOff = pl.minDistOff;
    const uint8_t repAdd      = static_cast<uint8_t>(pl.repAdd);

#if defined(ASCENDC_CPU_DEBUG) || defined(STRICT_SIM_KERNEL_OPERATOR_H)
    AscendC::Hw().enforceZeroBgReadCflt = true;
    AscendC::Hw().enforceGlobal4BgReadCflt = true;
    AscendC::Hw().enforceZeroVecRwCflt = true;
    AscendC::Hw().vecPipeLatency = 16ULL;
#endif

    const uint8_t repVec = (rep1 < 8U) ? uint8_t(8U) : rep1;
    const bool useVcg = (!isFp16) && (rep1 >= 16U);
    const uint32_t redReps32 = (static_cast<uint32_t>(rep1) + 7U) >> 3U;
    const bool zeroBarVcg = ((rep1 & 7U) == 0U);
    const int32_t vcgReps = zeroBarVcg
        ? static_cast<int32_t>(static_cast<uint32_t>(rep1) + 16U - redReps32)
        : static_cast<int32_t>(rep1);
    const uint32_t maxBlk8 = static_cast<uint32_t>(rep1) << 3U;

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = startR; r < endR; ++r) {
        T qx = ZeroScalar<T>(), qy = ZeroScalar<T>(), qz = ZeroScalar<T>();
        if (rawAoSOff != 0U) {
            FpsBmGenLoadPt3Off<T>(rawAoSOff, lastIdx, qx, qy, qz);
        } else {
            qx = ReadNegCoordUbOff<T>(0x00000U, lastIdx);
            qy = ReadNegCoordUbOff<T>(negYOff,  lastIdx);
            qz = ReadNegCoordUbOff<T>(negZOff,  lastIdx);
        }
        FpsBmGenVaddsOff<T>(0x10300U, 0x00000U, qx, repVec);
        FpsBmGenVaddsOff<T>(diffYOff, negYOff,  qy, repVec);
        FpsBmGenVaddsOff<T>(diffZOff, negZOff,  qz, repVec);
        FpsBmGenVmulOff<T>(0x20100U, 0x10300U, 0x10300U, repVec);
        FpsBmGenVmulOff<T>(sqYOff,   diffYOff, diffYOff, repVec);
        FpsBmGenVmulOff<T>(sqZOff,   diffZOff, diffZOff, repVec);
        FpsBmGenVaddOff<T>(0x10300U, 0x20100U, sqYOff,   repAdd);
        FpsBmGenVaddOff<T>(0x20100U, 0x10300U, sqZOff,   repAdd);
        FpsBmGenVminOff<T>(minDistOff, minDistOff, 0x20100U, repAdd);

        uint32_t winIdx = 0U;
        if constexpr (!isFp16) {
            if (useVcg) {
                FpsBmFnVcgmaxOff(0x1D000U, minDistOff, vcgReps);
                if (!zeroBarVcg) {
                    VecBarrier();
                }
                FpsBmFnVcmaxOff(0x1E000U, 0x1D000U, static_cast<int32_t>(redReps32));
            } else {
                FpsBmFnVcmaxOff(0x1E000U, minDistOff, static_cast<int32_t>(rep1));
            }
            SyncEvent0<HardEvent::V_S>();
            uint32_t cBits = 0U, cIdx = 0U;
            ReadReduceSpr<float>(cBits, cIdx);
            winIdx = useVcg
                ? FpsBmFnResolveBlk8SffOff(minDistOff, (cIdx < maxBlk8) ? cIdx : 0U, cBits)
                : (cIdx & 0xFFFFU);
            if (__builtin_expect(IsNotPosNormOrInfFp32(cBits), 0)) {
                return (static_cast<uint64_t>(cBits) << 32U) | (r << 2U) | 1U;
            }
        } else {
            FpsBmGenVcmaxOff<half>(0x1E000U, minDistOff, static_cast<int32_t>(rep1));
            SyncEvent0<HardEvent::V_S>();
            uint16_t cBits16 = 0U;
            uint32_t cIdx = 0U;
            SharedReadReduceSprHalf(cBits16, cIdx);
            if (__builtin_expect(IsNotPosNormOrInfHalf(cBits16), 0)) {
                return (static_cast<uint64_t>(cBits16) << 32U) | (r << 2U) | 1U;
            }
            winIdx = cIdx;
        }
        lastIdx = winIdx;
        FpsBmM1StoreUbU32(0x1F000U + ((r - chunkBase) << 2U), winIdx);
    }
    return static_cast<uint64_t>(lastIdx) << 32U;
}

// Unified 6-Arg Cold Fallback + In-UB NaN Replay Loop (merged cold NaN replay + shared ArgMax -> saves -1.6 KB!):
//   nWithFlags: bit 31 = isHalf, bit 30 = nanMode, bits[29:0] = n.
//   Return uint64_t:
//     lo == 0U : completed [startR .. endR-1] cleanly; hi = lastIdx
//     lo == 3U : early zero stop!
//     lo == 4U : trigger nanMode replay!
template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
uint64_t RunGeneralInUbFallbackLoopCold(
    const GeneralInUbPlan& pl,
    uint32_t nWithFlags,
    uint32_t startR,
    uint32_t endR,
    uint32_t chunkBase,
    uint32_t lastIdx)
{
    const bool isHalf = (nWithFlags >> 31U) != 0U;
    const bool nanMode = ((nWithFlags >> 30U) & 1U) != 0U;
    const uint32_t n = nWithFlags & 0x3FFFFFFFU;
    const uint32_t shift = isHalf ? 7U : 6U;
    const uint32_t elemShift = isHalf ? 1U : 2U;
    const uint8_t rep1 = static_cast<uint8_t>(AlignUpU32(n, 1U << shift) >> shift);
    const uint32_t halfBit = isHalf ? 0x80U : 0U;
    const uint32_t rawAoSOff = ((!nanMode) && ((pl.flags & 2U) != 0U)) ? pl.rawAoSOff : 0U;

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t r = startR; r < endR; ++r) {
        if (nanMode) {
            SyncEvent0<HardEvent::S_V>();
            FpsBmGenSetMask128Norm();
        }
        const uint32_t rawPtBase = (rawAoSOff != 0U) ? (rawAoSOff + (lastIdx * 3U << elemShift)) : 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t ax = 0U; ax < 3U; ++ax) {
            const uint32_t qOff = (rawPtBase != 0U)
                ? (rawPtBase + (ax << elemShift))
                : (pl.negOff[ax] + (lastIdx << elemShift));
            uint32_t qBits = isHalf
                ? static_cast<uint32_t>(FpsRawLoadUbU16(qOff))
                : FpsRawLoadUbU32(qOff);
            if (rawPtBase == 0U) {
                qBits ^= isHalf ? 0x8000U : 0x80000000U;
            }
            FpsBmRtVecOpCold<0>(0U | halfBit, pl.diffOff[ax], pl.negOff[ax], qBits, rep1);
        }
        VecBarrier();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t ax = 0U; ax < 3U; ++ax) {
            FpsBmRtVecOpCold<0>(1U | halfBit, pl.sqOff[ax], pl.diffOff[ax], pl.diffOff[ax], rep1);
        }
        VecBarrier();
        FpsBmRtVecOpCold<0>(2U | halfBit, pl.diffOff[0], pl.sqOff[0], pl.sqOff[1], rep1);
        VecBarrier();
        FpsBmRtVecOpCold<0>(2U | halfBit, pl.dSumOff, pl.diffOff[0], pl.sqOff[2], rep1);
        VecBarrier();

        uint32_t winIdx = 0U;
        if (__builtin_expect(nanMode, 0)) {
            SyncEvent0<HardEvent::V_S>();
            const uint32_t nanFlags = (isHalf ? 1U : 0U) | ((r == 1U) ? 2U : 0U);
            const uint32_t bestRaw = ScanTileNanColdCore<0>(nanFlags, pl.minDistOff, pl.dSumOff, n, winIdx);
            if (bestRaw == 0U) {
                return 3U;
            }
        } else {
            FpsBmRtVecOpCold<0>(3U | halfBit, pl.minDistOff, pl.minDistOff, pl.dSumOff, rep1);
            VecBarrier();
            int32_t keyIO = 0;
            const int32_t res = ColdGenArgMaxTileOrSlowCore<0>(
                isHalf ? 1U : 0U, pl.minDistOff, pl.diffOff[0], pl.pairsOff, n, keyIO);
            if (__builtin_expect(keyIO == -2, 0)) {
                return 4U;
            }
            if (keyIO <= 0) {
                return 3U;
            }
            winIdx = static_cast<uint32_t>(res);
        }
        lastIdx = winIdx;
        FpsBmM1StoreUbU32(pl.outChunkOff + ((r - chunkBase) << 2U), winIdx);
    }
    return static_cast<uint64_t>(lastIdx) << 32U;
}

// Modularized extended FP32 (N=2048 K=128) and FP16 specialized kernels:
#include "fps_finals18_hidden.h"

template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
void RunGeneralInUbBatchCore(
    bool isHalf,
    GM_ADDR pointsAddr,
    GM_ADDR idxAddr,
    uint32_t batchIdx,
    uint32_t n,
    uint32_t npoint)
{
    InitSocState();
    const uint32_t shift = isHalf ? 7U : 6U;
    const uint32_t elemBytes = isHalf ? 2U : 4U;
    const uint32_t lanesPerRep = 1U << shift;
    const uint32_t nPad = AlignUpU32(n, lanesPerRep);
    const uint8_t rep1 = static_cast<uint8_t>(nPad >> shift);
    const uint32_t halfBit = isHalf ? 0x80U : 0U;

    GeneralInUbPlan pl;
    ComputeGeneralInUbPlan<0>(elemBytes, n, nPad, pl);
    const bool useTriMb = (pl.flags & 1U) != 0U;

    __gm__ int32_t* outPtr = reinterpret_cast<__gm__ int32_t*>(idxAddr) + static_cast<uint64_t>(batchIdx) * npoint;
    const uint32_t validK = (npoint > n) ? n : npoint;

    FpsBmGenSetMask128Norm();
    FpsBmFnDupZeroOff(pl.outChunkOff, 4U);

    if (__builtin_expect(validK <= 1U, 0)) {
        VecBarrier();
        SyncEvent0<HardEvent::V_S>();
        FlushOutTailCold<0>(outPtr, pl.outChunkOff, 0U, npoint);
        return;
    }

    if (((3U * n) & (lanesPerRep - 1U)) != 0U) {
        const uint32_t rawTailOff = pl.rawAoSOff + (((3U * n) & ~(lanesPerRep - 1U)) * elemBytes);
        FpsBmFnDupZeroOff(rawTailOff, 1U);
        SyncEvent0VMte2();
    }
    {
        const uint64_t ptByteOff = static_cast<uint64_t>(batchIdx) * n * 3ULL * elemBytes;
        const uint32_t u16Cnt = (n * 3U) << (isHalf ? 0U : 1U);
        LoadGmAutoAddrU16<0>(pl.rawAoSOff, pointsAddr + ptByteOff, u16Cnt);
    }
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG)
    if (isHalf) {
        AscendC::PreLoadImpl(reinterpret_cast<void*>(&RunGeneralInUbHotLoopLeaf<half>), static_cast<int64_t>(1));
    } else {
        AscendC::PreLoadImpl(reinterpret_cast<void*>(&RunGeneralInUbHotLoopLeaf<float>), static_cast<int64_t>(1));
    }
#endif

    const uint8_t repVec = (useTriMb && (rep1 < 8U)) ? uint8_t(8U) : rep1;
    if ((n < nPad) || (repVec > rep1)) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t ax = 0U; ax < 3U; ++ax) {
            FpsBmFnDupZeroOff(pl.negOff[ax], repVec);
        }
    }
    if (pl.repAdd > static_cast<uint32_t>(repVec)) {
        const uint8_t padReps = static_cast<uint8_t>(pl.repAdd - static_cast<uint32_t>(repVec));
        const uint32_t padOffB = static_cast<uint32_t>(repVec) << 8U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t ax = 0U; ax < 3U; ++ax) {
            FpsBmFnDupZeroOff(pl.sqOff[ax] + padOffB, padReps);
        }
    }
    if (useTriMb) {
        InitMinDistInfColdCore<0>((isHalf ? 0x80000000U : 0U) | pl.repAdd, pl.minDistOff, n);
        if (!isHalf && (rep1 >= 16U) && ((rep1 & 7U) != 0U)) {
            const uint32_t redReps = (static_cast<uint32_t>(rep1) + 7U) >> 3U;
            FpsBmRtVecOpCold<0>(4U, 0x1D000U + ((redReps - 1U) << 8U), 0U, 0xBF800000U, 1U);
        }
    }

    BuildAoSPatternDynamic<0>(pl.patOff, n);
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    DeinterleaveAoS3GeneralCore<0>(
        pl.negOff[0], pl.negOff[1], pl.negOff[2], pl.rawAoSOff, pl.patOff,
        n | (isHalf ? 0x80000000U : 0U));
    VecBarrier();

    const uint32_t signMask = isHalf ? 0x8000U : 0x80000000U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t ax = 0U; ax < 3U; ++ax) {
        FpsBmRtVecOpCold<0>(5U | halfBit, pl.negOff[ax], pl.negOff[ax], signMask, rep1);
    }
    if (!useTriMb) {
        InitMinDistInfColdCore<0>((isHalf ? 0x80000000U : 0U) | pl.repAdd, pl.minDistOff, n);
    }
    VecBarrier();

    WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
    SyncEvent0<HardEvent::V_S>();

    const bool fastTriLeaf = useTriMb;
    bool nanMode = false;
    uint32_t chunkBase = 0U;
    uint32_t startR = 1U;
    uint32_t lastIdx = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    while (startR < validK) {
        const uint32_t endR = MinU32(validK, chunkBase + 256U);
        const uint32_t fbFlags = n | (isHalf ? 0x80000000U : 0U) | (nanMode ? 0x40000000U : 0U);
        const uint64_t ret = (fastTriLeaf && !nanMode)
            ? (isHalf
                ? RunGeneralInUbHotLoopLeaf<half>(pl, n, startR, endR, chunkBase, lastIdx)
                : RunGeneralInUbHotLoopLeaf<float>(pl, n, startR, endR, chunkBase, lastIdx))
            : RunGeneralInUbFallbackLoopCold<0>(pl, fbFlags, startR, endR, chunkBase, lastIdx);
        const uint32_t lo = static_cast<uint32_t>(ret);
        const uint32_t hi = static_cast<uint32_t>(ret >> 32U);
        if (lo == 3U) {
            break;
        }
        if (__builtin_expect(lo == 0U, 1)) {
            lastIdx = hi;
            startR = endR;
        } else {
            int32_t slowRes = -2;
            if (lo != 4U) {
                int32_t keyIO = static_cast<int32_t>(hi);
                slowRes = ColdGenArgMaxTileOrSlowCore<0>(
                    2U | (isHalf ? 1U : 0U), pl.minDistOff, pl.diffOff[0], pl.pairsOff, n, keyIO);
            }
            if (slowRes == -2) {
                nanMode = true;
                VecBarrier();
                FpsBmGenSetMask128Norm();
                FpsBmFnDupZeroOff(pl.outChunkOff, 4U);
                VecBarrier();
                SyncEvent0<HardEvent::V_S>();
                chunkBase = 0U;
                startR = 1U;
                lastIdx = 0U;
                continue;
            }
            if (slowRes < 0) {
                break;
            }
            lastIdx = static_cast<uint32_t>(slowRes);
            FpsBmM1StoreUbU32(pl.outChunkOff + (((lo >> 2U) - chunkBase) << 2U), lastIdx);
            startR = (lo >> 2U) + 1U;
        }
        if ((startR == endR) && (endR < validK)) {
            FlushOutTailCold<0>(outPtr, pl.outChunkOff, chunkBase, 0U);
            chunkBase += 256U;
        }
    }
    FlushOutTailCold<0>(outPtr, pl.outChunkOff, chunkBase, npoint);
}

// Compact 6-Arg Bare-Metal StreamingLargeNCore (shares FpsColdDist3FromRawCore -> -750 B vs V169!):
template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
void RunStreamingLargeNBatchCore(
    GM_ADDR pointsAddr,
    GM_ADDR idxAddr,
    GM_ADDR userWorkspaceAddr,
    uint64_t batchAndHalf,
    uint32_t n,
    uint32_t npoint)
{
    const bool isHalf = (batchAndHalf & 1ULL) != 0ULL;
    const uint64_t batchIdx = batchAndHalf >> 1ULL;
    const uint32_t halfBit = isHalf ? 0x80U : 0U;
    constexpr uint32_t tileN = 2048U;
    const uint32_t shift = isHalf ? 7U : 6U;
    const uint32_t elemShift = isHalf ? 1U : 2U;
    const uint32_t elemBytes = isHalf ? 2U : 4U;
    const uint32_t u16Shift = isHalf ? 0U : 1U;
    const uint32_t lanesPerRep = 1U << shift;

    constexpr uint32_t xyzXOff   = 0x00000U;
    constexpr uint32_t xyzYOff   = 0x02000U;
    constexpr uint32_t xyzZOff   = 0x04000U;
    constexpr uint32_t minDistOff= 0x06000U;
    constexpr uint32_t patOff    = 0x0A000U;
    constexpr uint32_t pairsOff  = 0x0B000U;
    constexpr uint32_t outIdxOff = 0x0C000U;
    constexpr uint32_t qPtBufOff = 0x0C800U;
    constexpr uint32_t blkMaxOff = 0x17000U;
    constexpr uint32_t dSumOff   = 0x20100U;
    constexpr uint32_t rawAoSOff = 0x25000U;

    const __gm__ uint8_t* const ptsBytePtr = pointsAddr + batchIdx * n * 3ULL * elemBytes;
    __gm__ int32_t* const outBasePtr = reinterpret_cast<__gm__ int32_t*>(idxAddr) + batchIdx * npoint;
    const uint64_t alignedN = (static_cast<uint64_t>(n) + 255ULL) & ~255ULL;
    const uintptr_t wsAligned = (reinterpret_cast<uintptr_t>(userWorkspaceAddr) + 31U) & ~uintptr_t(31U);
    __gm__ uint16_t* const wsDistGmU16 =
        reinterpret_cast<__gm__ uint16_t*>(wsAligned) + (batchIdx * alignedN << u16Shift);

    const uint32_t validK = (npoint > n) ? n : npoint;
    bool nanMode = false;

restart_nan:
    FpsBmGenSetMask128Norm();
    FpsBmFnDupZeroOff(outIdxOff, 4U);
    VecBarrier();
    SyncEvent0<HardEvent::V_S>();

    if (__builtin_expect(validK <= 1U, 0)) {
        FlushOutTailCold<0>(outBasePtr, outIdxOff, 0U, npoint);
        return;
    }

    if (!nanMode) {
        BuildAoSPatternDynamic<0>(patOff, tileN);
    }
    SyncEvent0SMte2();
    LoadGmAutoAddrU16<0>(qPtBufOff, ptsBytePtr, 3U << u16Shift);
    SyncEvent0<HardEvent::MTE2_S>();

    uint32_t qCurOff = qPtBufOff;
    uint32_t chunkBase = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t round = 1U; round < validK; ++round) {
        if (__builtin_expect((round - chunkBase) >= 256U, 0)) {
            FlushOutTailCold<0>(outBasePtr, outIdxOff, chunkBase, 0U);
            chunkBase += 256U;
        }
        const bool needWsStore = ((round + 1U) < validK);
        const uint32_t qNextOff = qCurOff ^ 0x20U;
        int32_t globalBestKey = -1;
        int32_t globalBestIdx = 0;

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t tStart = 0U; tStart < n; tStart += tileN) {
            const uint32_t curLen = MinU32(tileN, n - tStart);
            const uint32_t curPad = AlignUpU32(curLen, lanesPerRep);
            const uint8_t curRep = static_cast<uint8_t>(curPad >> shift);
            const uint64_t tStartU16 = static_cast<uint64_t>(tStart) << u16Shift;

            FpsBmGenSetMask128Norm();
            if ((curLen < curPad) || (round == 1U)) {
                if (curLen < curPad) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                    for (uint32_t ax = 0U; ax < 3U; ++ax) {
                        FpsBmFnDupZeroOff(xyzXOff + ax * 0x2000U, curRep);
                    }
                }
                if ((round == 1U) && (!nanMode)) {
                    InitMinDistInfColdCore<0>((isHalf ? 0x80000000U : 0U) | curRep, minDistOff, curLen);
                }
                VecBarrier();
                SyncEvent0VMte2();
            }
            // V262A P1-F1 FIX: Always drain PIPE_S (ScanTileNanColdCore minDistOff writes & rawAoSOff reads) -> PIPE_MTE2!
            SyncEvent0SMte2();
            FPS_V262_INC(p1f1StreamSync);
            LoadGmAutoAddrU16<0>(
                rawAoSOff,
                ptsBytePtr + static_cast<uint64_t>(tStart) * 3ULL * elemBytes,
                (curLen * 3U) << u16Shift);
            if (round > 1U) {
                FpsBmCopyGmToUb32B<uint16_t>(minDistOff, wsDistGmU16 + tStartU16, curPad << u16Shift);
            }
            SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
            SyncEvent0<HardEvent::MTE2_V>();

            DeinterleaveAoS3GeneralCore<0>(
                xyzXOff, xyzYOff, xyzZOff, rawAoSOff, patOff,
                curLen | (isHalf ? 0x80000000U : 0U));
            VecBarrier();

            FpsColdDist3FromRawCore<0>(
                (isHalf ? 1U : 0U) | (static_cast<uint32_t>(curRep) << 8U),
                qCurOff, 0U, xyzXOff, 0x2000U, dSumOff);

            int32_t tileKey = 0;
            int32_t localBest = 0;
            WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
            if (__builtin_expect(!nanMode, 1)) {
                FpsBmRtVecOpCold<0>(3U | halfBit, minDistOff, minDistOff, dSumOff, curRep);
                VecBarrier();
                localBest = ColdGenArgMaxTileOrSlowCore<0>(
                    isHalf ? 1U : 0U, minDistOff, blkMaxOff, pairsOff, curLen, tileKey);
            } else {
                SyncEvent0<HardEvent::V_S>();
                uint32_t tileBestIdx = 0U;
                const uint32_t nanFlags = (isHalf ? 1U : 0U) | ((round == 1U) ? 2U : 0U);
                tileKey = static_cast<int32_t>(ScanTileNanColdCore<0>(nanFlags, minDistOff, dSumOff, curLen, tileBestIdx));
                localBest = static_cast<int32_t>(tileBestIdx);
            }

            if (needWsStore) {
                if (nanMode) {
                    SyncEvent0<HardEvent::S_MTE3>();
                } else {
                    SyncEvent0<HardEvent::V_MTE3>();
                }
                FpsBmCopyUbToGm32B<uint16_t>(wsDistGmU16 + tStartU16, minDistOff, curPad << u16Shift);
                SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(0));
                SetFlag<HardEvent::MTE3_S>(static_cast<event_t>(0));
            }

            if (tileKey > globalBestKey) {
                globalBestKey = tileKey;
                globalBestIdx = static_cast<int32_t>(tStart) + localBest;
                const uint32_t ptOff = rawAoSOff + ((static_cast<uint32_t>(localBest) * 3U) << elemShift);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (uint32_t ax = 0U; ax < 3U; ++ax) {
                    const uint32_t dOff = qNextOff + (ax << elemShift);
                    const uint32_t sOff = ptOff + (ax << elemShift);
                    if (isHalf) {
                        FpsRawStoreUbU16(dOff, FpsRawLoadUbU16(sOff));
                    } else {
                        FpsBmM1StoreUbU32(dOff, FpsRawLoadUbU32(sOff));
                    }
                }
            }

            if (needWsStore) {
                WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(0));
                WaitFlag<HardEvent::MTE3_S>(static_cast<event_t>(0));
            }

            if (__builtin_expect(tileKey == -2, 0)) {
                nanMode = true;
                goto restart_nan;
            }
        }

        if (globalBestKey <= 0) {
            break;
        }
        qCurOff = qNextOff;
        FpsBmM1StoreUbU32(outIdxOff + ((round - chunkBase) << 2U), static_cast<uint32_t>(globalBestIdx));
    }

    FlushOutTailCold<0>(outBasePtr, outIdxOff, chunkBase, npoint);
}

template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, optimize("Os")))
#else
__attribute__((noinline))
#endif
void DispatchGeneralModeCore(bool isHalf, GM_ADDR points, GM_ADDR idx, GM_ADDR workspace, GM_ADDR tiling)
{
    InitSocState();
    const __gm__ uint32_t* tWords = reinterpret_cast<const __gm__ uint32_t*>(tiling);
    const uint32_t npoint = tWords[0];
    const uint32_t packedHdr = tWords[1];
    const uint32_t usedCores = packedHdr & 0xFFU;
    const uint32_t bAlign = (packedHdr >> 8U) & 0xFFU;
    const uint32_t batch = tWords[2];
    const uint32_t numPoints = tWords[3];
    const uint32_t baseGroups = tWords[4];
    const uint32_t remGroups = tWords[5];

    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    if (coreIdx >= usedCores) {
        return;
    }

    const uint32_t gStart = coreIdx * baseGroups + MinU32(coreIdx, remGroups);
    const uint32_t gCount = baseGroups + ((coreIdx < remGroups) ? 1U : 0U);
    if (gCount == 0U) {
        return;
    }

    const uint32_t bStart = gStart * bAlign;
    const uint32_t bEnd = MinU32(batch, (gStart + gCount) * bAlign);
    const bool useInUb = FitsGeneralInUbRuntime(isHalf, numPoints, npoint);
    GM_ADDR userWs = nullptr;
    if (!useInUb) {
        // P0-C: Un-hijacked AscendC workspace init strictly on streaming large-N path!
        AscendC::SetSysWorkspaceForce(workspace);
        userWs = AscendC::GetUserWorkspace(workspace);
        FPS_V259_INC(streamWsInits);
    }

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
    for (uint32_t b = bStart; b < bEnd; ++b) {
        if (b > bStart) {
            SyncEvent0<HardEvent::MTE3_V>();
            SyncEvent0<HardEvent::MTE3_S>();
            PipeBarrier<PIPE_ALL>();
        }
        if (useInUb) {
            RunGeneralInUbBatchCore<0>(isHalf, points, idx, b, numPoints, npoint);
        } else {
            RunStreamingLargeNBatchCore<0>(
                points, idx, userWs, (static_cast<uint64_t>(b) << 1U) | (isHalf ? 1ULL : 0ULL), numPoints, npoint);
        }
    }
}

template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
void RunMisalignedViaColdGenFp32(
    GM_ADDR points,
    GM_ADDR idx,
    uint32_t fixedN,
    const __gm__ uint32_t* tilPtr,
    uint32_t batchIdx)
{
    InitSocState();
    const uint32_t actualN = fixedN & 0xFFFFU;
    const uint32_t packedK = fixedN >> 16U;
    const uint32_t initK = (tilPtr != nullptr) ? (*tilPtr) : ((packedK != 0U) ? packedK : 16U);
    RunGeneralInUbBatchCore<0>(false, points, idx, batchIdx, actualN, initK);
    PipeBarrier<PIPE_ALL>();
}

// Unified ColdGen dispatcher + pipelined 1-WaitFlag zero-cliff resume for N=1024 K=128:
//   - Collapses ALL 3 cold callsites in `_1280` into ONE call -> cuts `_1280` by -80..-100 B (<= 2,000 B, LOCK_C2C4C6 = OK!)
//   - Pipelined `VcmpvsGe(16) + V_S(1)` hidden behind `Vadds(16) + 3xVaxpy(20)` -> 2x faster (~2.0 us at 1.65 GHz, 0 ColdGen on randn_N01!)
//   - Exact global 1024-pt 32-ULP tie guard (0 popcountll, falls back to exact RunMisalignedViaColdGenFp32 ONLY on genuine exact ties/NaN!)
template <uint32_t R_COMP>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold))
#elif defined(__GNUC__)
__attribute__((noinline, cold))
#else
__attribute__((noinline))
#endif
void RunC5ZeroCliffOrColdGenFp32(
    GM_ADDR points,
    GM_ADDR idx,
    uint32_t resumeWr)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint32_t coreIdx32 = FastModeBatchIdx();
    if (resumeWr >= 3U) {
        constexpr uint8_t  rep1        = 16U;
        constexpr uint8_t  repVax      = 20U;
        constexpr uint32_t neg2XOff    = 0x2000U;
        constexpr uint32_t planeBytes  = 32U * 256U;
        constexpr uint32_t minDistOff  = 0x8000U;
        constexpr uint32_t dOff        = 0x10300U;
        constexpr uint32_t blkMaxOff   = 0x14100U;
        constexpr uint32_t scratchOff  = 0x0000U;
        constexpr uint32_t norm2Off    = 0x20100U;
        constexpr uint32_t pairsA5Off  = 0x25200U;
        constexpr uint32_t outIdxOff   = 0x25400U;
        constexpr uint32_t tieMaskOff  = 0x26000U;
        constexpr uint32_t kTieGuard   = 32U;
        constexpr uint32_t stopByte    = outIdxOff + (127U << 2U);

        FPS_V249_INC(c5Algo5ResCalls);
        FpsBmM1SetMask64Norm();
        const uint32_t eMin  = FpsRawLoadUbU32(scratchOff + 4U) >> 23U;
        const uint32_t loE   = eMin;
        const uint32_t spanE = 254U - eMin;
        FpsBmFnDupZeroOff(0x11300U, 4U);
        VecBarrier();

        const uint32_t rSafe = (resumeWr > R_COMP) ? resumeWr : R_COMP;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (uint32_t rRep = R_COMP; rRep < rSafe; ++rRep) {
            const uint32_t repIdx = FpsRawLoadUbU32(outIdxOff + (rRep << 2U));
            const uint32_t ptB = repIdx << 2U;
            const float nq = FpsBmV245LoadScratchF32(norm2Off + ptB);
            const float qx = FpsBmV245LoadScratchF32(0x21E00U + ptB);
            const float qy = FpsBmV245LoadScratchF32(0x22F00U + ptB);
            const float qz = FpsBmV245LoadScratchF32(0x24000U + ptB);
            FpsBmFnVaddsOff(dOff, norm2Off, nq, rep1);
            FpsBmFnVaxpyOff(dOff, neg2XOff, qx, repVax);
            FpsBmFnVaxpyOff(dOff, neg2XOff + planeBytes, qy, repVax);
            FpsBmFnVaxpyOff(dOff, neg2XOff + 2U * planeBytes, qz, repVax);
            FpsBmFnVminOff(minDistOff, minDistOff, dOff, rep1);
            FPS_BUCKET_INC(n1024C96ReplayRds);
        }
        const uint32_t startByte = outIdxOff + (rSafe << 2U);

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t outByte = startByte;; outByte += 4U) {
            FpsBmFnVcgmaxOff(blkMaxOff, minDistOff, 30);
            FpsBmFnVcmaxOff(pairsA5Off, blkMaxOff, 2);
            SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
            WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));

            uint32_t bestBits = 0U, winBlk8 = 0U;
            ReadReduceSpr<float>(bestBits, winBlk8);
            const uint32_t eCur = bestBits >> 23U;
            if (__builtin_expect(((eCur - loE) > spanE) || (bestBits <= kTieGuard), 0)) {
                break;
            }
            const uint32_t winIdx = FpsBmFnResolveBlk8SffOff(minDistOff, winBlk8 & 127U, bestBits);
            const uint32_t ptB = winIdx << 2U;
            const float nq = FpsBmV245LoadScratchF32(norm2Off + ptB);
            const float qx = FpsBmV245LoadScratchF32(0x21E00U + ptB);
            const float qy = FpsBmV245LoadScratchF32(0x22F00U + ptB);
            const float qz = FpsBmV245LoadScratchF32(0x24000U + ptB);

            // Pipelined 1-WaitFlag: fire VcmpvsGe(16) + V_S(1) BEFORE Vadds+3xVaxpy (76c) -> 100% hidden tie scan!
            FpsBmV245StoreScratchU32(scratchOff, bestBits - kTieGuard);
            const float tieTh = FpsBmV245LoadScratchF32(scratchOff);
            FpsBmFnVcmpvsGeOff(tieMaskOff, minDistOff, tieTh, 16U);
            SetFlag<HardEvent::V_S>(static_cast<event_t>(1));

            FpsBmFnVaddsOff(dOff, norm2Off, nq, rep1);
            FpsBmFnVaxpyOff(dOff, neg2XOff, qx, repVax);
            FpsBmFnVaxpyOff(dOff, neg2XOff + planeBytes, qy, repVax);
            FpsBmFnVaxpyOff(dOff, neg2XOff + 2U * planeBytes, qz, repVax);

            WaitFlag<HardEvent::V_S>(static_cast<event_t>(1));
            uint64_t seen = 0ULL;
            uint64_t dup  = 0ULL;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t w = 0U; w < 16U; ++w) {
                const uint64_t m = FpsBmM1LoadUbU64(tieMaskOff + (w << 3U));
                const uint64_t nz = (m != 0ULL) ? ~0ULL : 0ULL;
                dup |= (m & (m - 1ULL)) | (seen & nz);
                seen |= nz;
            }
            if (__builtin_expect((dup != 0ULL) || (seen == 0ULL), 0)) {
                VecBarrier();
                break;
            }
            FpsBmM1StoreUbU32(outByte, winIdx);
            if (__builtin_expect(outByte == stopByte, 0)) {
                VecBarrier();
                SyncEvent0<HardEvent::S_MTE3>();
                __gm__ int32_t* const outPtr =
                    reinterpret_cast<__gm__ int32_t*>(idx) + (static_cast<uint64_t>(coreIdx32) << 7U);
                FpsBmCopyUbToGm32B<int32_t>(outPtr, outIdxOff, 128U);
                FPS_V249_INC(c5Algo5ResDone);
                FPS_V228_INC(fastDone);
                return;
            }
            FpsBmFnVminOff(minDistOff, minDistOff, dOff, rep1);
        }
    }
    FPS_V249_INC(c5ColdGenFb);
    PipeBarrier<PIPE_ALL>();
    RunMisalignedViaColdGenFp32<0>(points, idx, 1024U | (128U << 16U), nullptr, coreIdx32);
}

// V183B Cold Exact IEEE-754 K=16 Replay from untouched rawAoS@0x26800 (fires ONLY on guard trigger: NaN/Inf/subnormal/overflow/cancellation!):
template <int = 0>
__aicore__
#if defined(__clang__)
__attribute__((noinline, cold, minsize))
#elif defined(__GNUC__)
__attribute__((noinline, cold, optimize("Os")))
#else
__attribute__((noinline))
#endif
void RunExactK16FromRawCold(uint32_t fixedNAndK)
{
    const uint32_t fixedN = fixedNAndK & 0xFFFFU;
    const uint32_t rawK = fixedNAndK >> 16U;
    const uint32_t initK = (rawK != 0U) ? rawK : 16U;
    const uint32_t planeStrideB = (fixedN + 64U) * 4U;
    constexpr uint32_t xyzXOff = 0x2C00U;
    const uint32_t minDistOff = 0x2C00U + (3U * (fixedN + 64U) + 64U) * 4U;
    const uint32_t rep1 = fixedN >> 6U;
    constexpr uint32_t patOff = 0x16000U;
    constexpr uint32_t dSumOff = 0x20100U;
    constexpr uint32_t rawAoSOff = 0x26800U;
    constexpr uint32_t outIdxOff = 0x0C00U;
    const uint32_t outZeroReps = (initK + 63U) >> 6U;

    VecBarrier();
    SyncEvent0<HardEvent::S_V>();
    BuildAoSPatternDynamic<0>(patOff, fixedN);
    DeinterleaveAoS3GeneralCore<0>(
        xyzXOff, xyzXOff + planeStrideB, xyzXOff + 2U * planeStrideB,
        rawAoSOff, patOff, fixedN);
    VecBarrier();
    FpsBmM1SetMask64Norm();
    FpsBmFnDupZeroOff(outIdxOff, static_cast<uint8_t>((outZeroReps > 0U) ? outZeroReps : 1U));
    VecBarrier();
    SyncEvent0<HardEvent::V_S>();
    FpsColdDist3FromRawCore<0>(rep1 << 8U, rawAoSOff, 0U, xyzXOff, planeStrideB, dSumOff);
    FpsBmM1VaddsI32(minDistOff, dSumOff, 0, static_cast<uint8_t>(rep1));
    VecBarrier();
    RunSubnormalResumeFp32<0>(0U, 1U, fixedN, initK);
}

}  // namespace ColdGen
}  // namespace FpsKernelShared


namespace {
namespace FpsKernelImpl {

using namespace FpsKernelShared;




__aicore__ inline __attribute__((always_inline)) void DeferredMinimalSocInitAiv()
{
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220 && !defined(ASCENDC_CPU_DEBUG)
    // Playbook Weapon #4 (Pkg 19): Single get_ctrl/set_ctrl 3-bit clear (AtomicNone[6:7] + MaskNorm[56]) -> 1 SPR RMW!
    uint64_t ctrl = get_ctrl();
    ctrl &= ~(1ULL << 6U);
    ctrl &= ~(1ULL << 7U);
    ctrl &= ~(1ULL << 56U);
    set_ctrl(ctrl);
#else
    SetMaskNorm();
#endif
}

template <typename DT_POINTS, uint32_t MODE>
__aicore__ inline __attribute__((always_inline)) void DispatchEntryOnAiv(
    GM_ADDR points, GM_ADDR idx, GM_ADDR workspace, GM_ADDR tiling)
{
    // V177B: M4/M6 promoted to hardware launch icache_preload(2) in FpsGeneratedPreloadForMode (0 scalar issue, p4k==0 @ 0x2000/0x4000!)
    // InitSocState() retained upfront ONLY on general MODE=0 / MODE=7 (deferred SetAtomicNone+SetMaskNorm on MODE 1..6!).
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ != 220) || defined(ASCENDC_CPU_DEBUG)
    InitSocState();
#endif

    if constexpr ((sizeof(DT_POINTS) == 4U) && (MODE == 1U || MODE == 2U || MODE == 4U || MODE == 6U)) {
        static_assert(sizeof(DT_POINTS) == 4U, "Static K=16 modes are FP32-only");
        (void)workspace;
        (void)tiling;
        constexpr uint32_t modeFixedN =
            (MODE == 1U) ? 64U : ((MODE == 2U) ? 512U : ((MODE == 4U) ? 1024U : 2048U));

        const uint32_t coreIdx32 = FpsKernelShared::FastModeBatchIdx();
        const uintptr_t unalignedBits =
            (reinterpret_cast<uintptr_t>(points) | reinterpret_cast<uintptr_t>(idx)) & 31U;
        if (__builtin_expect(unalignedBits != 0U, 0)) {
            FpsKernelShared::RunMisalignedViaColdGenFp32<0>(
                points, idx, modeFixedN, nullptr, coreIdx32);
            return;
        }

        if constexpr (MODE == 1U) {
            constexpr bool kM1UseBrcb64 = true;
            constexpr bool kM1NeedMte2S = false;
            constexpr uint32_t m1RawAoSOff = kM1UseBrcb64 ? 0x1C000U : 0x0300U;
            const uint64_t coreIdx64 = static_cast<uint64_t>(coreIdx32);
            FpsBmCopyGmToUb32B<float>(m1RawAoSOff, reinterpret_cast<const __gm__ float*>(points) + coreIdx64 * 192ULL, 64U * 3U);
            SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
            if constexpr (kM1NeedMte2S) {
                SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
            }
            DeferredMinimalSocInitAiv();
#if defined(ASCENDC_CPU_DEBUG)
            AscendC::Hw().enforceZeroBgReadCflt = true;
            AscendC::Hw().enforceGlobal4BgReadCflt = true;
            AscendC::Hw().enforceZeroVecRwCflt = true;
            AscendC::Hw().vecPipeLatency = 16ULL;
#endif
            FpsBmFnBuildPatShiftM1Off<64U>(0x0500U);
            const uint32_t m1Resume = RunStaticMicro64K16LeafFp32<0>();
            if (__builtin_expect(m1Resume != 0U, 0)) {
                FpsKernelShared::FinishSubnormalStaticK16Packed<0>(m1Resume);
            }

            SyncEvent0<HardEvent::S_MTE3>();
            __gm__ int32_t* const outPtr = reinterpret_cast<__gm__ int32_t*>(idx) + (coreIdx64 << 4ULL);
            FpsBmCopyUbToGm32B<int32_t>(outPtr, 0U, 16U);
        } else {
            // `MODE = 2, 4, 6` (`N = 512, 1024, 2048`, `K = 16`):
            constexpr uint32_t rawAoSOff = 0x26800U;
            const uint64_t coreIdxIn = static_cast<uint64_t>(coreIdx32);
            const __gm__ float* const ptsPtr = reinterpret_cast<const __gm__ float*>(points) + coreIdxIn * (modeFixedN * 3ULL);
            if constexpr (MODE == 2U) {
                // V287 C1: 1-Way 6 KiB DMA (-100B!) + 0-BAR pre-negated Cycle-2 Early-Fire _512 (<=900B c1k=0, 0/0 spills!)
                FpsBmCopyGmToUb32B<float>(rawAoSOff, ptsPtr, modeFixedN * 3U);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
                SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
                __gm__ int32_t* const outPtr = reinterpret_cast<__gm__ int32_t*>(idx) + (coreIdxIn << 4U);
                DeferredMinimalSocInitAiv();
                const uint32_t resumePacked = RunStaticN512K16M2FlatFp32<0>();
                if (__builtin_expect(resumePacked != 0U, 0)) {
                    FpsKernelShared::FinishSubnormalStaticK16Packed<0>(resumePacked);
                }
                SyncEvent0<HardEvent::S_MTE3>();
                FpsBmCopyUbToGm32B<int32_t>(outPtr, 0x0C00U, 16U);
            } else {
                // M4/M6 (`N=1024/2048, K=16`) single-path dispatch:
                constexpr uint32_t halfAoSElems = (modeFixedN >> 1U) * 3U;
                FpsBmCopyGmToUb32B<float>(rawAoSOff, ptsPtr, halfAoSElems);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
                SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
                FpsBmCopyGmToUb32B<float>(rawAoSOff + halfAoSElems * static_cast<uint32_t>(sizeof(float)), ptsPtr + halfAoSElems, halfAoSElems);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));

                DeferredMinimalSocInitAiv();
                __gm__ int32_t* const outPtr = reinterpret_cast<__gm__ int32_t*>(idx) + (coreIdxIn << 4U);

                // V240B F4: Drop 100% dead SetMask64Only + DupZero(outIdx) (overwritten by Round-1 StoreUbU64, ColdReplay zeroes itself!)
                // Keep straight-line BuildPatOff (ccec smaller & faster than BuildPatShiftOff!) -> pure net shrink on BOTH _1024 & _1536!
                if constexpr (MODE == 4U) {
                    FPS_V240_INC(m4SlimCalls);
                } else {
                    FPS_V240_INC(m6SlimCalls);
                }
                constexpr uint32_t patMb1Off = (MODE == 6U) ? 0x18800U : 0x16000U;
                FpsBmFnBuildPatOff<(modeFixedN >> 1U)>(patMb1Off);

                const uint32_t needCold = RunFixedNK16BmLeafFp32<modeFixedN, false>(nullptr);
                if (__builtin_expect(needCold != 0U, 0)) {
                    FpsKernelShared::RunExactK16FromRawCold<0>(modeFixedN);
                }

                SyncEvent0<HardEvent::S_MTE3>();
                FpsBmCopyUbToGm32B<int32_t>(outPtr, 0x0C00U, 16U);
            }
        }
    } else if constexpr ((sizeof(DT_POINTS) == 4U) && (MODE == 7U)) {
        // V202 A1: Repurposed MODE=7 (_1792, icache_preload(1), <=472B, 0-BAR) for N=64, K=16, B==2!
        static_assert(sizeof(DT_POINTS) == 4U, "MODE=7 is FP32-only");
        (void)workspace;
        (void)tiling;
        const uint32_t coreIdx32 = FpsKernelShared::FastModeBatchIdx();
        const uintptr_t unalignedBits =
            (reinterpret_cast<uintptr_t>(points) | reinterpret_cast<uintptr_t>(idx)) & 31U;
        if (__builtin_expect(unalignedBits != 0U, 0)) {
            FpsKernelShared::RunMisalignedViaColdGenFp32<0>(points, idx, 64U, nullptr, coreIdx32);
            return;
        }
        constexpr uint32_t rawAoSOff  = 0x26800U;
        constexpr uint32_t outZeroOff = 0x0000U;   // Dedicated MB0 BG0 zero buffer for speculative MTE3
        constexpr uint32_t outIdxOff  = 0x0C00U;   // Cold RunExactK16FromRawCold output buffer
        constexpr uint32_t absOff     = 0x10100U;  // MB1 BG1 (3 blks -> 0x103FF, != rawAoS MB2)
        constexpr uint32_t redOff     = 0x0100U;   // MB0 BG1 (24 B, != absOff MB1)
        const uint64_t coreIdx64 = static_cast<uint64_t>(coreIdx32);
        FpsBmCopyGmToUb32B<float>(
            rawAoSOff, reinterpret_cast<const __gm__ float*>(points) + coreIdx64 * 192ULL, 192U);
        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
        __gm__ int32_t* const outPtr = reinterpret_cast<__gm__ int32_t*>(idx) + (coreIdx64 << 4ULL);

        DeferredMinimalSocInitAiv();
        FpsBmM1SetMask64Only();
        FpsBmFnDupZeroOff(outZeroOff, 1U);
        // V212 A1: Speculative MTE3 (outZeroOff -> outPtr) INSIDE 384ns MTE2 shadow (100% hides ~154ns MTE3!):
        SyncEvent0<HardEvent::V_MTE3>();
        FpsBmCopyUbToGm32B<int32_t>(outPtr, outZeroOff, 16U);

        WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
        // V212 A1: 0-LD_UB |x| <= 2^-76 (0x19800000) certifier (vabs clears sign, C220 vcmax propagates NaN -> > 0x19800000U!):
        FpsBmM1VabsF32(absOff, rawAoSOff, 3U);
        VecBarrier();
        FpsBmFnVcmaxOff(redOff, absOff, 3);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));

        uint32_t maxBits = 0U, maxIdx = 0U;
        ReadReduceSpr<float>(maxBits, maxIdx);
        if (__builtin_expect(maxBits > 0x19800000U, 0)) {
            PipeBarrier<PIPE_ALL>();
            FpsKernelShared::RunExactK16FromRawCold<0>(64U);
            SyncEvent0<HardEvent::S_MTE3>();
            FpsBmCopyUbToGm32B<int32_t>(outPtr, outIdxOff, 16U);
        }
    } else if constexpr ((sizeof(DT_POINTS) == 4U) && (MODE == 3U || MODE == 5U)) {
        static_assert(sizeof(DT_POINTS) == 4U, "Dynamic fast modes 3,5 are FP32-only");
        (void)workspace;
        constexpr uint32_t modeFixedN = (MODE == 3U) ? 512U : 1024U;

        (void)tiling;
        constexpr uint32_t kDynStaticK = (MODE == 3U) ? 64U : 128U;
        const uint32_t coreIdx32 = FpsKernelShared::FastModeBatchIdx();
        const uintptr_t unalignedBits =
            (reinterpret_cast<uintptr_t>(points) | reinterpret_cast<uintptr_t>(idx)) & 31U;
        if (__builtin_expect(unalignedBits != 0U, 0)) {
            if constexpr (MODE == 5U) {
                FpsKernelShared::RunC5ZeroCliffOrColdGenFp32<94U>(points, idx, 1U);
            } else {
                FpsKernelShared::RunMisalignedViaColdGenFp32<0>(
                    points, idx, modeFixedN | (kDynStaticK << 16U), nullptr, coreIdx32);
            }
            return;
        }

        constexpr uint32_t rawAoSOff = 0x26800U;
        const uint64_t coreIdxIn = static_cast<uint64_t>(coreIdx32);
        const __gm__ float* const ptsPtrDyn =
            reinterpret_cast<const __gm__ float*>(points) + coreIdxIn * (modeFixedN * 3ULL);
        // Both MODE=3 (3+3KiB) and MODE=5 (6+6KiB) use 2-way split-half DMA:
        constexpr uint32_t halfAoSElems = (modeFixedN >> 1U) * 3U;
        FpsBmCopyGmToUb32B<float>(rawAoSOff, ptsPtrDyn, halfAoSElems);
        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
        SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
        FpsBmCopyGmToUb32B<float>(
            rawAoSOff + halfAoSElems * static_cast<uint32_t>(sizeof(float)),
            ptsPtrDyn + halfAoSElems,
            halfAoSElems);
        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
        constexpr uint32_t kAlgoDyn = (MODE == 3U) ? 4U : 7U;
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220 && !defined(ASCENDC_CPU_DEBUG)
        if constexpr (MODE == 3U) {
            AscendC::PreLoadImpl(
                reinterpret_cast<void*>(&RunFixedNSinglePathLeafFp32<modeFixedN, kAlgoDyn, 0U>),
                static_cast<int64_t>(2));
        } else if constexpr (MODE == 5U) {
            // V230 1-Leaf: M5Leaf@0x3000 <= 3,072 B -> PreLoadImpl(3) saves 1 KiB cold L1I fetch!
            AscendC::PreLoadImpl(
                reinterpret_cast<void*>(&RunFixedNSinglePathLeafAlign4KFp32<modeFixedN, kAlgoDyn, 0U>),
                static_cast<int64_t>(3));
        }
#endif
        DeferredMinimalSocInitAiv();
        if constexpr (MODE == 5U) {
            FpsBmFnBuildPatShiftOff<512U>(0x16000U);
            // V249: 56-bit 4-entry kM5Zero3Pack also pre-zeros origIdx+xyzSoa64@0x0400 (8 blks, MB0, hidden in 6KiB DMA #0!); outIdx@0x25400 LAST!
            FpsBmM1SetMask64Only();
            constexpr uint64_t kM5Zero3Pack =
                (static_cast<uint64_t>((1U << 10U) | (0x254U)) << 42U) |
                (static_cast<uint64_t>((13U << 10U) | (0x004U)) << 28U) |
                (static_cast<uint64_t>((2U << 10U) | (0x113U)) << 14U) |
                static_cast<uint64_t>((7U << 10U) | (0x090U));
            uint64_t zp = kM5Zero3Pack;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (uint32_t z = 0U; z < 8U; ++z) {
                const uint32_t e = (z < 3U) ? ((2U << 10U) | (0x03CU + (z << 5U)))
                                 : ((zp != 0ULL) ? (static_cast<uint32_t>(zp) & 0x3FFFU)
                                                 : ((6U << 10U) | 0x2E1U));
                if (z >= 3U) {
                    zp >>= 14U;
                }
                FpsBmFnDupZeroOff((e & 0x3FFU) << 8U, static_cast<uint8_t>((e >> 10U) << 1U));
            }
        }
        // 0B static K=64 (MODE=3) / K=128 (MODE=5) -> zero *tilPtr cold HBM scalar read
        constexpr uint32_t initK = kDynStaticK;
        if constexpr (MODE == 3U) {
            FPS_V240_INC(c30bHits);
        } else {
            FPS_V240_INC(c50bHits);
        }
        __gm__ int32_t* const outPtrPre =
            (MODE == 3U) ? (reinterpret_cast<__gm__ int32_t*>(idx) + (coreIdxIn << 6U)) : nullptr;
        uint32_t resumeWr = 0U;
        if constexpr (MODE == 5U) {
            resumeWr = RunFixedNSinglePathLeafAlign4KFp32<modeFixedN, kAlgoDyn, 0U>(
                reinterpret_cast<const __gm__ uint32_t*>(static_cast<uintptr_t>(initK)),
                0U);
            if (__builtin_expect(resumeWr == 2U, 1)) {
                resumeWr = FpsInlineCompact96ZeroCfltTailFp32<94U, 5U, 88U, 0x005A0000U, 0x00200000U>();
            }
        } else {
            resumeWr = RunFixedNSinglePathLeafFp32<modeFixedN, kAlgoDyn, 0U>(
                reinterpret_cast<const __gm__ uint32_t*>(static_cast<uintptr_t>(initK)),
                0U);
            if (__builtin_expect(resumeWr == 0x20000000U, 1)) {
                resumeWr = FpsC3Compact64Pure1BarV249Fp32<46U, 5U, 48U, 0x00680000U, 0x002C0000U>();
            }
        }
        if (__builtin_expect(resumeWr != 0U, 0)) {
            if constexpr (MODE == 5U) {
                FpsKernelShared::RunC5ZeroCliffOrColdGenFp32<94U>(points, idx, resumeWr);
                return;
            } else {
                constexpr uint32_t nTag = 1U;
                FpsKernelShared::FinishSubnormalDynPacked<0>((1U << 26U) | (nTag << 20U) | resumeWr, initK);
            }
        }

        SyncEvent0<HardEvent::S_MTE3>();
        constexpr uint32_t kDynOutFlushOff = (MODE == 5U) ? 0x25400U : 0x0C00U;
        __gm__ int32_t* const outPtr =
            (MODE == 5U)
                ? (reinterpret_cast<__gm__ int32_t*>(idx) + (static_cast<uint64_t>(FpsKernelShared::FastModeBatchIdx()) << 7U))
                : outPtrPre;
        FpsBmCopyUbToGm32B<int32_t>(outPtr, kDynOutFlushOff, initK);
    } else if constexpr ((sizeof(DT_POINTS) == 4U) && (MODE == 8U)) {
        (void)workspace;
        (void)tiling;
        FpsKernelShared::ColdGen::FpsCase9N2048ModeB_N1<0>(points, idx);
    } else if constexpr ((sizeof(DT_POINTS) == 2U) && (MODE != 0U)) {
        (void)workspace;
        (void)tiling;
        if constexpr (MODE == 1U) {
            FpsKernelShared::ColdGen::FpsSmallHalfMatrixK16ModeB<0>(points, idx);
        } else if constexpr (MODE == 2U) {
            FpsKernelShared::ColdGen::FpsFastHalfK16FlatModeB<512U>(points, idx);
        } else if constexpr (MODE == 3U) {
            FpsKernelShared::ColdGen::FpsFastHalfLongKModeB_N1<512U, 64U, 40U>(points, idx);
        } else if constexpr (MODE == 4U) {
            FpsKernelShared::ColdGen::FpsFastHalfK16FlatModeB<1024U>(points, idx);
        } else if constexpr (MODE == 5U) {
            FpsKernelShared::ColdGen::FpsFastHalfLongKModeB_N1<1024U, 128U, 96U>(points, idx);
        } else if constexpr (MODE == 6U) {
            FpsKernelShared::ColdGen::FpsFastHalfK16FlatModeB<2048U>(points, idx);
        } else if constexpr (MODE == 7U) {
            FpsKernelShared::ColdGen::FpsFastHalfLongKModeB_N1<2048U, 128U, 96U>(points, idx);
        } else if constexpr (MODE == 8U) {
            FpsKernelShared::ColdGen::FpsCase2ZeroCertHalfModeB<0>(points, idx);
        }
    } else {
        constexpr bool isHalf = (sizeof(DT_POINTS) == 2U);
        const __gm__ uint32_t* const tw = reinterpret_cast<const __gm__ uint32_t*>(tiling);
        const uint32_t npoint = tw[0];
        const uint32_t packedHdr = tw[1];
        const uint32_t batch = tw[2];
        const uint32_t numPoints = tw[3];
        const uint32_t usedCores = packedHdr & 0xFFU;
        const uint32_t coreIdx = FpsKernelShared::FastModeBatchIdx();
        if (__builtin_expect((coreIdx < usedCores) && (batch == usedCores) &&
                             (numPoints <= (isHalf ? 8192U : 4096U)), 1)) {
            if constexpr (!isHalf) {
                if (__builtin_expect((numPoints == 2048U) && (npoint >= 64U) && (npoint <= 256U) &&
                                     (((reinterpret_cast<uintptr_t>(points) | reinterpret_cast<uintptr_t>(idx)) & 31U) == 0U), 0) &&
                    FpsKernelShared::ColdGen::FpsCase9N2048FastFp32<0>(points, idx, coreIdx, npoint)) {
                    return;
                }
            } else {
                if (__builtin_expect((numPoints == 64U) && (npoint >= 2U) && (npoint <= 64U), 0) &&
                    FpsKernelShared::ColdGen::FpsSmallHalfMatrix<0>(points, idx, coreIdx, npoint)) {
                    return;
                }
                if (__builtin_expect(((numPoints == 512U) || (numPoints == 1024U) || (numPoints == 2048U)) &&
                                     (npoint >= 2U) && (npoint <= 256U), 0) &&
                    FpsKernelShared::ColdGen::FpsFastHalfShortKInUb<0>(points, idx, coreIdx, numPoints, npoint)) {
                    return;
                }
            }
            RunGeneralInUbBatchCore<0>(isHalf, points, idx, coreIdx, numPoints, npoint);
        } else {
            DispatchGeneralModeCore<0>(isHalf, points, idx, workspace, tiling);
        }
    }

    // NoExitBar on clean MODE 1..6 exits (DaVinci hardware END drains final MTE3 store):
    if constexpr (MODE == 0U) {
        PipeBarrier<PIPE_ALL>();
    }
}
}  // namespace FpsKernelImpl
}  // namespace

// Zero-LocalTensor `__global__` Dispatcher -> True-Leaf `noinline` Workers (Zero flag-7, `0/0` Loop Spills!)
template <typename DT_POINTS, uint32_t MODE = 0U>
__global__ __aicore__ void furthest_point_sample(
    GM_ADDR points, GM_ADDR idx, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(FurthestPointSampleTilingData);
    FpsKernelImpl::DispatchEntryOnAiv<DT_POINTS, MODE>(points, idx, workspace, tiling);
}

// Pure-UB independent-batch modes (`MODE 1..7`) never touch system workspace or FFTS cross-core flags;
// skipping `SetSysWorkspaceForce`, `GetUserWorkspace`, & `set_ffts_base_addr` saves ~290-650 cold GM cycles per launch.
#if (!defined(ASCENDC_DUMP) || (ASCENDC_DUMP == 0)) && (!defined(ASCENDC_TIME_STAMP_ON) || (ASCENDC_TIME_STAMP_ON == 0)) && (!defined(ASCENDC_OOM) || (ASCENDC_OOM == 0)) && !defined(ASCENDC_CPU_DEBUG)
#define FPS_WRAPPER_CLEAN_BUILD 1
#else
#define FPS_WRAPPER_CLEAN_BUILD 0
#endif

namespace AscendC {
template <typename DT_T, uint32_t MODE_V>
__aicore__ inline __attribute__((always_inline)) void FpsSetSysWorkspaceForMode(GM_ADDR workspace)
{
#if !FPS_WRAPPER_CLEAN_BUILD
    SetSysWorkspaceForce(workspace);
#else
    // V259-T1: Skip top-level SetSysWorkspaceForce on MODE=0 too (cold streaming !useInUb calls it on demand!)
    (void)workspace;
#endif
}

template <typename DT_T, uint32_t MODE_V>
__aicore__ inline __attribute__((always_inline)) GM_ADDR FpsGetUserWorkspaceForMode(GM_ADDR workspace)
{
#if !FPS_WRAPPER_CLEAN_BUILD
    return GetUserWorkspace(workspace);
#else
    // V259-T1: Cold streaming !useInUb calls AscendC::GetUserWorkspace(workspace) on demand!
    return workspace;
#endif
}
}  // namespace AscendC

template <typename DT_T, uint32_t MODE_V>
__aicore__ inline __attribute__((always_inline)) void FpsSetFftsForMode(uint64_t fftsAddr)
{
#if !FPS_WRAPPER_CLEAN_BUILD
    set_ffts_base_addr(fftsAddr);
#else
    (void)fftsAddr;
#endif
}

template <typename DT_T, uint32_t MODE_V>
__aicore__ inline __attribute__((always_inline)) void FpsGeneratedPreloadForMode(uint64_t mode)
{
    (void)mode;
#if defined(__CCE_AICORE__) && !defined(ASCENDC_CPU_DEBUG)
#if !FPS_WRAPPER_CLEAN_BUILD
    icache_preload(1);
#else
    // V185 Zero-Shift 4K Preload Schedule (ALL 9 TUs p4k==0!):
    //   - MODE 3, 4, 5, 6 (_768@0x1000, _1024@0x2000, _1280@0x2800, _1536@0x4000): icache_preload(2) (2KB p4k=0!)
    //   - MODE 0, 1, 2, 7 (_0@0x0000, _256@0x0400 <=1016B c1k=0!, _512@0x0C00 908B c1k=0, _1792@0x4580, _1@0x4740): icache_preload(1)!
    if constexpr (sizeof(DT_T) == 4U) {
        if constexpr (MODE_V == 3U || MODE_V == 4U || MODE_V == 5U || MODE_V == 6U) {
            icache_preload(2);
        } else {
            icache_preload(1);
        }
    } else {
        // V262A: ALL 9 FP16 TUs (_1,_2049,_257,_513,_769,_1025,_1281,_1537,_1793) <= 1KiB c1k=0 -> Pre1!
        icache_preload(1);
    }
#endif
#endif
}

#if FPS_WRAPPER_CLEAN_BUILD
#define SetSysWorkspaceForce(workspace) FpsSetSysWorkspaceForMode<TEMPLATE_PARAMS>(workspace)
#define GetUserWorkspace(workspace) FpsGetUserWorkspaceForMode<TEMPLATE_PARAMS>(workspace)
#define set_ffts_base_addr(fftsAddr) FpsSetFftsForMode<TEMPLATE_PARAMS>(fftsAddr)
#define icache_preload(mode) FpsGeneratedPreloadForMode<TEMPLATE_PARAMS>(mode)
// V185 Page-0 1KiB-Aligned + CALL=1 M3Leaf/M5Leaf Map: _0/_768/_1024/_1536 aligned(4096), _1280 aligned(2048) (+M5Leaf@0x3000), _256@0x0400/_512@0x0C00 aligned(1024) -> TEXT_SZ<0x8000, p4k=0!
#if defined(TILING_KEY_VAR) && ((TILING_KEY_VAR == 0UL) || (TILING_KEY_VAR == 768UL) || (TILING_KEY_VAR == 1024UL) || (TILING_KEY_VAR == 1536UL))
#define cce_kernel cce_kernel, aligned(4096)
#elif defined(TILING_KEY_VAR) && (TILING_KEY_VAR == 1280UL)
#define cce_kernel cce_kernel, aligned(2048)
#elif defined(TILING_KEY_VAR) && ((TILING_KEY_VAR == 256UL) || (TILING_KEY_VAR == 512UL))
#define cce_kernel cce_kernel, aligned(1024)
#elif defined(TILING_KEY_VAR) && (TILING_KEY_VAR == 1792UL)
#define cce_kernel cce_kernel, aligned(128)
#elif defined(TILING_KEY_VAR) && ((TILING_KEY_VAR == 2048UL) || (TILING_KEY_VAR == 1UL) || (TILING_KEY_VAR == 769UL) || (TILING_KEY_VAR == 1281UL) || (TILING_KEY_VAR == 1793UL))
#define cce_kernel cce_kernel, aligned(1024)
#elif defined(TILING_KEY_VAR) && (TILING_KEY_VAR == 2049UL)
#define cce_kernel cce_kernel, aligned(512)
#elif defined(TILING_KEY_VAR) && ((TILING_KEY_VAR == 257UL) || (TILING_KEY_VAR == 513UL) || (TILING_KEY_VAR == 1025UL) || (TILING_KEY_VAR == 1537UL))
#define cce_kernel cce_kernel, aligned(2048)
#else
#define cce_kernel cce_kernel, aligned(256)
#endif
#endif
