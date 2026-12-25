#if defined(__DAV_C220_VEC__)
#define K_MAX_SHAPE_DIM 0
#endif
#include "kernel_operator.h"
#include "complex_abs_tiling.h"
#include "tiling_key_complex_abs.h"

using namespace AscendC;

#if defined(__DAV_C220_VEC__) || ASCENDC_CPU_DEBUG
namespace {

constexpr uint32_t kShotInBase = 32512u;

__aicore__ __attribute__((always_inline)) inline uint32_t FastBlockIdx() {
#if !ASCENDC_CPU_DEBUG
    return static_cast<uint32_t>(get_block_idx());
#else
    return static_cast<uint32_t>(GetBlockIdx());
#endif
}

__aicore__ __attribute__((always_inline)) inline void FastSetMask64() {
#if !ASCENDC_CPU_DEBUG
    constexpr uint64_t kResetCtrl = (1ULL << 56u) | (3ULL << 6u);
    set_ctrl(get_ctrl() & ~kResetCtrl);
    set_vector_mask(~0ULL, ~0ULL);
#else
    InitSocState();
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
#endif
}

__aicore__ __attribute__((always_inline)) inline void ZeroTailAfterLoad(__ubuf__ float *inPtr, uint32_t curElems) {
    auto *p = inPtr + ((curElems & ~3u) << 1u);
    const uint32_t keep = (curElems & 3u) << 1u;
#if !ASCENDC_CPU_DEBUG
    set_vector_mask(~0ULL, ~((1ULL << keep) - 1ULL));
    vector_dup(p, 0.0f, 1, 1, 1, 8, 0);
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(p + 64u, 0.0f, 1, 1, 1, 8, 0);
#else
    for (uint32_t i = keep; i < 128u; ++i) p[i] = 0.0f;
#endif
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline __gm__ float *ApplyL2Dis(__gm__ float *ptr) {
#if !ASCENDC_CPU_DEBUG
    return reinterpret_cast<__gm__ float *>(reinterpret_cast<uintptr_t>(ptr) + 0x100000000000ULL);
#else
    return ptr;
#endif
}

template <uint32_t ELEMS>
__aicore__ __attribute__((always_inline)) inline void ComputeAbsConst(
    __ubuf__ float *outPtr, __ubuf__ float *inPtr) {
    constexpr uint8_t rep2 = static_cast<uint8_t>((ELEMS + 31u) >> 5u);
    constexpr uint8_t rep1 = static_cast<uint8_t>((ELEMS + 63u) >> 6u);
    vmul(inPtr, inPtr, inPtr, rep2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcpadd(outPtr, inPtr, rep2, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vsqrt(outPtr, outPtr, rep1, 1, 1, 8, 8);
}

__aicore__ __attribute__((always_inline)) inline void ComputeAbsRaw(
    __ubuf__ float *outPtr, __ubuf__ float *inPtr, uint32_t curElems) {
    const uint8_t rep1 = static_cast<uint8_t>((curElems + 63u) >> 6u);
    const uint8_t rep2 = static_cast<uint8_t>((curElems + 31u) >> 5u);
    vmul(inPtr, inPtr, inPtr, rep2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcpadd(outPtr, inPtr, rep2, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vsqrt(outPtr, outPtr, rep1, 1, 1, 8, 8);
}

template <uint32_t TILE>
__aicore__ __attribute__((always_inline)) inline void RawLoadFull(__ubuf__ float *dstUb, __gm__ float *srcGm) {
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(dstUb),
                    reinterpret_cast<__gm__ void *>(srcGm),
                    0, 1, static_cast<uint16_t>(TILE >> 2u), 0, 0);
}

template <uint32_t TILE>
__aicore__ __attribute__((always_inline)) inline void RawStoreFull(__gm__ float *dstGm, __ubuf__ float *srcUb) {
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(dstGm),
                    reinterpret_cast<__ubuf__ void *>(srcUb),
                    0, 1, static_cast<uint16_t>(TILE >> 3u), 0, 0);
}

__aicore__ __attribute__((always_inline)) inline void RawLoadDyn(
    __ubuf__ float *dstUb, __gm__ float *srcGm, uint32_t curElems) {
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(dstUb),
                    reinterpret_cast<__gm__ void *>(srcGm),
                    0, 1, static_cast<uint16_t>(curElems >> 2u), 0, 0);
}

__aicore__ __attribute__((always_inline)) inline void RawStoreDyn(
    __gm__ float *dstGm, __ubuf__ float *srcUb, uint32_t curElems) {
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(dstGm),
                    reinterpret_cast<__ubuf__ void *>(srcUb),
                    0, 1, static_cast<uint16_t>(curElems >> 3u), 0, 0);
}

__aicore__ __attribute__((always_inline)) inline void RawLoadTail(
    __ubuf__ float *dstUb, __gm__ float *srcGm, uint32_t curElems) {
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(dstUb),
                    reinterpret_cast<__gm__ void *>(srcGm),
                    0, 1, static_cast<uint16_t>((curElems + 3u) >> 2u), 0, 0);
}

__aicore__ __attribute__((always_inline)) inline void RawStoreTail(
    __gm__ float *dstGm, __ubuf__ float *srcUb, uint32_t curElems) {
    copy_ubuf_to_gm_align_b32(dstGm, srcUb, 0, 1, curElems << 2u, 0, 0, 0, 0);
}

// === MODULE 0: MicroScalar (K0 @ 0x000, budget <= 192 B) ===
__aicore__ __attribute__((always_inline)) inline void RunMicro1(GM_ADDR src, GM_ADDR out) {
    auto *ub = reinterpret_cast<__ubuf__ float *>(0u);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(ub),
                    reinterpret_cast<__gm__ void *>(src), 0, 1, 1, 0, 0);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const float re = ub[0];
    const float im = ub[1];
#if !ASCENDC_CPU_DEBUG
    ub[0] = __builtin_cce_sqrtf(re * re + im * im);
#else
    ub[0] = std::sqrt(re * re + im * im);
#endif
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float *>(out), ub, 0, 1, 4u, 0, 0, 0, 0);
}

// === MODULE 1: SingleShot (K1 @ 0x0c0, budget <= 832 B) ===
__aicore__ __attribute__((always_inline)) inline void RunSmallSingleShot(
    GM_ADDR src, GM_ADDR out, uint64_t packed) {
    const uint32_t coreIdx = FastBlockIdx();
    const uint32_t baseElems = static_cast<uint32_t>(packed & 0xFFFFULL);
    const uint32_t lastElems = static_cast<uint32_t>((packed >> 16u) & 0xFFFFULL);
    const uint32_t extraCores = static_cast<uint32_t>((packed >> 32u) & 0xFFFFULL);
    const uint32_t lastCore = static_cast<uint32_t>(packed >> 48u);
    const uint32_t extraBefore = (coreIdx < extraCores) ? coreIdx : extraCores;
    const uint32_t startElem = coreIdx * baseElems + (extraBefore << 7u);
    const uint32_t normElems = baseElems + ((coreIdx < extraCores) ? 128u : 0u);
    const uint32_t curElems = (coreIdx == lastCore) ? lastElems : normElems;

    auto *outPtr = reinterpret_cast<__ubuf__ float *>(0u);
    auto *inPtr = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(kShotInBase));
    auto *srcPtr = reinterpret_cast<__gm__ float *>(src) + (startElem << 1u);
    auto *outGmPtr = reinterpret_cast<__gm__ float *>(out) + startElem;

    RawLoadTail(inPtr, srcPtr, curElems);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    FastSetMask64();
    if (__builtin_expect((curElems & 63u) != 0u, 0)) {
#if !ASCENDC_CPU_DEBUG
        vector_dup(inPtr + (((curElems + 3u) & ~3u) << 1u), 0.0f, 1, 1, 1, 8, 0);
        vector_dup(outPtr + ((curElems + 31u) & ~31u), 0.0f, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
#else
        for (uint32_t zi = ((curElems + 3u) & ~3u) << 1u; zi < (((curElems + 3u) & ~3u) << 1u) + 64u; ++zi) inPtr[zi] = 0.0f;
        for (uint32_t zo = ((curElems + 31u) & ~31u); zo < ((curElems + 31u) & ~31u) + 64u; ++zo) outPtr[zo] = 0.0f;
#endif
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ComputeAbsRaw(outPtr, inPtr, curElems);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (__builtin_expect((curElems & 7u) == 0u, 1)) {
        RawStoreDyn(outGmPtr, outPtr, curElems);
    } else {
        RawStoreTail(outGmPtr, outPtr, curElems);
    }
}

// === MODULE 4: StreamFast (K4 @ 0x340..0x400, budget <= 1536 B) ===
constexpr uint32_t kS4Tile = 3072u;
constexpr uint32_t kS4InStep = 24576u + 256u;
constexpr uint32_t kS4OutBase = 4u * kS4InStep;
constexpr uint32_t kS4OutStep = 12288u + 256u;

template <uint32_t S>
__aicore__ __attribute__((always_inline)) inline constexpr auto EvId4() {
    if constexpr (S == 0u) return EVENT_ID0;
    else if constexpr (S == 1u) return EVENT_ID1;
    else if constexpr (S == 2u) return EVENT_ID2;
    else return EVENT_ID3;
}

template <uint32_t S>
__aicore__ __attribute__((always_inline)) inline __ubuf__ float *S4InPtr() {
    return reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(S * kS4InStep));
}

template <uint32_t S>
__aicore__ __attribute__((always_inline)) inline __ubuf__ float *S4OutPtr() {
    return reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(kS4OutBase + S * kS4OutStep));
}

template <uint32_t S, uint32_t PF>
__aicore__ __attribute__((always_inline)) inline void R4SteadyStep3072(__gm__ float *&srcCur, __gm__ float *&outCur) {
    auto *inPtr = S4InPtr<S>();
    auto *outPtr = S4OutPtr<S>();
    WaitFlag<HardEvent::V_MTE2>(EvId4<PF>());
    RawLoadFull<kS4Tile>(S4InPtr<PF>(), srcCur);
    SetFlag<HardEvent::MTE2_V>(EvId4<PF>());
    srcCur += (kS4Tile << 1u);

    WaitFlag<HardEvent::MTE2_V>(EvId4<S>());
    vmul(inPtr, inPtr, inPtr, 48, 1, 1, 1, 8, 8, 8);
    vmul(inPtr + 3072u, inPtr + 3072u, inPtr + 3072u, 48, 1, 1, 1, 8, 8, 8);
    WaitFlag<HardEvent::MTE3_V>(EvId4<S>());
    vcpadd(outPtr, inPtr, 48, 1, 1, 8);
    vcpadd(outPtr + 1536u, inPtr + 3072u, 48, 1, 1, 8);
    SetFlag<HardEvent::V_MTE2>(EvId4<S>());
    vsqrt(outPtr, outPtr, 24, 1, 1, 8, 8);
    vsqrt(outPtr + 1536u, outPtr + 1536u, 24, 1, 1, 8, 8);
    SetFlag<HardEvent::V_MTE3>(EvId4<S>());
    WaitFlag<HardEvent::V_MTE3>(EvId4<S>());
    RawStoreFull<kS4Tile>(outCur, outPtr);
    SetFlag<HardEvent::MTE3_V>(EvId4<S>());
    outCur += kS4Tile;
}

__aicore__ __attribute__((always_inline)) inline bool RunStreamFast(
    GM_ADDR src, GM_ADDR out, uint64_t packed) {
    if (__builtin_expect(packed == 0ULL, 0)) return false;
    const uint32_t coreIdx = FastBlockIdx();
    const uint64_t baseBlocks = packed & 0xFFFFFFFFULL;
    const uint32_t extraCores = static_cast<uint32_t>((packed >> 32u) & 0xFFULL);
    const uint32_t extraBefore = (coreIdx < extraCores) ? coreIdx : extraCores;
    const uint64_t startElem = (static_cast<uint64_t>(coreIdx) * baseBlocks + extraBefore) << 7u;

    __gm__ float *srcCur = ApplyL2Dis(reinterpret_cast<__gm__ float *>(src) + (startElem << 1u));
    __gm__ float *outCur = reinterpret_cast<__gm__ float *>(out) + startElem;

    RawLoadFull<kS4Tile>(S4InPtr<0u>(), srcCur); SetFlag<HardEvent::MTE2_V>(EVENT_ID0); srcCur += (kS4Tile << 1u);
    RawLoadFull<kS4Tile>(S4InPtr<1u>(), srcCur); SetFlag<HardEvent::MTE2_V>(EVENT_ID1); srcCur += (kS4Tile << 1u);
    RawLoadFull<kS4Tile>(S4InPtr<2u>(), srcCur); SetFlag<HardEvent::MTE2_V>(EVENT_ID2); srcCur += (kS4Tile << 1u);

    FastSetMask64();
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);

    const uint32_t lastCore = static_cast<uint32_t>((packed >> 40u) & 0xFFULL);
    const uint32_t tailTrim = static_cast<uint32_t>(packed >> 48u);
    const uint64_t myBlocks = baseBlocks + ((coreIdx < extraCores) ? 1ULL : 0ULL);
    const uint64_t countElem = (myBlocks << 7u) - ((coreIdx == lastCore) ? tailTrim : 0u);

    const uint32_t fullTiles = static_cast<uint32_t>(((countElem >> 10u) * 0xAAAAAAABULL) >> 33u);
    const uint32_t remElems = static_cast<uint32_t>(countElem - static_cast<uint64_t>(fullTiles) * kS4Tile);
    uint32_t remSteady = fullTiles - 3u;
    uint32_t curSlot = 0u;

    #pragma clang loop unroll(disable)
    while (remSteady > 0u) {
        R4SteadyStep3072<0u, 3u>(srcCur, outCur);
        if (--remSteady == 0u) { curSlot = 1u; break; }
        R4SteadyStep3072<1u, 0u>(srcCur, outCur);
        if (--remSteady == 0u) { curSlot = 2u; break; }
        R4SteadyStep3072<2u, 1u>(srcCur, outCur);
        if (--remSteady == 0u) { curSlot = 3u; break; }
        R4SteadyStep3072<3u, 2u>(srcCur, outCur);
        --remSteady;
    }

    const uint32_t pf = (curSlot + 3u) & 3u;
    const TEventID evPf = static_cast<TEventID>(pf);
    WaitFlag<HardEvent::V_MTE2>(evPf);
    if (__builtin_expect(remElems != 0u, 1)) {
        auto *pfIn = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(pf * kS4InStep));
        RawLoadTail(pfIn, srcCur, remElems);
        SetFlag<HardEvent::MTE2_V>(evPf);
    }

    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < 3u; ++i) {
        const uint32_t s = (curSlot + i) & 3u;
        const TEventID evS = static_cast<TEventID>(s);
        auto *inPtr = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(s * kS4InStep));
        auto *outPtr = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(kS4OutBase + s * kS4OutStep));
        WaitFlag<HardEvent::MTE2_V>(evS);
        vmul(inPtr, inPtr, inPtr, 48, 1, 1, 1, 8, 8, 8);
        vmul(inPtr + 3072u, inPtr + 3072u, inPtr + 3072u, 48, 1, 1, 1, 8, 8, 8);
        WaitFlag<HardEvent::MTE3_V>(evS);
        vcpadd(outPtr, inPtr, 48, 1, 1, 8);
        vcpadd(outPtr + 1536u, inPtr + 3072u, 48, 1, 1, 8);
        vsqrt(outPtr, outPtr, 24, 1, 1, 8, 8);
        vsqrt(outPtr + 1536u, outPtr + 1536u, 24, 1, 1, 8, 8);
        SetFlag<HardEvent::V_MTE3>(evS);
        WaitFlag<HardEvent::V_MTE3>(evS);
        RawStoreFull<kS4Tile>(outCur, outPtr);
        outCur += kS4Tile;
    }
    if (__builtin_expect(remElems != 0u, 1)) {
        auto *inPtr = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(pf * kS4InStep));
        auto *outPtr = reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(kS4OutBase + pf * kS4OutStep));
        const uint8_t rep1 = static_cast<uint8_t>((remElems + 63u) >> 6u);
        const uint8_t rep2 = static_cast<uint8_t>((remElems + 31u) >> 5u);
        WaitFlag<HardEvent::MTE2_V>(evPf);
        if (__builtin_expect((remElems & 63u) != 0u, 0)) {
            ZeroTailAfterLoad(inPtr, remElems);
        }
        vmul(inPtr, inPtr, inPtr, rep2, 1, 1, 1, 8, 8, 8);
        WaitFlag<HardEvent::MTE3_V>(evPf);
        pipe_barrier(PIPE_V);
        vcpadd(outPtr, inPtr, rep2, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vsqrt(outPtr, outPtr, rep1, 1, 1, 8, 8);
        SetFlag<HardEvent::V_MTE3>(evPf);
        WaitFlag<HardEvent::V_MTE3>(evPf);
        if (__builtin_expect((remElems & 7u) == 0u, 1)) {
            RawStoreDyn(outCur, outPtr, remElems);
        } else {
            RawStoreTail(outCur, outPtr, remElems);
        }
    } else {
        WaitFlag<HardEvent::MTE3_V>(evPf);
    }
    return true;
}

} // namespace
#endif

extern "C" __global__ __aicore__ void complex_abs(GM_ADDR src, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    REGISTER_TILING_DEFAULT(ComplexAbsTilingData);
    if (TILING_KEY_IS(0)) {
#if defined(__DAV_C220_VEC__) || ASCENDC_CPU_DEBUG
        RunMicro1(src, out);
#endif
    } else if (TILING_KEY_IS(1)) {
#if defined(__DAV_C220_VEC__) || ASCENDC_CPU_DEBUG
        const uint64_t packed = reinterpret_cast<const __gm__ ComplexAbsTilingData *>(tiling)->packed;
        RunSmallSingleShot(src, out, packed);
#endif
    } else if (TILING_KEY_IS(4)) {
#if defined(__DAV_C220_VEC__) || ASCENDC_CPU_DEBUG
        const uint64_t packed = reinterpret_cast<const __gm__ ComplexAbsTilingData *>(tiling)->packed;
        RunStreamFast(src, out, packed);
#endif
    }
}

#if !ASCENDC_CPU_DEBUG
#include "kernel_common.h"
namespace AscendC {
__aicore__ __attribute__((always_inline)) inline void ComplexAbsNoopWorkspace(GM_ADDR) {}
__aicore__ __attribute__((always_inline)) inline GM_ADDR ComplexAbsNullUserWorkspace(GM_ADDR) { return nullptr; }
} // namespace AscendC
#define SetSysWorkspaceForce(...) ComplexAbsNoopWorkspace(__VA_ARGS__)
#define GetUserWorkspace(...) ComplexAbsNullUserWorkspace(__VA_ARGS__)
#define set_ffts_base_addr(...) ((void)0)
#define cce_kernel cce_kernel, aligned(64)
#endif
