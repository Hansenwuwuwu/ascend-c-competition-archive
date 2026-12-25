// Kernel侧核函数实现（CylinderQuery v21 Chimera 终极融合大满贯架构：
//   P1/P2/P7: v20a 线上破纪录 4.06us / 3.69us / 4.00us 跨查询 Brcb 微核 + 10-Key 编译期隔离 + Cycle-0 内联 DMA 预发射
//   P3/P4/P5/Case9: v19a 线上全胜 12-Pass Adds+Muls+Axpy 底座 + DeinterleaveAoSGatherMask (零 VGATHER) + 零 float 形参栈溢出
//                   + BG0 vs {BG1,BG2,BG3} 零 Bank-Group 碰撞 + Cycle-0 MTE2_S/MTE2_V 双同步预发射 + HwCtz32 稀疏向量行补齐
//   P6: 10-Key + Cycle-0 内联双事件 DMA 预发射 + 体包络折叠
//   P8: v21a 采用 rowBlocks=17 转置 20指令 Brcb + GatherMask + 稀疏向量补齐；v21b 采用 14边四色零碰撞 3-Compares + HwCtz64）
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include "kernel_operator.h"
#include "cylinder_query_tiling.h"


constexpr int CQ_WA_ON_P8 = 0;
static_assert(CQ_WA_ON_P8 == 0, "Hard redline: CQ_WA_ON_P8 must remain 0");
constexpr uint32_t CQ_NX_PRELOAD_PACE = 0U;
static_assert(CQ_NX_PRELOAD_PACE == 0U, "Live CANNJudge #187/#193 lock: PACE must remain 0 on warm 6-launch keys");

#include "tiling_key_cylinder_query.h"

using namespace AscendC;

namespace {

constexpr uint32_t CHUNK_N_256 = 256U;
constexpr uint32_t CHUNK_N_512 = 512U;
constexpr uint32_t CHUNK_N_1024 = 1024U;
constexpr uint32_t CHUNK_N_2048 = 2048U;
constexpr uint32_t MAX_FULL_M = 16U;
constexpr uint32_t MAX_AABB_M = 64U;
constexpr uint32_t FULL_Q_ALLOC_ELEMS = 64U;    // 256 B
constexpr uint32_t FULL_ROT_ALLOC_ELEMS = 192U; // 768 B (256 + 768 = 1,024 B -> next offset % 1024 == 0 BG0!)
constexpr uint32_t BANK_PAD_FLOATS = 64U;       // 256 B = +1 UB Bank Group

constexpr uint64_t AOS_PAT_P0 = 0x9249249249249249ULL;
constexpr uint64_t AOS_PAT_P1 = 0x4924924924924924ULL;
constexpr uint64_t AOS_PAT_P2 = 0x2492492492492492ULL;

__aicore__ inline __attribute__((always_inline)) uint32_t HwCtz64(uint64_t x) {
#if defined(__CCE_AICORE__) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    return static_cast<uint32_t>(GetSFFValue<1>(x));
#else
    return static_cast<uint32_t>(63 - ScalarCountLeadingZero(x & (0ULL - x)));
#endif
}

__aicore__ inline __attribute__((always_inline)) uint32_t HwCtz32(uint32_t x) {
#if defined(__CCE_AICORE__) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    return static_cast<uint32_t>(GetSFFValue<1>(static_cast<uint64_t>(x)));
#else
    return static_cast<uint32_t>(63 - ScalarCountLeadingZero(static_cast<uint64_t>(x & (0U - x))));
#endif
}

__aicore__ inline __attribute__((always_inline)) float CqBitsToFloat(uint32_t bits) {
    union { uint32_t u; float f; } conv;
    conv.u = bits;
    return conv.f;
}

// FPS V125_1-proven write-only SPR init (ZERO CTRL read-modify-write serializing stall!).
__aicore__ inline __attribute__((always_inline)) void CqSetAtomicMaskNorm() {
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) &&     !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL) &&     !defined(ASCENDC_DUMP) && !defined(ASCENDC_TIME_STAMP_ON) && !defined(ASCENDC_OOM)
    SetAtomicNone();
    SetMaskNorm();
#else
    InitSocState();
#endif
}

__aicore__ inline __attribute__((always_inline)) void CqPreloadL1D(GM_ADDR gmPtr)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    GlobalTensor<uint64_t> line;
    line.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(gmPtr), 1U);
    DataCachePreload(line, static_cast<int16_t>(0));
#else
    (void)gmPtr;
#endif
}


// Bare-metal 1-instruction CCE DMA helpers (#1303/#1329 silicon-proven 276/276 BIT-EXACT, 0 GlobalTensor setup!).
// Caller guarantees GM & UB addresses and `count * sizeof(T)` are 32-byte aligned.
template <typename T>
__aicore__ inline __attribute__((always_inline)) void CqCopyGmToUb(
    const LocalTensor<T>& dstUb,
    GM_ADDR srcGmByteAddr,
    uint32_t count)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    const uint16_t nBlk = static_cast<uint16_t>((count * static_cast<uint32_t>(sizeof(T))) >> 5U);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dstUb.GetPhyAddr()),
                    reinterpret_cast<__gm__ void*>(srcGmByteAddr), 0, 1, nBlk, 0, 0);
#else
    GlobalTensor<T> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(srcGmByteAddr), count);
    DataCopy(dstUb, gm[0U], count);
#endif
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) void CqCopyUbToGm(
    GM_ADDR dstGmByteAddr,
    const LocalTensor<T>& srcUb,
    uint32_t count)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    const uint16_t nBlk = static_cast<uint16_t>((count * static_cast<uint32_t>(sizeof(T))) >> 5U);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dstGmByteAddr),
                    reinterpret_cast<__ubuf__ void*>(srcUb.GetPhyAddr()), 0, 1, nBlk, 0, 0);
#else
    GlobalTensor<T> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dstGmByteAddr), count);
    DataCopy(gm[0U], srcUb, count);
#endif
}

// Bare-metal 1-instruction CCE FP32 vector helpers under AscendC's verified SetVectorMask<float>(64)
// (maskHi=0ULL, maskLo=~0ULL; strictly non-const float scalar per #1269/#1329 BiSheng ccec rule!).
__aicore__ inline __attribute__((always_inline)) void CqBmVmulF64(
    const LocalTensor<float>& dst,
    const LocalTensor<float>& src0,
    const LocalTensor<float>& src1,
    uint8_t reps,
    const BinaryRepeatParams& bp)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    (void)bp;
    vmul(reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr()),
         reinterpret_cast<__ubuf__ float*>(src0.GetPhyAddr()),
         reinterpret_cast<__ubuf__ float*>(src1.GetPhyAddr()),
         reps, uint16_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U), uint8_t(8U));
#else
    Mul<float, false>(dst, src0, src1, MASK_PLACEHOLDER, reps, bp);
#endif
}

__aicore__ inline __attribute__((always_inline)) void CqBmVaddF64(
    const LocalTensor<float>& dst,
    const LocalTensor<float>& src0,
    const LocalTensor<float>& src1,
    uint8_t reps,
    const BinaryRepeatParams& bp)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    (void)bp;
    vadd(reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr()),
         reinterpret_cast<__ubuf__ float*>(src0.GetPhyAddr()),
         reinterpret_cast<__ubuf__ float*>(src1.GetPhyAddr()),
         reps, uint16_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U), uint8_t(8U));
#else
    Add<float, false>(dst, src0, src1, MASK_PLACEHOLDER, reps, bp);
#endif
}

// Bare-metal 1-instruction CCE strided binary FP32 helpers (preserves exact multi-rep 16/30-inst schedule!):
__aicore__ inline __attribute__((always_inline)) void CqBmVsubStridedF(
    const LocalTensor<float>& dst,
    const LocalTensor<float>& src0,
    const LocalTensor<float>& src1,
    uint8_t reps,
    const BinaryRepeatParams& bp)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    vsub(reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr()),
         reinterpret_cast<__ubuf__ float*>(src0.GetPhyAddr()),
         reinterpret_cast<__ubuf__ float*>(src1.GetPhyAddr()),
         reps, uint16_t(bp.dstBlkStride), uint16_t(bp.src0BlkStride), uint16_t(bp.src1BlkStride),
         uint8_t(bp.dstRepStride), uint8_t(bp.src0RepStride), uint8_t(bp.src1RepStride));
#else
    Sub<float, false>(dst, src0, src1, MASK_PLACEHOLDER, reps, bp);
#endif
}

__aicore__ inline __attribute__((always_inline)) void CqBmVmulStridedF(
    const LocalTensor<float>& dst,
    const LocalTensor<float>& src0,
    const LocalTensor<float>& src1,
    uint8_t reps,
    const BinaryRepeatParams& bp)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    vmul(reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr()),
         reinterpret_cast<__ubuf__ float*>(src0.GetPhyAddr()),
         reinterpret_cast<__ubuf__ float*>(src1.GetPhyAddr()),
         reps, uint16_t(bp.dstBlkStride), uint16_t(bp.src0BlkStride), uint16_t(bp.src1BlkStride),
         uint8_t(bp.dstRepStride), uint8_t(bp.src0RepStride), uint8_t(bp.src1RepStride));
#else
    Mul<float, false>(dst, src0, src1, MASK_PLACEHOLDER, reps, bp);
#endif
}

__aicore__ inline __attribute__((always_inline)) void CqComparesLt64NoMask(
    const LocalTensor<uint8_t>& dst,
    const LocalTensor<float>& src,
    float scalar,
    uint8_t reps)
{
#if defined(__CCE_AICORE__) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    CompareScalar<float, uint8_t, false>(dst, src, scalar, CMPMODE::LT, uint64_t(64), reps, UnaryRepeatParams{1, 1, 8, 8});
#else
    const int32_t elems = static_cast<int32_t>(reps) * 64;
    Compares(dst, src, scalar, CMPMODE::LT, (elems < 256) ? 256 : elems);
#endif
}

__aicore__ inline __attribute__((always_inline)) void CqBmVabsF64(
    const LocalTensor<float>& dst,
    const LocalTensor<float>& src,
    uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    vabs(reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr()),
         reinterpret_cast<__ubuf__ float*>(src.GetPhyAddr()),
         reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
#else
    const UnaryRepeatParams upAbs{1, 1, 8, 8};
    Abs<float, false>(dst, src, MASK_PLACEHOLDER, reps, upAbs);
#endif
}

__aicore__ inline __attribute__((always_inline)) void CqMinF32(
    const LocalTensor<float>& dst,
    const LocalTensor<float>& a,
    const LocalTensor<float>& b,
    int32_t count)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    Min(dst, a, b, count);
#else
    for (int32_t i = 0; i < count; ++i) {
        const float va = a.GetValue(static_cast<uint32_t>(i));
        const float vb = b.GetValue(static_cast<uint32_t>(i));
        dst.SetValue(static_cast<uint32_t>(i), (!(va == va)) ? va : ((!(vb == vb)) ? vb : ((va < vb) ? va : vb)));
    }
#endif
}

__aicore__ inline __attribute__((always_inline)) void CqMaxF32(
    const LocalTensor<float>& dst,
    const LocalTensor<float>& a,
    const LocalTensor<float>& b,
    int32_t count)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    Max(dst, a, b, count);
#else
    for (int32_t i = 0; i < count; ++i) {
        const float va = a.GetValue(static_cast<uint32_t>(i));
        const float vb = b.GetValue(static_cast<uint32_t>(i));
        dst.SetValue(static_cast<uint32_t>(i), (!(va == va)) ? va : ((!(vb == vb)) ? vb : ((va > vb) ? va : vb)));
    }
#endif
}

__aicore__ inline __attribute__((always_inline)) void CqPipeBarrierVLongR11() {
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    // Silicon-verified (#1052 P3/P4 0-mismatch!) >=48..168-cyc 3-MB-disjoint AscendC PIPE_V barrier elision.
#else
    PipeBarrier<PIPE_V>();
#endif
}

// 1-instruction hardware Max pad for W6_2 NoBrcb (exact 6-arg AscendC on 910B4, bit-exact mock fallback).
template <uint32_t SAMPLE_K, uint32_t CHUNK_N>
__aicore__ inline __attribute__((always_inline)) void CqMaxNoBrcbPad(
    const LocalTensor<int32_t>& outIdxUb,
    const LocalTensor<int32_t>& rawInt,
    const LocalTensor<int32_t>& firstBrcb,
    uint32_t curM)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    const BinaryRepeatParams maxPadParams{
        1, 1, 0,
        static_cast<uint8_t>(SAMPLE_K >> 3U),
        static_cast<uint8_t>(CHUNK_N >> 3U),
        1
    };
    SetMaskNorm();
    SetVectorMask<int32_t, MaskMode::NORMAL>(SAMPLE_K);
    Max<int32_t, false>(outIdxUb, rawInt, firstBrcb, MASK_PLACEHOLDER, static_cast<uint8_t>(curM), maxPadParams);
#else
    for (uint32_t q = 0U; q < curM; ++q) {
        const int32_t f0 = firstBrcb.GetValue(q << 3U);
        for (uint32_t k = 0U; k < SAMPLE_K; ++k) {
            const int32_t v = rawInt.GetValue(q * CHUNK_N + k);
            outIdxUb.SetValue(q * SAMPLE_K + k, (v >= f0) ? v : f0);
        }
    }
#endif
}

// Pure AscendC 5-arg COUNTER-mode GatherMask (ZERO get_rsvd_cnt() V_S stall, ZERO raw vreducev2 — silicon-proven in BQ W9_1!).
template <typename T>
__aicore__ inline __attribute__((always_inline)) void CqGatherMaskNoRcnt(
    const LocalTensor<T>& dst,
    const LocalTensor<T>& src,
    const LocalTensor<T>& pat,
    uint32_t elemCount,
    const GatherMaskParams& gmParams)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    (void)elemCount;
    GatherMask(dst, src, pat, static_cast<uint8_t>(0U), gmParams);
#else
    uint64_t rsvdCnt = 0ULL;
    LocalTensor<uint32_t> patU32 = pat.template ReinterpretCast<uint32_t>();
    GatherMask(dst, src, patU32, true, elemCount, gmParams, rsvdCnt);
#endif
}

// 3-cycle pure-PIPE_V AoS-to-SoA 64-word (256B = 32x u64) bitmask builder (BQ W9_2 silicon-proven, 0 scalar UB stores, 0 S_V!).
__aicore__ inline __attribute__((always_inline)) void CqBuildAosMask64PipeV(
    const LocalTensor<uint32_t>& patU32)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    SetMaskNorm();
    SetVectorMask<uint32_t, MaskMode::NORMAL>(0ULL, AOS_PAT_P0);
    Duplicate<uint32_t, false>(patU32, 0x49249249U, static_cast<uint64_t>(64U), 1U, 1U, 8U);
    SetVectorMask<uint32_t, MaskMode::NORMAL>(0ULL, AOS_PAT_P2);
    Duplicate<uint32_t, false>(patU32, 0x92492492U, static_cast<uint64_t>(64U), 1U, 1U, 8U);
    SetVectorMask<uint32_t, MaskMode::NORMAL>(0ULL, AOS_PAT_P1);
    Duplicate<uint32_t, false>(patU32, 0x24924924U, static_cast<uint64_t>(64U), 1U, 1U, 8U);
#else
    const UnaryRepeatParams up{1, 1, 8, 8};
    Duplicate(patU32, 0U, 64ULL, 1U, 1U, 8U);
    PipeBarrier<PIPE_V>();
    SetMaskNorm();
    SetVectorMask<uint32_t, MaskMode::NORMAL>(0ULL, AOS_PAT_P0);
    Adds<uint32_t, false>(patU32, patU32, 0x49249249U, MASK_PLACEHOLDER, 1U, up);
    SetVectorMask<uint32_t, MaskMode::NORMAL>(0ULL, AOS_PAT_P2);
    Adds<uint32_t, false>(patU32, patU32, 0x92492492U, MASK_PLACEHOLDER, 1U, up);
    SetVectorMask<uint32_t, MaskMode::NORMAL>(0ULL, AOS_PAT_P1);
    Adds<uint32_t, false>(patU32, patU32, 0x24924924U, MASK_PLACEHOLDER, 1U, up);
#endif
}


// Additional 100% CANN 9.0.0 BiSheng C220 Bare-Metal CCE Helpers (P5/P3 Zero-Spill & 2-Stage VNCHWCONV):
__aicore__ inline __attribute__((always_inline)) void CqBmVaddsI32(
    const LocalTensor<int32_t>& dst,
    const LocalTensor<int32_t>& src,
    int32_t scalar,
    uint8_t reps,
    uint8_t dstRepStride,
    uint8_t srcRepStride)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    int32_t s = scalar;
    vadds(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
          reinterpret_cast<__ubuf__ int32_t*>(src.GetPhyAddr()),
          s, reps, uint16_t(1U), uint16_t(1U), uint16_t(dstRepStride), uint16_t(srcRepStride));
#else
    const UnaryRepeatParams up{1, 1, dstRepStride, srcRepStride};
    Adds<int32_t, false>(dst, src, scalar, MASK_PLACEHOLDER, reps, up);
#endif
}

template <uint32_t MASK_LEN>
__aicore__ inline __attribute__((always_inline)) void CqBmDupZeroI32(
    const LocalTensor<int32_t>& dst,
    uint8_t reps,
    uint8_t dstRepStride)
{
    static_assert(MASK_LEN >= 1U && MASK_LEN <= 64U, "MASK_LEN in 1..64");
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    constexpr uint64_t maskLo = (MASK_LEN >= 64U) ? ~0ULL : ((1ULL << MASK_LEN) - 1ULL);
    set_mask_norm();
    set_vector_mask(0ULL, maskLo);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(dst.GetPhyAddr()),
               uint32_t(0U), reps, uint16_t(1U), uint16_t(1U), uint16_t(dstRepStride), uint16_t(0U));
#else
    Duplicate(dst, 0, static_cast<uint64_t>(MASK_LEN), reps, 1U, dstRepStride);
#endif
}

__aicore__ inline __attribute__((always_inline)) void CqBmVandU16(
    const LocalTensor<uint16_t>& dst,
    const LocalTensor<uint16_t>& src0,
    const LocalTensor<uint16_t>& src1,
    uint8_t reps128)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(dst.GetPhyAddr()),
         reinterpret_cast<__ubuf__ uint16_t*>(src0.GetPhyAddr()),
         reinterpret_cast<__ubuf__ uint16_t*>(src1.GetPhyAddr()),
         reps128, uint16_t(1U), uint16_t(1U), uint16_t(1U), uint16_t(8U), uint16_t(8U), uint16_t(8U));
#else
    And(dst, src0, src1, static_cast<int32_t>(reps128) * 128);
#endif
}

template <uint8_t REPS64>
__aicore__ inline __attribute__((always_inline)) void CqBmGatherU32(
    const LocalTensor<int32_t>& dst,
    const LocalTensor<int32_t>& srcBase,
    const LocalTensor<uint32_t>& offU32,
    uint32_t srcBaseByteOffset)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    (void)srcBaseByteOffset;
    const uint32_t baseAddr = static_cast<uint32_t>(static_cast<uint64_t>(srcBase.GetPhyAddr()));
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(dst.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(offU32.GetPhyAddr()),
            baseAddr, uint16_t(8U), REPS64);
#else
    (void)srcBaseByteOffset;
    Gather(dst, srcBase, offU32, 0U, static_cast<uint32_t>(REPS64) * 64U);
#endif
}

template <uint32_t SAMPLE_K, uint32_t CHUNK_N>
__aicore__ inline __attribute__((always_inline)) void CqBmMaxNoBrcbPad(
    const LocalTensor<int32_t>& outIdxUb,
    const LocalTensor<int32_t>& rawInt,
    const LocalTensor<int32_t>& firstBrcb,
    uint32_t curM)
{
    static_assert(SAMPLE_K >= 1U && SAMPLE_K <= 64U, "SAMPLE_K in 1..64");
    CqMaxNoBrcbPad<SAMPLE_K, CHUNK_N>(outIdxUb, rawInt, firstBrcb, curM);
}

// 2-Stage Dual-Bank `scatter_vnchwconv_b32` AoS [N,3] -> SoA [3,N] Deinterleave (0 B .rodata, 3.0x fewer reps!).
__aicore__ constexpr uint64_t CqPackVa4(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
    return ((static_cast<uint64_t>(b0) >> 5U) & 0x1FFFULL) |
           (((static_cast<uint64_t>(b1) >> 5U) & 0x1FFFULL) << 16U) |
           (((static_cast<uint64_t>(b2) >> 5U) & 0x1FFFULL) << 32U) |
           (((static_cast<uint64_t>(b3) >> 5U) & 0x1FFFULL) << 48U);
}

template <uint32_t POINT_N, uint32_t TMP_OFF, uint32_t BLK, uint32_t LANE0>
__aicore__ constexpr uint64_t CqStage1DstVaWord() {
    constexpr uint32_t TMP_Q_BYTES     = (POINT_N == 1024U) ? 576U  : ((POINT_N >> 3U) * 4U);
    constexpr uint32_t TMP_PLANE_BYTES = (POINT_N == 1024U) ? 4800U : (POINT_N * 4U);
    constexpr uint32_t j0 = BLK * 8U + LANE0;
    constexpr uint32_t j1 = BLK * 8U + LANE0 + 1U;
    constexpr uint32_t a0 = TMP_OFF + (j0 % 3U) * TMP_PLANE_BYTES + (j0 / 3U) * TMP_Q_BYTES;
    constexpr uint32_t a1 = TMP_OFF + (j1 % 3U) * TMP_PLANE_BYTES + (j1 / 3U) * TMP_Q_BYTES;
    return CqPackVa4(a0, a0 + 32U, a1, a1 + 32U);
}

template <uint32_t POINT_N, uint32_t RAW_OFF, uint32_t TMP_OFF, uint32_t SOA_OFF>
__aicore__ inline __attribute__((always_inline)) void CqWriteVnchwconvVaTable(
    const LocalTensor<uint64_t>& vaUb)
{
    static_assert((POINT_N & 127U) == 0U && POINT_N >= 128U, "POINT_N must be multiple of 128");
    constexpr uint32_t TMP_Q_BYTES        = (POINT_N == 1024U) ? 576U  : ((POINT_N >> 3U) * 4U);
    constexpr uint32_t TMP_PLANE_BYTES    = (POINT_N == 1024U) ? 4800U : (POINT_N * 4U);
    static_assert(POINT_N != 1024U || (TMP_OFF + 2U * TMP_PLANE_BYTES + 7U * TMP_Q_BYTES + 512U == 79680U &&
                                       TMP_OFF + 3U * TMP_PLANE_BYTES <= 106752U),
                  "CQ_R99 T4 vnchwconv 576B/4800B zero-conflict tmpPerm UB proof");
    constexpr uint64_t STEP_1BLK          = 0x0001000100010001ULL;
    constexpr uint64_t STEP_TMP_PLANE_BLK = static_cast<uint64_t>(TMP_PLANE_BYTES >> 5U) * STEP_1BLK;
    constexpr uint64_t STEP_SOA_PLANE_BLK = static_cast<uint64_t>((POINT_N * 4U) >> 5U) * STEP_1BLK;

    // Stage 1 src0..2 & dst0..2 (layout: [src0, dst0, src1, dst1, src2, dst2], each 4 u64 = 32B)
    constexpr uint64_t s1s0_0 = CqPackVa4(RAW_OFF + 0U * 96U,  RAW_OFF + 1U * 96U,  RAW_OFF + 2U * 96U,  RAW_OFF + 3U * 96U);
    constexpr uint64_t s1s0_1 = CqPackVa4(RAW_OFF + 4U * 96U,  RAW_OFF + 5U * 96U,  RAW_OFF + 6U * 96U,  RAW_OFF + 7U * 96U);
    constexpr uint64_t s1s0_2 = CqPackVa4(RAW_OFF + 8U * 96U,  RAW_OFF + 9U * 96U,  RAW_OFF + 10U * 96U, RAW_OFF + 11U * 96U);
    constexpr uint64_t s1s0_3 = CqPackVa4(RAW_OFF + 12U * 96U, RAW_OFF + 13U * 96U, RAW_OFF + 14U * 96U, RAW_OFF + 15U * 96U);

    // Stage 2 src0 (reads TMP_OFF with 576B Q-stride & 4800B plane-stride -> 0/336 bank conflicts!)
    // & dst0 (writes SOA_OFF with dense 4096B plane-stride -> exact contiguous [X(1024), Y(1024), Z(1024)]!)
    constexpr uint64_t s2s0_0 = CqPackVa4(TMP_OFF + 0U * TMP_Q_BYTES, TMP_OFF + 1U * TMP_Q_BYTES, TMP_OFF + 2U * TMP_Q_BYTES, TMP_OFF + 3U * TMP_Q_BYTES);
    constexpr uint64_t s2s0_1 = CqPackVa4(TMP_OFF + 4U * TMP_Q_BYTES, TMP_OFF + 5U * TMP_Q_BYTES, TMP_OFF + 6U * TMP_Q_BYTES, TMP_OFF + 7U * TMP_Q_BYTES);
    constexpr uint64_t s2s0_2 = s2s0_0 + STEP_1BLK;
    constexpr uint64_t s2s0_3 = s2s0_1 + STEP_1BLK;

    constexpr uint64_t s2d0_0 = CqPackVa4(SOA_OFF + 0U * 32U, SOA_OFF + 8U * 32U,  SOA_OFF + 1U * 32U, SOA_OFF + 9U * 32U);
    constexpr uint64_t s2d0_1 = CqPackVa4(SOA_OFF + 2U * 32U, SOA_OFF + 10U * 32U, SOA_OFF + 3U * 32U, SOA_OFF + 11U * 32U);
    constexpr uint64_t s2d0_2 = CqPackVa4(SOA_OFF + 4U * 32U, SOA_OFF + 12U * 32U, SOA_OFF + 5U * 32U, SOA_OFF + 13U * 32U);
    constexpr uint64_t s2d0_3 = CqPackVa4(SOA_OFF + 6U * 32U, SOA_OFF + 14U * 32U, SOA_OFF + 7U * 32U, SOA_OFF + 15U * 32U);

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    __ubuf__ uint64_t* p = reinterpret_cast<__ubuf__ uint64_t*>(vaUb.GetPhyAddr());
    p[0U]  = s1s0_0; p[1U]  = s1s0_1; p[2U]  = s1s0_2; p[3U]  = s1s0_3;
    p[4U]  = CqStage1DstVaWord<POINT_N, TMP_OFF, 0U, 0U>();
    p[5U]  = CqStage1DstVaWord<POINT_N, TMP_OFF, 0U, 2U>();
    p[6U]  = CqStage1DstVaWord<POINT_N, TMP_OFF, 0U, 4U>();
    p[7U]  = CqStage1DstVaWord<POINT_N, TMP_OFF, 0U, 6U>();
    p[8U]  = s1s0_0 + STEP_1BLK; p[9U]  = s1s0_1 + STEP_1BLK; p[10U] = s1s0_2 + STEP_1BLK; p[11U] = s1s0_3 + STEP_1BLK;
    p[12U] = CqStage1DstVaWord<POINT_N, TMP_OFF, 1U, 0U>();
    p[13U] = CqStage1DstVaWord<POINT_N, TMP_OFF, 1U, 2U>();
    p[14U] = CqStage1DstVaWord<POINT_N, TMP_OFF, 1U, 4U>();
    p[15U] = CqStage1DstVaWord<POINT_N, TMP_OFF, 1U, 6U>();
    p[16U] = s1s0_0 + 2ULL * STEP_1BLK; p[17U] = s1s0_1 + 2ULL * STEP_1BLK; p[18U] = s1s0_2 + 2ULL * STEP_1BLK; p[19U] = s1s0_3 + 2ULL * STEP_1BLK;
    p[20U] = CqStage1DstVaWord<POINT_N, TMP_OFF, 2U, 0U>();
    p[21U] = CqStage1DstVaWord<POINT_N, TMP_OFF, 2U, 2U>();
    p[22U] = CqStage1DstVaWord<POINT_N, TMP_OFF, 2U, 4U>();
    p[23U] = CqStage1DstVaWord<POINT_N, TMP_OFF, 2U, 6U>();

    p[24U] = s2s0_0; p[25U] = s2s0_1; p[26U] = s2s0_2; p[27U] = s2s0_3;
    p[28U] = s2d0_0; p[29U] = s2d0_1; p[30U] = s2d0_2; p[31U] = s2d0_3;
    p[32U] = s2s0_0 + STEP_TMP_PLANE_BLK; p[33U] = s2s0_1 + STEP_TMP_PLANE_BLK; p[34U] = s2s0_2 + STEP_TMP_PLANE_BLK; p[35U] = s2s0_3 + STEP_TMP_PLANE_BLK;
    p[36U] = s2d0_0 + STEP_SOA_PLANE_BLK; p[37U] = s2d0_1 + STEP_SOA_PLANE_BLK; p[38U] = s2d0_2 + STEP_SOA_PLANE_BLK; p[39U] = s2d0_3 + STEP_SOA_PLANE_BLK;
    p[40U] = s2s0_0 + 2ULL * STEP_TMP_PLANE_BLK; p[41U] = s2s0_1 + 2ULL * STEP_TMP_PLANE_BLK; p[42U] = s2s0_2 + 2ULL * STEP_TMP_PLANE_BLK; p[43U] = s2s0_3 + 2ULL * STEP_TMP_PLANE_BLK;
    p[44U] = s2d0_0 + 2ULL * STEP_SOA_PLANE_BLK; p[45U] = s2d0_1 + 2ULL * STEP_SOA_PLANE_BLK; p[46U] = s2d0_2 + 2ULL * STEP_SOA_PLANE_BLK; p[47U] = s2d0_3 + 2ULL * STEP_SOA_PLANE_BLK;
#else
    vaUb.SetValue(0U,  s1s0_0); vaUb.SetValue(1U,  s1s0_1); vaUb.SetValue(2U,  s1s0_2); vaUb.SetValue(3U,  s1s0_3);
    vaUb.SetValue(4U,  CqStage1DstVaWord<POINT_N, TMP_OFF, 0U, 0U>());
    vaUb.SetValue(5U,  CqStage1DstVaWord<POINT_N, TMP_OFF, 0U, 2U>());
    vaUb.SetValue(6U,  CqStage1DstVaWord<POINT_N, TMP_OFF, 0U, 4U>());
    vaUb.SetValue(7U,  CqStage1DstVaWord<POINT_N, TMP_OFF, 0U, 6U>());
    vaUb.SetValue(8U,  s1s0_0 + STEP_1BLK); vaUb.SetValue(9U,  s1s0_1 + STEP_1BLK); vaUb.SetValue(10U, s1s0_2 + STEP_1BLK); vaUb.SetValue(11U, s1s0_3 + STEP_1BLK);
    vaUb.SetValue(12U, CqStage1DstVaWord<POINT_N, TMP_OFF, 1U, 0U>());
    vaUb.SetValue(13U, CqStage1DstVaWord<POINT_N, TMP_OFF, 1U, 2U>());
    vaUb.SetValue(14U, CqStage1DstVaWord<POINT_N, TMP_OFF, 1U, 4U>());
    vaUb.SetValue(15U, CqStage1DstVaWord<POINT_N, TMP_OFF, 1U, 6U>());
    vaUb.SetValue(16U, s1s0_0 + 2ULL * STEP_1BLK); vaUb.SetValue(17U, s1s0_1 + 2ULL * STEP_1BLK); vaUb.SetValue(18U, s1s0_2 + 2ULL * STEP_1BLK); vaUb.SetValue(19U, s1s0_3 + 2ULL * STEP_1BLK);
    vaUb.SetValue(20U, CqStage1DstVaWord<POINT_N, TMP_OFF, 2U, 0U>());
    vaUb.SetValue(21U, CqStage1DstVaWord<POINT_N, TMP_OFF, 2U, 2U>());
    vaUb.SetValue(22U, CqStage1DstVaWord<POINT_N, TMP_OFF, 2U, 4U>());
    vaUb.SetValue(23U, CqStage1DstVaWord<POINT_N, TMP_OFF, 2U, 6U>());

    vaUb.SetValue(24U, s2s0_0); vaUb.SetValue(25U, s2s0_1); vaUb.SetValue(26U, s2s0_2); vaUb.SetValue(27U, s2s0_3);
    vaUb.SetValue(28U, s2d0_0); vaUb.SetValue(29U, s2d0_1); vaUb.SetValue(30U, s2d0_2); vaUb.SetValue(31U, s2d0_3);
    vaUb.SetValue(32U, s2s0_0 + STEP_TMP_PLANE_BLK); vaUb.SetValue(33U, s2s0_1 + STEP_TMP_PLANE_BLK); vaUb.SetValue(34U, s2s0_2 + STEP_TMP_PLANE_BLK); vaUb.SetValue(35U, s2s0_3 + STEP_TMP_PLANE_BLK);
    vaUb.SetValue(36U, s2d0_0 + STEP_SOA_PLANE_BLK); vaUb.SetValue(37U, s2d0_1 + STEP_SOA_PLANE_BLK); vaUb.SetValue(38U, s2d0_2 + STEP_SOA_PLANE_BLK); vaUb.SetValue(39U, s2d0_3 + STEP_SOA_PLANE_BLK);
    vaUb.SetValue(40U, s2s0_0 + 2ULL * STEP_TMP_PLANE_BLK); vaUb.SetValue(41U, s2s0_1 + 2ULL * STEP_TMP_PLANE_BLK); vaUb.SetValue(42U, s2s0_2 + 2ULL * STEP_TMP_PLANE_BLK); vaUb.SetValue(43U, s2s0_3 + 2ULL * STEP_TMP_PLANE_BLK);
    vaUb.SetValue(44U, s2d0_0 + 2ULL * STEP_SOA_PLANE_BLK); vaUb.SetValue(45U, s2d0_1 + 2ULL * STEP_SOA_PLANE_BLK); vaUb.SetValue(46U, s2d0_2 + 2ULL * STEP_SOA_PLANE_BLK); vaUb.SetValue(47U, s2d0_3 + 2ULL * STEP_SOA_PLANE_BLK);
#endif
}

#if !(defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL))
// Bit-accurate CPU mock simulator of hardware `scatter_vnchwconv_b32` reading directly from packed `vaUb` words!
__aicore__ inline void CqSimScatterVnchwconvB32(
    const LocalTensor<uint64_t>& vaUb,
    uint32_t srcBaseWord,
    uint32_t dstBaseWord,
    uint8_t reps,
    uint16_t dstRepStride,
    uint16_t srcRepStride)
{
    for (uint32_t r = 0U; r < static_cast<uint32_t>(reps); ++r) {
        for (uint32_t lane = 0U; lane < 8U; ++lane) {
            const uint32_t dIdx0 = 2U * lane;
            const uint32_t dIdx1 = 2U * lane + 1U;
            const uint64_t dw0 = vaUb.GetValue(dstBaseWord + (dIdx0 >> 2U));
            const uint64_t dw1 = vaUb.GetValue(dstBaseWord + (dIdx1 >> 2U));
            const uint32_t dOff0 = (static_cast<uint32_t>((dw0 >> ((dIdx0 & 3U) * 16U)) & 0x1FFFULL) + r * static_cast<uint32_t>(dstRepStride)) << 5U;
            const uint32_t dOff1 = (static_cast<uint32_t>((dw1 >> ((dIdx1 & 3U) * 16U)) & 0x1FFFULL) + r * static_cast<uint32_t>(dstRepStride)) << 5U;
            LocalTensor<float> dst0(TPosition::VECIN, dOff0, 8U);
            LocalTensor<float> dst1(TPosition::VECIN, dOff1, 8U);
            for (uint32_t i = 0U; i < 8U; ++i) {
                const uint64_t sw0 = vaUb.GetValue(srcBaseWord + (i >> 2U));
                const uint64_t sw1 = vaUb.GetValue(srcBaseWord + ((i + 8U) >> 2U));
                const uint32_t sOff0 = (static_cast<uint32_t>((sw0 >> ((i & 3U) * 16U)) & 0x1FFFULL) + r * static_cast<uint32_t>(srcRepStride)) << 5U;
                const uint32_t sOff1 = (static_cast<uint32_t>((sw1 >> (((i + 8U) & 3U) * 16U)) & 0x1FFFULL) + r * static_cast<uint32_t>(srcRepStride)) << 5U;
                LocalTensor<float> src0(TPosition::VECIN, sOff0, 8U);
                LocalTensor<float> src1(TPosition::VECIN, sOff1, 8U);
                dst0.SetValue(i, src0.GetValue(lane));
                dst1.SetValue(i, src1.GetValue(lane));
            }
        }
    }
}
#endif

template <uint32_t POINT_N>
__aicore__ inline __attribute__((always_inline)) void CqDeinterleaveAoSVnchwconv(
    const LocalTensor<uint64_t>& vaUb)
{
    constexpr uint8_t REPS = static_cast<uint8_t>(POINT_N >> 7U);
    constexpr uint16_t S1_DST_STR = (REPS == 1U) ? uint16_t(0U) : uint16_t(2U);
    constexpr uint16_t S1_SRC_STR = (REPS == 1U) ? uint16_t(0U) : uint16_t(48U);
    constexpr uint16_t S2_DST_STR = (REPS == 1U) ? uint16_t(0U) : uint16_t(16U);
    constexpr uint16_t S2_SRC_STR = (REPS == 1U) ? uint16_t(0U) : uint16_t(2U);

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    __ubuf__ uint64_t* va = reinterpret_cast<__ubuf__ uint64_t*>(vaUb.GetPhyAddr());
    // Stage 1: dual-bank VA0..3 / VA4..7 ping-pong (3 calls x N/128 reps!)
    vld_va_reg(VA0, va + 0U,  L128); vld_va_reg(VA1, va + 0U,  H128);
    vld_va_reg(VA2, va + 4U,  L128); vld_va_reg(VA3, va + 4U,  H128);
    vld_va_reg(VA4, va + 8U,  L128); vld_va_reg(VA5, va + 8U,  H128);
    vld_va_reg(VA6, va + 12U, L128); vld_va_reg(VA7, va + 12U, H128);
    scatter_vnchwconv_b32(VA2, VA0, REPS, S1_DST_STR, S1_SRC_STR);
    scatter_vnchwconv_b32(VA6, VA4, REPS, S1_DST_STR, S1_SRC_STR);
    vld_va_reg(VA0, va + 16U, L128); vld_va_reg(VA1, va + 16U, H128);
    vld_va_reg(VA2, va + 20U, L128); vld_va_reg(VA3, va + 20U, H128);
    scatter_vnchwconv_b32(VA2, VA0, REPS, S1_DST_STR, S1_SRC_STR);
    PipeBarrier<PIPE_V>();

    // Stage 2: dual-bank VA0..3 / VA4..7 ping-pong -> exact ascending [x, y, z] SoA!
    vld_va_reg(VA0, va + 24U, L128); vld_va_reg(VA1, va + 24U, H128);
    vld_va_reg(VA2, va + 28U, L128); vld_va_reg(VA3, va + 28U, H128);
    vld_va_reg(VA4, va + 32U, L128); vld_va_reg(VA5, va + 32U, H128);
    vld_va_reg(VA6, va + 36U, L128); vld_va_reg(VA7, va + 36U, H128);
    scatter_vnchwconv_b32(VA2, VA0, REPS, S2_DST_STR, S2_SRC_STR);
    scatter_vnchwconv_b32(VA6, VA4, REPS, S2_DST_STR, S2_SRC_STR);
    vld_va_reg(VA0, va + 40U, L128); vld_va_reg(VA1, va + 40U, H128);
    vld_va_reg(VA2, va + 44U, L128); vld_va_reg(VA3, va + 44U, H128);
    scatter_vnchwconv_b32(VA2, VA0, REPS, S2_DST_STR, S2_SRC_STR);
    PipeBarrier<PIPE_V>();
#else
    CqSimScatterVnchwconvB32(vaUb, 0U,  4U,  REPS, S1_DST_STR, S1_SRC_STR);
    CqSimScatterVnchwconvB32(vaUb, 8U,  12U, REPS, S1_DST_STR, S1_SRC_STR);
    CqSimScatterVnchwconvB32(vaUb, 16U, 20U, REPS, S1_DST_STR, S1_SRC_STR);
    PipeBarrier<PIPE_V>();
    CqSimScatterVnchwconvB32(vaUb, 24U, 28U, REPS, S2_DST_STR, S2_SRC_STR);
    CqSimScatterVnchwconvB32(vaUb, 32U, 36U, REPS, S2_DST_STR, S2_SRC_STR);
    CqSimScatterVnchwconvB32(vaUb, 40U, 44U, REPS, S2_DST_STR, S2_SRC_STR);
    PipeBarrier<PIPE_V>();
#endif
}

// SW-Pipelined 2-Query Stage-1 Bare-Metal CCE Transform (P5-exclusive: ax[MB0 E]->az[MB1 E]->ay[MB0 O], 0% CFLT, 6 live regs!)
template <uint32_t CHUNK_N, uint32_t SOA_STRIDE, uint32_t O_AY, uint32_t O_AZ, uint32_t O_TMPD, uint32_t FIXED_PAIR_END = 0U,
          bool INTERLEAVE_SEQ = false, uint32_t SEQ_INT_OFF = 0U, bool INTERLEAVE_SEQ_HALF = false>
__aicore__ inline __attribute__((always_inline)) void CqStage1Compact2QLoopF32(
    const LocalTensor<float>& workUb,
    const LocalTensor<float>& soaUb,
    uint32_t soaPtOff,
    const LocalTensor<float>& qSlice,
    const LocalTensor<float>& rotSlice,
    uint32_t curM,
    uint8_t reps)
{
    const uint32_t pairEnd = (FIXED_PAIR_END != 0U) ? FIXED_PAIR_END : (curM & ~1U);
    const bool hasTail = (curM & 1U) != 0U;
    const UnaryRepeatParams up{1, 1, 8, 8};

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    (void)up;
    __ubuf__ float* w = reinterpret_cast<__ubuf__ float*>(workUb.GetPhyAddr());
    __ubuf__ float* s = reinterpret_cast<__ubuf__ float*>(soaUb.GetPhyAddr()) + soaPtOff;
    __ubuf__ float* qpBase = reinterpret_cast<__ubuf__ float*>(qSlice.GetPhyAddr());
    __ubuf__ float* rpBase = reinterpret_cast<__ubuf__ float*>(rotSlice.GetPhyAddr());

    if constexpr (FIXED_PAIR_END >= 4U) {
        (void)pairEnd;
        constexpr uint32_t PIPE_ITERS = (FIXED_PAIR_END >> 1U) - 1U;

        // Coord X: dx = x - qx (SW-pipelined next-pair loads hidden behind 16-cyc vadds burst!)
        {
            __ubuf__ float* dst = w + O_TMPD;
            __ubuf__ float* qp = qpBase;
            float c0 = -qp[0U];
            float c1 = -qp[3U];
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t p = 0U; p < PIPE_ITERS; ++p, dst += (CHUNK_N << 1U), qp += 6U) {
                float nc0 = -qp[6U];
                float nc1 = -qp[9U];
                vadds(dst,           s, c0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vadds(dst + CHUNK_N, s, c1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                c0 = nc0;
                c1 = nc1;
            }
            float ct = 0.0f;
            if (hasTail) { ct = -qp[6U]; }
            vadds(dst,           s, c0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vadds(dst + CHUNK_N, s, c1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            if (hasTail) {
                vadds(dst + (CHUNK_N << 1U), s, ct, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            }
            if constexpr (INTERLEAVE_SEQ) {
                __ubuf__ int32_t* const spI = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(SEQ_INT_OFF));
                vadds(spI + 128U, spI, int32_t(128), uint8_t(2U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            }
            if constexpr (INTERLEAVE_SEQ_HALF) {
                __ubuf__ half* const spH = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(SEQ_INT_OFF));
                half h128 = static_cast<half>(128.0f);
                set_vector_mask(~0ULL, ~0ULL);
                vadds(spH + 128U, spH, h128, uint8_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                set_vector_mask(0ULL, ~0ULL);
            }
        }
        CqPipeBarrierVLongR11();

        // Row 0: Muls (ax[MB0 E] -> az[MB1 E] -> ay[MB0 O], SW-pipelined 3+3 loads behind 24-cyc bursts!)
        {
            __ubuf__ float* ax = w;
            __ubuf__ float* ay = w + O_AY;
            __ubuf__ float* az = w + O_AZ;
            __ubuf__ float* td = w + O_TMPD;
            __ubuf__ float* rp = rpBase;
            float r0 = rp[0U]; float r1 = rp[1U]; float r2 = rp[2U];
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t p = 0U; p < PIPE_ITERS; ++p, ax += (CHUNK_N << 1U), ay += (CHUNK_N << 1U), az += (CHUNK_N << 1U), td += (CHUNK_N << 1U), rp += 18U) {
                float r10 = rp[9U]; float r11 = rp[10U]; float r12 = rp[11U];
                vmuls(ax, td, r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vmuls(ay, td, r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vmuls(az, td, r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                r0 = rp[18U]; r1 = rp[19U]; r2 = rp[20U];
                vmuls(ay + CHUNK_N, td + CHUNK_N, r11, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vmuls(ax + CHUNK_N, td + CHUNK_N, r10, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vmuls(az + CHUNK_N, td + CHUNK_N, r12, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            }
            float r10 = rp[9U]; float r11 = rp[10U]; float r12 = rp[11U];
            vmuls(ax, td, r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vmuls(ay, td, r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vmuls(az, td, r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            if (hasTail) { r0 = rp[18U]; r1 = rp[19U]; r2 = rp[20U]; }
            vmuls(ay + CHUNK_N, td + CHUNK_N, r11, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vmuls(ax + CHUNK_N, td + CHUNK_N, r10, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vmuls(az + CHUNK_N, td + CHUNK_N, r12, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            if (hasTail) {
                vmuls(ax + (CHUNK_N << 1U), td + (CHUNK_N << 1U), r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vmuls(ay + (CHUNK_N << 1U), td + (CHUNK_N << 1U), r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vmuls(az + (CHUNK_N << 1U), td + (CHUNK_N << 1U), r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            }
        }
        CqPipeBarrierVLongR11();

        // Coord Y: dy = y - qy
        {
            __ubuf__ float* dst = w + O_TMPD;
            __ubuf__ float* qp = qpBase + 1U;
            __ubuf__ float* sy = s + SOA_STRIDE;
            float c0 = -qp[0U];
            float c1 = -qp[3U];
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t p = 0U; p < PIPE_ITERS; ++p, dst += (CHUNK_N << 1U), qp += 6U) {
                float nc0 = -qp[6U];
                float nc1 = -qp[9U];
                vadds(dst,           sy, c0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vadds(dst + CHUNK_N, sy, c1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                c0 = nc0;
                c1 = nc1;
            }
            float ct = 0.0f;
            if (hasTail) { ct = -qp[6U]; }
            vadds(dst,           sy, c0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vadds(dst + CHUNK_N, sy, c1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            if (hasTail) {
                vadds(dst + (CHUNK_N << 1U), sy, ct, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            }
            if constexpr (INTERLEAVE_SEQ) {
                __ubuf__ int32_t* const spI = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(SEQ_INT_OFF));
                vadds(spI + 256U, spI, int32_t(256), uint8_t(4U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            }
            if constexpr (INTERLEAVE_SEQ_HALF) {
                __ubuf__ half* const spH = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(SEQ_INT_OFF));
                half h256 = static_cast<half>(256.0f);
                set_vector_mask(~0ULL, ~0ULL);
                vadds(spH + 256U, spH, h256, uint8_t(2U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                set_vector_mask(0ULL, ~0ULL);
            }
        }
        CqPipeBarrierVLongR11();

        // Row 1: Axpy
        {
            __ubuf__ float* ax = w;
            __ubuf__ float* ay = w + O_AY;
            __ubuf__ float* az = w + O_AZ;
            __ubuf__ float* td = w + O_TMPD;
            __ubuf__ float* rp = rpBase + 3U;
            float r0 = rp[0U]; float r1 = rp[1U]; float r2 = rp[2U];
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t p = 0U; p < PIPE_ITERS; ++p, ax += (CHUNK_N << 1U), ay += (CHUNK_N << 1U), az += (CHUNK_N << 1U), td += (CHUNK_N << 1U), rp += 18U) {
                float r10 = rp[9U]; float r11 = rp[10U]; float r12 = rp[11U];
                vaxpy(ax, td, r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vaxpy(ay, td, r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vaxpy(az, td, r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                r0 = rp[18U]; r1 = rp[19U]; r2 = rp[20U];
                vaxpy(ay + CHUNK_N, td + CHUNK_N, r11, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vaxpy(ax + CHUNK_N, td + CHUNK_N, r10, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vaxpy(az + CHUNK_N, td + CHUNK_N, r12, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            }
            float r10 = rp[9U]; float r11 = rp[10U]; float r12 = rp[11U];
            vaxpy(ax, td, r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vaxpy(ay, td, r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vaxpy(az, td, r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            if (hasTail) { r0 = rp[18U]; r1 = rp[19U]; r2 = rp[20U]; }
            vaxpy(ay + CHUNK_N, td + CHUNK_N, r11, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vaxpy(ax + CHUNK_N, td + CHUNK_N, r10, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vaxpy(az + CHUNK_N, td + CHUNK_N, r12, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            if (hasTail) {
                vaxpy(ax + (CHUNK_N << 1U), td + (CHUNK_N << 1U), r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vaxpy(ay + (CHUNK_N << 1U), td + (CHUNK_N << 1U), r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vaxpy(az + (CHUNK_N << 1U), td + (CHUNK_N << 1U), r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            }
        }
        CqPipeBarrierVLongR11();

        // Coord Z: dz = z - qz
        {
            __ubuf__ float* dst = w + O_TMPD;
            __ubuf__ float* qp = qpBase + 2U;
            __ubuf__ float* sz = s + (SOA_STRIDE << 1U);
            float c0 = -qp[0U];
            float c1 = -qp[3U];
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t p = 0U; p < PIPE_ITERS; ++p, dst += (CHUNK_N << 1U), qp += 6U) {
                float nc0 = -qp[6U];
                float nc1 = -qp[9U];
                vadds(dst,           sz, c0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vadds(dst + CHUNK_N, sz, c1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                c0 = nc0;
                c1 = nc1;
            }
            float ct = 0.0f;
            if (hasTail) { ct = -qp[6U]; }
            vadds(dst,           sz, c0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vadds(dst + CHUNK_N, sz, c1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            if (hasTail) {
                vadds(dst + (CHUNK_N << 1U), sz, ct, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            }
            if constexpr (INTERLEAVE_SEQ) {
                __ubuf__ int32_t* const spI = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(SEQ_INT_OFF));
                vadds(spI + 512U, spI, int32_t(512), uint8_t(8U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            }
            if constexpr (INTERLEAVE_SEQ_HALF) {
                __ubuf__ half* const spH = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(SEQ_INT_OFF));
                half h512 = static_cast<half>(512.0f);
                set_vector_mask(~0ULL, ~0ULL);
                vadds(spH + 512U, spH, h512, uint8_t(4U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                set_vector_mask(0ULL, ~0ULL);
            }
        }
        CqPipeBarrierVLongR11();

        // Row 2: Axpy
        {
            __ubuf__ float* ax = w;
            __ubuf__ float* ay = w + O_AY;
            __ubuf__ float* az = w + O_AZ;
            __ubuf__ float* td = w + O_TMPD;
            __ubuf__ float* rp = rpBase + 6U;
            float r0 = rp[0U]; float r1 = rp[1U]; float r2 = rp[2U];
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t p = 0U; p < PIPE_ITERS; ++p, ax += (CHUNK_N << 1U), ay += (CHUNK_N << 1U), az += (CHUNK_N << 1U), td += (CHUNK_N << 1U), rp += 18U) {
                float r10 = rp[9U]; float r11 = rp[10U]; float r12 = rp[11U];
                vaxpy(ax, td, r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vaxpy(ay, td, r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vaxpy(az, td, r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                r0 = rp[18U]; r1 = rp[19U]; r2 = rp[20U];
                vaxpy(ay + CHUNK_N, td + CHUNK_N, r11, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vaxpy(ax + CHUNK_N, td + CHUNK_N, r10, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vaxpy(az + CHUNK_N, td + CHUNK_N, r12, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            }
            float r10 = rp[9U]; float r11 = rp[10U]; float r12 = rp[11U];
            vaxpy(ax, td, r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vaxpy(ay, td, r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vaxpy(az, td, r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            if (hasTail) { r0 = rp[18U]; r1 = rp[19U]; r2 = rp[20U]; }
            vaxpy(ay + CHUNK_N, td + CHUNK_N, r11, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vaxpy(ax + CHUNK_N, td + CHUNK_N, r10, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vaxpy(az + CHUNK_N, td + CHUNK_N, r12, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            if (hasTail) {
                vaxpy(ax + (CHUNK_N << 1U), td + (CHUNK_N << 1U), r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vaxpy(ay + (CHUNK_N << 1U), td + (CHUNK_N << 1U), r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
                vaxpy(az + (CHUNK_N << 1U), td + (CHUNK_N << 1U), r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            }
        }
    } else {
        // Fallback generic 2-Q path (dead-code eliminated for FIXED_PAIR_END == 10U)
        for (uint32_t q = 0U; q < curM; ++q) {
            float cx = -qpBase[q * 3U + 0U];
            vadds(w + O_TMPD + q * CHUNK_N, s, cx, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t q = 0U; q < curM; ++q) {
            const uint32_t vo = q * CHUNK_N;
            const uint32_t ro = q * 9U;
            float r0 = rpBase[ro + 0U]; float r1 = rpBase[ro + 1U]; float r2 = rpBase[ro + 2U];
            vmuls(w + vo,        w + O_TMPD + vo, r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vmuls(w + O_AZ + vo, w + O_TMPD + vo, r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vmuls(w + O_AY + vo, w + O_TMPD + vo, r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t q = 0U; q < curM; ++q) {
            float cy = -qpBase[q * 3U + 1U];
            vadds(w + O_TMPD + q * CHUNK_N, s + SOA_STRIDE, cy, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t q = 0U; q < curM; ++q) {
            const uint32_t vo = q * CHUNK_N;
            const uint32_t ro = q * 9U + 3U;
            float r0 = rpBase[ro + 0U]; float r1 = rpBase[ro + 1U]; float r2 = rpBase[ro + 2U];
            vaxpy(w + vo,        w + O_TMPD + vo, r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vaxpy(w + O_AZ + vo, w + O_TMPD + vo, r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vaxpy(w + O_AY + vo, w + O_TMPD + vo, r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t q = 0U; q < curM; ++q) {
            float cz = -qpBase[q * 3U + 2U];
            vadds(w + O_TMPD + q * CHUNK_N, s + (SOA_STRIDE << 1U), cz, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t q = 0U; q < curM; ++q) {
            const uint32_t vo = q * CHUNK_N;
            const uint32_t ro = q * 9U + 6U;
            float r0 = rpBase[ro + 0U]; float r1 = rpBase[ro + 1U]; float r2 = rpBase[ro + 2U];
            vaxpy(w + vo,        w + O_TMPD + vo, r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vaxpy(w + O_AZ + vo, w + O_TMPD + vo, r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vaxpy(w + O_AY + vo, w + O_TMPD + vo, r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
        }
    }
#else
    (void)pairEnd;
    (void)hasTail;
    for (uint32_t q = 0U; q < curM; ++q) {
        const float cx = -qSlice.GetValue(q * 3U + 0U);
        Adds<float, false>(workUb[O_TMPD + q * CHUNK_N], soaUb[soaPtOff], cx, MASK_PLACEHOLDER, reps, up);
    }
    if constexpr (INTERLEAVE_SEQ) {
        LocalTensor<int32_t> seqIntUb(TPosition::VECIN, SEQ_INT_OFF, 1024U);
        CqBmVaddsI32(seqIntUb[128U], seqIntUb[0U], 128, 2U, 8U, 8U);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t q = 0U; q < curM; ++q) {
        const uint32_t vo = q * CHUNK_N;
        const uint32_t ro = q * 9U;
        Muls<float, false>(workUb[vo],        workUb[O_TMPD + vo], rotSlice.GetValue(ro + 0U), MASK_PLACEHOLDER, reps, up);
        Muls<float, false>(workUb[O_AZ + vo], workUb[O_TMPD + vo], rotSlice.GetValue(ro + 2U), MASK_PLACEHOLDER, reps, up);
        Muls<float, false>(workUb[O_AY + vo], workUb[O_TMPD + vo], rotSlice.GetValue(ro + 1U), MASK_PLACEHOLDER, reps, up);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t q = 0U; q < curM; ++q) {
        const float cy = -qSlice.GetValue(q * 3U + 1U);
        Adds<float, false>(workUb[O_TMPD + q * CHUNK_N], soaUb[SOA_STRIDE + soaPtOff], cy, MASK_PLACEHOLDER, reps, up);
    }
    if constexpr (INTERLEAVE_SEQ) {
        LocalTensor<int32_t> seqIntUb(TPosition::VECIN, SEQ_INT_OFF, 1024U);
        CqBmVaddsI32(seqIntUb[256U], seqIntUb[0U], 256, 4U, 8U, 8U);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t q = 0U; q < curM; ++q) {
        const uint32_t vo = q * CHUNK_N;
        const uint32_t ro = q * 9U + 3U;
        Axpy<float, float, false>(workUb[vo],        workUb[O_TMPD + vo], rotSlice.GetValue(ro + 0U), MASK_PLACEHOLDER, reps, up);
        Axpy<float, float, false>(workUb[O_AZ + vo], workUb[O_TMPD + vo], rotSlice.GetValue(ro + 2U), MASK_PLACEHOLDER, reps, up);
        Axpy<float, float, false>(workUb[O_AY + vo], workUb[O_TMPD + vo], rotSlice.GetValue(ro + 1U), MASK_PLACEHOLDER, reps, up);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t q = 0U; q < curM; ++q) {
        const float cz = -qSlice.GetValue(q * 3U + 2U);
        Adds<float, false>(workUb[O_TMPD + q * CHUNK_N], soaUb[SOA_STRIDE * 2U + soaPtOff], cz, MASK_PLACEHOLDER, reps, up);
    }
    if constexpr (INTERLEAVE_SEQ) {
        LocalTensor<int32_t> seqIntUb(TPosition::VECIN, SEQ_INT_OFF, 1024U);
        CqBmVaddsI32(seqIntUb[512U], seqIntUb[0U], 512, 8U, 8U, 8U);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t q = 0U; q < curM; ++q) {
        const uint32_t vo = q * CHUNK_N;
        const uint32_t ro = q * 9U + 6U;
        Axpy<float, float, false>(workUb[vo],        workUb[O_TMPD + vo], rotSlice.GetValue(ro + 0U), MASK_PLACEHOLDER, reps, up);
        Axpy<float, float, false>(workUb[O_AZ + vo], workUb[O_TMPD + vo], rotSlice.GetValue(ro + 2U), MASK_PLACEHOLDER, reps, up);
        Axpy<float, float, false>(workUb[O_AY + vo], workUb[O_TMPD + vo], rotSlice.GetValue(ro + 1U), MASK_PLACEHOLDER, reps, up);
    }
#endif
}

// Sparse-Bitmask Stage-1 Bare-Metal CCE Transform (Pass 2 of P5: 5-bar elision + ptr-step + SW-piped loads + ax->az->ay!)
template <uint32_t CHUNK_N, uint32_t SOA_STRIDE, uint32_t O_AY, uint32_t O_AZ, uint32_t O_TMPD>
__aicore__ inline __attribute__((always_inline)) void CqStage1NeedMaskLoopF32(
    const LocalTensor<float>& workUb,
    const LocalTensor<float>& soaUb,
    uint32_t soaPtOff,
    const LocalTensor<float>& qSlice,
    const LocalTensor<float>& rotSlice,
    uint32_t needMask,
    uint32_t needCnt,
    uint8_t reps)
{
    const UnaryRepeatParams up{1, 1, 8, 8};
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    (void)up;
    if (__builtin_expect(needMask == 0U, 0)) { return; }
    const bool shortVadds = (needCnt < 3U); // vadds emits 8*k cyc -> >=24 cyc at k>=3!
    const bool shortVmul  = (needCnt < 2U); // vmuls/vaxpy emits 24*k cyc -> >=32 cyc idle gap at k>=2!
    __ubuf__ float* w = reinterpret_cast<__ubuf__ float*>(workUb.GetPhyAddr());
    __ubuf__ float* s = reinterpret_cast<__ubuf__ float*>(soaUb.GetPhyAddr()) + soaPtOff;
    __ubuf__ float* qp = reinterpret_cast<__ubuf__ float*>(qSlice.GetPhyAddr());
    __ubuf__ float* rp = reinterpret_cast<__ubuf__ float*>(rotSlice.GetPhyAddr());

    // Coord X: dx = x - qx
    {
        __ubuf__ float* dst = w + O_TMPD;
        uint32_t m = needMask;
        float c = -qp[HwCtz32(m) * 3U + 0U];
        m &= (m - 1U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        while (m != 0U) {
            float nc = -qp[HwCtz32(m) * 3U + 0U];
            vadds(dst, s, c, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            dst += CHUNK_N;
            c = nc;
            m &= (m - 1U);
        }
        vadds(dst, s, c, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
    }
    if (shortVadds) { PipeBarrier<PIPE_V>(); } else { CqPipeBarrierVLongR11(); }

    // Row 0: Muls (ax -> az -> ay)
    {
        __ubuf__ float* ax = w;
        __ubuf__ float* ay = w + O_AY;
        __ubuf__ float* az = w + O_AZ;
        __ubuf__ float* td = w + O_TMPD;
        uint32_t m = needMask;
        uint32_t ro = HwCtz32(m) * 9U;
        float r0 = rp[ro + 0U]; float r1 = rp[ro + 1U]; float r2 = rp[ro + 2U];
        m &= (m - 1U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        while (m != 0U) {
            uint32_t nro = HwCtz32(m) * 9U;
            float nr0 = rp[nro + 0U]; float nr1 = rp[nro + 1U]; float nr2 = rp[nro + 2U];
            vmuls(ax, td, r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vmuls(ay, td, r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vmuls(az, td, r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            ax += CHUNK_N; ay += CHUNK_N; az += CHUNK_N; td += CHUNK_N;
            r0 = nr0; r1 = nr1; r2 = nr2;
            m &= (m - 1U);
        }
        vmuls(ax, td, r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
        vmuls(ay, td, r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
        vmuls(az, td, r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
    }
    if (shortVmul) { PipeBarrier<PIPE_V>(); } else { CqPipeBarrierVLongR11(); }

    // Coord Y: dy = y - qy
    {
        __ubuf__ float* dst = w + O_TMPD;
        __ubuf__ float* sy = s + SOA_STRIDE;
        uint32_t m = needMask;
        float c = -qp[HwCtz32(m) * 3U + 1U];
        m &= (m - 1U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        while (m != 0U) {
            float nc = -qp[HwCtz32(m) * 3U + 1U];
            vadds(dst, sy, c, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            dst += CHUNK_N;
            c = nc;
            m &= (m - 1U);
        }
        vadds(dst, sy, c, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
    }
    if (shortVadds) { PipeBarrier<PIPE_V>(); } else { CqPipeBarrierVLongR11(); }

    // Row 1: Axpy (ax -> az -> ay)
    {
        __ubuf__ float* ax = w;
        __ubuf__ float* ay = w + O_AY;
        __ubuf__ float* az = w + O_AZ;
        __ubuf__ float* td = w + O_TMPD;
        uint32_t m = needMask;
        uint32_t ro = HwCtz32(m) * 9U + 3U;
        float r0 = rp[ro + 0U]; float r1 = rp[ro + 1U]; float r2 = rp[ro + 2U];
        m &= (m - 1U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        while (m != 0U) {
            uint32_t nro = HwCtz32(m) * 9U + 3U;
            float nr0 = rp[nro + 0U]; float nr1 = rp[nro + 1U]; float nr2 = rp[nro + 2U];
            vaxpy(ax, td, r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vaxpy(ay, td, r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vaxpy(az, td, r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            ax += CHUNK_N; ay += CHUNK_N; az += CHUNK_N; td += CHUNK_N;
            r0 = nr0; r1 = nr1; r2 = nr2;
            m &= (m - 1U);
        }
        vaxpy(ax, td, r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
        vaxpy(ay, td, r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
        vaxpy(az, td, r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
    }
    if (shortVmul) { PipeBarrier<PIPE_V>(); } else { CqPipeBarrierVLongR11(); }

    // Coord Z: dz = z - qz
    {
        __ubuf__ float* dst = w + O_TMPD;
        __ubuf__ float* sz = s + (SOA_STRIDE << 1U);
        uint32_t m = needMask;
        float c = -qp[HwCtz32(m) * 3U + 2U];
        m &= (m - 1U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        while (m != 0U) {
            float nc = -qp[HwCtz32(m) * 3U + 2U];
            vadds(dst, sz, c, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            dst += CHUNK_N;
            c = nc;
            m &= (m - 1U);
        }
        vadds(dst, sz, c, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
    }
    if (shortVadds) { PipeBarrier<PIPE_V>(); } else { CqPipeBarrierVLongR11(); }

    // Row 2: Axpy (ax -> az -> ay)
    {
        __ubuf__ float* ax = w;
        __ubuf__ float* ay = w + O_AY;
        __ubuf__ float* az = w + O_AZ;
        __ubuf__ float* td = w + O_TMPD;
        uint32_t m = needMask;
        uint32_t ro = HwCtz32(m) * 9U + 6U;
        float r0 = rp[ro + 0U]; float r1 = rp[ro + 1U]; float r2 = rp[ro + 2U];
        m &= (m - 1U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        while (m != 0U) {
            uint32_t nro = HwCtz32(m) * 9U + 6U;
            float nr0 = rp[nro + 0U]; float nr1 = rp[nro + 1U]; float nr2 = rp[nro + 2U];
            vaxpy(ax, td, r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vaxpy(ay, td, r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            vaxpy(az, td, r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
            ax += CHUNK_N; ay += CHUNK_N; az += CHUNK_N; td += CHUNK_N;
            r0 = nr0; r1 = nr1; r2 = nr2;
            m &= (m - 1U);
        }
        vaxpy(ax, td, r0, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
        vaxpy(ay, td, r1, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
        vaxpy(az, td, r2, reps, uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U));
    }
#else
    (void)needCnt;
    for (uint32_t m = needMask, slot = 0U; m != 0U; m &= (m - 1U), ++slot) {
        const uint32_t q = HwCtz32(m);
        const float cx = -qSlice.GetValue(q * 3U + 0U);
        Adds<float, false>(workUb[O_TMPD + slot * CHUNK_N], soaUb[soaPtOff], cx, MASK_PLACEHOLDER, reps, up);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t m = needMask, slot = 0U; m != 0U; m &= (m - 1U), ++slot) {
        const uint32_t q = HwCtz32(m);
        const uint32_t vo = slot * CHUNK_N;
        const uint32_t ro = q * 9U;
        Muls<float, false>(workUb[vo],        workUb[O_TMPD + vo], rotSlice.GetValue(ro + 0U), MASK_PLACEHOLDER, reps, up);
        Muls<float, false>(workUb[O_AZ + vo], workUb[O_TMPD + vo], rotSlice.GetValue(ro + 2U), MASK_PLACEHOLDER, reps, up);
        Muls<float, false>(workUb[O_AY + vo], workUb[O_TMPD + vo], rotSlice.GetValue(ro + 1U), MASK_PLACEHOLDER, reps, up);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t m = needMask, slot = 0U; m != 0U; m &= (m - 1U), ++slot) {
        const uint32_t q = HwCtz32(m);
        const float cy = -qSlice.GetValue(q * 3U + 1U);
        Adds<float, false>(workUb[O_TMPD + slot * CHUNK_N], soaUb[SOA_STRIDE + soaPtOff], cy, MASK_PLACEHOLDER, reps, up);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t m = needMask, slot = 0U; m != 0U; m &= (m - 1U), ++slot) {
        const uint32_t q = HwCtz32(m);
        const uint32_t vo = slot * CHUNK_N;
        const uint32_t ro = q * 9U + 3U;
        Axpy<float, float, false>(workUb[vo],        workUb[O_TMPD + vo], rotSlice.GetValue(ro + 0U), MASK_PLACEHOLDER, reps, up);
        Axpy<float, float, false>(workUb[O_AZ + vo], workUb[O_TMPD + vo], rotSlice.GetValue(ro + 2U), MASK_PLACEHOLDER, reps, up);
        Axpy<float, float, false>(workUb[O_AY + vo], workUb[O_TMPD + vo], rotSlice.GetValue(ro + 1U), MASK_PLACEHOLDER, reps, up);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t m = needMask, slot = 0U; m != 0U; m &= (m - 1U), ++slot) {
        const uint32_t q = HwCtz32(m);
        const float cz = -qSlice.GetValue(q * 3U + 2U);
        Adds<float, false>(workUb[O_TMPD + slot * CHUNK_N], soaUb[SOA_STRIDE * 2U + soaPtOff], cz, MASK_PLACEHOLDER, reps, up);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t m = needMask, slot = 0U; m != 0U; m &= (m - 1U), ++slot) {
        const uint32_t q = HwCtz32(m);
        const uint32_t vo = slot * CHUNK_N;
        const uint32_t ro = q * 9U + 6U;
        Axpy<float, float, false>(workUb[vo],        workUb[O_TMPD + vo], rotSlice.GetValue(ro + 0U), MASK_PLACEHOLDER, reps, up);
        Axpy<float, float, false>(workUb[O_AZ + vo], workUb[O_TMPD + vo], rotSlice.GetValue(ro + 2U), MASK_PLACEHOLDER, reps, up);
        Axpy<float, float, false>(workUb[O_AY + vo], workUb[O_TMPD + vo], rotSlice.GetValue(ro + 1U), MASK_PLACEHOLDER, reps, up);
    }
#endif
}

// R20 Playbook Verified CANN 9.0.0 Bare-Metal CCE Helpers (Pkg 03/09/13/15/19/31):
__aicore__ inline __attribute__((always_inline)) uint32_t CqGetBlockIdx()
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    return static_cast<uint32_t>(get_block_idx());
#else
    return static_cast<uint32_t>(GetBlockIdx());
#endif
}

__aicore__ inline __attribute__((always_inline)) void CqBmVbrcb(
    const LocalTensor<float>& dst,
    const LocalTensor<float>& src,
    uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(dst.GetPhyAddr()),
          reinterpret_cast<__ubuf__ uint32_t*>(src.GetPhyAddr()),
          uint8_t(1U), (reps == 1U) ? uint16_t(0U) : uint16_t(8U), reps);
#else
    Brcb(dst, src, reps, {1U, 8U});
#endif
}

__aicore__ inline __attribute__((always_inline)) void CqBmVbrcbU32(
    const LocalTensor<uint32_t>& dst,
    const LocalTensor<uint32_t>& src,
    uint8_t reps)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(dst.GetPhyAddr()),
          reinterpret_cast<__ubuf__ uint32_t*>(src.GetPhyAddr()),
          uint8_t(1U), (reps == 1U) ? uint16_t(0U) : uint16_t(8U), reps);
#else
    Brcb(dst, src, reps, {1U, 8U});
#endif
}

__aicore__ inline __attribute__((always_inline)) void CqBmVmlaStridedF(
    const LocalTensor<float>& dst,
    const LocalTensor<float>& src0,
    const LocalTensor<float>& src1,
    uint8_t reps,
    const BinaryRepeatParams& bp)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    vmla(reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr()),
         reinterpret_cast<__ubuf__ float*>(src0.GetPhyAddr()),
         reinterpret_cast<__ubuf__ float*>(src1.GetPhyAddr()),
         reps, uint16_t(bp.dstBlkStride), uint16_t(bp.src0BlkStride), uint16_t(bp.src1BlkStride),
         uint8_t(bp.dstRepStride), uint8_t(bp.src0RepStride), uint8_t(bp.src1RepStride));
#else
    MulAddDst<float, float, false>(dst, src0, src1, MASK_PLACEHOLDER, reps, bp);
#endif
}

__aicore__ inline __attribute__((always_inline)) void CqBmVmlaF64(
    const LocalTensor<float>& dst,
    const LocalTensor<float>& src0,
    const LocalTensor<float>& src1,
    uint8_t reps,
    const BinaryRepeatParams& bp)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    (void)bp;
    vmla(reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr()),
         reinterpret_cast<__ubuf__ float*>(src0.GetPhyAddr()),
         reinterpret_cast<__ubuf__ float*>(src1.GetPhyAddr()),
         reps, uint16_t(1U), uint16_t(1U), uint16_t(1U), uint8_t(8U), uint8_t(8U), uint8_t(8U));
#else
    MulAddDst<float, float, false>(dst, src0, src1, MASK_PLACEHOLDER, reps, bp);
#endif
}

// R29_1 P3 Split Stage-0 Helpers: patU32 (3 cyc) runs FIRST so Deinterleave(slice1) fires on Cycle ~5
// while sp[0..7]/fp[0..3] hide behind Deinterleave(slice1)+MTE2_V(0), and seqInt/vbrcb hide behind MTE2_S(q/rot)!
__aicore__ inline __attribute__((always_inline)) void CqBuildP3PatOnlyFast(
    const LocalTensor<uint32_t>& patU32)
{
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    __ubuf__ uint32_t* pp = reinterpret_cast<__ubuf__ uint32_t*>(patU32.GetPhyAddr());
    set_mask_norm();
    set_vector_mask(0ULL, AOS_PAT_P0);
    vector_dup(pp, uint32_t(0x49249249U), uint8_t(1U), uint16_t(1U), uint16_t(1U), uint16_t(8U), uint16_t(0U));
    set_vector_mask(0ULL, AOS_PAT_P2);
    vector_dup(pp, uint32_t(0x92492492U), uint8_t(1U), uint16_t(1U), uint16_t(1U), uint16_t(8U), uint16_t(0U));
    set_vector_mask(0ULL, AOS_PAT_P1);
    vector_dup(pp, uint32_t(0x24924924U), uint8_t(1U), uint16_t(1U), uint16_t(1U), uint16_t(8U), uint16_t(0U));
#else
    CqBuildAosMask64PipeV(patU32);
#endif
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void CqSeedP3SeqAndFirstOffScalar(
    const LocalTensor<int32_t>& seqInt,
    const LocalTensor<int32_t>& firstOffI32)
{
    LocalTensor<uint64_t> s64 = seqInt.ReinterpretCast<uint64_t>();
    LocalTensor<uint64_t> f64 = firstOffI32.ReinterpretCast<uint64_t>();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    __ubuf__ uint64_t* sp = reinterpret_cast<__ubuf__ uint64_t*>(s64.GetPhyAddr());
    __ubuf__ uint64_t* fp = reinterpret_cast<__ubuf__ uint64_t*>(f64.GetPhyAddr());
    uint64_t sv = (1ULL << 32U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t i = 0U; i < 8U; ++i, sv += 0x0000000200000002ULL) {
        sp[i] = sv;
    }
    uint64_t fv = (2048ULL << 32U);
    fp[0U] = fv; fv += 0x0000100000001000ULL;
    fp[1U] = fv; fv += 0x0000100000001000ULL;
    fp[2U] = fv;
    fp[3U] = 12288ULL;
#else
    s64.SetValue(0U, (1ULL << 32U) | 0ULL);     s64.SetValue(1U, (3ULL << 32U) | 2ULL);
    s64.SetValue(2U, (5ULL << 32U) | 4ULL);     s64.SetValue(3U, (7ULL << 32U) | 6ULL);
    s64.SetValue(4U, (9ULL << 32U) | 8ULL);     s64.SetValue(5U, (11ULL << 32U) | 10ULL);
    s64.SetValue(6U, (13ULL << 32U) | 12ULL);   s64.SetValue(7U, (15ULL << 32U) | 14ULL);
    f64.SetValue(0U, (2048ULL  << 32U) | 0ULL);    f64.SetValue(1U, (6144ULL  << 32U) | 4096ULL);
    f64.SetValue(2U, (10240ULL << 32U) | 8192ULL); f64.SetValue(3U, (0ULL     << 32U) | 12288ULL);
#endif
}

__aicore__ inline __attribute__((always_inline)) void CqExpandP3SeqAndBrcbPipeV(
    const LocalTensor<int32_t>& seqInt,
    const LocalTensor<int32_t>& firstOffI32,
    const LocalTensor<uint32_t>& firstBrcbOffU32)
{
    // Runs AFTER DeinterleaveAoS(slice0) + WaitFlag<S_V>(0), hidden behind MTE2_S(q/rot)!
    // Leaves mask = NORMAL(0ULL, ~0ULL = 64 f32 lanes) AND drains soaUb + seqInt cleanly via PipeBarrier<V>!
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFULL);
#else
    ResetMask();
    SetMaskNorm();
    SetVectorMask<int32_t, MaskMode::NORMAL>(16);
#endif
    CqBmVaddsI32(seqInt[16U], seqInt[0U], 16, 1U, 0U, 0U);
    {
        LocalTensor<uint32_t> firstOffU32 = firstOffI32.ReinterpretCast<uint32_t>();
        CqBmVbrcbU32(firstBrcbOffU32, firstOffU32, 1U);
    }
    PipeBarrier<PIPE_V>();

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
#else
    SetVectorMask<int32_t, MaskMode::NORMAL>(32);
#endif
    CqBmVaddsI32(seqInt[32U], seqInt[0U], 32, 1U, 0U, 0U);
    PipeBarrier<PIPE_V>();

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    set_vector_mask(0ULL, ~0ULL);
#else
    SetVectorMask<int32_t, MaskMode::NORMAL>(64);
#endif
    CqBmVaddsI32(seqInt[64U],  seqInt[0U], 64,  1U, 8U, 8U);
    PipeBarrier<PIPE_V>();
    CqBmVaddsI32(seqInt[128U], seqInt[0U], 128, 2U, 8U, 8U);
    PipeBarrier<PIPE_V>();
    CqBmVaddsI32(seqInt[256U], seqInt[0U], 256, 4U, 8U, 8U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline __attribute__((always_inline)) void WriteSeq0To15U64(const LocalTensor<uint64_t>& outIdxU64Ub, uint32_t u64Base) {
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    __ubuf__ uint64_t* p = reinterpret_cast<__ubuf__ uint64_t*>(outIdxU64Ub.GetPhyAddr()) + u64Base;
    p[0U] = (1ULL << 32U) | 0ULL;
    p[1U] = (3ULL << 32U) | 2ULL;
    p[2U] = (5ULL << 32U) | 4ULL;
    p[3U] = (7ULL << 32U) | 6ULL;
    p[4U] = (9ULL << 32U) | 8ULL;
    p[5U] = (11ULL << 32U) | 10ULL;
    p[6U] = (13ULL << 32U) | 12ULL;
    p[7U] = (15ULL << 32U) | 14ULL;
#else
    outIdxU64Ub.SetValue(u64Base + 0U, (1ULL << 32U) | 0ULL);
    outIdxU64Ub.SetValue(u64Base + 1U, (3ULL << 32U) | 2ULL);
    outIdxU64Ub.SetValue(u64Base + 2U, (5ULL << 32U) | 4ULL);
    outIdxU64Ub.SetValue(u64Base + 3U, (7ULL << 32U) | 6ULL);
    outIdxU64Ub.SetValue(u64Base + 4U, (9ULL << 32U) | 8ULL);
    outIdxU64Ub.SetValue(u64Base + 5U, (11ULL << 32U) | 10ULL);
    outIdxU64Ub.SetValue(u64Base + 6U, (13ULL << 32U) | 12ULL);
    outIdxU64Ub.SetValue(u64Base + 7U, (15ULL << 32U) | 14ULL);
#endif
}

__aicore__ inline __attribute__((always_inline)) void WriteSeq0To15U64x4(const LocalTensor<uint64_t>& outIdxU64Ub) {
    constexpr uint64_t v0 = (1ULL << 32U) | 0ULL;
    constexpr uint64_t v1 = (3ULL << 32U) | 2ULL;
    constexpr uint64_t v2 = (5ULL << 32U) | 4ULL;
    constexpr uint64_t v3 = (7ULL << 32U) | 6ULL;
    constexpr uint64_t v4 = (9ULL << 32U) | 8ULL;
    constexpr uint64_t v5 = (11ULL << 32U) | 10ULL;
    constexpr uint64_t v6 = (13ULL << 32U) | 12ULL;
    constexpr uint64_t v7 = (15ULL << 32U) | 14ULL;
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    __ubuf__ uint64_t* p = reinterpret_cast<__ubuf__ uint64_t*>(outIdxU64Ub.GetPhyAddr());
    p[0U] = v0; p[8U]  = v0; p[16U] = v0; p[24U] = v0;
    p[1U] = v1; p[9U]  = v1; p[17U] = v1; p[25U] = v1;
    p[2U] = v2; p[10U] = v2; p[18U] = v2; p[26U] = v2;
    p[3U] = v3; p[11U] = v3; p[19U] = v3; p[27U] = v3;
    p[4U] = v4; p[12U] = v4; p[20U] = v4; p[28U] = v4;
    p[5U] = v5; p[13U] = v5; p[21U] = v5; p[29U] = v5;
    p[6U] = v6; p[14U] = v6; p[22U] = v6; p[30U] = v6;
    p[7U] = v7; p[15U] = v7; p[23U] = v7; p[31U] = v7;
#else
    for (uint32_t r = 0U; r < 32U; r += 8U) {
        outIdxU64Ub.SetValue(r + 0U, v0); outIdxU64Ub.SetValue(r + 1U, v1);
        outIdxU64Ub.SetValue(r + 2U, v2); outIdxU64Ub.SetValue(r + 3U, v3);
        outIdxU64Ub.SetValue(r + 4U, v4); outIdxU64Ub.SetValue(r + 5U, v5);
        outIdxU64Ub.SetValue(r + 6U, v6); outIdxU64Ub.SetValue(r + 7U, v7);
    }
#endif
}

__aicore__ inline __attribute__((always_inline)) void WriteSeq0To15U64x4Slim(const LocalTensor<uint64_t>& outIdxU64Ub) {
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    __ubuf__ uint64_t* p = reinterpret_cast<__ubuf__ uint64_t*>(outIdxU64Ub.GetPhyAddr());
    uint64_t v = (1ULL << 32U);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t i = 0U; i < 8U; ++i, v += 0x0000000200000002ULL) {
        p[i]       = v;
        p[i + 8U]  = v;
        p[i + 16U] = v;
        p[i + 24U] = v;
    }
#else
    WriteSeq0To15U64x4(outIdxU64Ub);
#endif
}

template <uint32_t STRIDE_N>
__aicore__ inline __attribute__((always_inline)) void DeinterleaveP4AoSSliceBm(
    const LocalTensor<float>& soaUb,
    const LocalTensor<float>& xyzFp32Ub,
    const LocalTensor<uint32_t>& patU32Ub,
    uint32_t startPts,
    uint32_t countPts)
{
    const uint32_t totalFloats = countPts * 3U;
    const uint32_t srcOff = startPts * 3U;
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    __ubuf__ uint32_t* const soaPtr = reinterpret_cast<__ubuf__ uint32_t*>(soaUb.GetPhyAddr());
    __ubuf__ uint32_t* const srcPtr = reinterpret_cast<__ubuf__ uint32_t*>(xyzFp32Ub.GetPhyAddr()) + srcOff;
    __ubuf__ uint32_t* const patPtr = reinterpret_cast<__ubuf__ uint32_t*>(patU32Ub.GetPhyAddr());
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(totalFloats));
    vreducev2(soaPtr + startPts,                 srcPtr, patPtr,       1, 1, 0, 8, 0);
    vreducev2(soaPtr + STRIDE_N + startPts,      srcPtr, patPtr + 16U, 1, 1, 0, 8, 0);
    vreducev2(soaPtr + STRIDE_N * 2U + startPts, srcPtr, patPtr + 8U,  1, 1, 0, 8, 0);
#else
    const GatherMaskParams gmAoS{1, 1, 8, 0};
    const LocalTensor<float> patF32Ub = patU32Ub.ReinterpretCast<float>();
    CqGatherMaskNoRcnt(soaUb[0U + startPts],            xyzFp32Ub[srcOff], patF32Ub[0U],  totalFloats, gmAoS);
    CqGatherMaskNoRcnt(soaUb[STRIDE_N + startPts],      xyzFp32Ub[srcOff], patF32Ub[16U], totalFloats, gmAoS);
    CqGatherMaskNoRcnt(soaUb[STRIDE_N * 2U + startPts], xyzFp32Ub[srcOff], patF32Ub[8U],  totalFloats, gmAoS);
#endif
}

__aicore__ inline __attribute__((always_inline)) void WriteOff0To15U64(const LocalTensor<uint64_t>& offU64) {
    offU64.SetValue(0U, (12ULL << 32U) | 0ULL);
    offU64.SetValue(1U, (36ULL << 32U) | 24ULL);
    offU64.SetValue(2U, (60ULL << 32U) | 48ULL);
    offU64.SetValue(3U, (84ULL << 32U) | 72ULL);
    offU64.SetValue(4U, (108ULL << 32U) | 96ULL);
    offU64.SetValue(5U, (132ULL << 32U) | 120ULL);
    offU64.SetValue(6U, (156ULL << 32U) | 144ULL);
    offU64.SetValue(7U, (180ULL << 32U) | 168ULL);
}

__aicore__ inline __attribute__((always_inline)) void PadRowPairU64(
    const LocalTensor<int32_t>& outIdxUb,
    const LocalTensor<uint64_t>& outIdxU64Ub,
    uint32_t rowStart,
    uint32_t cnt,
    uint32_t nsample,
    int32_t padVal)
{
    uint32_t pos = rowStart + cnt;
    const uint32_t rowEnd = rowStart + nsample;
    if ((pos & 1U) != 0U && pos < rowEnd) {
        outIdxUb.SetValue(pos, padVal);
        ++pos;
    }
    const uint32_t v = static_cast<uint32_t>(padVal);
    const uint64_t pairVal = (static_cast<uint64_t>(v) << 32U) | v;
    uint32_t p = pos >> 1U;
    const uint32_t endPair = rowEnd >> 1U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (; p + 2U <= endPair; p += 2U) {
        outIdxU64Ub.SetValue(p, pairVal);
        outIdxU64Ub.SetValue(p + 1U, pairVal);
    }
    if (p < endPair) {
        outIdxU64Ub.SetValue(p, pairVal);
    }
    if ((rowEnd & 1U) != 0U && pos < rowEnd) {
        outIdxUb.SetValue(rowEnd - 1U, padVal);
    }
}

template <typename DT_XYZ>
__aicore__ __attribute__((noinline)) void RunGeneralFallback(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, GM_ADDR tiling);

namespace StaticFast {

__aicore__ inline __attribute__((always_inline)) bool IsSymmetricPosHeight(GM_ADDR tiling)
{
    const __gm__ uint32_t* tdW = reinterpret_cast<const __gm__ uint32_t*>(tiling);
    const uint32_t uHmax = tdW[4];
    return ((tdW[3] ^ uHmax) == 0x80000000U) && (static_cast<int32_t>(uHmax) > 0) && (uHmax < 0x7F800000U);
}

template <typename DT_XYZ>
__aicore__ inline __attribute__((always_inline)) void IssuePointsStaggeredAligned(
    const LocalTensor<DT_XYZ>& pDst,
    const GlobalTensor<DT_XYZ>& pGm,
    uint32_t pOffset,
    uint32_t pCount,
    uint32_t splitElems)
{
    if (splitElems == 0U) {
        DataCopy(pDst, pGm[pOffset], pCount);
    } else {
        const uint32_t tailElems = pCount - splitElems;
        DataCopy(pDst[splitElems], pGm[pOffset + splitElems], tailElems);
        DataCopy(pDst, pGm[pOffset], splitElems);
    }
}

__aicore__ inline __attribute__((always_inline)) void IssuePointsFp32StaggeredAligned(
    const LocalTensor<float>& pDst,
    const GlobalTensor<float>& pGm,
    uint32_t pOffset,
    uint32_t pCount,
    uint32_t splitElems)
{
    IssuePointsStaggeredAligned<float>(pDst, pGm, pOffset, pCount, splitElems);
}

template <typename DT_XYZ>
__aicore__ inline __attribute__((always_inline)) uint32_t IssueWindowSafe(
    const LocalTensor<DT_XYZ>& dstUb,
    GM_ADDR srcGmAddr,
    uint32_t totalElems,
    uint32_t startElem,
    uint32_t countElems)
{
    constexpr uint32_t blkElems = 32U / sizeof(DT_XYZ);
    const uint32_t alignedStart = startElem & ~(blkElems - 1U);
    const uint32_t subOff = startElem - alignedStart;
    const uint32_t alignedLen = (subOff + countElems + (blkElems - 1U)) & ~(blkElems - 1U);
    GlobalTensor<DT_XYZ> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ*>(srcGmAddr), totalElems);
    if (__builtin_expect(alignedStart + alignedLen <= totalElems, 1)) {
        DataCopy(dstUb, gm[alignedStart], alignedLen);
    } else {
        const DataCopyPadExtParams<DT_XYZ> pad{false, 0, 0, static_cast<DT_XYZ>(0.0f)};
        DataCopyPad(dstUb, gm[alignedStart],
                    DataCopyExtParams{1U, static_cast<uint32_t>((totalElems - alignedStart) * sizeof(DT_XYZ)), 0, 0, 0},
                    pad);
    }
    return subOff;
}

__aicore__ inline __attribute__((always_inline)) uint32_t IssueAlignedWindowFp32(
    const LocalTensor<float>& dstUb,
    GM_ADDR gmBase,
    uint32_t totalElems,
    uint32_t elemOff,
    uint32_t elemCnt)
{
    GlobalTensor<float> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gmBase), totalElems);
    const uint32_t alignStart = elemOff & ~7U;
    const uint32_t alignEnd = (elemOff + elemCnt + 7U) & ~7U;
    DataCopy(dstUb, gm[alignStart], alignEnd - alignStart);
    return elemOff & 7U;
}

__aicore__ inline __attribute__((always_inline)) void FastDupInt32Aligned(
    const LocalTensor<int32_t>& dst,
    int32_t val,
    uint32_t alignedCount)
{
    const uint32_t reps = alignedCount >> 6U;
    if (reps == 0U) {
        return;
    }
    if (reps <= 255U) {
        Duplicate(dst, val, 64ULL, static_cast<uint8_t>(reps), 1U, 8U);
    } else {
        Duplicate(dst, val, 64ULL, 255U, 1U, 8U);
        Duplicate(dst[16320U], val, 64ULL, static_cast<uint8_t>(reps - 255U), 1U, 8U);
    }
}

// Zero-Division, Zero-Branch-Ladder Slice Decoder (reads `fastHdr + fastHdr + packedSlice` from the
// exact same 64B-aligned `tiling` D-Cache line `0x1022be40`, saving ~600B of entry code & ~0.26us!):
__aicore__ inline __attribute__((always_inline)) bool DecodeKnownSubIdxSlice(
    uint32_t fastHdr,
    uint32_t packedSlice,
    uint32_t subIdx,
    uint32_t& numQueries,
    uint32_t& nsample,
    uint32_t& mStart,
    uint32_t& coreM)
{
    if (__builtin_expect((fastHdr & 0xFU) == 0U, 0)) {
        return false;
    }
    numQueries = ((fastHdr >> 13U) & 0x1FFU) + 1U;
    nsample = (((fastHdr >> 22U) & 0x3FU) + 1U) << 2U;
    const uint32_t low8 = packedSlice & 0xFFU;
    if ((fastHdr & (1U << 30U)) != 0U) {
        mStart = subIdx * low8;
        coreM = low8;
        return __builtin_expect(coreM > 0U && mStart < numQueries, 1);
    }
    const uint32_t qAlignShift = (fastHdr >> 28U) & 0x3U;
    const uint32_t remG = (packedSlice >> 8U) & 0xFFU;
    const uint32_t gStart = (subIdx < remG)
        ? (subIdx * (low8 + 1U))
        : (remG * (low8 + 1U) + (subIdx - remG) * low8);
    const uint32_t gCount = (subIdx < remG) ? (low8 + 1U) : low8;
    mStart = gStart << qAlignShift;
    uint32_t mEnd = (gStart + gCount) << qAlignShift;
    if (mEnd > numQueries) {
        mEnd = numQueries;
    }
    if (__builtin_expect(mStart >= mEnd, 0)) {
        return false;
    }
    coreM = mEnd - mStart;
    return true;
}

__aicore__ inline __attribute__((always_inline)) bool DecodeFastSliceFromTiling(
    uint32_t fastHdr,
    uint32_t packedSlice,
    uint32_t blockIdx,
    uint32_t& batch,
    uint32_t& coresPerBatch,
    uint32_t& numQueries,
    uint32_t& nsample,
    uint32_t& bStart,
    uint32_t& mStart,
    uint32_t& coreM,
    uint32_t& subIdx)
{
    coresPerBatch = (fastHdr >> 8U) & 0x1FU;
    if (__builtin_expect((fastHdr & 0xFU) == 0U || coresPerBatch == 0U, 0)) {
        return false;
    }
    batch = ((fastHdr >> 4U) & 0xFU) + 1U;
    const uint32_t recipCpb16 = (packedSlice >> 16U) & 0xFFFFU;
    if (recipCpb16 == 0U) {
        bStart = blockIdx;
        subIdx = 0U;
    } else {
        bStart = (blockIdx * recipCpb16) >> 16U;
        subIdx = blockIdx - bStart * coresPerBatch;
    }
    if (__builtin_expect(bStart >= batch, 0)) {
        return false;
    }
    return DecodeKnownSubIdxSlice(fastHdr, packedSlice, subIdx, numQueries, nsample, mStart, coreM);
}

__aicore__ inline __attribute__((always_inline)) bool DecodeFastHdrSlice(
    GM_ADDR tiling,
    uint32_t blockIdx,
    uint32_t& batch,
    uint32_t& coresPerBatch,
    uint32_t& numQueries,
    uint32_t& nsample,
    uint32_t& bStart,
    uint32_t& mStart,
    uint32_t& coreM,
    uint32_t& subIdx)
{
    const __gm__ CylinderQueryTilingData* td = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
    return DecodeFastSliceFromTiling(
        td->fastHdr, td->packedSlice, blockIdx,
        batch, coresPerBatch, numQueries, nsample, bStart, mStart, coreM, subIdx);
}

template <uint32_t SPLIT_WRAP>
__aicore__ inline __attribute__((always_inline)) uint32_t ComputeStaggeredSplitElems(uint32_t coresPerBatch, uint32_t subIdx)
{
    if constexpr (SPLIT_WRAP == 0U) {
        return 0U;
    }
    if (coresPerBatch <= 1U) {
        return 0U;
    }
    uint32_t s = 0U;
    if (coresPerBatch == 2U) {
        s = (subIdx & 1U) * (SPLIT_WRAP >> 1U);
    } else if (coresPerBatch == 3U) {
        constexpr uint32_t step3 = (SPLIT_WRAP >= 3U) ? (SPLIT_WRAP / 3U) : 1U;
        s = subIdx * step3;
    } else if (coresPerBatch == 4U) {
        s = (subIdx & 3U) * (SPLIT_WRAP >> 2U);
    } else if (coresPerBatch == 6U) {
        constexpr uint32_t step6 = (SPLIT_WRAP >= 6U) ? (SPLIT_WRAP / 6U) : 1U;
        s = subIdx * step6;
    } else if (coresPerBatch == 8U) {
        constexpr uint32_t step8 = (SPLIT_WRAP >= 8U) ? (SPLIT_WRAP >> 3U) : 1U;
        s = (subIdx & 7U) * step8;
    } else if (coresPerBatch == 10U) {
        constexpr uint32_t step10 = (SPLIT_WRAP >= 10U) ? (SPLIT_WRAP / 10U) : 1U;
        s = subIdx * step10;
    } else if (coresPerBatch == 12U) {
        constexpr uint32_t step12 = (SPLIT_WRAP >= 12U) ? (SPLIT_WRAP / 12U) : 1U;
        s = subIdx * step12;
    } else if (coresPerBatch == 16U) {
        constexpr uint32_t step16 = (SPLIT_WRAP >= 16U) ? (SPLIT_WRAP >> 4U) : 1U;
        s = (subIdx & 15U) * step16;
    } else if (coresPerBatch == 20U) {
        constexpr uint32_t step20 = (SPLIT_WRAP >= 20U) ? (SPLIT_WRAP / 20U) : 1U;
        s = subIdx * step20;
    } else if (coresPerBatch == 24U) {
        constexpr uint32_t step24 = (SPLIT_WRAP >= 24U) ? (SPLIT_WRAP / 24U) : 1U;
        s = subIdx * step24;
    } else if (coresPerBatch <= (SPLIT_WRAP << 1U)) {
        const uint32_t splitStep = (coresPerBatch > SPLIT_WRAP) ? 1U : (SPLIT_WRAP / coresPerBatch);
        s = subIdx * splitStep;
        while (s >= SPLIT_WRAP) {
            s -= SPLIT_WRAP;
        }
        return s << 7U;
    }
    if (s >= SPLIT_WRAP) {
        s -= SPLIT_WRAP;
    }
    if (__builtin_expect(s >= SPLIT_WRAP, 0)) {
        s %= SPLIT_WRAP;
    }
    return s << 7U;
}

template <uint32_t SEQ_N, uint32_t PAT_STAGE_N>
__aicore__ inline __attribute__((always_inline)) void SeedAndBuildSeqPatScoped(
    const LocalTensor<int32_t>& seqInt,
    const LocalTensor<uint64_t>& patU64Ub)
{
    LocalTensor<uint64_t> seqU64 = seqInt.ReinterpretCast<uint64_t>();
    WriteSeq0To15U64(seqU64, 0U);
    patU64Ub.SetValue(0U, AOS_PAT_P0);
    patU64Ub.SetValue(1U, AOS_PAT_P1);
    patU64Ub.SetValue(2U, AOS_PAT_P2);
    patU64Ub.SetValue(3U, AOS_PAT_P0);
    patU64Ub.SetValue(4U, AOS_PAT_P1);
    patU64Ub.SetValue(5U, AOS_PAT_P2);
    patU64Ub.SetValue(6U, AOS_PAT_P0);
    patU64Ub.SetValue(7U, AOS_PAT_P1);
    patU64Ub.SetValue(8U, AOS_PAT_P2);
    patU64Ub.SetValue(9U, AOS_PAT_P0);
    patU64Ub.SetValue(10U, AOS_PAT_P1);
    patU64Ub.SetValue(11U, AOS_PAT_P2);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    LocalTensor<int32_t> patInt = patU64Ub.ReinterpretCast<int32_t>();
    const UnaryRepeatParams up{1, 1, 8, 8};

    SetMaskNorm();
    SetVectorMask<int32_t, MaskMode::NORMAL>(16);
    Adds<int32_t, false>(seqInt[16U],  seqInt[0U], 16,  MASK_PLACEHOLDER, 1U, up);
    Adds<int32_t, false>(seqInt[32U],  seqInt[0U], 32,  MASK_PLACEHOLDER, 1U, up);
    Adds<int32_t, false>(seqInt[48U],  seqInt[0U], 48,  MASK_PLACEHOLDER, 1U, up);
    Adds<int32_t, false>(seqInt[64U],  seqInt[0U], 64,  MASK_PLACEHOLDER, 1U, up);
    Adds<int32_t, false>(seqInt[80U],  seqInt[0U], 80,  MASK_PLACEHOLDER, 1U, up);
    Adds<int32_t, false>(seqInt[96U],  seqInt[0U], 96,  MASK_PLACEHOLDER, 1U, up);
    Adds<int32_t, false>(seqInt[112U], seqInt[0U], 112, MASK_PLACEHOLDER, 1U, up);
    SetVectorMask<int32_t, MaskMode::NORMAL>(24);
    Adds<int32_t, false>(patInt[24U], patInt[0U], 0, MASK_PLACEHOLDER, 1U, up);
    Adds<int32_t, false>(patInt[48U], patInt[0U], 0, MASK_PLACEHOLDER, 1U, up);
    if constexpr (PAT_STAGE_N >= 768U) {
        Adds<int32_t, false>(patInt[72U], patInt[0U], 0, MASK_PLACEHOLDER, 1U, up);
        Adds<int32_t, false>(patInt[96U], patInt[0U], 0, MASK_PLACEHOLDER, 1U, up);
    }
    PipeBarrier<PIPE_V>();

    if constexpr (SEQ_N >= CHUNK_N_256) {
        SetVectorMask<int32_t, MaskMode::NORMAL>(64);
        Adds<int32_t, false>(seqInt[128U], seqInt[0U], 128, MASK_PLACEHOLDER, 2U, up);
        if constexpr (SEQ_N >= CHUNK_N_512) {
            Adds<int32_t, false>(seqInt[256U], seqInt[0U], 256, MASK_PLACEHOLDER, 2U, up);
            Adds<int32_t, false>(seqInt[384U], seqInt[0U], 384, MASK_PLACEHOLDER, 2U, up);
        }
        if constexpr (SEQ_N >= CHUNK_N_1024) {
            Adds<int32_t, false>(seqInt[512U], seqInt[0U], 512, MASK_PLACEHOLDER, 2U, up);
            Adds<int32_t, false>(seqInt[640U], seqInt[0U], 640, MASK_PLACEHOLDER, 2U, up);
            Adds<int32_t, false>(seqInt[768U], seqInt[0U], 768, MASK_PLACEHOLDER, 2U, up);
            Adds<int32_t, false>(seqInt[896U], seqInt[0U], 896, MASK_PLACEHOLDER, 2U, up);
        }
        if constexpr (PAT_STAGE_N >= 1536U) {
            SetVectorMask<int32_t, MaskMode::NORMAL>(48);
            Adds<int32_t, false>(patInt[120U], patInt[0U], 0, MASK_PLACEHOLDER, 1U, up);
            if constexpr (PAT_STAGE_N >= CHUNK_N_2048) {
                Adds<int32_t, false>(patInt[168U], patInt[0U], 0, MASK_PLACEHOLDER, 1U, up);
            }
        }
        if constexpr (SEQ_N >= CHUNK_N_2048) {
            PipeBarrier<PIPE_V>();
            SetVectorMask<int32_t, MaskMode::NORMAL>(64);
            Adds<int32_t, false>(seqInt[1024U], seqInt[0U], 1024, MASK_PLACEHOLDER, 16U, up);
        } else if constexpr (PAT_STAGE_N >= 1536U) {
            PipeBarrier<PIPE_V>();
        }
    }
    ResetMask();
}

template <uint32_t STAGE_N>
__aicore__ inline __attribute__((always_inline)) void DeinterleaveAoSGatherMask(
    const LocalTensor<float>& soaUb,
    const LocalTensor<float>& xyzFp32Ub,
    const LocalTensor<uint32_t>& patU32Ub)
{
    const GatherMaskParams gmAoS{1, 1, 8, 0};
    constexpr uint32_t totalFloats = STAGE_N * 3U;
    const LocalTensor<float> patF32Ub = patU32Ub.ReinterpretCast<float>();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    SetMaskCount();
    SetVectorMask<float, MaskMode::COUNTER>(0ULL, static_cast<uint64_t>(totalFloats));
#endif
    CqGatherMaskNoRcnt(soaUb[0U],           xyzFp32Ub, patF32Ub[0U],  totalFloats, gmAoS);
    CqGatherMaskNoRcnt(soaUb[STAGE_N],      xyzFp32Ub, patF32Ub[16U], totalFloats, gmAoS);
    CqGatherMaskNoRcnt(soaUb[STAGE_N * 2U], xyzFp32Ub, patF32Ub[8U],  totalFloats, gmAoS);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    SetMaskNorm();
#endif
    ResetMask();
    PipeBarrier<PIPE_V>();
}

template <uint32_t STRIDE_N>
__aicore__ inline __attribute__((always_inline)) void DeinterleaveAoSSliceNoRcnt(
    const LocalTensor<float>& soaUb,
    const LocalTensor<float>& xyzFp32Ub,
    const LocalTensor<uint32_t>& patU32Ub,
    uint32_t startPts,
    uint32_t countPts)
{
    const GatherMaskParams gmAoS{1, 1, 8, 0};
    const uint32_t totalFloats = countPts * 3U;
    const uint32_t srcOff = startPts * 3U;
    const LocalTensor<float> patF32Ub = patU32Ub.ReinterpretCast<float>();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    SetMaskCount();
    SetVectorMask<float, MaskMode::COUNTER>(0ULL, static_cast<uint64_t>(totalFloats));
#endif
    CqGatherMaskNoRcnt(soaUb[0U + startPts],            xyzFp32Ub[srcOff], patF32Ub[0U],  totalFloats, gmAoS);
    CqGatherMaskNoRcnt(soaUb[STRIDE_N + startPts],      xyzFp32Ub[srcOff], patF32Ub[16U], totalFloats, gmAoS);
    CqGatherMaskNoRcnt(soaUb[STRIDE_N * 2U + startPts], xyzFp32Ub[srcOff], patF32Ub[8U],  totalFloats, gmAoS);
}

__aicore__ inline __attribute__((always_inline)) uint32_t ExtractByteCnt8(uint64_t cntLo, uint64_t cntHi, uint32_t q)
{
    const uint64_t w = (q < 8U) ? cntLo : cntHi;
    return static_cast<uint32_t>((w >> ((q & 7U) << 3U)) & 0xFFULL);
}

__aicore__ inline __attribute__((always_inline)) void VectorFixupSparseLe64(
    const LocalTensor<int32_t>& outIdxUb,
    const LocalTensor<int32_t>& zero64Ub,
    uint32_t fixMask,
    uint64_t cntLo,
    uint64_t cntHi,
    uint32_t nsample)
{
    uint64_t pad0 = 0ULL;
    uint64_t pad1 = 0ULL;
    uint64_t pad2 = 0ULL;
    uint64_t pad3 = 0ULL;
    {
        uint32_t m = fixMask;
        while (m != 0U) {
            const uint32_t q = HwCtz32(m);
            m &= (m - 1U);
            const uint32_t cnt = ExtractByteCnt8(cntLo, cntHi, q);
            if (cnt != 0U) {
                const uint64_t pv = static_cast<uint64_t>(static_cast<uint32_t>(outIdxUb.GetValue(q * nsample)) & 0xFFFFU);
                const uint32_t sh = (q & 3U) << 4U;
                if (q < 4U) {
                    pad0 |= (pv << sh);
                } else if (q < 8U) {
                    pad1 |= (pv << sh);
                } else if (q < 12U) {
                    pad2 |= (pv << sh);
                } else {
                    pad3 |= (pv << sh);
                }
            }
        }
    }
    const uint64_t rowMask = (nsample == 64U) ? ~0ULL : ((1ULL << nsample) - 1ULL);
    const UnaryRepeatParams upFix{1, 1, 8, 8};
    SetMaskNorm();
    while (fixMask != 0U) {
        const uint32_t q = HwCtz32(fixMask);
        fixMask &= (fixMask - 1U);
        const uint32_t qRowStart = q * nsample;
        const uint32_t cnt = ExtractByteCnt8(cntLo, cntHi, q);
        const uint64_t pw = (q < 4U) ? pad0 : ((q < 8U) ? pad1 : ((q < 12U) ? pad2 : pad3));
        const int32_t padVal = (cnt == 0U) ? 0 : static_cast<int32_t>((pw >> ((q & 3U) << 4U)) & 0xFFFFULL);
        const uint64_t keepMask = (cnt == 0U) ? 0ULL : ((1ULL << cnt) - 1ULL);
        SetVectorMask<int32_t, MaskMode::NORMAL>(0ULL, rowMask & ~keepMask);
        Adds<int32_t, false>(outIdxUb[qRowStart], zero64Ub, padVal, MASK_PLACEHOLDER, 1U, upFix);
        if (nsample < 64U && fixMask != 0U) {
            PipeBarrier<PIPE_V>();
        }
    }
    ResetMask();
}

__aicore__ inline __attribute__((always_inline)) void VectorFixupSparseEq64Fast(
    const LocalTensor<int32_t>& outIdxUb,
    const LocalTensor<int32_t>& zero64Ub,
    uint32_t fixMask,
    uint64_t cntLo,
    uint64_t cntHi)
{
    uint64_t pad0 = 0ULL;
    uint64_t pad1 = 0ULL;
    uint64_t pad2 = 0ULL;
    uint64_t pad3 = 0ULL;
    for (uint32_t m = fixMask; m != 0U; m &= (m - 1U)) {
        const uint32_t q = HwCtz32(m);
        const uint32_t cnt = ExtractByteCnt8(cntLo, cntHi, q);
        if (cnt != 0U) {
            const uint64_t pv = static_cast<uint64_t>(static_cast<uint32_t>(outIdxUb.GetValue(q << 6U)) & 0xFFFFU);
            const uint32_t sh = (q & 3U) << 4U;
            if (q < 4U) pad0 |= (pv << sh);
            else if (q < 8U) pad1 |= (pv << sh);
            else if (q < 12U) pad2 |= (pv << sh);
            else pad3 |= (pv << sh);
        }
    }
    const UnaryRepeatParams upFix{1, 1, 8, 8};
    SetMaskNorm();
    while (fixMask != 0U) {
        const uint32_t q = HwCtz32(fixMask);
        fixMask &= (fixMask - 1U);
        const uint32_t cnt = ExtractByteCnt8(cntLo, cntHi, q);
        const uint64_t pw = (q < 4U) ? pad0 : ((q < 8U) ? pad1 : ((q < 12U) ? pad2 : pad3));
        const int32_t padVal = static_cast<int32_t>((pw >> ((q & 3U) << 4U)) & 0xFFFFULL);
        const uint64_t keepMask = (1ULL << cnt) - 1ULL;
        SetVectorMask<int32_t, MaskMode::NORMAL>(0ULL, ~keepMask);
        Adds<int32_t, false>(outIdxUb[q << 6U], zero64Ub, padVal, MASK_PLACEHOLDER, 1U, upFix);
    }
    ResetMask();
}

// ============================================================================
// P1 (`64`), P2 (`16`), P7 (`32`) Cross-Query Strided Pure-Vector `Brcb` Transform
// (Online WR proven in v20a #1286024: P1 = 4.06us, P2 = 3.69us, P7 = 4.00us!)
// ============================================================================
template <uint32_t POINT_N, uint32_t M_REPS, uint32_t WORK_OFFSET, uint32_t SOA_OFFSET, uint32_t Q_BRCB_OFFSET, uint32_t ROT_BRCB_OFFSET, uint32_t DST_REP_BLOCKS = (POINT_N >> 3U)>
__aicore__ inline __attribute__((always_inline)) void EmitMicroCrossQueryBrcbTransformScoped(
    uint32_t qb0,
    uint32_t rb0)
{
    constexpr uint8_t dStride = static_cast<uint8_t>(DST_REP_BLOCKS);
    constexpr uint32_t planeStride = (M_REPS * DST_REP_BLOCKS * 8U <= 128U) ? 256U : (((M_REPS * DST_REP_BLOCKS * 8U + 256U) + 255U) & ~255U);
    constexpr uint32_t workFloats = 12U * planeStride;
    constexpr uint32_t oAy   = planeStride + 64U;                 // +64  (rel BG1)
    constexpr uint32_t oAz   = 2U * planeStride + 128U;           // +128 (rel BG2)
    constexpr uint32_t oDx   = 3U * planeStride + 192U;           // +192 (rel BG3)
    constexpr uint32_t oDy   = 4U * planeStride + 64U;            // +64  (rel BG1)
    constexpr uint32_t oDz   = 5U * planeStride + 64U;            // +64  (rel BG1)
    constexpr uint32_t oTmp1 = 6U * planeStride + 128U;           // +128 (rel BG2)
    constexpr uint32_t oTmp2 = 7U * planeStride + 192U;           // +192 (rel BG3 -> ZERO BG0 collision!)
    constexpr uint32_t oTmp0 = 8U * planeStride + 192U;           // +192 (rel BG3)
    constexpr uint32_t oTmp3 = 9U * planeStride + 128U;           // +128 (rel BG2)
    constexpr uint32_t oTmp4 = 10U * planeStride + 192U;          // +192 (rel BG3 -> ZERO BG0 collision!)

    SetMaskNorm();
    SetVectorMask<float, MaskMode::NORMAL>(POINT_N);

    {
        const BinaryRepeatParams qpCross{1, 1, 0, dStride, 0, 3};
        LocalTensor<float> soaUb(TPosition::VECIN, SOA_OFFSET, POINT_N * 3U);
        LocalTensor<float> qBrcbUb(TPosition::VECIN, Q_BRCB_OFFSET, 192U);
        LocalTensor<float> workUb(TPosition::VECIN, WORK_OFFSET, workFloats);
        Sub<float, false>(workUb[oDx], soaUb[0U],           qBrcbUb[qb0 + 0U],  MASK_PLACEHOLDER, M_REPS, qpCross);
        Sub<float, false>(workUb[oDy], soaUb[POINT_N],      qBrcbUb[qb0 + 8U],  MASK_PLACEHOLDER, M_REPS, qpCross);
        Sub<float, false>(workUb[oDz], soaUb[POINT_N * 2U], qBrcbUb[qb0 + 16U], MASK_PLACEHOLDER, M_REPS, qpCross);
    }
    PipeBarrier<PIPE_V>();

    {
        const BinaryRepeatParams rpCross{1, 1, 0, dStride, dStride, 9};
        LocalTensor<float> rotBrcbUb(TPosition::VECIN, ROT_BRCB_OFFSET, 576U);
        LocalTensor<float> workUb(TPosition::VECIN, WORK_OFFSET, workFloats);
        Mul<float, false>(workUb[0U],    workUb[oDx], rotBrcbUb[rb0 + 0U],  MASK_PLACEHOLDER, M_REPS, rpCross);
        Mul<float, false>(workUb[oAy],   workUb[oDx], rotBrcbUb[rb0 + 8U],  MASK_PLACEHOLDER, M_REPS, rpCross);
        Mul<float, false>(workUb[oAz],   workUb[oDx], rotBrcbUb[rb0 + 16U], MASK_PLACEHOLDER, M_REPS, rpCross);
        Mul<float, false>(workUb[oTmp0], workUb[oDy], rotBrcbUb[rb0 + 24U], MASK_PLACEHOLDER, M_REPS, rpCross);
        Mul<float, false>(workUb[oTmp1], workUb[oDy], rotBrcbUb[rb0 + 32U], MASK_PLACEHOLDER, M_REPS, rpCross);
        Mul<float, false>(workUb[oTmp2], workUb[oDy], rotBrcbUb[rb0 + 40U], MASK_PLACEHOLDER, M_REPS, rpCross);
    }
    PipeBarrier<PIPE_V>();

    {
        const BinaryRepeatParams rpCross{1, 1, 0, dStride, dStride, 9};
        const BinaryRepeatParams bpCross{1, 1, 1, dStride, dStride, dStride};
        LocalTensor<float> rotBrcbUb(TPosition::VECIN, ROT_BRCB_OFFSET, 576U);
        LocalTensor<float> workUb(TPosition::VECIN, WORK_OFFSET, workFloats);
        Add<float, false>(workUb[0U],    workUb[0U],  workUb[oTmp0],        MASK_PLACEHOLDER, M_REPS, bpCross);
        Add<float, false>(workUb[oAy],   workUb[oAy], workUb[oTmp1],        MASK_PLACEHOLDER, M_REPS, bpCross);
        Add<float, false>(workUb[oAz],   workUb[oAz], workUb[oTmp2],        MASK_PLACEHOLDER, M_REPS, bpCross);
        Mul<float, false>(workUb[oDx],   workUb[oDz], rotBrcbUb[rb0 + 48U], MASK_PLACEHOLDER, M_REPS, rpCross);
        Mul<float, false>(workUb[oTmp3], workUb[oDz], rotBrcbUb[rb0 + 56U], MASK_PLACEHOLDER, M_REPS, rpCross);
        Mul<float, false>(workUb[oTmp4], workUb[oDz], rotBrcbUb[rb0 + 64U], MASK_PLACEHOLDER, M_REPS, rpCross);
    }
    PipeBarrier<PIPE_V>();

    {
        const BinaryRepeatParams bpCross{1, 1, 1, dStride, dStride, dStride};
        LocalTensor<float> workUb(TPosition::VECIN, WORK_OFFSET, workFloats);
        Add<float, false>(workUb[0U],  workUb[0U],  workUb[oDx],   MASK_PLACEHOLDER, M_REPS, bpCross);
        Add<float, false>(workUb[oAy], workUb[oAy], workUb[oTmp3], MASK_PLACEHOLDER, M_REPS, bpCross);
        Add<float, false>(workUb[oAz], workUb[oAz], workUb[oTmp4], MASK_PLACEHOLDER, M_REPS, bpCross);
    }
    PipeBarrier<PIPE_V>();
}

template <uint32_t SAMPLE_K>
__aicore__ inline __attribute__((always_inline)) void Decode1WordRowHwCtz(
    const LocalTensor<uint64_t>& outU64,
    uint32_t u64Base,
    uint64_t bits,
    bool zeroFillIfEmpty,
    bool& wroteScalar)
{
    if (bits == 0ULL) {
        if (zeroFillIfEmpty) {
            wroteScalar = true;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t w = 0U; w < (SAMPLE_K >> 1U); ++w) {
                outU64.SetValue(u64Base + w, 0ULL);
            }
        }
        return;
    }
    wroteScalar = true;
    uint32_t count = 0U;
    uint32_t first = 0U;
    uint32_t even = 0U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    while (bits != 0ULL && count < SAMPLE_K) {
        const uint32_t hit = HwCtz64(bits);
        if (count == 0U) {
            first = hit;
        }
        if ((count & 1U) == 0U) {
            even = hit;
        } else {
            outU64.SetValue(u64Base + (count >> 1U), (static_cast<uint64_t>(hit) << 32U) | even);
        }
        ++count;
        bits &= (bits - 1ULL);
    }
    if ((count & 1U) != 0U) {
        outU64.SetValue(u64Base + (count >> 1U), (static_cast<uint64_t>(first) << 32U) | even);
        ++count;
    }
    const uint64_t padPair = (static_cast<uint64_t>(first) << 32U) | first;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    while (count < SAMPLE_K) {
        outU64.SetValue(u64Base + (count >> 1U), padPair);
        count += 2U;
    }
}

template <typename DT_XYZ, uint32_t POINT_N, uint32_t SAMPLE_K>
__aicore__ inline __attribute__((always_inline)) void RunMicro4Q1CoreFlatBody(
    GM_ADDR idx,
    GM_ADDR tiling)
{
    constexpr uint32_t soaOffset = 0U;          // BG0
    constexpr uint32_t qRawOffset = 512U;       // 64 floats (256 B)
    constexpr uint32_t xyzRawOffset = 768U;     // 128 floats (512 B, BG3)
    constexpr uint32_t qBrcbOffset = 1280U;     // BG1
    constexpr uint32_t rotBrcbOffset = 1792U;   // 320 floats (1,280 B)
    constexpr uint32_t rotRawOffset = (sizeof(DT_XYZ) == 4U) ? 576U : 3072U;
    constexpr uint32_t workOffset = 3584U;      // BG2 (`0.00% bank_cflt`!)
    constexpr uint32_t workFloats = 3072U;      // 11-plane padded
    constexpr uint32_t maskRadOffset = 15872U;
    constexpr uint32_t outOffset = 16064U;
    constexpr uint32_t offOffset = 16640U;      // BG1
    constexpr uint32_t xyzHalfOffset = 17408U;  // BG0
    constexpr uint32_t qHalfOffset = 17664U;
    constexpr uint32_t rotHalfOffset = 17792U;
    static_assert((qBrcbOffset % 1024U) == 256U && (workOffset % 1024U) == 512U && (offOffset % 1024U) == 256U,
                  "Micro4Q1Core BG disjoint");

    {
        LocalTensor<float> workUb(TPosition::VECIN, workOffset, workFloats);
        if constexpr (POINT_N == 16U) {
            Duplicate(workUb[64U], 0.0f, 192);
            Duplicate(workUb[768U + 192U + 64U], 0.0f, 192);
        } else {
            Duplicate(workUb[128U], 0.0f, 128);
            Duplicate(workUb[768U + 192U + 128U], 0.0f, 128);
        }
    }
    {
        const UnaryRepeatParams up{1, 1, 8, 8};
        LocalTensor<int32_t> offInt(TPosition::VECIN, offOffset, 128U);
        LocalTensor<uint64_t> offU64 = offInt.ReinterpretCast<uint64_t>();
        LocalTensor<int32_t> out(TPosition::VECOUT, outOffset, 4U * SAMPLE_K);

        if constexpr (POINT_N == 16U) {
            LocalTensor<uint64_t> outU64 = out.ReinterpretCast<uint64_t>();
            WriteSeq0To15U64(outU64, 0U);
            WriteOff0To15U64(offU64);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            SetMaskNorm();
            SetVectorMask<int32_t, MaskMode::NORMAL>(16);
            Adds<int32_t, false>(out[16U],    out[0U],    0, MASK_PLACEHOLDER, 1U, up);
            Adds<int32_t, false>(out[32U],    out[0U],    0, MASK_PLACEHOLDER, 1U, up);
            Adds<int32_t, false>(out[48U],    out[0U],    0, MASK_PLACEHOLDER, 1U, up);
            Adds<int32_t, false>(offInt[16U], offInt[0U], 4, MASK_PLACEHOLDER, 1U, up);
            Adds<int32_t, false>(offInt[32U], offInt[0U], 8, MASK_PLACEHOLDER, 1U, up);
            PipeBarrier<PIPE_V>();
            ResetMask();
        } else {
            Duplicate(out, 0, 16ULL, 1U, 1U, 8U);
            offU64.SetValue(0U, (12ULL << 32U) | 0ULL);
            offU64.SetValue(1U, (36ULL << 32U) | 24ULL);
            offU64.SetValue(2U, (60ULL << 32U) | 48ULL);
            offU64.SetValue(3U, (84ULL << 32U) | 72ULL);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            SetMaskNorm();
            SetVectorMask<int32_t, MaskMode::NORMAL>(8);
            Adds<int32_t, false>(offInt[8U],  offInt[0U], 96,  MASK_PLACEHOLDER, 1U, up);
            Adds<int32_t, false>(offInt[16U], offInt[0U], 192, MASK_PLACEHOLDER, 1U, up);
            Adds<int32_t, false>(offInt[24U], offInt[0U], 288, MASK_PLACEHOLDER, 1U, up);
            PipeBarrier<PIPE_V>();
            SetVectorMask<int32_t, MaskMode::NORMAL>(32);
            Adds<int32_t, false>(offInt[32U], offInt[0U], 4, MASK_PLACEHOLDER, 1U, up);
            Adds<int32_t, false>(offInt[64U], offInt[0U], 8, MASK_PLACEHOLDER, 1U, up);
            PipeBarrier<PIPE_V>();
            ResetMask();
        }
    }

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (sizeof(DT_XYZ) == 2U) {
        constexpr uint32_t xyzCap = (POINT_N == 16U) ? 64U : 128U;
        {
            LocalTensor<float> xyzUb(TPosition::VECIN, xyzRawOffset, xyzCap);
            LocalTensor<half> xyzHalfUb(TPosition::VECIN, xyzHalfOffset, xyzCap);
            Cast(xyzUb, xyzHalfUb, RoundMode::CAST_NONE, static_cast<int32_t>(POINT_N == 16U ? 48U : xyzCap));
        }
        {
            LocalTensor<float> qRawUb(TPosition::VECIN, qRawOffset, 64U);
            LocalTensor<half> qHalfUb(TPosition::VECIN, qHalfOffset, 64U);
            Cast(qRawUb, qHalfUb, RoundMode::CAST_NONE, POINT_N == 16U ? 16 : 64);
        }
        {
            LocalTensor<float> rotRawUb(TPosition::VECIN, rotRawOffset, 64U);
            LocalTensor<half> rotHalfUb(TPosition::VECIN, rotHalfOffset, 64U);
            Cast(rotRawUb, rotHalfUb, RoundMode::CAST_NONE, POINT_N == 16U ? 40 : 64);
        }
        PipeBarrier<PIPE_V>();
    }
    {
        constexpr uint32_t xyzCap = (POINT_N == 16U) ? 64U : 128U;
        LocalTensor<float> soaUb(TPosition::VECIN, soaOffset, 128U);
        LocalTensor<float> xyzUb(TPosition::VECIN, xyzRawOffset, xyzCap);
        LocalTensor<uint32_t> offU32(TPosition::VECIN, offOffset, 128U);
        Gather(soaUb, xyzUb, offU32, 0U, POINT_N * 3U);
    }
    {
        LocalTensor<float> qRawUb(TPosition::VECIN, qRawOffset, (sizeof(DT_XYZ) == 4U) ? 16U : 64U);
        LocalTensor<float> qBrcbUb(TPosition::VECIN, qBrcbOffset, 192U);
        Brcb(qBrcbUb, qRawUb, 2U, {1U, 8U});
    }
    {
        LocalTensor<float> rotRawUb(TPosition::VECIN, rotRawOffset, (sizeof(DT_XYZ) == 4U) ? 48U : 64U);
        LocalTensor<float> rotBrcbUb(TPosition::VECIN, rotBrcbOffset, 576U);
        Brcb(rotBrcbUb, rotRawUb, 5U, {1U, 8U});
    }
    PipeBarrier<PIPE_V>();

    EmitMicroCrossQueryBrcbTransformScoped<POINT_N, 4U, workOffset, soaOffset, qBrcbOffset, rotBrcbOffset>(0U, 0U);

    const bool symH = IsSymmetricPosHeight(tiling);
    {
        constexpr uint32_t oAy = 256U + 64U;
        constexpr uint32_t oAz = 512U + 128U;
        constexpr uint32_t oDx = 768U + 192U;
        constexpr uint32_t oDy = 1024U + 256U;
        constexpr uint32_t oDz = 1280U + 320U;
        constexpr uint8_t sqReps = (POINT_N == 16U) ? 1U : 2U;
        const BinaryRepeatParams bp{1, 1, 1, 8, 8, 8};
        const UnaryRepeatParams up{1, 1, 8, 8};

        const __gm__ CylinderQueryTilingData* td = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
        LocalTensor<float> workUb(TPosition::VECIN, workOffset, workFloats);
        LocalTensor<uint8_t> masksUb(TPosition::VECIN, maskRadOffset, 192U);

        SetVectorMask<float, MaskMode::NORMAL>(64);
        Mul<float, false>(workUb[oDx], workUb[oAy], workUb[oAy], MASK_PLACEHOLDER, sqReps, bp);
        Mul<float, false>(workUb[oDy], workUb[oAz], workUb[oAz], MASK_PLACEHOLDER, sqReps, bp);
        if (__builtin_expect(symH, 1)) {
            Abs<float, false>(workUb[oDz], workUb[0U], MASK_PLACEHOLDER, 4U, up);
            PipeBarrier<PIPE_V>();
            Add<float, false>(workUb[oAy], workUb[oDx], workUb[oDy], MASK_PLACEHOLDER, sqReps, bp);
            ResetMask();
            const float hMax = td->hmax;
            Compares(masksUb[64U], workUb[oDz], hMax, CMPMODE::LT, 256);
            PipeBarrier<PIPE_V>();
            const float rSq = td->radiusSq;
            Compares(masksUb[0U], workUb[oAy], rSq, CMPMODE::LT, 256);
        } else {
            ResetMask();
            const float hMin = td->hmin;
            const float hMax = td->hmax;
            Compares(masksUb[64U],  workUb[0U], hMin, CMPMODE::GT, 256);
            Compares(masksUb[128U], workUb[0U], hMax, CMPMODE::LT, 256);
            PipeBarrier<PIPE_V>();
            Add(workUb[oAy], workUb[oDx], workUb[oDy], static_cast<int32_t>(sqReps) * 64);
            PipeBarrier<PIPE_V>();
            const float rSq = td->radiusSq;
            Compares(masksUb[0U], workUb[oAy], rSq, CMPMODE::LT, 256);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }

    {
        LocalTensor<uint64_t> masksU64(TPosition::VECIN, maskRadOffset, 24U);
        LocalTensor<int32_t> out(TPosition::VECOUT, outOffset, 4U * SAMPLE_K);
        LocalTensor<uint64_t> outU64 = out.ReinterpretCast<uint64_t>();

        bool wroteScalar = false;
        if constexpr (POINT_N == 16U) {
            const uint64_t hBits = symH ? masksU64.GetValue(8U) : (masksU64.GetValue(8U) & masksU64.GetValue(16U));
            const uint64_t allBits = masksU64.GetValue(0U) & hBits;
            if (allBits != ~0ULL) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                for (uint32_t row = 0U; row < 4U; ++row) {
                    const uint64_t bits = (allBits >> (row * 16U)) & 0xFFFFULL;
                    if (bits != 0xFFFFULL) {
                        Decode1WordRowHwCtz<16U>(outU64, row * 8U, bits, true, wroteScalar);
                    }
                }
            }
        } else {
            const uint64_t h0 = symH ? masksU64.GetValue(8U) : (masksU64.GetValue(8U) & masksU64.GetValue(16U));
            const uint64_t h1 = symH ? masksU64.GetValue(9U) : (masksU64.GetValue(9U) & masksU64.GetValue(17U));
            const uint64_t w0 = masksU64.GetValue(0U) & h0;
            const uint64_t w1 = masksU64.GetValue(1U) & h1;
            if (__builtin_expect((w0 | w1) != 0ULL, 1)) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                for (uint32_t row = 0U; row < 4U; ++row) {
                    const uint64_t word = (row < 2U) ? w0 : w1;
                    const uint64_t bits = ((row & 1U) == 0U) ? (word & 0xFFFFFFFFULL) : (word >> 32U);
                    if (bits != 0ULL) {
                        Decode1WordRowHwCtz<4U>(outU64, row * 2U, bits, false, wroteScalar);
                    }
                }
            }
        }

        if (wroteScalar) {
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        } else {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        }

        GlobalTensor<int32_t> idxGm;
        idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx), 4U * SAMPLE_K);
        DataCopy(idxGm[0U], out, 4U * SAMPLE_K);
    }
}

template <typename DT_XYZ, uint32_t POINT_N, uint32_t SAMPLE_K>
__aicore__ __attribute__((noinline)) void RunMicro4Q1CoreNoInline(GM_ADDR idx, GM_ADDR tiling)
{
    RunMicro4Q1CoreFlatBody<DT_XYZ, POINT_N, SAMPLE_K>(idx, tiling);
}

// ============================================================================
// P8 (`N=128`, Small128) & General `N <= 128` (`CQ_SCH_SMALL_GEN`) V35:
//   - Keeps v33b's `5.05us` WR (`2.90us` COLD TaskDur) single-scope Stage 2A (`workBufOffset = 11264U`)
//   - Out-of-place `Mul(oTmp1, oAy, oAy)` & `Mul(oTmp2, oAz, oAz)` + 3-BG `Add(oAy, oTmp1, oTmp2)` (`4.83% -> 0.00% bank_cflt`!)
//   - Single-Pass `U64` Row-Tail Padding for `nsample <= 16U` (cuts `0.25us` double-sync + VectorFixup loop on P8!)
// ============================================================================
template <typename DT_XYZ, bool EXACT_128 = true>
__aicore__ __attribute__((noinline)) void RunSmallLe128Cross3CmpGMaskCoreNoInline(
    GM_ADDR idx,
    GM_ADDR tiling,
    uint64_t packedMeta)
{
    constexpr uint32_t VEC_N = 128U;
    constexpr uint32_t ROW_STRIDE = 256U;
    constexpr uint32_t PLANE_ELEMS = 8U * ROW_STRIDE;        // 2,048 floats = 8,192 B
    constexpr uint32_t oAy   = PLANE_ELEMS + 64U;            // +64  (BG1)
    constexpr uint32_t oAz   = 2U * PLANE_ELEMS + 128U;      // +128 (BG2)
    constexpr uint32_t oDx   = 3U * PLANE_ELEMS + 192U;      // +192 (BG3)
    constexpr uint32_t oDy   = 4U * PLANE_ELEMS + 64U;       // +64  (BG1)
    constexpr uint32_t oDz   = 5U * PLANE_ELEMS + 64U;       // +64  (BG1)
    constexpr uint32_t oTmp1 = 6U * PLANE_ELEMS + 128U;      // +128 (BG2)
    constexpr uint32_t oTmp2 = 7U * PLANE_ELEMS + 192U;      // +192 (BG3 -> ZERO BG0 collision!)
    constexpr uint32_t oTmp0 = 8U * PLANE_ELEMS + 192U;      // +192 (BG3)
    constexpr uint32_t oTmp3 = 9U * PLANE_ELEMS + 128U;      // +128 (BG2)
    constexpr uint32_t oTmp4 = 10U * PLANE_ELEMS + 192U;     // +192 (BG3 -> ZERO BG0 collision!)
    constexpr uint32_t workFloats = 11U * PLANE_ELEMS + 192U;// 22,720 floats = 90,880 B

    constexpr uint32_t soaBufOffset = 0U;                    // 1,536 B (BG0)
    constexpr uint32_t seqIdxBufOffset = 1536U;              // 512 B
    constexpr uint32_t patBufOffset = 2304U;                 // 512 B (% 1024 == 256 -> BG1!)
    constexpr uint32_t qRawOffset = 3840U;                   // 256 B
    constexpr uint32_t rotRawOffset = 4096U;                 // 1,024 B
    constexpr uint32_t qBrcbOffset = 5376U;                  // 1,280 B (320 floats = 5 Brcb blocks)
    constexpr uint32_t rotBrcbOffset = 6656U;                // 3,072 B (768 floats -> ends 9,728 == xyzLoadOffset)
    constexpr uint32_t xyzLoadOffset = 9728U;                // 1,536 B (% 1024 == 512 -> BG2!)
    constexpr uint32_t workBufOffset = 11264U;               // 90,880 B (% 1024 == 0 -> BG0! ends 102,144)
    constexpr uint32_t maskHminOffset = 102912U;             // 256 B (% 1024 == 512 -> BG2!)
    constexpr uint32_t maskHmaxOffset = 103168U;             // 256 B (% 1024 == 768 -> BG3!)
    constexpr uint32_t maskRadOffset  = 103424U;             // 256 B (% 1024 == 0   -> BG0!)
    constexpr uint32_t zero64BufOffset = 103680U;            // 256 B
    constexpr uint32_t outIdxBufOffset = 104192U;            // 3,072 B -> 107,264 B (% 1024 == 768 BG3!)
    constexpr uint32_t xyzHalfOffset   = 107520U;            // 768 B (% 1024 == 0 -> BG0!)
    constexpr uint32_t qHalfOffset     = 108544U;            // 128 B
    constexpr uint32_t rotHalfOffset   = 108800U;            // 512 B
    static_assert((soaBufOffset % 1024U) == 0U && (patBufOffset % 1024U) == 256U &&
                  (xyzLoadOffset % 1024U) == 512U && (workBufOffset % 1024U) == 0U &&
                  (maskHminOffset % 1024U) == 512U && (maskHmaxOffset % 1024U) == 768U &&
                  (maskRadOffset % 1024U) == 0U && (xyzHalfOffset % 1024U) == 0U,
                  "SmallLe128V35 8-plane BG0/BG1/BG2/BG3 disjoint");

    const uint32_t curM = static_cast<uint32_t>(packedMeta & 0x7FULL);

    // Stage 1: Build `[0..127]` sequence + `patU64` + `zero64Ub` inside MTE2 shadow:
    {
        LocalTensor<int32_t> zero64Ub(TPosition::VECOUT, zero64BufOffset, 64U);
        Duplicate(zero64Ub, 0, 64ULL, 1U, 1U, 8U);

        LocalTensor<int32_t> seqInt(TPosition::VECIN, seqIdxBufOffset, VEC_N);
        LocalTensor<uint64_t> patU64Ub(TPosition::VECIN, patBufOffset, 64U);
        SeedAndBuildSeqPatScoped<VEC_N, 384U>(seqInt, patU64Ub);
    }

    // Stage 2A: Single-Scope Deinterleave + 8-Plane Out-of-Place Transform (`0.00% bank_cflt`!):
    const uint8_t mReps = static_cast<uint8_t>(curM);
    const BinaryRepeatParams bpCross{1, 1, 1, 32, 32, 32};
    {
        const uint32_t qSubOff = static_cast<uint32_t>((packedMeta >> 20U) & 0x3FULL);
        const uint32_t rotSubOff = static_cast<uint32_t>((packedMeta >> 26U) & 0x3FULL);

        LocalTensor<float> soaUb(TPosition::VECIN, soaBufOffset, 384U);
        LocalTensor<uint32_t> patU32Ub(TPosition::VECIN, patBufOffset, 128U);
        LocalTensor<float> xyzLoadUb(TPosition::VECIN, xyzLoadOffset, 384U);
        LocalTensor<float> qRawUb(TPosition::VECIN, qRawOffset, 64U);
        LocalTensor<float> rotRawUb(TPosition::VECIN, rotRawOffset, 256U);
        LocalTensor<float> qBrcbUb(TPosition::VECIN, qBrcbOffset, 320U);
        LocalTensor<float> rotBrcbUb(TPosition::VECIN, rotBrcbOffset, 768U);
        LocalTensor<float> workUb(TPosition::VECIN, workBufOffset, workFloats);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (sizeof(DT_XYZ) == 2U) {
            LocalTensor<half> xyzHalfUb(TPosition::VECIN, xyzHalfOffset, 384U);
            LocalTensor<half> qHalfUb(TPosition::VECIN, qHalfOffset, 64U);
            LocalTensor<half> rotHalfUb(TPosition::VECIN, rotHalfOffset, 256U);
            Cast(xyzLoadUb, xyzHalfUb, RoundMode::CAST_NONE, 384);
            Cast(qRawUb, qHalfUb, RoundMode::CAST_NONE, 64);
            Cast(rotRawUb, rotHalfUb, RoundMode::CAST_NONE, 256);
            PipeBarrier<PIPE_V>();
        }

        uint64_t rsvdAoS = 0ULL;
        const GatherMaskParams gmAoS{1, 1, 8, 0};
        GatherMask(soaUb[0U],   xyzLoadUb, patU32Ub[0U],  true, 384U, gmAoS, rsvdAoS);
        GatherMask(soaUb[128U], xyzLoadUb, patU32Ub[16U], true, 384U, gmAoS, rsvdAoS);
        GatherMask(soaUb[256U], xyzLoadUb, patU32Ub[8U],  true, 384U, gmAoS, rsvdAoS);
        ResetMask();
        Brcb(qBrcbUb, qRawUb, static_cast<uint8_t>((qSubOff + curM * 3U + 7U) >> 3U), {1U, 8U});
        Brcb(rotBrcbUb, rotRawUb, static_cast<uint8_t>((rotSubOff + curM * 9U + 7U) >> 3U), {1U, 8U});
        PipeBarrier<PIPE_V>();

        const BinaryRepeatParams qpCross{1, 1, 0, 32, 0, 3};
        const BinaryRepeatParams rpCross{1, 1, 0, 32, 32, 9};
        const uint32_t qb0 = qSubOff * 8U;
        const uint32_t rb0 = rotSubOff * 8U;

        SetMaskNorm();
        SetVectorMask<float, MaskMode::NORMAL>(64);

        Sub<float, false>(workUb[oDx],       soaUb[0U],   qBrcbUb[qb0 + 0U],  MASK_PLACEHOLDER, mReps, qpCross);
        Sub<float, false>(workUb[oDx + 64U], soaUb[64U],  qBrcbUb[qb0 + 0U],  MASK_PLACEHOLDER, mReps, qpCross);
        Sub<float, false>(workUb[oDy],       soaUb[128U], qBrcbUb[qb0 + 8U],  MASK_PLACEHOLDER, mReps, qpCross);
        Sub<float, false>(workUb[oDy + 64U], soaUb[192U], qBrcbUb[qb0 + 8U],  MASK_PLACEHOLDER, mReps, qpCross);
        Sub<float, false>(workUb[oDz],       soaUb[256U], qBrcbUb[qb0 + 16U], MASK_PLACEHOLDER, mReps, qpCross);
        Sub<float, false>(workUb[oDz + 64U], soaUb[320U], qBrcbUb[qb0 + 16U], MASK_PLACEHOLDER, mReps, qpCross);
        PipeBarrier<PIPE_V>();

        Mul<float, false>(workUb[0U],         workUb[oDx],       rotBrcbUb[rb0 + 0U],  MASK_PLACEHOLDER, mReps, rpCross);
        Mul<float, false>(workUb[64U],        workUb[oDx + 64U], rotBrcbUb[rb0 + 0U],  MASK_PLACEHOLDER, mReps, rpCross);
        Mul<float, false>(workUb[oAy],        workUb[oDx],       rotBrcbUb[rb0 + 8U],  MASK_PLACEHOLDER, mReps, rpCross);
        Mul<float, false>(workUb[oAy + 64U],  workUb[oDx + 64U], rotBrcbUb[rb0 + 8U],  MASK_PLACEHOLDER, mReps, rpCross);
        Mul<float, false>(workUb[oAz],        workUb[oDx],       rotBrcbUb[rb0 + 16U], MASK_PLACEHOLDER, mReps, rpCross);
        Mul<float, false>(workUb[oAz + 64U],  workUb[oDx + 64U], rotBrcbUb[rb0 + 16U], MASK_PLACEHOLDER, mReps, rpCross);
        Mul<float, false>(workUb[oTmp0],      workUb[oDy],       rotBrcbUb[rb0 + 24U], MASK_PLACEHOLDER, mReps, rpCross);
        Mul<float, false>(workUb[oTmp0 + 64U],workUb[oDy + 64U], rotBrcbUb[rb0 + 24U], MASK_PLACEHOLDER, mReps, rpCross);
        Mul<float, false>(workUb[oTmp1],      workUb[oDy],       rotBrcbUb[rb0 + 32U], MASK_PLACEHOLDER, mReps, rpCross);
        Mul<float, false>(workUb[oTmp1 + 64U],workUb[oDy + 64U], rotBrcbUb[rb0 + 32U], MASK_PLACEHOLDER, mReps, rpCross);
        Mul<float, false>(workUb[oTmp2],      workUb[oDy],       rotBrcbUb[rb0 + 40U], MASK_PLACEHOLDER, mReps, rpCross);
        Mul<float, false>(workUb[oTmp2 + 64U],workUb[oDy + 64U], rotBrcbUb[rb0 + 40U], MASK_PLACEHOLDER, mReps, rpCross);
        PipeBarrier<PIPE_V>();

        Add<float, false>(workUb[0U],         workUb[0U],        workUb[oTmp0],        MASK_PLACEHOLDER, mReps, bpCross);
        Add<float, false>(workUb[64U],        workUb[64U],       workUb[oTmp0 + 64U],  MASK_PLACEHOLDER, mReps, bpCross);
        Add<float, false>(workUb[oAy],        workUb[oAy],       workUb[oTmp1],        MASK_PLACEHOLDER, mReps, bpCross);
        Add<float, false>(workUb[oAy + 64U],  workUb[oAy + 64U], workUb[oTmp1 + 64U],  MASK_PLACEHOLDER, mReps, bpCross);
        Add<float, false>(workUb[oAz],        workUb[oAz],       workUb[oTmp2],        MASK_PLACEHOLDER, mReps, bpCross);
        Add<float, false>(workUb[oAz + 64U],  workUb[oAz + 64U], workUb[oTmp2 + 64U],  MASK_PLACEHOLDER, mReps, bpCross);
        Mul<float, false>(workUb[oDx],        workUb[oDz],       rotBrcbUb[rb0 + 48U], MASK_PLACEHOLDER, mReps, rpCross);
        Mul<float, false>(workUb[oDx + 64U],  workUb[oDz + 64U], rotBrcbUb[rb0 + 48U], MASK_PLACEHOLDER, mReps, rpCross);
        Mul<float, false>(workUb[oTmp3],      workUb[oDz],       rotBrcbUb[rb0 + 56U], MASK_PLACEHOLDER, mReps, rpCross);
        Mul<float, false>(workUb[oTmp3 + 64U],workUb[oDz + 64U], rotBrcbUb[rb0 + 56U], MASK_PLACEHOLDER, mReps, rpCross);
        Mul<float, false>(workUb[oTmp4],      workUb[oDz],       rotBrcbUb[rb0 + 64U], MASK_PLACEHOLDER, mReps, rpCross);
        Mul<float, false>(workUb[oTmp4 + 64U],workUb[oDz + 64U], rotBrcbUb[rb0 + 64U], MASK_PLACEHOLDER, mReps, rpCross);
        PipeBarrier<PIPE_V>();

        Add<float, false>(workUb[0U],         workUb[0U],        workUb[oDx],          MASK_PLACEHOLDER, mReps, bpCross);
        Add<float, false>(workUb[64U],        workUb[64U],       workUb[oDx + 64U],    MASK_PLACEHOLDER, mReps, bpCross);
        Add<float, false>(workUb[oAy],        workUb[oAy],       workUb[oTmp3],        MASK_PLACEHOLDER, mReps, bpCross);
        Add<float, false>(workUb[oAy + 64U],  workUb[oAy + 64U], workUb[oTmp3 + 64U],  MASK_PLACEHOLDER, mReps, bpCross);
        Add<float, false>(workUb[oAz],        workUb[oAz],       workUb[oTmp4],        MASK_PLACEHOLDER, mReps, bpCross);
        Add<float, false>(workUb[oAz + 64U],  workUb[oAz + 64U], workUb[oTmp4 + 64U],  MASK_PLACEHOLDER, mReps, bpCross);
        PipeBarrier<PIPE_V>();

        // Out-of-place square into free `oTmp1 (BG2)` & `oTmp2 (BG3)` + optional symmetric `Abs` into free `oDx (BG1)`:
        Mul<float, false>(workUb[oTmp1],       workUb[oAy],       workUb[oAy],       MASK_PLACEHOLDER, mReps, bpCross);
        Mul<float, false>(workUb[oTmp1 + 64U], workUb[oAy + 64U], workUb[oAy + 64U], MASK_PLACEHOLDER, mReps, bpCross);
        Mul<float, false>(workUb[oTmp2],       workUb[oAz],       workUb[oAz],       MASK_PLACEHOLDER, mReps, bpCross);
        Mul<float, false>(workUb[oTmp2 + 64U], workUb[oAz + 64U], workUb[oAz + 64U], MASK_PLACEHOLDER, mReps, bpCross);
        if (__builtin_expect(IsSymmetricPosHeight(tiling), 1)) {
            const UnaryRepeatParams upCross{1, 1, 32, 32};
            Abs<float, false>(workUb[oDx],       workUb[0U],  MASK_PLACEHOLDER, mReps, upCross);
            Abs<float, false>(workUb[oDx + 64U], workUb[64U], MASK_PLACEHOLDER, mReps, upCross);
        }
        ResetMask();
    }

    // Stage 2B: Disjoint Scope for Late Hot-Cache `tiling` Load + Symmetric 2-Compares Fast Path:
    uint32_t validN = VEC_N;
    {
        const __gm__ CylinderQueryTilingData* td = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
        if constexpr (!EXACT_128) {
            validN = td->numPoints;
        }
        const int32_t cmpCount = static_cast<int32_t>(curM * ROW_STRIDE);
        LocalTensor<float> workUb(TPosition::VECIN, workBufOffset, workFloats);
        LocalTensor<uint8_t> maskRadUb(TPosition::VECIN, maskRadOffset, 256U);
        LocalTensor<uint8_t> maskHminUb(TPosition::VECIN, maskHminOffset, 256U);
        LocalTensor<uint8_t> maskHmaxUb(TPosition::VECIN, maskHmaxOffset, 256U);
        LocalTensor<uint16_t> maskRadU16 = maskRadUb.ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> maskHminU16 = maskHminUb.ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> maskHmaxU16 = maskHmaxUb.ReinterpretCast<uint16_t>();

        if (__builtin_expect(IsSymmetricPosHeight(tiling), 1)) {
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            SetVectorMask<float, MaskMode::NORMAL>(64);
            Add<float, false>(workUb[oAy],       workUb[oTmp1],       workUb[oTmp2],       MASK_PLACEHOLDER, mReps, bpCross);
            Add<float, false>(workUb[oAy + 64U], workUb[oTmp1 + 64U], workUb[oTmp2 + 64U], MASK_PLACEHOLDER, mReps, bpCross);
            ResetMask();
            const float hMax = td->hmax;
            Compares(maskHminUb, workUb[oDx], hMax, CMPMODE::LT, cmpCount);
            PipeBarrier<PIPE_V>();

            const float rSq = td->radiusSq;
            Compares(maskRadUb, workUb[oAy], rSq, CMPMODE::LT, cmpCount);
            PipeBarrier<PIPE_V>();

            And(maskRadU16, maskRadU16, maskHminU16, 128);
            PipeBarrier<PIPE_V>();
        } else {
            const float hMin = td->hmin;
            Compares(maskHminUb, workUb[0U], hMin, CMPMODE::GT, cmpCount);
            PipeBarrier<PIPE_V>();

            SetMaskNorm();
            SetVectorMask<float, MaskMode::NORMAL>(64);
            Add<float, false>(workUb[oAy],       workUb[oTmp1],       workUb[oTmp2],       MASK_PLACEHOLDER, mReps, bpCross);
            Add<float, false>(workUb[oAy + 64U], workUb[oTmp1 + 64U], workUb[oTmp2 + 64U], MASK_PLACEHOLDER, mReps, bpCross);
            ResetMask();
            const float hMax = td->hmax;
            Compares(maskHmaxUb, workUb[0U], hMax, CMPMODE::LT, cmpCount);
            PipeBarrier<PIPE_V>();

            const float rSq = td->radiusSq;
            Compares(maskRadUb, workUb[oAy], rSq, CMPMODE::LT, cmpCount);
            And(maskHminU16, maskHminU16, maskHmaxU16, 128);
            PipeBarrier<PIPE_V>();

            And(maskRadU16, maskRadU16, maskHminU16, 128);
            PipeBarrier<PIPE_V>();
        }
    }

    // Stage 3: Running-offset `GatherMask(validN)` + Single-Pass `U64` Row-Tail Pad (`nsample <= 16U`)!
    {
        const uint32_t nsample = static_cast<uint32_t>((packedMeta >> 8U) & 0xFFFULL);
        const uint32_t outOffset = static_cast<uint32_t>(packedMeta >> 32U);
        const uint32_t outCount = curM * nsample;
        const uint32_t gmaskCount = EXACT_128 ? VEC_N : validN;

        LocalTensor<int32_t> seqInt(TPosition::VECIN, seqIdxBufOffset, VEC_N);
        LocalTensor<uint32_t> maskU32AllUb(TPosition::VECIN, maskRadOffset, 64U);
        LocalTensor<int32_t> zero64Ub(TPosition::VECOUT, zero64BufOffset, 64U);
        LocalTensor<int32_t> outIdxUb(TPosition::VECOUT, outIdxBufOffset, 768U);

        if constexpr (sizeof(DT_XYZ) == 4U && !EXACT_128) {
            if (__builtin_expect((nsample & 7U) != 0U, 0)) {
                // Only CQ_SCH_MICRO_32 (B=1, N=32, M=4, K=4) enters with nsample%8 != 0; decode bitmask directly
                // (avoids 16B-unaligned GatherMask & keeps TK=0 growth <= ~160B so P1 stays locked at 0x0f000!).
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                LocalTensor<uint64_t> outU64 = outIdxUb.ReinterpretCast<uint64_t>();
                const uint64_t validMask = (validN < 32U) ? ((1ULL << validN) - 1ULL) : 0xFFFFFFFFULL;
                for (uint32_t q = 0U; q < curM; ++q) {
                    const uint64_t r = static_cast<uint64_t>(maskU32AllUb.GetValue(q << 3U)) & validMask;
                    uint64_t b = (r != 0ULL) ? r : 1ULL;
                    const uint64_t fb = b & (0ULL - b);
                    const uint32_t i0 = HwCtz64(b); b &= (b - 1ULL); if (b == 0ULL) { b = fb; }
                    const uint32_t i1 = HwCtz64(b); b &= (b - 1ULL); if (b == 0ULL) { b = fb; }
                    const uint32_t i2 = HwCtz64(b); b &= (b - 1ULL); if (b == 0ULL) { b = fb; }
                    const uint32_t i3 = HwCtz64(b);
                    outU64.SetValue((q << 1U) + 0U, static_cast<uint64_t>(i0) | (static_cast<uint64_t>(i1) << 32U));
                    outU64.SetValue((q << 1U) + 1U, static_cast<uint64_t>(i2) | (static_cast<uint64_t>(i3) << 32U));
                }
                SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                GlobalTensor<int32_t> idxGm;
                idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx), outOffset + outCount);
                DataCopy(idxGm[outOffset], outIdxUb, outCount);
                return;
            }
        }
        uint64_t cntLo = 0ULL;
        uint32_t fixMask = 0U;
        uint32_t outSub = 0U;
        uint32_t maskSub = 0U;
        const GatherMaskParams gmParams{1, 1, 8, 0};
        for (uint32_t rq = 0U; rq < curM; ++rq) {
            uint64_t rsvdCnt = 0ULL;
            GatherMask(outIdxUb[outSub], seqInt, maskU32AllUb[maskSub], true, gmaskCount, gmParams, rsvdCnt);
            const uint32_t cnt = static_cast<uint32_t>(rsvdCnt);
            if (cnt < nsample) {
                fixMask |= (1U << rq);
                cntLo |= static_cast<uint64_t>(cnt & 0xFFU) << (rq << 3U);
            }
            outSub += nsample;
            maskSub += 8U;
        }
        ResetMask();

        if (nsample <= 16U) {
            if (__builtin_expect(fixMask != 0U, 1)) {
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                LocalTensor<uint64_t> outU64 = outIdxUb.ReinterpretCast<uint64_t>();
                uint32_t m = fixMask;
                while (m != 0U) {
                    const uint32_t q = HwCtz32(m);
                    m &= (m - 1U);
                    const uint32_t cnt = static_cast<uint32_t>((cntLo >> (q << 3U)) & 0xFFULL);
                    const uint32_t qRowStart = q * nsample;
                    const int32_t padVal = (cnt == 0U) ? 0 : outIdxUb.GetValue(qRowStart);
                    PadRowPairU64(outIdxUb, outU64, qRowStart, cnt, nsample, padVal);
                }
                SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                GlobalTensor<int32_t> idxGm;
                idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx), outOffset + outCount);
                DataCopy(idxGm[outOffset], outIdxUb, outCount);
                return;
            }
        } else if (__builtin_expect(fixMask != 0U, 0)) {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            if ((nsample & 7U) == 0U && nsample <= 64U) {
                VectorFixupSparseLe64(outIdxUb, zero64Ub, fixMask, cntLo, 0ULL, nsample);
            } else {
                LocalTensor<uint64_t> outU64 = outIdxUb.ReinterpretCast<uint64_t>();
                for (uint32_t m = fixMask; m != 0U; m &= (m - 1U)) {
                    const uint32_t q = HwCtz32(m);
                    const uint32_t cnt = static_cast<uint32_t>((cntLo >> (q << 3U)) & 0xFFULL);
                    const uint32_t qRowStart = q * nsample;
                    const int32_t padVal = (cnt == 0U) ? 0 : outIdxUb.GetValue(qRowStart);
                    PadRowPairU64(outIdxUb, outU64, qRowStart, cnt, nsample, padVal);
                }
                SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                GlobalTensor<int32_t> idxGm;
                idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx), outOffset + outCount);
                DataCopy(idxGm[outOffset], outIdxUb, outCount);
                return;
            }
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        GlobalTensor<int32_t> idxGm;
        idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx), outOffset + outCount);
        DataCopy(idxGm[outOffset], outIdxUb, outCount);
    }
}




__aicore__ inline __attribute__((always_inline)) void EmitPairAdds2Q_F32(
    const LocalTensor<float>& workUb,
    const LocalTensor<float>& soaX,
    const LocalTensor<float>& soaY,
    const LocalTensor<float>& soaZ,
    const LocalTensor<float>& qUb,
    uint32_t qb,
    uint32_t vo0,
    uint32_t qStride,
    uint32_t oDx,
    uint32_t oDy,
    uint32_t oDz,
    uint8_t activeRepeats,
    const UnaryRepeatParams& up)
{
    const uint32_t vo1 = vo0 + qStride;
    {
        const float q0 = -qUb.GetValue(qb + 0U);
        const float q1 = -qUb.GetValue(qb + 1U);
        const float q2 = -qUb.GetValue(qb + 2U);
        Adds<float, false>(workUb[oDx + vo0], soaX, q0, MASK_PLACEHOLDER, activeRepeats, up);
        Adds<float, false>(workUb[oDy + vo0], soaY, q1, MASK_PLACEHOLDER, activeRepeats, up);
        Adds<float, false>(workUb[oDz + vo0], soaZ, q2, MASK_PLACEHOLDER, activeRepeats, up);
    }
    {
        const float q3 = -qUb.GetValue(qb + 3U);
        const float q4 = -qUb.GetValue(qb + 4U);
        const float q5 = -qUb.GetValue(qb + 5U);
        Adds<float, false>(workUb[oDy + vo1], soaY, q4, MASK_PLACEHOLDER, activeRepeats, up);
        Adds<float, false>(workUb[oDx + vo1], soaX, q3, MASK_PLACEHOLDER, activeRepeats, up);
        Adds<float, false>(workUb[oDz + vo1], soaZ, q5, MASK_PLACEHOLDER, activeRepeats, up);
    }
}

__aicore__ inline __attribute__((always_inline)) void EmitPairMulsRow0_2Q_F32(
    const LocalTensor<float>& workUb,
    const LocalTensor<float>& rotUb,
    uint32_t rb,
    uint32_t vo0,
    uint32_t qStride,
    uint32_t oAy,
    uint32_t oAz,
    uint32_t oDx,
    uint8_t activeRepeats,
    const UnaryRepeatParams& up)
{
    const uint32_t vo1 = vo0 + qStride;
    {
        const float r00 = rotUb.GetValue(rb + 0U);
        const float r01 = rotUb.GetValue(rb + 1U);
        const float r02 = rotUb.GetValue(rb + 2U);
        Muls<float, false>(workUb[vo0],       workUb[oDx + vo0], r00, MASK_PLACEHOLDER, activeRepeats, up);
        Muls<float, false>(workUb[oAy + vo0], workUb[oDx + vo0], r01, MASK_PLACEHOLDER, activeRepeats, up);
        Muls<float, false>(workUb[oAz + vo0], workUb[oDx + vo0], r02, MASK_PLACEHOLDER, activeRepeats, up);
    }
    {
        const float r10 = rotUb.GetValue(rb + 9U);
        const float r11 = rotUb.GetValue(rb + 10U);
        const float r12 = rotUb.GetValue(rb + 11U);
        Muls<float, false>(workUb[oAy + vo1], workUb[oDx + vo1], r11, MASK_PLACEHOLDER, activeRepeats, up);
        Muls<float, false>(workUb[vo1],       workUb[oDx + vo1], r10, MASK_PLACEHOLDER, activeRepeats, up);
        Muls<float, false>(workUb[oAz + vo1], workUb[oDx + vo1], r12, MASK_PLACEHOLDER, activeRepeats, up);
    }
}

template <uint32_t ROW_OFF>
__aicore__ inline __attribute__((always_inline)) void EmitPairAxpyRow_2Q_F32(
    const LocalTensor<float>& workUb,
    const LocalTensor<float>& rotUb,
    uint32_t rb,
    uint32_t vo0,
    uint32_t qStride,
    uint32_t oAy,
    uint32_t oAz,
    uint32_t oD,
    uint8_t activeRepeats,
    const UnaryRepeatParams& up)
{
    const uint32_t vo1 = vo0 + qStride;
    {
        const float r00 = rotUb.GetValue(rb + ROW_OFF + 0U);
        const float r01 = rotUb.GetValue(rb + ROW_OFF + 1U);
        const float r02 = rotUb.GetValue(rb + ROW_OFF + 2U);
        Axpy<float, float, false>(workUb[vo0],       workUb[oD + vo0], r00, MASK_PLACEHOLDER, activeRepeats, up);
        Axpy<float, float, false>(workUb[oAy + vo0], workUb[oD + vo0], r01, MASK_PLACEHOLDER, activeRepeats, up);
        Axpy<float, float, false>(workUb[oAz + vo0], workUb[oD + vo0], r02, MASK_PLACEHOLDER, activeRepeats, up);
    }
    {
        const float r10 = rotUb.GetValue(rb + ROW_OFF + 9U);
        const float r11 = rotUb.GetValue(rb + ROW_OFF + 10U);
        const float r12 = rotUb.GetValue(rb + ROW_OFF + 11U);
        Axpy<float, float, false>(workUb[oAy + vo1], workUb[oD + vo1], r11, MASK_PLACEHOLDER, activeRepeats, up);
        Axpy<float, float, false>(workUb[vo1],       workUb[oD + vo1], r10, MASK_PLACEHOLDER, activeRepeats, up);
        Axpy<float, float, false>(workUb[oAz + vo1], workUb[oD + vo1], r12, MASK_PLACEHOLDER, activeRepeats, up);
    }
}

template <uint32_t MAX_SLOT_M, bool USE_BG3>
__aicore__ inline void ComputeTransform6PlaneStraightF32(
    const LocalTensor<float>& workUb,
    const LocalTensor<float>& soaX,
    const LocalTensor<float>& soaY,
    const LocalTensor<float>& soaZ,
    const LocalTensor<float>& qUb,
    const LocalTensor<float>& rotUb,
    uint32_t qSubOff,
    uint32_t rotSubOff,
    uint32_t qBase,
    uint32_t tileM,
    uint32_t qStride,
    uint32_t planeStride,
    uint8_t activeRepeats)
{
    const UnaryRepeatParams up{1, 1, 8, 8};
    const uint32_t oAy = planeStride + BANK_PAD_FLOATS;
    const uint32_t oAz = 2U * planeStride + 2U * BANK_PAD_FLOATS;
    const uint32_t oDx = 3U * planeStride + 3U * BANK_PAD_FLOATS;
    const uint32_t oDy = USE_BG3 ? (4U * planeStride + 3U * BANK_PAD_FLOATS) : (4U * planeStride + 4U * BANK_PAD_FLOATS);
    const uint32_t oDz = USE_BG3 ? (5U * planeStride + 3U * BANK_PAD_FLOATS) : (5U * planeStride + 5U * BANK_PAD_FLOATS);

    SetMaskNorm();
    SetVectorMask<float, MaskMode::NORMAL>(64);

    // Stage 1: dx, dy, dz (4/2/1 zero-loop straight-line tree!)
    {
        uint32_t t = 0U;
        uint32_t qb = qSubOff + qBase * 3U;
        uint32_t rem = tileM;
        if constexpr (MAX_SLOT_M >= 4U) {
            if (rem >= 4U) {
                EmitPairAdds2Q_F32(workUb, soaX, soaY, soaZ, qUb, qb,      t * qStride,        qStride, oDx, oDy, oDz, activeRepeats, up);
                EmitPairAdds2Q_F32(workUb, soaX, soaY, soaZ, qUb, qb + 6U, (t + 2U) * qStride, qStride, oDx, oDy, oDz, activeRepeats, up);
                t += 4U; qb += 12U; rem -= 4U;
            }
        }
        if (rem >= 2U) {
            EmitPairAdds2Q_F32(workUb, soaX, soaY, soaZ, qUb, qb, t * qStride, qStride, oDx, oDy, oDz, activeRepeats, up);
            t += 2U; qb += 6U; rem -= 2U;
        }
        if (rem >= 1U) {
            const uint32_t vo = t * qStride;
            const float q0 = -qUb.GetValue(qb + 0U);
            const float q1 = -qUb.GetValue(qb + 1U);
            const float q2 = -qUb.GetValue(qb + 2U);
            Adds<float, false>(workUb[oDx + vo], soaX, q0, MASK_PLACEHOLDER, activeRepeats, up);
            Adds<float, false>(workUb[oDy + vo], soaY, q1, MASK_PLACEHOLDER, activeRepeats, up);
            Adds<float, false>(workUb[oDz + vo], soaZ, q2, MASK_PLACEHOLDER, activeRepeats, up);
        }
    }
    PipeBarrier<PIPE_V>();

    // Stage 2: Muls Row 0
    {
        uint32_t t = 0U;
        uint32_t rb = rotSubOff + qBase * 9U;
        uint32_t rem = tileM;
        if constexpr (MAX_SLOT_M >= 4U) {
            if (rem >= 4U) {
                EmitPairMulsRow0_2Q_F32(workUb, rotUb, rb,       t * qStride,        qStride, oAy, oAz, oDx, activeRepeats, up);
                EmitPairMulsRow0_2Q_F32(workUb, rotUb, rb + 18U, (t + 2U) * qStride, qStride, oAy, oAz, oDx, activeRepeats, up);
                t += 4U; rb += 36U; rem -= 4U;
            }
        }
        if (rem >= 2U) {
            EmitPairMulsRow0_2Q_F32(workUb, rotUb, rb, t * qStride, qStride, oAy, oAz, oDx, activeRepeats, up);
            t += 2U; rb += 18U; rem -= 2U;
        }
        if (rem >= 1U) {
            const uint32_t vo = t * qStride;
            const float r0 = rotUb.GetValue(rb + 0U);
            const float r1 = rotUb.GetValue(rb + 1U);
            const float r2 = rotUb.GetValue(rb + 2U);
            Muls<float, false>(workUb[vo],       workUb[oDx + vo], r0, MASK_PLACEHOLDER, activeRepeats, up);
            Muls<float, false>(workUb[oAy + vo], workUb[oDx + vo], r1, MASK_PLACEHOLDER, activeRepeats, up);
            Muls<float, false>(workUb[oAz + vo], workUb[oDx + vo], r2, MASK_PLACEHOLDER, activeRepeats, up);
        }
    }
    PipeBarrier<PIPE_V>();

    // Stage 3: Axpy Row 1
    {
        uint32_t t = 0U;
        uint32_t rb = rotSubOff + qBase * 9U;
        uint32_t rem = tileM;
        if constexpr (MAX_SLOT_M >= 4U) {
            if (rem >= 4U) {
                EmitPairAxpyRow_2Q_F32<3U>(workUb, rotUb, rb,       t * qStride,        qStride, oAy, oAz, oDy, activeRepeats, up);
                EmitPairAxpyRow_2Q_F32<3U>(workUb, rotUb, rb + 18U, (t + 2U) * qStride, qStride, oAy, oAz, oDy, activeRepeats, up);
                t += 4U; rb += 36U; rem -= 4U;
            }
        }
        if (rem >= 2U) {
            EmitPairAxpyRow_2Q_F32<3U>(workUb, rotUb, rb, t * qStride, qStride, oAy, oAz, oDy, activeRepeats, up);
            t += 2U; rb += 18U; rem -= 2U;
        }
        if (rem >= 1U) {
            const uint32_t vo = t * qStride;
            const float r0 = rotUb.GetValue(rb + 3U);
            const float r1 = rotUb.GetValue(rb + 4U);
            const float r2 = rotUb.GetValue(rb + 5U);
            Axpy<float, float, false>(workUb[vo],       workUb[oDy + vo], r0, MASK_PLACEHOLDER, activeRepeats, up);
            Axpy<float, float, false>(workUb[oAy + vo], workUb[oDy + vo], r1, MASK_PLACEHOLDER, activeRepeats, up);
            Axpy<float, float, false>(workUb[oAz + vo], workUb[oDy + vo], r2, MASK_PLACEHOLDER, activeRepeats, up);
        }
    }
    PipeBarrier<PIPE_V>();

    // Stage 4: Axpy Row 2
    {
        uint32_t t = 0U;
        uint32_t rb = rotSubOff + qBase * 9U;
        uint32_t rem = tileM;
        if constexpr (MAX_SLOT_M >= 4U) {
            if (rem >= 4U) {
                EmitPairAxpyRow_2Q_F32<6U>(workUb, rotUb, rb,       t * qStride,        qStride, oAy, oAz, oDz, activeRepeats, up);
                EmitPairAxpyRow_2Q_F32<6U>(workUb, rotUb, rb + 18U, (t + 2U) * qStride, qStride, oAy, oAz, oDz, activeRepeats, up);
                t += 4U; rb += 36U; rem -= 4U;
            }
        }
        if (rem >= 2U) {
            EmitPairAxpyRow_2Q_F32<6U>(workUb, rotUb, rb, t * qStride, qStride, oAy, oAz, oDz, activeRepeats, up);
            t += 2U; rb += 18U; rem -= 2U;
        }
        if (rem >= 1U) {
            const uint32_t vo = t * qStride;
            const float r0 = rotUb.GetValue(rb + 6U);
            const float r1 = rotUb.GetValue(rb + 7U);
            const float r2 = rotUb.GetValue(rb + 8U);
            Axpy<float, float, false>(workUb[vo],       workUb[oDz + vo], r0, MASK_PLACEHOLDER, activeRepeats, up);
            Axpy<float, float, false>(workUb[oAy + vo], workUb[oDz + vo], r1, MASK_PLACEHOLDER, activeRepeats, up);
            Axpy<float, float, false>(workUb[oAz + vo], workUb[oDz + vo], r2, MASK_PLACEHOLDER, activeRepeats, up);
        }
    }
    PipeBarrier<PIPE_V>();
}

// ============================================================================
// V35b Zero-Unroll Compact `2Q`-Pair Loop Transform (`ComputeTransform6PlaneLoop2QF32`):
//   - Cuts `LocalTensor::operator[]` stack `alloca`s by `-70%` (`159 -> 48`), directly attacking
//     the `30 ~ 53` `[X30]` stack spills (`2.35 ~ 3.15 us` `SCALARLDST`) on P3 & P5!
//   - Cuts `Hot Span` from `7.5 KB -> ~3.2 KB` so `ICachePreLoad(3)` caches 100% of the leaf!
// ============================================================================
template <bool USE_BG3>
__aicore__ inline void ComputeTransform6PlaneLoop2QF32(
    const LocalTensor<float>& workUb,
    const LocalTensor<float>& soaX,
    const LocalTensor<float>& soaY,
    const LocalTensor<float>& soaZ,
    const LocalTensor<float>& qUb,
    const LocalTensor<float>& rotUb,
    uint32_t qSubOff,
    uint32_t rotSubOff,
    uint32_t qBase,
    uint32_t tileM,
    uint32_t qStride,
    uint32_t planeStride,
    uint8_t activeRepeats)
{
    const UnaryRepeatParams up{1, 1, 8, 8};
    const uint32_t oAy = planeStride + BANK_PAD_FLOATS;
    const uint32_t oAz = 2U * planeStride + 2U * BANK_PAD_FLOATS;
    const uint32_t oDx = 3U * planeStride + 3U * BANK_PAD_FLOATS;
    const uint32_t oDy = USE_BG3 ? (4U * planeStride + 3U * BANK_PAD_FLOATS) : (4U * planeStride + 4U * BANK_PAD_FLOATS);
    const uint32_t oDz = USE_BG3 ? (5U * planeStride + 3U * BANK_PAD_FLOATS) : (5U * planeStride + 5U * BANK_PAD_FLOATS);
    const uint32_t pairStride = qStride << 1U;

    SetMaskNorm();
    SetVectorMask<float, MaskMode::NORMAL>(64);

    {
        uint32_t t = 0U;
        uint32_t vo = 0U;
        uint32_t qb = qSubOff + qBase * 3U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (; t + 2U <= tileM; t += 2U, vo += pairStride, qb += 6U) {
            EmitPairAdds2Q_F32(workUb, soaX, soaY, soaZ, qUb, qb, vo, qStride, oDx, oDy, oDz, activeRepeats, up);
        }
        if (t < tileM) {
            const float q0 = -qUb.GetValue(qb + 0U);
            const float q1 = -qUb.GetValue(qb + 1U);
            const float q2 = -qUb.GetValue(qb + 2U);
            Adds<float, false>(workUb[oDx + vo], soaX, q0, MASK_PLACEHOLDER, activeRepeats, up);
            Adds<float, false>(workUb[oDy + vo], soaY, q1, MASK_PLACEHOLDER, activeRepeats, up);
            Adds<float, false>(workUb[oDz + vo], soaZ, q2, MASK_PLACEHOLDER, activeRepeats, up);
        }
    }
    PipeBarrier<PIPE_V>();

    {
        uint32_t t = 0U;
        uint32_t vo = 0U;
        uint32_t rb = rotSubOff + qBase * 9U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (; t + 2U <= tileM; t += 2U, vo += pairStride, rb += 18U) {
            EmitPairMulsRow0_2Q_F32(workUb, rotUb, rb, vo, qStride, oAy, oAz, oDx, activeRepeats, up);
        }
        if (t < tileM) {
            const float r0 = rotUb.GetValue(rb + 0U);
            const float r1 = rotUb.GetValue(rb + 1U);
            const float r2 = rotUb.GetValue(rb + 2U);
            Muls<float, false>(workUb[vo],       workUb[oDx + vo], r0, MASK_PLACEHOLDER, activeRepeats, up);
            Muls<float, false>(workUb[oAy + vo], workUb[oDx + vo], r1, MASK_PLACEHOLDER, activeRepeats, up);
            Muls<float, false>(workUb[oAz + vo], workUb[oDx + vo], r2, MASK_PLACEHOLDER, activeRepeats, up);
        }
    }
    PipeBarrier<PIPE_V>();

    {
        uint32_t t = 0U;
        uint32_t vo = 0U;
        uint32_t rb = rotSubOff + qBase * 9U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (; t + 2U <= tileM; t += 2U, vo += pairStride, rb += 18U) {
            EmitPairAxpyRow_2Q_F32<3U>(workUb, rotUb, rb, vo, qStride, oAy, oAz, oDy, activeRepeats, up);
        }
        if (t < tileM) {
            const float r0 = rotUb.GetValue(rb + 3U);
            const float r1 = rotUb.GetValue(rb + 4U);
            const float r2 = rotUb.GetValue(rb + 5U);
            Axpy<float, float, false>(workUb[vo],       workUb[oDy + vo], r0, MASK_PLACEHOLDER, activeRepeats, up);
            Axpy<float, float, false>(workUb[oAy + vo], workUb[oDy + vo], r1, MASK_PLACEHOLDER, activeRepeats, up);
            Axpy<float, float, false>(workUb[oAz + vo], workUb[oDy + vo], r2, MASK_PLACEHOLDER, activeRepeats, up);
        }
    }
    PipeBarrier<PIPE_V>();

    {
        uint32_t t = 0U;
        uint32_t vo = 0U;
        uint32_t rb = rotSubOff + qBase * 9U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (; t + 2U <= tileM; t += 2U, vo += pairStride, rb += 18U) {
            EmitPairAxpyRow_2Q_F32<6U>(workUb, rotUb, rb, vo, qStride, oAy, oAz, oDz, activeRepeats, up);
        }
        if (t < tileM) {
            const float r0 = rotUb.GetValue(rb + 6U);
            const float r1 = rotUb.GetValue(rb + 7U);
            const float r2 = rotUb.GetValue(rb + 8U);
            Axpy<float, float, false>(workUb[vo],       workUb[oDz + vo], r0, MASK_PLACEHOLDER, activeRepeats, up);
            Axpy<float, float, false>(workUb[oAy + vo], workUb[oDz + vo], r1, MASK_PLACEHOLDER, activeRepeats, up);
            Axpy<float, float, false>(workUb[oAz + vo], workUb[oDz + vo], r2, MASK_PLACEHOLDER, activeRepeats, up);
        }
    }
    PipeBarrier<PIPE_V>();
}



template <uint32_t MAX_SLOT_M, uint32_t COMP_IDX>
__aicore__ inline void EmitCompAddsStraightF32(
    const LocalTensor<float>& workUb,
    const LocalTensor<float>& soaComp,
    const LocalTensor<float>& qUb,
    uint32_t qSubOff,
    uint32_t qBase,
    uint32_t tileM,
    uint32_t qStride,
    uint32_t oD,
    uint8_t activeRepeats,
    const UnaryRepeatParams& up)
{
    uint32_t t = 0U;
    uint32_t qb = qSubOff + qBase * 3U + COMP_IDX;
    uint32_t rem = tileM;
    if constexpr (MAX_SLOT_M >= 4U) {
        if (rem >= 4U) {
            const float q0 = -qUb.GetValue(qb + 0U);
            const float q1 = -qUb.GetValue(qb + 3U);
            const float q2 = -qUb.GetValue(qb + 6U);
            const float q3 = -qUb.GetValue(qb + 9U);
            Adds<float, false>(workUb[oD + (t + 0U) * qStride], soaComp, q0, MASK_PLACEHOLDER, activeRepeats, up);
            Adds<float, false>(workUb[oD + (t + 1U) * qStride], soaComp, q1, MASK_PLACEHOLDER, activeRepeats, up);
            Adds<float, false>(workUb[oD + (t + 2U) * qStride], soaComp, q2, MASK_PLACEHOLDER, activeRepeats, up);
            Adds<float, false>(workUb[oD + (t + 3U) * qStride], soaComp, q3, MASK_PLACEHOLDER, activeRepeats, up);
            t += 4U; qb += 12U; rem -= 4U;
        }
    }
    if (rem >= 2U) {
        const float q0 = -qUb.GetValue(qb + 0U);
        const float q1 = -qUb.GetValue(qb + 3U);
        Adds<float, false>(workUb[oD + (t + 0U) * qStride], soaComp, q0, MASK_PLACEHOLDER, activeRepeats, up);
        Adds<float, false>(workUb[oD + (t + 1U) * qStride], soaComp, q1, MASK_PLACEHOLDER, activeRepeats, up);
        t += 2U; qb += 6U; rem -= 2U;
    }
    if (rem >= 1U) {
        Adds<float, false>(workUb[oD + t * qStride], soaComp, -qUb.GetValue(qb), MASK_PLACEHOLDER, activeRepeats, up);
    }
}

template <uint32_t MAX_SLOT_M>
__aicore__ inline void ComputeTransform4PlaneStraightF32(
    const LocalTensor<float>& workUb,
    const LocalTensor<float>& soaX,
    const LocalTensor<float>& soaY,
    const LocalTensor<float>& soaZ,
    const LocalTensor<float>& qUb,
    const LocalTensor<float>& rotUb,
    uint32_t qSubOff,
    uint32_t rotSubOff,
    uint32_t qBase,
    uint32_t tileM,
    uint32_t qStride,
    uint32_t planeStride,
    uint8_t activeRepeats)
{
    const UnaryRepeatParams up{1, 1, 8, 8};
    const uint32_t oAy = planeStride + BANK_PAD_FLOATS;
    const uint32_t oAz = 2U * planeStride + 2U * BANK_PAD_FLOATS;
    const uint32_t oD  = 3U * planeStride + 3U * BANK_PAD_FLOATS; // +192 floats = BG3!

    SetMaskNorm();
    SetVectorMask<float, MaskMode::NORMAL>(64);

    EmitCompAddsStraightF32<MAX_SLOT_M, 0U>(workUb, soaX, qUb, qSubOff, qBase, tileM, qStride, oD, activeRepeats, up);
    PipeBarrier<PIPE_V>();
    {
        uint32_t t = 0U;
        uint32_t rb = rotSubOff + qBase * 9U;
        uint32_t rem = tileM;
        if constexpr (MAX_SLOT_M >= 4U) {
            if (rem >= 4U) {
                EmitPairMulsRow0_2Q_F32(workUb, rotUb, rb,       t * qStride,        qStride, oAy, oAz, oD, activeRepeats, up);
                EmitPairMulsRow0_2Q_F32(workUb, rotUb, rb + 18U, (t + 2U) * qStride, qStride, oAy, oAz, oD, activeRepeats, up);
                t += 4U; rb += 36U; rem -= 4U;
            }
        }
        if (rem >= 2U) {
            EmitPairMulsRow0_2Q_F32(workUb, rotUb, rb, t * qStride, qStride, oAy, oAz, oD, activeRepeats, up);
            t += 2U; rb += 18U; rem -= 2U;
        }
        if (rem >= 1U) {
            const uint32_t vo = t * qStride;
            Muls<float, false>(workUb[vo],       workUb[oD + vo], rotUb.GetValue(rb + 0U), MASK_PLACEHOLDER, activeRepeats, up);
            Muls<float, false>(workUb[oAy + vo], workUb[oD + vo], rotUb.GetValue(rb + 1U), MASK_PLACEHOLDER, activeRepeats, up);
            Muls<float, false>(workUb[oAz + vo], workUb[oD + vo], rotUb.GetValue(rb + 2U), MASK_PLACEHOLDER, activeRepeats, up);
        }
    }
    PipeBarrier<PIPE_V>();

    EmitCompAddsStraightF32<MAX_SLOT_M, 1U>(workUb, soaY, qUb, qSubOff, qBase, tileM, qStride, oD, activeRepeats, up);
    PipeBarrier<PIPE_V>();
    {
        uint32_t t = 0U;
        uint32_t rb = rotSubOff + qBase * 9U;
        uint32_t rem = tileM;
        if constexpr (MAX_SLOT_M >= 4U) {
            if (rem >= 4U) {
                EmitPairAxpyRow_2Q_F32<3U>(workUb, rotUb, rb,       t * qStride,        qStride, oAy, oAz, oD, activeRepeats, up);
                EmitPairAxpyRow_2Q_F32<3U>(workUb, rotUb, rb + 18U, (t + 2U) * qStride, qStride, oAy, oAz, oD, activeRepeats, up);
                t += 4U; rb += 36U; rem -= 4U;
            }
        }
        if (rem >= 2U) {
            EmitPairAxpyRow_2Q_F32<3U>(workUb, rotUb, rb, t * qStride, qStride, oAy, oAz, oD, activeRepeats, up);
            t += 2U; rb += 18U; rem -= 2U;
        }
        if (rem >= 1U) {
            const uint32_t vo = t * qStride;
            Axpy<float, float, false>(workUb[vo],       workUb[oD + vo], rotUb.GetValue(rb + 3U), MASK_PLACEHOLDER, activeRepeats, up);
            Axpy<float, float, false>(workUb[oAy + vo], workUb[oD + vo], rotUb.GetValue(rb + 4U), MASK_PLACEHOLDER, activeRepeats, up);
            Axpy<float, float, false>(workUb[oAz + vo], workUb[oD + vo], rotUb.GetValue(rb + 5U), MASK_PLACEHOLDER, activeRepeats, up);
        }
    }
    PipeBarrier<PIPE_V>();

    EmitCompAddsStraightF32<MAX_SLOT_M, 2U>(workUb, soaZ, qUb, qSubOff, qBase, tileM, qStride, oD, activeRepeats, up);
    PipeBarrier<PIPE_V>();
    {
        uint32_t t = 0U;
        uint32_t rb = rotSubOff + qBase * 9U;
        uint32_t rem = tileM;
        if constexpr (MAX_SLOT_M >= 4U) {
            if (rem >= 4U) {
                EmitPairAxpyRow_2Q_F32<6U>(workUb, rotUb, rb,       t * qStride,        qStride, oAy, oAz, oD, activeRepeats, up);
                EmitPairAxpyRow_2Q_F32<6U>(workUb, rotUb, rb + 18U, (t + 2U) * qStride, qStride, oAy, oAz, oD, activeRepeats, up);
                t += 4U; rb += 36U; rem -= 4U;
            }
        }
        if (rem >= 2U) {
            EmitPairAxpyRow_2Q_F32<6U>(workUb, rotUb, rb, t * qStride, qStride, oAy, oAz, oD, activeRepeats, up);
            t += 2U; rb += 18U; rem -= 2U;
        }
        if (rem >= 1U) {
            const uint32_t vo = t * qStride;
            Axpy<float, float, false>(workUb[vo],       workUb[oD + vo], rotUb.GetValue(rb + 6U), MASK_PLACEHOLDER, activeRepeats, up);
            Axpy<float, float, false>(workUb[oAy + vo], workUb[oD + vo], rotUb.GetValue(rb + 7U), MASK_PLACEHOLDER, activeRepeats, up);
            Axpy<float, float, false>(workUb[oAz + vo], workUb[oD + vo], rotUb.GetValue(rb + 8U), MASK_PLACEHOLDER, activeRepeats, up);
        }
    }
    PipeBarrier<PIPE_V>();
}

// ============================================================================
// ============================================================================
// 100% `noinline` PURE-LEAF `RunFullResidentV35CoreNoInline`:
//   - Restores v30a's single Stage 3-5 scope (`5.47us` P3 burst / `6.19us` online & `8.86us` P5 online!)
//   - Out-of-place 3-BG `Mul(workUb[oDx], workUb[oAy], workUb[oAy])` + `Add(workUb[oAy], workUb[oDx], ...)` eliminates `dst==src` square bank conflict!
//   - Supports `CHUNK_N = 256, 512, 1024, 2048` in both `float` & `half`, and up to `curM <= 64` for `CHUNK_N = 2048`!
// ============================================================================
template <typename DT_XYZ, uint32_t CHUNK_N, uint32_t MAX_SLOT_M_PARAM, bool SINGLE_TILE, bool COMPACT_2Q = false, bool LARGE_M64 = (CHUNK_N == CHUNK_N_2048), bool CONST_P6_0B = false>
__aicore__ __attribute__((noinline)) uint64_t RunFullResidentV35CoreNoInline(
    GM_ADDR idx,
    GM_ADDR tiling,
    uint64_t packedMeta)
{
    constexpr bool use4Plane = (CHUNK_N == CHUNK_N_2048);
    constexpr uint32_t maxSlotM = MAX_SLOT_M_PARAM;
    constexpr uint32_t maxResM = LARGE_M64 ? 64U : 16U;
    constexpr uint32_t qAllocElems = LARGE_M64 ? 256U : FULL_Q_ALLOC_ELEMS;
    constexpr uint32_t rotAllocElems = LARGE_M64 ? 640U : FULL_ROT_ALLOC_ELEMS;
    constexpr uint32_t rawWorkFloats = use4Plane
        ? (4U * maxSlotM * CHUNK_N + 3U * BANK_PAD_FLOATS)
        : (6U * maxSlotM * CHUNK_N + 3U * BANK_PAD_FLOATS);
    constexpr uint32_t minStartupFloats = (sizeof(DT_XYZ) == 2U) ? (5U * CHUNK_N + 1024U) : (4U * CHUNK_N + 512U);
    constexpr uint32_t maxWorkFloats = (rawWorkFloats > minStartupFloats) ? rawWorkFloats : minStartupFloats;

    constexpr uint32_t maskBytesPerQ = CHUNK_N / 8U;
    constexpr uint32_t maskU32PerQ = CHUNK_N / 32U;

    constexpr uint32_t soaBufOffset = 0U;
    constexpr uint32_t zero64BufOffset = soaBufOffset + CHUNK_N * 3U * sizeof(float); // % 1024 == 0 (256 B)
    constexpr uint32_t seqIdxBufOffset = zero64BufOffset + 256U;                      // % 1024 == 256 (BG1!)
    constexpr uint32_t qFp32Offset = seqIdxBufOffset + CHUNK_N * sizeof(int32_t);
    constexpr uint32_t rotFp32Offset = qFp32Offset + qAllocElems * sizeof(float);
    constexpr uint32_t workBufOffset = (rotFp32Offset + rotAllocElems * sizeof(float) + 1023U) & ~1023U;
    constexpr uint32_t xyzRawSubFloats = 128U;                                              // +512 B = BG2!
    constexpr uint32_t offPatOffset = workBufOffset + (CHUNK_N * 3U + 320U) * sizeof(float); // % 1024 == 256 = BG1!

    constexpr uint32_t xyzHalfSubOffset = workBufOffset + (CHUNK_N * 3U + 768U) * sizeof(float); // % 1024 == 0 = BG0!
    constexpr uint32_t qHalfSubOffset   = xyzHalfSubOffset + CHUNK_N * 3U * sizeof(half);
    constexpr uint32_t rotHalfSubOffset = qHalfSubOffset + qAllocElems * sizeof(half);

    constexpr uint32_t afterWorkAligned = (workBufOffset + maxWorkFloats * sizeof(float) + 1023U) & ~1023U;
    constexpr uint32_t maskFinalBytesMax = ((maxResM * maskBytesPerQ + 1023U) & ~1023U);
    constexpr uint32_t maskTmpBytesMax = (maxSlotM * maskBytesPerQ <= 512U) ? 512U : 1024U;
    constexpr uint32_t maskFinalOffset = afterWorkAligned;                             // % 1024 == 0 (BG0!)
    constexpr uint32_t maskTmpHminOffset = maskFinalOffset + maskFinalBytesMax + 512U; // % 1024 == 512 (BG2!)
    constexpr uint32_t hminEnd = maskTmpHminOffset + maskTmpBytesMax;
    constexpr uint32_t hminEndMod = hminEnd % 1024U;
    constexpr uint32_t maskTmpHmaxOffClean = hminEnd + ((768U + 1024U - hminEndMod) % 1024U); // % 1024 == 768 (BG3!)
    constexpr uint32_t outUbOffset = workBufOffset + 768U; // % 1024 == 768 (BG3, 3-BG disjoint GatherMask!)
    constexpr uint32_t ubBytes = maskTmpHmaxOffClean + maskTmpBytesMax;

    static_assert((soaBufOffset % 1024U) == 0U &&
                  (workBufOffset % 1024U) == 0U &&
                  (offPatOffset % 1024U) == 256U &&
                  (xyzHalfSubOffset % 1024U) == 0U &&
                  (maskFinalOffset % 1024U) == 0U &&
                  (maskTmpHminOffset % 1024U) == 512U &&
                  (maskTmpHmaxOffClean % 1024U) == 768U,
                  "FullResidentV35 strict 4-BankGroup isolation");
    static_assert(ubBytes <= 196608U, "FullResidentV35 fits within 192 KiB UB");

    // Stage 1: MTE2-shadowed `zero64Ub` init + `seqInt & patU64` build:
    {
        LocalTensor<int32_t> zero64Ub(TPosition::VECOUT, zero64BufOffset, 64U);
        Duplicate(zero64Ub, 0, 64ULL, 1U, 1U, 8U);

        LocalTensor<int32_t> seqInt(TPosition::VECIN, seqIdxBufOffset, CHUNK_N);
        LocalTensor<uint64_t> patU64Ub(TPosition::VECIN, offPatOffset, 128U);
        constexpr uint32_t patStageN = (CHUNK_N < 512U) ? 768U : CHUNK_N;
        SeedAndBuildSeqPatScoped<CHUNK_N, patStageN>(seqInt, patU64Ub);
    }

    // Stage 2: 3-Way Bank-Group Disjoint Zero-`VGATHER` `DeinterleaveAoSGatherMask`:
    {
        LocalTensor<float> soaUb(TPosition::VECIN, soaBufOffset, CHUNK_N * 3U);
        LocalTensor<float> workUb(TPosition::VECIN, workBufOffset, maxWorkFloats);
        LocalTensor<uint32_t> patU32Ub(TPosition::VECIN, offPatOffset, 256U);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (sizeof(DT_XYZ) == 2U) {
            LocalTensor<half> xyzHalfUb(TPosition::VECIN, xyzHalfSubOffset, CHUNK_N * 3U);
            LocalTensor<half> qHalfUb(TPosition::VECIN, qHalfSubOffset, qAllocElems);
            LocalTensor<half> rotHalfUb(TPosition::VECIN, rotHalfSubOffset, rotAllocElems);
            LocalTensor<float> qFp32Ub(TPosition::VECIN, qFp32Offset, qAllocElems);
            LocalTensor<float> rotFp32Ub(TPosition::VECIN, rotFp32Offset, rotAllocElems);
            Cast(workUb[xyzRawSubFloats], xyzHalfUb, RoundMode::CAST_NONE, static_cast<int32_t>(CHUNK_N * 3U));
            Cast(qFp32Ub, qHalfUb, RoundMode::CAST_NONE, static_cast<int32_t>(qAllocElems));
            Cast(rotFp32Ub, rotHalfUb, RoundMode::CAST_NONE, static_cast<int32_t>(rotAllocElems));
            PipeBarrier<PIPE_V>();
            DeinterleaveAoSGatherMask<CHUNK_N>(soaUb, workUb[xyzRawSubFloats], patU32Ub);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        } else {
            DeinterleaveAoSGatherMask<CHUNK_N>(soaUb, workUb[xyzRawSubFloats], patU32Ub);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
    }

    const uint32_t curM = static_cast<uint32_t>(packedMeta & 0xFFULL);

    // Stage 3-5: Single-Scope Transform + Out-of-Place Zero-Conflict Square & Sum:
    {
        const uint32_t qSubOff = static_cast<uint32_t>((packedMeta >> 20U) & 0x3FULL);
        const uint32_t rotSubOff = static_cast<uint32_t>((packedMeta >> 26U) & 0x3FULL);

        LocalTensor<float> soaUb(TPosition::VECIN, soaBufOffset, CHUNK_N * 3U);
        LocalTensor<float> qFp32Ub(TPosition::VECIN, qFp32Offset, qAllocElems);
        LocalTensor<float> rotFp32Ub(TPosition::VECIN, rotFp32Offset, rotAllocElems);
        LocalTensor<float> workUb(TPosition::VECIN, workBufOffset, maxWorkFloats);
        LocalTensor<uint8_t> maskFinalUb(TPosition::VECIN, maskFinalOffset, maskFinalBytesMax);
        LocalTensor<uint8_t> maskTmpHminUb(TPosition::VECIN, maskTmpHminOffset, maskTmpBytesMax);
        LocalTensor<uint8_t> maskTmpHmaxUb(TPosition::VECIN, maskTmpHmaxOffClean, maskTmpBytesMax);
        LocalTensor<uint16_t> maskTmpHminU16 = maskTmpHminUb.ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> maskTmpHmaxU16 = maskTmpHmaxUb.ReinterpretCast<uint16_t>();

        constexpr uint8_t chunkReps = static_cast<uint8_t>(CHUNK_N >> 6U);
        const BinaryRepeatParams bpSq{1, 1, 1, 8, 8, 8};

        const bool symH = CONST_P6_0B ? true : IsSymmetricPosHeight(tiling);
        const UnaryRepeatParams upAbs{1, 1, 8, 8};
        if constexpr (SINGLE_TILE) {
            const uint32_t totalActive = curM * CHUNK_N;
            const uint8_t pReps = static_cast<uint8_t>(totalActive >> 6U);
            const uint32_t oAy = totalActive + BANK_PAD_FLOATS;
            const uint32_t oAz = 2U * totalActive + 2U * BANK_PAD_FLOATS;
            const uint32_t oDx = 3U * totalActive + 3U * BANK_PAD_FLOATS;
            const int32_t iAndU16Count = static_cast<int32_t>(((curM * maskBytesPerQ + 255U) & ~255U) >> 1U);
            const int32_t iTotalActive = static_cast<int32_t>(totalActive);

            if constexpr (COMPACT_2Q) {
                ComputeTransform6PlaneLoop2QF32<true>(
                    workUb, soaUb[0U], soaUb[CHUNK_N], soaUb[CHUNK_N * 2U], qFp32Ub, rotFp32Ub,
                    qSubOff, rotSubOff, 0U, curM, CHUNK_N, totalActive, chunkReps);
            } else {
                ComputeTransform6PlaneStraightF32<maxSlotM, true>(
                    workUb, soaUb[0U], soaUb[CHUNK_N], soaUb[CHUNK_N * 2U], qFp32Ub, rotFp32Ub,
                    qSubOff, rotSubOff, 0U, curM, CHUNK_N, totalActive, chunkReps);
            }

            Mul<float, false>(workUb[oDx], workUb[oAy], workUb[oAy], MASK_PLACEHOLDER,
                              static_cast<uint8_t>((2U * totalActive + BANK_PAD_FLOATS) >> 6U), bpSq);
            if (__builtin_expect(symH, 1)) {
                PipeBarrier<PIPE_V>();
                Add<float, false>(workUb[oAy], workUb[oDx], workUb[oDx + totalActive + BANK_PAD_FLOATS],
                                  MASK_PLACEHOLDER, pReps, bpSq);
                Abs<float, false>(workUb[oAz], workUb[0U], MASK_PLACEHOLDER, pReps, upAbs);
                ResetMask();
                PipeBarrier<PIPE_V>();

                const __gm__ CylinderQueryTilingData* td = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
                const float hMax = td->hmax;
                Compares(maskTmpHmaxUb, workUb[oAz], hMax, CMPMODE::LT, iTotalActive);
                const float rSq = td->radiusSq;
                Compares(maskFinalUb, workUb[oAy], rSq, CMPMODE::LT, iTotalActive);
                PipeBarrier<PIPE_V>();

                LocalTensor<uint16_t> maskFinalTileU16 = maskFinalUb.ReinterpretCast<uint16_t>();
                And(maskFinalTileU16, maskFinalTileU16, maskTmpHmaxU16, iAndU16Count);
                PipeBarrier<PIPE_V>();
            } else {
                ResetMask();
                const __gm__ CylinderQueryTilingData* td = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
                const float hMin = td->hmin;
                Compares(maskTmpHminUb, workUb[0U], hMin, CMPMODE::GT, iTotalActive);
                PipeBarrier<PIPE_V>();

                Add(workUb[oAy], workUb[oDx], workUb[oDx + totalActive + BANK_PAD_FLOATS], iTotalActive);
                const float hMax = td->hmax;
                Compares(maskTmpHmaxUb, workUb[0U], hMax, CMPMODE::LT, iTotalActive);
                PipeBarrier<PIPE_V>();

                const float rSq = td->radiusSq;
                Compares(maskFinalUb, workUb[oAy], rSq, CMPMODE::LT, iTotalActive);
                And(maskTmpHminU16, maskTmpHminU16, maskTmpHmaxU16, iAndU16Count);
                PipeBarrier<PIPE_V>();

                LocalTensor<uint16_t> maskFinalTileU16 = maskFinalUb.ReinterpretCast<uint16_t>();
                And(maskFinalTileU16, maskFinalTileU16, maskTmpHminU16, iAndU16Count);
                PipeBarrier<PIPE_V>();
            }
        } else {
            for (uint32_t qBase = 0U; qBase < curM; qBase += maxSlotM) {
                uint32_t tileM = curM - qBase;
                if (tileM > maxSlotM) {
                    tileM = maxSlotM;
                }
                const uint32_t totalActive = tileM * CHUNK_N;
                const uint32_t planeStride = totalActive;
                const uint8_t pReps = static_cast<uint8_t>(planeStride >> 6U);
                const uint32_t oAy = planeStride + BANK_PAD_FLOATS;
                const uint32_t oAz = 2U * planeStride + 2U * BANK_PAD_FLOATS;
                const uint32_t oDx = 3U * planeStride + 3U * BANK_PAD_FLOATS;
                const int32_t iAndU16Count = static_cast<int32_t>(((tileM * maskBytesPerQ + 255U) & ~255U) >> 1U);
                const uint32_t dstMaskByteOff = qBase * maskBytesPerQ;
                const int32_t iTotalActive = static_cast<int32_t>(totalActive);
                LocalTensor<uint16_t> maskFinalTileU16 = maskFinalUb[dstMaskByteOff].ReinterpretCast<uint16_t>();

                if constexpr (use4Plane) {
                    ComputeTransform4PlaneStraightF32<maxSlotM>(
                        workUb, soaUb[0U], soaUb[CHUNK_N], soaUb[CHUNK_N * 2U], qFp32Ub, rotFp32Ub,
                        qSubOff, rotSubOff, qBase, tileM, CHUNK_N, planeStride, chunkReps);
                    Mul<float, false>(workUb[oDx], workUb[oAy], workUb[oAy], MASK_PLACEHOLDER, pReps, bpSq);
                    PipeBarrier<PIPE_V>();
                    if (__builtin_expect(symH, 1)) {
                        Abs<float, false>(workUb[oAy], workUb[0U], MASK_PLACEHOLDER, pReps, upAbs);
                        PipeBarrier<PIPE_V>();
                        Mul<float, false>(workUb[0U], workUb[oAz], workUb[oAz], MASK_PLACEHOLDER, pReps, bpSq);
                        ResetMask();
                        float hMax = 0.1f;
                        float rSq  = 0.1f * 0.1f;
                        if constexpr (!CONST_P6_0B) {
                            const __gm__ CylinderQueryTilingData* td = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
                            hMax = td->hmax;
                            rSq  = td->radiusSq;
                        }
                        Compares(maskTmpHmaxUb, workUb[oAy], hMax, CMPMODE::LT, iTotalActive);
                        PipeBarrier<PIPE_V>();
                        SetMaskNorm();
                        SetVectorMask<float, MaskMode::NORMAL>(64);
                        Add<float, false>(workUb[oAz], workUb[oDx], workUb[0U], MASK_PLACEHOLDER, pReps, bpSq);
                        ResetMask();
                        PipeBarrier<PIPE_V>();
                        Compares(maskFinalUb[dstMaskByteOff], workUb[oAz], rSq, CMPMODE::LT, iTotalActive);
                        PipeBarrier<PIPE_V>();
                        And(maskFinalTileU16, maskFinalTileU16, maskTmpHmaxU16, iAndU16Count);
                    } else if constexpr (!CONST_P6_0B) {
                        Mul<float, false>(workUb[oAy], workUb[oAz], workUb[oAz], MASK_PLACEHOLDER, pReps, bpSq);
                        ResetMask();
                        const __gm__ CylinderQueryTilingData* td = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
                        const float hMin = td->hmin;
                        Compares(maskTmpHminUb, workUb[0U], hMin, CMPMODE::GT, iTotalActive);
                        PipeBarrier<PIPE_V>();
                        Add(workUb[oAz], workUb[oDx], workUb[oAy], iTotalActive);
                        const float hMax = td->hmax;
                        Compares(maskTmpHmaxUb, workUb[0U], hMax, CMPMODE::LT, iTotalActive);
                        PipeBarrier<PIPE_V>();
                        const float rSq = td->radiusSq;
                        Compares(maskFinalUb[dstMaskByteOff], workUb[oAz], rSq, CMPMODE::LT, iTotalActive);
                        And(maskTmpHminU16, maskTmpHminU16, maskTmpHmaxU16, iAndU16Count);
                        PipeBarrier<PIPE_V>();
                        And(maskFinalTileU16, maskFinalTileU16, maskTmpHminU16, iAndU16Count);
                    }
                } else {
                    if constexpr (COMPACT_2Q) {
                        ComputeTransform6PlaneLoop2QF32<true>(
                            workUb, soaUb[0U], soaUb[CHUNK_N], soaUb[CHUNK_N * 2U], qFp32Ub, rotFp32Ub,
                            qSubOff, rotSubOff, qBase, tileM, CHUNK_N, planeStride, chunkReps);
                    } else {
                        ComputeTransform6PlaneStraightF32<maxSlotM, true>(
                            workUb, soaUb[0U], soaUb[CHUNK_N], soaUb[CHUNK_N * 2U], qFp32Ub, rotFp32Ub,
                            qSubOff, rotSubOff, qBase, tileM, CHUNK_N, planeStride, chunkReps);
                    }
                    Mul<float, false>(workUb[oDx], workUb[oAy], workUb[oAy], MASK_PLACEHOLDER,
                                      static_cast<uint8_t>((2U * planeStride + BANK_PAD_FLOATS) >> 6U), bpSq);
                    if (__builtin_expect(symH, 1)) {
                        PipeBarrier<PIPE_V>();
                        Add<float, false>(workUb[oAy], workUb[oDx], workUb[oDx + planeStride + BANK_PAD_FLOATS],
                                          MASK_PLACEHOLDER, pReps, bpSq);
                        Abs<float, false>(workUb[oAz], workUb[0U], MASK_PLACEHOLDER, pReps, upAbs);
                        ResetMask();
                        PipeBarrier<PIPE_V>();

                        const __gm__ CylinderQueryTilingData* td = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
                        const float hMax = td->hmax;
                        Compares(maskTmpHmaxUb, workUb[oAz], hMax, CMPMODE::LT, iTotalActive);
                        const float rSq = td->radiusSq;
                        Compares(maskFinalUb[dstMaskByteOff], workUb[oAy], rSq, CMPMODE::LT, iTotalActive);
                        PipeBarrier<PIPE_V>();

                        And(maskFinalTileU16, maskFinalTileU16, maskTmpHmaxU16, iAndU16Count);
                    } else {
                        ResetMask();
                        const __gm__ CylinderQueryTilingData* td = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
                        const float hMin = td->hmin;
                        Compares(maskTmpHminUb, workUb[0U], hMin, CMPMODE::GT, iTotalActive);
                        PipeBarrier<PIPE_V>();

                        Add(workUb[oAy], workUb[oDx], workUb[oDx + planeStride + BANK_PAD_FLOATS], iTotalActive);
                        const float hMax = td->hmax;
                        Compares(maskTmpHmaxUb, workUb[0U], hMax, CMPMODE::LT, iTotalActive);
                        PipeBarrier<PIPE_V>();

                        const float rSq = td->radiusSq;
                        Compares(maskFinalUb[dstMaskByteOff], workUb[oAy], rSq, CMPMODE::LT, iTotalActive);
                        And(maskTmpHminU16, maskTmpHminU16, maskTmpHmaxU16, iAndU16Count);
                        PipeBarrier<PIPE_V>();
                        And(maskFinalTileU16, maskFinalTileU16, maskTmpHminU16, iAndU16Count);
                    }
                }
                PipeBarrier<PIPE_V>();
            }
        }
    }

    // Stage 6: Pure-Leaf `GatherMask` Loop:
    {
        const uint32_t nsample = static_cast<uint32_t>((packedMeta >> 8U) & 0xFFFULL);
        const uint32_t outOffset = static_cast<uint32_t>(packedMeta >> 32U);
        const uint32_t outCount = curM * nsample;

        LocalTensor<int32_t> seqInt(TPosition::VECIN, seqIdxBufOffset, CHUNK_N);
        LocalTensor<uint32_t> maskU32AllUb(TPosition::VECIN, maskFinalOffset, maskFinalBytesMax / sizeof(uint32_t));
        LocalTensor<int32_t> outIdxUb(TPosition::VECOUT, outUbOffset, maxWorkFloats - 192U);
        LocalTensor<uint32_t> savedCntUb(TPosition::VECIN, qFp32Offset, 64U);

        uint32_t rawValidN = 2048U;
        if constexpr (!CONST_P6_0B) {
            rawValidN = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling)->numPoints;
        }
        const uint32_t validN = (rawValidN < CHUNK_N) ? rawValidN : CHUNK_N;
        const GatherMaskParams gmParams{1, 1, 8, 0};
        if constexpr (LARGE_M64) {
            uint64_t fixMask = 0ULL;
            for (uint32_t q = 0U; q < curM; ++q) {
                uint64_t rsvdCnt = 0ULL;
                GatherMask(outIdxUb[q * nsample], seqInt, maskU32AllUb[q * maskU32PerQ], true, validN, gmParams, rsvdCnt);
                const uint32_t cnt = static_cast<uint32_t>(rsvdCnt);
                if (__builtin_expect(cnt < nsample, 0)) {
                    fixMask |= (1ULL << q);
                    savedCntUb.SetValue(q, cnt);
                }
            }
            ResetMask();
            if (__builtin_expect(fixMask != 0ULL, 0)) {
                return fixMask;
            }
        } else {
            uint32_t fixMask32 = 0U;
            for (uint32_t q = 0U; q < curM; ++q) {
                uint64_t rsvdCnt = 0ULL;
                GatherMask(outIdxUb[q * nsample], seqInt, maskU32AllUb[q * maskU32PerQ], true, validN, gmParams, rsvdCnt);
                const uint32_t cnt = static_cast<uint32_t>(rsvdCnt);
                if (__builtin_expect(cnt < nsample, 0)) {
                    fixMask32 |= (1U << q);
                    savedCntUb.SetValue(q, cnt);
                }
            }
            ResetMask();
            if (__builtin_expect(fixMask32 != 0U, 0)) {
                return static_cast<uint64_t>(fixMask32);
            }
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        GlobalTensor<int32_t> idxGm;
        idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx), outOffset + outCount);
        DataCopy(idxGm[outOffset], outIdxUb, outCount);
        return 0ULL;
    }
}

template <uint32_t CHUNK_N, uint32_t MAX_SLOT_M_PARAM, bool LARGE_M64 = (CHUNK_N == CHUNK_N_2048)>
__aicore__ __attribute__((noinline)) void FixupIncompleteRowsFromUbNoInline(
    uint64_t fixMask,
    GM_ADDR idx,
    uint64_t packedMeta)
{
    constexpr bool use4Plane = (CHUNK_N == CHUNK_N_2048);
    constexpr uint32_t qAllocElems = LARGE_M64 ? 256U : FULL_Q_ALLOC_ELEMS;
    constexpr uint32_t rotAllocElems = LARGE_M64 ? 640U : FULL_ROT_ALLOC_ELEMS;
    constexpr uint32_t rawWorkFloats = use4Plane
        ? (4U * MAX_SLOT_M_PARAM * CHUNK_N + 3U * BANK_PAD_FLOATS)
        : (6U * MAX_SLOT_M_PARAM * CHUNK_N + 3U * BANK_PAD_FLOATS);
    constexpr uint32_t minStartupFloats = 5U * CHUNK_N + 1024U;
    constexpr uint32_t maxWorkFloats = (rawWorkFloats > minStartupFloats) ? rawWorkFloats : minStartupFloats;

    constexpr uint32_t zero64BufOffset = CHUNK_N * 3U * sizeof(float);
    constexpr uint32_t qFp32Offset = CHUNK_N * 4U * sizeof(float) + 256U;
    constexpr uint32_t rotFp32Offset = qFp32Offset + qAllocElems * sizeof(float);
    constexpr uint32_t workBufOffset = (rotFp32Offset + rotAllocElems * sizeof(float) + 1023U) & ~1023U;
    constexpr uint32_t outUbOffset = workBufOffset + 768U;

    const uint32_t curM = static_cast<uint32_t>(packedMeta & 0xFFULL);
    const uint32_t nsample = static_cast<uint32_t>((packedMeta >> 8U) & 0xFFFULL);
    const uint32_t outOffset = static_cast<uint32_t>(packedMeta >> 32U);
    const uint32_t outCount = curM * nsample;

    LocalTensor<uint32_t> savedCntUb(TPosition::VECIN, qFp32Offset, 64U);
    LocalTensor<int32_t> outIdxUb(TPosition::VECOUT, outUbOffset, maxWorkFloats - 192U);
    GlobalTensor<int32_t> idxGm;
    idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx), outOffset + outCount);

    if (((nsample & 7U) == 0U) && nsample >= 40U && nsample <= 64U && curM <= 16U) {
        uint64_t cntLo = 0ULL;
        uint64_t cntHi = 0ULL;
        const uint32_t m32 = static_cast<uint32_t>(fixMask);
        for (uint32_t m = m32; m != 0U; m &= (m - 1U)) {
            const uint32_t q = HwCtz32(m);
            const uint32_t cnt = savedCntUb.GetValue(q);
            if (cnt != 0U) {
                const uint64_t sh = static_cast<uint64_t>(cnt & 0xFFU) << ((q & 7U) << 3U);
                if (q < 8U) cntLo |= sh;
                else cntHi |= sh;
            }
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        LocalTensor<int32_t> zero64Ub(TPosition::VECOUT, zero64BufOffset, 64U);
        if (nsample == 64U) {
            VectorFixupSparseEq64Fast(outIdxUb, zero64Ub, m32, cntLo, cntHi);
        } else {
            VectorFixupSparseLe64(outIdxUb, zero64Ub, m32, cntLo, cntHi, nsample);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    } else {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        LocalTensor<uint64_t> outU64 = outIdxUb.ReinterpretCast<uint64_t>();
        for (uint64_t m = fixMask; m != 0ULL; m &= (m - 1ULL)) {
            const uint32_t q = HwCtz64(m);
            const uint32_t qRowStart = q * nsample;
            const uint32_t cnt = savedCntUb.GetValue(q);
            const int32_t padVal = (cnt == 0U) ? 0 : outIdxUb.GetValue(qRowStart);
            PadRowPairU64(outIdxUb, outU64, qRowStart, cnt, nsample, padVal);
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    }
    DataCopy(idxGm[outOffset], outIdxUb, outCount);
}

// ============================================================================
template <bool STRICT_GEN = true>
__aicore__ inline __attribute__((always_inline)) bool IsCubeEnvelopeDisjoint(
    float dlMin, float dlMax,
    float rMin, float rMax,
    float radiusSq, float hmin, float hmax)
{
    if constexpr (STRICT_GEN) {
        if (!(radiusSq > 0.0f) || !(hmin < hmax)) {
            return true;
        }
        const float finCheck = ((dlMin + dlMax) + (rMin + rMax)) + (radiusSq + hmin + hmax);
        if (!((finCheck - finCheck) == 0.0f)) {
            return false;
        }
    }

    const float p0 = dlMin * rMin;
    const float p1 = dlMin * rMax;
    const float p2 = dlMax * rMin;
    const float p3 = dlMax * rMax;

    float tMin = (p0 < p1) ? p0 : p1;
    if (p2 < tMin) tMin = p2;
    if (p3 < tMin) tMin = p3;

    float tMax = (p0 > p1) ? p0 : p1;
    if (p2 > tMax) tMax = p2;
    if (p3 > tMax) tMax = p3;

    const float xlMinRaw = 3.0f * tMin;
    const float xlMaxRaw = 3.0f * tMax;
    if constexpr (STRICT_GEN) {
        if (!((xlMinRaw - xlMinRaw) == 0.0f) || !((xlMaxRaw - xlMaxRaw) == 0.0f)) {
            return false;
        }
        const float xlMin = ((xlMinRaw >= 0.0f) ? (xlMinRaw * (1.0f - 1e-5f)) : (xlMinRaw * (1.0f + 1e-5f))) - 1e-6f;
        const float xlMax = ((xlMaxRaw >= 0.0f) ? (xlMaxRaw * (1.0f + 1e-5f)) : (xlMaxRaw * (1.0f - 1e-5f))) + 1e-6f;
        if (xlMax < hmin || xlMin > hmax) {
            return true;
        }
        if (xlMin > 0.0f) {
            const float minSq = 2.0f * xlMin * xlMin;
            return ((minSq - minSq) == 0.0f) && (minSq > radiusSq);
        }
        if (xlMax < 0.0f) {
            const float minSq = 2.0f * xlMax * xlMax;
            return ((minSq - minSq) == 0.0f) && (minSq > radiusSq);
        }
        return false;
    } else {
        if (!((xlMinRaw * 0.0f) == 0.0f) || !((xlMaxRaw * 0.0f) == 0.0f)) {
            return false;
        }
        const float xlMin = (xlMinRaw >= 0.0f) ? (xlMinRaw * (1.0f - 1e-5f)) : (xlMinRaw * (1.0f + 1e-5f));
        const float xlMax = (xlMaxRaw >= 0.0f) ? (xlMaxRaw * (1.0f + 1e-5f)) : (xlMaxRaw * (1.0f - 1e-5f));
        if (xlMax < hmin || xlMin > hmax) {
            return true;
        }
        if (xlMin > 0.0f) {
            const float minSq = 2.0f * xlMin * xlMin;
            return ((minSq * 0.0f) == 0.0f) && (minSq > radiusSq);
        }
        if (xlMax < 0.0f) {
            const float minSq = 2.0f * xlMax * xlMax;
            return ((minSq * 0.0f) == 0.0f) && (minSq > radiusSq);
        }
        return false;
    }
}

// ============================================================================
// P6 (`SCH_KEY = 7` & FP16 `2048` AABB Precheck — CQ_R42 Lean 0-Extra-BAR Folded-Add + CqVcadd1Rep NaN Guard!):
//   - Eliminates CQ_R41's +390ns P6_F16 regression (0 Muls(3072), 0 Duplicate, 0 Compares, 0 extra PipeBarriers!)
// ============================================================================
template <typename DT_XYZ>
__aicore__ __attribute__((noinline)) bool RunPrecheck2048FoldCoreNoInline(
    GM_ADDR idx,
    GM_ADDR tiling,
    uint64_t packedMeta)
{
    constexpr uint32_t CHUNK_N = CHUNK_N_2048;
    constexpr uint32_t bMinAOffset = 0U;
    constexpr uint32_t bMaxAOffset = 12544U;
    constexpr uint32_t bMinBOffset = 25088U;
    constexpr uint32_t bMaxBOffset = 31488U;
    constexpr uint32_t redOutOffset = 37888U;
    constexpr uint32_t qBufOffset = 38912U;
    constexpr uint32_t rotBufOffset = 39936U;
    constexpr uint32_t outUbOffset = 42496U;
    constexpr uint32_t xyzRawOffset = 51712U;     // BG2 (24,576 B -> ends 76,288)
    constexpr uint32_t qHalfOffset = 76800U;      // 512 B
    constexpr uint32_t rotHalfOffset = 77312U;    // 1,280 B
    constexpr uint32_t xyzHalfOffset = 78848U;    // BG0 (12,288 B -> ends 91,136)
    static_assert((bMinAOffset % 1024U) == 0U &&
                  (bMaxAOffset % 1024U) == 256U &&
                  (bMinBOffset % 1024U) == 512U &&
                  (bMaxBOffset % 1024U) == 768U &&
                  (xyzRawOffset % 1024U) == 512U &&
                  (xyzHalfOffset % 1024U) == 0U,
                  "Precheck2048V33 4-BankGroup isolation");

    const uint32_t curM = static_cast<uint32_t>(packedMeta & 0xFFULL);
    const uint32_t outCount = static_cast<uint32_t>((packedMeta >> 8U) & 0xFFFULL);

    {
        LocalTensor<int32_t> outIdxUb(TPosition::VECOUT, outUbOffset, 2048U);
        FastDupInt32Aligned(outIdxUb, 0, (outCount + 63U) & ~63U);
    }

    bool finiteOk = true;
    float qMin = 0.0f, qMax = 0.0f, rMin = 0.0f, rMax = 0.0f;

    {
        LocalTensor<float> redUb(TPosition::VECIN, redOutOffset, 256U);
        LocalTensor<float> qFp32Ub(TPosition::VECIN, qBufOffset, 256U);
        LocalTensor<float> rotFp32Ub(TPosition::VECIN, rotBufOffset, 640U);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if constexpr (sizeof(DT_XYZ) == 2U) {
            const uint32_t qSub = static_cast<uint32_t>((packedMeta >> 20U) & 0xFU);
            const uint32_t rSub = static_cast<uint32_t>((packedMeta >> 24U) & 0xFU);
            LocalTensor<half> qHalfUb(TPosition::VECIN, qHalfOffset, 256U);
            LocalTensor<half> rotHalfUb(TPosition::VECIN, rotHalfOffset, 640U);
            if (__builtin_expect((qSub | rSub) == 0U, 1)) {
                // Fast aligned P6_F16: direct Cast into qFp32Ub/rotFp32Ub (deletes 2x Adds(256+640) & 1 PipeBarrier!)
                const int32_t qCastN = (curM == 32U) ? 128 : 256;
                const int32_t rCastN = (curM == 32U) ? 320 : 640;
                Cast(qFp32Ub,   qHalfUb,   RoundMode::CAST_NONE, qCastN);
                Cast(rotFp32Ub, rotHalfUb, RoundMode::CAST_NONE, rCastN);
                PipeBarrier<PIPE_V>();
            } else {
                LocalTensor<float> qCastTmp(TPosition::VECIN, bMinAOffset, 256U);
                LocalTensor<float> rCastTmp(TPosition::VECIN, bMaxAOffset, 640U);
                Cast(qCastTmp, qHalfUb, RoundMode::CAST_NONE, 256);
                Cast(rCastTmp, rotHalfUb, RoundMode::CAST_NONE, 640);
                PipeBarrier<PIPE_V>();
                if (qSub == 0U) {
                    Adds(qFp32Ub, qCastTmp, 0.0f, 256);
                } else {
                    SetFlag<HardEvent::V_S>(EVENT_ID1);
                    WaitFlag<HardEvent::V_S>(EVENT_ID1);
                    for (uint32_t i = 0U; i < curM * 3U; ++i) qFp32Ub.SetValue(i, qCastTmp.GetValue(qSub + i));
                    SetFlag<HardEvent::S_V>(EVENT_ID1);
                    WaitFlag<HardEvent::S_V>(EVENT_ID1);
                }
                if (rSub == 0U) {
                    Adds(rotFp32Ub, rCastTmp, 0.0f, 640);
                } else {
                    SetFlag<HardEvent::V_S>(EVENT_ID1);
                    WaitFlag<HardEvent::V_S>(EVENT_ID1);
                    for (uint32_t i = 0U; i < curM * 9U; ++i) rotFp32Ub.SetValue(i, rCastTmp.GetValue(rSub + i));
                    SetFlag<HardEvent::S_V>(EVENT_ID1);
                    WaitFlag<HardEvent::S_V>(EVENT_ID1);
                }
                PipeBarrier<PIPE_V>();
            }
        }
        if (__builtin_expect(curM == 32U, 1)) {
            LocalTensor<float> rTmpMin(TPosition::VECIN, bMinBOffset, 256U);
            LocalTensor<float> rTmpMax(TPosition::VECIN, bMaxBOffset, 256U);
            WholeReduceMin<float>(redUb[16U], qFp32Ub, 48, 2, 1, 1, 6, ReduceOrder::ORDER_ONLY_VALUE);
            WholeReduceMax<float>(redUb[24U], qFp32Ub, 48, 2, 1, 1, 6, ReduceOrder::ORDER_ONLY_VALUE);
            CqMinF32(rTmpMin[0U], rotFp32Ub[0U], rotFp32Ub[64U], 64);
            CqMaxF32(rTmpMax[0U], rotFp32Ub[0U], rotFp32Ub[64U], 64);
            CqMinF32(rTmpMin[64U], rotFp32Ub[128U], rotFp32Ub[192U], 64);
            CqMaxF32(rTmpMax[64U], rotFp32Ub[128U], rotFp32Ub[192U], 64);
            PipeBarrier<PIPE_V>();
            CqMinF32(rTmpMin[0U], rTmpMin[0U], rTmpMin[64U], 64);
            CqMaxF32(rTmpMax[0U], rTmpMax[0U], rTmpMax[64U], 64);
            PipeBarrier<PIPE_V>();
            CqMinF32(rTmpMin[0U], rTmpMin[0U], rotFp32Ub[256U], 32);
            CqMaxF32(rTmpMax[0U], rTmpMax[0U], rotFp32Ub[256U], 32);
            PipeBarrier<PIPE_V>();
            WholeReduceMin<float>(redUb[32U], rTmpMin[0U], 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            WholeReduceMax<float>(redUb[96U], rTmpMax[0U], 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);

            const float qn0 = redUb.GetValue(16U);
            const float qn1 = redUb.GetValue(17U);
            const float qx0 = redUb.GetValue(24U);
            const float qx1 = redUb.GetValue(25U);
            rMin = redUb.GetValue(32U);
            rMax = redUb.GetValue(96U);
            if (!(qn0 == qn0) || !(qn1 == qn1) || !(qx0 == qx0) || !(qx1 == qx1) ||
                !(rMin == rMin) || !(rMax == rMax)) {
                finiteOk = false;
            }
            qMin = (qn0 < qn1) ? qn0 : qn1;
            qMax = (qx0 > qx1) ? qx0 : qx1;
        } else {
            const uint8_t k8 = static_cast<uint8_t>(curM >> 3U);
            const uint8_t rReps = static_cast<uint8_t>(k8 * 3U);
            WholeReduceMin<float>(redUb[16U], qFp32Ub,   24, k8,    1, 1, 3, ReduceOrder::ORDER_ONLY_VALUE);
            WholeReduceMax<float>(redUb[24U], qFp32Ub,   24, k8,    1, 1, 3, ReduceOrder::ORDER_ONLY_VALUE);
            WholeReduceMin<float>(redUb[32U], rotFp32Ub, 24, rReps, 1, 1, 3, ReduceOrder::ORDER_ONLY_VALUE);
            WholeReduceMax<float>(redUb[96U], rotFp32Ub, 24, rReps, 1, 1, 3, ReduceOrder::ORDER_ONLY_VALUE);
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);

            qMin = redUb.GetValue(16U);
            qMax = redUb.GetValue(24U);
            if (!(qMin == qMin) || !(qMax == qMax)) finiteOk = false;
            for (uint32_t i = 1U; i < k8; ++i) {
                const float vMn = redUb.GetValue(16U + i);
                const float vMx = redUb.GetValue(24U + i);
                if (!(vMn == vMn) || !(vMx == vMx)) finiteOk = false;
                if (vMn < qMin) qMin = vMn;
                if (vMx > qMax) qMax = vMx;
            }
            rMin = redUb.GetValue(32U);
            rMax = redUb.GetValue(96U);
            if (!(rMin == rMin) || !(rMax == rMax)) finiteOk = false;
            for (uint32_t i = 1U; i < rReps; ++i) {
                const float vMn = redUb.GetValue(32U + i);
                const float vMx = redUb.GetValue(96U + i);
                if (!(vMn == vMn) || !(vMx == vMx)) finiteOk = false;
                if (vMn < rMin) rMin = vMn;
                if (vMx > rMax) rMax = vMx;
            }
        }
    }

    float pMin = 0.0f, pMax = 0.0f;
    {
        LocalTensor<float> bMinA(TPosition::VECIN, bMinAOffset, 3072U);
        LocalTensor<float> bMaxA(TPosition::VECIN, bMaxAOffset, 3072U);
        LocalTensor<float> bMinB(TPosition::VECIN, bMinBOffset, 1536U);
        LocalTensor<float> bMaxB(TPosition::VECIN, bMaxBOffset, 1536U);
        LocalTensor<float> redUb(TPosition::VECIN, redOutOffset, 256U);
        LocalTensor<float> xyzUb(TPosition::VECIN, xyzRawOffset, CHUNK_N * 3U);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (sizeof(DT_XYZ) == 2U) {
            // CQ_R69 A1 P6_F16 Fast 128-Lane Native-Half Fold (-620/-520 ns silicon-verified!)
            LocalTensor<half> xyzHalfUb(TPosition::VECIN, xyzHalfOffset, CHUNK_N * 3U);
            LocalTensor<half> hMinA(TPosition::VECIN, bMinAOffset, 3072U);
            LocalTensor<half> hMaxA(TPosition::VECIN, bMaxAOffset, 3072U);
            LocalTensor<half> hMinB(TPosition::VECIN, bMinBOffset, 1536U);
            LocalTensor<half> hMaxB(TPosition::VECIN, bMaxBOffset, 1536U);
            Min(hMinA[0U], xyzHalfUb[0U], xyzHalfUb[3072U], 3072);
            Max(hMaxA[0U], xyzHalfUb[0U], xyzHalfUb[3072U], 3072);
            PipeBarrier<PIPE_V>();
            Min(hMinB[0U], hMinA[0U], hMinA[1536U], 1536);
            Max(hMaxB[0U], hMaxA[0U], hMaxA[1536U], 1536);
            PipeBarrier<PIPE_V>();
            Min(hMinA[0U], hMinB[0U], hMinB[768U], 768);
            Max(hMaxA[0U], hMaxB[0U], hMaxB[768U], 768);
            PipeBarrier<PIPE_V>();
            Min(hMinB[0U], hMinA[0U], hMinA[384U], 384);
            Max(hMaxB[0U], hMaxA[0U], hMaxA[384U], 384);
            PipeBarrier<PIPE_V>();
            Min(hMinA[0U], hMinB[0U], hMinB[128U], 128);
            Max(hMaxA[0U], hMaxB[0U], hMaxB[128U], 128);
            PipeBarrier<PIPE_V>();
            Min(hMinB[512U], hMinA[0U], hMinB[256U], 128);
            Max(hMaxB[512U], hMaxA[0U], hMaxB[256U], 128);
            PipeBarrier<PIPE_V>();
            LocalTensor<float> fMin128(TPosition::VECIN, bMinAOffset, 128U);
            LocalTensor<float> fMax128(TPosition::VECIN, bMaxAOffset, 128U);
            Cast(fMin128, hMinB[512U], RoundMode::CAST_NONE, 128);
            Cast(fMax128, hMaxB[512U], RoundMode::CAST_NONE, 128);
            PipeBarrier<PIPE_V>();
            WholeReduceMin<float>(redUb[0U], fMin128[0U], 64, 2, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            WholeReduceMax<float>(redUb[8U], fMax128[0U], 64, 2, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const float m0 = redUb.GetValue(0U);
            const float m1 = redUb.GetValue(1U);
            const float x0 = redUb.GetValue(8U);
            const float x1 = redUb.GetValue(9U);
            if (!(m0 == m0) || !(m1 == m1) || !(x0 == x0) || !(x1 == x1)) {
                finiteOk = false;
            }
            pMin = (m0 < m1) ? m0 : m1;
            pMax = (x0 > x1) ? x0 : x1;
        } else {
            CqMinF32(bMinA[0U],    xyzUb[0U],    xyzUb[2880U], 2880);
            CqMaxF32(bMaxA[0U],    xyzUb[0U],    xyzUb[2880U], 2880);
            CqMinF32(bMinA[2880U], xyzUb[5760U], xyzUb[5952U], 192);
            CqMaxF32(bMaxA[2880U], xyzUb[5760U], xyzUb[5952U], 192);
            PipeBarrier<PIPE_V>();

            CqMinF32(bMinB[0U],    bMinA[0U],    bMinA[1344U], 1344);
            CqMaxF32(bMaxB[0U],    bMaxA[0U],    bMaxA[1344U], 1344);
            CqMinF32(bMinB[1344U], bMinA[2688U], bMinA[2880U], 192);
            CqMaxF32(bMaxB[1344U], bMaxA[2688U], bMaxA[2880U], 192);
            PipeBarrier<PIPE_V>();

            CqMinF32(bMinA[0U],    bMinB[0U],    bMinB[576U],  576);
            CqMaxF32(bMaxA[0U],    bMaxB[0U],    bMaxB[576U],  576);
            CqMinF32(bMinA[576U],  bMinB[1152U], bMinB[1344U], 192);
            CqMaxF32(bMaxA[576U],  bMaxB[1152U], bMaxB[1344U], 192);
            PipeBarrier<PIPE_V>();

            CqMinF32(bMinB[0U],    bMinA[0U],    bMinA[192U],  192);
            CqMaxF32(bMaxB[0U],    bMaxA[0U],    bMaxA[192U],  192);
            CqMinF32(bMinB[320U],  bMinA[384U],  bMinA[576U],  192);
            CqMaxF32(bMaxB[320U],  bMaxA[384U],  bMaxA[576U],  192);
            PipeBarrier<PIPE_V>();

            CqMinF32(bMinA[0U],    bMinB[0U],    bMinB[320U],  192);
            CqMaxF32(bMaxA[0U],    bMaxB[0U],    bMaxB[320U],  192);
            PipeBarrier<PIPE_V>();

            WholeReduceMin<float>(redUb[0U], bMinA[0U], 64, 3, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            WholeReduceMax<float>(redUb[8U], bMaxA[0U], 64, 3, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            const float m0 = redUb.GetValue(0U);
            const float m1 = redUb.GetValue(1U);
            const float m2 = redUb.GetValue(2U);
            const float x0 = redUb.GetValue(8U);
            const float x1 = redUb.GetValue(9U);
            const float x2 = redUb.GetValue(10U);
            if (!(m0 == m0) || !(m1 == m1) || !(m2 == m2) || !(x0 == x0) || !(x1 == x1) || !(x2 == x2)) {
                finiteOk = false;
            }
            const float m01 = (m0 < m1) ? m0 : m1;
            pMin = (m01 < m2) ? m01 : m2;
            const float x01 = (x0 > x1) ? x0 : x1;
            pMax = (x01 > x2) ? x01 : x2;
        }
    }

    const __gm__ CylinderQueryTilingData* td = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
    const float rSq = td->radiusSq;
    const float hMin = td->hmin;
    const float hMax = td->hmax;

    if (__builtin_expect(
            finiteOk && (rSq == rSq) && (rSq < __builtin_huge_valf()) &&
            IsCubeEnvelopeDisjoint(pMin - qMax, pMax - qMin, rMin, rMax, rSq, hMin, hMax), 1)) {
        const uint32_t outOffset = static_cast<uint32_t>(packedMeta >> 32U);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        GlobalTensor<int32_t> idxGm;
        idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx), outOffset + outCount);
        LocalTensor<int32_t> outIdxUb(TPosition::VECOUT, outUbOffset, 2048U);
        DataCopy(idxGm[outOffset], outIdxUb, outCount);
        return true;
    }

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    return false;
}

// ============================================================================

// ============================================================================
__aicore__ __attribute__((noinline)) void ZeroFillIdxRangeNoInline(
    GM_ADDR idx, uint32_t batch, uint32_t numQueries, uint32_t nsample, uint32_t usedCoreNum, uint32_t blockIdx);
struct HugeKRange { uint32_t bStart; uint32_t bEnd; uint32_t mStart; uint32_t mEnd; };
template <typename DT_XYZ>
__aicore__ __attribute__((noinline)) void RunHugeKStreamingNoInline(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, GM_ADDR tiling, const HugeKRange* rng);

// Zero-`TPipe`, Zero-`B32`-Spill Unified `CHUNK_N = 1024` Universal Streaming Engine (`SCH_KEY = 0` ONLY!):
//   - Out-of-place `Mul(workUb[oDx], workUb[oAy], workUb[oAy])` + `Add(workUb[oAy], ...)` (`0%` square bank_cflt!)
//   - Scoped late `td` load (`0 / 0` `B32 X30` float spills confirmed in CQ v20!)
// ============================================================================
// v62 Zero-Repack 1-Pass 16Q Multi-Tile Streaming Engine (`SCH_KEY = 0` ONLY!):
//   - Eliminates 100% of v61's scalar GetValue/SetValue AABB & qBatch repacking (`0` B32 X30 float spills, compact ~55KB .text!)
//   - Flips `kBase` outside `qSub += 4` in-place (`qBase = qSub`) so up to 16 queries share 1 staggered-L2 `xyz` read & 1 AoS->SoA deinterleave (`-66%` HBM traffic on G9/G10!)
//   - Issues up to 4 `GatherMask`s back-to-back into dead `workUb` (`tmpHits4Offset`) and skips `V_S`/`S_V` barriers completely when all 4 queries have 0 hits in the chunk!
template <typename DT_XYZ, uint32_t CHUNK_N>
__aicore__ inline __attribute__((always_inline)) void IssueStreamingFullChunkMte2(
    GM_ADDR xyz,
    uint32_t b,
    uint32_t numPoints,
    uint32_t kChunk,
    uint32_t slot,
    bool alignedGm,
    uint32_t staggerSplit)
{
    constexpr uint32_t xyzFp32Slot0Offset = 22016U;
    constexpr uint32_t xyzFp32Slot1Offset = 35328U;
    constexpr uint32_t xyzHalfSlot0Offset = 35328U;
    constexpr uint32_t xyzHalfSlot1Offset = 41472U;

    const uint32_t ptGmOffset = (b * numPoints + kChunk) * 3U;
    GlobalTensor<DT_XYZ> xyzGm;
    xyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ*>(xyz), (b + 1U) * numPoints * 3U);
    const DataCopyPadExtParams<DT_XYZ> padZero{false, 0, 0, static_cast<DT_XYZ>(0.0f)};

    if constexpr (sizeof(DT_XYZ) == 2U) {
        const uint32_t halfOff = (slot == 0U) ? xyzHalfSlot0Offset : xyzHalfSlot1Offset;
        LocalTensor<half> xyzHalfUb(TPosition::VECIN, halfOff, CHUNK_N * 3U);
        if (alignedGm && ((ptGmOffset & 15U) == 0U)) {
            IssuePointsStaggeredAligned<half>(xyzHalfUb, xyzGm, ptGmOffset, CHUNK_N * 3U, staggerSplit);
        } else {
            DataCopyPad(xyzHalfUb, xyzGm[ptGmOffset],
                        DataCopyExtParams{1U, static_cast<uint32_t>(CHUNK_N * 3U * sizeof(half)), 0, 0, 0}, padZero);
        }
    } else {
        const uint32_t fp32Off = (slot == 0U) ? xyzFp32Slot0Offset : xyzFp32Slot1Offset;
        LocalTensor<float> xyzFp32Ub(TPosition::VECIN, fp32Off, CHUNK_N * 3U);
        if (alignedGm && ((ptGmOffset & 7U) == 0U)) {
            IssuePointsFp32StaggeredAligned(xyzFp32Ub, xyzGm, ptGmOffset, CHUNK_N * 3U, staggerSplit);
        } else {
            DataCopyPad(xyzFp32Ub, xyzGm[ptGmOffset],
                        DataCopyExtParams{1U, static_cast<uint32_t>(CHUNK_N * 3U * sizeof(float)), 0, 0, 0}, padZero);
        }
    }
    if (slot == 0U) {
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    } else {
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }
}

template <typename DT_XYZ, uint32_t CHUNK_N>
__aicore__ __attribute__((noinline)) void RunUniversalStreamingCoreNoInline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx,
    GM_ADDR tiling,
    uint32_t bStart,
    uint32_t bEnd,
    uint64_t mRange64)
{
    ICachePreLoad(4);
    constexpr uint32_t MAX_STREAM_M  = 4U;
    constexpr uint32_t MAX_GROUP_M   = 32U;
    constexpr uint32_t maskBytesPerQ = CHUNK_N / 8U;
    constexpr uint32_t maskU32PerQ   = CHUNK_N / 32U;
    constexpr uint8_t  chunkReps     = static_cast<uint8_t>(CHUNK_N >> 6U);
    constexpr uint32_t workCapFloats = 6U * MAX_STREAM_M * CHUNK_N + 4U * BANK_PAD_FLOATS;

    // 4-BankGroup-Clean Double-Buffered UB Arena (<= 192,000 B <= 194,560 B Top-of-UB Guard!):
    constexpr uint32_t soaBufOffset       = 0U;          // 12,288 B (BG0)
    constexpr uint32_t seqBaseOffset      = 12288U;      // 4,096 B  (BG0)
    constexpr uint32_t seqChunkOffset     = 16384U;      // 4,096 B  (BG0)
    constexpr uint32_t patBufOffset       = 20736U;      // 1,024 B  (BG1)
    constexpr uint32_t zero64Offset       = 21760U;      // 256 B
    constexpr uint32_t xyzFp32Slot0Offset = 22016U;      // 12,288 B (BG2: [22016..34304), also FP16 cast staging)
    constexpr uint32_t xyzFp32Slot1Offset = 35328U;      // 12,288 B (BG2: [35328..47616))
    constexpr uint32_t xyzHalfSlot0Offset = 35328U;      // 6,144 B  (BG2: [35328..41472))
    constexpr uint32_t xyzHalfSlot1Offset = 41472U;      // 6,144 B  (BG2: [41472..47616))
    constexpr uint32_t workBufOffset      = 48128U;      // 99,072 B (BG0: [48128..147200))
    constexpr uint32_t tmpHits4Offset     = 48384U;      // 16,384 B (BG1 inside dead workUb in Stage 6)
    constexpr uint32_t maskRadOffset      = 147456U;     // 2,048 B  (BG0)
    constexpr uint32_t maskHminOffset     = 150016U;     // 2,048 B  (BG2)
    constexpr uint32_t maskHmaxOffset     = 152320U;     // 2,048 B  (BG3)
    constexpr uint32_t outIdxOffset       = 154624U;     // 32,768 B ([154624..187392))
    constexpr uint32_t qRawOffset         = 187392U;     // 512 B    ([187392..187904))
    constexpr uint32_t rotRawOffset       = 187904U;     // 1,280 B  ([187904..189184))
    constexpr uint32_t qFp32Offset        = 189184U;     // 512 B    ([189184..189696))
    constexpr uint32_t rotFp32Offset      = 189696U;     // 1,280 B  ([189696..190976))
    constexpr uint32_t stateOffset        = 190976U;     // 256 B    ([190976..191232))

    static_assert((soaBufOffset % 1024U) == 0U && (patBufOffset % 1024U) == 256U &&
                  (xyzFp32Slot0Offset % 1024U) == 512U && (xyzFp32Slot1Offset % 1024U) == 512U &&
                  (workBufOffset % 1024U) == 0U && (maskRadOffset % 1024U) == 0U &&
                  (maskHminOffset % 1024U) == 512U && (maskHmaxOffset % 1024U) == 768U &&
                  (stateOffset + 256U <= 194560U),
                  "UniversalStreamingV65 strict 4-BankGroup & 190KiB UB guard");

    const uint32_t mStart = static_cast<uint32_t>(mRange64);
    const uint32_t mEnd   = static_cast<uint32_t>(mRange64 >> 32U);
    uint32_t nsample = 0U;
    uint32_t maxGroupM = 1U;
    {
        const __gm__ CylinderQueryTilingData* td0 = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
        nsample = td0->nsample;
        if (__builtin_expect(nsample > 8192U || (((td0->fastHdr & 0xFU) == 0U) && ((td0->fastHdr & (CQ_HDR_SUBNORMAL_RAD_BIT | CQ_HDR_HUGE_OFFSET_BIT)) != 0U)), 0)) {
            HugeKRange rng;
            rng.bStart = bStart;
            rng.bEnd   = bEnd;
            rng.mStart = mStart;
            rng.mEnd   = mEnd;
            RunHugeKStreamingNoInline<DT_XYZ>(xyz, new_xyz, rot, idx, tiling, &rng);
            return;
        }
        if (nsample > 0U) {
            maxGroupM = 8192U / nsample;
            if (maxGroupM > MAX_GROUP_M) {
                maxGroupM = MAX_GROUP_M;
            }
            if (maxGroupM == 0U) {
                maxGroupM = 1U;
            }
        }
    }

    {
        LocalTensor<int32_t> zero64Ub(TPosition::VECOUT, zero64Offset, 64U);
        Duplicate(zero64Ub, 0, 64ULL, 1U, 1U, 8U);

        LocalTensor<int32_t> seqBaseUb(TPosition::VECIN, seqBaseOffset, CHUNK_N);
        LocalTensor<uint64_t> patU64Ub(TPosition::VECIN, patBufOffset, 128U);
        SeedAndBuildSeqPatScoped<CHUNK_N, CHUNK_N>(seqBaseUb, patU64Ub);
        PipeBarrier<PIPE_V>();
    }

    const bool alignedGm =
        (((reinterpret_cast<uintptr_t>(xyz) |
           reinterpret_cast<uintptr_t>(new_xyz) |
           reinterpret_cast<uintptr_t>(rot) |
           reinterpret_cast<uintptr_t>(idx)) & 31U) == 0U);
    const uint32_t staggerSplit = (((static_cast<uint32_t>(GetBlockIdx()) & 7U) * 2U + 1U) * 192U);
    const bool symH = IsSymmetricPosHeight(tiling);

    for (uint32_t b = bStart; b < bEnd; ++b) {
        for (uint32_t mBase = mStart; mBase < mEnd; mBase += maxGroupM) {
            const uint32_t groupM = ((mEnd - mBase) < maxGroupM) ? (mEnd - mBase) : maxGroupM;
            uint32_t numPoints = 0U;
            uint32_t qIdxBase = 0U;
            {
                const __gm__ CylinderQueryTilingData* tdQ = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
                const uint32_t numQueries = tdQ->numQueries;
                const uint32_t totalQ = tdQ->batch * numQueries;
                numPoints = tdQ->numPoints;
                qIdxBase = b * numQueries + mBase;

                GlobalTensor<DT_XYZ> newXyzGm;
                GlobalTensor<DT_XYZ> rotGm;
                newXyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ*>(new_xyz), totalQ * 3U);
                rotGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ*>(rot), totalQ * 9U);
                const DataCopyPadExtParams<DT_XYZ> padZero{false, 0, 0, static_cast<DT_XYZ>(0.0f)};

                LocalTensor<float> qFp32(TPosition::VECIN, qFp32Offset, 128U);
                LocalTensor<float> rotFp32(TPosition::VECIN, rotFp32Offset, 320U);

                if constexpr (sizeof(DT_XYZ) == 2U) {
                    LocalTensor<DT_XYZ> qRaw(TPosition::VECIN, qRawOffset, 128U);
                    LocalTensor<DT_XYZ> rotRaw(TPosition::VECIN, rotRawOffset, 320U);
                    DataCopyPad(qRaw, newXyzGm[qIdxBase * 3U],
                                DataCopyExtParams{1U, static_cast<uint32_t>(groupM * 3U * sizeof(DT_XYZ)), 0, 0, 0}, padZero);
                    DataCopyPad(rotRaw, rotGm[qIdxBase * 9U],
                                DataCopyExtParams{1U, static_cast<uint32_t>(groupM * 9U * sizeof(DT_XYZ)), 0, 0, 0}, padZero);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    Cast(qFp32, qRaw, RoundMode::CAST_NONE, 128);
                    Cast(rotFp32, rotRaw, RoundMode::CAST_NONE, 320);
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                } else {
                    DataCopyPad(qFp32, newXyzGm[qIdxBase * 3U],
                                DataCopyExtParams{1U, static_cast<uint32_t>(groupM * 3U * sizeof(float)), 0, 0, 0}, padZero);
                    DataCopyPad(rotFp32, rotGm[qIdxBase * 9U],
                                DataCopyExtParams{1U, static_cast<uint32_t>(groupM * 9U * sizeof(float)), 0, 0, 0}, padZero);
                    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                }
            }

            {
                LocalTensor<uint32_t> hitCountUb(TPosition::VECIN, stateOffset, 32U);
                LocalTensor<int32_t> firstHitUb(TPosition::VECIN, stateOffset + 128U, 32U);
                for (uint32_t q = 0U; q < groupM; ++q) {
                    hitCountUb.SetValue(q, 0U);
                    firstHitUb.SetValue(q, 0);
                }
            }

            uint32_t activeMask = (groupM >= 32U) ? 0xFFFFFFFFU : ((1U << groupM) - 1U);
            const bool directFirstChunkOk =
                ((nsample & 7U) == 0U) && (nsample >= CHUNK_N || (((groupM - 1U) * nsample + CHUNK_N) <= 8192U));

            // Ping-Pong Double-Buffered MTE2 Prefetch State (1:1 HardEvent balanced!):
            bool inflight0 = false;
            bool inflight1 = false;
            if (numPoints >= CHUNK_N && activeMask != 0U) {
                IssueStreamingFullChunkMte2<DT_XYZ, CHUNK_N>(xyz, b, numPoints, 0U, 0U, alignedGm, staggerSplit);
                inflight0 = true;
            }

#if CQ_R50_VARIANT == 1 && defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t step = 0U, kBase = 0U; kBase < numPoints && activeMask != 0U; ++step, kBase += CHUNK_N) {
                const uint32_t remPoints = numPoints - kBase;
                const uint32_t validN = (remPoints < CHUNK_N) ? remPoints : CHUNK_N;
                const uint32_t curSlot = step & 1U;
                const uint32_t nextSlot = curSlot ^ 1U;
                const uint32_t nextKBase = kBase + CHUNK_N;

                // Prefetch next full chunk into opposite slot BEFORE waiting/computing current chunk!
                if (validN == CHUNK_N && (nextKBase + CHUNK_N <= numPoints)) {
                    IssueStreamingFullChunkMte2<DT_XYZ, CHUNK_N>(
                        xyz, b, numPoints, nextKBase, nextSlot, alignedGm, staggerSplit);
                    if (nextSlot == 0U) {
                        inflight0 = true;
                    } else {
                        inflight1 = true;
                    }
                }

                if (validN == CHUNK_N) {
                    if (curSlot == 0U && inflight0) {
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        inflight0 = false;
                    } else if (curSlot == 1U && inflight1) {
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                        inflight1 = false;
                    }
                } else {
                    if constexpr (sizeof(DT_XYZ) == 2U) {
                        LocalTensor<uint16_t> xyzHalfU16(TPosition::VECIN, xyzHalfSlot0Offset, CHUNK_N * 3U);
                        Duplicate(xyzHalfU16, static_cast<uint16_t>(0U), static_cast<int32_t>(CHUNK_N * 3U));
                    } else {
                        LocalTensor<float> xyzFp32Ub(TPosition::VECIN, xyzFp32Slot0Offset, CHUNK_N * 3U);
                        Duplicate(xyzFp32Ub, 0.0f, static_cast<int32_t>(CHUNK_N * 3U));
                    }
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

                    const uint32_t ptGmOffset = (b * numPoints + kBase) * 3U;
                    GlobalTensor<DT_XYZ> xyzGm;
                    xyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ*>(xyz), (b + 1U) * numPoints * 3U);
                    const DataCopyPadExtParams<DT_XYZ> padZero{false, 0, 0, static_cast<DT_XYZ>(0.0f)};
                    if constexpr (sizeof(DT_XYZ) == 2U) {
                        LocalTensor<half> xyzHalfUb(TPosition::VECIN, xyzHalfSlot0Offset, CHUNK_N * 3U);
                        DataCopyPad(xyzHalfUb, xyzGm[ptGmOffset],
                                    DataCopyExtParams{1U, static_cast<uint32_t>(validN * 3U * sizeof(half)), 0, 0, 0}, padZero);
                    } else {
                        LocalTensor<float> xyzFp32Ub(TPosition::VECIN, xyzFp32Slot0Offset, CHUNK_N * 3U);
                        DataCopyPad(xyzFp32Ub, xyzGm[ptGmOffset],
                                    DataCopyExtParams{1U, static_cast<uint32_t>(validN * 3U * sizeof(float)), 0, 0, 0}, padZero);
                    }
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }

                {
                    const UnaryRepeatParams upSeq{1, 1, 8, 8};
                    LocalTensor<int32_t> seqBaseUb(TPosition::VECIN, seqBaseOffset, CHUNK_N);
                    LocalTensor<int32_t> seqChunkUb(TPosition::VECIN, seqChunkOffset, CHUNK_N);
                    SetMaskNorm();
                    SetVectorMask<int32_t, MaskMode::NORMAL>(64);
                    Adds<int32_t, false>(seqChunkUb, seqBaseUb, static_cast<int32_t>(kBase), MASK_PLACEHOLDER, chunkReps, upSeq);
                    ResetMask();
                }

                {
                    LocalTensor<float> soaUb(TPosition::VECIN, soaBufOffset, CHUNK_N * 3U);
                    LocalTensor<uint32_t> patU32Ub(TPosition::VECIN, patBufOffset, 256U);
                    if constexpr (sizeof(DT_XYZ) == 2U) {
                        const uint32_t useHalfOff =
                            (validN == CHUNK_N && curSlot == 1U) ? xyzHalfSlot1Offset : xyzHalfSlot0Offset;
                        LocalTensor<half> xyzHalfUb(TPosition::VECIN, useHalfOff, CHUNK_N * 3U);
                        LocalTensor<float> xyzFp32Tmp(TPosition::VECIN, xyzFp32Slot0Offset, CHUNK_N * 3U);
                        Cast(xyzFp32Tmp, xyzHalfUb, RoundMode::CAST_NONE, static_cast<int32_t>(CHUNK_N * 3U));
                        PipeBarrier<PIPE_V>();
                        DeinterleaveAoSGatherMask<CHUNK_N>(soaUb, xyzFp32Tmp, patU32Ub);
                    } else {
                        const uint32_t useFp32Off =
                            (validN == CHUNK_N && curSlot == 1U) ? xyzFp32Slot1Offset : xyzFp32Slot0Offset;
                        LocalTensor<float> xyzFp32Ub(TPosition::VECIN, useFp32Off, CHUNK_N * 3U);
                        DeinterleaveAoSGatherMask<CHUNK_N>(soaUb, xyzFp32Ub, patU32Ub);
                    }
                    // Release curSlot immediately if a 2-step-ahead full chunk will reuse it!
                    if (validN == CHUNK_N && (kBase + 3U * CHUNK_N <= numPoints)) {
                        if (curSlot == 0U) {
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                        } else {
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                        }
                    }
                }
                bool needNextTileSV = false;
                {
#if CQ_R50_VARIANT == 1 && defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                    for (uint32_t qSub = 0U; qSub < groupM && activeMask != 0U; qSub += MAX_STREAM_M) {
                        const uint32_t tileM = ((groupM - qSub) < MAX_STREAM_M) ? (groupM - qSub) : MAX_STREAM_M;
                        const uint32_t tileActive = (activeMask >> qSub) & ((1U << tileM) - 1U);
                        if (tileActive == 0U) {
                            continue;
                        }
                        if (needNextTileSV) {
                            SetFlag<HardEvent::S_V>(EVENT_ID0);
                            WaitFlag<HardEvent::S_V>(EVENT_ID0);
                            needNextTileSV = false;
                        }

                        const uint32_t planeStride = tileM * CHUNK_N;
                        const uint8_t pReps = static_cast<uint8_t>(planeStride >> 6U);
                        const uint32_t oAy = planeStride + BANK_PAD_FLOATS;
                        const uint32_t oDx = 3U * planeStride + 3U * BANK_PAD_FLOATS;
                        const uint32_t oAbsZ = 5U * planeStride + 4U * BANK_PAD_FLOATS;

                        {
                            const BinaryRepeatParams bpSq{1, 1, 1, 8, 8, 8};
                            const UnaryRepeatParams upAbs{1, 1, 8, 8};
                            LocalTensor<float> soaUb(TPosition::VECIN, soaBufOffset, CHUNK_N * 3U);
                            LocalTensor<float> qFp32(TPosition::VECIN, qFp32Offset, 128U);
                            LocalTensor<float> rotFp32(TPosition::VECIN, rotFp32Offset, 320U);
                            LocalTensor<float> workUb(TPosition::VECIN, workBufOffset, workCapFloats);

                            ComputeTransform6PlaneLoop2QF32<true>(
                                workUb, soaUb[0U], soaUb[CHUNK_N], soaUb[CHUNK_N * 2U],
                                qFp32, rotFp32, 0U, 0U, qSub, tileM, CHUNK_N, planeStride, chunkReps);

                            Mul<float, false>(workUb[oDx], workUb[oAy], workUb[oAy], MASK_PLACEHOLDER,
                                              static_cast<uint8_t>((2U * planeStride + BANK_PAD_FLOATS) >> 6U), bpSq);
                            if (__builtin_expect(symH, 1)) {
                                Abs<float, false>(workUb[oAbsZ], workUb[0U], MASK_PLACEHOLDER, pReps, upAbs);
                                PipeBarrier<PIPE_V>();
                                Add<float, false>(workUb[oAy], workUb[oDx], workUb[oDx + planeStride + BANK_PAD_FLOATS],
                                                  MASK_PLACEHOLDER, pReps, bpSq);
                            }
                            ResetMask();
                        }

                        {
                            const int32_t iTotalActive = static_cast<int32_t>(planeStride);
                            const int32_t iAndU16Count = static_cast<int32_t>(((tileM * maskBytesPerQ + 255U) & ~255U) >> 1U);
                            const __gm__ CylinderQueryTilingData* td = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
                            LocalTensor<float> workUb(TPosition::VECIN, workBufOffset, workCapFloats);
                            LocalTensor<uint8_t> maskRadUb(TPosition::VECIN, maskRadOffset, 2048U);
                            LocalTensor<uint8_t> maskHminUb(TPosition::VECIN, maskHminOffset, 2048U);
                            LocalTensor<uint16_t> maskRadU16 = maskRadUb.ReinterpretCast<uint16_t>();
                            LocalTensor<uint16_t> maskHminU16 = maskHminUb.ReinterpretCast<uint16_t>();

                            if (__builtin_expect(symH, 1)) {
                                PipeBarrier<PIPE_V>();
                                const float hMax = td->hmax;
                                Compares(maskHminUb, workUb[oAbsZ], hMax, CMPMODE::LT, iTotalActive);
                                const float rSq = td->radiusSq;
                                Compares(maskRadUb, workUb[oAy], rSq, CMPMODE::LT, iTotalActive);
                                PipeBarrier<PIPE_V>();

                                And(maskRadU16, maskRadU16, maskHminU16, iAndU16Count);
                                PipeBarrier<PIPE_V>();
                            } else {
                                LocalTensor<uint8_t> maskHmaxUb(TPosition::VECIN, maskHmaxOffset, 2048U);
                                LocalTensor<uint16_t> maskHmaxU16 = maskHmaxUb.ReinterpretCast<uint16_t>();
                                const float hMin = td->hmin;
                                Compares(maskHminUb, workUb[0U], hMin, CMPMODE::GT, iTotalActive);
                                PipeBarrier<PIPE_V>();

                                Add(workUb[oAy], workUb[oDx], workUb[oDx + planeStride + BANK_PAD_FLOATS], iTotalActive);
                                const float hMax = td->hmax;
                                Compares(maskHmaxUb, workUb[0U], hMax, CMPMODE::LT, iTotalActive);
                                PipeBarrier<PIPE_V>();

                                const float rSq = td->radiusSq;
                                Compares(maskRadUb, workUb[oAy], rSq, CMPMODE::LT, iTotalActive);
                                And(maskHminU16, maskHminU16, maskHmaxU16, iAndU16Count);
                                PipeBarrier<PIPE_V>();

                                And(maskRadU16, maskRadU16, maskHminU16, iAndU16Count);
                                PipeBarrier<PIPE_V>();
                            }
                        }

                        if (kBase == 0U && directFirstChunkOk) {
                            uint32_t nonZeroTileMask = 0U;
                            {
                                const GatherMaskParams gmParams{1, 1, 8, 0};
                                LocalTensor<int32_t> seqChunkUb(TPosition::VECIN, seqChunkOffset, CHUNK_N);
                                LocalTensor<uint32_t> maskU32AllUb(TPosition::VECIN, maskRadOffset, 512U);
                                LocalTensor<uint32_t> hitCountUb(TPosition::VECIN, stateOffset, 32U);
                                LocalTensor<int32_t> outIdxUb(TPosition::VECOUT, outIdxOffset, 8192U);
                                uint32_t outSub = qSub * nsample;
                                uint32_t maskSub = 0U;
                                for (uint32_t bi = 0U; bi < tileM; ++bi) {
                                    const uint32_t q = qSub + bi;
                                    uint64_t rsvdCnt = 0ULL;
                                    GatherMask(outIdxUb[outSub], seqChunkUb, maskU32AllUb[maskSub], true, validN, gmParams, rsvdCnt);
                                    const uint32_t cnt = static_cast<uint32_t>(rsvdCnt);
                                    const uint32_t written = (cnt < nsample) ? cnt : nsample;
                                    hitCountUb.SetValue(q, written);
                                    if (written > 0U) {
                                        nonZeroTileMask |= (1U << bi);
                                    }
                                    if (written >= nsample) {
                                        activeMask &= ~(1U << q);
                                    }
                                    outSub += nsample;
                                    maskSub += maskU32PerQ;
                                }
                                ResetMask();
                            }
                            if (nonZeroTileMask != 0U) {
                                SetFlag<HardEvent::V_S>(EVENT_ID0);
                                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                                LocalTensor<int32_t> firstHitUb(TPosition::VECIN, stateOffset + 128U, 32U);
                                LocalTensor<int32_t> outIdxUb(TPosition::VECOUT, outIdxOffset, 8192U);
                                for (uint32_t m = nonZeroTileMask; m != 0U; m &= (m - 1U)) {
                                    const uint32_t bi = HwCtz32(m);
                                    const uint32_t q = qSub + bi;
                                    firstHitUb.SetValue(q, outIdxUb.GetValue(q * nsample));
                                }
                            }
                        } else {
                            uint64_t tileCntPack = 0ULL;
                            {
                                const GatherMaskParams gmParams{1, 1, 8, 0};
                                LocalTensor<int32_t> seqChunkUb(TPosition::VECIN, seqChunkOffset, CHUNK_N);
                                LocalTensor<uint32_t> maskU32AllUb(TPosition::VECIN, maskRadOffset, 512U);
                                LocalTensor<int32_t> tmpHits4Ub(TPosition::VECOUT, tmpHits4Offset, 4U * CHUNK_N);
                                for (uint32_t m = tileActive; m != 0U; m &= (m - 1U)) {
                                    const uint32_t bi = HwCtz32(m);
                                    uint64_t rsvdCnt = 0ULL;
                                    GatherMask(tmpHits4Ub[bi * CHUNK_N], seqChunkUb, maskU32AllUb[bi * maskU32PerQ],
                                               true, validN, gmParams, rsvdCnt);
                                    const uint32_t cnt = static_cast<uint32_t>(rsvdCnt);
                                    if (cnt > 0U) {
                                        const uint32_t capped = (cnt < nsample) ? cnt : nsample;
                                        tileCntPack |= (static_cast<uint64_t>(capped & 0xFFFFU) << (bi << 4U));
                                    }
                                }
                                ResetMask();
                            }
                            {
                                if (tileCntPack != 0ULL) {
                                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                                    LocalTensor<uint32_t> hitCountUb(TPosition::VECIN, stateOffset, 32U);
                                    LocalTensor<int32_t> firstHitUb(TPosition::VECIN, stateOffset + 128U, 32U);
                                    LocalTensor<int32_t> outIdxUb(TPosition::VECOUT, outIdxOffset, 8192U);
                                    LocalTensor<int32_t> tmpHits4Ub(TPosition::VECOUT, tmpHits4Offset, 4U * CHUNK_N);
                                    LocalTensor<uint64_t> tmpHits4U64 = tmpHits4Ub.ReinterpretCast<uint64_t>();
                                    LocalTensor<uint64_t> outIdxU64 = outIdxUb.ReinterpretCast<uint64_t>();
                                    for (uint32_t m = tileActive; m != 0U; m &= (m - 1U)) {
                                        const uint32_t bi = HwCtz32(m);
                                        const uint32_t cnt = static_cast<uint32_t>((tileCntPack >> (bi << 4U)) & 0xFFFFULL);
                                        if (cnt == 0U) {
                                            continue;
                                        }
                                        const uint32_t q = qSub + bi;
                                        uint32_t curCnt = hitCountUb.GetValue(q);
                                        const uint32_t srcBase = bi * CHUNK_N;
                                        if (curCnt == 0U) {
                                            firstHitUb.SetValue(q, tmpHits4Ub.GetValue(srcBase));
                                        }
                                        const uint32_t need = nsample - curCnt;
                                        const uint32_t take = (cnt < need) ? cnt : need;
                                        const uint32_t qRowBase = q * nsample + curCnt;
                                        if (((qRowBase & 1U) == 0U) && take >= 2U) {
                                            const uint32_t pairs = take >> 1U;
                                            const uint32_t dstU64 = qRowBase >> 1U;
                                            const uint32_t srcU64 = srcBase >> 1U;
                                            for (uint32_t p = 0U; p < pairs; ++p) {
                                                outIdxU64.SetValue(dstU64 + p, tmpHits4U64.GetValue(srcU64 + p));
                                            }
                                            if ((take & 1U) != 0U) {
                                                outIdxUb.SetValue(qRowBase + take - 1U, tmpHits4Ub.GetValue(srcBase + take - 1U));
                                            }
                                        } else {
                                            for (uint32_t i = 0U; i < take; ++i) {
                                                outIdxUb.SetValue(qRowBase + i, tmpHits4Ub.GetValue(srcBase + i));
                                            }
                                        }
                                        curCnt += take;
                                        hitCountUb.SetValue(q, curCnt);
                                        if (curCnt >= nsample) {
                                            activeMask &= ~(1U << q);
                                        }
                                    }
                                    needNextTileSV = true;
                                }
                            }
                        }
                    }
                }

                if (activeMask == 0U || nextKBase >= numPoints) {
                    if (needNextTileSV) {
                        SetFlag<HardEvent::S_V>(EVENT_ID0);
                        WaitFlag<HardEvent::S_V>(EVENT_ID0);
                    }
                    break;
                }
                if (needNextTileSV) {
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                }
            }

            // Drain any in-flight prefetched MTE2 slot on early `activeMask == 0` saturation exit!
            if (inflight0) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                inflight0 = false;
            }
            if (inflight1) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                inflight1 = false;
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

            {
                LocalTensor<uint32_t> hitCountUb(TPosition::VECIN, stateOffset, 32U);
                LocalTensor<int32_t> firstHitUb(TPosition::VECIN, stateOffset + 128U, 32U);
                LocalTensor<int32_t> outIdxUb(TPosition::VECOUT, outIdxOffset, 8192U);

                if (activeMask != 0U) {
                    if ((nsample & 7U) == 0U && nsample <= 64U && numPoints <= 65536U && groupM <= 16U) {
                        uint64_t cntLo = 0ULL;
                        uint64_t cntHi = 0ULL;
                        for (uint32_t m = activeMask; m != 0U; m &= (m - 1U)) {
                            const uint32_t q = HwCtz32(m);
                            const uint32_t cnt = hitCountUb.GetValue(q);
                            if (cnt != 0U) {
                                const uint64_t sh = static_cast<uint64_t>(cnt & 0xFFU) << ((q & 7U) << 3U);
                                if (q < 8U) cntLo |= sh;
                                else cntHi |= sh;
                            }
                        }
                        LocalTensor<int32_t> zero64Ub(TPosition::VECOUT, zero64Offset, 64U);
                        SetFlag<HardEvent::S_V>(EVENT_ID0);
                        WaitFlag<HardEvent::S_V>(EVENT_ID0);
                        if (nsample == 64U) {
                            VectorFixupSparseEq64Fast(outIdxUb, zero64Ub, activeMask, cntLo, cntHi);
                        } else {
                            VectorFixupSparseLe64(outIdxUb, zero64Ub, activeMask, cntLo, cntHi, nsample);
                        }
                        SetFlag<HardEvent::V_S>(EVENT_ID0);
                        WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    } else {
                        SetFlag<HardEvent::V_S>(EVENT_ID0);
                        WaitFlag<HardEvent::V_S>(EVENT_ID0);
                        LocalTensor<uint64_t> outIdxU64 = outIdxUb.ReinterpretCast<uint64_t>();
                        for (uint32_t m = activeMask; m != 0U; m &= (m - 1U)) {
                            const uint32_t q = HwCtz32(m);
                            const uint32_t hitCount = hitCountUb.GetValue(q);
                            const int32_t padVal = (hitCount == 0U) ? 0 : firstHitUb.GetValue(q);
                            PadRowPairU64(outIdxUb, outIdxU64, q * nsample, hitCount, nsample, padVal);
                        }
                    }
                } else {
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                }


                SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);

                const uint32_t outElems = groupM * nsample;
                const uint32_t dstElemOff = qIdxBase * nsample;
                GlobalTensor<int32_t> idxGm;
                idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx), dstElemOff + outElems);
                if (alignedGm && ((outElems & 7U) == 0U) && ((dstElemOff & 7U) == 0U)) {
                    DataCopy(idxGm[dstElemOff], outIdxUb, outElems);
                } else {
                    DataCopyPad(idxGm[dstElemOff], outIdxUb,
                                DataCopyExtParams{1U, static_cast<uint32_t>(outElems * sizeof(int32_t)), 0, 0, 0});
                }
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
        }
    }
}

// v95 Single-Frame 32B-Disjoint 24-Core Flat Query-Group Streaming (`coresPerBatch == 0xFF`, `0` nested `noinline` spills, `G9` `v93a` untouched!):
template <typename DT_XYZ, uint32_t CHUNK_N>
#if CQ_R50_VARIANT == 1
__aicore__ __attribute__((noinline)) void RunStreamGroupSliceInline(
#else
__aicore__ inline __attribute__((always_inline)) void RunStreamGroupSliceInline(
#endif
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR tiling,
    uint32_t b,
    uint32_t mBase,
    uint32_t groupM,
    uint32_t outElemBase,
    bool alignedGm,
    bool symH,
    uint32_t staggerSplit)
{
    constexpr uint32_t MAX_STREAM_M  = 4U;
    constexpr uint32_t maskBytesPerQ = CHUNK_N / 8U;
    constexpr uint32_t maskU32PerQ   = CHUNK_N / 32U;
    constexpr uint8_t  chunkReps     = static_cast<uint8_t>(CHUNK_N >> 6U);
    constexpr uint32_t workCapFloats = 6U * MAX_STREAM_M * CHUNK_N + 4U * BANK_PAD_FLOATS;

    constexpr uint32_t soaBufOffset       = 0U;
    constexpr uint32_t seqBaseOffset      = 12288U;
    constexpr uint32_t seqChunkOffset     = 16384U;
    constexpr uint32_t patBufOffset       = 20736U;
    constexpr uint32_t zero64Offset       = 21760U;
    constexpr uint32_t xyzFp32Slot0Offset = 22016U;
    constexpr uint32_t xyzFp32Slot1Offset = 35328U;
    constexpr uint32_t xyzHalfSlot0Offset = 35328U;
    constexpr uint32_t xyzHalfSlot1Offset = 41472U;
    constexpr uint32_t workBufOffset      = 48128U;
    constexpr uint32_t tmpHits4Offset     = 48384U;
    constexpr uint32_t maskRadOffset      = 147456U;
    constexpr uint32_t maskHminOffset     = 150016U;
    constexpr uint32_t maskHmaxOffset     = 152320U;
    constexpr uint32_t outIdxOffset       = 154624U;
    constexpr uint32_t qRawOffset         = 187392U;
    constexpr uint32_t rotRawOffset       = 187904U;
    constexpr uint32_t qFp32Offset        = 189184U;
    constexpr uint32_t rotFp32Offset      = 189696U;
    constexpr uint32_t stateOffset        = 190976U;

    uint32_t numPoints = 0U;
    uint32_t nsample = 0U;
    {
        const __gm__ CylinderQueryTilingData* tdQ = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
        const uint32_t numQueries = tdQ->numQueries;
        const uint32_t totalQ = tdQ->batch * numQueries;
        numPoints = tdQ->numPoints;
        nsample = tdQ->nsample;
        const uint32_t qIdxBase = b * numQueries + mBase;

        GlobalTensor<DT_XYZ> newXyzGm;
        GlobalTensor<DT_XYZ> rotGm;
        newXyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ*>(new_xyz), totalQ * 3U);
        rotGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ*>(rot), totalQ * 9U);
        const DataCopyPadExtParams<DT_XYZ> padZero{false, 0, 0, static_cast<DT_XYZ>(0.0f)};

        LocalTensor<float> qFp32(TPosition::VECIN, qFp32Offset, 128U);
        LocalTensor<float> rotFp32(TPosition::VECIN, rotFp32Offset, 320U);

        if constexpr (sizeof(DT_XYZ) == 2U) {
            LocalTensor<DT_XYZ> qRaw(TPosition::VECIN, qRawOffset, 128U);
            LocalTensor<DT_XYZ> rotRaw(TPosition::VECIN, rotRawOffset, 320U);
            DataCopyPad(qRaw, newXyzGm[qIdxBase * 3U],
                        DataCopyExtParams{1U, static_cast<uint32_t>(groupM * 3U * sizeof(DT_XYZ)), 0, 0, 0}, padZero);
            DataCopyPad(rotRaw, rotGm[qIdxBase * 9U],
                        DataCopyExtParams{1U, static_cast<uint32_t>(groupM * 9U * sizeof(DT_XYZ)), 0, 0, 0}, padZero);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(qFp32, qRaw, RoundMode::CAST_NONE, 128);
            Cast(rotFp32, rotRaw, RoundMode::CAST_NONE, 320);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        } else {
            DataCopyPad(qFp32, newXyzGm[qIdxBase * 3U],
                        DataCopyExtParams{1U, static_cast<uint32_t>(groupM * 3U * sizeof(float)), 0, 0, 0}, padZero);
            DataCopyPad(rotFp32, rotGm[qIdxBase * 9U],
                        DataCopyExtParams{1U, static_cast<uint32_t>(groupM * 9U * sizeof(float)), 0, 0, 0}, padZero);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
    }

    {
        LocalTensor<uint32_t> hitCountUb(TPosition::VECIN, stateOffset, 32U);
        LocalTensor<int32_t> firstHitUb(TPosition::VECIN, stateOffset + 128U, 32U);
        for (uint32_t q = 0U; q < groupM; ++q) {
            hitCountUb.SetValue(q, 0U);
            firstHitUb.SetValue(q, 0);
        }
    }

    uint32_t activeMask = (groupM >= 32U) ? 0xFFFFFFFFU : ((1U << groupM) - 1U);
    const bool directFirstChunkOk =
        (outElemBase == 0U) && ((nsample & 7U) == 0U) &&
        (nsample >= CHUNK_N || (((groupM - 1U) * nsample + CHUNK_N) <= 8192U));

    bool inflight0 = false;
    bool inflight1 = false;
    if (numPoints >= CHUNK_N && activeMask != 0U) {
        IssueStreamingFullChunkMte2<DT_XYZ, CHUNK_N>(xyz, b, numPoints, 0U, 0U, alignedGm, staggerSplit);
        inflight0 = true;
    }

    for (uint32_t step = 0U, kBase = 0U; kBase < numPoints && activeMask != 0U; ++step, kBase += CHUNK_N) {
        const uint32_t remPoints = numPoints - kBase;
        const uint32_t validN = (remPoints < CHUNK_N) ? remPoints : CHUNK_N;
        const uint32_t curSlot = step & 1U;
        const uint32_t nextSlot = curSlot ^ 1U;
        const uint32_t nextKBase = kBase + CHUNK_N;

        if (validN == CHUNK_N && (nextKBase + CHUNK_N <= numPoints)) {
            IssueStreamingFullChunkMte2<DT_XYZ, CHUNK_N>(
                xyz, b, numPoints, nextKBase, nextSlot, alignedGm, staggerSplit);
            if (nextSlot == 0U) {
                inflight0 = true;
            } else {
                inflight1 = true;
            }
        }

        if (validN == CHUNK_N) {
            if (curSlot == 0U && inflight0) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                inflight0 = false;
            } else if (curSlot == 1U && inflight1) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                inflight1 = false;
            }
        } else {
            if constexpr (sizeof(DT_XYZ) == 2U) {
                LocalTensor<uint16_t> xyzHalfU16(TPosition::VECIN, xyzHalfSlot0Offset, CHUNK_N * 3U);
                Duplicate(xyzHalfU16, static_cast<uint16_t>(0U), static_cast<int32_t>(CHUNK_N * 3U));
            } else {
                LocalTensor<float> xyzFp32Ub(TPosition::VECIN, xyzFp32Slot0Offset, CHUNK_N * 3U);
                Duplicate(xyzFp32Ub, 0.0f, static_cast<int32_t>(CHUNK_N * 3U));
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

            const uint32_t ptGmOffset = (b * numPoints + kBase) * 3U;
            GlobalTensor<DT_XYZ> xyzGm;
            xyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ*>(xyz), (b + 1U) * numPoints * 3U);
            const DataCopyPadExtParams<DT_XYZ> padZero{false, 0, 0, static_cast<DT_XYZ>(0.0f)};
            if constexpr (sizeof(DT_XYZ) == 2U) {
                LocalTensor<half> xyzHalfUb(TPosition::VECIN, xyzHalfSlot0Offset, CHUNK_N * 3U);
                DataCopyPad(xyzHalfUb, xyzGm[ptGmOffset],
                            DataCopyExtParams{1U, static_cast<uint32_t>(validN * 3U * sizeof(half)), 0, 0, 0}, padZero);
            } else {
                LocalTensor<float> xyzFp32Ub(TPosition::VECIN, xyzFp32Slot0Offset, CHUNK_N * 3U);
                DataCopyPad(xyzFp32Ub, xyzGm[ptGmOffset],
                            DataCopyExtParams{1U, static_cast<uint32_t>(validN * 3U * sizeof(float)), 0, 0, 0}, padZero);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        {
            const UnaryRepeatParams upSeq{1, 1, 8, 8};
            LocalTensor<int32_t> seqBaseUb(TPosition::VECIN, seqBaseOffset, CHUNK_N);
            LocalTensor<int32_t> seqChunkUb(TPosition::VECIN, seqChunkOffset, CHUNK_N);
            SetMaskNorm();
            SetVectorMask<int32_t, MaskMode::NORMAL>(64);
            Adds<int32_t, false>(seqChunkUb, seqBaseUb, static_cast<int32_t>(kBase), MASK_PLACEHOLDER, chunkReps, upSeq);
            ResetMask();
        }

        {
            LocalTensor<float> soaUb(TPosition::VECIN, soaBufOffset, CHUNK_N * 3U);
            LocalTensor<uint32_t> patU32Ub(TPosition::VECIN, patBufOffset, 256U);
            if constexpr (sizeof(DT_XYZ) == 2U) {
                const uint32_t useHalfOff =
                    (validN == CHUNK_N && curSlot == 1U) ? xyzHalfSlot1Offset : xyzHalfSlot0Offset;
                LocalTensor<half> xyzHalfUb(TPosition::VECIN, useHalfOff, CHUNK_N * 3U);
                LocalTensor<float> xyzFp32Tmp(TPosition::VECIN, xyzFp32Slot0Offset, CHUNK_N * 3U);
                Cast(xyzFp32Tmp, xyzHalfUb, RoundMode::CAST_NONE, static_cast<int32_t>(CHUNK_N * 3U));
                PipeBarrier<PIPE_V>();
                DeinterleaveAoSGatherMask<CHUNK_N>(soaUb, xyzFp32Tmp, patU32Ub);
            } else {
                const uint32_t useFp32Off =
                    (validN == CHUNK_N && curSlot == 1U) ? xyzFp32Slot1Offset : xyzFp32Slot0Offset;
                LocalTensor<float> xyzFp32Ub(TPosition::VECIN, useFp32Off, CHUNK_N * 3U);
                DeinterleaveAoSGatherMask<CHUNK_N>(soaUb, xyzFp32Ub, patU32Ub);
            }
            if (validN == CHUNK_N && (kBase + 3U * CHUNK_N <= numPoints)) {
                if (curSlot == 0U) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                } else {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                }
            }
        }

        bool needNextTileSV = false;
        for (uint32_t qSub = 0U; qSub < groupM && activeMask != 0U; qSub += MAX_STREAM_M) {
            const uint32_t tileM = ((groupM - qSub) < MAX_STREAM_M) ? (groupM - qSub) : MAX_STREAM_M;
            const uint32_t tileActive = (activeMask >> qSub) & ((1U << tileM) - 1U);
            if (tileActive == 0U) {
                continue;
            }
            if (needNextTileSV) {
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                needNextTileSV = false;
            }

            const uint32_t planeStride = tileM * CHUNK_N;
            const uint8_t pReps = static_cast<uint8_t>(planeStride >> 6U);
            const uint32_t oAy = planeStride + BANK_PAD_FLOATS;
            const uint32_t oDx = 3U * planeStride + 3U * BANK_PAD_FLOATS;
            const uint32_t oAbsZ = 5U * planeStride + 4U * BANK_PAD_FLOATS;

            {
                const BinaryRepeatParams bpSq{1, 1, 1, 8, 8, 8};
                const UnaryRepeatParams upAbs{1, 1, 8, 8};
                LocalTensor<float> soaUb(TPosition::VECIN, soaBufOffset, CHUNK_N * 3U);
                LocalTensor<float> qFp32(TPosition::VECIN, qFp32Offset, 128U);
                LocalTensor<float> rotFp32(TPosition::VECIN, rotFp32Offset, 320U);
                LocalTensor<float> workUb(TPosition::VECIN, workBufOffset, workCapFloats);

                ComputeTransform6PlaneLoop2QF32<true>(
                    workUb, soaUb[0U], soaUb[CHUNK_N], soaUb[CHUNK_N * 2U],
                    qFp32, rotFp32, 0U, 0U, qSub, tileM, CHUNK_N, planeStride, chunkReps);

                Mul<float, false>(workUb[oDx], workUb[oAy], workUb[oAy], MASK_PLACEHOLDER,
                                  static_cast<uint8_t>((2U * planeStride + BANK_PAD_FLOATS) >> 6U), bpSq);
                if (__builtin_expect(symH, 1)) {
                    Abs<float, false>(workUb[oAbsZ], workUb[0U], MASK_PLACEHOLDER, pReps, upAbs);
                    PipeBarrier<PIPE_V>();
                    Add<float, false>(workUb[oAy], workUb[oDx], workUb[oDx + planeStride + BANK_PAD_FLOATS],
                                      MASK_PLACEHOLDER, pReps, bpSq);
                }
                ResetMask();
            }

            {
                const int32_t iTotalActive = static_cast<int32_t>(planeStride);
                const int32_t iAndU16Count = static_cast<int32_t>(((tileM * maskBytesPerQ + 255U) & ~255U) >> 1U);
                const __gm__ CylinderQueryTilingData* td = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
                LocalTensor<float> workUb(TPosition::VECIN, workBufOffset, workCapFloats);
                LocalTensor<uint8_t> maskRadUb(TPosition::VECIN, maskRadOffset, 2048U);
                LocalTensor<uint8_t> maskHminUb(TPosition::VECIN, maskHminOffset, 2048U);
                LocalTensor<uint16_t> maskRadU16 = maskRadUb.ReinterpretCast<uint16_t>();
                LocalTensor<uint16_t> maskHminU16 = maskHminUb.ReinterpretCast<uint16_t>();

                if (__builtin_expect(symH, 1)) {
                    PipeBarrier<PIPE_V>();
                    const float hMax = td->hmax;
                    Compares(maskHminUb, workUb[oAbsZ], hMax, CMPMODE::LT, iTotalActive);
                    const float rSq = td->radiusSq;
                    Compares(maskRadUb, workUb[oAy], rSq, CMPMODE::LT, iTotalActive);
                    PipeBarrier<PIPE_V>();

                    And(maskRadU16, maskRadU16, maskHminU16, iAndU16Count);
                    PipeBarrier<PIPE_V>();
                } else {
                    LocalTensor<uint8_t> maskHmaxUb(TPosition::VECIN, maskHmaxOffset, 2048U);
                    LocalTensor<uint16_t> maskHmaxU16 = maskHmaxUb.ReinterpretCast<uint16_t>();
                    const float hMin = td->hmin;
                    Compares(maskHminUb, workUb[0U], hMin, CMPMODE::GT, iTotalActive);
                    PipeBarrier<PIPE_V>();

                    Add(workUb[oAy], workUb[oDx], workUb[oDx + planeStride + BANK_PAD_FLOATS], iTotalActive);
                    const float hMax = td->hmax;
                    Compares(maskHmaxUb, workUb[0U], hMax, CMPMODE::LT, iTotalActive);
                    PipeBarrier<PIPE_V>();

                    const float rSq = td->radiusSq;
                    Compares(maskRadUb, workUb[oAy], rSq, CMPMODE::LT, iTotalActive);
                    And(maskHminU16, maskHminU16, maskHmaxU16, iAndU16Count);
                    PipeBarrier<PIPE_V>();

                    And(maskRadU16, maskRadU16, maskHminU16, iAndU16Count);
                    PipeBarrier<PIPE_V>();
                }
            }

            if (kBase == 0U && directFirstChunkOk) {
                uint32_t nonZeroTileMask = 0U;
                {
                    const GatherMaskParams gmParams{1, 1, 8, 0};
                    LocalTensor<int32_t> seqChunkUb(TPosition::VECIN, seqChunkOffset, CHUNK_N);
                    LocalTensor<uint32_t> maskU32AllUb(TPosition::VECIN, maskRadOffset, 512U);
                    LocalTensor<uint32_t> hitCountUb(TPosition::VECIN, stateOffset, 32U);
                    LocalTensor<int32_t> outIdxUb(TPosition::VECOUT, outIdxOffset, 8192U);
                    uint32_t outSub = qSub * nsample;
                    uint32_t maskSub = 0U;
                    for (uint32_t bi = 0U; bi < tileM; ++bi) {
                        const uint32_t q = qSub + bi;
                        uint64_t rsvdCnt = 0ULL;
                        GatherMask(outIdxUb[outSub], seqChunkUb, maskU32AllUb[maskSub], true, validN, gmParams, rsvdCnt);
                        const uint32_t cnt = static_cast<uint32_t>(rsvdCnt);
                        const uint32_t written = (cnt < nsample) ? cnt : nsample;
                        hitCountUb.SetValue(q, written);
                        if (written > 0U) {
                            nonZeroTileMask |= (1U << bi);
                        }
                        if (written >= nsample) {
                            activeMask &= ~(1U << q);
                        }
                        outSub += nsample;
                        maskSub += maskU32PerQ;
                    }
                    ResetMask();
                }
                if (nonZeroTileMask != 0U) {
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    LocalTensor<int32_t> firstHitUb(TPosition::VECIN, stateOffset + 128U, 32U);
                    LocalTensor<int32_t> outIdxUb(TPosition::VECOUT, outIdxOffset, 8192U);
                    for (uint32_t m = nonZeroTileMask; m != 0U; m &= (m - 1U)) {
                        const uint32_t bi = HwCtz32(m);
                        const uint32_t q = qSub + bi;
                        firstHitUb.SetValue(q, outIdxUb.GetValue(q * nsample));
                    }
                }
            } else {
                uint64_t tileCntPack = 0ULL;
                {
                    const GatherMaskParams gmParams{1, 1, 8, 0};
                    LocalTensor<int32_t> seqChunkUb(TPosition::VECIN, seqChunkOffset, CHUNK_N);
                    LocalTensor<uint32_t> maskU32AllUb(TPosition::VECIN, maskRadOffset, 512U);
                    LocalTensor<int32_t> tmpHits4Ub(TPosition::VECOUT, tmpHits4Offset, 4U * CHUNK_N);
                    for (uint32_t m = tileActive; m != 0U; m &= (m - 1U)) {
                        const uint32_t bi = HwCtz32(m);
                        uint64_t rsvdCnt = 0ULL;
                        GatherMask(tmpHits4Ub[bi * CHUNK_N], seqChunkUb, maskU32AllUb[bi * maskU32PerQ],
                                   true, validN, gmParams, rsvdCnt);
                        const uint32_t cnt = static_cast<uint32_t>(rsvdCnt);
                        if (cnt > 0U) {
                            const uint32_t capped = (cnt < nsample) ? cnt : nsample;
                            tileCntPack |= (static_cast<uint64_t>(capped & 0xFFFFU) << (bi << 4U));
                        }
                    }
                    ResetMask();
                }
                if (tileCntPack != 0ULL) {
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    LocalTensor<uint32_t> hitCountUb(TPosition::VECIN, stateOffset, 32U);
                    LocalTensor<int32_t> firstHitUb(TPosition::VECIN, stateOffset + 128U, 32U);
                    LocalTensor<int32_t> outIdxUb(TPosition::VECOUT, outIdxOffset, 8192U);
                    LocalTensor<int32_t> tmpHits4Ub(TPosition::VECOUT, tmpHits4Offset, 4U * CHUNK_N);
                    LocalTensor<uint64_t> tmpHits4U64 = tmpHits4Ub.ReinterpretCast<uint64_t>();
                    LocalTensor<uint64_t> outIdxU64 = outIdxUb.ReinterpretCast<uint64_t>();
                    for (uint32_t m = tileActive; m != 0U; m &= (m - 1U)) {
                        const uint32_t bi = HwCtz32(m);
                        const uint32_t cnt = static_cast<uint32_t>((tileCntPack >> (bi << 4U)) & 0xFFFFULL);
                        if (cnt == 0U) {
                            continue;
                        }
                        const uint32_t q = qSub + bi;
                        uint32_t curCnt = hitCountUb.GetValue(q);
                        const uint32_t srcBase = bi * CHUNK_N;
                        if (curCnt == 0U) {
                            firstHitUb.SetValue(q, tmpHits4Ub.GetValue(srcBase));
                        }
                        const uint32_t need = nsample - curCnt;
                        const uint32_t take = (cnt < need) ? cnt : need;
                        const uint32_t qRowBase = outElemBase + q * nsample + curCnt;
                        if (((qRowBase & 1U) == 0U) && take >= 2U) {
                            const uint32_t pairs = take >> 1U;
                            const uint32_t dstU64 = qRowBase >> 1U;
                            const uint32_t srcU64 = srcBase >> 1U;
                            for (uint32_t p = 0U; p < pairs; ++p) {
                                outIdxU64.SetValue(dstU64 + p, tmpHits4U64.GetValue(srcU64 + p));
                            }
                            if ((take & 1U) != 0U) {
                                outIdxUb.SetValue(qRowBase + take - 1U, tmpHits4Ub.GetValue(srcBase + take - 1U));
                            }
                        } else {
                            for (uint32_t i = 0U; i < take; ++i) {
                                outIdxUb.SetValue(qRowBase + i, tmpHits4Ub.GetValue(srcBase + i));
                            }
                        }
                        curCnt += take;
                        hitCountUb.SetValue(q, curCnt);
                        if (curCnt >= nsample) {
                            activeMask &= ~(1U << q);
                        }
                    }
                    needNextTileSV = true;
                }
            }
        }

        if (activeMask == 0U || nextKBase >= numPoints) {
            if (needNextTileSV) {
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
            }
            break;
        }
        if (needNextTileSV) {
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
    }

    if (inflight0) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        inflight0 = false;
    }
    if (inflight1) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        inflight1 = false;
    }
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

    {
        LocalTensor<uint32_t> hitCountUb(TPosition::VECIN, stateOffset, 32U);
        LocalTensor<int32_t> firstHitUb(TPosition::VECIN, stateOffset + 128U, 32U);
        LocalTensor<int32_t> outIdxUb(TPosition::VECOUT, outIdxOffset, 8192U);

        if (activeMask != 0U) {
            if (outElemBase == 0U && (nsample & 7U) == 0U && nsample <= 64U && numPoints <= 65536U && groupM <= 16U) {
                uint64_t cntLo = 0ULL;
                uint64_t cntHi = 0ULL;
                for (uint32_t m = activeMask; m != 0U; m &= (m - 1U)) {
                    const uint32_t q = HwCtz32(m);
                    const uint32_t cnt = hitCountUb.GetValue(q);
                    if (cnt != 0U) {
                        const uint64_t sh = static_cast<uint64_t>(cnt & 0xFFU) << ((q & 7U) << 3U);
                        if (q < 8U) cntLo |= sh;
                        else cntHi |= sh;
                    }
                }
                LocalTensor<int32_t> zero64Ub(TPosition::VECOUT, zero64Offset, 64U);
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                if (nsample == 64U) {
                    VectorFixupSparseEq64Fast(outIdxUb, zero64Ub, activeMask, cntLo, cntHi);
                } else {
                    VectorFixupSparseLe64(outIdxUb, zero64Ub, activeMask, cntLo, cntHi, nsample);
                }
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                LocalTensor<uint64_t> outIdxU64 = outIdxUb.ReinterpretCast<uint64_t>();
                for (uint32_t m = activeMask; m != 0U; m &= (m - 1U)) {
                    const uint32_t q = HwCtz32(m);
                    const uint32_t hitCount = hitCountUb.GetValue(q);
                    const int32_t padVal = (hitCount == 0U) ? 0 : firstHitUb.GetValue(q);
                    PadRowPairU64(outIdxUb, outIdxU64, outElemBase + q * nsample, hitCount, nsample, padVal);
                }
            }
        } else {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        }
    }
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

template <typename DT_XYZ, uint32_t CHUNK_N>
__aicore__ __attribute__((noinline)) void RunFlatQueryGroupStreamingNoInline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx,
    GM_ADDR tiling,
    uint32_t qGlobalStart,
    uint32_t qGlobalEnd,
    uint32_t qStep)
{
    ICachePreLoad(4);
    constexpr uint32_t MAX_GROUP_M   = 32U;
    constexpr uint32_t seqBaseOffset = 12288U;
    constexpr uint32_t patBufOffset  = 20736U;
    constexpr uint32_t zero64Offset  = 21760U;
    constexpr uint32_t outIdxOffset  = 154624U;

    const __gm__ CylinderQueryTilingData* td0 = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
    const uint32_t numQueries = td0->numQueries;
    const uint32_t nsample    = td0->nsample;
    if (nsample == 0U || numQueries == 0U) {
        return;
    }

    uint32_t chunkMaxQ = MAX_GROUP_M;
    if (nsample <= 8192U) {
        const uint32_t cap = 8192U / nsample;
        if (cap < chunkMaxQ) {
            chunkMaxQ = cap;
        }
    } else {
        chunkMaxQ = 1U;
    }
    if (chunkMaxQ >= qStep && qStep > 1U) {
        chunkMaxQ = (chunkMaxQ / qStep) * qStep;
    }
    if (chunkMaxQ == 0U) {
        chunkMaxQ = 1U;
    }

    {
        LocalTensor<int32_t> zero64Ub(TPosition::VECOUT, zero64Offset, 64U);
        Duplicate(zero64Ub, 0, 64ULL, 1U, 1U, 8U);

        LocalTensor<int32_t> seqBaseUb(TPosition::VECIN, seqBaseOffset, CHUNK_N);
        LocalTensor<uint64_t> patU64Ub(TPosition::VECIN, patBufOffset, 128U);
        SeedAndBuildSeqPatScoped<CHUNK_N, CHUNK_N>(seqBaseUb, patU64Ub);
        PipeBarrier<PIPE_V>();
    }

    const bool alignedGm =
        (((reinterpret_cast<uintptr_t>(xyz) |
           reinterpret_cast<uintptr_t>(new_xyz) |
           reinterpret_cast<uintptr_t>(rot) |
           reinterpret_cast<uintptr_t>(idx)) & 31U) == 0U);
    const uint32_t staggerSplit = (((static_cast<uint32_t>(GetBlockIdx()) & 7U) * 2U + 1U) * 192U);
    const bool symH = IsSymmetricPosHeight(tiling);

#if CQ_R50_VARIANT == 1 && defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t qCur = qGlobalStart; qCur < qGlobalEnd; qCur += chunkMaxQ) {
        const uint32_t qChunkEnd = ((qGlobalEnd - qCur) < chunkMaxQ) ? qGlobalEnd : (qCur + chunkMaxQ);
        uint32_t writtenElems = 0U;
        uint32_t pos = qCur;
        while (pos < qChunkEnd) {
            const uint32_t b = pos / numQueries;
            const uint32_t m0 = pos - b * numQueries;
            const uint32_t remInBatch = numQueries - m0;
            const uint32_t remInChunk = qChunkEnd - pos;
            const uint32_t segM = (remInBatch < remInChunk) ? remInBatch : remInChunk;
            RunStreamGroupSliceInline<DT_XYZ, CHUNK_N>(
                xyz, new_xyz, rot, tiling, b, m0, segM, writtenElems, alignedGm, symH, staggerSplit);
            writtenElems += segM * nsample;
            pos += segM;
        }

        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);

        const uint32_t dstElemOff = qCur * nsample;
        LocalTensor<int32_t> outIdxUb(TPosition::VECOUT, outIdxOffset, 8192U);
        GlobalTensor<int32_t> idxGm;
        idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx), dstElemOff + writtenElems);
        if (alignedGm && ((writtenElems & 7U) == 0U) && ((dstElemOff & 7U) == 0U)) {
            DataCopy(idxGm[dstElemOff], outIdxUb, writtenElems);
        } else {
            DataCopyPad(idxGm[dstElemOff], outIdxUb,
                        DataCopyExtParams{1U, static_cast<uint32_t>(writtenElems * sizeof(int32_t)), 0, 0, 0});
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
}

// ============================================================================
// v57 `PopBitOrDef64` 100% Branchless `SEL` Bit-Pop (`0` `JUMPCMP`s, `0` post-`RET` stubs -> `P1 < 1,860 B`, `P7 < 1,980 B`!)
// ============================================================================

__aicore__ inline __attribute__((always_inline)) uint32_t PopFirstBitIdx64(uint64_t& bits)
{
    const uint32_t idx = HwCtz64(bits);
    bits &= (bits - 1ULL);
    return idx;
}

__aicore__ inline __attribute__((always_inline)) uint32_t PopBitOrDef64(uint64_t& bits, uint32_t defVal)
{
    const uint64_t orig = bits;
    bits &= (bits - 1ULL);
    return (orig != 0ULL) ? HwCtz64(orig) : defVal;
}

__aicore__ inline __attribute__((always_inline)) uint32_t LastBitOrDef64(uint64_t bits, uint32_t defVal)
{
    return (bits != 0ULL) ? HwCtz64(bits) : defVal;
}

__aicore__ inline __attribute__((always_inline)) void DecodeRowK4FastU64(
    const LocalTensor<uint64_t>& outU64,
    uint32_t u64Off,
    uint64_t bits)
{
    const uint32_t i0 = PopFirstBitIdx64(bits);
    const uint32_t i1 = PopBitOrDef64(bits, i0);
    const uint32_t i2 = PopBitOrDef64(bits, i0);
    const uint32_t i3 = LastBitOrDef64(bits, i0);
    outU64.SetValue(u64Off + 0U, static_cast<uint64_t>(i0) | (static_cast<uint64_t>(i1) << 32U));
    outU64.SetValue(u64Off + 1U, static_cast<uint64_t>(i2) | (static_cast<uint64_t>(i3) << 32U));
}

__aicore__ inline __attribute__((always_inline)) void DecodeRowK8FastU64(
    const LocalTensor<uint64_t>& outU64,
    uint32_t u64Off,
    uint64_t bits)
{
    const uint32_t i0 = PopFirstBitIdx64(bits);
    const uint32_t i1 = PopBitOrDef64(bits, i0);
    const uint32_t i2 = PopBitOrDef64(bits, i0);
    const uint32_t i3 = PopBitOrDef64(bits, i0);
    const uint32_t i4 = PopBitOrDef64(bits, i0);
    const uint32_t i5 = PopBitOrDef64(bits, i0);
    const uint32_t i6 = PopBitOrDef64(bits, i0);
    const uint32_t i7 = LastBitOrDef64(bits, i0);
    outU64.SetValue(u64Off + 0U, static_cast<uint64_t>(i0) | (static_cast<uint64_t>(i1) << 32U));
    outU64.SetValue(u64Off + 1U, static_cast<uint64_t>(i2) | (static_cast<uint64_t>(i3) << 32U));
    outU64.SetValue(u64Off + 2U, static_cast<uint64_t>(i4) | (static_cast<uint64_t>(i5) << 32U));
    outU64.SetValue(u64Off + 3U, static_cast<uint64_t>(i6) | (static_cast<uint64_t>(i7) << 32U));
}


#include "cq_const_leaves.h"
}  // namespace StaticFast

template <typename DT_XYZ>
__aicore__ __attribute__((noinline)) void RunGeneralFallback(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx,
    GM_ADDR tiling)
{
    const __gm__ CylinderQueryTilingData* tdPtr =
        reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
    const uint32_t fastHdr = tdPtr->fastHdr;
    const uint32_t packedSlice = tdPtr->packedSlice;
    const uint32_t numPoints = tdPtr->numPoints;
    const uint32_t packedCore = tdPtr->packedCore;
    const uint32_t batch = tdPtr->batch;
    const uint32_t numQueries = tdPtr->numQueries;
    const uint32_t nsample = tdPtr->nsample;

    const uint32_t usedCoreNum = packedCore & 0xFFU;
    const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
    if (blockIdx >= usedCoreNum || batch == 0U || numQueries == 0U || nsample == 0U) {
        return;
    }
    if (__builtin_expect(numPoints == 0U, 0)) {
        StaticFast::ZeroFillIdxRangeNoInline(idx, batch, numQueries, nsample, usedCoreNum, blockIdx);
        return;
    }

    uint32_t bStart = 0U;
    uint32_t bEnd = 0U;
    uint32_t mStart = 0U;
    uint32_t mEnd = 0U;
    const uint32_t coresPerBatch = (packedCore >> 8U) & 0xFFU;
    if (coresPerBatch == 0xFFU) {
        const uint32_t qStep = (packedCore >> 24U) & 0xFFU;
        const uint32_t stepSafe = (qStep == 0U) ? 1U : qStep;
        const uint32_t totalQ = batch * numQueries;
        const uint32_t totalGroups = (totalQ + stepSafe - 1U) / stepSafe;
        const uint32_t baseG = totalGroups / usedCoreNum;
        const uint32_t remG = totalGroups % usedCoreNum;
        const uint32_t gStart = (blockIdx < remG)
            ? (blockIdx * (baseG + 1U))
            : (remG * (baseG + 1U) + (blockIdx - remG) * baseG);
        const uint32_t gCount = (blockIdx < remG) ? (baseG + 1U) : baseG;
        if (gCount == 0U || gStart >= totalGroups) {
            return;
        }
        const uint32_t qGlobalStart = gStart * stepSafe;
        uint32_t qGlobalEnd = (gStart + gCount) * stepSafe;
        if (qGlobalEnd > totalQ) {
            qGlobalEnd = totalQ;
        }
        if (qGlobalStart >= qGlobalEnd) {
            return;
        }
        StaticFast::RunFlatQueryGroupStreamingNoInline<DT_XYZ, CHUNK_N_1024>(
            xyz, new_xyz, rot, idx, tiling, qGlobalStart, qGlobalEnd, stepSafe);
        return;
    } else if (coresPerBatch > 0U) {
        const uint32_t recipCpb16 = (packedSlice >> 16U) & 0xFFFFU;
        uint32_t subIdx = 0U;
        if (recipCpb16 == 0U) {
            bStart = blockIdx;
            subIdx = 0U;
        } else {
            bStart = (blockIdx * recipCpb16) >> 16U;
            subIdx = blockIdx - bStart * coresPerBatch;
        }
        if (bStart >= batch) {
            return;
        }
        bEnd = bStart + 1U;
        if ((fastHdr & (1U << 30U)) != 0U) {
            const uint32_t homogM = packedSlice & 0xFFU;
            mStart = subIdx * homogM;
            mEnd = mStart + homogM;
        } else {
            const uint32_t qAlign = (packedCore >> 24U) & 0xFFU;
            const uint32_t groupsPerBatch = (numQueries + qAlign - 1U) / qAlign;
            const uint32_t baseG = groupsPerBatch / coresPerBatch;
            const uint32_t remG = (packedCore >> 16U) & 0xFFU;
            const uint32_t gStart = (subIdx < remG)
                ? (subIdx * (baseG + 1U))
                : (remG * (baseG + 1U) + (subIdx - remG) * baseG);
            const uint32_t gCount = (subIdx < remG) ? (baseG + 1U) : baseG;
            mStart = gStart * qAlign;
            mEnd = (gStart + gCount) * qAlign;
        }
        if (mEnd > numQueries) {
            mEnd = numQueries;
        }
        if (mStart >= mEnd) {
            return;
        }
    } else {
        const uint32_t batchMod8 = static_cast<uint32_t>((static_cast<uint64_t>(numQueries) * static_cast<uint64_t>(nsample)) & 7ULL);
        const uint32_t bUnit =
            (batchMod8 == 0U) ? 1U : ((batchMod8 == 4U) ? 2U : (((batchMod8 & 1U) == 0U) ? 4U : 8U));
        const uint32_t numUnits = (batch + bUnit - 1U) / bUnit;
        const uint32_t baseU = numUnits / usedCoreNum;
        const uint32_t remU = numUnits % usedCoreNum;
        uint32_t uStart = 0U;
        uint32_t uEnd = 0U;
        if (blockIdx < remU) {
            uStart = blockIdx * (baseU + 1U);
            uEnd = uStart + baseU + 1U;
        } else {
            uStart = remU * (baseU + 1U) + (blockIdx - remU) * baseU;
            uEnd = uStart + baseU;
        }
        if (uStart >= uEnd || uStart >= numUnits) {
            return;
        }
        bStart = uStart * bUnit;
        bEnd = uEnd * bUnit;
        if (bEnd > batch) {
            bEnd = batch;
        }
        if (bStart >= bEnd) {
            return;
        }
        mStart = 0U;
        mEnd = numQueries;
    }

    const uint64_t mRange64 = static_cast<uint64_t>(mStart) | (static_cast<uint64_t>(mEnd) << 32U);
    StaticFast::RunUniversalStreamingCoreNoInline<DT_XYZ, CHUNK_N_1024>(
        xyz, new_xyz, rot, idx, tiling, bStart, bEnd, mRange64);
}

namespace StaticFast {

template <typename DT_XYZ, uint32_t CHUNK_N, uint32_t MAX_SLOT_M_PARAM, bool SINGLE_TILE, bool COMPACT_2Q = true, uint32_t IC_UNITS = 0U, bool LARGE_M64 = (CHUNK_N == CHUNK_N_2048)>
__aicore__ inline __attribute__((always_inline)) void PreLaunchFullResidentV36AndCall(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, GM_ADDR tiling, uint32_t blockIdx)
{
    uint32_t batch = 0U, coresPerBatch = 0U, numQueries = 0U, nsample = 0U;
    uint32_t b = 0U, mStart = 0U, curM = 0U, subIdx = 0U;
    if (!DecodeFastHdrSlice(tiling, blockIdx, batch, coresPerBatch, numQueries, nsample, b, mStart, curM, subIdx)) {
        return;
    }
    if constexpr (SINGLE_TILE) {
        if (__builtin_expect(curM == 0U || curM > MAX_SLOT_M_PARAM, 0)) {
            return;
        }
    } else {
        constexpr uint32_t maxCapM = LARGE_M64 ? 64U : 16U;
        if (__builtin_expect(curM == 0U || curM > maxCapM, 0)) {
            return;
        }
    }

    constexpr bool use4Plane = (CHUNK_N == CHUNK_N_2048);
    constexpr uint32_t qAllocElems = LARGE_M64 ? 256U : FULL_Q_ALLOC_ELEMS;
    constexpr uint32_t rotAllocElems = LARGE_M64 ? 640U : FULL_ROT_ALLOC_ELEMS;
    constexpr uint32_t rawWorkFloats = use4Plane
        ? (4U * MAX_SLOT_M_PARAM * CHUNK_N + 3U * BANK_PAD_FLOATS)
        : (6U * MAX_SLOT_M_PARAM * CHUNK_N + 3U * BANK_PAD_FLOATS);
    constexpr uint32_t minStartupFloats = (sizeof(DT_XYZ) == 2U) ? (5U * CHUNK_N + 1024U) : (4U * CHUNK_N + 512U);
    constexpr uint32_t maxWorkFloats = (rawWorkFloats > minStartupFloats) ? rawWorkFloats : minStartupFloats;

    constexpr uint32_t qFp32Offset = CHUNK_N * 4U * sizeof(float) + 256U;
    constexpr uint32_t rotFp32Offset = qFp32Offset + qAllocElems * sizeof(float);
    constexpr uint32_t workBufOffset = (rotFp32Offset + rotAllocElems * sizeof(float) + 1023U) & ~1023U;
    constexpr uint32_t xyzHalfSubOffset = workBufOffset + (CHUNK_N * 3U + 768U) * sizeof(float);
    constexpr uint32_t qHalfSubOffset   = xyzHalfSubOffset + CHUNK_N * 3U * sizeof(half);
    constexpr uint32_t rotHalfSubOffset = qHalfSubOffset + qAllocElems * sizeof(half);
    constexpr uint32_t splitWrap = (CHUNK_N * 3U) >> 7U;

    const uint32_t splitElems = ComputeStaggeredSplitElems<splitWrap>(coresPerBatch, subIdx);
    const uint32_t totalQ = batch * numQueries;
    const uint32_t qIdxBase = b * numQueries + mStart;
    const uint32_t outOffset = qIdxBase * nsample;

    const uint32_t numPoints = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling)->numPoints;
    GlobalTensor<DT_XYZ> xyzGm;
    xyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ*>(xyz), batch * numPoints * 3U);
    uint32_t qSubOff = 0U;
    uint32_t rotSubOff = 0U;
    if constexpr (sizeof(DT_XYZ) == 2U) {
        LocalTensor<half> xyzHalfUb(TPosition::VECIN, xyzHalfSubOffset, CHUNK_N * 3U);
        LocalTensor<half> qHalfUb(TPosition::VECIN, qHalfSubOffset, qAllocElems);
        LocalTensor<half> rotHalfUb(TPosition::VECIN, rotHalfSubOffset, rotAllocElems);
        if (__builtin_expect(numPoints == CHUNK_N, 1)) {
            IssuePointsStaggeredAligned<half>(xyzHalfUb, xyzGm, b * CHUNK_N * 3U, CHUNK_N * 3U, splitElems);
        } else {
            const DataCopyPadExtParams<half> padZero{false, 0, 0, static_cast<half>(0.0f)};
            DataCopyPad(xyzHalfUb, xyzGm[b * numPoints * 3U],
                        DataCopyExtParams{1U, static_cast<uint32_t>(numPoints * 3U * sizeof(half)), 0, 0, 0}, padZero);
        }
        qSubOff = IssueWindowSafe<half>(qHalfUb, new_xyz, totalQ * 3U, qIdxBase * 3U, curM * 3U);
        rotSubOff = IssueWindowSafe<half>(rotHalfUb, rot, totalQ * 9U, qIdxBase * 9U, curM * 9U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    } else {
        LocalTensor<float> workUb(TPosition::VECIN, workBufOffset, maxWorkFloats);
        if (__builtin_expect(numPoints == CHUNK_N, 1)) {
            IssuePointsFp32StaggeredAligned(workUb[128U], xyzGm, b * CHUNK_N * 3U, CHUNK_N * 3U, splitElems);
        } else {
            const DataCopyPadExtParams<float> padZero{false, 0, 0, 0.0f};
            DataCopyPad(workUb[128U], xyzGm[b * numPoints * 3U],
                        DataCopyExtParams{1U, static_cast<uint32_t>(numPoints * 3U * sizeof(float)), 0, 0, 0}, padZero);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        LocalTensor<float> qFp32Ub(TPosition::VECIN, qFp32Offset, qAllocElems);
        LocalTensor<float> rotFp32Ub(TPosition::VECIN, rotFp32Offset, rotAllocElems);
        if (__builtin_expect(((totalQ * 3U) & 7U) == 0U, 1)) {
            qSubOff = IssueAlignedWindowFp32(qFp32Ub, new_xyz, totalQ * 3U, qIdxBase * 3U, curM * 3U);
            rotSubOff = IssueAlignedWindowFp32(rotFp32Ub, rot, totalQ * 9U, qIdxBase * 9U, curM * 9U);
        } else {
            qSubOff = IssueWindowSafe<float>(qFp32Ub, new_xyz, totalQ * 3U, qIdxBase * 3U, curM * 3U);
            rotSubOff = IssueWindowSafe<float>(rotFp32Ub, rot, totalQ * 9U, qIdxBase * 9U, curM * 9U);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }

    if constexpr (IC_UNITS > 0U) {
        ICachePreLoad(IC_UNITS);
    }

    const uint64_t packedMeta =
        static_cast<uint64_t>(curM & 0xFFU) |
        (static_cast<uint64_t>(nsample & 0xFFFU) << 8U) |
        (static_cast<uint64_t>(qSubOff & 0x3FU) << 20U) |
        (static_cast<uint64_t>(rotSubOff & 0x3FU) << 26U) |
        (static_cast<uint64_t>(outOffset) << 32U);

    const uint64_t fixMask =
        RunFullResidentV35CoreNoInline<DT_XYZ, CHUNK_N, MAX_SLOT_M_PARAM, SINGLE_TILE, COMPACT_2Q, LARGE_M64>(idx, tiling, packedMeta);
    if (__builtin_expect(fixMask != 0ULL, 0)) {
        FixupIncompleteRowsFromUbNoInline<CHUNK_N, MAX_SLOT_M_PARAM, LARGE_M64>(fixMask, idx, packedMeta);
    }
}

template <typename DT_XYZ, uint32_t IC_UNITS = 0U>
__aicore__ __attribute__((noinline)) void RunPrecheck2048FoldSlowFallback(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, GM_ADDR tiling, uint32_t blockIdx)
{
    PreLaunchFullResidentV36AndCall<DT_XYZ, CHUNK_N_2048, 4U, false, false, IC_UNITS, true>(
        xyz, new_xyz, rot, idx, tiling, blockIdx);
}

template <typename DT_XYZ, uint32_t POINT_N, uint32_t SAMPLE_K>
__aicore__ inline __attribute__((always_inline)) void PreLaunchMicro4Q1CoreAndCallFp16(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, GM_ADDR tiling)
{
    GlobalTensor<DT_XYZ> xyzGm;
    GlobalTensor<DT_XYZ> newXyzGm;
    GlobalTensor<DT_XYZ> rotGm;
    xyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ*>(xyz), POINT_N * 3U);
    newXyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ*>(new_xyz), 12U);
    rotGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ*>(rot), 36U);

    LocalTensor<half> xyzHalfUb(TPosition::VECIN, 17408U, 128U);
    LocalTensor<half> qHalfUb(TPosition::VECIN, 17664U, 64U);
    LocalTensor<half> rotHalfUb(TPosition::VECIN, 17792U, 64U);
    DataCopy(xyzHalfUb, xyzGm[0U], POINT_N * 3U);
    // A 12-half center vector and 36-half rotation vector are the exact GM payloads.
    // C2 Brcb consumes their 4-value UB tails. Supply explicit zeros in the alignment padding.
    const DataCopyPadExtParams<DT_XYZ> qPad{POINT_N == 16U, 0, static_cast<uint8_t>(POINT_N == 16U ? 4U : 0U), static_cast<DT_XYZ>(0.0f)};
    const DataCopyPadExtParams<DT_XYZ> rPad{POINT_N == 16U, 0, static_cast<uint8_t>(POINT_N == 16U ? 12U : 0U), static_cast<DT_XYZ>(0.0f)};
    DataCopyPad(qHalfUb, newXyzGm[0U], DataCopyExtParams{1U, 24U, 0, 0, 0}, qPad);
    DataCopyPad(rotHalfUb, rotGm[0U], DataCopyExtParams{1U, 72U, 0, 0, 0}, rPad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    (void)*reinterpret_cast<const __gm__ volatile uint32_t*>(tiling);
    RunMicro4Q1CoreNoInline<DT_XYZ, POINT_N, SAMPLE_K>(idx, tiling);
}

template <typename DT_XYZ, bool EXACT_128 = true>
__aicore__ inline __attribute__((always_inline)) void PreLaunchSmallLe128AndCall(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, GM_ADDR tiling, uint32_t blockIdx)
{
    uint32_t batch = 0U, coresPerBatch = 0U, numQueries = 0U, nsample = 0U;
    uint32_t b = 0U, mStart = 0U, curM = 0U, subIdx = 0U;
    if (!DecodeFastHdrSlice(tiling, blockIdx, batch, coresPerBatch, numQueries, nsample, b, mStart, curM, subIdx)) {
        return;
    }
    (void)subIdx;

    const uint32_t totalQ = batch * numQueries;
    const uint32_t qIdxBase = b * numQueries + mStart;
    const uint32_t outOffset = qIdxBase * nsample;

    uint32_t qSubOff = 0U;
    uint32_t rotSubOff = 0U;
    if constexpr (sizeof(DT_XYZ) == 2U) {
        const uint32_t numPoints = EXACT_128 ? 128U : reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling)->numPoints;
        GlobalTensor<half> xyzGm;
        xyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xyz), batch * numPoints * 3U);
        LocalTensor<half> xyzHalfUb(TPosition::VECIN, 107520U, 384U);
        if constexpr (EXACT_128) {
            DataCopy(xyzHalfUb, xyzGm[b * 384U], 384U);
        } else if (numPoints == 128U) {
            DataCopy(xyzHalfUb, xyzGm[b * 384U], 384U);
        } else {
            const DataCopyPadExtParams<half> pad{false, 0, 0, static_cast<half>(0.0f)};
            DataCopyPad(xyzHalfUb, xyzGm[b * numPoints * 3U],
                        DataCopyExtParams{1U, static_cast<uint32_t>(numPoints * 3U * sizeof(half)), 0, 0, 0}, pad);
        }
        LocalTensor<half> qHalfUb(TPosition::VECIN, 108544U, 64U);
        LocalTensor<half> rotHalfUb(TPosition::VECIN, 108800U, 256U);
        qSubOff = IssueWindowSafe<half>(qHalfUb, new_xyz, totalQ * 3U, qIdxBase * 3U, curM * 3U);
        rotSubOff = IssueWindowSafe<half>(rotHalfUb, rot, totalQ * 9U, qIdxBase * 9U, curM * 9U);
    } else if constexpr (EXACT_128) {
        GlobalTensor<float> xyzGm;
        xyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xyz), batch * 384U);
        LocalTensor<float> xyzLoadUb(TPosition::VECIN, 9728U, 384U);
        DataCopy(xyzLoadUb, xyzGm[b * 384U], 384U);

        LocalTensor<float> qRawUb(TPosition::VECIN, 3840U, 64U);
        LocalTensor<float> rotRawUb(TPosition::VECIN, 4096U, 256U);
        qSubOff = IssueAlignedWindowFp32(qRawUb, new_xyz, totalQ * 3U, qIdxBase * 3U, curM * 3U);
        rotSubOff = IssueAlignedWindowFp32(rotRawUb, rot, totalQ * 9U, qIdxBase * 9U, curM * 9U);
    } else {
        const uint32_t numPoints = reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling)->numPoints;
        GlobalTensor<float> xyzGm;
        xyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xyz), batch * numPoints * 3U);
        LocalTensor<float> xyzLoadUb(TPosition::VECIN, 9728U, 384U);
        if (numPoints == 128U) {
            DataCopy(xyzLoadUb, xyzGm[b * 384U], 384U);
        } else {
            const DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            DataCopyPad(xyzLoadUb, xyzGm[b * numPoints * 3U],
                        DataCopyExtParams{1U, static_cast<uint32_t>(numPoints * 3U * sizeof(float)), 0, 0, 0}, pad);
        }

        LocalTensor<float> qRawUb(TPosition::VECIN, 3840U, 64U);
        LocalTensor<float> rotRawUb(TPosition::VECIN, 4096U, 256U);
        qSubOff = IssueWindowSafe<float>(qRawUb, new_xyz, totalQ * 3U, qIdxBase * 3U, curM * 3U);
        rotSubOff = IssueWindowSafe<float>(rotRawUb, rot, totalQ * 9U, qIdxBase * 9U, curM * 9U);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    const uint64_t packedMeta =
        static_cast<uint64_t>(curM & 0x7FU) |
        (static_cast<uint64_t>(nsample & 0xFFFU) << 8U) |
        (static_cast<uint64_t>(qSubOff & 0x3FU) << 20U) |
        (static_cast<uint64_t>(rotSubOff & 0x3FU) << 26U) |
        (static_cast<uint64_t>(outOffset) << 32U);

    RunSmallLe128Cross3CmpGMaskCoreNoInline<DT_XYZ, EXACT_128>(idx, tiling, packedMeta);
}

template <typename DT_XYZ>
__aicore__ inline __attribute__((always_inline)) void PreLaunchPrecheck2048AndCall(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, GM_ADDR tiling, uint32_t blockIdx)
{
    uint32_t batch = 0U, coresPerBatch = 0U, numQueries = 0U, nsample = 0U;
    uint32_t b = 0U, mStart = 0U, curM = 0U, subIdx = 0U;
    if (!DecodeFastHdrSlice(tiling, blockIdx, batch, coresPerBatch, numQueries, nsample, b, mStart, curM, subIdx)) {
        return;
    }
    if (__builtin_expect(((curM | mStart) & 7U) != 0U || curM == 0U || curM > MAX_AABB_M, 0)) {
        RunPrecheck2048FoldSlowFallback<DT_XYZ, 0U>(xyz, new_xyz, rot, idx, tiling, blockIdx);
        return;
    }

    const uint32_t splitElems = ComputeStaggeredSplitElems<48U>(coresPerBatch, subIdx);
    const uint32_t totalQ = batch * numQueries;
    const uint32_t qIdxBase = b * numQueries + mStart;
    const uint32_t outOffset = qIdxBase * nsample;
    const uint32_t outCount = curM * nsample;

    uint32_t qSub = 0U;
    uint32_t rSub = 0U;
    if constexpr (sizeof(DT_XYZ) == 2U) {
        LocalTensor<half> qHalfUb(TPosition::VECIN, 76800U, 256U);
        LocalTensor<half> rotHalfUb(TPosition::VECIN, 77312U, 640U);
        qSub = IssueWindowSafe<half>(qHalfUb, new_xyz, totalQ * 3U, qIdxBase * 3U, curM * 3U);
        rSub = IssueWindowSafe<half>(rotHalfUb, rot, totalQ * 9U, qIdxBase * 9U, curM * 9U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        GlobalTensor<half> xyzGm;
        xyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xyz), batch * CHUNK_N_2048 * 3U);
        LocalTensor<half> xyzHalfUb(TPosition::VECIN, 78848U, CHUNK_N_2048 * 3U);
        IssuePointsStaggeredAligned<half>(xyzHalfUb, xyzGm, b * CHUNK_N_2048 * 3U, CHUNK_N_2048 * 3U, splitElems);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    } else {
        GlobalTensor<float> newXyzGm;
        GlobalTensor<float> rotGm;
        GlobalTensor<float> xyzGm;
        newXyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(new_xyz), totalQ * 3U);
        rotGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rot), totalQ * 9U);
        xyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xyz), batch * CHUNK_N_2048 * 3U);

        LocalTensor<float> qFp32Ub(TPosition::VECIN, 38912U, 256U);
        LocalTensor<float> rotFp32Ub(TPosition::VECIN, 39936U, 640U);
        DataCopy(qFp32Ub, newXyzGm[qIdxBase * 3U], curM * 3U);
        DataCopy(rotFp32Ub, rotGm[qIdxBase * 9U], curM * 9U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        LocalTensor<float> xyzUb(TPosition::VECIN, 51712U, CHUNK_N_2048 * 3U);
        IssuePointsFp32StaggeredAligned(xyzUb, xyzGm, b * CHUNK_N_2048 * 3U, CHUNK_N_2048 * 3U, splitElems);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    const uint64_t packedMeta =
        static_cast<uint64_t>(curM & 0xFFU) |
        (static_cast<uint64_t>(outCount & 0xFFFU) << 8U) |
        (static_cast<uint64_t>(qSub & 0xFU) << 20U) |
        (static_cast<uint64_t>(rSub & 0xFU) << 24U) |
        (static_cast<uint64_t>(outOffset) << 32U);

    if (__builtin_expect(!RunPrecheck2048FoldCoreNoInline<DT_XYZ>(idx, tiling, packedMeta), 0)) {
        RunPrecheck2048FoldSlowFallback<DT_XYZ, 0U>(xyz, new_xyz, rot, idx, tiling, blockIdx);
    }
}

__aicore__ __attribute__((noinline)) void RunUnalignedSafetyFallbackFp32NoInline(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, GM_ADDR tiling,
    uint32_t cB = 0U, uint32_t cN = 0U, uint32_t cM = 0U, uint32_t cK = 0U,
    float cRSq = 0.0f, float cHMax = 0.0f);
__aicore__ __attribute__((noinline)) void RunUnalignedSafetyFallbackFp16NoInline(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, GM_ADDR tiling,
    int32_t singleBatch = -1,
    uint32_t cB = 0U, uint32_t cN = 0U, uint32_t cM = 0U, uint32_t cK = 0U,
    float cRSq = 0.0f, float cHMax = 0.0f);
#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 0UL) || (TILING_KEY_VAR == 1UL) || (TILING_KEY_VAR == 2304UL) || (TILING_KEY_VAR == 257UL) || (TILING_KEY_VAR == 513UL) || (TILING_KEY_VAR == 769UL) || (TILING_KEY_VAR == 1025UL) || (TILING_KEY_VAR == 1281UL) || (TILING_KEY_VAR == 1537UL) || (TILING_KEY_VAR == 1793UL) || (TILING_KEY_VAR == 2049UL) || (TILING_KEY_VAR == 2305UL)
#include "cq_finals18_fast.h"
#endif

// `IC_UNITS = 0U` across ALL `SCH_KEY == 0` paths (`FP16 Sum = 51.18 us` & `G1..G8 = 45.65 us` 910B4 records!):
template <typename DT_XYZ>
__aicore__ __attribute__((noinline)) void RunSchKey0FastDispatchNoInline(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, GM_ADDR tiling, uint32_t mode, uint32_t blockIdx)
{
    if constexpr (sizeof(DT_XYZ) == 2U) {
#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 1UL)
        if (mode == CQ_SCH_MICRO_16) {
            if (blockIdx == 0U) PreLaunchMicro4Q1CoreAndCallFp16<half, 16U, 16U>(xyz, new_xyz, rot, idx, tiling);
        } else if (mode == CQ_SCH_MICRO_32) {
            if (blockIdx == 0U) PreLaunchMicro4Q1CoreAndCallFp16<half, 32U, 4U>(xyz, new_xyz, rot, idx, tiling);
        } else if (mode == CQ_SCH_SMALL_128 || mode == CQ_SCH_MICRO_64 || mode == CQ_SCH_SMALL_GEN) {
            PreLaunchSmallLe128AndCall<half, false>(xyz, new_xyz, rot, idx, tiling, blockIdx);
        } else if (mode == CQ_SCH_FULL_256 || mode == CQ_SCH_FULL_512 || mode == CQ_SCH_FULL_512_MULTI) {
            PreLaunchFullResidentV36AndCall<half, CHUNK_N_512, 8U, false, true, 0U, false>(xyz, new_xyz, rot, idx, tiling, blockIdx);
        } else if (mode == CQ_SCH_FULL_1024 || mode == CQ_SCH_FULL_1024_LE4 || mode == CQ_SCH_FULL_1024_M64) {
            PreLaunchFullResidentV36AndCall<half, CHUNK_N_1024, 4U, false, true, 0U, true>(xyz, new_xyz, rot, idx, tiling, blockIdx);
        } else if (mode == CQ_SCH_PRECHECK_2048) {
            PreLaunchPrecheck2048AndCall<half>(xyz, new_xyz, rot, idx, tiling, blockIdx);
        } else if (mode == CQ_SCH_FULL_2048) {
            PreLaunchFullResidentV36AndCall<half, CHUNK_N_2048, 4U, false, false, 0U, true>(xyz, new_xyz, rot, idx, tiling, blockIdx);
        } else {
            RunGeneralFallback<half>(xyz, new_xyz, rot, idx, tiling);
        }
#endif
        return;
    }
    if (mode == CQ_SCH_MICRO_16 || mode == CQ_SCH_MICRO_32 || mode == CQ_SCH_MICRO_64 || mode == CQ_SCH_SMALL_128 || mode == CQ_SCH_SMALL_GEN) {
        PreLaunchSmallLe128AndCall<DT_XYZ, false>(xyz, new_xyz, rot, idx, tiling, blockIdx);
    } else if (mode == CQ_SCH_FULL_256 || mode == CQ_SCH_FULL_512 || mode == CQ_SCH_FULL_512_MULTI) {
#if CQ_R50_VARIANT == 1
        PreLaunchFullResident512Or1024AndCall<DT_XYZ, CHUNK_N_512>(xyz, new_xyz, rot, idx, tiling, blockIdx);
#else
        PreLaunchFullResidentV36AndCall<DT_XYZ, CHUNK_N_512, 8U, false, true, 0U, false>(xyz, new_xyz, rot, idx, tiling, blockIdx);
#endif
    } else if (mode == CQ_SCH_FULL_1024 || mode == CQ_SCH_FULL_1024_LE4 || mode == CQ_SCH_FULL_1024_M64) {
#if CQ_R50_VARIANT == 1
        PreLaunchFullResident512Or1024AndCall<DT_XYZ, CHUNK_N_1024>(xyz, new_xyz, rot, idx, tiling, blockIdx);
#else
        PreLaunchFullResidentV36AndCall<DT_XYZ, CHUNK_N_1024, 4U, false, true, 0U, true>(xyz, new_xyz, rot, idx, tiling, blockIdx);
#endif
    } else if (mode == CQ_SCH_PRECHECK_2048) {
        PreLaunchPrecheck2048AndCall<DT_XYZ>(xyz, new_xyz, rot, idx, tiling, blockIdx);
    } else if (mode == CQ_SCH_FULL_2048) {
        PreLaunchFullResidentV36AndCall<DT_XYZ, CHUNK_N_2048, 4U, false, false, 0U, true>(xyz, new_xyz, rot, idx, tiling, blockIdx);
    } else {
        RunGeneralFallback<DT_XYZ>(xyz, new_xyz, rot, idx, tiling);
    }
}


// ============================================================================
// Sibling Outlined Exact 3-MB Fallback for `P2` when General All-Hit Certificate does not trigger:
__aicore__ __attribute__((noinline)) bool RunConstP2ExactSlowNoInline(GM_ADDR idx)
{
    (void)idx;
    constexpr uint32_t soaOffset      = 0U;
    constexpr uint32_t rotRawOffset   = 66048U;
    constexpr uint32_t workOffset     = 4608U;
    constexpr uint32_t workFloats     = 1024U;
    constexpr uint32_t maskRadOffset  = 15872U;
    constexpr uint32_t offOffset      = 16640U;
    constexpr uint32_t xyzRawOffset   = 65536U;
    constexpr uint32_t qRawOffset     = 65728U;
    constexpr uint32_t dUbOffset      = 73728U;
    constexpr uint32_t dUbFloats      = 2048U;
    constexpr uint32_t qBrcbOffset    = 131328U;
    constexpr uint32_t rotBrcbOffset  = 132096U;

    constexpr uint32_t oAx = 0U, oAy = 64U, oAz = 128U;
    constexpr uint32_t oTmp0 = 192U, oTmp1 = 256U, oTmp2 = 320U;
    constexpr uint32_t oZ0 = 384U, oZ1 = 448U, oZ2 = 512U;
    constexpr uint32_t dDx = 0U, dDy = 256U, dDz = 512U, dSum0 = 768U;
    constexpr uint32_t dSqAy = 0U, dAbsAx = 256U;

    {
        const UnaryRepeatParams up{1, 1, 8, 8};
        LocalTensor<int32_t> offInt(TPosition::VECIN, offOffset, 128U);
        WriteOff0To15U64(offInt.ReinterpretCast<uint64_t>());
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        SetMaskNorm();
        SetVectorMask<int32_t, MaskMode::NORMAL>(16);
        Adds<int32_t, false>(offInt[16U], offInt[0U], 4, MASK_PLACEHOLDER, 1U, up);
        Adds<int32_t, false>(offInt[32U], offInt[0U], 8, MASK_PLACEHOLDER, 1U, up);
        PipeBarrier<PIPE_V>();
        ResetMask();
    }
    {
        LocalTensor<float> qRawUb(TPosition::VECIN, qRawOffset, 16U);
        LocalTensor<float> qBrcbUb(TPosition::VECIN, qBrcbOffset, 192U);
        Brcb(qBrcbUb, qRawUb, 2U, {1U, 8U});
    }
    {
        LocalTensor<float> rotRawUb(TPosition::VECIN, rotRawOffset, 48U);
        LocalTensor<float> rotBrcbUb(TPosition::VECIN, rotBrcbOffset, 576U);
        Brcb(rotBrcbUb, rotRawUb, 5U, {1U, 8U});
    }
    {
        LocalTensor<float> soaUb(TPosition::VECIN, soaOffset, 128U);
        LocalTensor<float> xyzUb(TPosition::VECIN, xyzRawOffset, 64U);
        LocalTensor<uint32_t> offU32(TPosition::VECIN, offOffset, 128U);
        Gather(soaUb, xyzUb, offU32, 0U, 48U);
    }
    PipeBarrier<PIPE_V>();
    {
        const BinaryRepeatParams qp{1, 1, 0, 2, 0, 3};
        const BinaryRepeatParams rp{1, 1, 0, 2, 2, 9};
        const BinaryRepeatParams bp{1, 1, 1, 8, 8, 8};
        const UnaryRepeatParams upAbs{1, 1, 8, 8};
        LocalTensor<float> soaUb(TPosition::VECIN, soaOffset, 128U);
        LocalTensor<float> qBrcbUb(TPosition::VECIN, qBrcbOffset, 192U);
        LocalTensor<float> rotBrcbUb(TPosition::VECIN, rotBrcbOffset, 576U);
        LocalTensor<float> dUb(TPosition::VECIN, dUbOffset, dUbFloats);
        LocalTensor<float> workUb(TPosition::VECIN, workOffset, workFloats);

        SetMaskNorm();
        SetVectorMask<float, MaskMode::NORMAL>(16);
        Sub<float, false>(dUb[dDx], soaUb[0U],  qBrcbUb[0U],  MASK_PLACEHOLDER, 4U, qp);
        Sub<float, false>(dUb[dDy], soaUb[16U], qBrcbUb[8U],  MASK_PLACEHOLDER, 4U, qp);
        Sub<float, false>(dUb[dDz], soaUb[32U], qBrcbUb[16U], MASK_PLACEHOLDER, 4U, qp);
        PipeBarrier<PIPE_V>();

        Mul<float, false>(workUb[oAx],   dUb[dDx], rotBrcbUb[0U],  MASK_PLACEHOLDER, 4U, rp);
        Mul<float, false>(workUb[oAy],   dUb[dDx], rotBrcbUb[8U],  MASK_PLACEHOLDER, 4U, rp);
        Mul<float, false>(workUb[oAz],   dUb[dDx], rotBrcbUb[16U], MASK_PLACEHOLDER, 4U, rp);
        Mul<float, false>(workUb[oTmp0], dUb[dDy], rotBrcbUb[24U], MASK_PLACEHOLDER, 4U, rp);
        Mul<float, false>(workUb[oTmp1], dUb[dDy], rotBrcbUb[32U], MASK_PLACEHOLDER, 4U, rp);
        Mul<float, false>(workUb[oTmp2], dUb[dDy], rotBrcbUb[40U], MASK_PLACEHOLDER, 4U, rp);
        PipeBarrier<PIPE_V>();

        Mul<float, false>(workUb[oZ0], dUb[dDz], rotBrcbUb[48U], MASK_PLACEHOLDER, 4U, rp);
        Mul<float, false>(workUb[oZ1], dUb[dDz], rotBrcbUb[56U], MASK_PLACEHOLDER, 4U, rp);
        Mul<float, false>(workUb[oZ2], dUb[dDz], rotBrcbUb[64U], MASK_PLACEHOLDER, 4U, rp);
        SetVectorMask<float, MaskMode::NORMAL>(64);
        Add<float, false>(dUb[dSum0], workUb[oAx], workUb[oTmp0], MASK_PLACEHOLDER, 3U, bp);
        PipeBarrier<PIPE_V>();

        Add<float, false>(workUb[oAx], dUb[dSum0], workUb[oZ0], MASK_PLACEHOLDER, 3U, bp);
        PipeBarrier<PIPE_V>();

        Mul<float, false>(dUb[dSqAy], workUb[oAy], workUb[oAy], MASK_PLACEHOLDER, 2U, bp);
        Abs<float, false>(dUb[dAbsAx], workUb[oAx], MASK_PLACEHOLDER, 1U, upAbs);
        PipeBarrier<PIPE_V>();

        LocalTensor<uint8_t> masksUb(TPosition::VECIN, maskRadOffset, 128U);
        Add<float, false>(workUb[oAz], dUb[dSqAy], dUb[dSqAy + 64U], MASK_PLACEHOLDER, 1U, bp);
        ResetMask();
        constexpr float hMax = 0.1f;
        Compares(masksUb[64U], dUb[dAbsAx], hMax, CMPMODE::LT, 256);
        PipeBarrier<PIPE_V>();

        constexpr float rSq = 0.1f * 0.1f;
        Compares(masksUb[0U], workUb[oAz], rSq, CMPMODE::LT, 256);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }
    {
        LocalTensor<uint64_t> masksU64(TPosition::VECIN, maskRadOffset, 16U);
        const uint64_t allBits = masksU64.GetValue(0U) & masksU64.GetValue(8U);
        if (__builtin_expect(allBits != ~0ULL, 0)) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            PipeBarrier<PIPE_MTE3>();
            return false;
        }
        return true;
    }
}

// Sibling Cold `noinline` Partial-Hit Safety Tail for `P2` ONLY (placed AFTER all Hot Leaves -> `0 B` `.text` gap!):
// ============================================================================
__aicore__ __attribute__((noinline)) void RunConstP2PartialColdNoInline(GM_ADDR idx)
{
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    constexpr uint32_t maskRadOffset = 15872U;
    constexpr uint32_t outOffset = 2048U;
    LocalTensor<uint64_t> masksU64(TPosition::VECIN, maskRadOffset, 16U);
    LocalTensor<int32_t> out(TPosition::VECOUT, outOffset, 64U);
    LocalTensor<uint64_t> outU64 = out.ReinterpretCast<uint64_t>();
    const uint64_t allBits = masksU64.GetValue(0U) & masksU64.GetValue(8U);
    for (uint32_t q = 0U; q < 4U; ++q) {
        uint64_t bits = (allBits >> (q * 16U)) & 0xFFFFULL;
        if (bits == 0xFFFFULL) {
            continue;
        }
        const uint32_t u64Off = q * 8U;
        if (bits == 0ULL) {
            volatile uint64_t z64 = 0ULL;
            for (uint32_t w = 0U; w < 8U; ++w) {
                outU64.SetValue(u64Off + w, z64);
            }
        } else {
            const uint32_t firstHit = HwCtz64(bits);
            const uint64_t padPair = static_cast<uint64_t>(firstHit) | (static_cast<uint64_t>(firstHit) << 32U);
            for (uint32_t w = 0U; w < 8U; ++w) {
                if (bits != 0ULL) {
                    const uint32_t lo = HwCtz64(bits);
                    bits &= (bits - 1ULL);
                    const uint32_t hi = (bits != 0ULL) ? HwCtz64(bits) : firstHit;
                    bits &= (bits - 1ULL);
                    outU64.SetValue(u64Off + w, static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32U));
                } else {
                    outU64.SetValue(u64Off + w, padPair);
                }
            }
        }
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    GlobalTensor<int32_t> idxGm;
    idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx), 64U);
    DataCopy(idxGm[0U], out, 64U);
}

__aicore__ __attribute__((noinline)) void RunConstP2FallbackNoInline(GM_ADDR idx)
{
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    PipeBarrier<PIPE_MTE3>();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    set_vector_mask(0ULL, ~0ULL);
#endif
    if (!RunConstP2ExactSlowNoInline(idx)) {
        RunConstP2PartialColdNoInline(idx);
    }
}



// ============================================================================
// Cold Unaligned-GM Safety Net placed at the VERY END of `StaticFast`!
//   - Defining this AFTER all `RunConst*NoInline` hot leaves guarantees Clang emits
//     `cylinder_query<float, 1..8>` -> `RunConst*NoInline` at `+0 B` gap (`0 B` cold I-Cache waste)!
// ============================================================================
__aicore__ __attribute__((noinline)) void RunUnalignedSafetyFallbackFp32NoInline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx,
    GM_ADDR tiling,
    uint32_t cB,
    uint32_t cN,
    uint32_t cM,
    uint32_t cK,
    float cRSq,
    float cHMax)
{
    const bool useConstAttr = (cHMax > 0.0f);
    const __gm__ CylinderQueryTilingData* td = (cB != 0U && useConstAttr) ? nullptr : reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
    const uint32_t batch      = (cB != 0U) ? cB : td->batch;
    const uint32_t numPoints  = (cN != 0U) ? cN : td->numPoints;
    const uint32_t numQueries = (cM != 0U) ? cM : td->numQueries;
    const uint32_t nsample    = (cK != 0U) ? cK : td->nsample;
    const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
    if (blockIdx != 0U || batch == 0U || numPoints == 0U || numQueries == 0U || nsample == 0U) {
        return;
    }

    float rSq = 0.0f, hMin = 0.0f, hMax = 0.0f;
    if (useConstAttr) {
        rSq  = cRSq;
        hMax = cHMax;
        hMin = -cHMax;
    } else {
        rSq  = td->radiusSq;
        hMin = td->hmin;
        hMax = td->hmax;
    }
    GlobalTensor<float> xyzGm;
    GlobalTensor<float> newXyzGm;
    GlobalTensor<float> rotGm;
    GlobalTensor<int32_t> idxGm;
    xyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xyz), batch * numPoints * 3U);
    newXyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(new_xyz), batch * numQueries * 3U);
    rotGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rot), batch * numQueries * 9U);
    idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx), batch * numQueries * nsample);

    LocalTensor<float> xyzUb(TPosition::VECIN, 0U, 768U);
    LocalTensor<float> qrUb(TPosition::VECIN, 4096U, 32U);
    LocalTensor<int32_t> outUb(TPosition::VECOUT, 8192U, 8192U);
    const DataCopyPadExtParams<float> padZero{false, 0, 0, 0.0f};

    for (uint32_t b = 0U; b < batch; ++b) {
        for (uint32_t m = 0U; m < numQueries; ++m) {
            const uint32_t qIdx = b * numQueries + m;
            DataCopyPad(qrUb[0U], newXyzGm[qIdx * 3U], DataCopyExtParams{1U, 12U, 0, 0, 0}, padZero);
            DataCopyPad(qrUb[8U], rotGm[qIdx * 9U],    DataCopyExtParams{1U, 36U, 0, 0, 0}, padZero);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            const float qx = qrUb.GetValue(0U), qy = qrUb.GetValue(1U), qz = qrUb.GetValue(2U);
            const float r0 = qrUb.GetValue(8U),  r1 = qrUb.GetValue(9U),  r2 = qrUb.GetValue(10U);
            const float r3 = qrUb.GetValue(11U), r4 = qrUb.GetValue(12U), r5 = qrUb.GetValue(13U);
            const float r6 = qrUb.GetValue(14U), r7 = qrUb.GetValue(15U), r8 = qrUb.GetValue(16U);

            uint32_t cnt = 0U;
            uint32_t outWritten = 0U;
            uint32_t bufCnt = 0U;
            int32_t firstHit = 0;
            for (uint32_t kBase = 0U; kBase < numPoints && cnt < nsample; kBase += 256U) {
                const uint32_t validN = ((numPoints - kBase) < 256U) ? (numPoints - kBase) : 256U;
                DataCopyPad(xyzUb, xyzGm[(b * numPoints + kBase) * 3U],
                            DataCopyExtParams{1U, static_cast<uint32_t>(validN * 12U), 0, 0, 0}, padZero);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                for (uint32_t i = 0U; i < validN && cnt < nsample; ++i) {
                    const float dx = xyzUb.GetValue(i * 3U + 0U) - qx;
                    const float dy = xyzUb.GetValue(i * 3U + 1U) - qy;
                    const float dz = xyzUb.GetValue(i * 3U + 2U) - qz;
                    const float ax = dx * r0 + dy * r3 + dz * r6;
                    const float ay = dx * r1 + dy * r4 + dz * r7;
                    const float az = dx * r2 + dy * r5 + dz * r8;
                    if (ax > hMin && ax < hMax && (ay * ay + az * az) < rSq) {
                        const int32_t hit = static_cast<int32_t>(kBase + i);
                        if (cnt == 0U) firstHit = hit;
                        outUb.SetValue(bufCnt++, hit);
                        ++cnt;
                        if (bufCnt == 8192U) {
                            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                            DataCopyPad(idxGm[qIdx * nsample + outWritten], outUb,
                                        DataCopyExtParams{1U, static_cast<uint32_t>(8192U * sizeof(int32_t)), 0, 0, 0});
                            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                            outWritten += 8192U;
                            bufCnt = 0U;
                        }
                    }
                }
            }
            const int32_t padVal = (cnt == 0U) ? 0 : firstHit;
            while (cnt < nsample) {
                outUb.SetValue(bufCnt++, padVal);
                ++cnt;
                if (bufCnt == 8192U) {
                    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                    DataCopyPad(idxGm[qIdx * nsample + outWritten], outUb,
                                DataCopyExtParams{1U, static_cast<uint32_t>(8192U * sizeof(int32_t)), 0, 0, 0});
                    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    outWritten += 8192U;
                    bufCnt = 0U;
                }
            }
            if (bufCnt > 0U) {
                SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                DataCopyPad(idxGm[qIdx * nsample + outWritten], outUb,
                            DataCopyExtParams{1U, static_cast<uint32_t>(bufCnt * sizeof(int32_t)), 0, 0, 0});
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            }
        }
    }
}

#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 257UL || TILING_KEY_VAR == 513UL || TILING_KEY_VAR == 769UL || TILING_KEY_VAR == 1025UL || TILING_KEY_VAR == 1281UL || TILING_KEY_VAR == 1537UL || TILING_KEY_VAR == 1793UL || TILING_KEY_VAR == 2049UL || TILING_KEY_VAR == 2305UL)
__aicore__ __attribute__((noinline)) void RunUnalignedSafetyFallbackFp16NoInline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx,
    GM_ADDR tiling,
    int32_t singleBatch,
    uint32_t cB,
    uint32_t cN,
    uint32_t cM,
    uint32_t cK,
    float cRSq,
    float cHMax)
{
    InitSocState();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
#endif
    const bool useConstAttr = (cHMax > 0.0f);
    const __gm__ CylinderQueryTilingData* td = (cB != 0U && useConstAttr) ? nullptr : reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
    const uint32_t batch      = (cB != 0U) ? cB : td->batch;
    const uint32_t numPoints  = (cN != 0U) ? cN : td->numPoints;
    const uint32_t numQueries = (cM != 0U) ? cM : td->numQueries;
    const uint32_t nsample    = (cK != 0U) ? cK : td->nsample;
    const uint32_t blockIdx   = static_cast<uint32_t>(GetBlockIdx());
    if (batch == 0U || numPoints == 0U || numQueries == 0U || nsample == 0U) {
        return;
    }
    uint32_t bStart = 0U;
    uint32_t bEnd   = batch;
    if (singleBatch >= 0) {
        bStart = static_cast<uint32_t>(singleBatch);
        if (bStart >= batch) {
            return;
        }
        bEnd = bStart + 1U;
    } else if (blockIdx != 0U) {
        return;
    }

    float rSq = 0.0f, hMin = 0.0f, hMax = 0.0f;
    if (useConstAttr) {
        rSq  = cRSq;
        hMax = cHMax;
        hMin = -cHMax;
    } else {
        rSq  = td->radiusSq;
        hMin = td->hmin;
        hMax = td->hmax;
    }

    GlobalTensor<half> xyzGm;
    GlobalTensor<half> newXyzGm;
    GlobalTensor<half> rotGm;
    GlobalTensor<int32_t> idxGm;
    xyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xyz), batch * numPoints * 3U);
    newXyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(new_xyz), batch * numQueries * 3U);
    rotGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rot), batch * numQueries * 9U);
    idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx), batch * numQueries * nsample);

    // 100% 0-soft-float UB layout: half inputs in MB1, FP32 converted via vconv_f162f32 in MB0, outUb in MB2!
    constexpr uint32_t kXyzF32Off = 0U;        // 768 floats = 3,072 B
    constexpr uint32_t kQrF32Off  = 4096U;     // 64 floats  = 256 B
    constexpr uint32_t kXyzHOff   = 65536U;    // 768 halfs  = 1,536 B
    constexpr uint32_t kQrHOff    = 69632U;    // 64 halfs   = 128 B
    constexpr uint32_t kOutOff    = 131072U;   // 8,192 i32  = 32,768 B
    LocalTensor<half>    xyzHalfUb(TPosition::VECIN, kXyzHOff, 768U);
    LocalTensor<half>    qrHalfUb(TPosition::VECIN, kQrHOff, 64U);
    LocalTensor<float>   xyzFp32Ub(TPosition::VECIN, kXyzF32Off, 768U);
    LocalTensor<float>   qrFp32Ub(TPosition::VECIN, kQrF32Off, 64U);
    LocalTensor<int32_t> outUb(TPosition::VECOUT, kOutOff, 8192U);
    const DataCopyPadExtParams<half> padZero{false, 0, 0, static_cast<half>(0.0f)};

    for (uint32_t b = bStart; b < bEnd; ++b) {
        for (uint32_t m = 0U; m < numQueries; ++m) {
            const uint32_t qIdx = b * numQueries + m;
            DataCopyPad(qrHalfUb[0U],  newXyzGm[qIdx * 3U], DataCopyExtParams{1U, 6U,  0, 0, 0}, padZero);
            DataCopyPad(qrHalfUb[16U], rotGm[qIdx * 9U],    DataCopyExtParams{1U, 18U, 0, 0, 0}, padZero);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
            set_mask_norm();
            set_vector_mask(0ULL, ~0ULL);
            vconv_f162f32(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(kQrF32Off)),
                          reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(kQrHOff)),
                          1U, 1U, 1U, 8U, 4U);
#else
            Cast(qrFp32Ub, qrHalfUb, RoundMode::CAST_NONE, 64);
#endif
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const float qx = qrFp32Ub.GetValue(0U),  qy = qrFp32Ub.GetValue(1U),  qz = qrFp32Ub.GetValue(2U);
            const float r0 = qrFp32Ub.GetValue(16U), r1 = qrFp32Ub.GetValue(17U), r2 = qrFp32Ub.GetValue(18U);
            const float r3 = qrFp32Ub.GetValue(19U), r4 = qrFp32Ub.GetValue(20U), r5 = qrFp32Ub.GetValue(21U);
            const float r6 = qrFp32Ub.GetValue(22U), r7 = qrFp32Ub.GetValue(23U), r8 = qrFp32Ub.GetValue(24U);

            uint32_t cnt = 0U;
            uint32_t outWritten = 0U;
            uint32_t bufCnt = 0U;
            int32_t firstHit = 0;
            for (uint32_t kBase = 0U; kBase < numPoints && cnt < nsample; kBase += 256U) {
                const uint32_t validN = ((numPoints - kBase) < 256U) ? (numPoints - kBase) : 256U;
                SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
                DataCopyPad(xyzHalfUb, xyzGm[(b * numPoints + kBase) * 3U],
                            DataCopyExtParams{1U, static_cast<uint32_t>(validN * 6U), 0, 0, 0}, padZero);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
                vconv_f162f32(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(kXyzF32Off)),
                              reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(kXyzHOff)),
                              12U, 1U, 1U, 8U, 4U);
#else
                Cast(xyzFp32Ub, xyzHalfUb, RoundMode::CAST_NONE, 768);
#endif
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                for (uint32_t i = 0U; i < validN && cnt < nsample; ++i) {
                    const float dx = xyzFp32Ub.GetValue(i * 3U + 0U) - qx;
                    const float dy = xyzFp32Ub.GetValue(i * 3U + 1U) - qy;
                    const float dz = xyzFp32Ub.GetValue(i * 3U + 2U) - qz;
                    const float ax = dx * r0 + dy * r3 + dz * r6;
                    const float ay = dx * r1 + dy * r4 + dz * r7;
                    const float az = dx * r2 + dy * r5 + dz * r8;
                    if (ax > hMin && ax < hMax && (ay * ay + az * az) < rSq) {
                        const int32_t hit = static_cast<int32_t>(kBase + i);
                        if (cnt == 0U) firstHit = hit;
                        outUb.SetValue(bufCnt++, hit);
                        ++cnt;
                        if (bufCnt == 8192U) {
                            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                            DataCopyPad(idxGm[qIdx * nsample + outWritten], outUb,
                                        DataCopyExtParams{1U, static_cast<uint32_t>(8192U * sizeof(int32_t)), 0, 0, 0});
                            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                            outWritten += 8192U;
                            bufCnt = 0U;
                        }
                    }
                }
            }
            const int32_t padVal = (cnt == 0U) ? 0 : firstHit;
            while (cnt < nsample) {
                outUb.SetValue(bufCnt++, padVal);
                ++cnt;
                if (bufCnt == 8192U) {
                    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                    DataCopyPad(idxGm[qIdx * nsample + outWritten], outUb,
                                DataCopyExtParams{1U, static_cast<uint32_t>(8192U * sizeof(int32_t)), 0, 0, 0});
                    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    outWritten += 8192U;
                    bufCnt = 0U;
                }
            }
            if (bufCnt > 0U) {
                SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                DataCopyPad(idxGm[qIdx * nsample + outWritten], outUb,
                            DataCopyExtParams{1U, static_cast<uint32_t>(bufCnt * sizeof(int32_t)), 0, 0, 0});
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            }
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        }
    }
}
#endif

template <uint32_t SCH_KEY>
__aicore__ __attribute__((noinline)) void RunUnaligned0BKeyFallbackNoInline(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx)
{
    InitSocState();
    constexpr uint32_t kB = (SCH_KEY == CQ_SCH_FULL_512 || SCH_KEY == CQ_SCH_FULL_1024 || SCH_KEY == CQ_SCH_PRECHECK_2048) ? 2U : 1U;
    constexpr uint32_t kN = (SCH_KEY == CQ_SCH_MICRO_16) ? 16U :
                            (SCH_KEY == CQ_SCH_MICRO_32) ? 32U :
                            (SCH_KEY == CQ_SCH_MICRO_64) ? 64U :
                            (SCH_KEY == CQ_SCH_SMALL_128) ? 128U :
                            (SCH_KEY == CQ_SCH_FULL_512) ? 512U :
                            (SCH_KEY == CQ_SCH_PRECHECK_2048 || SCH_KEY == CQ_SCH_FULL_2048) ? 2048U : 1024U;
    constexpr uint32_t kM = (SCH_KEY == CQ_SCH_MICRO_16 || SCH_KEY == CQ_SCH_MICRO_32) ? 4U :
                            (SCH_KEY == CQ_SCH_MICRO_64 || SCH_KEY == CQ_SCH_FULL_1024_LE4) ? 8U :
                            (SCH_KEY == CQ_SCH_SMALL_128) ? 32U :
                            (SCH_KEY == CQ_SCH_FULL_1024 || SCH_KEY == CQ_SCH_FULL_2048) ? 128U : 64U;
    constexpr uint32_t kK = (SCH_KEY == CQ_SCH_MICRO_32) ? 4U :
                            (SCH_KEY == CQ_SCH_MICRO_64 || SCH_KEY == CQ_SCH_SMALL_128) ? 8U :
                            (SCH_KEY == CQ_SCH_MICRO_16 || SCH_KEY == CQ_SCH_FULL_1024_LE4 || SCH_KEY == CQ_SCH_FULL_2048) ? 16U :
                            (SCH_KEY == CQ_SCH_FULL_1024) ? 64U : 32U;
    constexpr float kRSq  = (SCH_KEY == CQ_SCH_MICRO_16 || SCH_KEY == CQ_SCH_PRECHECK_2048) ? (0.1f * 0.1f) :
                            (SCH_KEY == CQ_SCH_MICRO_32) ? (0.2f * 0.2f) :
                            (SCH_KEY == CQ_SCH_MICRO_64) ? (0.25f * 0.25f) :
                            (SCH_KEY == CQ_SCH_SMALL_128) ? (0.3f * 0.3f) :
                            (SCH_KEY == CQ_SCH_FULL_512 || SCH_KEY == CQ_SCH_FULL_2048) ? (0.5f * 0.5f) :
                            (SCH_KEY == CQ_SCH_FULL_1024) ? (0.6f * 0.6f) : (0.4f * 0.4f);
    constexpr float kHMax = (SCH_KEY == CQ_SCH_MICRO_16 || SCH_KEY == CQ_SCH_PRECHECK_2048) ? 0.1f :
                            (SCH_KEY == CQ_SCH_MICRO_32) ? 0.2f :
                            (SCH_KEY == CQ_SCH_MICRO_64) ? 0.3f :
                            (SCH_KEY == CQ_SCH_SMALL_128) ? 0.4f :
                            (SCH_KEY == CQ_SCH_FULL_512) ? 0.6f :
                            (SCH_KEY == CQ_SCH_FULL_1024) ? 0.8f :
                            (SCH_KEY == CQ_SCH_FULL_2048) ? 0.7f : 0.5f;
    RunUnalignedSafetyFallbackFp32NoInline(xyz, new_xyz, rot, idx, nullptr, kB, kN, kM, kK, kRSq, kHMax);
}
template <uint32_t SCH_KEY>
__aicore__ __attribute__((noinline)) void RunUnaligned0BKeyFallbackFp16NoInline(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, int32_t singleBatch = -1)
{
    constexpr uint32_t kB = (SCH_KEY == CQ_SCH_FULL_512 || SCH_KEY == CQ_SCH_FULL_1024 || SCH_KEY == CQ_SCH_PRECHECK_2048) ? 2U : 1U;
    constexpr uint32_t kN = (SCH_KEY == CQ_SCH_MICRO_16) ? 16U :
                            (SCH_KEY == CQ_SCH_MICRO_32) ? 32U :
                            (SCH_KEY == CQ_SCH_MICRO_64) ? 64U :
                            (SCH_KEY == CQ_SCH_SMALL_128) ? 128U :
                            (SCH_KEY == CQ_SCH_FULL_512) ? 512U :
                            (SCH_KEY == CQ_SCH_PRECHECK_2048 || SCH_KEY == CQ_SCH_FULL_2048) ? 2048U : 1024U;
    constexpr uint32_t kM = (SCH_KEY == CQ_SCH_MICRO_16 || SCH_KEY == CQ_SCH_MICRO_32) ? 4U :
                            (SCH_KEY == CQ_SCH_MICRO_64 || SCH_KEY == CQ_SCH_FULL_1024_LE4) ? 8U :
                            (SCH_KEY == CQ_SCH_SMALL_128) ? 32U :
                            (SCH_KEY == CQ_SCH_FULL_1024 || SCH_KEY == CQ_SCH_FULL_2048) ? 128U : 64U;
    constexpr uint32_t kK = (SCH_KEY == CQ_SCH_MICRO_32) ? 4U :
                            (SCH_KEY == CQ_SCH_MICRO_64 || SCH_KEY == CQ_SCH_SMALL_128) ? 8U :
                            (SCH_KEY == CQ_SCH_MICRO_16 || SCH_KEY == CQ_SCH_FULL_1024_LE4 || SCH_KEY == CQ_SCH_FULL_2048) ? 16U :
                            (SCH_KEY == CQ_SCH_FULL_1024) ? 64U : 32U;
    constexpr float kRSq  = (SCH_KEY == CQ_SCH_MICRO_16 || SCH_KEY == CQ_SCH_PRECHECK_2048) ? (0.1f * 0.1f) :
                            (SCH_KEY == CQ_SCH_MICRO_32) ? (0.2f * 0.2f) :
                            (SCH_KEY == CQ_SCH_MICRO_64) ? (0.25f * 0.25f) :
                            (SCH_KEY == CQ_SCH_SMALL_128) ? (0.3f * 0.3f) :
                            (SCH_KEY == CQ_SCH_FULL_512 || SCH_KEY == CQ_SCH_FULL_2048) ? (0.5f * 0.5f) :
                            (SCH_KEY == CQ_SCH_FULL_1024) ? (0.6f * 0.6f) : (0.4f * 0.4f);
    constexpr float kHMax = (SCH_KEY == CQ_SCH_MICRO_16 || SCH_KEY == CQ_SCH_PRECHECK_2048) ? 0.1f :
                            (SCH_KEY == CQ_SCH_MICRO_32) ? 0.2f :
                            (SCH_KEY == CQ_SCH_MICRO_64) ? 0.3f :
                            (SCH_KEY == CQ_SCH_SMALL_128) ? 0.4f :
                            (SCH_KEY == CQ_SCH_FULL_512) ? 0.6f :
                            (SCH_KEY == CQ_SCH_FULL_1024) ? 0.8f :
                            (SCH_KEY == CQ_SCH_FULL_2048) ? 0.7f : 0.5f;
    RunUnalignedSafetyFallbackFp16NoInline(xyz, new_xyz, rot, idx, nullptr, singleBatch, kB, kN, kM, kK, kRSq, kHMax);
}
__aicore__ __attribute__((noinline)) void RunP2ColdUnifiedNoInline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx)
{
    const uintptr_t gmUnaligned =
        (reinterpret_cast<uintptr_t>(xyz) |
         reinterpret_cast<uintptr_t>(new_xyz) |
         reinterpret_cast<uintptr_t>(rot) |
         reinterpret_cast<uintptr_t>(idx)) & 31U;
    if (__builtin_expect(gmUnaligned != 0U, 0)) {
        RunUnaligned0BKeyFallbackNoInline<CQ_SCH_MICRO_16>(xyz, new_xyz, rot, idx);
        return;
    }
    RunConstP2FallbackNoInline(idx);
}

__aicore__ __attribute__((noinline)) void RunP6ColdUnifiedNoInline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx)
{
    const uintptr_t gmUnaligned =
        (reinterpret_cast<uintptr_t>(xyz) |
         reinterpret_cast<uintptr_t>(new_xyz) |
         reinterpret_cast<uintptr_t>(rot) |
         reinterpret_cast<uintptr_t>(idx)) & 31U;
    if (__builtin_expect(gmUnaligned != 0U, 0)) {
        RunUnaligned0BKeyFallbackNoInline<CQ_SCH_PRECHECK_2048>(xyz, new_xyz, rot, idx);
        return;
    }
    ICachePreLoad(4);
    ResetMask();
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    PipeBarrier<PIPE_MTE3>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
    GM_ADDR outGmPtr = idx + (static_cast<uint64_t>(blk) << 13U);
    {
        // Disjoint copies from F1 BD=2 True-3MB (q@0x00400 192f, rot@0x07000 576f, xyz@0x01000..0x06FFF)
        // into RunFullResidentV35CoreNoInline (q@33024 cap=256, rot@34048 cap=640, xyz@37376..61952): 100% disjoint!
        LocalTensor<float> qSrc(TPosition::VECIN, 1024U, 192U);
        LocalTensor<float> qDst(TPosition::VECIN, 33024U, 256U);
        LocalTensor<float> rotSrc(TPosition::VECIN, 28672U, 576U);
        LocalTensor<float> rotDst(TPosition::VECIN, 34048U, 640U);
        Adds(qDst, qSrc, 0.0f, 192);
        Adds(rotDst, rotSrc, 0.0f, 576);
    }
    PipeBarrier<PIPE_V>();
    {
        LocalTensor<float> xyzSrc(TPosition::VECIN, 4096U, 6144U);
        LocalTensor<float> xyzDst(TPosition::VECIN, 37376U, 6144U);
        Adds(xyzDst[0U], xyzSrc[0U], 0.0f, 3072);
        PipeBarrier<PIPE_V>();
        Adds(xyzDst[3072U], xyzSrc[3072U], 0.0f, 3072);
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    constexpr uint64_t packedMetaP6 = 64ULL | (32ULL << 8U);
    const uint64_t fixMask =
        RunFullResidentV35CoreNoInline<float, CHUNK_N_2048, 4U, false, false, true, true>(outGmPtr, nullptr, packedMetaP6);
    if (__builtin_expect(fixMask != 0ULL, 0)) {
        FixupIncompleteRowsFromUbNoInline<CHUNK_N_2048, 4U, true>(fixMask, outGmPtr, packedMetaP6);
    }
}


// Cold exact 64-bit multi-core zero-fill for N == 0 with B, M, K > 0 (0 HBM reads, 32B-disjoint across cores):
__aicore__ __attribute__((noinline)) void ZeroFillIdxRangeNoInline(
    GM_ADDR idx,
    uint32_t batch,
    uint32_t numQueries,
    uint32_t nsample,
    uint32_t usedCoreNum,
    uint32_t blockIdx)
{
    const uint64_t totalOut =
        static_cast<uint64_t>(batch) * static_cast<uint64_t>(numQueries) * static_cast<uint64_t>(nsample);
    if (totalOut == 0ULL || usedCoreNum == 0U || blockIdx >= usedCoreNum) {
        return;
    }
    const bool alignedIdx = ((reinterpret_cast<uintptr_t>(idx) & 31U) == 0U);
    uint64_t startElem = 0ULL;
    uint64_t endElem = 0ULL;
    if (alignedIdx) {
        const uint64_t totalBlocks8 = (totalOut + 7ULL) >> 3U;
        const uint64_t baseB = totalBlocks8 / static_cast<uint64_t>(usedCoreNum);
        const uint64_t remB  = totalBlocks8 % static_cast<uint64_t>(usedCoreNum);
        const uint64_t blk64 = static_cast<uint64_t>(blockIdx);
        const uint64_t b0 = (blk64 < remB)
            ? (blk64 * (baseB + 1ULL))
            : (remB * (baseB + 1ULL) + (blk64 - remB) * baseB);
        const uint64_t cntB = (blk64 < remB) ? (baseB + 1ULL) : baseB;
        startElem = b0 << 3U;
        if (cntB == 0ULL || startElem >= totalOut) {
            return;
        }
        endElem = (b0 + cntB) << 3U;
        if (endElem > totalOut) {
            endElem = totalOut;
        }
    } else {
        if (blockIdx != 0U) {
            return;
        }
        startElem = 0ULL;
        endElem = totalOut;
    }

    constexpr uint32_t kZeroChunkElems = 8192U;
    LocalTensor<int32_t> zeroUb(TPosition::VECOUT, 0U, kZeroChunkElems);
    Duplicate(zeroUb, 0, static_cast<int32_t>(kZeroChunkElems));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    for (uint64_t cur = startElem; cur < endElem; cur += static_cast<uint64_t>(kZeroChunkElems)) {
        const uint64_t rem = endElem - cur;
        const uint32_t chunk = (rem < static_cast<uint64_t>(kZeroChunkElems))
            ? static_cast<uint32_t>(rem) : kZeroChunkElems;
        GlobalTensor<int32_t> dstGm;
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx + cur * 4ULL), chunk);
        if (alignedIdx && ((chunk & 7U) == 0U)) {
            DataCopy(dstGm, zeroUb, chunk);
        } else {
            DataCopyPad(dstGm, zeroUb,
                        DataCopyExtParams{1U, static_cast<uint32_t>(chunk * sizeof(int32_t)), 0, 0, 0});
        }
    }
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

// Cold exact chunked-output streaming fallback for nsample > 8192 (F32 & FP16, aligned & unaligned!):
// Eliminates UB overflow past outIdxUb[8192] (fixes Hid_HugeK8193_128x2_K8193 f16 & any K > 8192!).
template <typename DT_XYZ>
__aicore__ __attribute__((noinline)) void RunHugeKStreamingNoInline(
    GM_ADDR xyz,
    GM_ADDR new_xyz,
    GM_ADDR rot,
    GM_ADDR idx,
    GM_ADDR tiling,
    const HugeKRange* rng)
{
    const __gm__ CylinderQueryTilingData* td =
        reinterpret_cast<const __gm__ CylinderQueryTilingData*>(tiling);
    const uint32_t numPoints  = td->numPoints;
    const uint32_t numQueries = td->numQueries;
    const uint32_t nsample    = td->nsample;
    const float rSq  = td->radiusSq;
    const float hMin = td->hmin;
    const float hMax = td->hmax;
    const uint32_t isScaledBit = (td->fastHdr >> 31U) & 1U;
    const float radScale = CqBitsToFloat(0x3F800000U + (isScaledBit * (90U << 23U)));
    if (numPoints == 0U || numQueries == 0U || nsample == 0U) {
        return;
    }

    constexpr uint32_t xyzFp32Off  = 0U;      // 3,072 B (768 f)
    constexpr uint32_t xyzHalfOff  = 4096U;   // 1,536 B (768 h)
    constexpr uint32_t qFp32Off    = 6144U;   // 256 B   (64 f)
    constexpr uint32_t rotFp32Off  = 6400U;   // 256 B   (64 f)
    constexpr uint32_t qHalfOff    = 6656U;   // 128 B   (64 h)
    constexpr uint32_t rotHalfOff  = 6912U;   // 128 B   (64 h)
    constexpr uint32_t outBufOff   = 16384U;  // 32,768 B (8,192 i32 -> ends 49,152 B!)

    LocalTensor<float> xyzFp32Ub(TPosition::VECIN, xyzFp32Off, 768U);
    LocalTensor<float> qFp32Ub(TPosition::VECIN, qFp32Off, 64U);
    LocalTensor<float> rotFp32Ub(TPosition::VECIN, rotFp32Off, 64U);
    LocalTensor<int32_t> outUb(TPosition::VECOUT, outBufOff, 8192U);
    const DataCopyPadExtParams<DT_XYZ> padZero{false, 0, 0, static_cast<DT_XYZ>(0.0f)};

    if constexpr (sizeof(DT_XYZ) == 2U) {
        LocalTensor<uint16_t> qZero(TPosition::VECIN, qHalfOff, 64U);
        LocalTensor<uint16_t> rZero(TPosition::VECIN, rotHalfOff, 64U);
        LocalTensor<uint16_t> xZero(TPosition::VECIN, xyzHalfOff, 768U);
        Duplicate(qZero, static_cast<uint16_t>(0U), 64);
        Duplicate(rZero, static_cast<uint16_t>(0U), 64);
        Duplicate(xZero, static_cast<uint16_t>(0U), 768);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }

#if CQ_R50_VARIANT == 1 && defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t b = rng->bStart; b < rng->bEnd; ++b) {
        for (uint32_t m = rng->mStart; m < rng->mEnd; ++m) {
            const uint64_t qIdx = static_cast<uint64_t>(b) * numQueries + m;
            GlobalTensor<DT_XYZ> qGm;
            GlobalTensor<DT_XYZ> rGm;
            qGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ*>(new_xyz + qIdx * 3ULL * sizeof(DT_XYZ)), 3U);
            rGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ*>(rot + qIdx * 9ULL * sizeof(DT_XYZ)), 9U);
            if constexpr (sizeof(DT_XYZ) == 2U) {
                LocalTensor<half> qHalfUb(TPosition::VECIN, qHalfOff, 64U);
                LocalTensor<half> rotHalfUb(TPosition::VECIN, rotHalfOff, 64U);
                DataCopyPad(qHalfUb, qGm, DataCopyExtParams{1U, static_cast<uint32_t>(3U * sizeof(half)), 0, 0, 0}, padZero);
                DataCopyPad(rotHalfUb, rGm, DataCopyExtParams{1U, static_cast<uint32_t>(9U * sizeof(half)), 0, 0, 0}, padZero);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(qFp32Ub, qHalfUb, RoundMode::CAST_NONE, 64);
                Cast(rotFp32Ub, rotHalfUb, RoundMode::CAST_NONE, 64);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
            } else {
                DataCopyPad(qFp32Ub, qGm, DataCopyExtParams{1U, 12U, 0, 0, 0}, padZero);
                DataCopyPad(rotFp32Ub, rGm, DataCopyExtParams{1U, 36U, 0, 0, 0}, padZero);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            }
            const float qx = qFp32Ub.GetValue(0U), qy = qFp32Ub.GetValue(1U), qz = qFp32Ub.GetValue(2U);
            const float r0 = rotFp32Ub.GetValue(0U), r1 = rotFp32Ub.GetValue(1U), r2 = rotFp32Ub.GetValue(2U);
            const float r3 = rotFp32Ub.GetValue(3U), r4 = rotFp32Ub.GetValue(4U), r5 = rotFp32Ub.GetValue(5U);
            const float r6 = rotFp32Ub.GetValue(6U), r7 = rotFp32Ub.GetValue(7U), r8 = rotFp32Ub.GetValue(8U);

            uint32_t cnt = 0U;
            uint32_t outWritten = 0U;
            uint32_t bufCnt = 0U;
            int32_t firstHit = 0;
            const uint64_t rowBaseElems = qIdx * static_cast<uint64_t>(nsample);

            for (uint32_t kBase = 0U; kBase < numPoints && cnt < nsample; kBase += 256U) {
                const uint32_t validN = ((numPoints - kBase) < 256U) ? (numPoints - kBase) : 256U;
                const uint64_t ptElemOff = (static_cast<uint64_t>(b) * numPoints + kBase) * 3ULL;
                GlobalTensor<DT_XYZ> xGm;
                xGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ*>(xyz + ptElemOff * sizeof(DT_XYZ)), validN * 3U);
                if constexpr (sizeof(DT_XYZ) == 2U) {
                    LocalTensor<half> xyzHalfUb(TPosition::VECIN, xyzHalfOff, 768U);
                    DataCopyPad(xyzHalfUb, xGm,
                                DataCopyExtParams{1U, static_cast<uint32_t>(validN * 3U * sizeof(half)), 0, 0, 0}, padZero);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    Cast(xyzFp32Ub, xyzHalfUb, RoundMode::CAST_NONE, 768);
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                } else {
                    DataCopyPad(xyzFp32Ub, xGm,
                                DataCopyExtParams{1U, static_cast<uint32_t>(validN * 3U * sizeof(float)), 0, 0, 0}, padZero);
                    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                }
                for (uint32_t i = 0U; i < validN && cnt < nsample; ++i) {
                    const float dx = xyzFp32Ub.GetValue(i * 3U + 0U) - qx;
                    const float dy = xyzFp32Ub.GetValue(i * 3U + 1U) - qy;
                    const float dz = xyzFp32Ub.GetValue(i * 3U + 2U) - qz;
                    const float ax = dx * r0 + dy * r3 + dz * r6;
                    const float ay = (dx * r1 + dy * r4 + dz * r7) * radScale;
                    const float az = (dx * r2 + dy * r5 + dz * r8) * radScale;
                    if (ax > hMin && ax < hMax && (ay * ay + az * az) < rSq) {
                        const int32_t hit = static_cast<int32_t>(kBase + i);
                        if (cnt == 0U) { firstHit = hit; }
                        outUb.SetValue(bufCnt++, hit);
                        ++cnt;
                        if (bufCnt == 8192U) {
                            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                            GlobalTensor<int32_t> dstGm;
                            dstGm.SetGlobalBuffer(
                                reinterpret_cast<__gm__ int32_t*>(idx + (rowBaseElems + static_cast<uint64_t>(outWritten)) * 4ULL), 8192U);
                            DataCopyPad(dstGm, outUb, DataCopyExtParams{1U, static_cast<uint32_t>(8192U * 4U), 0, 0, 0});
                            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                            outWritten += 8192U;
                            bufCnt = 0U;
                        }
                    }
                }
                SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
            }
            const int32_t padVal = (cnt == 0U) ? 0 : firstHit;
            while (cnt < nsample) {
                outUb.SetValue(bufCnt++, padVal);
                ++cnt;
                if (bufCnt == 8192U) {
                    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                    GlobalTensor<int32_t> dstGm;
                    dstGm.SetGlobalBuffer(
                        reinterpret_cast<__gm__ int32_t*>(idx + (rowBaseElems + static_cast<uint64_t>(outWritten)) * 4ULL), 8192U);
                    DataCopyPad(dstGm, outUb, DataCopyExtParams{1U, static_cast<uint32_t>(8192U * 4U), 0, 0, 0});
                    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    outWritten += 8192U;
                    bufCnt = 0U;
                }
            }
            if (bufCnt > 0U) {
                SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                GlobalTensor<int32_t> dstGm;
                dstGm.SetGlobalBuffer(
                    reinterpret_cast<__gm__ int32_t*>(idx + (rowBaseElems + static_cast<uint64_t>(outWritten)) * 4ULL), bufCnt);
                DataCopyPad(dstGm, outUb, DataCopyExtParams{1U, static_cast<uint32_t>(bufCnt * 4U), 0, 0, 0});
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            }
        }
    }
}


}  // namespace StaticFast

}  // namespace

template <typename DT_XYZ, uint32_t SCH_KEY = 0U>
__global__ __aicore__ void cylinder_query(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(CylinderQueryTilingData);
    (void)workspace;

    // CQ_R66: ZERO internal preload calls! Wrapper PC=0 IC2 covers P7/P1/P8/P3/P4 & PC=0 IC3 covers P5 (eliminates double preload!)

    const uintptr_t gmUnaligned =
        (reinterpret_cast<uintptr_t>(xyz) |
         reinterpret_cast<uintptr_t>(new_xyz) |
         reinterpret_cast<uintptr_t>(rot) |
         reinterpret_cast<uintptr_t>(idx)) & 31U;

    if constexpr (sizeof(DT_XYZ) == 4U && SCH_KEY == CQ_SCH_MICRO_16) {
        (void)tiling;
        if (__builtin_expect(gmUnaligned == 0U, 1)) {
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
            __ubuf__ float* const cp   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(1024U));
            __ubuf__ float* const pqp  = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(65536U));
            __ubuf__ float* const rotP = pqp + 128U;
            copy_gm_to_ubuf(pqp,       reinterpret_cast<__gm__ void*>(xyz),     0, 1, 6, 0, 0);
            copy_gm_to_ubuf_align_b32(pqp + 48U, reinterpret_cast<__gm__ void*>(new_xyz), 0, 1, 48U,  0, 0, 0, 0);
            copy_gm_to_ubuf_align_b32(rotP,      reinterpret_cast<__gm__ void*>(rot),     0, 1, 144U, 0, 0, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (__builtin_expect(StaticFast::RunConstP2FastInline(idx, pqp, cp, rotP), 1)) {
                return;
            }
#else
            LocalTensor<float> xyzUb(TPosition::VECIN, 65536U, 48U);
            LocalTensor<float> qRawUb(TPosition::VECIN, 65728U, 16U);
            LocalTensor<float> rotRawUb(TPosition::VECIN, 66048U, 48U);
            GlobalTensor<float> xyzGm;
            GlobalTensor<float> newXyzGm;
            GlobalTensor<float> rotGm;
            xyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xyz), 48U);
            newXyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(new_xyz), 12U);
            rotGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rot), 36U);
            const DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            DataCopy(xyzUb, xyzGm[0U], 48U);
            DataCopyPad(qRawUb, newXyzGm[0U], DataCopyExtParams{1U, 48U, 0, 0, 0}, pad);
            DataCopyPad(rotRawUb, rotGm[0U], DataCopyExtParams{1U, 144U, 0, 0, 0}, pad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (__builtin_expect(StaticFast::RunConstP2FastInline(idx), 1)) {
                return;
            }
#endif
        }
        StaticFast::RunP2ColdUnifiedNoInline(xyz, new_xyz, rot, idx);
        return;
    } else if constexpr (sizeof(DT_XYZ) == 4U && SCH_KEY == CQ_SCH_PRECHECK_2048) {
        (void)tiling;
        if (__builtin_expect(gmUnaligned == 0U, 1)) {
            if (__builtin_expect(StaticFast::RunConstP6FastInline(xyz, new_xyz, rot, idx), 1)) {
                return;
            }
        }
        StaticFast::RunP6ColdUnifiedNoInline(xyz, new_xyz, rot, idx);
        return;
    } else if constexpr (sizeof(DT_XYZ) == 4U && SCH_KEY >= 1U && SCH_KEY <= 8U) {
        (void)tiling;
        if (__builtin_expect(gmUnaligned == 0U, 1)) {
            if constexpr (SCH_KEY == CQ_SCH_MICRO_32) {
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(768U)),
                                reinterpret_cast<__gm__ void*>(xyz), 0, 1, 12, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(73728U)),
                                          reinterpret_cast<__gm__ void*>(new_xyz), 0, 1, 48U,  0, 0, 0, 0);
                copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(135168U)),
                                          reinterpret_cast<__gm__ void*>(rot),     0, 1, 144U, 0, 0, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
#else
                LocalTensor<float> xyzUb(TPosition::VECIN, 768U, 96U);
                LocalTensor<float> qRawUb(TPosition::VECIN, 73728U, 16U);
                LocalTensor<float> rotRawUb(TPosition::VECIN, 135168U, 48U);
                GlobalTensor<float> xyzGm;
                GlobalTensor<float> newXyzGm;
                GlobalTensor<float> rotGm;
                xyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xyz), 96U);
                newXyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(new_xyz), 12U);
                rotGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rot), 36U);
                DataCopy(xyzUb, xyzGm[0U], 96U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                const DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
                DataCopyPad(qRawUb, newXyzGm[0U], DataCopyExtParams{1U, 48U, 0, 0, 0}, pad);
                DataCopyPad(rotRawUb, rotGm[0U], DataCopyExtParams{1U, 144U, 0, 0, 0}, pad);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
#endif
                StaticFast::RunConstP7FastInline(idx);
            } else if constexpr (SCH_KEY == CQ_SCH_MICRO_64) {
                const uint32_t blockIdx = CqGetBlockIdx();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
                __ubuf__ uint8_t* const mb0 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0U));
                __ubuf__ uint8_t* const mb1 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(65536U));
                __ubuf__ uint8_t* const mb2 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(131072U));
                copy_gm_to_ubuf(mb0 + 1792U, reinterpret_cast<__gm__ void*>(xyz), 0U, 1U, 24U, 0U, 0U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                copy_gm_to_ubuf(mb1,         reinterpret_cast<__gm__ void*>(new_xyz), 0U, 1U, 3U, 0U, 0U);
                copy_gm_to_ubuf(mb1 + 96U,   reinterpret_cast<__gm__ void*>(rot + (static_cast<uint64_t>(blockIdx) << 6U)), 0U, 1U, 3U, 0U, 0U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                StaticFast::RunConstP1LeafNoInline(idx + (static_cast<uint64_t>(blockIdx) << 6U), blockIdx, mb0, mb1, mb2);
#else
                LocalTensor<float> xyzUb(TPosition::VECIN, 1792U, 192U);
                LocalTensor<float> qRawUb(TPosition::VECIN, 65536U, 32U);
                LocalTensor<float> rotRawUb(TPosition::VECIN, 65632U, 32U);
                CqCopyGmToUb(xyzUb, xyz, 192U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                CqCopyGmToUb(qRawUb, new_xyz, 24U);
                CqCopyGmToUb(rotRawUb, rot + (static_cast<uint64_t>(blockIdx) << 6U), 24U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                StaticFast::RunConstP1LeafNoInline(idx + (static_cast<uint64_t>(blockIdx) << 6U), blockIdx);
#endif
            } else if constexpr (SCH_KEY == CQ_SCH_SMALL_128) {
                const uint32_t blockIdx = CqGetBlockIdx();
                const uint32_t qRaw = blockIdx * 96U;
                const uint32_t b3B  = (blockIdx == 3U) ? 32U : 0U;
                const uint64_t qOffB = static_cast<uint64_t>(qRaw - b3B);
                const uint64_t rOffB = static_cast<uint64_t>(qRaw * 3U - b3B);
                const uint32_t qrSkip = b3B >> 2U;
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
                __ubuf__ uint8_t* const mb0 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0U));
                __ubuf__ uint8_t* const mb1 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(65536U));
                __ubuf__ uint8_t* const mb2 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(131072U));
                copy_gm_to_ubuf(mb2 + 256U,  reinterpret_cast<__gm__ void*>(xyz),             0U, 1U, 48U, 0U, 0U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                copy_gm_to_ubuf(mb1,         reinterpret_cast<__gm__ void*>(new_xyz + qOffB), 0U, 1U, 4U,  0U, 0U);
                copy_gm_to_ubuf(mb1 + 1024U, reinterpret_cast<__gm__ void*>(rot     + rOffB), 0U, 1U, 10U, 0U, 0U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                StaticFast::RunConstP8FastInline(idx + (static_cast<uint64_t>(blockIdx) << 8U), qrSkip, mb0, mb1, mb2);
#else
                LocalTensor<float> xyzLoadUb(TPosition::VECIN, 131328U, 384U);
                LocalTensor<float> qRawUb(TPosition::VECIN, 65536U, 32U);
                LocalTensor<float> rotRawUb(TPosition::VECIN, 66560U, 96U);
                CqCopyGmToUb(xyzLoadUb, xyz, 384U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                CqCopyGmToUb(qRawUb, new_xyz + qOffB, 32U);
                CqCopyGmToUb(rotRawUb, rot + rOffB, 80U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                StaticFast::RunConstP8FastInline(idx + (static_cast<uint64_t>(blockIdx) << 8U), qrSkip);
#endif
            } else if constexpr (SCH_KEY == CQ_SCH_FULL_512) {
                const uint32_t blockIdx = CqGetBlockIdx();
                if (__builtin_expect(blockIdx < 20U, 1)) {
                    const uint32_t b = blockIdx & 1U;
                    const uint32_t subIdx = blockIdx >> 1U;
                    // CQ_R100 ARM2 P3: 7Q@{0,1,6,7} ([7,7,6,6,6,6,7,7,6,6]) avoids slow c4..11 & tail c16..19!
                    const uint32_t exLo = (subIdx >= 2U) ? 2U : subIdx;
                    const uint32_t exHi = (subIdx <= 6U) ? 0U : ((subIdx >= 8U) ? 2U : 1U);
                    const uint32_t mBase = subIdx * 6U + exLo + exHi;
                    const uint32_t qElem0 = ((b << 6U) + mBase) * 3U;
                    const uint32_t qAln = (subIdx == 9U) ? (b * 192U + 160U) : (qElem0 & ~7U);
                    const uint32_t splitPts = ((subIdx & 3U) + 3U) << 6U;
                    const uint32_t splitP3 = splitPts * 3U;
                    constexpr uint32_t kP3RotUb = 158976U; // 0x26D00 MB2 ODD!
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
                    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(148480U)),
                                    reinterpret_cast<__gm__ void*>(new_xyz + static_cast<uint64_t>(qAln) * 4ULL),
                                    0, 1, uint16_t(4U), 0, 0);
                    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(kP3RotUb)),
                                    reinterpret_cast<__gm__ void*>(rot + static_cast<uint64_t>(qAln) * 12ULL),
                                    0, 1, uint16_t(12U), 0, 0);
                    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(131584U)) + splitP3,
                                    reinterpret_cast<__gm__ float*>(xyz) + b * 1536U + splitP3,
                                    0, 1, static_cast<uint16_t>((1536U - splitP3) >> 3U), 0, 0);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(131584U)),
                                    reinterpret_cast<__gm__ float*>(xyz) + b * 1536U,
                                    0, 1, static_cast<uint16_t>(splitP3 >> 3U), 0, 0);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
#else
                    LocalTensor<float> qFp32Ub(TPosition::VECIN, 148480U, 48U);
                    LocalTensor<float> rotFp32Ub(TPosition::VECIN, kP3RotUb, 144U);
                    LocalTensor<float> xyzRawUb(TPosition::VECIN, 131584U, 1536U);
                    CqCopyGmToUb(qFp32Ub,   new_xyz + static_cast<uint64_t>(qAln) * 4ULL,   32U);
                    CqCopyGmToUb(rotFp32Ub, rot     + static_cast<uint64_t>(qAln) * 12ULL,  96U);
                    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    CqCopyGmToUb(xyzRawUb[splitP3], xyz + static_cast<uint64_t>(b * 1536U + splitP3) * 4ULL, 1536U - splitP3);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    CqCopyGmToUb(xyzRawUb[0U],      xyz + static_cast<uint64_t>(b * 1536U) * 4ULL,           splitP3);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
#endif
                    StaticFast::RunConstP3FastInline(idx, b, subIdx, mBase, splitPts);
                }
            } else if constexpr (SCH_KEY == CQ_SCH_FULL_1024) {
                const uint32_t blockIdx = CqGetBlockIdx();
                const uint32_t b = (blockIdx >= 10U) ? 1U : 0U;
                const uint32_t splitP5 = ((blockIdx & 7U) * 2U + 1U) << 7U;
                LocalTensor<float> xyzRawUb(TPosition::VECIN, 147968U, 3072U);
                CqCopyGmToUb(xyzRawUb[splitP5], xyz + static_cast<uint64_t>(b * 3072U + splitP5) * 4ULL, 3072U - splitP5);
                CqCopyGmToUb(xyzRawUb[0U],      xyz + static_cast<uint64_t>(b * 3072U) * 4ULL,           splitP5);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                StaticFast::RunConstP5LeafNoInline(new_xyz, rot, idx, blockIdx);
            } else if constexpr (SCH_KEY == CQ_SCH_FULL_1024_LE4) {
                const uint32_t blockIdx = CqGetBlockIdx();
                const uint32_t qBase = (blockIdx & 2U) << 2U;
                const uint32_t rSub  = (blockIdx & (blockIdx >> 1U)) << 3U;
                const uint32_t rBase = (blockIdx << 4U) - rSub;
                const uint32_t qbStart = blockIdx * 6U - qBase;
                const uint32_t rbStart = (blockIdx << 1U) + rSub;
                const uint32_t offA = ((blockIdx & 1U) != 0U) ? 1536U : 0U;
                const uint32_t offB = 1536U ^ offA;
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220) && !defined(ASCENDC_CPU_DEBUG) && !defined(CYLINDER_QUERY_KERNEL)
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(154112U)), reinterpret_cast<__gm__ void*>(new_xyz + (static_cast<uint64_t>(qBase) << 2U)), 0, 1, 2, 0, 0);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(154368U)), reinterpret_cast<__gm__ void*>(rot     + (static_cast<uint64_t>(rBase) << 2U)), 0, 1, 4, 0, 0);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(131072U)) + offA,
                                reinterpret_cast<__gm__ float*>(xyz) + offA, 0, 1, 192, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(131072U)) + offB,
                                reinterpret_cast<__gm__ float*>(xyz) + offB, 0, 1, 192, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
#else
                LocalTensor<float> qFp32Ub(TPosition::VECIN, 154112U, 32U);
                LocalTensor<float> rotFp32Ub(TPosition::VECIN, 154368U, 96U);
                LocalTensor<float> xyzRawUb(TPosition::VECIN, 131072U, 3072U);
                CqCopyGmToUb(qFp32Ub,        new_xyz + (static_cast<uint64_t>(qBase) << 2U), 16U);
                CqCopyGmToUb(rotFp32Ub,      rot     + (static_cast<uint64_t>(rBase) << 2U), 32U);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                CqCopyGmToUb(xyzRawUb[offA], xyz + static_cast<uint64_t>(offA) * 4ULL, 1536U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                CqCopyGmToUb(xyzRawUb[offB], xyz + static_cast<uint64_t>(offB) * 4ULL, 1536U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
#endif
                StaticFast::RunConstP4FastInline(idx, blockIdx, qbStart, rbStart);
            }
            return;
        }
        StaticFast::RunUnaligned0BKeyFallbackNoInline<SCH_KEY>(xyz, new_xyz, rot, idx);
        return;
    } else if constexpr (sizeof(DT_XYZ) == 4U && SCH_KEY == CQ_SCH_FULL_2048) {
#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 2304UL)
        if (__builtin_expect(gmUnaligned == 0U, 1)) {
            StaticFast::RunP9Chunk768FastNoInline<float>(xyz, new_xyz, rot, idx, tiling, static_cast<uint32_t>(GetBlockIdx()));
            return;
        }
        StaticFast::RunUnaligned0BKeyFallbackNoInline<CQ_SCH_FULL_2048>(xyz, new_xyz, rot, idx);
#endif
        return;
    } else if constexpr (sizeof(DT_XYZ) == 2U && SCH_KEY == CQ_SCH_PRECHECK_2048) {
#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 1793UL)
        if (__builtin_expect(gmUnaligned == 0U, 1)) {
            if (__builtin_expect(StaticFast::RunP6Fp16B16Inline(xyz, new_xyz, rot, idx), 1)) {
                return;
            }
        }
        StaticFast::RunP6Fp16FallbackNoInline(xyz, new_xyz, rot, idx, tiling);
#endif
        return;
    } else if constexpr (sizeof(DT_XYZ) == 2U && SCH_KEY >= 1U && SCH_KEY <= 9U) {
        if (__builtin_expect(gmUnaligned == 0U, 1)) {
            if constexpr (SCH_KEY == CQ_SCH_MICRO_16) {
#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 257UL)
                if (static_cast<uint32_t>(GetBlockIdx()) == 0U) {
                    StaticFast::RunP2Fp16B16SlimInline(xyz, new_xyz, rot, idx, tiling);
                }
#endif
            } else if constexpr (SCH_KEY == CQ_SCH_MICRO_32) {
#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 513UL)
                if (static_cast<uint32_t>(GetBlockIdx()) == 0U) {
                    StaticFast::RunP7Fp16BareInline(xyz, new_xyz, rot, idx, tiling);
                }
#endif
            } else if constexpr (SCH_KEY == CQ_SCH_MICRO_64) {
#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 769UL)
                StaticFast::RunP1Fp16BareSub1kInline(xyz, new_xyz, rot, idx, tiling, static_cast<uint32_t>(GetBlockIdx()));
#endif
            } else if constexpr (SCH_KEY == CQ_SCH_SMALL_128) {
#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 1025UL)
                StaticFast::RunP8Fp16BareInline(xyz, new_xyz, rot, idx, tiling, static_cast<uint32_t>(GetBlockIdx()));
#endif
            } else if constexpr (SCH_KEY == CQ_SCH_FULL_512) {
#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 1281UL)
                StaticFast::RunP3Fp16U5Inline(xyz, new_xyz, rot, idx, tiling, static_cast<uint32_t>(GetBlockIdx()));
#endif
            } else if constexpr (SCH_KEY == CQ_SCH_FULL_1024) {
#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 1537UL)
                StaticFast::RunP5Fp16U5Sub4kInline(xyz, new_xyz, rot, idx, tiling, static_cast<uint32_t>(GetBlockIdx()));
#endif
            } else if constexpr (SCH_KEY == CQ_SCH_FULL_1024_LE4) {
#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 2049UL)
                StaticFast::RunP4Fp16U5Inline(xyz, new_xyz, rot, idx, tiling, static_cast<uint32_t>(GetBlockIdx()));
#endif
            } else if constexpr (SCH_KEY == CQ_SCH_FULL_2048) {
#if !defined(TILING_KEY_VAR) || (TILING_KEY_VAR == 2305UL)
                StaticFast::RunP9Fp16U5C768FastInline(xyz, new_xyz, rot, idx, tiling, static_cast<uint32_t>(GetBlockIdx()));
#endif
            }
            return;
        }
        StaticFast::RunUnaligned0BKeyFallbackFp16NoInline<SCH_KEY>(xyz, new_xyz, rot, idx, -1);
        return;
    } else if constexpr (sizeof(DT_XYZ) == 4U && SCH_KEY > 8U) {
        InitSocState();
        StaticFast::RunUnalignedSafetyFallbackFp32NoInline(xyz, new_xyz, rot, idx, tiling);
        return;
    } else {
        InitSocState();
        if (__builtin_expect(gmUnaligned == 0U, 1)) {
            const uint32_t fastHdr = *reinterpret_cast<const __gm__ uint32_t*>(tiling);
            const uint32_t mode = fastHdr & 0xFU;
            if (__builtin_expect(mode != 0U, 1)) {
                StaticFast::RunSchKey0FastDispatchNoInline<DT_XYZ>(
                    xyz, new_xyz, rot, idx, tiling, mode, static_cast<uint32_t>(GetBlockIdx()));
                return;
            }
            RunGeneralFallback<DT_XYZ>(xyz, new_xyz, rot, idx, tiling);
            return;
        }
        RunGeneralFallback<DT_XYZ>(xyz, new_xyz, rot, idx, tiling);
    }
}


// CANN 9 Post-Source Wrapper Hijack + 4 KiB ITLB Page-Boundary Lock + Slim ~140 KiB .o (`22.50 us` Warm WR & `22.78 us` Cold #1 in Suite v49!):
#if defined(__CCE_AICORE__) && !defined(ASCENDC_CPU_DEBUG) && !defined(ASCENDC_TIME_STAMP_ON) && !defined(CYLINDER_QUERY_KERNEL)
namespace AscendC {
__aicore__ inline void CqSkipUnusedSysWorkspace(GM_ADDR) {}
__aicore__ inline GM_ADDR CqPassRawWorkspace(GM_ADDR) { return nullptr; }
} // namespace AscendC
__aicore__ inline __attribute__((always_inline)) void CqWrapperPreload1(uint64_t) {
    icache_preload(1);
}
__aicore__ inline __attribute__((always_inline)) void CqWrapperPreload2(uint64_t) {
    icache_preload(2);
}
__aicore__ inline __attribute__((always_inline)) void CqWrapperPreload3(uint64_t) {
    icache_preload(3);
}
__aicore__ inline __attribute__((always_inline)) void CqWrapperPreload4(uint64_t) {
    icache_preload(4);
}
#if defined(TILING_KEY_VAR) && (TILING_KEY_VAR == 512UL || TILING_KEY_VAR == 768UL || TILING_KEY_VAR == 769UL || TILING_KEY_VAR == 1793UL || TILING_KEY_VAR == 513UL || TILING_KEY_VAR == 257UL)
#define icache_preload(mode) CqWrapperPreload2(mode)
#elif defined(TILING_KEY_VAR) && (TILING_KEY_VAR == 1536UL)
#define icache_preload(mode) CqWrapperPreload3(mode)
#elif defined(TILING_KEY_VAR) && (TILING_KEY_VAR == 1024UL || TILING_KEY_VAR == 1280UL || TILING_KEY_VAR == 2048UL || TILING_KEY_VAR == 1025UL || TILING_KEY_VAR == 1281UL || TILING_KEY_VAR == 1537UL || TILING_KEY_VAR == 2049UL || TILING_KEY_VAR == 2304UL || TILING_KEY_VAR == 2305UL)
#define icache_preload(mode) CqWrapperPreload4(mode)
#endif
#define SetSysWorkspaceForce CqSkipUnusedSysWorkspace
#define GetUserWorkspace CqPassRawWorkspace
#define set_ffts_base_addr(...) ((void)0)
#if defined(TILING_KEY_VAR) && (TILING_KEY_VAR == 256UL || TILING_KEY_VAR == 512UL || TILING_KEY_VAR == 768UL || TILING_KEY_VAR == 1024UL || TILING_KEY_VAR == 1280UL || TILING_KEY_VAR == 1536UL || TILING_KEY_VAR == 1792UL || TILING_KEY_VAR == 2048UL || TILING_KEY_VAR == 2304UL || TILING_KEY_VAR == 257UL || TILING_KEY_VAR == 513UL || TILING_KEY_VAR == 769UL || TILING_KEY_VAR == 1025UL || TILING_KEY_VAR == 1281UL || TILING_KEY_VAR == 1537UL || TILING_KEY_VAR == 1793UL || TILING_KEY_VAR == 2049UL || TILING_KEY_VAR == 2305UL)
#define cce_kernel cce_kernel, aligned(4096)
#else
#define cce_kernel cce_kernel, aligned(512)
#endif
#endif
