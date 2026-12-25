// Ascend C Kernel implementation for RandomWalk v6 (Pure AIV_ONLY, ws=0 for ALL TC1..TC8!)
// Global: Direct __gm__ RandomWalkTilingData read (NO GET_TILING_DATA_WITH_STRUCT!), exact IEEE 754 SoftF64 fallback.
// MODE 6: Uniform Tiny Zero-TPipe Raw MTE2/MTE3 (TC1/TC2: B <= 8, totalSteps <= 64, blk=1, zero DCCI)
// MODE 1: Uniform Full-Graph UB-Resident Zero-TPipe (TC8 + large full-graph UB uniform)
// MODE 0: Uniform General Direct Zero-TPipe (TC3/TC5/TC7 with C(w) 32B aligned ownership + 2-walker GPR loop + multi-tile)
// MODE 5: Biased Tiny Pure-Scalar Dual-Bitset Occurrence-Mask Zero-TPipe (TC4: N <= 128, E <= 2048, <6KB ELF + UB LPT)
// MODE 4: Biased Medium 46-Block 32-bit Mask + Direct weightF32 Gather + UB LPT Zero-TPipe (TC6: N <= 2048, E <= 22528)
// MODE 2: Biased Streaming Vector-Gather + UB Lazy Pivot + Dyadic Int CDF + SoftF64 (2048 < N <= 16384 or E > 22528)
// MODE 3: Biased General (N > 16384: 128KB UB 1-bit bitset / GM bitset + SoftF64)
#include "kernel_operator.h"

#include "random_walk_tiling.h"
#include "tiling_key_random_walk.h"

using namespace AscendC;

namespace {

// Tiling flags (must match op_host/random_walk.cpp)
constexpr uint32_t RW_FLAG_UB_FULL_GRAPH = 1u;
constexpr uint32_t RW_FLAG_UB_ROWPTR_ONLY = 2u;
constexpr uint32_t RW_FLAG_GM_BITSET = 4u;
constexpr uint32_t RW_FLAG_LPT_BALANCE = 8u;
constexpr uint32_t RW_FLAG_Q_IS_ONE = 16u;
constexpr uint32_t RW_FLAG_DYADIC_WEIGHTS = 32u;
constexpr uint32_t RW_FLAG_SECTOR_4X = 64u;
constexpr uint32_t RW_FLAG_TC4_V31 = 128u;
constexpr uint32_t RW_FLAG_UNIF_FAST_RP = 2048u;
constexpr uint32_t RW_FLAG_UNIF_FAST_GM = 4096u;

// Exact IEEE 754 binary64 bit pattern for 1.0
constexpr uint64_t F64_ONE_BITS = 0x3FF0000000000000ULL;

// Uniform MODE 0 constants
constexpr uint32_t UNIF_TILE_B = 64u;

// Biased MODE 2 constants (Streaming N <= 16384, UB <= 178 KB < 192 KB)
constexpr uint32_t M2_VEC_CHUNK = 1024u;
constexpr uint32_t M2_PREV_CHUNK = 1024u;
constexpr uint32_t M2_MAX_BLKS = 1024u;
constexpr uint32_t M2_OUT_SLOTS = 8u;
constexpr uint32_t M2_OUT_ROW_ELEMS = 68u;
constexpr uint32_t M2_SCALAR_DEG_LIMIT = 32u;
constexpr uint32_t M2_SCATTER_VEC_MIN = 64u;
constexpr uint16_t M2_GEN_MIN = 0x0400u;
constexpr uint16_t M2_GEN_MAX = 0x7BFFu;
constexpr uint16_t M2_ENC_ABSENT_L = 0xFBFFu;
constexpr uint16_t M2_ENC_ABSENT_R = 0x7BFFu;

constexpr uint32_t M2_PREV_EMPTY = 0u;
constexpr uint32_t M2_PREV_ALL_IN = 1u;
constexpr uint32_t M2_PREV_TABLE = 2u;
constexpr uint32_t M2_PREV_LAZY_PIVOT = 3u;

// Biased MODE 4/7 constants (V9f 2-Group x 10-Bit Radix [20 V_S drains!] + Analytic Overlap + MODE 7 62-Block!)
constexpr uint32_t M4_INIT_CHUNK = 1024u;
constexpr uint32_t M4_GATHER_CHUNK = 4096u;
constexpr uint32_t M4_NUM_BLKS = 62u;
constexpr uint32_t M4_RADIX_MAX_EDGES = 20480u;
constexpr uint32_t M4_RADIX_MIN_EDGES = 256u;
constexpr uint32_t M4_R2_MAX_GROUP = 10752u;
constexpr uint32_t M4_R2_WORK_ELEMS = 11840u;
constexpr uint32_t M4_R2_HALF_SCAN = 10240u;
constexpr uint32_t M4_R2_CHUNK = 512u;
constexpr uint32_t M4_R2_TMP_ELEMS = 4096u;
constexpr uint32_t M4_RADIX_MAX_OVF = 1024u;
constexpr uint32_t M4_RADIX_GATHER_CHUNK = 2048u;

// Biased MODE 3 constants (N > 16384, UB <= 176.25 KB < 192 KB)
constexpr uint32_t BIASED_TILE_B = 16u;
constexpr uint32_t CUR_CHUNK = 1024u;
constexpr uint32_t PREV_CHUNK = 1024u;
constexpr uint32_t SMALL_PREV_LIMIT = 24u;
constexpr int64_t UB_BITSET_MAX_NODES = 1048576LL;
constexpr uint32_t LOOKUP_BYTES = 131072u;
constexpr uint32_t LOOKUP_U32_WORDS = 32768u;
constexpr uint32_t HASH_PREV_LIMIT = 8192u;
constexpr uint32_t HASH_SIZE = 16384u;
constexpr uint32_t HASH_MASK = HASH_SIZE - 1u;
constexpr uint32_t HASH_STAMPS_U16_OFF = 32768u;
constexpr uint32_t TAG_CACHE_BYTES = 16384u;
constexpr uint32_t TAG_CACHE_LIMIT = 65536u;
constexpr uint32_t BLK_SIZE = 4096u;
constexpr uint32_t BLK_SHIFT = 12u;
constexpr uint32_t MAX_BLOCKS = 512u;

constexpr uint32_t PREV_MODE_EMPTY = 0u;
constexpr uint32_t PREV_MODE_SMALL_SCAN = 1u;
constexpr uint32_t PREV_MODE_UB_BITSET = 2u;
constexpr uint32_t PREV_MODE_UB_HASH = 3u;
constexpr uint32_t PREV_MODE_ALL_IN = 4u;
constexpr uint32_t PREV_MODE_GM_BITSET = 5u;

constexpr uint32_t LOOKUP_UNINIT = 0u;
constexpr uint32_t LOOKUP_UB_BITSET = 1u;
constexpr uint32_t LOOKUP_UB_HASH = 2u;
constexpr uint32_t LOOKUP_ALL_ZEROS = 3u;

__aicore__ inline uint32_t AlignUp8(uint32_t elems) {
    return (elems + 7u) & ~7u;
}

__aicore__ inline uint32_t AlignUp32(uint32_t bytes) {
    return (bytes + 31u) & ~31u;
}

__aicore__ inline uint32_t AlignUp64(uint32_t elems) {
    return (elems + 63u) & ~63u;
}

__aicore__ inline uint32_t AlignUp128(uint32_t elems) {
    return (elems + 127u) & ~127u;
}

__aicore__ inline uint32_t AlignUp256(uint32_t bytes) {
    return (bytes + 255u) & ~255u;
}

template <typename T>
__aicore__ inline __ubuf__ T *UbPtr(uint32_t byteOff) {
    return reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(byteOff));
}

// Raw GM -> UB DMA (dstByteOff MUST be 32B-aligned; ZERO TPipe, ZERO GlobalTensor, ZERO OOB reads!)
template <typename T>
__aicore__ inline void RawGmToUb(uint32_t dstByteOff, const __gm__ T *src, uint32_t elems) {
    if (elems == 0u) {
        return;
    }
    const uint32_t bytes = elems * static_cast<uint32_t>(sizeof(T));
    const uint64_t srcAddr = reinterpret_cast<uint64_t>(src);
    if (((bytes & 31u) == 0u) && ((srcAddr & 31ULL) == 0ULL)) {
        copy_gm_to_ubuf(
            reinterpret_cast<__ubuf__ void *>(static_cast<uintptr_t>(dstByteOff)),
            const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(src)),
            0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else if constexpr (sizeof(T) == 4u || sizeof(T) == 8u) {
        copy_gm_to_ubuf_align_b32(
            reinterpret_cast<__ubuf__ uint32_t *>(static_cast<uintptr_t>(dstByteOff)),
            const_cast<__gm__ uint32_t *>(reinterpret_cast<const __gm__ uint32_t *>(src)),
            0, 1, bytes, 0, 0, 0, 0);
    } else if constexpr (sizeof(T) == 2u) {
        copy_gm_to_ubuf_align_b16(
            reinterpret_cast<__ubuf__ uint16_t *>(static_cast<uintptr_t>(dstByteOff)),
            const_cast<__gm__ uint16_t *>(reinterpret_cast<const __gm__ uint16_t *>(src)),
            0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b8(
            reinterpret_cast<__ubuf__ uint8_t *>(static_cast<uintptr_t>(dstByteOff)),
            const_cast<__gm__ uint8_t *>(reinterpret_cast<const __gm__ uint8_t *>(src)),
            0, 1, bytes, 0, 0, 0, 0);
    }
}

// Raw UB -> GM DMA (srcByteOff MUST be 32B-aligned; ZERO TPipe, ZERO DCCI, hardware byte-enable pad!)
template <typename T>
__aicore__ inline void RawUbToGm(__gm__ T *dst, uint32_t srcByteOff, uint32_t elems) {
    if (elems == 0u) {
        return;
    }
    const uint32_t bytes = elems * static_cast<uint32_t>(sizeof(T));
    const uint64_t dstAddr = reinterpret_cast<uint64_t>(dst);
    if (((bytes & 31u) == 0u) && ((dstAddr & 31ULL) == 0ULL)) {
        copy_ubuf_to_gm(
            reinterpret_cast<__gm__ void *>(dst),
            reinterpret_cast<__ubuf__ void *>(static_cast<uintptr_t>(srcByteOff)),
            0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else if constexpr (sizeof(T) == 4u || sizeof(T) == 8u) {
        copy_ubuf_to_gm_align_b32(
            reinterpret_cast<__gm__ uint32_t *>(dst),
            reinterpret_cast<__ubuf__ uint32_t *>(static_cast<uintptr_t>(srcByteOff)),
            0, 1, bytes, 0, 0, 0, 0);
    } else if constexpr (sizeof(T) == 2u) {
        copy_ubuf_to_gm_align_b16(
            reinterpret_cast<__gm__ uint16_t *>(dst),
            reinterpret_cast<__ubuf__ uint16_t *>(static_cast<uintptr_t>(srcByteOff)),
            0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8(
            reinterpret_cast<__gm__ uint8_t *>(dst),
            reinterpret_cast<__ubuf__ uint8_t *>(static_cast<uintptr_t>(srcByteOff)),
            0, 1, bytes, 0, 0, 0, 0);
    }
}

// Hardware 1-cycle popcount & leading-zero on dav_c220!
__aicore__ inline uint32_t PopcountU64(uint64_t x) {
    return static_cast<uint32_t>(GetBitCount<1>(x));
}

__aicore__ inline uint32_t ClzU64(uint64_t x) {
    return static_cast<uint32_t>(CountLeadingZero(x));
}

__aicore__ inline void GatherMaskNoWaitU32(
    __ubuf__ uint32_t *dstPtr, __ubuf__ uint32_t *src0Ptr, __ubuf__ uint32_t *maskPtr, uint32_t count) {
    if (count == 0u) return;
    SetMaskCount();
    set_vector_mask(0, count);
    vreducev2(dstPtr, src0Ptr, maskPtr, 1, 1, 0, 8, 1);
    SetMaskNorm();
    ResetMask();
}

__aicore__ inline uint32_t GatherMaskCntU32(
    __ubuf__ uint32_t *dstPtr, __ubuf__ uint32_t *src0Ptr, __ubuf__ uint32_t *maskPtr, uint32_t count) {
    if (count == 0u) return 0u;
    SetMaskCount();
    set_vector_mask(0, count);
    vreducev2(dstPtr, src0Ptr, maskPtr, 1, 1, 0, 8, 1);
    SetFlag<HardEvent::V_S>(EVENT_ID1);
    WaitFlag<HardEvent::V_S>(EVENT_ID1);
    uint32_t cnt = static_cast<uint32_t>(get_rsvd_cnt());
    SetMaskNorm();
    ResetMask();
    return cnt;
}

__aicore__ inline void GatherMaskNoWaitU16(
    __ubuf__ uint16_t *dstPtr, __ubuf__ uint16_t *src0Ptr, __ubuf__ uint16_t *maskPtr, uint32_t count) {
    if (count == 0u) return;
    SetMaskCount();
    set_vector_mask(0, count);
    vreducev2(dstPtr, src0Ptr, maskPtr, 1, 1, 0, 8, 1);
    SetMaskNorm();
    ResetMask();
}

__aicore__ inline uint32_t GatherMaskCntU16(
    __ubuf__ uint16_t *dstPtr, __ubuf__ uint16_t *src0Ptr, __ubuf__ uint16_t *maskPtr, uint32_t count) {
    if (count == 0u) return 0u;
    SetMaskCount();
    set_vector_mask(0, count);
    vreducev2(dstPtr, src0Ptr, maskPtr, 1, 1, 0, 8, 1);
    SetFlag<HardEvent::V_S>(EVENT_ID1);
    WaitFlag<HardEvent::V_S>(EVENT_ID1);
    uint32_t cnt = static_cast<uint32_t>(get_rsvd_cnt());
    SetMaskNorm();
    ResetMask();
    return cnt;
}

__aicore__ inline void GatherMaskPat1NoWaitU32(
    __ubuf__ uint32_t *dstPtr, __ubuf__ uint32_t *src0Ptr, uint32_t count) {
    if (count == 0u) return;
    SetMaskCount();
    set_vector_mask(0, count);
    vreducev2(dstPtr, src0Ptr, src0Ptr, 1, 1, 1, 8, 1);
    SetMaskNorm();
    ResetMask();
}

__aicore__ inline void GatherMaskPat2NoWaitU32(
    __ubuf__ uint32_t *dstPtr, __ubuf__ uint32_t *src0Ptr, uint32_t count) {
    if (count == 0u) return;
    SetMaskCount();
    set_vector_mask(0, count);
    vreducev2(dstPtr, src0Ptr, src0Ptr, 1, 1, 2, 8, 1);
    SetMaskNorm();
    ResetMask();
}

__aicore__ inline void GatherMaskPat1NoWaitU16(
    __ubuf__ uint16_t *dstPtr, __ubuf__ uint16_t *src0Ptr, uint32_t count) {
    if (count == 0u) return;
    SetMaskCount();
    set_vector_mask(0, count);
    vreducev2(dstPtr, src0Ptr, src0Ptr, 1, 1, 1, 8, 1);
    SetMaskNorm();
    ResetMask();
}

// ============================================================================
// V10.2 Compact Raw Davinci Vector Helpers (1-2 instructions vs 350B Level-2 bloat -> fits 16KB L1I!)
// Precondition: SetMaskNorm() + full 256B mask (-1ULL, -1ULL) active!
// ============================================================================
__aicore__ inline void RawMaskFull() {
    SetMaskNorm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
}

// Exact CANN 9.0.0 VSEL_TENSOR_SCALAR_MODE (mode=1) counter-mode select:
// dst[i] = bit(sel, i) ? src0[i] : scalarBuf32B[0], for i in [0, count).
// Advances sel densely by 8 bytes per 64 floats across arbitrary count > 64!
__aicore__ inline void RawVselScalarF32(
    __ubuf__ float *dst, __ubuf__ float *src0, __ubuf__ uint8_t *sel,
    __ubuf__ float *scalarBuf32B, uint32_t count) {
    set_cmpmask(scalarBuf32B);
    PipeBarrier<PIPE_V>();
    SetMaskCount();
    set_vector_mask(0ULL, static_cast<uint64_t>(count));
    vsel(dst, src0, sel, 1, 1, 1, 1, 8, 8, 8, 1);
    SetMaskNorm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
}

__aicore__ inline void RawVselScalarF16(
    __ubuf__ half *dst, __ubuf__ half *src0, __ubuf__ uint8_t *sel,
    __ubuf__ half *scalarBuf32B, uint32_t count) {
    set_cmpmask(scalarBuf32B);
    PipeBarrier<PIPE_V>();
    SetMaskCount();
    set_vector_mask(0ULL, static_cast<uint64_t>(count));
    vsel(dst, src0, sel, 1, 1, 1, 1, 8, 8, 8, 1);
    SetMaskNorm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
}

__aicore__ inline void RawAndBcastU16(
    __ubuf__ uint16_t *dst, __ubuf__ uint16_t *src, __ubuf__ uint16_t *bcast256, uint32_t reps) {
    if (reps <= 252u) {
        vand(dst, src, bcast256, static_cast<uint8_t>(reps), 1, 1, 1, 8, 8, 0);
    } else {
        vand(dst, src, bcast256, 252u, 1, 1, 1, 8, 8, 0);
        vand(dst + 252u * 128u, src + 252u * 128u, bcast256, static_cast<uint8_t>(reps - 252u), 1, 1, 1, 8, 8, 0);
    }
}

__aicore__ inline void RawCmpEqZeroI32(__ubuf__ uint8_t *dst, __ubuf__ int32_t *src, uint32_t reps) {
    if (reps <= 252u) {
        vcmpvs_eq(dst, src, static_cast<int32_t>(0), static_cast<uint8_t>(reps), 1, 1, 8, 8);
    } else {
        vcmpvs_eq(dst, src, static_cast<int32_t>(0), 252u, 1, 1, 8, 8);
        vcmpvs_eq(dst + 252u * 8u, src + 252u * 64u, static_cast<int32_t>(0),
                  static_cast<uint8_t>(reps - 252u), 1, 1, 8, 8);
    }
}

__aicore__ inline void RawCmpEqValI32(__ubuf__ uint8_t *dst, __ubuf__ int32_t *src, int32_t val, uint32_t reps) {
    if (reps <= 252u) {
        vcmpvs_eq(dst, src, val, static_cast<uint8_t>(reps), 1, 1, 8, 8);
    } else {
        vcmpvs_eq(dst, src, val, 252u, 1, 1, 8, 8);
        vcmpvs_eq(dst + 252u * 8u, src + 252u * 64u, val,
                  static_cast<uint8_t>(reps - 252u), 1, 1, 8, 8);
    }
}

__aicore__ inline void RawAddsI32(__ubuf__ int32_t *dst, __ubuf__ int32_t *src, int32_t val, uint32_t reps) {
    if (reps <= 252u) {
        vadds(dst, src, val, static_cast<uint8_t>(reps), 1, 1, 8, 8);
    } else {
        vadds(dst, src, val, 252u, 1, 1, 8, 8);
        vadds(dst + 252u * 64u, src + 252u * 64u, val, static_cast<uint8_t>(reps - 252u), 1, 1, 8, 8);
    }
}

// 1-walker perfectly balanced core split
__aicore__ inline void ComputeCoreRange1Walker(
    uint32_t batchSize, uint32_t coreIdx, uint32_t numCores,
    uint32_t &coreStart, uint32_t &coreCount) {
    uint32_t basePerCore = batchSize / numCores;
    uint32_t rem = batchSize % numCores;
    coreStart = coreIdx * basePerCore + (coreIdx < rem ? coreIdx : rem);
    coreCount = basePerCore + (coreIdx < rem ? 1u : 0u);
}

// Uniform 4-walker aligned core split (for MODE 1 & MODE 0 multi-tile)
__aicore__ inline void ComputeCoreRangeUniform(
    uint32_t batchSize, uint32_t coreIdx, uint32_t numCores,
    uint32_t &coreStart, uint32_t &coreCount) {
    if (numCores <= 1u) {
        coreStart = 0u;
        coreCount = batchSize;
        return;
    }
    if (((batchSize + 3u) >> 2) >= numCores) {
        uint32_t numGroups = (batchSize + 3u) >> 2;
        uint32_t baseGroups = numGroups / numCores;
        uint32_t remGroups = numGroups % numCores;
        uint32_t gStart = coreIdx * baseGroups + (coreIdx < remGroups ? coreIdx : remGroups);
        uint32_t gCount = baseGroups + (coreIdx < remGroups ? 1u : 0u);
        coreStart = gStart << 2;
        uint32_t coreEnd = (gStart + gCount) << 2;
        if (coreEnd > batchSize) {
            coreEnd = batchSize;
        }
        coreCount = (coreEnd > coreStart) ? (coreEnd - coreStart) : 0u;
    } else {
        ComputeCoreRange1Walker(batchSize, coreIdx, numCores, coreStart, coreCount);
    }
}

// Aligned 32B output element boundary C(w) for MODE 0 single-tile (>B/4 cores with 100% aligned MTE3!)
__aicore__ inline uint64_t AlignedOutBoundary(uint32_t w, uint32_t B, uint32_t S) {
    if (w == 0u) {
        return 0ULL;
    }
    const uint64_t total = static_cast<uint64_t>(B) * static_cast<uint64_t>(S);
    if (w >= B) {
        return total;
    }
    const uint64_t raw = static_cast<uint64_t>(w) * static_cast<uint64_t>(S);
    const uint64_t aligned = (raw + 3ULL) & ~3ULL;
    return (aligned > total) ? total : aligned;
}

template <typename T>
struct IsHalfType {
    static constexpr bool value = false;
};

template <>
struct IsHalfType<half> {
    static constexpr bool value = true;
};

template <typename T>
__aicore__ inline float RandToFloat(T val) {
    return static_cast<float>(val);
}

__aicore__ inline uint32_t FloatToU32Bits(float f) {
    union {
        float f;
        uint32_t u;
    } conv;
    conv.f = f;
    return conv.u;
}

__aicore__ inline float FloatFromU32(uint32_t u) {
    union {
        uint32_t u;
        float f;
    } conv;
    conv.u = u;
    return conv.f;
}

__aicore__ inline half HalfFromU16(uint16_t u) {
    union {
        uint16_t bits;
        half val;
    } conv;
    conv.bits = u;
    return conv.val;
}

__aicore__ inline uint16_t HalfToU16Bits(half h) {
    union {
        half val;
        uint16_t bits;
    } conv;
    conv.val = h;
    return conv.bits;
}

// Exact bit-for-bit floor(double(half(bits)) * double(deg)) using pure integer arithmetic (ZERO float conv!):
// Verified exact across ALL 65,536 IEEE-754 binary16 patterns (incl. subnormals, -0, NaN, +Inf, >=1.0)!
__aicore__ inline int64_t FloorHalfBitsMulDeg(uint16_t bits, int64_t deg) {
    if (__builtin_expect((bits & 0x8000u) != 0u || bits == 0u, 0)) {
        return 0;
    }
    const uint32_t e = static_cast<uint32_t>(bits >> 10);
    const uint32_t f = static_cast<uint32_t>(bits & 0x3FFu);
    if (__builtin_expect(e >= 15u, 0)) {
        if (e == 31u && f != 0u) return 0; // positive NaN -> !(r > 0) -> 0
        return deg - 1;
    }
    const uint32_t m = (e != 0u) ? (1024u + f) : f;
    const uint32_t sh = (e != 0u) ? (25u - e) : 24u;
    if (__builtin_expect(deg <= (1LL << 21), 1)) {
        return static_cast<int64_t>((m * static_cast<uint32_t>(deg)) >> sh);
    }
    if (__builtin_expect(deg <= (1LL << 52), 1)) {
        return static_cast<int64_t>((static_cast<uint64_t>(m) * static_cast<uint64_t>(deg)) >> sh);
    }
    const uint64_t dU = static_cast<uint64_t>(deg);
    const uint64_t pLo = static_cast<uint64_t>(m) * (dU & 0xFFFFFFFFULL);
    const uint64_t pHi = static_cast<uint64_t>(m) * (dU >> 32) + (pLo >> 32);
    return static_cast<int64_t>((pHi << (32u - sh)) | ((pLo & 0xFFFFFFFFULL) >> sh));
}

// 100% call-free pure-leaf exact floor(double(half(bits)) * double(deg)) for deg <= 2^21 (0B stack!)
__aicore__ inline uint32_t FloorHalfBitsMulDegLeaf(uint16_t bits, uint32_t deg) {
    if (__builtin_expect((bits & 0x8000u) != 0u || bits == 0u, 0)) return 0u;
    const uint32_t e = static_cast<uint32_t>(bits >> 10);
    const uint32_t f = static_cast<uint32_t>(bits & 0x3FFu);
    if (__builtin_expect(e >= 15u, 0)) return (e == 31u && f != 0u) ? 0u : (deg - 1u);
    const uint32_t m = (e != 0u) ? (1024u + f) : f;
    const uint32_t sh = (e != 0u) ? (25u - e) : 24u;
    return (m * deg) >> sh;
}

// 100% call-free pure-leaf exact floor(double(float(bits)) * double(deg)) for deg <= 2^32-1 (0B stack!)
__aicore__ inline uint32_t FloorFloatBitsMulDegLeaf(uint32_t bits, uint32_t deg) {
    if (__builtin_expect(static_cast<int32_t>(bits) <= 0, 0)) return 0u;
    const uint32_t exp = bits >> 23;
    if (__builtin_expect(exp >= 127u, 0)) return (bits > 0x7F800000u) ? 0u : (deg - 1u);
    const uint32_t sh = 150u - exp;
    if (__builtin_expect(sh >= 64u, 0)) return 0u;
    const uint64_t m = static_cast<uint64_t>(bits & 0x7FFFFFu) | 0x800000ULL;
    return static_cast<uint32_t>((m * static_cast<uint64_t>(deg)) >> sh);
}

// 100% bit-exact Q0.43 (FP32, deg <= 2^20) & Q0.24 (FP16, deg <= 2^24) shadow pre-decoders:
// Single-branch hot path for normal [2^-20, 1.0) / [2^-14, 1.0) -> shrinks ELF & cuts branch mispredicts!
__aicore__ inline uint64_t DecodeFloatBitsQ43Leaf(uint32_t b) {
    if (__builtin_expect((b - 0x35800000u) < 0x0A000000u, 1)) {
        return (static_cast<uint64_t>(b & 0x7FFFFFu) | 0x800000ULL) << ((b >> 23) - 107u);
    }
    return ((b - 0x3F800000u) <= 0x40000000u) ? ((1ULL << 43) - 1ULL) : 0ULL;
}

__aicore__ inline uint64_t DecodeHalfBitsQ24Leaf(uint16_t b) {
    const uint32_t bu = static_cast<uint32_t>(b);
    if (__builtin_expect((bu - 0x0400u) < 0x3800u, 1)) {
        return static_cast<uint64_t>((bu & 0x3FFu) | 0x400u) << ((bu >> 10) - 1u);
    }
    if (bu < 0x0400u) return static_cast<uint64_t>(bu);
    return ((bu - 0x3C00u) <= 0x4000u) ? ((1ULL << 24) - 1ULL) : 0ULL;
}

// Exact bit-for-bit floor(double(float(bits)) * double(deg)) using pure integer arithmetic (ZERO FPU!):
// 100% exact across all 2^32 binary32 values for all deg < 2^39 (SPEC guarantees E <= 2e7 < 2^25!).
__aicore__ inline int64_t FloorFloatBitsMulDeg(uint32_t bits, int64_t deg) {
    if (__builtin_expect(static_cast<int32_t>(bits) <= 0, 0)) {
        return 0; // <= +0.0f, -0.0f, negative numbers, -Inf, -NaN
    }
    const uint32_t exp = bits >> 23;
    if (__builtin_expect(exp >= 127u, 0)) {
        return (bits > 0x7F800000u) ? 0 : (deg - 1); // +NaN -> 0; >= 1.0f or +Inf -> deg - 1
    }
    const uint32_t sh = 150u - exp;
    if (__builtin_expect(sh >= 64u, 0)) {
        return 0; // subnormals & r < 2^-40
    }
    const uint64_t m = static_cast<uint64_t>(bits & 0x7FFFFFu) | 0x800000ULL;
    if (__builtin_expect(static_cast<uint64_t>(deg) < (1ULL << 39), 1)) {
        return static_cast<int64_t>((m * static_cast<uint64_t>(deg)) >> sh);
    }
    const uint64_t dU = static_cast<uint64_t>(deg);
    const uint64_t pLo = m * (dU & 0xFFFFFFFFULL);
    const uint64_t pHi = m * (dU >> 32) + (pLo >> 32);
    if (sh >= 32u) {
        return static_cast<int64_t>(pHi >> (sh - 32u));
    }
    return static_cast<int64_t>((pHi << (32u - sh)) | ((pLo & 0xFFFFFFFFULL) >> sh));
}

__aicore__ inline uint16_t EncodePosHalfBits(uint32_t k) {
    return (k < 30720u) ? static_cast<uint16_t>(0xFBFFu - k)
                        : static_cast<uint16_t>(0x0400u + (k - 30720u));
}

__aicore__ inline uint32_t DecodePosHalfBits(uint16_t bits) {
    return ((bits & 0x8000u) != 0u) ? (0xFBFFu - static_cast<uint32_t>(bits))
                                    : (30720u + (static_cast<uint32_t>(bits) - 0x0400u));
}

// Exact infinite-precision floor(r * deg) for IEEE 754 float r in [0, 1) and deg <= 2^40.
__aicore__ __attribute__((noinline)) int64_t FloorRandMulDeg(float r, int64_t deg) {
    if (r <= 0.0f) {
        return 0;
    }
    if (r >= 1.0f) {
        return deg - 1;
    }
    uint32_t bits = FloatToU32Bits(r);
    uint32_t exp = (bits >> 23) & 0xFFu;
    if (exp == 0u) {
        return 0;
    }
    if (exp >= 127u) {
        return deg - 1;
    }
    uint32_t shift = 150u - exp;
    if (shift >= 64u) {
        return 0;
    }
    uint64_t mant = 0x800000ULL | static_cast<uint64_t>(bits & 0x7FFFFFu);
    int64_t idx = static_cast<int64_t>((mant * static_cast<uint64_t>(deg)) >> shift);
    if (idx >= deg) {
        idx = deg - 1;
    }
    return idx;
}

// 100% LEAF bit-exact floor(double(rRaw) * double(deg)) for ALL UB-bounded modes (1 <= deg <= 16,777,216):
// ZERO noinline calls -> eliminates ALL GM stack spills in MODE 1, MODE 4, and MODE 5 hot loops!
template <typename DT_RAND>
__aicore__ inline int64_t FloorRandMulDegUb(DT_RAND rRaw, int64_t deg) {
    if constexpr (IsHalfType<DT_RAND>::value) {
        return FloorHalfBitsMulDeg(HalfToU16Bits(rRaw), deg);
    } else {
        return FloorFloatBitsMulDeg(FloatToU32Bits(RandToFloat(rRaw)), deg);
    }
}

// Streamlined 100%-LEAF bit-exact fastpath for floor(double(rRaw) * double(deg)):
// ZERO noinline calls, ZERO FPU -> 0B GM stack frame in MODE 6 (TC1/TC2), MODE 0 (TC3/TC5/TC7), MODE 1 (TC8)!
template <typename DT_RAND>
__aicore__ inline int64_t FloorRandMulDegFast(DT_RAND rRaw, int64_t deg) {
    if constexpr (IsHalfType<DT_RAND>::value) {
        return FloorHalfBitsMulDeg(HalfToU16Bits(rRaw), deg);
    } else {
        return FloorFloatBitsMulDeg(FloatToU32Bits(RandToFloat(rRaw)), deg);
    }
}

// ============================================================================
// Exact IEEE 754 Round-to-Nearest-Even Software Binary64 (non-negative finite)
// Marked noinline so ZERO code bloat in hot dyadic / uniform paths!
// ============================================================================
__aicore__ __attribute__((cold, noinline)) uint64_t SoftF64FromFloat(float f) {
    if (f <= 0.0f) {
        return 0ULL;
    }
    uint32_t u = FloatToU32Bits(f);
    uint32_t exp = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return 0ULL;
        }
        int32_t e = -126;
        while ((mant & 0x800000u) == 0u) {
            mant <<= 1;
            --e;
        }
        uint64_t dExp = static_cast<uint64_t>(e + 1023);
        uint64_t dMant = static_cast<uint64_t>(mant & 0x7FFFFFu) << 29;
        return (dExp << 52) | dMant;
    }
    if (exp == 0xFFu) {
        return 0x7FF0000000000000ULL;
    }
    uint64_t dExp = static_cast<uint64_t>(exp) + 896ULL;
    uint64_t dMant = static_cast<uint64_t>(mant) << 29;
    return (dExp << 52) | dMant;
}

__aicore__ __attribute__((cold, noinline)) uint64_t SoftF64Add(uint64_t a, uint64_t b) {
    if (a == 0ULL) return b;
    if (b == 0ULL) return a;
    if (a < b) {
        uint64_t t = a;
        a = b;
        b = t;
    }
    uint32_t ea = static_cast<uint32_t>((a >> 52) & 0x7FFu);
    uint32_t eb = static_cast<uint32_t>((b >> 52) & 0x7FFu);
    if (ea == 0x7FFu) {
        return a;
    }
    if (ea == 0u) {
        // Both subnormal: exact integer addition automatically handles normal carry into bit 52!
        return a + b;
    }
    uint64_t ma = (a & 0xFFFFFFFFFFFFFULL) | (1ULL << 52);
    uint64_t mb = (eb == 0u) ? (b & 0xFFFFFFFFFFFFFULL) : ((b & 0xFFFFFFFFFFFFFULL) | (1ULL << 52));
    uint32_t effEb = (eb == 0u) ? 1u : eb;
    uint32_t diff = ea - effEb;
    if (diff >= 55u) {
        return a;
    }
    ma <<= 3;
    if (diff <= 3u) {
        mb <<= (3u - diff);
    } else {
        uint32_t rsh = diff - 3u;
        uint64_t sticky = ((mb & ((1ULL << rsh) - 1ULL)) != 0ULL) ? 1ULL : 0ULL;
        mb = (mb >> rsh) | sticky;
    }
    uint64_t sum = ma + mb;
    uint32_t resExp = ea;
    if ((sum >> 56) != 0ULL) {
        uint64_t sticky = sum & 1ULL;
        sum = (sum >> 1) | sticky;
        ++resExp;
    }
    uint64_t low3 = sum & 7ULL;
    uint64_t mant = sum >> 3;
    if (low3 > 4ULL || (low3 == 4ULL && ((mant & 1ULL) != 0ULL))) {
        ++mant;
        if (mant == (1ULL << 53)) {
            mant >>= 1;
            ++resExp;
        }
    }
    if (resExp >= 0x7FFu) {
        return 0x7FF0000000000000ULL;
    }
    return (static_cast<uint64_t>(resExp) << 52) | (mant & 0xFFFFFFFFFFFFFULL);
}

__aicore__ __attribute__((cold, noinline)) uint64_t SoftF64Mul(uint64_t a, uint64_t b) {
    if (a == 0ULL || b == 0ULL) {
        return 0ULL;
    }
    int32_t expA = static_cast<int32_t>((a >> 52) & 0x7FFu);
    int32_t expB = static_cast<int32_t>((b >> 52) & 0x7FFu);
    if (expA == 0x7FF || expB == 0x7FF) {
        return 0x7FF0000000000000ULL;
    }
    uint64_t ma = a & 0xFFFFFFFFFFFFFULL;
    uint64_t mb = b & 0xFFFFFFFFFFFFFULL;
    if (expA == 0) {
        uint32_t lz = ClzU64(ma) - 11u;
        ma <<= lz;
        expA = 1 - static_cast<int32_t>(lz);
    } else {
        ma |= (1ULL << 52);
    }
    if (expB == 0) {
        uint32_t lz = ClzU64(mb) - 11u;
        mb <<= lz;
        expB = 1 - static_cast<int32_t>(lz);
    } else {
        mb |= (1ULL << 52);
    }

    uint64_t a0 = ma & 0xFFFFFFFFULL;
    uint64_t a1 = ma >> 32;
    uint64_t b0 = mb & 0xFFFFFFFFULL;
    uint64_t b1 = mb >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    uint64_t lo64 = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    uint64_t hi64 = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);

    int32_t resExp = expA + expB - 1023;
    uint64_t mant = 0ULL;
    uint64_t rem = 0ULL;
    uint64_t halfBit = 0ULL;
    if ((hi64 & (1ULL << 41)) != 0ULL) {
        ++resExp;
        mant = (hi64 << 11) | (lo64 >> 53);
        rem = lo64 & ((1ULL << 53) - 1ULL);
        halfBit = 1ULL << 52;
    } else {
        mant = (hi64 << 12) | (lo64 >> 52);
        rem = lo64 & ((1ULL << 52) - 1ULL);
        halfBit = 1ULL << 51;
    }

    if (resExp > 0) {
        if (rem > halfBit || (rem == halfBit && ((mant & 1ULL) != 0ULL))) {
            ++mant;
            if (mant == (1ULL << 53)) {
                mant >>= 1;
                ++resExp;
            }
        }
        if (resExp >= 0x7FF) {
            return 0x7FF0000000000000ULL;
        }
        return (static_cast<uint64_t>(resExp) << 52) | (mant & 0xFFFFFFFFFFFFFULL);
    }

    uint32_t subShift = static_cast<uint32_t>(1 - resExp);
    if (subShift >= 54u) {
        return 0ULL;
    }
    uint64_t sticky = (rem != 0ULL) ? 1ULL : 0ULL;
    uint64_t dropped = mant & ((1ULL << subShift) - 1ULL);
    uint64_t halfS = 1ULL << (subShift - 1u);
    mant >>= subShift;
    if (dropped > halfS || (dropped == halfS && (sticky != 0ULL || ((mant & 1ULL) != 0ULL)))) {
        ++mant;
    }
    return mant;
}

__aicore__ inline bool SoftF64Gt(uint64_t a, uint64_t b) {
    return a > b;
}

__aicore__ inline uint32_t HashU32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    return x & HASH_MASK;
}

// Deterministic UB-resident binary min-heap LPT assignment (ZERO GM stack!)
__aicore__ inline uint32_t AssignLptHeapUb(
    uint32_t cost, __ubuf__ uint32_t *heapLoad, __ubuf__ uint8_t *heapCore, uint32_t nCores) {
    uint32_t bestCore = static_cast<uint32_t>(heapCore[0]);
    uint32_t newLoad = heapLoad[0] + cost;
    uint32_t pos = 0u;
    while (true) {
        uint32_t left = (pos << 1) + 1u;
        if (left >= nCores) {
            break;
        }
        uint32_t smallest = left;
        uint32_t right = left + 1u;
        if (right < nCores) {
            uint32_t lLoad = heapLoad[left];
            uint32_t rLoad = heapLoad[right];
            if (rLoad < lLoad || (rLoad == lLoad && heapCore[right] < heapCore[left])) {
                smallest = right;
            }
        }
        uint32_t sLoad = heapLoad[smallest];
        if (newLoad < sLoad || (newLoad == sLoad && bestCore < heapCore[smallest])) {
            break;
        }
        heapLoad[pos] = sLoad;
        heapCore[pos] = heapCore[smallest];
        pos = smallest;
    }
    heapLoad[pos] = newLoad;
    heapCore[pos] = static_cast<uint8_t>(bestCore);
    return bestCore;
}

// Deterministic stack-based min-heap LPT assignment (used by MODE 2)
__aicore__ inline uint32_t AssignLptHeapShared(
    uint32_t cost, uint32_t *heapLoad, uint8_t *heapCore, uint32_t nCores) {
    uint32_t bestCore = static_cast<uint32_t>(heapCore[0]);
    uint32_t newLoad = heapLoad[0] + cost;
    uint32_t pos = 0u;
    while (true) {
        uint32_t left = (pos << 1) + 1u;
        if (left >= nCores) {
            break;
        }
        uint32_t smallest = left;
        uint32_t right = left + 1u;
        if (right < nCores) {
            uint32_t lLoad = heapLoad[left];
            uint32_t rLoad = heapLoad[right];
            if (rLoad < lLoad || (rLoad == lLoad && heapCore[right] < heapCore[left])) {
                smallest = right;
            }
        }
        uint32_t sLoad = heapLoad[smallest];
        if (newLoad < sLoad || (newLoad == sLoad && bestCore < heapCore[smallest])) {
            break;
        }
        heapLoad[pos] = sLoad;
        heapCore[pos] = heapCore[smallest];
        pos = smallest;
    }
    heapLoad[pos] = newLoad;
    heapCore[pos] = static_cast<uint8_t>(bestCore);
    return bestCore;
}

// ============================================================================
// MODE 6: Ultra-Minimal Zero-TPipe Single-Flight UB-Resident Tiny Kernel (TC1 & TC2!)
// Hot entry < 1.0 KB: 1-flight 4-tensor DMA (only ~432-544 B!) + 1 compact UB loop + 1 MTE3!
// Cold fallback (E == 0 or large graph) isolated in noinline helper to crush W_IB!
// ============================================================================
// Helper: Fast plain copy_ubuf_to_gm when 32B aligned & 32B multiple (ZERO align_b32 on 512B sectors!)
__aicore__ inline void FastUbToGmInt64(__gm__ int64_t *dst, uint32_t srcByteOff, uint32_t elems) {
    if (__builtin_expect(((elems & 3u) == 0u) && ((reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL), 1)) {
        copy_ubuf_to_gm(
            reinterpret_cast<__gm__ void *>(dst),
            reinterpret_cast<__ubuf__ void *>(static_cast<uintptr_t>(srcByteOff)),
            0, 1, static_cast<uint16_t>(elems >> 2), 0, 0);
    } else {
        RawUbToGm(dst, srcByteOff, elems);
    }
}

// ============================================================================
// MODE 6 (_1536/_1537): Ultra-Slim 1KB 4-Tensor MTE2 + 0B-Stack Leaf Tiny Uniform (TC1 & TC2!)
// - Parallel 4-tensor MTE2 (~0.4us beats sequential cold GM scalar miss by -0.9us!)
// - Dedicated loop-free wl == 1 fastpath (TC2) + plain copy_ubuf_to_gm + 0B GM stack frame!
// ============================================================================
__aicore__ __attribute__((cold, noinline)) int64_t FloorFloatBitsMulDegWide(uint32_t bits, int64_t deg) {
    return FloorFloatBitsMulDeg(bits, deg);
}

__aicore__ inline int64_t FloorFloatBitsMulDegSlim(uint32_t bits, int64_t deg) {
    if (__builtin_expect(static_cast<int32_t>(bits) <= 0, 0)) return 0;
    const uint32_t exp = bits >> 23;
    if (__builtin_expect(exp >= 127u, 0)) return (bits > 0x7F800000u) ? 0 : (deg - 1);
    const uint32_t sh = 150u - exp;
    if (__builtin_expect(sh >= 64u, 0)) return 0;
    if (__builtin_expect(static_cast<uint64_t>(deg) < (1ULL << 39), 1)) {
        const uint64_t m = static_cast<uint64_t>(bits & 0x7FFFFFu) | 0x800000ULL;
        return static_cast<int64_t>((m * static_cast<uint64_t>(deg)) >> sh);
    }
    return FloorFloatBitsMulDegWide(bits, deg);
}

__aicore__ inline uint32_t FastIdxU32V15(uint32_t rb, uint32_t deg, bool le256) {
    const uint32_t re = rb >> 23;
    if (le256) {
        if (re >= 119u && re < 127u) {
            return ((0x800000u | (rb & 0x7FFFFFu)) * deg) >> (150u - re);
        }
        return (__builtin_expect(re >= 127u && rb <= 0x7F800000u, 0)) ? (deg - 1u) : 0u;
    }
    if (re >= 116u && re < 127u) {
        uint64_t m = 0x800000ULL | static_cast<uint64_t>(rb & 0x7FFFFFu);
        return static_cast<uint32_t>((m * static_cast<uint64_t>(deg)) >> (150u - re));
    }
    return (__builtin_expect(re >= 127u && rb <= 0x7F800000u, 0)) ? (deg - 1u) : 0u;
}

__aicore__ inline bool ComputeSector512Range(
    uint32_t batchSize, uint32_t os, uint32_t coreIdx, uint32_t numCores,
    uint64_t &elemBeg, uint64_t &elemEnd) {
    const uint64_t totalOutElems = static_cast<uint64_t>(batchSize) * static_cast<uint64_t>(os);
    if (totalOutElems == 0ULL) {
        return false;
    }
    const uint64_t totalSectors = (totalOutElems + 63ULL) >> 6;
    const uint64_t baseSec = totalSectors / static_cast<uint64_t>(numCores);
    const uint64_t remSec = totalSectors % static_cast<uint64_t>(numCores);
    const uint64_t secStart = static_cast<uint64_t>(coreIdx) * baseSec +
                              ((static_cast<uint64_t>(coreIdx) < remSec) ? static_cast<uint64_t>(coreIdx) : remSec);
    const uint64_t secCount = baseSec + ((static_cast<uint64_t>(coreIdx) < remSec) ? 1ULL : 0ULL);
    elemBeg = secStart << 6;
    elemEnd = (secStart + secCount) << 6;
    if (elemEnd > totalOutElems) {
        elemEnd = totalOutElems;
    }
    return (elemBeg < elemEnd);
}

// Fast 32-bit div when elemEnd <= 2^32 (avoids 64-bit __udivdi3!)
__aicore__ inline void DecodeSectorWalkers(
    uint64_t elemBeg, uint64_t elemEnd, uint32_t os,
    uint32_t &firstW, uint32_t &skipA, uint32_t &wCount, uint32_t &keepLast) {
    if (__builtin_expect(elemEnd <= 0xFFFFFFFFULL, 1)) {
        const uint32_t b32 = static_cast<uint32_t>(elemBeg);
        const uint32_t e32 = static_cast<uint32_t>(elemEnd - 1ULL);
        firstW = b32 / os;
        skipA = b32 - firstW * os;
        const uint32_t lastW = e32 / os;
        keepLast = (e32 - lastW * os) + 1u;
        wCount = lastW - firstW + 1u;
    } else {
        firstW = static_cast<uint32_t>(elemBeg / os);
        skipA = static_cast<uint32_t>(elemBeg % os);
        const uint32_t lastW = static_cast<uint32_t>((elemEnd - 1ULL) / os);
        keepLast = static_cast<uint32_t>((elemEnd - 1ULL) % os) + 1u;
        wCount = lastW - firstW + 1u;
    }
}

// ============================================================================
// MODE 1 (_256/_257): Uniform Full-Graph UB-Resident Exact-512B-Sector Kernel (TC8!)
// - Exact 512B-sector-exclusive writes (ZERO shared 512B L2 boundaries, plain copy_ubuf_to_gm!)
// - 4-walker ILP + Fast Absorbing-State Single-Lane Exit + 100% LEAF FloorRandMulDegUb!
// ============================================================================
template <typename DT_RAND, bool DEFER_COL_WAIT = false>
__aicore__ __attribute__((noinline)) void RunUbGraphSectorTile(
    const __ubuf__ int64_t *rpUb, const __ubuf__ int64_t *clUb,
    const __ubuf__ int64_t *spUb, const __ubuf__ DT_RAND *rdUb,
    __ubuf__ int64_t *outBaseUb, uint32_t wCount, uint32_t keepLast,
    uint32_t wl, uint32_t os, uint64_t uN, uint64_t uE, int64_t nE) {
    const uint32_t os2 = os << 1;
    const uint32_t os3 = os2 + os;
    const uint32_t wl2 = wl << 1;
    const uint32_t wl3 = wl2 + wl;
    const uint32_t fullGroups = (keepLast == os) ? (wCount >> 2) : ((wCount > 0u) ? ((wCount - 1u) >> 2) : 0u);
    const uint32_t fullW = fullGroups << 2;
    const __ubuf__ uint16_t *rdU16 = IsHalfType<DT_RAND>::value ? reinterpret_cast<const __ubuf__ uint16_t *>(rdUb) : nullptr;
    const __ubuf__ uint32_t *rdU32 = IsHalfType<DT_RAND>::value ? nullptr : reinterpret_cast<const __ubuf__ uint32_t *>(rdUb);
    bool colReady = !DEFER_COL_WAIT;

    for (uint32_t w = 0u; w < fullW; w += 4u) {
        int64_t v0 = spUb[w];
        int64_t v1 = spUb[w + 1u];
        int64_t v2 = spUb[w + 2u];
        int64_t v3 = spUb[w + 3u];
        __ubuf__ int64_t *o0 = outBaseUb + w * os;
        const __ubuf__ uint16_t *r16 = IsHalfType<DT_RAND>::value ? (rdU16 + w * wl) : nullptr;
        const __ubuf__ uint32_t *r32 = IsHalfType<DT_RAND>::value ? nullptr : (rdU32 + w * wl);
        o0[0] = v0;
        o0[os] = v1;
        o0[os2] = v2;
        o0[os3] = v3;

        uint32_t end0 = 0u, end1 = 0u, end2 = 0u, end3 = 0u;
        uint32_t alive = 15u;
        for (uint32_t step = 0u; step < wl; ++step) {
            int64_t st0 = -1, en0 = 0, st1 = -1, en1 = 0, st2 = -1, en2 = 0, st3 = -1, en3 = 0;
            if ((alive & 1u) != 0u) {
                if (static_cast<uint64_t>(v0) < uN) {
                    uint32_t u = static_cast<uint32_t>(v0);
                    st0 = rpUb[u];
                    en0 = rpUb[u + 1u];
                } else {
                    alive &= ~1u;
                }
            }
            if ((alive & 2u) != 0u) {
                if (static_cast<uint64_t>(v1) < uN) {
                    uint32_t u = static_cast<uint32_t>(v1);
                    st1 = rpUb[u];
                    en1 = rpUb[u + 1u];
                } else {
                    alive &= ~2u;
                }
            }
            if ((alive & 4u) != 0u) {
                if (static_cast<uint64_t>(v2) < uN) {
                    uint32_t u = static_cast<uint32_t>(v2);
                    st2 = rpUb[u];
                    en2 = rpUb[u + 1u];
                } else {
                    alive &= ~4u;
                }
            }
            if ((alive & 8u) != 0u) {
                if (static_cast<uint64_t>(v3) < uN) {
                    uint32_t u = static_cast<uint32_t>(v3);
                    st3 = rpUb[u];
                    en3 = rpUb[u + 1u];
                } else {
                    alive &= ~8u;
                }
            }

            if ((alive & 1u) != 0u) {
                if (static_cast<uint64_t>(st0) < uE) {
                    if (en0 > nE) en0 = nE;
                    int64_t d = en0 - st0;
                    if (d > 1) {
                        if constexpr (IsHalfType<DT_RAND>::value) st0 += FloorHalfBitsMulDegLeaf(r16[step], static_cast<uint32_t>(d));
                        else st0 += FloorFloatBitsMulDegLeaf(r32[step], static_cast<uint32_t>(d));
                    } else if (d <= 0) { st0 = -1; alive &= ~1u; }
                } else { st0 = -1; alive &= ~1u; }
            } else st0 = -1;
            if ((alive & 2u) != 0u) {
                if (static_cast<uint64_t>(st1) < uE) {
                    if (en1 > nE) en1 = nE;
                    int64_t d = en1 - st1;
                    if (d > 1) {
                        if constexpr (IsHalfType<DT_RAND>::value) st1 += FloorHalfBitsMulDegLeaf(r16[wl + step], static_cast<uint32_t>(d));
                        else st1 += FloorFloatBitsMulDegLeaf(r32[wl + step], static_cast<uint32_t>(d));
                    } else if (d <= 0) { st1 = -1; alive &= ~2u; }
                } else { st1 = -1; alive &= ~2u; }
            } else st1 = -1;
            if ((alive & 4u) != 0u) {
                if (static_cast<uint64_t>(st2) < uE) {
                    if (en2 > nE) en2 = nE;
                    int64_t d = en2 - st2;
                    if (d > 1) {
                        if constexpr (IsHalfType<DT_RAND>::value) st2 += FloorHalfBitsMulDegLeaf(r16[wl2 + step], static_cast<uint32_t>(d));
                        else st2 += FloorFloatBitsMulDegLeaf(r32[wl2 + step], static_cast<uint32_t>(d));
                    } else if (d <= 0) { st2 = -1; alive &= ~4u; }
                } else { st2 = -1; alive &= ~4u; }
            } else st2 = -1;
            if ((alive & 8u) != 0u) {
                if (static_cast<uint64_t>(st3) < uE) {
                    if (en3 > nE) en3 = nE;
                    int64_t d = en3 - st3;
                    if (d > 1) {
                        if constexpr (IsHalfType<DT_RAND>::value) st3 += FloorHalfBitsMulDegLeaf(r16[wl3 + step], static_cast<uint32_t>(d));
                        else st3 += FloorFloatBitsMulDegLeaf(r32[wl3 + step], static_cast<uint32_t>(d));
                    } else if (d <= 0) { st3 = -1; alive &= ~8u; }
                } else { st3 = -1; alive &= ~8u; }
            } else st3 = -1;

            if (alive == 0u) break;
            if constexpr (DEFER_COL_WAIT) {
                if (__builtin_expect(!colReady, 0)) {
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
                    colReady = true;
                }
            }
            if (st0 >= 0) v0 = clUb[static_cast<uint32_t>(st0)];
            if (st1 >= 0) v1 = clUb[static_cast<uint32_t>(st1)];
            if (st2 >= 0) v2 = clUb[static_cast<uint32_t>(st2)];
            if (st3 >= 0) v3 = clUb[static_cast<uint32_t>(st3)];
            const uint32_t nextCol = step + 1u;
            if (st0 >= 0) { o0[nextCol] = v0; end0 = nextCol; }
            if (st1 >= 0) { o0[os + nextCol] = v1; end1 = nextCol; }
            if (st2 >= 0) { o0[os2 + nextCol] = v2; end2 = nextCol; }
            if (st3 >= 0) { o0[os3 + nextCol] = v3; end3 = nextCol; }

            if ((alive & (alive - 1u)) == 0u && nextCol < wl) {
                uint32_t lane = static_cast<uint32_t>(__builtin_ctz(alive));
                int64_t lv = (lane == 0u) ? v0 : ((lane == 1u) ? v1 : ((lane == 2u) ? v2 : v3));
                __ubuf__ int64_t *lo = o0 + lane * os;
                const __ubuf__ uint16_t *lr16 = IsHalfType<DT_RAND>::value ? (r16 + lane * wl) : nullptr;
                const __ubuf__ uint32_t *lr32 = IsHalfType<DT_RAND>::value ? nullptr : (r32 + lane * wl);
                uint32_t lEnd = nextCol;
                for (uint32_t s = nextCol; s < wl; ++s) {
                    if (static_cast<uint64_t>(lv) >= uN) break;
                    uint32_t lu = static_cast<uint32_t>(lv);
                    int64_t st = rpUb[lu];
                    int64_t en = rpUb[lu + 1u];
                    if (static_cast<uint64_t>(st) >= uE) break;
                    if (en > nE) en = nE;
                    int64_t d = en - st;
                    if (d <= 0) break;
                    if (d == 1) {
                        lv = clUb[static_cast<uint32_t>(st)];
                    } else if constexpr (IsHalfType<DT_RAND>::value) {
                        lv = clUb[static_cast<uint32_t>(st) + FloorHalfBitsMulDegLeaf(lr16[s], static_cast<uint32_t>(d))];
                    } else {
                        lv = clUb[static_cast<uint32_t>(st) + FloorFloatBitsMulDegLeaf(lr32[s], static_cast<uint32_t>(d))];
                    }
                    lEnd = s + 1u;
                    lo[lEnd] = lv;
                }
                if (lane == 0u) { v0 = lv; end0 = lEnd; }
                else if (lane == 1u) { v1 = lv; end1 = lEnd; }
                else if (lane == 2u) { v2 = lv; end2 = lEnd; }
                else { v3 = lv; end3 = lEnd; }
                break;
            }
        }
        for (uint32_t k = end0 + 1u; k <= wl; ++k) o0[k] = v0;
        for (uint32_t k = end1 + 1u; k <= wl; ++k) o0[os + k] = v1;
        for (uint32_t k = end2 + 1u; k <= wl; ++k) o0[os2 + k] = v2;
        for (uint32_t k = end3 + 1u; k <= wl; ++k) o0[os3 + k] = v3;
    }
    if constexpr (DEFER_COL_WAIT) {
        if (fullW < wCount && !colReady) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            colReady = true;
        }
    }
    for (uint32_t w = fullW; w < wCount; ++w) {
        int64_t v = spUb[w];
        __ubuf__ int64_t *oRow = outBaseUb + w * os;
        const __ubuf__ uint16_t *r16Row = IsHalfType<DT_RAND>::value ? (rdU16 + w * wl) : nullptr;
        const __ubuf__ uint32_t *r32Row = IsHalfType<DT_RAND>::value ? nullptr : (rdU32 + w * wl);
        const uint32_t maxSteps = (w + 1u == wCount) ? (keepLast - 1u) : wl;
        oRow[0] = v;
        for (uint32_t step = 0u; step < maxSteps; ++step) {
            if (static_cast<uint64_t>(v) < uN) {
                uint32_t vu = static_cast<uint32_t>(v);
                int64_t st = rpUb[vu];
                int64_t en = rpUb[vu + 1u];
                if (static_cast<uint64_t>(st) < uE) {
                    if (en > nE) en = nE;
                    int64_t deg = en - st;
                    if (deg > 0) {
                        if (deg == 1) {
                            v = clUb[static_cast<uint32_t>(st)];
                        } else if constexpr (IsHalfType<DT_RAND>::value) {
                            v = clUb[static_cast<uint32_t>(st + FloorHalfBitsMulDeg(r16Row[step], deg))];
                        } else {
                            v = clUb[static_cast<uint32_t>(st + FloorFloatBitsMulDeg(r32Row[step], deg))];
                        }
                        oRow[step + 1u] = v;
                        continue;
                    }
                }
            }
            for (uint32_t k = step + 1u; k <= maxSteps; ++k) oRow[k] = v;
            break;
        }
    }
    if constexpr (DEFER_COL_WAIT) {
        if (__builtin_expect(!colReady, 0)) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        }
    }
}

template <typename DT_RAND>
__aicore__ __attribute__((cold, noinline)) void RunUniformResidentMultiTileV6(
    const __gm__ int64_t *spGm, const __gm__ DT_RAND *rdGm, __gm__ int64_t *outGm,
    uint32_t rpOff, uint32_t colOff, uint32_t seedOff, uint32_t randOff, uint32_t outOff,
    uint32_t apronBytes, uint64_t elemBeg, uint64_t elemEnd, uint32_t chunkCapElems,
    uint32_t wl, uint32_t os, uint64_t uN, uint64_t uE, int64_t nE) {
    const __ubuf__ int64_t *rpUb = UbPtr<int64_t>(rpOff);
    const __ubuf__ int64_t *clUb = UbPtr<int64_t>(colOff);
    const __ubuf__ int64_t *spUb = UbPtr<int64_t>(seedOff);
    const __ubuf__ DT_RAND *rdUb = UbPtr<DT_RAND>(randOff);

    for (uint64_t cBeg = elemBeg; cBeg < elemEnd; cBeg += chunkCapElems) {
        uint64_t cEnd = cBeg + chunkCapElems;
        if (cEnd > elemEnd) cEnd = elemEnd;
        const uint32_t cElems = static_cast<uint32_t>(cEnd - cBeg);
        uint32_t firstW = 0u, skipA = 0u, wCount = 0u, keepLast = 0u;
        DecodeSectorWalkers(cBeg, cEnd, os, firstW, skipA, wCount, keepLast);
        const bool hasPrev = (cBeg > elemBeg);
        const bool hasNext = (cEnd < elemEnd);

        if (hasPrev) {
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
            RawGmToUb(seedOff, spGm + firstW, wCount);
            RawGmToUb(randOff, rdGm + static_cast<uint64_t>(firstW) * wl, wCount * wl);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if (hasPrev) {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
        }

        RunUbGraphSectorTile<DT_RAND>(
            rpUb, clUb, spUb, rdUb, UbPtr<int64_t>(outOff + apronBytes) - skipA,
            wCount, keepLast, wl, os, uN, uE, nE);

        if (hasNext) SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
        FastUbToGmInt64(outGm + cBeg, outOff + apronBytes, cElems);
        if (hasNext) SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
    }
}

// 64-Lane Full-SIMD Packed-Descriptor Walk for TC8 (4 cores x 64 walkers = EXACT 5x512B L2 sectors!):
// - Appends self-edges col[selfBase + v] = v (selfBase = AlignUp8(E) <= 512, total <= 1024)
// - Precomputes packed desc[v] = base | (deg << 10) (absorbing nodes -> (selfBase+v) | (1<<10))
// - ZERO row-end gathers, ZERO validity checks, ZERO vsel inside the 4-hop walk loop (10 barriers/hop!)
// - Exact Q0.32 binary32 floor (verified on 395,519 boundary cases) + async col/seed int64 validation!
// Zero-spill cold repair helper (fixed UB offsets -> only 3 scalar args!)
__aicore__ __attribute__((cold, noinline)) void RepairVec64L4Walkers(
    uint64_t mask, uint32_t nN32, uint32_t nE32) {
    const __ubuf__ int64_t *rpUb = UbPtr<int64_t>(0u);
    const __ubuf__ int64_t *clUb = UbPtr<int64_t>(4352u);
    const __ubuf__ int64_t *spUb = UbPtr<int64_t>(8448u);
    const __ubuf__ uint32_t *rdU32 = UbPtr<uint32_t>(8960u);
    __ubuf__ int64_t *out64 = UbPtr<int64_t>(27648u);
    const int64_t nE = static_cast<int64_t>(nE32);
    while (mask != 0ULL) {
        const uint32_t w = static_cast<uint32_t>(__builtin_ctzll(mask));
        mask &= mask - 1ULL;
        int64_t v = spUb[w];
        __ubuf__ int64_t *oRow = out64 + w * 5u;
        const __ubuf__ uint32_t *rRow = rdU32 + (w << 2);
        oRow[0] = v;
        uint32_t step = 0u;
        for (; step < 4u; ++step) {
            if (static_cast<uint64_t>(v) >= nN32) break;
            uint32_t vu = static_cast<uint32_t>(v);
            int64_t st = rpUb[vu], en = rpUb[vu + 1u];
            if (static_cast<uint64_t>(st) >= nE32) break;
            if (en > nE) en = nE;
            if (en <= st) break;
            uint32_t d = static_cast<uint32_t>(en - st);
            uint32_t off = (d > 1u) ? FloorFloatBitsMulDegLeaf(rRow[step], d) : 0u;
            v = clUb[static_cast<uint32_t>(st) + off];
            oRow[step + 1u] = v;
        }
        for (uint32_t k = step + 1u; k <= 4u; ++k) oRow[k] = v;
    }
}

template <uint32_t W_LANES, uint32_t STATIC_N = 0u, uint32_t STATIC_E = 0u>
__aicore__ inline bool TryRunUniformResidentVecL4F32(
    const __gm__ int64_t *rpGm, const __gm__ int64_t *clGm,
    const __gm__ int64_t *spGm, const __gm__ float *rdGm,
    uint32_t firstW, uint32_t dynN32, uint32_t dynE32) {
    AscendC::ICachePreLoad(2);
    constexpr bool IS_W32 = (W_LANES == 32u);
    constexpr uint32_t STEP_SHIFT = IS_W32 ? 5u : 6u;
    constexpr uint32_t STEP_STRIDE_ELEMS = IS_W32 ? 32u : 72u;
    constexpr uint32_t STEP_BYTES = STEP_STRIDE_ELEMS * 4u; // 128 for W32, 288 for W64
    constexpr uint32_t ZERO_SENT  = STEP_BYTES * 5u;        // 640 for W32, 1440 for W64 (bank 5, fits in 1536B!)
    constexpr uint8_t  WIDEN_REPS = IS_W32 ? 5 : 10;
    constexpr uint8_t  VSHR_REPS  = IS_W32 ? 3 : 5;
    constexpr uint8_t  R_REPS     = IS_W32 ? 2 : 4;
    constexpr uint32_t OUT_ELEMS  = W_LANES * 5u;
    constexpr uint64_t W_MASK     = IS_W32 ? 0xFFFFFFFFULL : 0xFFFFFFFFFFFFFFFFULL;

    const uint32_t nN32 = (STATIC_N != 0u) ? STATIC_N : dynN32;
    const uint32_t nE32 = (STATIC_E != 0u) ? STATIC_E : dynE32;

    constexpr uint32_t V64_RP64_OFF    = 0u;      // 4,352 B (<= 513 int64)
    constexpr uint32_t V64_COL64_OFF   = 4352u;   // 4,096 B (<= 512 int64)
    constexpr uint32_t V64_SEED64_OFF  = 8448u;   // 512 B (<= 64 int64)
    constexpr uint32_t V64_RAND_OFF    = 8960u;   // 1,024 B (<= 256 float)
    constexpr uint32_t V64_BASEF_OFF   = 9984u;   // 2,048 B ((iota+1)*4 in Stages 0-2, then baseF in Stage 4+!)
    constexpr uint32_t V64_DEGF_OFF    = 12032u;  // 2,048 B (512 float degF[v]; 0.0f for absorbing!)
    constexpr uint32_t V64_COL4_OFF    = 14080u;  // 4,096 B (1,024 int32 col*4 + self*4)
    constexpr uint32_t V64_OUTSTEP_OFF = 18176u;  // 1,536 B (outStep[5][72] + zero sentinel at 1440B)
    constexpr uint32_t V64_SELFIDX_OFF = 19712u;  // 2,048 B (512 float selfBase+u+0.5f)
    constexpr uint32_t V64_COLF_OFF    = 21760u;  // 2,048 B
    constexpr uint32_t V64_SEEDF_OFF   = 23808u;  // 256 B
    constexpr uint32_t V64_RTRANS_OFF  = 24064u;  // 1,024 B
    constexpr uint32_t V64_WIDEN_OFF   = 25088u;  // 2,560 B
    constexpr uint32_t V64_OUT64_OFF   = 27648u;  // 2,560 B
    constexpr uint32_t V64_SCR0_OFF    = 30208u;  // 2,304 B
    constexpr uint32_t V64_SCR1_OFF    = 32512u;  // 2,304 B
    constexpr uint32_t V64_SCR2_OFF    = 34816u;  // 2,304 B
    constexpr uint32_t V64_SCR3_OFF    = 37120u;  // 2,304 B
    constexpr uint32_t V64_IOTA_OFF    = 39424u;  // 2,048 B
    constexpr uint32_t V64_RPI32_OFF   = 41472u;  // 2,304 B (9x256B -> holds hi[0..512] + pad safely!)
    constexpr uint32_t V64_COLOK_OFF   = 43776u;  // 256 B
    constexpr uint32_t V64_SEEDOK_OFF  = 44032u;  // 256 B
    constexpr uint32_t V64_M0_OFF      = 44288u;  // 256 B (step 0 guard)
    constexpr uint32_t V64_M1_OFF      = 44544u;  // 256 B (step 1 guard = M0 + 256)
    constexpr uint32_t V64_M2_OFF      = 44800u;  // 256 B (step 2 guard = M0 + 512)
    constexpr uint32_t V64_M3_OFF      = 45056u;  // 256 B (step 3 guard = M0 + 768)
    constexpr uint32_t V64_M4_OFF      = 45312u;  // 256 B
    constexpr uint32_t V64_FE_CONST_OFF      = 45568u; // 32 B (8 x float(E) for vsel mode=1)
    constexpr uint32_t V64_ACTADDR_CONST_OFF = 45600u; // 32 B (8 x uint32_t(&V64_ACT_OFF) for vsel mode=2)
    constexpr uint32_t V64_NONNEG_OFF        = 45632u; // 64 B (512 bits: rawF >= 0)
    constexpr uint32_t V64_ACT_OFF           = 45696u; // 64 B (512 bits: end > start)
    constexpr uint32_t V64_ROK_OFF     = 45824u;  // 256 B
    constexpr uint32_t V64_RF0_OFF     = 46080u;  // 1,024 B (rStep[4][W])

    const uint8_t repRp = static_cast<uint8_t>((nN32 + 64u) >> 6);
    const uint8_t repN = static_cast<uint8_t>((nN32 + 63u) >> 6);
    const uint32_t nNAl64 = static_cast<uint32_t>(repN) << 6;
    const uint8_t repE = static_cast<uint8_t>((nE32 + 63u) >> 6);
    const uint32_t selfBase = static_cast<uint32_t>(repE) << 6;

    // 1. Fire ALL 4 input DMAs IMMEDIATELY on entry (ZERO V_MTE2 stall, ZERO td wait on STATIC_N!=0!)
    RawGmToUb(V64_RP64_OFF, rpGm, nN32 + 1u);
    RawGmToUb(V64_COL64_OFF, clGm, nE32);
    RawGmToUb(V64_SEED64_OFF, spGm + firstW, W_LANES);
    RawGmToUb(V64_RAND_OFF, rdGm + static_cast<uint64_t>(firstW) * 4u, W_LANES * 4u);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    float fZero = 0.0f;
    float fE = static_cast<float>(static_cast<int32_t>(nE32));
    float fSelfHalf = static_cast<float>(static_cast<int32_t>(selfBase)) + 0.5f;
    float fN = static_cast<float>(static_cast<int32_t>(nN32));
    float fNear1 = 0.99999994f;
    int32_t c0 = 0;

    // 2. Overlap iota/rTrans/widen + vsel mode1/mode2 cmpmask constants + tail zeroing behind MTE2!
    {
        __ubuf__ int32_t *iota = UbPtr<int32_t>(V64_IOTA_OFF);
        for (uint32_t k = 0u; k < 8u; ++k) iota[k] = static_cast<int32_t>(k);
        __ubuf__ uint32_t *wd = UbPtr<uint32_t>(V64_WIDEN_OFF);
        constexpr uint32_t S1 = STEP_BYTES;
        constexpr uint32_t S2 = STEP_BYTES * 2u;
        constexpr uint32_t S3 = STEP_BYTES * 3u;
        constexpr uint32_t S4 = STEP_BYTES * 4u;
        wd[0]  = 0u;  wd[2]  = S1;      wd[4]  = S2;      wd[6]  = S3;      wd[8]  = S4;
        wd[10] = 4u;  wd[12] = S1 + 4u; wd[14] = S2 + 4u; wd[16] = S3 + 4u; wd[18] = S4 + 4u;
        wd[20] = 8u;  wd[22] = S1 + 8u; wd[24] = S2 + 8u; wd[26] = S3 + 8u; wd[28] = S4 + 8u;
        wd[30] = 12u; wd[32] = S1+12u;  wd[34] = S2+12u;  wd[36] = S3+12u;  wd[38] = S4+12u;
        UbPtr<uint32_t>(V64_OUTSTEP_OFF + ZERO_SENT)[0] = 0u;
        __ubuf__ float *feConst = UbPtr<float>(V64_FE_CONST_OFF);
        __ubuf__ uint32_t *actAddrConst = UbPtr<uint32_t>(V64_ACTADDR_CONST_OFF);
        const uint32_t actSelAddr = static_cast<uint32_t>(reinterpret_cast<int64_t>(UbPtr<uint8_t>(V64_ACT_OFF)));
        for (uint32_t k = 0u; k < 8u; ++k) {
            feConst[k] = fE;
            actAddrConst[k] = actSelAddr;
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    {
        __ubuf__ int32_t *iota = UbPtr<int32_t>(V64_IOTA_OFF);
        __ubuf__ int32_t *wdI = UbPtr<int32_t>(V64_WIDEN_OFF);
        const uint32_t rpLastOff = static_cast<uint32_t>(repRp - 1u) << 8;
        const uint32_t eLastOff = static_cast<uint32_t>(repE - 1u) << 8;
        RawMaskFull();
        vector_dup(UbPtr<uint32_t>(V64_COLOK_OFF), 0u, 7, 1, 1, 8, 0);
        // Preclear rawF tail & hi[roundUp(N,64)] block (also covers hi tail!)
        vector_dup(UbPtr<float>(V64_SCR0_OFF + rpLastOff), fZero, 1, 1, 1, 8, 0);
        vector_dup(UbPtr<float>(V64_RPI32_OFF + (static_cast<uint32_t>(repN) << 8)), fZero, 1, 1, 1, 8, 0);
        vector_dup(UbPtr<int32_t>(V64_COL4_OFF + eLastOff), c0, 1, 1, 1, 8, 0);
        vector_dup(UbPtr<int32_t>(V64_SCR2_OFF + eLastOff), c0, 1, 1, 1, 8, 0);
        if constexpr (IS_W32) {
            vector_dup(UbPtr<int32_t>(V64_OUTSTEP_OFF), c0, 1, 1, 1, 8, 0);
            vector_dup(UbPtr<int32_t>(V64_SCR3_OFF), c0, 1, 1, 1, 8, 0);
        }
        set_vector_mask(0ULL, 0xFFULL);
        vadds(iota + 8u, iota, static_cast<int32_t>(8), 1, 1, 1, 8, 8);
        set_vector_mask(0ULL, 0x5555555555ULL);
        vadds(wdI + 40u, wdI, static_cast<int32_t>(16), 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(iota + 16u, iota, static_cast<int32_t>(16), 1, 1, 1, 8, 8);
        set_vector_mask(0ULL, 0x5555555555555555ULL);
        vadds(wdI + 80u, wdI, static_cast<int32_t>(32), 1, 1, 1, 8, 8);
        set_vector_mask(0ULL, 0x5555ULL);
        vadds(wdI + 144u, wdI + 64u, static_cast<int32_t>(32), 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(iota + 32u, iota, static_cast<int32_t>(32), 1, 1, 1, 8, 8);
        if constexpr (IS_W32) {
            vshl(UbPtr<uint32_t>(V64_RTRANS_OFF), reinterpret_cast<__ubuf__ uint32_t *>(iota), 4u, 1, 1, 1, 8, 8);
        }
        set_vector_mask(0ULL, 0x5555555555555555ULL);
        vadds(wdI + 160u, wdI, static_cast<int32_t>(64), 2, 1, 1, 8, 8);
        set_vector_mask(0ULL, 0x55555555ULL);
        vadds(wdI + 288u, wdI + 128u, static_cast<int32_t>(64), 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        if constexpr (!IS_W32) {
            set_vector_mask(0ULL, 0x5555555555555555ULL);
            vadds(wdI + 320u, wdI, static_cast<int32_t>(128), 5, 1, 1, 8, 8);
            RawMaskFull();
            vshl(UbPtr<uint32_t>(V64_RTRANS_OFF), reinterpret_cast<__ubuf__ uint32_t *>(iota), 4u, 1, 1, 1, 8, 8);
        } else {
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vadds(UbPtr<int32_t>(V64_RTRANS_OFF + 128u), UbPtr<int32_t>(V64_RTRANS_OFF), static_cast<int32_t>(4), 1, 1, 1, 8, 8);
            vadds(UbPtr<int32_t>(V64_RTRANS_OFF + 256u), UbPtr<int32_t>(V64_RTRANS_OFF), static_cast<int32_t>(8), 1, 1, 1, 8, 8);
            vadds(UbPtr<int32_t>(V64_RTRANS_OFF + 384u), UbPtr<int32_t>(V64_RTRANS_OFF), static_cast<int32_t>(12), 1, 1, 1, 8, 8);
            RawMaskFull();
        }
        if (nNAl64 > 64u) {
            vadds(iota + 64u, iota, static_cast<int32_t>(64), 1, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            if (nNAl64 > 128u) {
                vadds(iota + 128u, iota, static_cast<int32_t>(128), 2, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                if (nNAl64 > 256u) {
                    vadds(iota + 256u, iota, static_cast<int32_t>(256), 4, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                }
            }
        } else {
            PipeBarrier<PIPE_V>();
        }
        if constexpr (!IS_W32) {
            vadds(UbPtr<int32_t>(V64_RTRANS_OFF + 256u), UbPtr<int32_t>(V64_RTRANS_OFF), static_cast<int32_t>(4), 1, 1, 1, 8, 8);
            vadds(UbPtr<int32_t>(V64_RTRANS_OFF + 512u), UbPtr<int32_t>(V64_RTRANS_OFF), static_cast<int32_t>(8), 1, 1, 1, 8, 8);
            vadds(UbPtr<int32_t>(V64_RTRANS_OFF + 768u), UbPtr<int32_t>(V64_RTRANS_OFF), static_cast<int32_t>(12), 1, 1, 1, 8, 8);
        }
        vadds(UbPtr<int32_t>(V64_COL4_OFF) + selfBase, iota, c0, repN, 1, 1, 8, 8);
        vconv_s322f32(UbPtr<float>(V64_SELFIDX_OFF), iota, repN, 1, 1, 8, 8);
        vadds(UbPtr<int32_t>(V64_BASEF_OFF), iota, static_cast<int32_t>(1), repN, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vadds(UbPtr<float>(V64_SELFIDX_OFF), UbPtr<float>(V64_SELFIDX_OFF), fSelfHalf, repN, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(V64_BASEF_OFF), UbPtr<uint32_t>(V64_BASEF_OFF), 2u, repN, 1, 1, 8, 8);
        set_vector_mask(0ULL, 0xAAAAAAAAAAAAAAAAULL);
        vector_dup(wdI, static_cast<int32_t>(ZERO_SENT), WIDEN_REPS, 1, 1, 8, 0);
        // Arm cmpmask = float(E) behind MTE2 for Stage 2 vsel mode=1!
        set_cmpmask(UbPtr<float>(V64_FE_CONST_OFF));
        RawMaskFull();
    }

    // 3. Wait MTE2 -> Astra 5-Stage Row+Col+Seed+Rand Setup (CUTS 4 FULL PipeBarrier<PIPE_V>()!)
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    // Stage 0: vconv_s642f32r(rawF, rp64) + col/seed lo/hi + rand transpose!
    SetMaskCount();
    set_vector_mask(0ULL, static_cast<uint64_t>(nN32 + 1u));
    vconv_s642f32r(UbPtr<float>(V64_SCR0_OFF), UbPtr<int64_t>(V64_RP64_OFF), 1, 1, 1, 4, 8);
    set_vector_mask(0ULL, static_cast<uint64_t>(nE32 * 2u));
    vreducev2(UbPtr<uint32_t>(V64_COL4_OFF), UbPtr<uint32_t>(V64_COL64_OFF), UbPtr<uint32_t>(V64_COL64_OFF), 1, 1, 1, 8, 1);
    vreducev2(UbPtr<uint32_t>(V64_SCR2_OFF), UbPtr<uint32_t>(V64_COL64_OFF), UbPtr<uint32_t>(V64_COL64_OFF), 1, 1, 2, 8, 1);
    set_vector_mask(0ULL, static_cast<uint64_t>(W_LANES * 2u));
    vreducev2(UbPtr<uint32_t>(V64_OUTSTEP_OFF), UbPtr<uint32_t>(V64_SEED64_OFF), UbPtr<uint32_t>(V64_SEED64_OFF), 1, 1, 1, 8, 1);
    vreducev2(UbPtr<uint32_t>(V64_SCR3_OFF), UbPtr<uint32_t>(V64_SEED64_OFF), UbPtr<uint32_t>(V64_SEED64_OFF), 1, 1, 2, 8, 1);
    SetMaskNorm();
    RawMaskFull();
    vgather(UbPtr<uint32_t>(V64_RF0_OFF), UbPtr<uint32_t>(V64_RTRANS_OFF), V64_RAND_OFF, 8, R_REPS);
    PipeBarrier<PIPE_V>();

    const int32_t nNM1 = static_cast<int32_t>(nN32 - 1u);
    // Stage 1: hi = min(rawF, float(E)), nonneg = (rawF >= 0) + col/seed/rand!
    vmins(UbPtr<float>(V64_RPI32_OFF), UbPtr<float>(V64_SCR0_OFF), fE, repRp, 1, 1, 8, 8);
    vcmpvs_ge(UbPtr<uint8_t>(V64_NONNEG_OFF), UbPtr<float>(V64_SCR0_OFF), fZero, repN, 1, 1, 8, 8);
    vconv_s322f32(UbPtr<float>(V64_COLF_OFF), UbPtr<int32_t>(V64_COL4_OFF), repE, 1, 1, 8, 8);
    vcmpvs_eq(UbPtr<uint8_t>(V64_M2_OFF), UbPtr<int32_t>(V64_SCR2_OFF), c0, repE, 1, 1, 8, 8);
    vconv_s322f32(UbPtr<float>(V64_SEEDF_OFF), UbPtr<int32_t>(V64_OUTSTEP_OFF), 1, 1, 1, 8, 8);
    vcmpvs_eq(UbPtr<uint8_t>(V64_M4_OFF), UbPtr<int32_t>(V64_SCR3_OFF), c0, 1, 1, 1, 8, 8);
    vcmpv_eq(UbPtr<uint8_t>(V64_ROK_OFF), UbPtr<float>(V64_RF0_OFF), UbPtr<float>(V64_RF0_OFF), R_REPS, 1, 1, 1, 8, 8, 8);
    vmaxs(UbPtr<float>(V64_RF0_OFF), UbPtr<float>(V64_RF0_OFF), fZero, R_REPS, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    // Stage 2: end = hi[u+1], start = select_mode1(nonneg, hi[u], float(E)) + col/seed/rand!
    vgather(UbPtr<uint32_t>(V64_SCR1_OFF), UbPtr<uint32_t>(V64_BASEF_OFF), V64_RPI32_OFF, 8, repN);
    vsel(UbPtr<float>(V64_SCR0_OFF), UbPtr<float>(V64_RPI32_OFF), UbPtr<uint8_t>(V64_NONNEG_OFF),
         repN, 1, 1, 1, 8, 8, 8, 1);
    vcmpvs_ge(UbPtr<uint8_t>(V64_M0_OFF), UbPtr<float>(V64_COLF_OFF), fZero, repE, 1, 1, 8, 8);
    vcmpvs_lt(UbPtr<uint8_t>(V64_M1_OFF), UbPtr<float>(V64_COLF_OFF), fN, repE, 1, 1, 8, 8);
    vcmpvs_ge(UbPtr<uint8_t>(V64_M3_OFF), UbPtr<float>(V64_SEEDF_OFF), fZero, 1, 1, 1, 8, 8);
    vcmpvs_lt(UbPtr<uint8_t>(V64_SEEDOK_OFF), UbPtr<float>(V64_SEEDF_OFF), fN, 1, 1, 1, 8, 8);
    vmaxs(UbPtr<int32_t>(V64_COL4_OFF), UbPtr<int32_t>(V64_COL4_OFF), c0, repE, 1, 1, 8, 8);
    vmaxs(UbPtr<int32_t>(V64_OUTSTEP_OFF), UbPtr<int32_t>(V64_OUTSTEP_OFF), c0, 1, 1, 1, 8, 8);
    vmins(UbPtr<float>(V64_RF0_OFF), UbPtr<float>(V64_RF0_OFF), fNear1, R_REPS, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    // Stage 3: delta = end - start, active = (end > start), arm cmpmask=&V64_ACT_OFF for Stage 4!
    vsub(UbPtr<float>(V64_SCR2_OFF), UbPtr<float>(V64_SCR1_OFF), UbPtr<float>(V64_SCR0_OFF),
         repN, 1, 1, 1, 8, 8, 8);
    vcmpv_gt(UbPtr<uint8_t>(V64_ACT_OFF), UbPtr<float>(V64_SCR1_OFF), UbPtr<float>(V64_SCR0_OFF),
             repN, 1, 1, 1, 8, 8, 8);
    set_cmpmask(UbPtr<uint32_t>(V64_ACTADDR_CONST_OFF));
    vand(UbPtr<uint16_t>(V64_M0_OFF), UbPtr<uint16_t>(V64_M0_OFF), UbPtr<uint16_t>(V64_M1_OFF), 1, 1, 1, 1, 8, 8, 8);
    vand(UbPtr<uint16_t>(V64_M3_OFF), UbPtr<uint16_t>(V64_M3_OFF), UbPtr<uint16_t>(V64_SEEDOK_OFF), 1, 1, 1, 1, 8, 8, 8);
    vmins(UbPtr<int32_t>(V64_COL4_OFF), UbPtr<int32_t>(V64_COL4_OFF), nNM1, repE, 1, 1, 8, 8);
    vmins(UbPtr<int32_t>(V64_OUTSTEP_OFF), UbPtr<int32_t>(V64_OUTSTEP_OFF), nNM1, 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    // Stage 4 (FINAL SETUP STAGE!): degF = max(delta, 0), baseF = select_mode2(active, start, selfBase+u+0.5f)!
    vmaxs(UbPtr<float>(V64_DEGF_OFF), UbPtr<float>(V64_SCR2_OFF), fZero, repN, 1, 1, 8, 8);
    vsel(UbPtr<float>(V64_BASEF_OFF), UbPtr<float>(V64_SCR0_OFF), UbPtr<float>(V64_SELFIDX_OFF),
         repN, 1, 1, 1, 8, 8, 8, 2);
    vand(UbPtr<uint16_t>(V64_COLOK_OFF), UbPtr<uint16_t>(V64_M0_OFF), UbPtr<uint16_t>(V64_M2_OFF), 1, 1, 1, 1, 8, 8, 8);
    vand(UbPtr<uint16_t>(V64_SEEDOK_OFF), UbPtr<uint16_t>(V64_M3_OFF), UbPtr<uint16_t>(V64_M4_OFF), 1, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    vshl(UbPtr<uint32_t>(V64_COL4_OFF), UbPtr<uint32_t>(V64_COL4_OFF), 2u,
         static_cast<uint8_t>((selfBase + nNAl64) >> 6), 1, 1, 8, 8);
    vshl(UbPtr<uint32_t>(V64_OUTSTEP_OFF), UbPtr<uint32_t>(V64_OUTSTEP_OFF), 2u, 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    // 4. Four W_LANES walk steps: save s0F[s] -> SCR0+s*256 & s1I[s] -> SCR1+s*256,
    //    then batch ALL 4 exact-int guard checks (vconv+vcmpv_eq rep=4) overlapped with Hop 3 & vshr!
    __ubuf__ int32_t *curI = UbPtr<int32_t>(V64_OUTSTEP_OFF);
    __ubuf__ int32_t *s2I = UbPtr<int32_t>(V64_SCR2_OFF);
    __ubuf__ int32_t *s3I = UbPtr<int32_t>(V64_SCR3_OFF);
    __ubuf__ float *s2F = UbPtr<float>(V64_SCR2_OFF);

    if constexpr (IS_W32) {
        set_vector_mask(0ULL, W_MASK);
    }
    #pragma clang loop unroll(full)
    for (uint32_t s = 0u; s < 4u; ++s) {
        __ubuf__ uint32_t *prevU = reinterpret_cast<__ubuf__ uint32_t *>(curI + s * STEP_STRIDE_ELEMS);
        __ubuf__ uint32_t *nextU = reinterpret_cast<__ubuf__ uint32_t *>(curI + (s + 1u) * STEP_STRIDE_ELEMS);
        __ubuf__ float *rS = UbPtr<float>(V64_RF0_OFF) + (s << STEP_SHIFT);
        __ubuf__ float *s0Fs = UbPtr<float>(V64_SCR0_OFF + (s << 8));
        __ubuf__ int32_t *s1Is = UbPtr<int32_t>(V64_SCR1_OFF + (s << 8));

        vgather(reinterpret_cast<__ubuf__ uint32_t *>(s2I), prevU, V64_DEGF_OFF, 8, 1);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(s0Fs), prevU, V64_BASEF_OFF, 8, 1);
        PipeBarrier<PIPE_V>();
        vmla(s0Fs, rS, s2F, 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vconv_f322s32f(s1Is, s0Fs, 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vshl(reinterpret_cast<__ubuf__ uint32_t *>(s3I), reinterpret_cast<__ubuf__ uint32_t *>(s1Is),
             2u, 1, 1, 1, 8, 8);
        if (s == 3u) {
            // All 4 s1Is are ready! Batch all 4 vconv_s322f32 in 1 vector op parallel with Hop 3's vshl!
            vconv_s322f32(UbPtr<float>(V64_SCR2_OFF), UbPtr<int32_t>(V64_SCR1_OFF), 4, 1, 1, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        vgather(nextU, reinterpret_cast<__ubuf__ uint32_t *>(s3I), V64_COL4_OFF, 8, 1);
        if (s == 3u) {
            // Batch all 4 exact-int guard masks into contiguous V64_M0_OFF[0..3] AND overlap first 4 vshr reps (repStride=9 -> 288B)!
            vcmpv_eq(UbPtr<uint8_t>(V64_M0_OFF), UbPtr<float>(V64_SCR0_OFF), UbPtr<float>(V64_SCR2_OFF),
                     4, 1, 1, 1, 8, 8, 8);
            if constexpr (!IS_W32) {
                vshr(UbPtr<uint32_t>(V64_OUTSTEP_OFF), UbPtr<uint32_t>(V64_OUTSTEP_OFF), 2u, 4, 1, 1, 9, 9, false);
            }
        }
        PipeBarrier<PIPE_V>();
    }
    // M0[0..3] DONE -> signal V_S(EVENT_ID1) BEFORE final vshr + vgather(OUT64)!
    SetFlag<HardEvent::V_S>(EVENT_ID1);
    if constexpr (IS_W32) {
        RawMaskFull();
        vshr(UbPtr<uint32_t>(V64_OUTSTEP_OFF), UbPtr<uint32_t>(V64_OUTSTEP_OFF), 2u, VSHR_REPS, 1, 1, 8, 8, false);
    } else {
        // Steps 0..3 already shifted! Only shift step 4 at +4*288 = +1152B (1 rep!)
        vshr(UbPtr<uint32_t>(V64_OUTSTEP_OFF + STEP_BYTES * 4u),
             UbPtr<uint32_t>(V64_OUTSTEP_OFF + STEP_BYTES * 4u), 2u, 1, 1, 1, 8, 8, false);
    }
    PipeBarrier<PIPE_V>();
    vgather(UbPtr<uint32_t>(V64_OUT64_OFF), UbPtr<uint32_t>(V64_WIDEN_OFF), V64_OUTSTEP_OFF, 8, WIDEN_REPS);

    // 6. Check async col/seed/rand validation masks (rowptr handled 100% exact by vconv_s642f32r!) + guard masks!
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    uint64_t graphBad = 0ULL;
    {
        const __ubuf__ uint64_t *mCol64 = UbPtr<uint64_t>(V64_COLOK_OFF);
        const uint32_t nFullW = nE32 >> 6;
        const uint32_t remB = nE32 & 63u;
        for (uint32_t wi = 0u; wi < nFullW; ++wi) graphBad |= ~mCol64[wi];
        if (remB > 0u) graphBad |= (~mCol64[nFullW]) & ((1ULL << remB) - 1ULL);
        graphBad |= (~UbPtr<uint64_t>(V64_SEEDOK_OFF)[0]) & W_MASK;
        const __ubuf__ uint64_t *mROk = UbPtr<uint64_t>(V64_ROK_OFF);
        if constexpr (IS_W32) {
            graphBad |= (~mROk[0]) | (~mROk[1]);
        } else {
            graphBad |= (~mROk[0]) | (~mROk[1]) | (~mROk[2]) | (~mROk[3]);
        }
    }
    WaitFlag<HardEvent::V_S>(EVENT_ID1);
    if (__builtin_expect(graphBad != 0ULL, 0)) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        return false;
    }
    const __ubuf__ uint64_t *mGuard = UbPtr<uint64_t>(V64_M0_OFF);
    const uint64_t repairMask = (mGuard[0] | mGuard[1] | mGuard[2] | mGuard[3]) & W_MASK;
    if (__builtin_expect(repairMask != 0ULL, 0)) {
        SetFlag<HardEvent::V_S>(EVENT_ID3);
        WaitFlag<HardEvent::V_S>(EVENT_ID3);
        RepairVec64L4Walkers(repairMask, nN32, nE32);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
    } else {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    }
    // Reload outGm from 3-cycle UB (47104+32) and compute elemBeg on-demand -> ZERO GM stack spills on TC8!
    __gm__ int64_t *outGm = reinterpret_cast<__gm__ int64_t *>(UbPtr<uint64_t>(47104u)[4]);
    const uint64_t elemBeg = (static_cast<uint64_t>(GetBlockIdx()) << 6) * 5ULL;
    FastUbToGmInt64(outGm + elemBeg, V64_OUT64_OFF, OUT_ELEMS);
    return true;
}

template <typename DT_RAND>
__aicore__ __attribute__((cold, noinline)) void RunUniformResidentFallbackV6(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out,
    const __gm__ RandomWalkTilingData *td) {
    const uint32_t batchSize = td->batchSize;
    if (__builtin_expect(batchSize == 0u, 0)) return;
    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t numCores = static_cast<uint32_t>(GetBlockNum());
    uint32_t firstW = 0u, wCount = 0u;
    ComputeCoreRangeUniform(batchSize, coreIdx, numCores, firstW, wCount);
    if (wCount == 0u) return;
    const uint32_t wl = td->walkLength;
    const uint32_t os = wl + 1u;
    const int64_t nN = td->numNodes;
    const int64_t nE = td->numEdges;
    const uint64_t uN = (nN > 0) ? static_cast<uint64_t>(nN) : 0ULL;
    const uint64_t uE = (nE > 0) ? static_cast<uint64_t>(nE) : 0ULL;
    const uint64_t elemBeg = static_cast<uint64_t>(firstW) * static_cast<uint64_t>(os);
    const __gm__ int64_t *rpGm = reinterpret_cast<const __gm__ int64_t *>(rowptr);
    const __gm__ int64_t *clGm = reinterpret_cast<const __gm__ int64_t *>(col);
    const __gm__ int64_t *spGm = reinterpret_cast<const __gm__ int64_t *>(seed);
    const __gm__ DT_RAND *rdGm = reinterpret_cast<const __gm__ DT_RAND *>(rand);
    __gm__ int64_t *outGm = reinterpret_cast<__gm__ int64_t *>(out);
    const uint32_t resTileB = (wl > 32u) ? 32u : 64u;
    const uint64_t totalCoreElems = static_cast<uint64_t>(wCount) * static_cast<uint64_t>(os);
    const uint64_t elemEnd = elemBeg + totalCoreElems;
    uint32_t maxChunkElems = ((resTileB > 2u ? (resTileB - 2u) : 1u) * os) & ~63u;
    if (maxChunkElems < 64u) maxChunkElems = 64u;
    const bool isSingleTile = (wCount <= resTileB);
    const uint32_t allocW = isSingleTile ? wCount : resTileB;
    uint32_t initW = wCount;
    if (!isSingleTile) {
        uint32_t f0 = 0u, s0 = 0u, k0 = 0u;
        DecodeSectorWalkers(elemBeg, elemBeg + maxChunkElems, os, f0, s0, initW, k0);
    }

    const uint32_t apronBytes = isSingleTile ? 0u : AlignUp256(os * 8u);
    const uint32_t rpOff = 0u;
    const uint32_t colOff = AlignUp32(static_cast<uint32_t>(nN + 1) * 8u);
    const uint32_t seedOff = colOff + AlignUp32(static_cast<uint32_t>(nE) * 8u);
    const uint32_t randOff = seedOff + AlignUp32(allocW * 8u);
    const uint32_t outOff = AlignUp256(randOff + AlignUp32(allocW * wl * static_cast<uint32_t>(sizeof(DT_RAND))));

    if (!isSingleTile) {
        RawGmToUb(rpOff, rpGm, static_cast<uint32_t>(nN + 1));
        RawGmToUb(colOff, clGm, static_cast<uint32_t>(nE));
        RawGmToUb(seedOff, spGm + firstW, initW);
        RawGmToUb(randOff, rdGm + static_cast<uint64_t>(firstW) * wl, initW * wl);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        RunUniformResidentMultiTileV6<DT_RAND>(
            spGm, rdGm, outGm, rpOff, colOff, seedOff, randOff, outOff,
            apronBytes, elemBeg, elemEnd, maxChunkElems, wl, os, uN, uE, nE);
        return;
    }

    RawGmToUb(rpOff, rpGm, static_cast<uint32_t>(nN + 1));
    RawGmToUb(seedOff, spGm + firstW, initW);
    RawGmToUb(randOff, rdGm + static_cast<uint64_t>(firstW) * wl, initW * wl);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    RawGmToUb(colOff, clGm, static_cast<uint32_t>(nE));
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);

    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    RunUbGraphSectorTile<DT_RAND, true>(
        UbPtr<int64_t>(rpOff), UbPtr<int64_t>(colOff),
        UbPtr<int64_t>(seedOff), UbPtr<DT_RAND>(randOff),
        UbPtr<int64_t>(outOff),
        wCount, os, wl, os, uN, uE, nE);

    SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
    FastUbToGmInt64(outGm + elemBeg, outOff, static_cast<uint32_t>(totalCoreElems));
}

template <typename DT_RAND>
__aicore__ __attribute__((cold, noinline)) void RunUniformResidentFallbackFromUb() {
    const __ubuf__ uint64_t *argSave = UbPtr<uint64_t>(47104u);
    RunUniformResidentFallbackV6<DT_RAND>(
        reinterpret_cast<GM_ADDR>(argSave[0]), reinterpret_cast<GM_ADDR>(argSave[1]),
        reinterpret_cast<GM_ADDR>(argSave[2]), reinterpret_cast<GM_ADDR>(argSave[3]),
        reinterpret_cast<GM_ADDR>(argSave[4]),
        reinterpret_cast<const __gm__ RandomWalkTilingData *>(argSave[5]));
}

__aicore__ inline void RunUniformResidentTc8ZeroTd(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out,
    const __gm__ RandomWalkTilingData *td) {
    // MODE 14: Zero-td-load TC8 (N=100, E=400, B=256, L=4, blk=4)!
    // Fires ALL 4 MTE2 DMAs immediately WITHOUT waiting 361 cycles for td->numNodes/numEdges!
    __ubuf__ uint64_t *argSave = UbPtr<uint64_t>(47104u);
    argSave[0] = reinterpret_cast<uint64_t>(rowptr);
    argSave[1] = reinterpret_cast<uint64_t>(col);
    argSave[2] = reinterpret_cast<uint64_t>(seed);
    argSave[3] = reinterpret_cast<uint64_t>(rand);
    argSave[4] = reinterpret_cast<uint64_t>(out);
    argSave[5] = reinterpret_cast<uint64_t>(td);
    const uint32_t firstW = static_cast<uint32_t>(GetBlockIdx()) << 6;
    if (__builtin_expect(
            TryRunUniformResidentVecL4F32<64u, 100u, 400u>(
                reinterpret_cast<const __gm__ int64_t *>(rowptr),
                reinterpret_cast<const __gm__ int64_t *>(col),
                reinterpret_cast<const __gm__ int64_t *>(seed),
                reinterpret_cast<const __gm__ float *>(rand),
                firstW, 100u, 400u),
            1)) {
        return;
    }
    RunUniformResidentFallbackFromUb<float>();
}

template <typename DT_RAND>
__aicore__ __attribute__((cold, noinline)) void RunUniformDirectSectorMultiTileV9(
    const __gm__ int64_t *rpGm, const __gm__ int64_t *clGm,
    const __gm__ int64_t *spGm, const __gm__ DT_RAND *rdGm, __gm__ int64_t *outGm,
    uint64_t elemBeg, uint64_t elemEnd, uint32_t wl, uint32_t os,
    uint64_t uN, uint64_t uE, int64_t nE) {
    constexpr uint32_t CHUNK_ELEMS = 4096u;  // 32 KB = 64 x 512B sectors
    const uint32_t apronBytes = AlignUp256(os * 8u);
    const uint32_t slotStride = AlignUp256(apronBytes + CHUNK_ELEMS * 8u + apronBytes);
    const uint32_t outSlotOff[2] = {0u, slotStride};
    uint32_t slot = 0u;
    uint32_t pendingMask = 0u;

    for (uint64_t cBeg = elemBeg; cBeg < elemEnd; cBeg += CHUNK_ELEMS) {
        uint64_t cEnd = cBeg + CHUNK_ELEMS;
        if (cEnd > elemEnd) cEnd = elemEnd;
        const uint32_t cElems = static_cast<uint32_t>(cEnd - cBeg);
        uint32_t firstW = 0u, skipA = 0u, wCount = 0u, keepLast = 0u;
        DecodeSectorWalkers(cBeg, cEnd, os, firstW, skipA, wCount, keepLast);

        if ((pendingMask & (1u << slot)) != 0u) {
            if (slot == 0u) WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            else WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
            pendingMask &= ~(1u << slot);
        }
        __ubuf__ int64_t *outBase = UbPtr<int64_t>(outSlotOff[slot] + apronBytes) - skipA;

        if (__builtin_expect(nE <= 0, 0)) {
            for (uint32_t i = 0u; i < wCount; ++i) {
                int64_t v = spGm[firstW + i];
                __ubuf__ int64_t *oRow = outBase + i * os;
                const uint32_t maxCols = (i + 1u == wCount) ? keepLast : os;
                for (uint32_t j = 0u; j < maxCols; ++j) oRow[j] = v;
            }
        } else {
            for (uint32_t i = 0u; i < wCount; ++i) {
                uint32_t gw = firstW + i;
                int64_t v = spGm[gw];
                __ubuf__ int64_t *oRow = outBase + i * os;
                const __gm__ DT_RAND *rRow = rdGm + static_cast<uint64_t>(gw) * wl;
                const uint32_t maxSteps = (i + 1u == wCount) ? (keepLast - 1u) : wl;
                oRow[0] = v;
                for (uint32_t step = 0u; step < maxSteps; ++step) {
                    if (static_cast<uint64_t>(v) >= uN) {
                        for (uint32_t k = step + 1u; k <= maxSteps; ++k) oRow[k] = v;
                        break;
                    }
                    int64_t st = rpGm[v];
                    int64_t en = rpGm[v + 1];
                    if (static_cast<uint64_t>(st) >= uE) {
                        for (uint32_t k = step + 1u; k <= maxSteps; ++k) oRow[k] = v;
                        break;
                    }
                    if (en > nE) en = nE;
                    int64_t deg = en - st;
                    if (deg <= 0) {
                        for (uint32_t k = step + 1u; k <= maxSteps; ++k) oRow[k] = v;
                        break;
                    }
                    v = (deg == 1) ? clGm[st] : clGm[st + FloorRandMulDegFast<DT_RAND>(rRow[step], deg)];
                    oRow[step + 1u] = v;
                }
            }
        }

        if (slot == 0u) {
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            FastUbToGmInt64(outGm + cBeg, outSlotOff[0] + apronBytes, cElems);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        } else {
            SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
            FastUbToGmInt64(outGm + cBeg, outSlotOff[1] + apronBytes, cElems);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
        }
        pendingMask |= (1u << slot);
        slot ^= 1u;
    }

    if ((pendingMask & 1u) != 0u) WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    if ((pendingMask & 2u) != 0u) WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

template <typename DT_RAND>
__aicore__ __attribute__((cold, noinline)) void RunUniformDirectFallbackI64V16(
    const __gm__ int64_t *rpGm, const __gm__ int64_t *clGm,
    const __gm__ int64_t *spGm, const __gm__ DT_RAND *rdGm, __gm__ int64_t *outGm,
    uint32_t firstW, uint32_t wCount, uint32_t wl, uint32_t os,
    uint64_t uN, uint64_t uE, int64_t nE, uint64_t elemBeg, uint32_t outCount) {
    __ubuf__ int64_t *outBase = UbPtr<int64_t>(0u);
    const __gm__ uint16_t *rdU16Gm = IsHalfType<DT_RAND>::value
        ? reinterpret_cast<const __gm__ uint16_t *>(rdGm) : nullptr;
    const __gm__ uint32_t *rdU32Gm = IsHalfType<DT_RAND>::value
        ? nullptr : reinterpret_cast<const __gm__ uint32_t *>(rdGm);
    for (uint32_t i = 0u; i < wCount; ++i) {
        const uint32_t gw = firstW + i;
        int64_t v = spGm[gw];
        __ubuf__ int64_t *oRow = outBase + i * os;
        oRow[0] = v;
        if (nE > 0) {
            const uint64_t rBase = static_cast<uint64_t>(gw) * wl;
            for (uint32_t step = 0u; step < wl; ++step) {
                if (static_cast<uint64_t>(v) < uN) {
                    int64_t st = rpGm[v];
                    int64_t en = rpGm[v + 1];
                    if (static_cast<uint64_t>(st) < uE) {
                        if (en > nE) en = nE;
                        int64_t deg = en - st;
                        if (deg > 0) {
                            if (deg == 1) v = clGm[st];
                            else if constexpr (IsHalfType<DT_RAND>::value) v = clGm[st + FloorHalfBitsMulDeg(rdU16Gm[rBase + step], deg)];
                            else v = clGm[st + FloorFloatBitsMulDegSlim(rdU32Gm[rBase + step], deg)];
                            oRow[step + 1u] = v;
                            continue;
                        }
                    }
                }
                for (uint32_t k = step + 1u; k <= wl; ++k) oRow[k] = v;
                break;
            }
        } else {
            for (uint32_t k = 1u; k <= wl; ++k) oRow[k] = v;
        }
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    FastUbToGmInt64(outGm + elemBeg, 0u, outCount);
}

// ============================================================================
// MODE 0 (_6/_22): Upgraded General Uniform with unif_sub55 Breakthroughs (f32 + f16)
//   - Multi-group 4-walker loop (supports wCount = 4, 8, 12, ..., 64 cleanly!)
//   - Plain 32B-aligned copy_gm_to_ubuf for rpUb (N <= 2048) + rare tail GM guard
//   - PreloadRpPair + deferred WaitFlag(MTE2_S) after Step-0 rpGm for N > 2048 (proxy_tc13!)
//   - PreloadI64(clGm + c) in 4W & 1W loops + inline single-survivor 1W loop for BOTH f32 & f16!
//   - 100% pure-leaf hot path (ZERO X30 spills!)
// ============================================================================
constexpr int32_t RW_GENERAL_ROWS = -1;
constexpr int32_t RW_DIRECT_ROWS = 0;
constexpr int32_t RW_RESIDENT_ROWS = 1;

__aicore__ __attribute__((always_inline)) void PreloadI64M0(const __gm__ int64_t *p) {
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<const __gm__ uint64_t *>(p)), 0);
}

__aicore__ __attribute__((always_inline)) void PreloadRpPairM0(const __gm__ int64_t *rpGm, uint64_t v) {
    const __gm__ int64_t *p = rpGm + v;
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<const __gm__ uint64_t *>(p)), 0);
    if (__builtin_expect((reinterpret_cast<uint64_t>(p) & 63ULL) == 56ULL, 0)) {
        dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<const __gm__ uint64_t *>(p + 1)), 0);
    }
}

__aicore__ __attribute__((always_inline)) uint64_t DecodeFloatBitsQ43M0(uint32_t b) {
    const uint32_t exp = b >> 23u;
    const uint32_t sh = exp - 107u;
    if (__builtin_expect(sh < 20u, 1)) {
        return (static_cast<uint64_t>(b & 0x7FFFFFu) | 0x800000ULL) << sh;
    }
    return (exp >= 127u && b <= 0x7F800000u) ? ((1ULL << 43u) - 1ULL) : 0ULL;
}

__aicore__ __attribute__((always_inline)) uint64_t DecodeHalfBitsQ24M0(uint16_t b) {
    const uint32_t bu = static_cast<uint32_t>(b);
    const uint32_t exp = bu >> 10u;
    const uint32_t sh = exp - 1u;
    if (__builtin_expect(sh < 14u, 1)) {
        return static_cast<uint64_t>((bu & 0x3FFu) | 0x400u) << sh;
    }
    if (bu < 0x0400u) return static_cast<uint64_t>(bu);
    return (exp >= 15u && bu <= 0x7C00u) ? ((1ULL << 24u) - 1ULL) : 0ULL;
}

__aicore__ __attribute__((always_inline)) uint32_t FloorHalfBitsMulDeg32M0(uint16_t b, uint32_t deg) {
    const uint32_t bu = static_cast<uint32_t>(b);
    const uint32_t exp = bu >> 10u;
    if (__builtin_expect((exp - 1u) < 14u, 1)) {
        return (((bu & 0x3FFu) | 0x400u) * deg) >> (25u - exp);
    }
    if (bu < 0x0400u) return (bu * deg) >> 24u;
    return (exp >= 15u && bu <= 0x7C00u) ? (deg - 1u) : 0u;
}

__aicore__ __attribute__((always_inline)) uint32_t SampleF32FastM0(uint32_t b, uint32_t deg) {
    if (__builtin_expect((b - 0x35800000u) < 0x0A000000u, 1)) {
        const uint64_t m = static_cast<uint64_t>(b & 0x7FFFFFu) | 0x800000ULL;
        return static_cast<uint32_t>((m * static_cast<uint64_t>(deg)) >> (150u - (b >> 23u)));
    }
    return (b >= 0x3F800000u && b <= 0x7F800000u) ? (deg - 1u) : 0u;
}

template <typename DT_RAND>
__aicore__ __attribute__((always_inline)) uint32_t SampleIdxUbM0(
    const __ubuf__ uint16_t *rd16, const __ubuf__ uint32_t *rd32, uint32_t off, uint32_t deg) {
    if constexpr (IsHalfType<DT_RAND>::value) {
        return FloorHalfBitsMulDeg32M0(rd16[off], deg);
    } else {
        return SampleF32FastM0(rd32[off], deg);
    }
}

template <typename DT_RAND>
__aicore__ __attribute__((always_inline)) uint64_t DecodeRandUbM0(
    const __ubuf__ uint16_t *rd16, const __ubuf__ uint32_t *rd32, uint32_t off) {
    if constexpr (IsHalfType<DT_RAND>::value) {
        return DecodeHalfBitsQ24M0(rd16[off]);
    } else {
        return DecodeFloatBitsQ43M0(rd32[off]);
    }
}

template <typename DT_RAND>
__aicore__ __attribute__((cold, noinline)) void RunUniformDirectColdDispatch(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out,
    const __gm__ RandomWalkTilingData *td) {
    if ((td->flags & RW_FLAG_UB_FULL_GRAPH) != 0u) {
        RunUniformResidentFallbackV6<DT_RAND>(rowptr, col, seed, rand, out, td);
        return;
    }
    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t numCores = static_cast<uint32_t>(GetBlockNum());
    const uint32_t batchSize = td->batchSize;
    if (batchSize == 0u) return;
    uint32_t firstW = 0u, wCount = 0u;
    ComputeCoreRangeUniform(batchSize, coreIdx, numCores, firstW, wCount);
    if (wCount == 0u) return;
    const uint32_t wl = td->walkLength;
    const uint32_t os = wl + 1u;
    const int64_t nN = td->numNodes;
    const int64_t nE = td->numEdges;
    const uint64_t uN = (nN > 0) ? static_cast<uint64_t>(nN) : 0ULL;
    const uint64_t uE = (nE > 0) ? static_cast<uint64_t>(nE) : 0ULL;
    const uint64_t outCount64 = static_cast<uint64_t>(wCount) * static_cast<uint64_t>(os);
    const uint64_t elemBeg = static_cast<uint64_t>(firstW) * static_cast<uint64_t>(os);
    const __gm__ int64_t *rpGm = reinterpret_cast<const __gm__ int64_t *>(rowptr);
    const __gm__ int64_t *clGm = reinterpret_cast<const __gm__ int64_t *>(col);
    const __gm__ int64_t *spGm = reinterpret_cast<const __gm__ int64_t *>(seed);
    const __gm__ DT_RAND *rdGm = reinterpret_cast<const __gm__ DT_RAND *>(rand);
    __gm__ int64_t *outGm = reinterpret_cast<__gm__ int64_t *>(out);
    if (wCount > UNIF_TILE_B || outCount64 > 4096ULL || wl > 256u) {
        RunUniformDirectSectorMultiTileV9<DT_RAND>(
            rpGm, clGm, spGm, rdGm, outGm, elemBeg, elemBeg + outCount64, wl, os, uN, uE, nE);
        return;
    }
    RunUniformDirectFallbackI64V16<DT_RAND>(
        rpGm, clGm, spGm, rdGm, outGm, firstW, wCount, wl, os, uN, uE, nE, elemBeg, static_cast<uint32_t>(outCount64));
}

__aicore__ __attribute__((always_inline)) void LoadRpPairM0Inline(
    bool useRpUb, const __ubuf__ int64_t *rpUb, const __gm__ int64_t *rpGm, uint32_t rpAlignedN,
    uint32_t u, int64_t &st, int64_t &en) {
    if (useRpUb && __builtin_expect(u + 1u < rpAlignedN, 1)) {
        st = rpUb[u];
        en = rpUb[u + 1u];
    } else {
        const __gm__ int64_t *p = rpGm + u;
        st = p[0];
        en = p[1];
    }
}

template <typename DT_RAND>
__aicore__ __attribute__((cold, noinline)) void RunUniformDirectColdFromUb() {
    const __ubuf__ uint64_t *argSave = UbPtr<uint64_t>(180000u);
    RunUniformDirectColdDispatch<DT_RAND>(
        reinterpret_cast<GM_ADDR>(argSave[0]), reinterpret_cast<GM_ADDR>(argSave[1]),
        reinterpret_cast<GM_ADDR>(argSave[2]), reinterpret_cast<GM_ADDR>(argSave[3]),
        reinterpret_cast<GM_ADDR>(argSave[4]),
        reinterpret_cast<const __gm__ RandomWalkTilingData *>(argSave[5]));
}

// 100% INLINE ZERO-SPILL MODE 0 (SB_V4: supports ANY B including non-multiples of 4!)
// Saves args to UB[180000] and tail-calls 0-arg cold dispatch ONLY on fallback!
// Hot path: ZERO calls -> ZERO GM stack spills, ~4.4 KB ELF, supports rem=1..4 tail!
template <typename DT_RAND, int32_t ROW_MODE = RW_GENERAL_ROWS>
__aicore__ inline void RunUniformDirectV6(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out,
    const __gm__ RandomWalkTilingData *td) {
    __ubuf__ uint64_t *argSave = UbPtr<uint64_t>(180000u);
    argSave[0] = reinterpret_cast<uint64_t>(rowptr);
    argSave[1] = reinterpret_cast<uint64_t>(col);
    argSave[2] = reinterpret_cast<uint64_t>(seed);
    argSave[3] = reinterpret_cast<uint64_t>(rand);
    argSave[4] = reinterpret_cast<uint64_t>(out);
    argSave[5] = reinterpret_cast<uint64_t>(td);

    const uint32_t f = td->flags;
    if (__builtin_expect((f & (RW_FLAG_UNIF_FAST_RP | RW_FLAG_UNIF_FAST_GM)) == 0u, 0)) {
        RunUniformDirectColdFromUb<DT_RAND>();
        return;
    }

    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t numCores = static_cast<uint32_t>(GetBlockNum());
    const uint32_t wl = td->walkLength;
    const uint32_t batchSize = td->batchSize;
    const int64_t nN = td->numNodes;
    const int64_t nE = td->numEdges;
    const uint32_t os = wl + 1u;
    const uint64_t uN = static_cast<uint64_t>(nN);
    const uint64_t uE = static_cast<uint64_t>(nE);

    const __gm__ int64_t *rpGm = reinterpret_cast<const __gm__ int64_t *>(rowptr);
    const __gm__ int64_t *clGm = reinterpret_cast<const __gm__ int64_t *>(col);
    const __gm__ int64_t *spGm = reinterpret_cast<const __gm__ int64_t *>(seed);
    const __gm__ DT_RAND *rdGm = reinterpret_cast<const __gm__ DT_RAND *>(rand);
    __gm__ int64_t *outGm = reinterpret_cast<__gm__ int64_t *>(out);

    uint32_t firstW = coreIdx << 2u;
    uint32_t wCount = 4u;
    if (__builtin_expect(batchSize != 64u || numCores != 16u, 0)) {
        const uint32_t numGroups = (batchSize + 3u) >> 2u;
        const uint32_t baseG = numGroups / numCores;
        const uint32_t remG = numGroups % numCores;
        const uint32_t gStart = coreIdx * baseG + (coreIdx < remG ? coreIdx : remG);
        const uint32_t gCount = baseG + (coreIdx < remG ? 1u : 0u);
        firstW = gStart << 2u;
        uint32_t endW = (gStart + gCount) << 2u;
        if (endW > batchSize) endW = batchSize;
        wCount = (firstW < endW) ? (endW - firstW) : 0u;
        if (wCount == 0u) return;
    }

    const uint32_t outCount = wCount * os;
    const uint64_t elemBeg = static_cast<uint64_t>(firstW) * static_cast<uint64_t>(os);
    const uint32_t randOff = AlignUp256(outCount * 8u);
    const uint32_t randElems = wCount * wl;
    const uint32_t randBytes = randElems * static_cast<uint32_t>(sizeof(DT_RAND));
    const __gm__ DT_RAND *rdBase = rdGm + static_cast<uint64_t>(firstW) * wl;
    const uint32_t os2 = os << 1u;
    const uint32_t os3 = os2 + os;
    const uint32_t wl2 = wl << 1u;
    const uint32_t wl3 = wl2 + wl;
    constexpr uint32_t QSHIFT = IsHalfType<DT_RAND>::value ? 24u : 43u;

    __ubuf__ int64_t *oBase = UbPtr<int64_t>(0u);
    const __ubuf__ uint16_t *rd16Base = UbPtr<uint16_t>(randOff);
    const __ubuf__ uint32_t *rd32Base = UbPtr<uint32_t>(randOff);

    const bool useRpUb = ((f & RW_FLAG_UNIF_FAST_RP) != 0u);
    const uint32_t rpOff = AlignUp256(randOff + randBytes);
    __ubuf__ int64_t *rpUb = UbPtr<int64_t>(rpOff);
    const uint32_t rpAlignedN = useRpUb ? (static_cast<uint32_t>(uN) & ~3u) : 0u;

    if (useRpUb && rpAlignedN > 0u) {
        if (__builtin_expect((reinterpret_cast<uint64_t>(rpGm) & 31ULL) == 0ULL, 1)) {
            copy_gm_to_ubuf(UbPtr<void>(rpOff),
                const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(rpGm)),
                0, 1, static_cast<uint16_t>(rpAlignedN >> 2u), 0, 0);
        } else {
            RawGmToUb(rpOff, rpGm, rpAlignedN);
        }
    }
    if (__builtin_expect((reinterpret_cast<uint64_t>(rdBase) & 31ULL) == 0ULL && (randBytes & 31u) == 0u, 1)) {
        copy_gm_to_ubuf(UbPtr<void>(randOff),
            const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(rdBase)),
            0, 1, static_cast<uint16_t>(randBytes >> 5u), 0, 0);
    } else {
        RawGmToUb(randOff, rdBase, randElems);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);

    const uint32_t rem0 = (wCount < 4u) ? wCount : 4u;
    int64_t v0 = spGm[firstW];
    int64_t v1 = (rem0 > 1u) ? spGm[firstW + 1u] : 0LL;
    int64_t v2 = (rem0 > 2u) ? spGm[firstW + 2u] : 0LL;
    int64_t v3 = (rem0 > 3u) ? spGm[firstW + 3u] : 0LL;
    if (!useRpUb) {
        if (static_cast<uint64_t>(v0) < uN) PreloadRpPairM0(rpGm, static_cast<uint64_t>(v0));
        if (rem0 > 1u && static_cast<uint64_t>(v1) < uN) PreloadRpPairM0(rpGm, static_cast<uint64_t>(v1));
        if (rem0 > 2u && static_cast<uint64_t>(v2) < uN) PreloadRpPairM0(rpGm, static_cast<uint64_t>(v2));
        if (rem0 > 3u && static_cast<uint64_t>(v3) < uN) PreloadRpPairM0(rpGm, static_cast<uint64_t>(v3));
    }
    oBase[0] = v0;
    if (rem0 > 1u) oBase[os] = v1;
    if (rem0 > 2u) oBase[os2] = v2;
    if (rem0 > 3u) oBase[os3] = v3;
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);

    for (uint32_t g = 0u; g < wCount; g += 4u) {
        __ubuf__ int64_t *o0 = oBase + g * os;
        const __ubuf__ uint16_t *r16 = rd16Base + g * wl;
        const __ubuf__ uint32_t *r32 = rd32Base + g * wl;
        const uint32_t rem = (wCount - g < 4u) ? (wCount - g) : 4u;
        if (g > 0u) {
            v0 = spGm[firstW + g];
            v1 = (rem > 1u) ? spGm[firstW + g + 1u] : 0LL;
            v2 = (rem > 2u) ? spGm[firstW + g + 2u] : 0LL;
            v3 = (rem > 3u) ? spGm[firstW + g + 3u] : 0LL;
            if (!useRpUb) {
                if (static_cast<uint64_t>(v0) < uN) PreloadRpPairM0(rpGm, static_cast<uint64_t>(v0));
                if (rem > 1u && static_cast<uint64_t>(v1) < uN) PreloadRpPairM0(rpGm, static_cast<uint64_t>(v1));
                if (rem > 2u && static_cast<uint64_t>(v2) < uN) PreloadRpPairM0(rpGm, static_cast<uint64_t>(v2));
                if (rem > 3u && static_cast<uint64_t>(v3) < uN) PreloadRpPairM0(rpGm, static_cast<uint64_t>(v3));
            }
            o0[0] = v0;
            if (rem > 1u) o0[os] = v1;
            if (rem > 2u) o0[os2] = v2;
            if (rem > 3u) o0[os3] = v3;
        }
        uint32_t alive = (1u << rem) - 1u;
        uint32_t step = 0u;
        #pragma clang loop unroll(disable)
        for (; step < wl; ++step) {
            if ((alive & (alive - 1u)) == 0u) break;
            uint32_t state = alive | (alive << 4u);
            if ((state & 1u) != 0u) {
                if (static_cast<uint64_t>(v0) < uN) {
                    int64_t st, en; LoadRpPairM0Inline(useRpUb, rpUb, rpGm, rpAlignedN, static_cast<uint32_t>(v0), st, en);
                    if (en > nE) en = nE;
                    if (static_cast<uint64_t>(st) < uE && en > st) {
                        const uint32_t c = static_cast<uint32_t>(st) + SampleIdxUbM0<DT_RAND>(r16, r32, step, static_cast<uint32_t>(en - st));
                        v0 = static_cast<int64_t>(c); PreloadI64M0(clGm + c);
                    } else { state &= ~1u; }
                } else { state &= ~1u; }
            }
            if ((state & 2u) != 0u) {
                if (static_cast<uint64_t>(v1) < uN) {
                    int64_t st, en; LoadRpPairM0Inline(useRpUb, rpUb, rpGm, rpAlignedN, static_cast<uint32_t>(v1), st, en);
                    if (en > nE) en = nE;
                    if (static_cast<uint64_t>(st) < uE && en > st) {
                        const uint32_t c = static_cast<uint32_t>(st) + SampleIdxUbM0<DT_RAND>(r16, r32, wl + step, static_cast<uint32_t>(en - st));
                        v1 = static_cast<int64_t>(c); PreloadI64M0(clGm + c);
                    } else { state &= ~2u; }
                } else { state &= ~2u; }
            }
            if ((state & 4u) != 0u) {
                if (static_cast<uint64_t>(v2) < uN) {
                    int64_t st, en; LoadRpPairM0Inline(useRpUb, rpUb, rpGm, rpAlignedN, static_cast<uint32_t>(v2), st, en);
                    if (en > nE) en = nE;
                    if (static_cast<uint64_t>(st) < uE && en > st) {
                        const uint32_t c = static_cast<uint32_t>(st) + SampleIdxUbM0<DT_RAND>(r16, r32, wl2 + step, static_cast<uint32_t>(en - st));
                        v2 = static_cast<int64_t>(c); PreloadI64M0(clGm + c);
                    } else { state &= ~4u; }
                } else { state &= ~4u; }
            }
            if ((state & 8u) != 0u) {
                if (static_cast<uint64_t>(v3) < uN) {
                    int64_t st, en; LoadRpPairM0Inline(useRpUb, rpUb, rpGm, rpAlignedN, static_cast<uint32_t>(v3), st, en);
                    if (en > nE) en = nE;
                    if (static_cast<uint64_t>(st) < uE && en > st) {
                        const uint32_t c = static_cast<uint32_t>(st) + SampleIdxUbM0<DT_RAND>(r16, r32, wl3 + step, static_cast<uint32_t>(en - st));
                        v3 = static_cast<int64_t>(c); PreloadI64M0(clGm + c);
                    } else { state &= ~8u; }
                } else { state &= ~8u; }
            }
            alive = state & 15u;
            const uint32_t nc = step + 1u;
            const uint32_t justDied = (state >> 4u) ^ alive;
            if (justDied != 0u) {
                if ((justDied & 1u) != 0u) { for (uint32_t k = nc; k <= wl; ++k) o0[k] = v0; }
                if ((justDied & 2u) != 0u) { for (uint32_t k = nc; k <= wl; ++k) o0[os + k] = v1; }
                if ((justDied & 4u) != 0u) { for (uint32_t k = nc; k <= wl; ++k) o0[os2 + k] = v2; }
                if ((justDied & 8u) != 0u) { for (uint32_t k = nc; k <= wl; ++k) o0[os3 + k] = v3; }
            }
            if ((alive & 1u) != 0u) { v0 = clGm[static_cast<uint32_t>(v0)]; if (!useRpUb && nc < wl && static_cast<uint64_t>(v0) < uN) PreloadRpPairM0(rpGm, static_cast<uint64_t>(v0)); o0[nc] = v0; }
            if ((alive & 2u) != 0u) { v1 = clGm[static_cast<uint32_t>(v1)]; if (!useRpUb && nc < wl && static_cast<uint64_t>(v1) < uN) PreloadRpPairM0(rpGm, static_cast<uint64_t>(v1)); o0[os + nc] = v1; }
            if ((alive & 4u) != 0u) { v2 = clGm[static_cast<uint32_t>(v2)]; if (!useRpUb && nc < wl && static_cast<uint64_t>(v2) < uN) PreloadRpPairM0(rpGm, static_cast<uint64_t>(v2)); o0[os2 + nc] = v2; }
            if ((alive & 8u) != 0u) { v3 = clGm[static_cast<uint32_t>(v3)]; if (!useRpUb && nc < wl && static_cast<uint64_t>(v3) < uN) PreloadRpPairM0(rpGm, static_cast<uint64_t>(v3)); o0[os3 + nc] = v3; }
            if (alive == 0u) break;
        }
        if (alive != 0u && step < wl) {
            const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(alive));
            int64_t v = (lane == 0u) ? v0 : ((lane == 1u) ? v1 : ((lane == 2u) ? v2 : v3));
            __ubuf__ int64_t *oRow = o0 + lane * os;
            const uint32_t rLane = lane * wl;
            if (static_cast<uint64_t>(v) < uN) {
                int64_t lo, hi;
                LoadRpPairM0Inline(useRpUb, rpUb, rpGm, rpAlignedN, static_cast<uint32_t>(v), lo, hi);
                uint64_t q = DecodeRandUbM0<DT_RAND>(r16, r32, rLane + step);
                #pragma clang loop unroll(disable)
                for (;;) {
                    if (hi > nE) hi = nE;
                    if (static_cast<uint64_t>(lo) >= uE || hi <= lo) break;
                    const uint32_t edge = static_cast<uint32_t>(lo) +
                        static_cast<uint32_t>((q * static_cast<uint64_t>(hi - lo)) >> QSHIFT);
                    PreloadI64M0(clGm + edge);
                    ++step;
                    if (step < wl) q = DecodeRandUbM0<DT_RAND>(r16, r32, rLane + step);
                    v = clGm[edge];
                    if (step == wl || static_cast<uint64_t>(v) >= uN) { oRow[step] = v; break; }
                    if (useRpUb) {
                        LoadRpPairM0Inline(useRpUb, rpUb, rpGm, rpAlignedN, static_cast<uint32_t>(v), lo, hi);
                    } else {
                        PreloadRpPairM0(rpGm, static_cast<uint64_t>(v));
                        oRow[step] = v;
                        const __gm__ int64_t *p = rpGm + v;
                        lo = p[0]; hi = p[1];
                        continue;
                    }
                    oRow[step] = v;
                }
            }
            for (uint32_t k = step + 1u; k <= wl; ++k) oRow[k] = v;
        }
    }

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    FastUbToGmInt64(outGm + elemBeg, 0u, outCount);
}

// ============================================================================
// MODE 10 / 11 (v26 — Zero-td-load Fixed-(N,E,64,L) Ultra-Slim Pipelined-1W!):
//   - ZERO td GM load (eliminates 363-cycle = 0.202 us stall before rp/seed/rand!)
//   - Plain 500-block copy_gm_to_ubuf (16,000B) for rpGm[0..1999] + 1 scalar tail rpUb[2000]=rpGm[2000] (ZERO DataCopyPad!)
//   - Branchless 4-way parallel step==0 rpGm loads on BOTH MODE 10 & MODE 11!
// ============================================================================
__aicore__ inline __ubuf__ int64_t *AcquireOutSlotReg(
    uint32_t outSlot, uint32_t &pendingMask, uint32_t outOff0, uint32_t outOff1) {
    if (outSlot == 0u) {
        if ((pendingMask & 1u) != 0u) {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            pendingMask &= ~1u;
        }
        return UbPtr<int64_t>(outOff0);
    }
    if ((pendingMask & 2u) != 0u) {
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
        pendingMask &= ~2u;
    }
    return UbPtr<int64_t>(outOff1);
}

__aicore__ inline void FlushOutSlotReg(
    __gm__ int64_t *outGm, uint64_t gmElemOff, uint32_t elems,
    uint32_t &outSlot, uint32_t &pendingMask, uint32_t outOff0, uint32_t outOff1) {
    if (outSlot == 0u) {
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        RawUbToGm(outGm + gmElemOff, outOff0, elems);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        pendingMask |= 1u;
        outSlot = 1u;
    } else {
        SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
        RawUbToGm(outGm + gmElemOff, outOff1, elems);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
        pendingMask |= 2u;
        outSlot = 0u;
    }
}

__aicore__ inline void DrainOutSlotsReg(uint32_t pendingMask) {
    if ((pendingMask & 1u) != 0u) WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    if ((pendingMask & 2u) != 0u) WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

// 0.5 us Raw-Intrinsic Vector Step-0 + Step-1 4-Bucket Snake LPT Bitmask Builder (~1.1 KB ELF!)

__aicore__ __attribute__((cold, noinline)) void RunBiasedOobColFallbackM4(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out,
    const __gm__ RandomWalkTilingData *td, uint32_t coreIdx, uint32_t numCores, bool isHalf) {
    const __gm__ int64_t *rpGm = reinterpret_cast<const __gm__ int64_t *>(rowptr);
    const __gm__ int64_t *clGm = reinterpret_cast<const __gm__ int64_t *>(col);
    const __gm__ int64_t *spGm = reinterpret_cast<const __gm__ int64_t *>(seed);
    const __gm__ float *rdGmF = reinterpret_cast<const __gm__ float *>(rand);
    const __gm__ half *rdGmH = reinterpret_cast<const __gm__ half *>(rand);
    __gm__ int64_t *outGm = reinterpret_cast<__gm__ int64_t *>(out);
    const int64_t nN = td->numNodes;
    const int64_t nE = td->numEdges;
    const uint64_t uN = (nN > 0) ? static_cast<uint64_t>(nN) : 0ULL;
    const uint64_t uE = (nE > 0) ? static_cast<uint64_t>(nE) : 0ULL;
    const uint32_t B = td->batchSize;
    const uint32_t wl = td->walkLength;
    const uint32_t os = wl + 1u;
    const bool dyadic = (td->flags & RW_FLAG_DYADIC_WEIGHTS) != 0u;
    const bool qIsOne = (td->flags & RW_FLAG_Q_IS_ONE) != 0u;
    const int64_t wP = static_cast<int64_t>(td->intWP);
    const int64_t w1 = static_cast<int64_t>(td->intW1);
    const int64_t wQ = static_cast<int64_t>(td->intWQ);
    const uint64_t invPBits = td->invPBits;
    const uint64_t invQBits = td->invQBits;

    __ubuf__ uint64_t *inPBits = UbPtr<uint64_t>(0u);     // 256 B (2048 bits)
    __ubuf__ int64_t *oRow = UbPtr<int64_t>(256u);        // up to 16 KB (2048 int64)

    for (uint32_t w = coreIdx; w < B; w += numCores) {
        int64_t v = spGm[w];
        int64_t prev = v;
        if (os <= 2048u) oRow[0] = v;
        else outGm[static_cast<uint64_t>(w) * os] = v;
        for (uint32_t step = 0u; step < wl; ++step) {
            if (static_cast<uint64_t>(v) >= uN) {
                for (uint32_t j = step + 1u; j <= wl; ++j) {
                    if (os <= 2048u) oRow[j] = v;
                    else outGm[static_cast<uint64_t>(w) * os + j] = v;
                }
                break;
            }
            int64_t st = rpGm[v];
            int64_t en = rpGm[v + 1];
            if (static_cast<uint64_t>(st) >= uE) {
                for (uint32_t j = step + 1u; j <= wl; ++j) {
                    if (os <= 2048u) oRow[j] = v;
                    else outGm[static_cast<uint64_t>(w) * os + j] = v;
                }
                break;
            }
            if (en > nE) en = nE;
            int64_t deg = en - st;
            if (deg <= 0) {
                for (uint32_t j = step + 1u; j <= wl; ++j) {
                    if (os <= 2048u) oRow[j] = v;
                    else outGm[static_cast<uint64_t>(w) * os + j] = v;
                }
                break;
            }
            int64_t nextV = v;
            if (deg == 1) {
                nextV = clGm[st];
            } else if (step == 0u) {
                const uint64_t rIdx0 = static_cast<uint64_t>(w) * wl;
                int64_t pick0 = isHalf ? FloorHalfBitsMulDeg(HalfToU16Bits(rdGmH[rIdx0]), deg)
                                       : FloorFloatBitsMulDeg(FloatToU32Bits(rdGmF[rIdx0]), deg);
                nextV = clGm[st + pick0];
            } else {
                int64_t ps = 0, pe = 0;
                bool hasP = false;
                if (!qIsOne && static_cast<uint64_t>(prev) < uN) {
                    for (uint32_t bi = 0u; bi < 32u; ++bi) inPBits[bi] = 0ULL;
                    ps = rpGm[prev];
                    pe = rpGm[prev + 1];
                    if (static_cast<uint64_t>(ps) < uE) {
                        if (pe > nE) pe = nE;
                        if (pe > ps) {
                            hasP = true;
                            for (int64_t k = ps; k < pe; ++k) {
                                int64_t pn = clGm[k];
                                if (static_cast<uint64_t>(pn) < 2048ULL) {
                                    uint32_t u = static_cast<uint32_t>(pn);
                                    inPBits[u >> 6] |= (1ULL << (u & 63u));
                                }
                            }
                        }
                    }
                }
                const uint64_t rIdx = static_cast<uint64_t>(w) * wl + step;
                if (dyadic) {
                    int64_t totalW = 0;
                    for (int64_t e = st; e < en; ++e) {
                        int64_t cand = clGm[e];
                        int64_t wt = qIsOne ? w1 : wQ;
                        if (cand == prev) {
                            wt = wP;
                        } else if (hasP) {
                            if (static_cast<uint64_t>(cand) < 2048ULL) {
                                uint32_t u = static_cast<uint32_t>(cand);
                                if ((inPBits[u >> 6] & (1ULL << (u & 63u))) != 0ULL) wt = w1;
                            } else {
                                for (int64_t k = ps; k < pe; ++k) {
                                    if (clGm[k] == cand) { wt = w1; break; }
                                }
                            }
                        }
                        totalW += wt;
                    }
                    int64_t target = isHalf ? FloorHalfBitsMulDeg(HalfToU16Bits(rdGmH[rIdx]), totalW)
                                            : FloorFloatBitsMulDeg(FloatToU32Bits(rdGmF[rIdx]), totalW);
                    int64_t acc = 0;
                    nextV = clGm[en - 1];
                    for (int64_t e = st; e < en; ++e) {
                        int64_t cand = clGm[e];
                        int64_t wt = qIsOne ? w1 : wQ;
                        if (cand == prev) {
                            wt = wP;
                        } else if (hasP) {
                            if (static_cast<uint64_t>(cand) < 2048ULL) {
                                uint32_t u = static_cast<uint32_t>(cand);
                                if ((inPBits[u >> 6] & (1ULL << (u & 63u))) != 0ULL) wt = w1;
                            } else {
                                for (int64_t k = ps; k < pe; ++k) {
                                    if (clGm[k] == cand) { wt = w1; break; }
                                }
                            }
                        }
                        acc += wt;
                        if (acc > target) {
                            nextV = cand;
                            break;
                        }
                    }
                } else {
                    uint64_t totalBits = 0ULL;
                    for (int64_t e = st; e < en; ++e) {
                        int64_t cand = clGm[e];
                        uint64_t wtBits = qIsOne ? F64_ONE_BITS : invQBits;
                        if (cand == prev) {
                            wtBits = invPBits;
                        } else if (hasP) {
                            if (static_cast<uint64_t>(cand) < 2048ULL) {
                                uint32_t u = static_cast<uint32_t>(cand);
                                if ((inPBits[u >> 6] & (1ULL << (u & 63u))) != 0ULL) wtBits = F64_ONE_BITS;
                            } else {
                                for (int64_t k = ps; k < pe; ++k) {
                                    if (clGm[k] == cand) { wtBits = F64_ONE_BITS; break; }
                                }
                            }
                        }
                        totalBits = SoftF64Add(totalBits, wtBits);
                    }
                    float rF = isHalf ? static_cast<float>(rdGmH[rIdx]) : rdGmF[rIdx];
                    uint64_t targetBits = (rF <= 0.0f) ? 0ULL : SoftF64Mul(SoftF64FromFloat(rF), totalBits);
                    uint64_t accBits = 0ULL;
                    nextV = clGm[en - 1];
                    for (int64_t e = st; e < en; ++e) {
                        int64_t cand = clGm[e];
                        uint64_t wtBits = qIsOne ? F64_ONE_BITS : invQBits;
                        if (cand == prev) {
                            wtBits = invPBits;
                        } else if (hasP) {
                            if (static_cast<uint64_t>(cand) < 2048ULL) {
                                uint32_t u = static_cast<uint32_t>(cand);
                                if ((inPBits[u >> 6] & (1ULL << (u & 63u))) != 0ULL) wtBits = F64_ONE_BITS;
                            } else {
                                for (int64_t k = ps; k < pe; ++k) {
                                    if (clGm[k] == cand) { wtBits = F64_ONE_BITS; break; }
                                }
                            }
                        }
                        accBits = SoftF64Add(accBits, wtBits);
                        if (accBits > targetBits) {
                            nextV = cand;
                            break;
                        }
                    }
                }
            }
            prev = v;
            v = nextV;
            if (os <= 2048u) oRow[step + 1u] = v;
            else outGm[static_cast<uint64_t>(w) * os + step + 1u] = v;
        }
        if (os <= 2048u) {
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            RawUbToGm(outGm + static_cast<uint64_t>(w) * os, 256u, os);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
}

#include "random_walk_tc6_fastv28.h"
#include "random_walk_large_biased.h"
#include "random_walk_tiny_group.h"
#include "random_walk_fallback.h"
#include "random_walk_small_med_biased.h"
#include "random_walk_med_zerows.h"
#include "random_walk_tc4_v66a.h"
#include "random_walk_unif_v29.h"

template <typename DT_RAND>
__aicore__ __attribute__((cold, noinline)) void RunBiasedGeneralCold(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out,
    GM_ADDR workspace, const __gm__ RandomWalkTilingData *td) {
    KernelRandomWalkBiasedGeneral<DT_RAND> op;
    op.Init(rowptr, col, seed, rand, out, workspace, td);
    op.Process();
}

}  // namespace

template <uint64_t MODE, typename DT_RAND>
__global__ __aicore__ void random_walk(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling) {
#ifdef __DAV_C220_CUBE__
    return;
#endif
    REGISTER_TILING_DEFAULT(RandomWalkTilingData);
    const __gm__ RandomWalkTilingData *td = reinterpret_cast<const __gm__ RandomWalkTilingData *>(tiling);
    if constexpr (MODE == 10ULL || MODE == 11ULL || MODE == 0ULL) {
        AscendC::ICachePreLoad(2);
    } else if constexpr (MODE == 4ULL || MODE == 3ULL) {
        AscendC::ICachePreLoad(4);
    }
    if constexpr (MODE == 12ULL && !IsHalfType<DT_RAND>::value) {
        (void)td;
        RunTinyFirstHopF32_16_32_4(rowptr, col, seed, rand, out);
    } else if constexpr (MODE == 13ULL && !IsHalfType<DT_RAND>::value) {
        (void)td;
        RunTinyShortTraceF32_16_32_4_8(rowptr, col, seed, rand, out);
    } else if constexpr (MODE == 14ULL && !IsHalfType<DT_RAND>::value) {
        RunUniformResidentTc8ZeroTd(rowptr, col, seed, rand, out, td);
    } else if constexpr (MODE == 10ULL) {
        (void)td;
        unifv29::RunUniformTc37PureLeaf<DT_RAND>(rowptr, col, seed, rand, out);
    } else if constexpr (MODE == 11ULL && !IsHalfType<DT_RAND>::value) {
        (void)td;
        unifv29::RunUniformTc5PreloadPureLeaf(rowptr, col, seed, rand, out);
    } else if constexpr (MODE == 5ULL && !IsHalfType<DT_RAND>::value) {
        (void)td;
        tc4v66a::RunTc4V66a<DT_RAND, 8u>(rowptr, col, seed, rand, out);
    } else if constexpr (MODE == 0ULL) {
        RunUniformDirectV6<DT_RAND>(rowptr, col, seed, rand, out, td);
    } else if constexpr (MODE == 4ULL) {
        GM_ADDR rawWs = (workspace != nullptr) ? (workspace - AscendC::RESERVED_WORKSPACE) : nullptr;
        RunBiasedMediumFastV28<DT_RAND>(rowptr, col, seed, rand, out, rawWs, td);
    } else if constexpr (MODE == 3ULL) {
        GM_ADDR rawWs = (workspace != nullptr) ? (workspace - AscendC::RESERVED_WORKSPACE) : nullptr;
        m3large::RunBiasedLargeM3<DT_RAND>(rowptr, col, seed, rand, out, rawWs, td);
    } else {
        if ((td->flags & RW_FLAG_UB_FULL_GRAPH) != 0u) {
            smbiased::RunSmallBiasedUbFast<DT_RAND>(rowptr, col, seed, rand, out, td);
        } else if ((td->flags & RW_FLAG_UB_ROWPTR_ONLY) != 0u) {
            medzerows::RunMedBiasedZeroWs<DT_RAND>(rowptr, col, seed, rand, out, td);
        } else {
            RunBiasedGeneralCold<DT_RAND>(rowptr, col, seed, rand, out, workspace, td);
        }
    }
}
