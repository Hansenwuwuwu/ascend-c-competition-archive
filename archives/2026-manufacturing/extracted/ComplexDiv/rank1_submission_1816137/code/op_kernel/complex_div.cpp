// Per-dtype ComplexDiv kernel with generalized broadcast templates
#include "kernel_operator.h"
#include "complex_div_tiling.h"

namespace AscendC {
__aicore__ inline void CdSkipSysWorkspace(GM_ADDR) {}
__aicore__ inline void CdWorkspaceAnchor() { AscendC::SetSysWorkspaceForce(nullptr); }
}  // namespace AscendC
#define SetSysWorkspaceForce CdSkipSysWorkspace
#define icache_preload(x) ((void)0)

using namespace AscendC;

namespace {

// Non-allocating L2 cache hint for large single-pass streaming reads, preserving L2 capacity for write-back outputs
constexpr uint64_t L2_STREAM_READ_MIN_BYTES = 8ull * 1024ull * 1024ull;

template <typename T>
__aicore__ inline __gm__ T *MaybeTagL2StreamRead(__gm__ T *p, uint64_t elems, uint64_t totalStreamBytes) {
    if (totalStreamBytes >= L2_STREAM_READ_MIN_BYTES) {
        AscendC::GlobalTensor<T> gt;
        gt.SetGlobalBuffer(p, elems);
        gt.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        return const_cast<__gm__ T *>(gt.GetPhyAddr());
    }
    return p;
}


constexpr uint32_t TINY_SAME            = 0u;
constexpr uint32_t TINY_SCALAR_DIVISOR  = 1u;
constexpr uint32_t TINY_COL_BLK         = 2u;
constexpr uint32_t TINY_GENERAL         = 3u;
constexpr uint32_t TINY_SCALAR_DIVIDEND = 4u;

constexpr uint32_t SIDE_DIVISOR  = 0u;
constexpr uint32_t SIDE_DIVIDEND = 1u;

constexpr uint32_t GEN_FALLBACK        = 0u;
constexpr uint32_t GEN_CONTIG_SAME     = 5u;
constexpr uint32_t GEN_SCALAR_DIVISOR  = 6u;
constexpr uint32_t GEN_SCALAR_DIVIDEND = 7u;
constexpr uint32_t GEN_BCAST_OUTER     = 8u;
constexpr uint32_t GEN_TINY            = 9u;

#ifndef STAGGER_XY_REAL
#define STAGGER_XY_REAL 0
#endif
#ifndef STAGGER_XY_C64
#define STAGGER_XY_C64 0
#endif
#ifndef CONTIG_GRID_STRIDE_REAL
#define CONTIG_GRID_STRIDE_REAL 0
#endif
#ifndef CONTIG_GRID_STRIDE_C64
#define CONTIG_GRID_STRIDE_C64 0
#endif

__aicore__ inline uint32_t AlignUp32(uint32_t x, uint32_t a) {
    return (x + a - 1u) / a * a;
}

__aicore__ inline void DecodeRowTiling(GM_ADDR tilingAddr, uint32_t &M, uint32_t &q, uint32_t &r, uint32_t &side) {
    const __gm__ uint32_t *tp = reinterpret_cast<const __gm__ uint32_t *>(tilingAddr);
    const uint32_t p0 = tp[0];
    if ((p0 >> 31u) != 0u) {
        M    = (p0 & 0x3fffu) + 1u;
        q    = (p0 >> 14u) & 0x3ffu;
        r    = (p0 >> 24u) & 0x3fu;
        side = (p0 >> 30u) & 1u;
    } else {
        M = p0;
        q = tp[1];
        const uint32_t p2 = tp[2];
        r = p2 & 0xffffu;
        side = p2 >> 16u;
    }
}

__aicore__ inline void RawLoadBaseBlk(uint64_t ubOff, GM_ADDR gm, uint32_t nBytes) {
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(ubOff),
                    reinterpret_cast<__gm__ void *>(gm),
                    0, 1, static_cast<uint16_t>((nBytes + 31u) >> 5u), 0, 0);
}

__aicore__ inline void RawLoadB16(uint64_t ubOff, GM_ADDR gm, uint64_t byteOff, uint32_t nBytes) {
    copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ void *>(ubOff),
                              reinterpret_cast<__gm__ void *>(reinterpret_cast<uint64_t>(gm) + byteOff),
                              0, 1, nBytes, 0, 0, 0, 0);
}

__aicore__ inline void RawStoreB16(GM_ADDR gm, uint64_t byteOff, uint64_t ubOff, uint32_t nBytes) {
    copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ void *>(reinterpret_cast<uint64_t>(gm) + byteOff),
                              reinterpret_cast<__ubuf__ void *>(ubOff),
                              0, 1, nBytes, 0, 0, 0, 0);
}

__aicore__ inline void RawLoadB32(uint64_t ubOff, GM_ADDR gm, uint64_t byteOff, uint32_t nBytes) {
    copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ void *>(ubOff),
                              reinterpret_cast<__gm__ void *>(reinterpret_cast<uint64_t>(gm) + byteOff),
                              0, 1, nBytes, 0, 0, 0, 0);
}

__aicore__ inline void RawStoreB32(GM_ADDR gm, uint64_t byteOff, uint64_t ubOff, uint32_t nBytes) {
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(reinterpret_cast<uint64_t>(gm) + byteOff),
                              reinterpret_cast<__ubuf__ void *>(ubOff),
                              0, 1, nBytes, 0, 0, 0, 0);
}

#if (ORIG_DTYPE_DIVIDEND == DT_FLOAT16) || (ORIG_DTYPE_DIVIDEND == DT_FLOAT)

#if ORIG_DTYPE_DIVIDEND == DT_FLOAT16
using RealT = half;
using BrcbT = uint16_t;
constexpr bool IS_F16 = true;
constexpr uint32_t ESZ = 2u;
constexpr uint32_t LANE_SHIFT = 7u;
constexpr uint32_t LANE_MASK = 127u;
constexpr uint32_t UNIT_SHIFT = 8u;
#else
using RealT = float;
using BrcbT = uint32_t;
constexpr bool IS_F16 = false;
constexpr uint32_t ESZ = 4u;
constexpr uint32_t LANE_SHIFT = 6u;
constexpr uint32_t LANE_MASK = 63u;
constexpr uint32_t UNIT_SHIFT = 7u;
#endif

__aicore__ inline void LoadReal(uint64_t ubOff, GM_ADDR gm, uint64_t elemOff, uint32_t cnt) {
    if constexpr (IS_F16) RawLoadB16(ubOff, gm, elemOff << 1u, cnt << 1u);
    else                  RawLoadB32(ubOff, gm, elemOff << 2u, cnt << 2u);
}

__aicore__ inline void StoreReal(GM_ADDR gm, uint64_t elemOff, uint64_t ubOff, uint32_t cnt) {
    if constexpr (IS_F16) RawStoreB16(gm, elemOff << 1u, ubOff, cnt << 1u);
    else                  RawStoreB32(gm, elemOff << 2u, ubOff, cnt << 2u);
}

// ============================================================================
// Generalized Small-Data Class Templates (TinyRealTraits + Kernel Templates)
// ============================================================================
template <typename T>
struct TinyRealTraits;

template <>
struct TinyRealTraits<half> {
    using ElemT = half;
    using BrcbT = uint16_t;
    static constexpr bool IS_F16 = true;
    static constexpr uint32_t ESZ = 2u;
    static constexpr uint32_t ESZ_SHIFT = 1u;
    static constexpr uint32_t LANE_SHIFT = 7u;
    static constexpr uint32_t LANE_MASK = 127u;
    static constexpr uint32_t LANES = 128u;
    static constexpr uint32_t BLK_ELEMS = 16u;

    static __aicore__ inline void StoreAligned(GM_ADDR dst, __ubuf__ half *src, uint16_t blks) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(dst), src, 0, 1, blks, 0, 0);
    }
    static __aicore__ inline void StoreUnaligned(GM_ADDR dst, __ubuf__ half *src, uint32_t bytes) {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ void *>(dst), src, 0, 1, bytes, 0, 0, 0, 0);
    }
    static __aicore__ inline void StoreAuto(GM_ADDR dst, __ubuf__ half *src, uint32_t bytes, uint16_t blks) {
        if ((bytes & 31u) == 0u) StoreAligned(dst, src, blks);
        else                     StoreUnaligned(dst, src, bytes);
    }
    template <bool IsWide>
    static __aicore__ inline void DupMask(uint64_t maskOff, uint32_t vmask) {
        if constexpr (IsWide) {
            vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(maskOff), vmask, 1, 1, 1, 8, 0);
        } else {
            vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(maskOff), static_cast<uint16_t>(vmask), 1, 1, 1, 8, 0);
        }
    }
    static __aicore__ inline void ReduceMask(__ubuf__ half *dst, __ubuf__ uint16_t *src, uint64_t maskOff, uint8_t reps) {
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(dst), src,
                  reinterpret_cast<__ubuf__ uint16_t *>(maskOff), reps, 1, 0, 8, 1);
    }
    static __aicore__ inline void BuildTailMask(uint32_t rCnt, uint64_t &mLo, uint64_t &mHi) {
        mLo = (rCnt >= 64u) ? ~0ull : ((1ull << rCnt) - 1ull);
        mHi = (rCnt > 64u) ? ((rCnt >= 128u) ? ~0ull : ((1ull << (rCnt - 64u)) - 1ull)) : 0ull;
    }
};

template <>
struct TinyRealTraits<float> {
    using ElemT = float;
    using BrcbT = uint32_t;
    static constexpr bool IS_F16 = false;
    static constexpr uint32_t ESZ = 4u;
    static constexpr uint32_t ESZ_SHIFT = 2u;
    static constexpr uint32_t LANE_SHIFT = 6u;
    static constexpr uint32_t LANE_MASK = 63u;
    static constexpr uint32_t LANES = 64u;
    static constexpr uint32_t BLK_ELEMS = 8u;

    static __aicore__ inline void StoreAligned(GM_ADDR dst, __ubuf__ float *src, uint16_t blks) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(dst), src, 0, 1, blks, 0, 0);
    }
    static __aicore__ inline void StoreUnaligned(GM_ADDR dst, __ubuf__ float *src, uint32_t bytes) {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(dst), src, 0, 1, bytes, 0, 0, 0, 0);
    }
    static __aicore__ inline void StoreAuto(GM_ADDR dst, __ubuf__ float *src, uint32_t bytes, uint16_t blks) {
        if ((bytes & 31u) == 0u) StoreAligned(dst, src, blks);
        else                     StoreUnaligned(dst, src, bytes);
    }
    template <bool IsWide>
    static __aicore__ inline void DupMask(uint64_t maskOff, uint32_t vmask) {
        if constexpr (IsWide) {
            vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(maskOff), static_cast<uint16_t>(vmask), 1, 1, 1, 8, 0);
        } else {
            vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(maskOff), vmask, 1, 1, 1, 8, 0);
        }
    }
    static __aicore__ inline void ReduceMask(__ubuf__ float *dst, __ubuf__ uint32_t *src, uint64_t maskOff, uint8_t reps) {
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(dst), src,
                  reinterpret_cast<__ubuf__ uint32_t *>(maskOff), reps, 1, 0, 8, 1);
    }
    static __aicore__ inline void BuildTailMask(uint32_t rCnt, uint64_t &mLo, uint64_t &mHi) {
        mLo = (rCnt >= 64u) ? ~0ull : ((1ull << rCnt) - 1ull);
        mHi = 0ull;
    }
};

// Class Template 1: Generalized scalar-broadcast tiny division
//   ScalarDivisor=false (KEY 0): [1,1] / [N,M] and [1,1] / [1,1] (Host-prepacked masked-vdiv)
//   ScalarDivisor=true  (reused by KEY 4 tiny): [N,M] / [1,1]
template <typename T, bool ScalarDivisor = false>
class TinyScalarDivKernel {
public:
    using Traits = TinyRealTraits<T>;
    using BrcbType = typename Traits::BrcbT;

    static constexpr uint64_t OFF_SC  = 0ull;
    static constexpr uint64_t OFF_BRC = 256ull;  // %512==256 (Q2, |Q2-Q0|=256 with OFF_VEC)
    static constexpr uint64_t OFF_VEC = 1024ull; // %512==0   (Q0)
    static constexpr uint64_t OFF_OUT = 2176ull; // %512==128 (Q1)

    __aicore__ inline void Init(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
        out_ = out;
        GM_ADDR scGm  = ScalarDivisor ? divisor  : dividend;
        GM_ADDR vecGm = ScalarDivisor ? dividend : divisor;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(OFF_SC), reinterpret_cast<__gm__ void *>(scGm), 0, 1, 1, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        const __gm__ uint64_t *tp64 = reinterpret_cast<const __gm__ uint64_t *>(tilingAddr);
        const uint64_t w0 = tp64[0];
        p0_ = static_cast<uint32_t>(w0);
        blks_ = static_cast<uint16_t>(p0_ & 0xffffu);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(OFF_VEC), reinterpret_cast<__gm__ void *>(vecGm), 0, 1, blks_, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        reps_     = static_cast<uint8_t>(((p0_ >> 16u) & 0xffu) + 1u);
        maskTail_ = ((p0_ >> 24u) & 1u) != 0u;
        p1_       = static_cast<uint32_t>(w0 >> 32u);
        mLo_      = ~0ull;
        mHi_      = 0ull;
        if (maskTail_) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(OFF_OUT + static_cast<uint64_t>(p1_)),
                            reinterpret_cast<__gm__ void *>(reinterpret_cast<uint64_t>(out_) + static_cast<uint64_t>(p1_)), 0, 1, 1, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            mLo_ = tp64[1];
            mHi_ = tp64[2];
        }
    }

    __aicore__ inline void Process() {
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vbrcb(reinterpret_cast<__ubuf__ BrcbType *>(OFF_BRC), reinterpret_cast<__ubuf__ BrcbType *>(OFF_SC), 1, 8, 1);
        pipe_barrier(PIPE_V);
        __ubuf__ T *pVec = reinterpret_cast<__ubuf__ T *>(OFF_VEC);
        __ubuf__ T *pBrc = reinterpret_cast<__ubuf__ T *>(OFF_BRC);
        __ubuf__ T *pOut = maskTail_ ? reinterpret_cast<__ubuf__ T *>(OFF_OUT) : pVec;
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        if (maskTail_) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            set_vector_mask(mHi_, mLo_);
        }
        if constexpr (ScalarDivisor) {
            vdiv(pOut, pVec, pBrc, reps_, 1, 1, 0, 8, 8, 0);
        } else {
            vdiv(pOut, pBrc, pVec, reps_, 1, 0, 1, 8, 0, 8);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        if (((p0_ >> 25u) & 1u) != 0u) {
            Traits::StoreAligned(out_, pOut, blks_);
        } else {
            Traits::StoreUnaligned(out_, pOut, p1_);
        }
    }

private:
    GM_ADDR out_;
    uint32_t p0_;
    uint32_t p1_;
    uint64_t mLo_;
    uint64_t mHi_;
    uint16_t blks_;
    uint8_t reps_;
    bool maskTail_;
};

// Class Template 2: Generalized column-broadcast tiny division [N,M] / [N,1]
//   IsWide=false (KEY 1): outN<=8, outM<=BLK_ELEMS (16 fp16 / 8 fp32), 1-rep fast path
//   IsWide=true  (KEY 2): outN<=8, BLK_ELEMS<outM<=2*BLK_ELEMS (32 fp16 / 16 fp32), 1~2 rep unified path
template <typename T, bool IsWide>
class TinyColDivKernel {
public:
    using Traits = TinyRealTraits<T>;
    using BrcbType = typename Traits::BrcbT;

    static constexpr uint64_t OFF_DIV  = 0ull;
    static constexpr uint64_t OFF_X    = 768ull;                     // %512==256 (Q2)
    static constexpr uint64_t OFF_Y    = 1536ull;                    // %512==0   (Q0, |X-Y|=256)
    static constexpr uint64_t OFF_MASK = 2176ull;                    // %512==128 (Q1, disjoint from Y[Q0] & BRC[Q2])
    static constexpr uint64_t OFF_BRC  = IsWide ? 2816ull : 256ull;  // %512==256 (Q2, disjoint from Y[Q0] & MASK[Q1])
    static constexpr uint64_t OFF_OUT  = IsWide ? 3968ull : 2944ull; // %512==384 (Q3, dst=Q3, src0=Q2, src1=Q0)

    __aicore__ inline void Init(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
        out_ = out;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(OFF_DIV), reinterpret_cast<__gm__ void *>(divisor), 0, 1, 1, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        const uint64_t pk64 = *reinterpret_cast<const __gm__ uint64_t *>(tilingAddr);
        const uint32_t pk = static_cast<uint32_t>(pk64);
        vmask_ = static_cast<uint32_t>(pk64 >> 32u);
        xBlks_ = static_cast<uint16_t>((pk >> 14u) & 0x1fu);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(OFF_X), reinterpret_cast<__gm__ void *>(dividend), 0, 1, xBlks_, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        const uint32_t outBytes = (pk >> 19u) & 0x3ffu;
        tailB_ = outBytes & 31u;
        reps_  = IsWide ? static_cast<uint8_t>((pk >> 29u) & 3u) : 1u;
        mLo_   = ~0ull;
        mHi_   = 0ull;
        if (tailB_ != 0u) {
            const uint64_t lastOff = static_cast<uint64_t>(xBlks_ - 1u) << 5u;
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(OFF_OUT + lastOff),
                            reinterpret_cast<__gm__ void *>(reinterpret_cast<uint64_t>(out_) + lastOff), 0, 1, 1, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            const uint32_t cnt  = outBytes >> Traits::ESZ_SHIFT;
            const uint32_t rCnt = (IsWide && reps_ == 2u) ? (cnt - Traits::LANES) : cnt;
            Traits::BuildTailMask(rCnt, mLo_, mHi_);
        }
    }

    __aicore__ inline void Process() {
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        __ubuf__ T *pX       = reinterpret_cast<__ubuf__ T *>(OFF_X);
        __ubuf__ T *pY       = reinterpret_cast<__ubuf__ T *>(OFF_Y);
        __ubuf__ T *pOut     = reinterpret_cast<__ubuf__ T *>(OFF_OUT);
        __ubuf__ BrcbType *pDiv = reinterpret_cast<__ubuf__ BrcbType *>(OFF_DIV);
        __ubuf__ BrcbType *pBrc = reinterpret_cast<__ubuf__ BrcbType *>(OFF_BRC);
        const bool fullBlk = (vmask_ == 0u);
        if (!fullBlk) {
            Traits::template DupMask<IsWide>(OFF_MASK, vmask_);
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if constexpr (IsWide) {
            vbrcb(pBrc,                    pDiv, 2, 16, 1);
            vbrcb(pBrc + Traits::BLK_ELEMS, pDiv, 2, 16, 1);
        } else {
            vbrcb(pBrc, pDiv, 1, 8, 1);
        }
        pipe_barrier(PIPE_V);
        if (fullBlk) {
            pY = reinterpret_cast<__ubuf__ T *>(pBrc);
        } else {
            Traits::ReduceMask(pY, pBrc, OFF_MASK, IsWide ? 2u : 1u);
            pipe_barrier(PIPE_V);
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        if constexpr (!IsWide) {
            if (tailB_ != 0u) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                set_vector_mask(mHi_, mLo_);
            }
            vdiv(pOut, pX, pY, 1, 1, 1, 1, 8, 8, 8);
        } else {
            if (tailB_ == 0u) {
                vdiv(pOut, pX, pY, reps_, 1, 1, 1, 8, 8, 8);
            } else if (reps_ == 2u) {
                vdiv(pOut, pX, pY, 1, 1, 1, 1, 8, 8, 8);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                set_vector_mask(mHi_, mLo_);
                vdiv(pOut + Traits::LANES, pX + Traits::LANES, pY + Traits::LANES, 1, 1, 1, 1, 8, 8, 8);
            } else {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                set_vector_mask(mHi_, mLo_);
                vdiv(pOut, pX, pY, 1, 1, 1, 1, 8, 8, 8);
            }
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        Traits::StoreAligned(out_, pOut, xBlks_);
    }

private:
    GM_ADDR out_;
    uint32_t vmask_;
    uint32_t tailB_;
    uint64_t mLo_;
    uint64_t mHi_;
    uint16_t xBlks_;
    uint8_t reps_;
};

// KEY 2/5: Row broadcast ([N,M]/[1,M] & [1,M]/[N,M])
__attribute__((noinline)) __aicore__ void RunBcastRowRealVdiv(GM_ADDR out, uint64_t rStart, uint32_t M, uint32_t nRows,
                                                              uint32_t side, uint32_t rowB, uint16_t rowBlks, uint8_t rowReps,
                                                              uint64_t offResRaw, uint64_t offResUse, uint64_t offData,
                                                              bool ev0Done = false) {
    RealT zeroV = static_cast<RealT>(0);
    vadds(reinterpret_cast<__ubuf__ RealT *>(offResUse),
          reinterpret_cast<__ubuf__ RealT *>(offResRaw), zeroV, rowReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    const uint32_t maxF = (nRows > 6u) ? 8u : 4u;
    for (uint32_t f = 1u; f < maxF; f <<= 1u) {
        vadds(reinterpret_cast<__ubuf__ RealT *>(offResUse + static_cast<uint64_t>(f) * rowB),
              reinterpret_cast<__ubuf__ RealT *>(offResUse), zeroV, static_cast<uint8_t>(f * rowReps), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    __gm__ RealT *og = reinterpret_cast<__gm__ RealT *>(out) + rStart * M;
    __ubuf__ RealT *pRes = reinterpret_cast<__ubuf__ RealT *>(offResUse);
    uint32_t pos = 0u, k = 0u;
    while (pos < nRows) {
        const uint32_t want = (k == 0u) ? 2u : ((k == 1u) ? 4u : 8u);
        const uint32_t c = ((nRows - pos) < want) ? (nRows - pos) : want;
        const event_t ev = static_cast<event_t>(k);
        __ubuf__ RealT *pBuf = reinterpret_cast<__ubuf__ RealT *>(offData + static_cast<uint64_t>(pos) * rowB);
        const uint8_t bReps = static_cast<uint8_t>(c * rowReps);
        if (!(ev0Done && k == 0u)) wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (side == SIDE_DIVISOR) vdiv(pBuf, pBuf, pRes, bReps, 1, 1, 1, 8, 8, 8);
        else                      vdiv(pBuf, pRes, pBuf, bReps, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(og + static_cast<uint64_t>(pos) * M, pBuf, 0, 1, static_cast<uint16_t>(c * rowBlks), 0, 0);
        pos += c;
        ++k;
    }
}

#if ORIG_DTYPE_DIVIDEND == DT_FLOAT16
#define CD_F16_NOINLINE __attribute__((noinline))
#else
#define CD_F16_NOINLINE inline
#endif

CD_F16_NOINLINE __aicore__ void RunBcastRowRealGeneral(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                                       uint32_t M, uint32_t nRows, uint64_t rStart, uint32_t side) {
    const uint32_t mPad = AlignUp32(M, 1u << LANE_SHIFT);
    const uint32_t rowB = mPad * ESZ;
    const uint8_t mReps = static_cast<uint8_t>(mPad >> LANE_SHIFT);
    GM_ADDR resGm    = (side == SIDE_DIVISOR) ? divisor : dividend;
    GM_ADDR streamGm = (side == SIDE_DIVISOR) ? dividend : divisor;
    const uint64_t offRes  = 0ull;
    const uint64_t offBuf0 = static_cast<uint64_t>(rowB) + 64ull;
    const uint64_t offBuf1 = offBuf0 + static_cast<uint64_t>(rowB) + 64ull;
    LoadReal(offRes, resGm, 0ull, M);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    LoadReal(offBuf0, streamGm, rStart * M, M);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    __ubuf__ RealT *pRes = reinterpret_cast<__ubuf__ RealT *>(offRes);
    const uint64_t offBuf[2] = {offBuf0, offBuf1};
    const event_t ev[2] = {EVENT_ID0, EVENT_ID1};
    #pragma clang loop unroll(disable)
    for (uint32_t rr = 0u; rr < nRows; ++rr) {
        const uint32_t s = rr & 1u, ns = s ^ 1u;
        if (rr + 1u < nRows) {
            if (rr >= 1u) wait_flag(PIPE_MTE3, PIPE_MTE2, ev[ns]);
            LoadReal(offBuf[ns], streamGm, (rStart + rr + 1u) * M, M);
            set_flag(PIPE_MTE2, PIPE_V, ev[ns]);
        }
        wait_flag(PIPE_MTE2, PIPE_V, ev[s]);
        __ubuf__ RealT *pCur = reinterpret_cast<__ubuf__ RealT *>(offBuf[s]);
        vdiv(pCur, (side == SIDE_DIVISOR) ? pCur : pRes, (side == SIDE_DIVISOR) ? pRes : pCur, mReps, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev[s]);
        wait_flag(PIPE_V, PIPE_MTE3, ev[s]);
        StoreReal(out, (rStart + rr) * M, offBuf[s], M);
        if (rr + 2u < nRows) set_flag(PIPE_MTE3, PIPE_MTE2, ev[s]);
    }
}

// Large row-broadcast pipelined streaming engine
template <event_t EV, bool DO_MUL>
__aicore__ inline void StepTR(uint64_t uIn, uint64_t uOut, __ubuf__ RealT *pRes,
                              __gm__ RealT *sgNext, __gm__ RealT *ogCur,
                              uint8_t tileReps, uint16_t blks, bool waitM3) {
    wait_flag(PIPE_MTE2, PIPE_V, EV);
    if (waitM3) wait_flag(PIPE_MTE3, PIPE_V, EV);
    if constexpr (DO_MUL) vmul(reinterpret_cast<__ubuf__ RealT *>(uOut), reinterpret_cast<__ubuf__ RealT *>(uIn), pRes, tileReps, 1, 1, 1, 8, 8, 8);
    else                  vdiv(reinterpret_cast<__ubuf__ RealT *>(uOut), pRes, reinterpret_cast<__ubuf__ RealT *>(uIn), tileReps, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EV);
    set_flag(PIPE_V, PIPE_MTE2, EV);
    wait_flag(PIPE_V, PIPE_MTE3, EV);
    copy_ubuf_to_gm(ogCur, reinterpret_cast<__ubuf__ void *>(uOut), 0, 1, blks, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EV);
    wait_flag(PIPE_V, PIPE_MTE2, EV);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(uIn), sgNext, 0, 1, blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV);
}

__aicore__ inline void RunPipeTR4Mul(uint64_t offInBase, uint64_t offOutBase, uint32_t tileS,
                                     __ubuf__ RealT *pRes, __gm__ RealT *sg, __gm__ RealT *og,
                                     uint32_t M, uint32_t rowB, uint32_t packR, uint32_t fullB,
                                     uint32_t tailR, uint32_t numB, uint8_t tileReps, uint16_t tileBlks, bool spec0) {
    constexpr uint32_t D = 6u;
    const uint32_t pe = packR * M;
    const uint64_t in0 = offInBase,  in1 = in0 + tileS,  in2 = in1 + tileS,  in3 = in2 + tileS,  in4 = in3 + tileS,  in5 = in4 + tileS;
    const uint64_t ou0 = offOutBase, ou1 = ou0 + tileS,  ou2 = ou1 + tileS,  ou3 = ou2 + tileS,  ou4 = ou3 + tileS,  ou5 = ou4 + tileS;
    const uint32_t steadyStop = (fullB > D) ? (fullB - D) : 0u;
    uint32_t it = 0u;
    if (steadyStop >= D) {
        __gm__ RealT *sgN = sg + static_cast<uint64_t>(D) * pe;
        __gm__ RealT *ogC = og;
        while (it + D <= steadyStop) {
            const bool waitM3 = (it >= D);
            if (spec0 && it == 0u) {
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                copy_ubuf_to_gm(ogC, reinterpret_cast<__ubuf__ void *>(ou0), 0, 1, tileBlks, 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(in0), sgN, 0, 1, tileBlks, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            } else {
                StepTR<EVENT_ID0, true>(in0, ou0, pRes, sgN, ogC, tileReps, tileBlks, waitM3);
            }
            StepTR<EVENT_ID1, true>(in1, ou1, pRes, sgN + pe,      ogC + pe,      tileReps, tileBlks, waitM3);
            StepTR<EVENT_ID2, true>(in2, ou2, pRes, sgN + 2u * pe, ogC + 2u * pe, tileReps, tileBlks, waitM3);
            StepTR<EVENT_ID3, true>(in3, ou3, pRes, sgN + 3u * pe, ogC + 3u * pe, tileReps, tileBlks, waitM3);
            StepTR<EVENT_ID4, true>(in4, ou4, pRes, sgN + 4u * pe, ogC + 4u * pe, tileReps, tileBlks, waitM3);
            StepTR<EVENT_ID5, true>(in5, ou5, pRes, sgN + 5u * pe, ogC + 5u * pe, tileReps, tileBlks, waitM3);
            it += D; sgN += D * pe; ogC += D * pe;
        }
    }
    for (; it < numB; ++it) {
        const uint32_t s = it % 6u;
        const uint32_t rc = (it < fullB) ? packR : tailR;
        const uint8_t bReps = static_cast<uint8_t>((rc * M) >> LANE_SHIFT);
        const uint16_t curBlks = static_cast<uint16_t>((rc * rowB) >> 5u);
        const bool needRel = (it + D < numB);
        const uint32_t nRc = (it + D < fullB) ? packR : tailR;
        const uint16_t nxtBlks = static_cast<uint16_t>((nRc * rowB) >> 5u);
        const uint64_t uIn  = offInBase  + static_cast<uint64_t>(s) * tileS;
        const uint64_t uOut = offOutBase + static_cast<uint64_t>(s) * tileS;
        const event_t ev = static_cast<event_t>(s);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (it >= D) wait_flag(PIPE_MTE3, PIPE_V, ev);
        vmul(reinterpret_cast<__ubuf__ RealT *>(uOut), reinterpret_cast<__ubuf__ RealT *>(uIn), pRes, bReps, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        if (needRel) {
            set_flag(PIPE_V, PIPE_MTE2, ev);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(uIn), sg + static_cast<uint64_t>(it + D) * pe, 0, 1, nxtBlks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(og + static_cast<uint64_t>(it) * pe, reinterpret_cast<__ubuf__ void *>(uOut), 0, 1, curBlks, 0, 0);
        if (needRel) set_flag(PIPE_MTE3, PIPE_V, ev);
    }
}

#if ORIG_DTYPE_DIVIDEND == DT_FLOAT
#ifndef F32_ROW_DIV_IP4_32KB
#define F32_ROW_DIV_IP4_32KB 0
#endif
#ifndef F32_OUTER_SLOTS
#define F32_OUTER_SLOTS 3u
#endif

template <bool DO_MUL = false>
__aicore__ inline void RunPipeSep5(uint64_t offInBase, uint64_t offOutBase, uint32_t tileS,
                                   __ubuf__ RealT *pRes, __gm__ RealT *sg, __gm__ RealT *og,
                                   uint32_t M, uint32_t rowB, uint32_t packR, uint32_t fullB,
                                   uint32_t tailR, uint32_t numB, uint8_t tileReps, uint16_t tileBlks,
                                   bool spec0 = false) {
    constexpr uint32_t D = 5u;
    const uint32_t pe = packR * M;
    const uint32_t steadyStop = (fullB > D) ? (fullB - D) : 0u;
    uint32_t it = 0u;
    if (steadyStop >= D) {
        const uint64_t in0 = offInBase, in1 = in0 + tileS, in2 = in1 + tileS, in3 = in2 + tileS, in4 = in3 + tileS;
        const uint64_t ou0 = offOutBase, ou1 = ou0 + tileS, ou2 = ou1 + tileS, ou3 = ou2 + tileS, ou4 = ou3 + tileS;
        __gm__ RealT *sgN = sg + static_cast<uint64_t>(D) * pe;
        __gm__ RealT *ogC = og;
        while (it + D <= steadyStop) {
            const bool waitM3 = (it >= D);
            if constexpr (DO_MUL) {
                if (spec0 && it == 0u) {
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    copy_ubuf_to_gm(ogC, reinterpret_cast<__ubuf__ void *>(ou0), 0, 1, tileBlks, 0, 0);
                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(in0), sgN, 0, 1, tileBlks, 0, 0);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                } else {
                    StepTR<EVENT_ID0, DO_MUL>(in0, ou0, pRes, sgN, ogC, tileReps, tileBlks, waitM3);
                }
            } else {
                StepTR<EVENT_ID0, DO_MUL>(in0, ou0, pRes, sgN, ogC, tileReps, tileBlks, waitM3);
            }
            StepTR<EVENT_ID1, DO_MUL>(in1, ou1, pRes, sgN + pe,      ogC + pe,      tileReps, tileBlks, waitM3);
            StepTR<EVENT_ID2, DO_MUL>(in2, ou2, pRes, sgN + 2u * pe, ogC + 2u * pe, tileReps, tileBlks, waitM3);
            StepTR<EVENT_ID3, DO_MUL>(in3, ou3, pRes, sgN + 3u * pe, ogC + 3u * pe, tileReps, tileBlks, waitM3);
            StepTR<EVENT_ID4, DO_MUL>(in4, ou4, pRes, sgN + 4u * pe, ogC + 4u * pe, tileReps, tileBlks, waitM3);
            it += D; sgN += D * pe; ogC += D * pe;
        }
    }
    uint32_t s = 0u;
    for (; it < numB; ++it) {
        const uint32_t rc = (it < fullB) ? packR : tailR;
        const uint8_t bReps = static_cast<uint8_t>((rc * M) >> LANE_SHIFT);
        const uint16_t curBlks = static_cast<uint16_t>((rc * rowB) >> 5u);
        const bool needRel = (it + D < numB);
        const uint32_t nRc = (it + D < fullB) ? packR : tailR;
        const uint16_t nxtBlks = static_cast<uint16_t>((nRc * rowB) >> 5u);
        const uint64_t uIn  = offInBase  + static_cast<uint64_t>(s) * tileS;
        const uint64_t uOut = offOutBase + static_cast<uint64_t>(s) * tileS;
        const event_t ev = static_cast<event_t>(s);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (it >= D) wait_flag(PIPE_MTE3, PIPE_V, ev);
        if constexpr (DO_MUL) vmul(reinterpret_cast<__ubuf__ RealT *>(uOut), reinterpret_cast<__ubuf__ RealT *>(uIn), pRes, bReps, 1, 1, 1, 8, 8, 8);
        else                  vdiv(reinterpret_cast<__ubuf__ RealT *>(uOut), pRes, reinterpret_cast<__ubuf__ RealT *>(uIn), bReps, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        if (needRel) set_flag(PIPE_V, PIPE_MTE2, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(og + static_cast<uint64_t>(it) * pe, reinterpret_cast<__ubuf__ void *>(uOut), 0, 1, curBlks, 0, 0);
        if (needRel) {
            set_flag(PIPE_MTE3, PIPE_V, ev);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(uIn), sg + static_cast<uint64_t>(it + D) * pe, 0, 1, nxtBlks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
        if (++s == 5u) s = 0u;
    }
}

template <bool DO_MUL = true>
__aicore__ inline void RunPipeSep3(uint64_t offInBase, uint64_t offOutBase, uint32_t tileS,
                                   __ubuf__ RealT *pRes, __gm__ RealT *sg, __gm__ RealT *og,
                                   uint32_t M, uint32_t rowB, uint32_t packR, uint32_t fullB,
                                   uint32_t tailR, uint32_t numB, uint8_t tileReps, uint16_t tileBlks,
                                   bool spec0 = false) {
    constexpr uint32_t D = 3u;
    const uint32_t pe = packR * M;
    const uint32_t steadyStop = (fullB > D) ? (fullB - D) : 0u;
    uint32_t it = 0u;
    if (steadyStop >= D) {
        const uint64_t in0 = offInBase, in1 = in0 + tileS, in2 = in1 + tileS;
        const uint64_t ou0 = offOutBase, ou1 = ou0 + tileS, ou2 = ou1 + tileS;
        __gm__ RealT *sgN = sg + static_cast<uint64_t>(D) * pe;
        __gm__ RealT *ogC = og;
        while (it + D <= steadyStop) {
            const bool waitM3 = (it >= D);
            if (spec0 && it == 0u) {
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                copy_ubuf_to_gm(ogC, reinterpret_cast<__ubuf__ void *>(ou0), 0, 1, tileBlks, 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(in0), sgN, 0, 1, tileBlks, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            } else {
                StepTR<EVENT_ID0, DO_MUL>(in0, ou0, pRes, sgN, ogC, tileReps, tileBlks, waitM3);
            }
            StepTR<EVENT_ID1, DO_MUL>(in1, ou1, pRes, sgN + pe,      ogC + pe,      tileReps, tileBlks, waitM3);
            StepTR<EVENT_ID2, DO_MUL>(in2, ou2, pRes, sgN + 2u * pe, ogC + 2u * pe, tileReps, tileBlks, waitM3);
            it += D; sgN += D * pe; ogC += D * pe;
        }
    }
    uint32_t s = 0u;
    #pragma clang loop unroll(disable)
    for (; it < numB; ++it) {
        const uint32_t rc = (it < fullB) ? packR : tailR;
        const uint8_t bReps = static_cast<uint8_t>((rc * M) >> LANE_SHIFT);
        const uint16_t curBlks = static_cast<uint16_t>((rc * rowB) >> 5u);
        const bool needRel = (it + D < numB);
        const uint32_t nRc = (it + D < fullB) ? packR : tailR;
        const uint16_t nxtBlks = static_cast<uint16_t>((nRc * rowB) >> 5u);
        const uint64_t uIn  = offInBase  + static_cast<uint64_t>(s) * tileS;
        const uint64_t uOut = offOutBase + static_cast<uint64_t>(s) * tileS;
        const event_t ev = static_cast<event_t>(s);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (it >= D) wait_flag(PIPE_MTE3, PIPE_V, ev);
        vmul(reinterpret_cast<__ubuf__ RealT *>(uOut), reinterpret_cast<__ubuf__ RealT *>(uIn), pRes, bReps, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        if (needRel) set_flag(PIPE_V, PIPE_MTE2, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(og + static_cast<uint64_t>(it) * pe, reinterpret_cast<__ubuf__ void *>(uOut), 0, 1, curBlks, 0, 0);
        if (needRel) {
            set_flag(PIPE_MTE3, PIPE_V, ev);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(uIn), sg + static_cast<uint64_t>(it + D) * pe, 0, 1, nxtBlks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
        if (++s == 3u) s = 0u;
    }
}

#if F32_ROW_DIV_IP4_32KB
template <event_t EV, event_t EV_NXT>
__aicore__ inline void StepIP4Div(uint64_t uBuf, uint64_t uBufNxt, __ubuf__ float *pRes,
                                  __gm__ float *sgNext, __gm__ float *ogCur,
                                  uint8_t tileReps, uint16_t blks, bool waitM3M2) {
    if (waitM3M2) wait_flag(PIPE_MTE3, PIPE_MTE2, EV_NXT);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(uBufNxt), sgNext, 0, 1, blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV_NXT);
    wait_flag(PIPE_MTE2, PIPE_V, EV);
    vdiv(reinterpret_cast<__ubuf__ float *>(uBuf), pRes, reinterpret_cast<__ubuf__ float *>(uBuf), tileReps, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EV);
    wait_flag(PIPE_V, PIPE_MTE3, EV);
    copy_ubuf_to_gm(ogCur, reinterpret_cast<__ubuf__ void *>(uBuf), 0, 1, blks, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EV);
}

__aicore__ inline bool RunF32DivIP4_32KB(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                         uint32_t M, uint32_t nRows, uint64_t rStart) {
    // Generalized D=4 in-place 32KB (<=160KB UB < 192KB!) for aligned FP32 [1,M]/[N,M] (M <= 4096)
    const uint32_t rowB = M << 2u;
    if (rowB > 16384u || (M & 63u) != 0u) return false;
    constexpr uint32_t D = 4u;
    uint32_t packR = 32768u / rowB;
    if (packR < 1u) return false;
    while (packR > 1u && (((packR * M) >> 6u) > 255u)) --packR;
    if (nRows < D * packR) return false;

    const uint32_t tileB    = packR * rowB;
    const uint32_t tileS    = AlignUp32(tileB, 512u);
    const uint32_t pe       = packR * M;
    const uint16_t rowBlks  = static_cast<uint16_t>(rowB >> 5u);
    const uint16_t tileBlks = static_cast<uint16_t>(tileB >> 5u);
    const uint8_t  tileReps = static_cast<uint8_t>((packR * M) >> 6u);
    const uint64_t offRes   = 256ull;                                 // %512 == 256 (Q2)
    const uint64_t offB0    = static_cast<uint64_t>(tileS) + 512ull;  // %512 == 0 (Q0, 512B-aligned DMA, |Q0-Q2|=256)
    const uint64_t offB1    = offB0 + tileS;
    const uint64_t offB2    = offB1 + tileS;
    const uint64_t offB3    = offB2 + tileS;
    if (offB3 + tileS > 196608ull) return false;
    const uint64_t offB[4]  = {offB0, offB1, offB2, offB3};

    __gm__ float *rg = reinterpret_cast<__gm__ float *>(dividend);
    __gm__ float *sg = reinterpret_cast<__gm__ float *>(divisor) + rStart * M;
    __gm__ float *og = reinterpret_cast<__gm__ float *>(out) + rStart * M;
    const uint32_t fullB = nRows / packR;
    const uint32_t tailR = nRows - fullB * packR;
    const uint32_t numB  = fullB + (tailR > 0u ? 1u : 0u);
    const uint16_t tailBlks = static_cast<uint16_t>((tailR * rowB) >> 5u);
    const uint8_t  tailReps = static_cast<uint8_t>((tailR * M) >> 6u);

    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offRes), rg, 0, 1, rowBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offB0), sg,          0, 1, tileBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offB1), sg + pe,     0, 1, tileBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offB2), sg + 2u * pe, 0, 1, tileBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    __ubuf__ float *pRes = reinterpret_cast<__ubuf__ float *>(offRes);
    float zeroF = 0.0f;
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    uint32_t filled = 1u;
    while (filled < packR) {
        const uint32_t c = ((packR - filled) < filled) ? (packR - filled) : filled;
        vadds(pRes + filled * M, pRes, zeroF, static_cast<uint8_t>((c * M) >> 6u), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        filled += c;
    }

    const uint32_t steadyStop = (fullB > D) ? (fullB - D) : 0u;
    uint32_t it = 0u;
    if (steadyStop >= D) {
        __gm__ float *sgN = sg + 3ull * pe;
        __gm__ float *ogC = og;
        while (it + D <= steadyStop) {
            const bool w0 = (it >= 1u);
            StepIP4Div<EVENT_ID0, EVENT_ID3>(offB0, offB3, pRes, sgN,           ogC,           tileReps, tileBlks, w0);
            StepIP4Div<EVENT_ID1, EVENT_ID0>(offB1, offB0, pRes, sgN + pe,      ogC + pe,      tileReps, tileBlks, true);
            StepIP4Div<EVENT_ID2, EVENT_ID1>(offB2, offB1, pRes, sgN + 2u * pe, ogC + 2u * pe, tileReps, tileBlks, true);
            StepIP4Div<EVENT_ID3, EVENT_ID2>(offB3, offB2, pRes, sgN + 3u * pe, ogC + 3u * pe, tileReps, tileBlks, true);
            it += D; sgN += D * pe; ogC += D * pe;
        }
    }
    for (; it < numB; ++it) {
        const uint32_t s = it & 3u, pm = (it + 3u) & 3u;
        const event_t ev = static_cast<event_t>(s);
        const event_t evP = static_cast<event_t>(pm);
        if (it + 3u < numB) {
            if (it >= 1u) wait_flag(PIPE_MTE3, PIPE_MTE2, evP);
            const uint16_t nBlks = (it + 3u < fullB) ? tileBlks : tailBlks;
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offB[pm]), sg + static_cast<uint64_t>(it + 3u) * pe, 0, 1, nBlks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, evP);
        }
        const uint8_t cReps = (it < fullB) ? tileReps : tailReps;
        const uint16_t cBlks = (it < fullB) ? tileBlks : tailBlks;
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        vdiv(reinterpret_cast<__ubuf__ float *>(offB[s]), pRes, reinterpret_cast<__ubuf__ float *>(offB[s]), cReps, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(og + static_cast<uint64_t>(it) * pe, reinterpret_cast<__ubuf__ void *>(offB[s]), 0, 1, cBlks, 0, 0);
        if (it + 4u < numB) set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
    return true;
}
#endif
#else
template <bool DO_MUL = false>
__aicore__ inline void RunPipeSep5(uint64_t offInBase, uint64_t offOutBase, uint32_t tileS,
                                   __ubuf__ RealT *pRes, __gm__ RealT *sg, __gm__ RealT *og,
                                   uint32_t M, uint32_t rowB, uint32_t packR, uint32_t fullB,
                                   uint32_t tailR, uint32_t numB, uint8_t tileReps, uint16_t tileBlks) {
    constexpr uint32_t D = 5u;
    const uint32_t pe = packR * M;
    const uint32_t steadyStop = (fullB > D) ? (fullB - D) : 0u;
    uint32_t it = 0u;
    if (steadyStop >= D) {
        const uint64_t in0 = offInBase, in1 = in0 + tileS, in2 = in1 + tileS, in3 = in2 + tileS, in4 = in3 + tileS;
        const uint64_t ou0 = offOutBase, ou1 = ou0 + tileS, ou2 = ou1 + tileS, ou3 = ou2 + tileS, ou4 = ou3 + tileS;
        __gm__ RealT *sgN = sg + static_cast<uint64_t>(D) * pe;
        __gm__ RealT *ogC = og;
        while (it + D <= steadyStop) {
            const bool waitM3 = (it >= D);
            StepTR<EVENT_ID0, DO_MUL>(in0, ou0, pRes, sgN,           ogC,           tileReps, tileBlks, waitM3);
            StepTR<EVENT_ID1, DO_MUL>(in1, ou1, pRes, sgN + pe,      ogC + pe,      tileReps, tileBlks, waitM3);
            StepTR<EVENT_ID2, DO_MUL>(in2, ou2, pRes, sgN + 2u * pe, ogC + 2u * pe, tileReps, tileBlks, waitM3);
            StepTR<EVENT_ID3, DO_MUL>(in3, ou3, pRes, sgN + 3u * pe, ogC + 3u * pe, tileReps, tileBlks, waitM3);
            StepTR<EVENT_ID4, DO_MUL>(in4, ou4, pRes, sgN + 4u * pe, ogC + 4u * pe, tileReps, tileBlks, waitM3);
            it += D; sgN += D * pe; ogC += D * pe;
        }
    }
    uint32_t s = 0u;
    for (; it < numB; ++it) {
        const uint32_t rc = (it < fullB) ? packR : tailR;
        const uint8_t bReps = static_cast<uint8_t>((rc * M) >> LANE_SHIFT);
        const uint16_t curBlks = static_cast<uint16_t>((rc * rowB) >> 5u);
        const bool needRel = (it + D < numB);
        const uint32_t nRc = (it + D < fullB) ? packR : tailR;
        const uint16_t nxtBlks = static_cast<uint16_t>((nRc * rowB) >> 5u);
        const uint64_t uIn  = offInBase  + static_cast<uint64_t>(s) * tileS;
        const uint64_t uOut = offOutBase + static_cast<uint64_t>(s) * tileS;
        const event_t ev = static_cast<event_t>(s);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (it >= D) wait_flag(PIPE_MTE3, PIPE_V, ev);
        if constexpr (DO_MUL) vmul(reinterpret_cast<__ubuf__ RealT *>(uOut), reinterpret_cast<__ubuf__ RealT *>(uIn), pRes, bReps, 1, 1, 1, 8, 8, 8);
        else                  vdiv(reinterpret_cast<__ubuf__ RealT *>(uOut), pRes, reinterpret_cast<__ubuf__ RealT *>(uIn), bReps, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        if (needRel) set_flag(PIPE_V, PIPE_MTE2, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(og + static_cast<uint64_t>(it) * pe, reinterpret_cast<__ubuf__ void *>(uOut), 0, 1, curBlks, 0, 0);
        if (needRel) {
            set_flag(PIPE_MTE3, PIPE_V, ev);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(uIn), sg + static_cast<uint64_t>(it + D) * pe, 0, 1, nxtBlks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
        if (++s == 5u) s = 0u;
    }
}
#endif

template <event_t EV, event_t EV_NXT>
__aicore__ inline void StepIP5DivReal(uint64_t uBuf, uint64_t uBufNxt, __ubuf__ RealT *pRes,
                                      __gm__ RealT *sgNext, __gm__ RealT *ogCur,
                                      uint32_t halfE, uint8_t halfReps, uint16_t blks, bool waitM3M2) {
    if (waitM3M2) wait_flag(PIPE_MTE3, PIPE_MTE2, EV_NXT);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(uBufNxt), sgNext, 0, 1, blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EV_NXT);
    wait_flag(PIPE_MTE2, PIPE_V, EV);
    __ubuf__ RealT *pB = reinterpret_cast<__ubuf__ RealT *>(uBuf);
    vdiv(pB,         pRes, pB,         halfReps, 1, 1, 1, 8, 8, 8);
    vdiv(pB + halfE, pRes, pB + halfE, halfReps, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EV);
    wait_flag(PIPE_V, PIPE_MTE3, EV);
    copy_ubuf_to_gm(ogCur, reinterpret_cast<__ubuf__ void *>(uBuf), 0, 1, blks, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EV);
}

__aicore__ inline bool RunRealDivIP5_32KB(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                          uint32_t M, uint32_t nRows, uint64_t rStart) {
    const uint32_t rowB = M * ESZ;
    if (rowB > 16384u || (M & LANE_MASK) != 0u) return false;
    constexpr uint32_t D = 5u;
    uint32_t halfR = 16384u / rowB;
    if (halfR < 1u) return false;
    while (halfR > 1u && (((halfR * M) >> LANE_SHIFT) > 255u)) --halfR;
    const uint32_t packR = halfR << 1u;
    if (nRows < D * packR) return false;

    const uint32_t halfB    = halfR * rowB;
    const uint32_t tileB    = packR * rowB; // <= 32768
    const uint32_t resS     = AlignUp32(halfB, 512u);
    const uint32_t tileS    = AlignUp32(tileB, 512u);
    const uint32_t halfE    = halfR * M;
    const uint32_t pe       = packR * M;
    const uint16_t rowBlks  = static_cast<uint16_t>(rowB >> 5u);
    const uint16_t tileBlks = static_cast<uint16_t>(tileB >> 5u);
    const uint8_t  halfReps = static_cast<uint8_t>(halfE >> LANE_SHIFT);
    const uint64_t offRes   = 256ull;                               // Q2 (%512==256)
    const uint64_t offB0    = static_cast<uint64_t>(resS) + 512ull; // Q0 (%512==0, 512B-aligned DMA, |Q0-Q2|=256)
    if (offB0 + 5ull * tileS > 196608ull) return false;
    const uint64_t offB[5]  = {offB0, offB0 + tileS, offB0 + 2ull*tileS, offB0 + 3ull*tileS, offB0 + 4ull*tileS};

    __gm__ RealT *rg = reinterpret_cast<__gm__ RealT *>(dividend);
    __gm__ RealT *sg = reinterpret_cast<__gm__ RealT *>(divisor) + rStart * M;
    __gm__ RealT *og = reinterpret_cast<__gm__ RealT *>(out) + rStart * M;
    const uint32_t fullB = nRows / packR;
    const uint32_t tailR = nRows - fullB * packR;
    const uint32_t numB  = fullB + (tailR > 0u ? 1u : 0u);
    const uint16_t tailBlks = static_cast<uint16_t>((tailR * rowB) >> 5u);

    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offRes), rg, 0, 1, rowBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    for (uint32_t k = 0u; k < 4u; ++k) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offB[k]), sg + static_cast<uint64_t>(k) * pe, 0, 1, tileBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(k));
    }
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    __ubuf__ RealT *pRes = reinterpret_cast<__ubuf__ RealT *>(offRes);
    RealT zeroV = static_cast<RealT>(0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    uint32_t filled = 1u;
    while (filled < halfR) {
        const uint32_t c = ((halfR - filled) < filled) ? (halfR - filled) : filled;
        vadds(pRes + filled * M, pRes, zeroV, static_cast<uint8_t>((c * M) >> LANE_SHIFT), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        filled += c;
    }

    const uint32_t steadyStop = (fullB > D) ? (fullB - D) : 0u;
    uint32_t it = 0u;
    if (steadyStop >= D) {
        __gm__ RealT *sgN = sg + 4ull * pe;
        __gm__ RealT *ogC = og;
        while (it + D <= steadyStop) {
            StepIP5DivReal<EVENT_ID0, EVENT_ID4>(offB[0], offB[4], pRes, sgN,           ogC,           halfE, halfReps, tileBlks, (it >= 1u));
            StepIP5DivReal<EVENT_ID1, EVENT_ID0>(offB[1], offB[0], pRes, sgN + pe,      ogC + pe,      halfE, halfReps, tileBlks, true);
            StepIP5DivReal<EVENT_ID2, EVENT_ID1>(offB[2], offB[1], pRes, sgN + 2u * pe, ogC + 2u * pe, halfE, halfReps, tileBlks, true);
            StepIP5DivReal<EVENT_ID3, EVENT_ID2>(offB[3], offB[2], pRes, sgN + 3u * pe, ogC + 3u * pe, halfE, halfReps, tileBlks, true);
            StepIP5DivReal<EVENT_ID4, EVENT_ID3>(offB[4], offB[3], pRes, sgN + 4u * pe, ogC + 4u * pe, halfE, halfReps, tileBlks, true);
            it += D; sgN += D * pe; ogC += D * pe;
        }
    }
    uint32_t s = it % 5u, pm = (it + 4u) % 5u;
    for (; it < numB; ++it) {
        const event_t ev = static_cast<event_t>(s);
        const event_t evP = static_cast<event_t>(pm);
        if (it + 4u < numB) {
            if (it >= 1u) wait_flag(PIPE_MTE3, PIPE_MTE2, evP);
            const uint16_t nBlks = (it + 4u < fullB) ? tileBlks : tailBlks;
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offB[pm]), sg + static_cast<uint64_t>(it + 4u) * pe, 0, 1, nBlks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, evP);
        }
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        __ubuf__ RealT *pB = reinterpret_cast<__ubuf__ RealT *>(offB[s]);
        if (it < fullB) {
            vdiv(pB,         pRes, pB,         halfReps, 1, 1, 1, 8, 8, 8);
            vdiv(pB + halfE, pRes, pB + halfE, halfReps, 1, 1, 1, 8, 8, 8);
        } else {
            uint32_t rem = tailR;
            __ubuf__ RealT *pC = pB;
            if (rem >= halfR) {
                vdiv(pC, pRes, pC, halfReps, 1, 1, 1, 8, 8, 8);
                pC += halfE; rem -= halfR;
            }
            if (rem > 0u) {
                vdiv(pC, pRes, pC, static_cast<uint8_t>((rem * M) >> LANE_SHIFT), 1, 1, 1, 8, 8, 8);
            }
        }
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(og + static_cast<uint64_t>(it) * pe, reinterpret_cast<__ubuf__ void *>(offB[s]), 0, 1, (it < fullB) ? tileBlks : tailBlks, 0, 0);
        if (it + 5u < numB) set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        if (++s == 5u) s = 0u;
        if (++pm == 5u) pm = 0u;
    }
    return true;
}

__aicore__ inline bool RunBcastRowBigFast(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                          uint32_t M, uint32_t nRows, uint64_t rStart, uint32_t side) {
    const bool isDivisor = (side == SIDE_DIVISOR);
    if (!isDivisor) {
        return RunRealDivIP5_32KB(dividend, divisor, out, M, nRows, rStart);
    }
    constexpr uint32_t D        = IS_F16 ? 6u : 3u;
    constexpr uint32_t staggerB = 0u;
    constexpr uint32_t maxTileB = IS_F16 ? 8192u : 24576u;
    const uint32_t rowB = M * ESZ;
    if (rowB > maxTileB) return false;
    uint32_t packR = maxTileB / rowB;
    const uint32_t maxPackR = isDivisor ? 16u : 128u;
    if (packR > maxPackR) packR = maxPackR;
    if (packR > nRows) packR = nRows;
    if (packR < 1u) packR = 1u;
    const uint32_t resFixed = IS_F16 ? rowB : 0u;
    const uint32_t bufMult  = 1u + 2u * D;
    constexpr uint32_t padB = 2048u;
    while (packR > 1u && (resFixed + bufMult * packR * rowB + padB > 191u * 1024u)) --packR;
    while (packR > 1u && (((packR * M) >> LANE_SHIFT) > 255u)) --packR;
    if (resFixed + bufMult * packR * rowB + padB > 192u * 1024u) return false;

    const uint32_t tileB = packR * rowB;
    const uint32_t tileS = tileB + staggerB;
    const uint32_t resR = packR;
    const uint64_t offResRaw  = (IS_F16 && isDivisor) ? 0ull : 384ull;
    const uint64_t offResUse  = (IS_F16 && isDivisor) ? (static_cast<uint64_t>(AlignUp32(rowB, 512u)) + 384ull) : 384ull;
    const uint64_t offInBase  = static_cast<uint64_t>(AlignUp32(static_cast<uint32_t>(offResUse + tileB), 512u)) + 128ull;
    const uint64_t offOutBase = static_cast<uint64_t>(AlignUp32(static_cast<uint32_t>(offInBase + static_cast<uint64_t>(D) * tileS), 512u));

    const uint16_t rowBlks  = static_cast<uint16_t>(rowB >> 5u);
    const uint16_t tileBlks = static_cast<uint16_t>(tileB >> 5u);
    const uint8_t  mReps    = static_cast<uint8_t>(M >> LANE_SHIFT);
    const uint8_t  tileReps = static_cast<uint8_t>((packR * M) >> LANE_SHIFT);
    const uint32_t pe       = packR * M;

    GM_ADDR resGm    = isDivisor ? divisor : dividend;
    GM_ADDR streamGm = isDivisor ? dividend : divisor;
    __gm__ RealT *rg = reinterpret_cast<__gm__ RealT *>(resGm);
    __gm__ RealT *sg = reinterpret_cast<__gm__ RealT *>(streamGm) + rStart * M;
    __gm__ RealT *og = reinterpret_cast<__gm__ RealT *>(out) + rStart * M;

    const bool doRamp = false;
    const uint32_t mainRows = doRamp ? (nRows - 2u) : nRows;
    if (doRamp) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offResRaw), rg, 0, 1, rowBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offInBase + 6ull * tileS), sg, 0, 1, rowBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        sg += M; og += M;
    }
    const uint32_t fullB = mainRows / packR;
    const uint32_t tailR = mainRows - fullB * packR;
    const uint32_t numB  = fullB + (tailR > 0u ? 1u : 0u);
    const uint16_t tailBlks = static_cast<uint16_t>((tailR * rowB) >> 5u);
    const uint32_t pre = (numB < D) ? numB : D;

    if (!doRamp) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offResRaw), rg, 0, 1, rowBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        for (uint32_t k = 0u; k < pre; ++k) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offInBase + static_cast<uint64_t>(k) * tileS),
                            sg + static_cast<uint64_t>(k) * pe, 0, 1, (k < fullB) ? tileBlks : tailBlks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(k));
        }
    } else {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offInBase), sg, 0, 1, tileBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offInBase + tileS), sg + pe, 0, 1, tileBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offInBase + 2ull * tileS), sg + 2ull * pe, 0, 1, tileBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offInBase + 3ull * tileS), sg + 3ull * pe, 0, 1, tileBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offInBase + 4ull * tileS), sg + 4ull * pe, 0, 1, tileBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offInBase + 5ull * tileS), sg + 5ull * pe, 0, 1, tileBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    }

    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    __ubuf__ RealT *pRaw = reinterpret_cast<__ubuf__ RealT *>(offResRaw);
    __ubuf__ RealT *pRes = reinterpret_cast<__ubuf__ RealT *>(offResUse);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

    if (isDivisor) {
        uint32_t filled = 1u;
        bool spec0Flag = false;
        RealT zeroV = static_cast<RealT>(0);
        if constexpr (!IS_F16) {
#if ORIG_DTYPE_DIVIDEND == DT_FLOAT
            const uint64_t offOneF  = offOutBase + 1ull * tileS;
            const uint64_t offScrMM = offOutBase + 2ull * tileS;
            float oneF = 1.0f;
            __ubuf__ float *pOne = reinterpret_cast<__ubuf__ float *>(offOneF);
            __ubuf__ float *pMin = reinterpret_cast<__ubuf__ float *>(offScrMM);
            vector_dup(pOne, oneF, 1, 1, 1, 8, 0);
            vabs(pMin, pRaw, mReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vdiv(pRes, pOne, pRaw, mReps, 1, 1, 1, 8, 0, 8);
            if (M > 64u) {
                uint32_t active = M;
                {
                    const uint32_t h = (active >> 1u) & ~63u;
                    vmin(pMin, pMin, pMin + (active - h), static_cast<uint8_t>(h >> 6u), 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    active -= h;
                }
                while (active > 64u) {
                    const uint32_t h = (active >> 1u) & ~63u;
                    vmin(pMin, pMin, pMin + (active - h), static_cast<uint8_t>(h >> 6u), 1, 1, 1, 8, 8, 8);
                    if (filled < packR) {
                        const uint32_t c = ((packR - filled) < filled) ? (packR - filled) : filled;
                        vadds(pRes + filled * M, pRes, zeroV, static_cast<uint8_t>((c * M) >> 6u), 1, 1, 8, 8);
                        filled += c;
                    }
                    pipe_barrier(PIPE_V);
                    active -= h;
                }
            } else {
                pipe_barrier(PIPE_V);
            }
            vcmin(pMin, pMin, 1, 1, 1, 8, ONLY_VALUE);
            set_flag(PIPE_V, PIPE_S, EVENT_ID6);
            bool needBar = false;
            if (filled < packR) {
                const uint32_t c = ((packR - filled) < filled) ? (packR - filled) : filled;
                vadds(pRes + filled * M, pRes, zeroV, static_cast<uint8_t>((c * M) >> 6u), 1, 1, 8, 8);
                filled += c;
                needBar = true;
            }
            const bool didSpec0 = (packR >= 2u && fullB >= 6u && filled == packR);
            if (didSpec0) {
                if (needBar) { pipe_barrier(PIPE_V); needBar = false; }
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                vmul(reinterpret_cast<__ubuf__ float *>(offOutBase), reinterpret_cast<__ubuf__ float *>(offInBase), pRes, tileReps, 1, 1, 1, 8, 8, 8);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            }
            wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
            if (*reinterpret_cast<__ubuf__ uint32_t *>(offScrMM) < 0x0da24260u) {
                if (didSpec0) { wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); }
                for (uint32_t k = didSpec0 ? 1u : 0u; k < pre; ++k) wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(k));
                pipe_barrier(PIPE_ALL);
                return false;
            }
            if (needBar) pipe_barrier(PIPE_V);
            spec0Flag = didSpec0;
#endif
        } else {
            const uint64_t offScrMM = (packR >= 2u && fullB >= 12u) ? (offOutBase + 5ull * tileS) : offOutBase;
            __ubuf__ half *pMin = reinterpret_cast<__ubuf__ half *>(offScrMM);
            half oneH = static_cast<half>(1.0f);
            vector_dup(pRes, oneH, mReps, 1, 1, 8, 0);
            vabs(pMin, pRaw, mReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vdiv(pRes, pRes, pRaw, mReps, 1, 1, 1, 8, 8, 8);
            if (M > 128u) {
                uint32_t active = M;
                {
                    const uint32_t h = (active >> 1u) & ~127u;
                    const uint8_t rr = static_cast<uint8_t>(h >> 7u);
                    vmin(pMin, pMin, pMin + (active - h), rr, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    active -= h;
                }
                while (active > 128u) {
                    const uint32_t h = (active >> 1u) & ~127u;
                    const uint8_t rr = static_cast<uint8_t>(h >> 7u);
                    vmin(pMin, pMin, pMin + (active - h), rr, 1, 1, 1, 8, 8, 8);
                    if (filled < packR) {
                        const uint32_t c = ((packR - filled) < filled) ? (packR - filled) : filled;
                        vadds(pRes + filled * M, pRes, zeroV, static_cast<uint8_t>((c * M) >> 7u), 1, 1, 8, 8);
                        filled += c;
                    }
                    pipe_barrier(PIPE_V);
                    active -= h;
                }
            } else {
                pipe_barrier(PIPE_V);
            }
            vcmin(pMin, pMin, 1, 1, 1, 8, ONLY_VALUE);
            set_flag(PIPE_V, PIPE_S, EVENT_ID6);
            bool needBar = false;
            if (filled < packR) {
                const uint32_t c = ((packR - filled) < filled) ? (packR - filled) : filled;
                vadds(pRes + filled * M, pRes, zeroV, static_cast<uint8_t>((c * M) >> 7u), 1, 1, 8, 8);
                filled += c;
                needBar = true;
            }
            const bool didSpec0 = (packR >= 2u && fullB >= 12u && filled == packR);
            if (didSpec0) {
                if (needBar) { pipe_barrier(PIPE_V); needBar = false; }
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                vmul(reinterpret_cast<__ubuf__ half *>(offOutBase), reinterpret_cast<__ubuf__ half *>(offInBase), pRes, tileReps, 1, 1, 1, 8, 8, 8);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            }
            wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
            const bool useMul = (*reinterpret_cast<__ubuf__ uint16_t *>(offScrMM) >= 0x1419u);
            if (!useMul) {
                if (didSpec0) { wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); }
                for (uint32_t k = didSpec0 ? 1u : 0u; k < pre; ++k) wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(k));
                pipe_barrier(PIPE_ALL);
                return false;
            }
            if (needBar) pipe_barrier(PIPE_V);
            spec0Flag = didSpec0;
        }
        while (filled < packR) {
            const uint32_t c = ((packR - filled) < filled) ? (packR - filled) : filled;
            const uint8_t cReps = static_cast<uint8_t>((c * M) >> LANE_SHIFT);
            vadds(pRes + filled * M, pRes, zeroV, cReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            filled += c;
        }
        if constexpr (IS_F16) {
            RunPipeTR4Mul(offInBase, offOutBase, tileS, pRes, sg, og, M, rowB, packR, fullB, tailR, numB, tileReps, tileBlks, spec0Flag);
        } else {
#if ORIG_DTYPE_DIVIDEND == DT_FLOAT
            RunPipeSep3<true>(offInBase, offOutBase, tileS, pRes, sg, og, M, rowB, packR, fullB, tailR, numB, tileReps, tileBlks, spec0Flag);
#else
            RunPipeSep5<true>(offInBase, offOutBase, tileS, pRes, sg, og, M, rowB, packR, fullB, tailR, numB, tileReps, tileBlks);
#endif
        }
    } else {
        if (doRamp) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            vdiv(reinterpret_cast<__ubuf__ RealT *>(offInBase + 6ull * tileS), pRes,
                 reinterpret_cast<__ubuf__ RealT *>(offInBase + 6ull * tileS), mReps, 1, 1, 1, 8, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
            copy_ubuf_to_gm(og - M, reinterpret_cast<__ubuf__ void *>(offInBase + 6ull * tileS), 0, 1, rowBlks, 0, 0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offInBase + 6ull * tileS),
                            sg + 6ull * pe, 0, 1, (6u < fullB) ? tileBlks : tailBlks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        }
        if (resR > 1u) {
            RealT zeroV = static_cast<RealT>(0);
            uint32_t filled = 1u;
            while (filled < resR) {
                const uint32_t c = ((resR - filled) < filled) ? (resR - filled) : filled;
                vadds(pRes + filled * M, pRes, zeroV, static_cast<uint8_t>((c * M) >> LANE_SHIFT), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                filled += c;
            }
        }
        RunPipeSep5<false>(offInBase, offOutBase, tileS, pRes, sg, og, M, rowB, packR, fullB, tailR, numB, tileReps, tileBlks);
    }
    return true;
}

__aicore__ inline void RunBcastRowPreloadReal(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
    uint32_t M, q, r, side;
    DecodeRowTiling(tilingAddr, M, q, r, side);
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t nRows = q + (bid < r ? 1u : 0u);
    if (nRows == 0u) return;
    const uint64_t rStart = static_cast<uint64_t>(bid) * q + (bid < r ? bid : r);

    const uint32_t rowB = M * ESZ;
    const bool mVecAligned = ((M & LANE_MASK) == 0u);

    if (mVecAligned && (rowB <= 2048u) && (nRows >= 4u) && (nRows <= 30u) && (nRows * rowB + 12u * rowB <= 188u * 1024u)) {
        GM_ADDR resGm    = (side == SIDE_DIVISOR) ? divisor : dividend;
        GM_ADDR streamGm = (side == SIDE_DIVISOR) ? dividend : divisor;
        __gm__ RealT *rg = reinterpret_cast<__gm__ RealT *>(resGm);
        __gm__ RealT *sg = reinterpret_cast<__gm__ RealT *>(streamGm) + rStart * M;
        __gm__ RealT *og = reinterpret_cast<__gm__ RealT *>(out) + rStart * M;

        const uint16_t rowBlks = static_cast<uint16_t>(rowB >> 5u);
        const uint8_t  rowReps = static_cast<uint8_t>(M >> LANE_SHIFT);

        // Unified 256B dual-read paired quadrants: dst=Q3(384), src0=Q2(256), src1=Q0(0) (|src0-src1|=256)
        const uint64_t offResRaw = 0ull;                                                        // %512==0 (Q0)
        const uint64_t offScr    = static_cast<uint64_t>(AlignUp32(rowB, 512u)) + 256ull;       // %512==256 (Q2)
        const uint64_t offResUse = static_cast<uint64_t>(AlignUp32(4u * rowB, 512u)) + 384ull;  // %512==384 (Q3)
        const uint64_t offData   = static_cast<uint64_t>(AlignUp32(12u * rowB + 512u, 512u)) + 128ull; // %512==128 (Q1)

        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offResRaw), rg, 0, 1, rowBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
#define ROW_PRELOAD_LD(POS, WANT, EV) do { \
            if ((POS) < nRows) { \
                const uint32_t c_ = ((nRows - (POS)) < (WANT)) ? (nRows - (POS)) : (WANT); \
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offData + static_cast<uint64_t>(POS) * rowB), \
                                sg + static_cast<uint64_t>(POS) * M, \
                                0, 1, static_cast<uint16_t>(c_ * rowBlks), 0, 0); \
                set_flag(PIPE_MTE2, PIPE_V, (EV)); \
            } \
        } while (0)
        ROW_PRELOAD_LD( 0u, 2u, EVENT_ID0);
        ROW_PRELOAD_LD( 2u, 4u, EVENT_ID1);
        ROW_PRELOAD_LD( 6u, 8u, EVENT_ID2);
        ROW_PRELOAD_LD(14u, 8u, EVENT_ID3);
        ROW_PRELOAD_LD(22u, 8u, EVENT_ID4);
#undef ROW_PRELOAD_LD

        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

        if (side != SIDE_DIVISOR) {
            RunBcastRowRealVdiv(out, rStart, M, nRows, side, rowB, rowBlks, rowReps, offResRaw, offResUse, offData);
            return;
        }

        __ubuf__ RealT *pRaw = reinterpret_cast<__ubuf__ RealT *>(offResRaw);
        __ubuf__ RealT *pRes = reinterpret_cast<__ubuf__ RealT *>(offResUse);
        __ubuf__ RealT *pMin = reinterpret_cast<__ubuf__ RealT *>(offScr);
        RealT oneV  = static_cast<RealT>(1.0f);
        RealT zeroV = static_cast<RealT>(0.0f);

        vector_dup(pRes, oneV, rowReps, 1, 1, 8, 0);
        vabs(pMin, pRaw, rowReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(pRes, pRes, pRaw, rowReps, 1, 1, 1, 8, 8, 8);
        bool tiled4 = false;
        bool tiled2 = false;
        constexpr uint32_t VEC_LANES = 1u << LANE_SHIFT;
        if (M == VEC_LANES) {
            pipe_barrier(PIPE_V);
        } else {
            uint32_t active = M;
            {
                const uint32_t h = (active >> 1u) & ~LANE_MASK;
                const uint8_t rr = static_cast<uint8_t>(h >> LANE_SHIFT);
                vmin(pMin, pMin, pMin + (active - h), rr, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                active -= h;
            }
            while (active > VEC_LANES) {
                const uint32_t h = (active >> 1u) & ~LANE_MASK;
                const uint8_t rr = static_cast<uint8_t>(h >> LANE_SHIFT);
                vmin(pMin, pMin, pMin + (active - h), rr, 1, 1, 1, 8, 8, 8);
                if (!tiled2) {
                    vadds(pRes + M, pRes, zeroV, rowReps, 1, 1, 8, 8);
                    tiled2 = true;
                }
#if ORIG_DTYPE_DIVIDEND == DT_FLOAT
                else if (!tiled4) {
                    vadds(pRes + 2u * M, pRes, zeroV, static_cast<uint8_t>(rowReps << 1u), 1, 1, 8, 8);
                    tiled4 = true;
                }
#endif
                pipe_barrier(PIPE_V);
                active -= h;
            }
        }
        vcmin(pMin, pMin, 1, 1, 1, 8, ONLY_VALUE);
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
#if ORIG_DTYPE_DIVIDEND == DT_FLOAT
        const bool alreadyT4 = tiled4;
        if (!tiled4) {
            if (tiled2) {
                vadds(pRes + 2u * M, pRes, zeroV, static_cast<uint8_t>(rowReps << 1u), 1, 1, 8, 8);
                tiled4 = true;
            } else {
                vadds(pRes + M, pRes, zeroV, rowReps, 1, 1, 8, 8);
            }
        }
        __ubuf__ RealT *pOut0 = reinterpret_cast<__ubuf__ RealT *>(static_cast<uint64_t>(AlignUp32(static_cast<uint32_t>(offData + 30ull * rowB), 512u))); // %512==384 (dst=384, src0=256, src1=0!)
        if (tiled4) {
            if (!alreadyT4) pipe_barrier(PIPE_V);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            vmul(pOut0, reinterpret_cast<__ubuf__ RealT *>(offData), pRes, static_cast<uint8_t>(2u * rowReps), 1, 1, 1, 8, 8, 8);
            if (nRows > 6u) vadds(pRes + 4u * M, pRes, zeroV, static_cast<uint8_t>(rowReps << 2u), 1, 1, 8, 8);
        }
#else
        if (tiled2) {
            vadds(pRes + 2u * M, pRes, zeroV, static_cast<uint8_t>(rowReps << 1u), 1, 1, 8, 8);
            tiled4 = true;
        } else {
            vadds(pRes + M, pRes, zeroV, rowReps, 1, 1, 8, 8);
        }
        __ubuf__ RealT *pOut0 = reinterpret_cast<__ubuf__ RealT *>(static_cast<uint64_t>(AlignUp32(static_cast<uint32_t>(offData + 30ull * rowB), 512u))); // %512==384 (dst=Q3, src0=Q2, src1=Q0)
        if (tiled4) {
            pipe_barrier(PIPE_V);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            vmul(pOut0, reinterpret_cast<__ubuf__ RealT *>(offData), pRes, static_cast<uint8_t>(2u * rowReps), 1, 1, 1, 8, 8, 8);
            if (nRows > 6u) vadds(pRes + 4u * M, pRes, zeroV, static_cast<uint8_t>(rowReps << 2u), 1, 1, 8, 8);
        }
#endif
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        bool useMul = false;
        if constexpr (IS_F16) {
            useMul = (*reinterpret_cast<__ubuf__ uint16_t *>(offScr) >= 0x1419u);
        } else {
            useMul = (*reinterpret_cast<__ubuf__ uint32_t *>(offScr) >= 0x0da24260u);
        }
        if (!useMul) {
            if (tiled4) pipe_barrier(PIPE_V);
            RunBcastRowRealVdiv(out, rStart, M, nRows, side, rowB, rowBlks, rowReps, offResRaw, offResUse, offData, tiled4);
            return;
        }
        if (!tiled4) {
            vadds(pRes + 2u * M, pRes, zeroV, static_cast<uint8_t>(rowReps << 1u), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            vmul(pOut0, reinterpret_cast<__ubuf__ RealT *>(offData), pRes, static_cast<uint8_t>(2u * rowReps), 1, 1, 1, 8, 8, 8);
            if (nRows > 6u) vadds(pRes + 4u * M, pRes, zeroV, static_cast<uint8_t>(rowReps << 2u), 1, 1, 8, 8);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(og, pOut0, 0, 1, static_cast<uint16_t>(2u * rowBlks), 0, 0);
        {
            const uint32_t cnt1 = ((nRows - 2u) < 4u) ? (nRows - 2u) : 4u;
            __ubuf__ RealT *pBuf = reinterpret_cast<__ubuf__ RealT *>(offData + 2ull * rowB);
            __ubuf__ RealT *pDst1 = pOut0 + 2ull * M;
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            vmul(pDst1, pBuf, pRes, static_cast<uint8_t>(cnt1 * rowReps), 1, 1, 1, 8, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            copy_ubuf_to_gm(og + 2ull * M, pDst1, 0, 1, static_cast<uint16_t>(cnt1 * rowBlks), 0, 0);
            if (nRows > 6u) pipe_barrier(PIPE_V);
        }
#define ROW_PRELOAD_ST(POS, EV) do { \
            if ((POS) < nRows) { \
                const uint32_t cnt_ = ((nRows - (POS)) < 8u) ? (nRows - (POS)) : 8u; \
                __ubuf__ RealT *pBuf_ = reinterpret_cast<__ubuf__ RealT *>(offData + static_cast<uint64_t>(POS) * rowB); \
                __ubuf__ RealT *pDst_ = pOut0 + static_cast<uint64_t>(POS) * M; \
                wait_flag(PIPE_MTE2, PIPE_V, (EV)); \
                vmul(pDst_, pBuf_, pRes, static_cast<uint8_t>(cnt_ * rowReps), 1, 1, 1, 8, 8, 8); \
                set_flag(PIPE_V, PIPE_MTE3, (EV)); \
                wait_flag(PIPE_V, PIPE_MTE3, (EV)); \
                copy_ubuf_to_gm(og + static_cast<uint64_t>(POS) * M, pDst_, 0, 1, static_cast<uint16_t>(cnt_ * rowBlks), 0, 0); \
            } \
        } while (0)
        ROW_PRELOAD_ST( 6u, EVENT_ID2);
        ROW_PRELOAD_ST(14u, EVENT_ID3);
        ROW_PRELOAD_ST(22u, EVENT_ID4);
#undef ROW_PRELOAD_ST
        return;
    }

    RunBcastRowRealGeneral(dividend, divisor, out, M, nRows, rStart, side);
}

__aicore__ inline void RunBcastRowReal(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
    uint32_t M, q, r, side;
    DecodeRowTiling(tilingAddr, M, q, r, side);
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t nRows = q + (bid < r ? 1u : 0u);
    if (nRows == 0u) return;
    const uint64_t rStart = static_cast<uint64_t>(bid) * q + (bid < r ? bid : r);
    const uint32_t rowB = M * ESZ;
    const uint64_t totalRows = static_cast<uint64_t>(q) * static_cast<uint32_t>(GetBlockNum()) + r;
    const uint64_t totalStreamBytes = totalRows * rowB;
    if (totalStreamBytes >= L2_STREAM_READ_MIN_BYTES) {
        if (side == SIDE_DIVISOR) {
            dividend = reinterpret_cast<GM_ADDR>(MaybeTagL2StreamRead(reinterpret_cast<__gm__ RealT *>(dividend), totalRows * M, totalStreamBytes));
        } else {
            divisor = reinterpret_cast<GM_ADDR>(MaybeTagL2StreamRead(reinterpret_cast<__gm__ RealT *>(divisor), totalRows * M, totalStreamBytes));
        }
    }
    const bool mVecAligned = ((M & LANE_MASK) == 0u);
    if (mVecAligned && (rowB <= 90112u)) {
        if (RunBcastRowBigFast(dividend, divisor, out, M, nRows, rStart, side)) return;
    }
    RunBcastRowRealGeneral(dividend, divisor, out, M, nRows, rStart, side);
}

#ifndef OUTER_OUT_OFF
#define OUTER_OUT_OFF 0ull
#endif

// KEY 3: Outer broadcast ([1,M]/[N,1] & [N,1]/[1,M])
#if ORIG_DTYPE_DIVIDEND == DT_FLOAT16
template <event_t EV>
__aicore__ inline void OuterBurstCol8(__gm__ half *og, __ubuf__ half *pRow, __ubuf__ half *pBrcSub, uint64_t offOutBase,
                                      uint32_t rr, uint32_t burst) {
    __ubuf__ half *pO = reinterpret_cast<__ubuf__ half *>(offOutBase + static_cast<uint64_t>(rr) * 2048ull);
    __ubuf__ half *pB = pBrcSub + (static_cast<uint64_t>(rr) << 4u);
    const uint8_t repB = static_cast<uint8_t>(burst);
    vmul(pO +   0u, pRow +   0u, pB, repB, 1, 1, 0, 64, 0, 1);
    vmul(pO + 128u, pRow + 128u, pB, repB, 1, 1, 0, 64, 0, 1);
    vmul(pO + 256u, pRow + 256u, pB, repB, 1, 1, 0, 64, 0, 1);
    vmul(pO + 384u, pRow + 384u, pB, repB, 1, 1, 0, 64, 0, 1);
    vmul(pO + 512u, pRow + 512u, pB, repB, 1, 1, 0, 64, 0, 1);
    vmul(pO + 640u, pRow + 640u, pB, repB, 1, 1, 0, 64, 0, 1);
    vmul(pO + 768u, pRow + 768u, pB, repB, 1, 1, 0, 64, 0, 1);
    vmul(pO + 896u, pRow + 896u, pB, repB, 1, 1, 0, 64, 0, 1);
    set_flag(PIPE_V, PIPE_MTE3, EV);
    wait_flag(PIPE_V, PIPE_MTE3, EV);
    copy_ubuf_to_gm(og + static_cast<uint64_t>(rr) * 1024ull, pO, 0, 1, static_cast<uint16_t>(burst << 6u), 0, 0);
}

template <event_t EV>
__aicore__ inline void OuterBurstRow8(__gm__ half *og, __ubuf__ half *pRow, __ubuf__ half *pBrcSub, uint64_t offOutBase,
                                      uint32_t rr, uint32_t burst) {
    __ubuf__ half *pO = reinterpret_cast<__ubuf__ half *>(offOutBase + static_cast<uint64_t>(rr) * 2048ull);
    __ubuf__ half *pB = pBrcSub + (static_cast<uint64_t>(rr) << 4u);
    for (uint32_t j = 0u; j < burst; ++j) {
        vmul(pO + (static_cast<uint64_t>(j) << 10u), pRow, pB + (static_cast<uint64_t>(j) << 4u), 8, 1, 1, 0, 8, 8, 0);
    }
    set_flag(PIPE_V, PIPE_MTE3, EV);
    wait_flag(PIPE_V, PIPE_MTE3, EV);
    copy_ubuf_to_gm(og + static_cast<uint64_t>(rr) * 1024ull, pO, 0, 1, static_cast<uint16_t>(burst << 6u), 0, 0);
}
#endif

template <typename T>
__attribute__((noinline)) __aicore__ bool ComputeChunkInvSafe(uint64_t offCol, uint64_t offColInv, uint64_t offMin, uint32_t curC) {
    using Traits = TinyRealTraits<T>;
    __ubuf__ T *pCol    = reinterpret_cast<__ubuf__ T *>(offCol);
    __ubuf__ T *pColInv = reinterpret_cast<__ubuf__ T *>(offColInv);
    __ubuf__ T *pMin    = reinterpret_cast<__ubuf__ T *>(offMin);
    T oneV = static_cast<T>(1.0f);
    vector_dup(pColInv, oneV, 1, 1, 1, 8, 0);
    vector_dup(pMin,    oneV, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    uint64_t mLo = ~0ull, mHi = ~0ull;
    if (curC < Traits::LANES) Traits::BuildTailMask(curC, mLo, mHi);
    set_vector_mask(mHi, mLo);
    vdiv(pColInv, pColInv, pCol, 1, 1, 1, 1, 8, 8, 8);
    vabs(pMin, pCol, 1, 1, 1, 8, 8);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    pipe_barrier(PIPE_V);
    vcmin(pMin, pMin, 1, 1, 1, 8, ONLY_VALUE);
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    if constexpr (Traits::IS_F16) {
        return (*reinterpret_cast<__ubuf__ uint16_t *>(offMin) >= 0x1419u);
    } else {
        return (*reinterpret_cast<__ubuf__ uint32_t *>(offMin) >= 0x0da24260u);
    }
}

// Pipelined BCAST_OUTER stream engine for general real outer broadcasts
// Batch-loads <=128 column scalars via 1 DMA + vbrcb, uses safe reciprocal+vmul when well-conditioned, D=2 ping-pong.
template <typename T>
class BcastOuterStreamKernel {
public:
    using Traits = TinyRealTraits<T>;
    using BrcbType = typename Traits::BrcbT;

    __attribute__((noinline)) static __aicore__ void Execute(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                                             uint32_t M, uint32_t nRows, uint64_t rStart, bool is1M_N1) {
        GM_ADDR rowGm = is1M_N1 ? dividend : divisor;
        GM_ADDR colGm = is1M_N1 ? divisor  : dividend;
        const uint32_t mPad = AlignUp32(M, Traits::LANES);
        const uint8_t mReps = static_cast<uint8_t>(mPad >> Traits::LANE_SHIFT);
        const uint32_t mBytes = M << Traits::ESZ_SHIFT;
        const bool mBlkAln = ((mBytes & 31u) == 0u);
        const uint16_t mBlks = static_cast<uint16_t>(mBytes >> 5u);

        constexpr uint64_t offRow    = 0ull;       // <= 32KB
        constexpr uint64_t offRowInv = 32832ull;   // <= 32KB (32KB+64)
        constexpr uint64_t offCol    = 65664ull;   // <= 512B
        constexpr uint64_t offColInv = 66176ull;   // <= 512B
        constexpr uint64_t offMin    = 66688ull;   // <= 512B
        constexpr uint64_t offBrc    = 67200ull;   // 128*32 = 4KB -> 71296
        constexpr uint64_t offOut0   = 71424ull;   // <= 32KB -> 104192
        constexpr uint64_t offOut1   = 104256ull;  // <= 32KB -> 137024 << 192KB

        LoadReal(offRow, rowGm, 0ull, M);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        __ubuf__ T *pRow    = reinterpret_cast<__ubuf__ T *>(offRow);
        __ubuf__ T *pRowUse = pRow;
        bool rowMul = false;

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        if (!is1M_N1) {
            // [N,1] / [1,M]: check safe min(|row|) once and precompute 1/row -> vmul!
            __ubuf__ T *pRInv = reinterpret_cast<__ubuf__ T *>(offRowInv);
            __ubuf__ T *pMin  = reinterpret_cast<__ubuf__ T *>(offOut0);
            T oneV = static_cast<T>(1.0f);
            vector_dup(pRInv, oneV, mReps, 1, 1, 8, 0);
            vector_dup(pMin,  oneV, mReps, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            vdiv(pRInv, pRInv, pRow, mReps, 1, 1, 1, 8, 8, 8);
            const uint32_t fullR = M >> Traits::LANE_SHIFT;
            const uint32_t tailR = M & Traits::LANE_MASK;
            if (fullR > 0u) vabs(pMin, pRow, static_cast<uint8_t>(fullR), 1, 1, 8, 8);
            if (tailR > 0u) {
                uint64_t mLo = 0ull, mHi = 0ull;
                Traits::BuildTailMask(tailR, mLo, mHi);
                set_vector_mask(mHi, mLo);
                vabs(pMin + (fullR << Traits::LANE_SHIFT), pRow + (fullR << Traits::LANE_SHIFT), 1, 1, 1, 8, 8);
                set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            }
            pipe_barrier(PIPE_V);
            uint32_t active = mPad;
            while (active > Traits::LANES) {
                const uint32_t h = (active >> 1u) & ~Traits::LANE_MASK;
                vmin(pMin, pMin, pMin + (active - h), static_cast<uint8_t>(h >> Traits::LANE_SHIFT), 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                active -= h;
            }
            vcmin(pMin, pMin, 1, 1, 1, 8, ONLY_VALUE);
            set_flag(PIPE_V, PIPE_S, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
            if constexpr (Traits::IS_F16) {
                rowMul = (*reinterpret_cast<__ubuf__ uint16_t *>(offOut0) >= 0x1419u);
            } else {
                rowMul = (*reinterpret_cast<__ubuf__ uint32_t *>(offOut0) >= 0x0da24260u);
            }
            if (rowMul) pRowUse = pRInv;
            pipe_barrier(PIPE_V);
        }

        const uint64_t offOut[2] = {offOut0, offOut1};
        const event_t ev[2] = {EVENT_ID0, EVENT_ID1};
        __ubuf__ T *pBrcT   = reinterpret_cast<__ubuf__ T *>(offBrc);
        constexpr uint32_t CHUNK = Traits::LANES; // 128 fp16 / 64 fp32 -> always 1 vector repeat!
        const bool canPack = ((M & Traits::LANE_MASK) == 0u) && (mBytes <= 16384u);
        const uint32_t packR = canPack ? (((32768u / mBytes) < CHUNK) ? (32768u / mBytes) : CHUNK) : 1u;
        const uint32_t fullChunks = nRows / CHUNK;
        const uint32_t lastChunk  = nRows - fullChunks * CHUNK;
        const uint32_t stepsPerFull = (CHUNK + packR - 1u) / packR;
        const uint32_t totalSteps = fullChunks * stepsPerFull + ((lastChunk > 0u) ? ((lastChunk + packR - 1u) / packR) : 0u);
        uint32_t gStep = 0u;

        #pragma clang loop unroll(disable)
        for (uint32_t base = 0u; base < nRows; base += CHUNK) {
            const uint32_t curC = ((nRows - base) < CHUNK) ? (nRows - base) : CHUNK;
            LoadReal(offCol, colGm, rStart + base, curC);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            bool colMul = false;
            __ubuf__ BrcbType *pBrcSrc = reinterpret_cast<__ubuf__ BrcbType *>(offCol);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            if (is1M_N1) {
                colMul = ComputeChunkInvSafe<T>(offCol, offColInv, offMin, curC);
                if (colMul) pBrcSrc = reinterpret_cast<__ubuf__ BrcbType *>(offColInv);
            }
            vbrcb(reinterpret_cast<__ubuf__ BrcbType *>(offBrc), pBrcSrc, 1, 8, static_cast<uint8_t>((curC + 7u) >> 3u));
            pipe_barrier(PIPE_V);

            const bool useMul = is1M_N1 ? colMul : rowMul;
            #pragma clang loop unroll(disable)
            for (uint32_t j = 0u; j < curC; j += packR, ++gStep) {
                const uint32_t b = ((curC - j) < packR) ? (curC - j) : packR;
                const uint32_t s = gStep & 1u;
                if (gStep >= 2u) wait_flag(PIPE_MTE3, PIPE_V, ev[s]);
                __ubuf__ T *pO = reinterpret_cast<__ubuf__ T *>(offOut[s]);
                #pragma clang loop unroll(disable)
                for (uint32_t k = 0u; k < b; ++k) {
                    __ubuf__ T *pOk = pO + static_cast<uint64_t>(k) * M;
                    __ubuf__ T *pSc = pBrcT + (j + k) * Traits::BLK_ELEMS;
                    if (useMul) {
                        vmul(pOk, pRowUse, pSc, mReps, 1, 1, 0, 8, 8, 0);
                    } else if (is1M_N1) {
                        vdiv(pOk, pRowUse, pSc, mReps, 1, 1, 0, 8, 8, 0);
                    } else {
                        vdiv(pOk, pSc, pRowUse, mReps, 1, 0, 1, 8, 0, 8);
                    }
                }
                set_flag(PIPE_V, PIPE_MTE3, ev[s]);
                wait_flag(PIPE_V, PIPE_MTE3, ev[s]);
                const uint64_t dstElem = (rStart + base + j) * M;
                if (canPack) {
                    copy_ubuf_to_gm(reinterpret_cast<__gm__ T *>(out) + dstElem, pO, 0, 1, static_cast<uint16_t>(b * mBlks), 0, 0);
                } else if (mBlkAln && (((dstElem << Traits::ESZ_SHIFT) & 31ull) == 0ull)) {
                    copy_ubuf_to_gm(reinterpret_cast<__gm__ T *>(out) + dstElem, pO, 0, 1, mBlks, 0, 0);
                } else {
                    StoreReal(out, dstElem, offOut[s], M);
                }
                if (gStep + 2u < totalSteps) set_flag(PIPE_MTE3, PIPE_V, ev[s]);
            }
            if (base + CHUNK < nRows) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
            }
        }
    }
};

// Compact fallback for subnormal divisor outer broadcast
CD_F16_NOINLINE __aicore__ void RunBcastOuterRealGeneral(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                                         uint32_t M, uint32_t nRows, uint64_t rStart, bool is1M_N1) {
    GM_ADDR rowGm = is1M_N1 ? dividend : divisor;
    GM_ADDR colGm = is1M_N1 ? divisor  : dividend;
    const uint32_t mPad = AlignUp32(M, 1u << LANE_SHIFT);
    const uint32_t rowB = mPad * ESZ;
    const uint8_t mReps = static_cast<uint8_t>(mPad >> LANE_SHIFT);
    const uint64_t offRow = 0ull, offDup = rowB, offOut = 2ull * rowB, offCol = 3ull * rowB;
    LoadReal(offRow, rowGm, 0ull, M);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    __ubuf__ RealT *pRow = reinterpret_cast<__ubuf__ RealT *>(offRow);
    __ubuf__ RealT *pDup = reinterpret_cast<__ubuf__ RealT *>(offDup);
    __ubuf__ RealT *pOut = reinterpret_cast<__ubuf__ RealT *>(offOut);
    __ubuf__ RealT *pCol = reinterpret_cast<__ubuf__ RealT *>(offCol);
    for (uint32_t rr = 0u; rr < nRows; ++rr) {
        LoadReal(offCol, colGm, rStart + rr, 1u);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        RealT sv = pCol[0];
        vector_dup(pDup, sv, mReps, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        vdiv(pOut, is1M_N1 ? pRow : pDup, is1M_N1 ? pDup : pRow, mReps, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        StoreReal(out, (rStart + rr) * M, offOut, M);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void RunBcastOuterReal(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
    uint32_t M, q, r, side;
    DecodeRowTiling(tilingAddr, M, q, r, side);
    const bool is1M_N1 = (side == SIDE_DIVIDEND);
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t nRows = q + (bid < r ? 1u : 0u);
    if (nRows == 0u) return;
    const uint64_t rStart = static_cast<uint64_t>(bid) * q + (bid < r ? bid : r);

#if ORIG_DTYPE_DIVIDEND == DT_FLOAT16
    const uint32_t mPad = AlignUp32(M, 128u);
    const uint32_t rowB = mPad * 2u;
    const uint8_t mReps = static_cast<uint8_t>(mPad >> 7u);
    const bool mVecAligned = ((M & 127u) == 0u) && ((M >> 4u) <= 255u);

    if (is1M_N1 && mVecAligned && (nRows <= 112u) && (static_cast<uint64_t>(nRows) * rowB + 2ull * rowB + 6016ull <= 188ull * 1024ull)) {
        constexpr uint64_t offColRaw = 0ull;
        constexpr uint64_t offColInv = 320ull;
        constexpr uint64_t offMin    = 640ull;
        constexpr uint64_t offResMM  = 960ull;
        constexpr uint64_t offBrc    = 1152ull;
        constexpr uint64_t offRow    = 5504ull;                                             // %512==384 (Q3/Q1 disjoint from offOutBase Q0/Q2)
        const uint64_t offOutBase    = static_cast<uint64_t>(AlignUp32(5504u + rowB, 512u)); // %512==0

        const uint64_t rAlign = rStart & ~15ull;
        const uint32_t subOff = static_cast<uint32_t>(rStart - rAlign);
        const uint16_t colBlks = static_cast<uint16_t>(((subOff + nRows) * 2u + 31u) >> 5u);
        const uint16_t rowBlks = static_cast<uint16_t>((M * 2u) >> 5u);

        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offColRaw),
                        reinterpret_cast<__gm__ void *>(reinterpret_cast<uint64_t>(divisor) + (rAlign << 1u)),
                        0, 1, colBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offRow),
                        reinterpret_cast<__gm__ void *>(dividend),
                        0, 1, rowBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);

        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        __ubuf__ half *pColRaw = reinterpret_cast<__ubuf__ half *>(offColRaw);
        __ubuf__ half *pColInv = reinterpret_cast<__ubuf__ half *>(offColInv);
        __ubuf__ half *pMin    = reinterpret_cast<__ubuf__ half *>(offMin);
        __ubuf__ half *pResMM  = reinterpret_cast<__ubuf__ half *>(offResMM);
        __ubuf__ half *pRow    = reinterpret_cast<__ubuf__ half *>(offRow);
        half oneH = static_cast<half>(1.0f);
        vector_dup(pColInv, oneH, 1, 1, 1, 8, 0);
        vector_dup(pMin,    oneH, 1, 1, 1, 8, 0);
        const uint32_t endAll = subOff + nRows;
        const uint32_t endLo = (endAll < 64u) ? endAll : 64u;
        const uint32_t loCnt = endLo - subOff;
        const uint64_t validLo = ((loCnt == 64u) ? ~0ull : ((1ull << loCnt) - 1ull)) << subOff;
        const uint32_t hiCnt = (endAll > 64u) ? (endAll - 64u) : 0u;
        const uint64_t validHi = (hiCnt == 64u) ? ~0ull : ((1ull << hiCnt) - 1ull);
        pipe_barrier(PIPE_V);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        vdiv(pColInv, pColInv, pColRaw, 1, 1, 1, 1, 8, 8, 8);
        set_vector_mask(validHi, validLo);
        vabs(pMin, pColRaw, 1, 1, 1, 8, 8);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        pipe_barrier(PIPE_V);

        vcmin(pResMM,      pMin, 1, 1, 1, 8, ONLY_VALUE);
        set_flag(PIPE_V, PIPE_S, EVENT_ID5);
        vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(offBrc),
              reinterpret_cast<__ubuf__ uint16_t *>(offColInv),
              1, 8, static_cast<uint8_t>((endAll + 7u) >> 3u));

        __ubuf__ half *pBrcSub = reinterpret_cast<__ubuf__ half *>(offBrc) + (static_cast<uint64_t>(subOff) << 4u);
        __gm__ half *og = reinterpret_cast<__gm__ half *>(out) + rStart * M;
        __ubuf__ half *pRaw = pColRaw + subOff;

        const uint32_t b0 = 1u;
        const bool didSpec = (mReps == 8u);
        if (didSpec) {
            pipe_barrier(PIPE_V);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
            __ubuf__ half *pO0 = reinterpret_cast<__ubuf__ half *>(offOutBase);
            vmul(pO0, pRow, pBrcSub, 8, 1, 1, 0, 8, 8, 0);
        }
        wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
        if (!didSpec) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);

        const uint16_t mnR = *reinterpret_cast<__ubuf__ uint16_t *>(offResMM);
        const bool useMul = (mnR >= 0x1419u);

        if (!useMul) {
            pipe_barrier(PIPE_ALL);
            RunBcastOuterRealGeneral(dividend, divisor, out, M, nRows, rStart, true);
            return;
        }

        uint32_t rr = 0u;
        if (didSpec) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(og, reinterpret_cast<__ubuf__ void *>(offOutBase), 0, 1, static_cast<uint16_t>(b0 << 6u), 0, 0);
            rr = b0;
            if (rr < nRows) {
                const uint32_t b = ((nRows - rr) < 5u) ? (nRows - rr) : 5u;
                OuterBurstRow8<EVENT_ID1>(og, pRow, pBrcSub, offOutBase, rr, b);
                rr += b;
            }
            uint32_t evk = 2u;
            while (rr < nRows) {
                const uint32_t cap = (nRows <= 64u) ? ((evk == 2u) ? 14u : 16u) : 32u;
                const uint32_t b = ((nRows - rr) < cap) ? (nRows - rr) : cap;
                __ubuf__ half *pO = reinterpret_cast<__ubuf__ half *>(offOutBase + static_cast<uint64_t>(rr) * 2048ull);
                __ubuf__ half *pB = pBrcSub + (static_cast<uint64_t>(rr) << 4u);
                const uint8_t repB = static_cast<uint8_t>(b);
                vmul(pO +   0u, pRow +   0u, pB, repB, 1, 1, 0, 64, 0, 1);
                vmul(pO + 128u, pRow + 128u, pB, repB, 1, 1, 0, 64, 0, 1);
                vmul(pO + 256u, pRow + 256u, pB, repB, 1, 1, 0, 64, 0, 1);
                vmul(pO + 384u, pRow + 384u, pB, repB, 1, 1, 0, 64, 0, 1);
                vmul(pO + 512u, pRow + 512u, pB, repB, 1, 1, 0, 64, 0, 1);
                vmul(pO + 640u, pRow + 640u, pB, repB, 1, 1, 0, 64, 0, 1);
                vmul(pO + 768u, pRow + 768u, pB, repB, 1, 1, 0, 64, 0, 1);
                vmul(pO + 896u, pRow + 896u, pB, repB, 1, 1, 0, 64, 0, 1);
                const event_t ev = static_cast<event_t>(evk & 7u);
                set_flag(PIPE_V, PIPE_MTE3, ev);
                wait_flag(PIPE_V, PIPE_MTE3, ev);
                copy_ubuf_to_gm(og + static_cast<uint64_t>(rr) * 1024ull, pO, 0, 1, static_cast<uint16_t>(b << 6u), 0, 0);
                rr += b;
                ++evk;
            }
            return;
        }
        pipe_barrier(PIPE_V);
        uint32_t evIdx = 0u;
        while (rr < nRows) {
            const uint32_t rem = nRows - rr;
            const uint32_t burst = (rem < 16u) ? rem : 16u;
            __ubuf__ half *pO = reinterpret_cast<__ubuf__ half *>(offOutBase + static_cast<uint64_t>(rr) * rowB);
            __ubuf__ half *pB = pBrcSub + (static_cast<uint64_t>(rr) << 4u);
            for (uint32_t c = 0u; c < mReps; ++c) {
                vmul(pO + (c << 7u), pRow + (c << 7u), pB, static_cast<uint8_t>(burst), 1, 1, 0, static_cast<uint8_t>(rowBlks), 0, 1);
            }
            const event_t ev = static_cast<event_t>(evIdx & 7u);
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            copy_ubuf_to_gm(og + static_cast<uint64_t>(rr) * M, pO, 0, 1, static_cast<uint16_t>(burst * rowBlks), 0, 0);
            rr += burst;
            ++evIdx;
        }
        return;
    }
#else  // DT_FLOAT: Zero-stall UB-resident outer fast path for aligned FP32 [1,M]/[N,1]
    const uint32_t mPad = AlignUp32(M, 64u);
    const uint32_t rowB = mPad * 4u;
    const uint8_t mReps = static_cast<uint8_t>(mPad >> 6u);
    const bool mVecAligned = ((M & 63u) == 0u) && ((M >> 3u) <= 255u);

    const uint64_t offOutBase = static_cast<uint64_t>(AlignUp32(3712u + rowB, 512u)); // %512==0 (Q0, dst disjoint from {Q1, Q3})
    if (is1M_N1 && mVecAligned && (nRows <= 56u) && (offOutBase + static_cast<uint64_t>(F32_OUTER_SLOTS) * rowB <= 196608ull)) {
        constexpr uint64_t offColRaw = 0ull;
        constexpr uint64_t offColInv = 320ull;
        constexpr uint64_t offMin    = 640ull;
        constexpr uint64_t offResMM  = 960ull;
        constexpr uint64_t offBrc    = 1408ull; // %512==384 (Q3)
        constexpr uint64_t offRow    = 3712ull; // %512==128 (Q1, |Q1-Q3|=256)
        constexpr uint32_t kF32OuterSlots = F32_OUTER_SLOTS;
        const uint32_t slotRows      = static_cast<uint32_t>((196608ull - offOutBase) / (static_cast<uint64_t>(kF32OuterSlots) * rowB));
        const uint64_t slotBytes     = static_cast<uint64_t>(slotRows) * rowB;

        const uint64_t rAlign = rStart & ~7ull;
        const uint32_t subOff = static_cast<uint32_t>(rStart - rAlign);
        const uint16_t colBlks = static_cast<uint16_t>(((subOff + nRows) * 4u + 31u) >> 5u);
        const uint16_t rowBlks = static_cast<uint16_t>((M * 4u) >> 5u);

        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offColRaw),
                        reinterpret_cast<__gm__ void *>(reinterpret_cast<uint64_t>(divisor) + (rAlign << 2u)),
                        0, 1, colBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offRow),
                        reinterpret_cast<__gm__ void *>(dividend),
                        0, 1, rowBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);

        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        __ubuf__ float *pColRaw = reinterpret_cast<__ubuf__ float *>(offColRaw);
        __ubuf__ float *pColInv = reinterpret_cast<__ubuf__ float *>(offColInv);
        __ubuf__ float *pMin    = reinterpret_cast<__ubuf__ float *>(offMin);
        __ubuf__ float *pResMM  = reinterpret_cast<__ubuf__ float *>(offResMM);
        __ubuf__ float *pRow    = reinterpret_cast<__ubuf__ float *>(offRow);
        float oneF = 1.0f;
        vector_dup(pColInv, oneF, 1, 1, 1, 8, 0);
        vector_dup(pMin,    oneF, 1, 1, 1, 8, 0);
        const uint32_t endAll = subOff + nRows;
        const uint64_t validLo = ((1ull << nRows) - 1ull) << subOff;
        pipe_barrier(PIPE_V);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        vdiv(pColInv, pColInv, pColRaw, 1, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0ull, validLo);
        vabs(pMin, pColRaw, 1, 1, 1, 8, 8);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        pipe_barrier(PIPE_V);

        vcmin(pResMM, pMin, 1, 1, 1, 8, ONLY_VALUE);
        set_flag(PIPE_V, PIPE_S, EVENT_ID5);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(offBrc),
              reinterpret_cast<__ubuf__ uint32_t *>(offColInv),
              1, 8, static_cast<uint8_t>((endAll + 7u) >> 3u));

        __ubuf__ float *pBrcSub = reinterpret_cast<__ubuf__ float *>(offBrc) + (static_cast<uint64_t>(subOff) << 3u);
        __gm__ float *og = reinterpret_cast<__gm__ float *>(out) + rStart * M;

        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        // Speculative row 0 overlaps cleanly behind V->S scalar wait!
        vmul(reinterpret_cast<__ubuf__ float *>(offOutBase), pRow, pBrcSub, mReps, 1, 1, 0, 8, 8, 0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
        if (*reinterpret_cast<__ubuf__ uint32_t *>(offResMM) < 0x0da24260u) {
            pipe_barrier(PIPE_ALL);
            RunBcastOuterRealGeneral(dividend, divisor, out, M, nRows, rStart, true);
            return;
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(og, reinterpret_cast<__ubuf__ void *>(offOutBase), 0, 1, rowBlks, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);

        uint32_t rr = 1u, evk = 1u, slot = 1u;
        while (rr < nRows) {
#ifndef F32_OUTER_BURST1
#define F32_OUTER_BURST1 6u
#endif
#ifndef F32_OUTER_BURST2A
#define F32_OUTER_BURST2A 15u
#endif
#ifndef F32_OUTER_BURST2
#define F32_OUTER_BURST2 15u
#endif
            uint32_t cap = (evk == 1u) ? F32_OUTER_BURST1 : ((evk == 2u) ? F32_OUTER_BURST2A : F32_OUTER_BURST2);
            if (cap > slotRows) cap = slotRows;
            const uint32_t b = ((nRows - rr) < cap) ? (nRows - rr) : cap;
            const event_t ev = static_cast<event_t>(slot);
            if (evk >= kF32OuterSlots) wait_flag(PIPE_MTE3, PIPE_V, ev);
            __ubuf__ float *pO = reinterpret_cast<__ubuf__ float *>(offOutBase + static_cast<uint64_t>(slot) * slotBytes);
            __ubuf__ float *pB = pBrcSub + (static_cast<uint64_t>(rr) << 3u);
            if (b < 10u && b <= mReps) {
                uint32_t j = 0u;
                for (; j + 1u < b; j += 2u) {
                    vmul(pO + static_cast<uint64_t>(j) * M,      pRow, pB + (static_cast<uint64_t>(j) << 3u),      mReps, 1, 1, 0, 8, 8, 0);
                    vmul(pO + static_cast<uint64_t>(j + 1u) * M, pRow, pB + (static_cast<uint64_t>(j + 1u) << 3u), mReps, 1, 1, 0, 8, 8, 0);
                }
                if (j < b) {
                    vmul(pO + static_cast<uint64_t>(j) * M, pRow, pB + (static_cast<uint64_t>(j) << 3u), mReps, 1, 1, 0, 8, 8, 0);
                }
            } else if (mReps == 16u) {
                const uint8_t repB = static_cast<uint8_t>(b);
                vmul(pO +   0u, pRow +   0u, pB, repB, 1, 1, 0, 128, 0, 1);
                vmul(pO +  64u, pRow +  64u, pB, repB, 1, 1, 0, 128, 0, 1);
                vmul(pO + 128u, pRow + 128u, pB, repB, 1, 1, 0, 128, 0, 1);
                vmul(pO + 192u, pRow + 192u, pB, repB, 1, 1, 0, 128, 0, 1);
                vmul(pO + 256u, pRow + 256u, pB, repB, 1, 1, 0, 128, 0, 1);
                vmul(pO + 320u, pRow + 320u, pB, repB, 1, 1, 0, 128, 0, 1);
                vmul(pO + 384u, pRow + 384u, pB, repB, 1, 1, 0, 128, 0, 1);
                vmul(pO + 448u, pRow + 448u, pB, repB, 1, 1, 0, 128, 0, 1);
                vmul(pO + 512u, pRow + 512u, pB, repB, 1, 1, 0, 128, 0, 1);
                vmul(pO + 576u, pRow + 576u, pB, repB, 1, 1, 0, 128, 0, 1);
                vmul(pO + 640u, pRow + 640u, pB, repB, 1, 1, 0, 128, 0, 1);
                vmul(pO + 704u, pRow + 704u, pB, repB, 1, 1, 0, 128, 0, 1);
                vmul(pO + 768u, pRow + 768u, pB, repB, 1, 1, 0, 128, 0, 1);
                vmul(pO + 832u, pRow + 832u, pB, repB, 1, 1, 0, 128, 0, 1);
                vmul(pO + 896u, pRow + 896u, pB, repB, 1, 1, 0, 128, 0, 1);
                vmul(pO + 960u, pRow + 960u, pB, repB, 1, 1, 0, 128, 0, 1);
            } else {
                for (uint32_t c = 0u; c < mReps; ++c) {
                    vmul(pO + (c << 6u), pRow + (c << 6u), pB, static_cast<uint8_t>(b), 1, 1, 0, static_cast<uint8_t>(rowBlks), 0, 1);
                }
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            copy_ubuf_to_gm(og + static_cast<uint64_t>(rr) * M, pO, 0, 1, static_cast<uint16_t>(b * rowBlks), 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, ev);
            rr += b;
            ++evk;
            if (++slot == kF32OuterSlots) slot = 0u;
        }
        const uint32_t usedSlots = (evk < kF32OuterSlots) ? evk : kF32OuterSlots;
        for (uint32_t s = 0u; s < usedSlots; ++s) {
            wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(s));
        }
        return;
    }
#endif

    RunBcastOuterRealGeneral(dividend, divisor, out, M, nRows, rStart, is1M_N1);
}

// Class Template 3: Generalized UB-resident small-data engine (totalOut <= 4096)
// Covers SAME, SCALAR_DIVISOR, aligned ROW bcast, and general 2D bcast without per-row GM round-trips.
template <typename T>
class TinyGeneralDivKernel {
public:
    using Traits = TinyRealTraits<T>;
    using BrcbType = typename Traits::BrcbT;

    __aicore__ inline void Init(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
        dividend_ = dividend; divisor_ = divisor; out_ = out; tilingAddr_ = tilingAddr;
    }

    __aicore__ inline void Process() const {
        Execute(dividend_, divisor_, out_, tilingAddr_);
    }

private:
    __attribute__((noinline)) static __aicore__ void Execute(GM_ADDR dividend, GM_ADDR divisor,
                                                             GM_ADDR out, GM_ADDR tilingAddr) {
        const __gm__ uint32_t *tp = reinterpret_cast<const __gm__ uint32_t *>(tilingAddr);
        const uint32_t outN = tp[0], outM = tp[1];
        const uint32_t cnt = outN * outM;
        const uint32_t tinySub = (tp[7] & 0xfu) - 1u;
        const uint32_t bytes = cnt << Traits::ESZ_SHIFT;
        const uint32_t cap   = (cnt + Traits::LANE_MASK) & ~Traits::LANE_MASK;
        const uint32_t bufB  = cap << Traits::ESZ_SHIFT;
        const uint8_t  reps  = static_cast<uint8_t>(cap >> Traits::LANE_SHIFT);
        const uint64_t offX  = 0ull;
        const uint64_t offY  = static_cast<uint64_t>(bufB) + 64ull;
        __ubuf__ T *pX = reinterpret_cast<__ubuf__ T *>(offX);
        __ubuf__ T *pY = reinterpret_cast<__ubuf__ T *>(offY);

        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

        const bool isCol  = (tinySub == TINY_COL_BLK);
        const bool revCol = isCol && (tp[3] == 1u);
        if (tinySub != TINY_GENERAL) {
            const uint32_t b1 = (tinySub == TINY_SAME) ? bytes
                              : (isCol ? (outN << Traits::ESZ_SHIFT) : Traits::ESZ);
            RawLoadBaseBlk(offX, revCol ? divisor  : dividend, bytes);
            RawLoadBaseBlk(offY, revCol ? dividend : divisor,  b1);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        } else {
            const uint32_t n0 = tp[2], m0 = tp[3], n1 = tp[4], m1 = tp[5];
            const uint64_t xSrcOff = 2ull * bufB + 128ull;
            const uint64_t ySrcOff = xSrcOff + bufB + 64ull;
            RawLoadBaseBlk(xSrcOff, dividend, (n0 * m0) << Traits::ESZ_SHIFT);
            RawLoadBaseBlk(ySrcOff, divisor,  (n1 * m1) << Traits::ESZ_SHIFT);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            __ubuf__ T *sx = reinterpret_cast<__ubuf__ T *>(xSrcOff);
            __ubuf__ T *sy = reinterpret_cast<__ubuf__ T *>(ySrcOff);
            const uint32_t r0Step = (n0 == 1u) ? 0u : m0;
            const uint32_t r1Step = (n1 == 1u) ? 0u : m1;
            const uint32_t m0Mask = (m0 == 1u) ? 0u : ~0u;
            const uint32_t m1Mask = (m1 == 1u) ? 0u : ~0u;
            __ubuf__ T *dx = pX;
            __ubuf__ T *dy = pY;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < outN; ++r) {
                #pragma clang loop unroll(disable)
                for (uint32_t c = 0u; c < outM; ++c) {
                    *dx++ = sx[c & m0Mask];
                    *dy++ = sy[c & m1Mask];
                }
                sx += r0Step;
                sy += r1Step;
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }

        __ubuf__ T *pSrc0 = pX;
        __ubuf__ T *pSrc1 = pY;
        uint8_t s1Blk = 1u, s1Rep = 8u;
        if (tinySub == TINY_SCALAR_DIVISOR || isCol) {
            __ubuf__ BrcbType *pBrc = reinterpret_cast<__ubuf__ BrcbType *>(offY + 256ull);
            vbrcb(pBrc, reinterpret_cast<__ubuf__ BrcbType *>(offY), 1, 8, isCol ? reps : static_cast<uint8_t>(1u));
            pipe_barrier(PIPE_V);
            __ubuf__ T *pBrcT = reinterpret_cast<__ubuf__ T *>(offY + 256ull);
            if (revCol) { pSrc0 = pBrcT; pSrc1 = pX; }
            else        { pSrc1 = pBrcT; }
            if (!isCol) { s1Blk = 0u; s1Rep = 0u; }
        }
        vdiv(pX, pSrc0, pSrc1, reps, 1, 1, s1Blk, 8, 8, s1Rep);

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        StoreReal(out, 0ull, offX, cnt);
    }

    GM_ADDR dividend_;
    GM_ADDR divisor_;
    GM_ADDR out_;
    GM_ADDR tilingAddr_;
};

// Generalized Class Template 6: 1D Element-Partitioned D=2 Ping-Pong Stream Kernel
// Handles large/medium SAME_SHAPE ([N,M]/[N,M]), SCALAR_DIVISOR ([N,M]/[1,1]), SCALAR_DIVIDEND ([1,1]/[N,M])
// across 20..40 cores even when outN == 1 (e.g. [1, 65536]), with bank-disjoint 28KB tiles and safe reciprocal+vmul.
template <typename T>
class ContigStreamRealKernel {
public:
    using Traits = TinyRealTraits<T>;
    using BrcbType = typename Traits::BrcbT;

    __attribute__((noinline)) static __aicore__ void Execute(GM_ADDR dividend, GM_ADDR divisor,
                                                             GM_ADDR out, GM_ADDR tilingAddr, uint32_t genMode) {
        const __gm__ uint32_t *tp = reinterpret_cast<const __gm__ uint32_t *>(tilingAddr);
        const uint32_t q = tp[0], r = tp[1], lastBlk = tp[2], finalTail = tp[3];
        const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t units = q + (bid < r ? 1u : 0u);
        const uint32_t tail  = (bid == lastBlk) ? finalTail : 0u;
        const uint64_t start = (static_cast<uint64_t>(bid) * q + (bid < r ? bid : r)) << Traits::LANE_SHIFT;
        const uint64_t len   = (static_cast<uint64_t>(units) << Traits::LANE_SHIFT) + tail;
        if (len == 0ull) return;

        constexpr uint32_t TILE   = Traits::IS_F16 ? 14336u : 7168u; // 28KB exact, 112 reps
        constexpr uint32_t TILE_B = TILE * Traits::ESZ;              // 28672B
        constexpr uint32_t TILE_S = TILE_B + 64u;                    // 28736B (64B bank stagger)
        constexpr uint16_t TILE_BLKS = static_cast<uint16_t>(TILE_B >> 5u);
        const uint64_t offX[2] = {0ull, TILE_S};
        const uint64_t offY[2] = {2ull * TILE_S, 3ull * TILE_S};
        const uint64_t offO[2] = {4ull * TILE_S, 5ull * TILE_S};
        constexpr uint64_t offSc     = 6ull * TILE_S;       // 172416
        constexpr uint64_t offOne    = offSc + 256ull;      // 172672
        constexpr uint64_t offBrc    = offOne + 256ull;     // 172928
        constexpr uint64_t offBrcInv = offBrc + 256ull;     // 173184 -> 173440 < 192KB

        const bool isSame  = (genMode == GEN_CONTIG_SAME);
        const bool isScDsr = (genMode == GEN_SCALAR_DIVISOR);
        GM_ADDR vecGm = isScDsr ? dividend : divisor;
        GM_ADDR scGm  = isScDsr ? divisor  : dividend;
        __gm__ T *xg = reinterpret_cast<__gm__ T *>(dividend);
        __gm__ T *yg = reinterpret_cast<__gm__ T *>(divisor);
        __gm__ T *vg = reinterpret_cast<__gm__ T *>(vecGm);
        __gm__ T *og = reinterpret_cast<__gm__ T *>(out);

        const uint32_t fullTiles = static_cast<uint32_t>(len / TILE);
        const uint32_t tailCur   = static_cast<uint32_t>(len - static_cast<uint64_t>(fullTiles) * TILE);
        const uint32_t numTiles  = fullTiles + (tailCur > 0u ? 1u : 0u);

        if (!isSame) {
            RawLoadBaseBlk(offSc, scGm, Traits::ESZ);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        }
        if (fullTiles > 0u) {
            if (isSame) {
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offX[0]), xg + start, 0, 1, TILE_BLKS, 0, 0);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offY[0]), yg + start, 0, 1, TILE_BLKS, 0, 0);
            } else {
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offX[0]), vg + start, 0, 1, TILE_BLKS, 0, 0);
            }
        } else {
            if (isSame) { LoadReal(offX[0], dividend, start, tailCur); LoadReal(offY[0], divisor, start, tailCur); }
            else        { LoadReal(offX[0], vecGm, start, tailCur); }
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        bool useScMul = false;
        if (!isSame) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
            __ubuf__ BrcbType *pBrc = reinterpret_cast<__ubuf__ BrcbType *>(offBrc);
            vbrcb(pBrc, reinterpret_cast<__ubuf__ BrcbType *>(offSc), 1, 8, 1);
            pipe_barrier(PIPE_V);
            if (isScDsr) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID6);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
                if constexpr (Traits::IS_F16) {
                    const uint16_t rawBits = *reinterpret_cast<__ubuf__ uint16_t *>(offSc) & 0x7fffu;
                    useScMul = (rawBits >= 0x1419u);
                } else {
                    const uint32_t rawBits = *reinterpret_cast<__ubuf__ uint32_t *>(offSc) & 0x7fffffffu;
                    useScMul = (rawBits >= 0x0da24260u);
                }
                if (useScMul) {
                    __ubuf__ T *pOne    = reinterpret_cast<__ubuf__ T *>(offOne);
                    __ubuf__ T *pBrcSrc = reinterpret_cast<__ubuf__ T *>(offBrc);
                    __ubuf__ T *pBrcInv = reinterpret_cast<__ubuf__ T *>(offBrcInv);
                    T oneV = static_cast<T>(1.0f);
                    vector_dup(pOne, oneV, 1, 1, 1, 8, 0);
                    pipe_barrier(PIPE_V);
                    vdiv(pBrcInv, pOne, pBrcSrc, 1, 1, 0, 0, 8, 0, 0);
                    pipe_barrier(PIPE_V);
                }
            }
        }

        __ubuf__ T *pBrcT = reinterpret_cast<__ubuf__ T *>(useScMul ? offBrcInv : offBrc);
        const event_t ev[2] = {EVENT_ID0, EVENT_ID1};
        #pragma clang loop unroll(disable)
        for (uint32_t it = 0u; it < numTiles; ++it) {
            const uint32_t s = it & 1u, ns = s ^ 1u;
            const uint64_t off = start + static_cast<uint64_t>(it) * TILE;
            const bool isFull = (it < fullTiles);
            const uint32_t cur = isFull ? TILE : tailCur;
            const uint8_t reps = static_cast<uint8_t>((cur + Traits::LANE_MASK) >> Traits::LANE_SHIFT);
            if (it + 1u < numTiles) {
                if (it >= 1u) wait_flag(PIPE_V, PIPE_MTE2, ev[ns]);
                const uint64_t noff = off + TILE;
                if (it + 1u < fullTiles) {
                    if (isSame) {
                        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offX[ns]), xg + noff, 0, 1, TILE_BLKS, 0, 0);
                        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offY[ns]), yg + noff, 0, 1, TILE_BLKS, 0, 0);
                    } else {
                        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offX[ns]), vg + noff, 0, 1, TILE_BLKS, 0, 0);
                    }
                } else {
                    if (isSame) { LoadReal(offX[ns], dividend, noff, tailCur); LoadReal(offY[ns], divisor, noff, tailCur); }
                    else        { LoadReal(offX[ns], vecGm, noff, tailCur); }
                }
                set_flag(PIPE_MTE2, PIPE_V, ev[ns]);
            }
            wait_flag(PIPE_MTE2, PIPE_V, ev[s]);
            if (it >= 2u) wait_flag(PIPE_MTE3, PIPE_V, ev[s]);
            __ubuf__ T *pX = reinterpret_cast<__ubuf__ T *>(offX[s]);
            __ubuf__ T *pY = reinterpret_cast<__ubuf__ T *>(offY[s]);
            __ubuf__ T *pO = reinterpret_cast<__ubuf__ T *>(offO[s]);
            if (isSame) {
                vdiv(pO, pX, pY, reps, 1, 1, 1, 8, 8, 8);
            } else if (useScMul) {
                vmul(pO, pX, pBrcT, reps, 1, 1, 0, 8, 8, 0);
            } else if (isScDsr) {
                vdiv(pO, pX, pBrcT, reps, 1, 1, 0, 8, 8, 0);
            } else {
                vdiv(pO, pBrcT, pX, reps, 1, 0, 1, 8, 0, 8);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev[s]);
            if (it + 2u < numTiles) set_flag(PIPE_V, PIPE_MTE2, ev[s]);
            wait_flag(PIPE_V, PIPE_MTE3, ev[s]);
            if (isFull) {
                copy_ubuf_to_gm(og + off, pO, 0, 1, TILE_BLKS, 0, 0);
            } else {
                StoreReal(out, off, offO[s], cur);
            }
            if (it + 2u < numTiles) set_flag(PIPE_MTE3, PIPE_V, ev[s]);
        }
    }
};

// Generalized Class Template 7: Pipelined BCAST_COL stream engine ([N,M]/[N,1] & [N,1]/[N,M])
// Batch-loads <=LANES col scalars via 1 DMA + vbrcb, safe reciprocal+vmul when divisor is col, D=2 ping-pong.
template <typename T>
class BcastColStreamKernel {
public:
    using Traits = TinyRealTraits<T>;
    using BrcbType = typename Traits::BrcbT;

    __attribute__((noinline)) static __aicore__ void Execute(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                                             uint32_t outM, uint32_t rStart, uint32_t nRows, bool colRev) {
        GM_ADDR matGm = colRev ? divisor  : dividend;
        GM_ADDR colGm = colRev ? dividend : divisor;
        constexpr uint32_t TILE   = Traits::IS_F16 ? 16384u : 8192u; // 32KB
        constexpr uint32_t TILE_S = TILE * Traits::ESZ + 64u;        // 32832B
        const uint64_t offIn[2]  = {0ull, TILE_S};
        const uint64_t offOut[2] = {2ull * TILE_S, 3ull * TILE_S};
        constexpr uint64_t offCol    = 4ull * TILE_S;                // 131328
        constexpr uint64_t offColInv = offCol + 512ull;              // 131840
        constexpr uint64_t offMin    = offColInv + 512ull;           // 132352
        constexpr uint64_t offBrc    = offMin + 512ull;              // 132864 -> 136960 < 192KB

        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        __ubuf__ T *pBrcT   = reinterpret_cast<__ubuf__ T *>(offBrc);
        const event_t ev[2] = {EVENT_ID0, EVENT_ID1};
        const uint32_t colTiles = (outM + TILE - 1u) / TILE;
        constexpr uint32_t CHUNK = Traits::LANES;

        #pragma clang loop unroll(disable)
        for (uint32_t base = 0u; base < nRows; base += CHUNK) {
            const uint32_t curC = ((nRows - base) < CHUNK) ? (nRows - base) : CHUNK;
            LoadReal(offCol, colGm, rStart + base, curC);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            bool useMul = false;
            __ubuf__ BrcbType *pBrcSrc = reinterpret_cast<__ubuf__ BrcbType *>(offCol);
            if (!colRev) {
                useMul = ComputeChunkInvSafe<T>(offCol, offColInv, offMin, curC);
                if (useMul) pBrcSrc = reinterpret_cast<__ubuf__ BrcbType *>(offColInv);
            }
            vbrcb(reinterpret_cast<__ubuf__ BrcbType *>(offBrc), pBrcSrc, 1, 8, static_cast<uint8_t>((curC + 7u) >> 3u));
            pipe_barrier(PIPE_V);

            const uint32_t rowB = outM << Traits::ESZ_SHIFT;
            const bool canPack = ((outM & Traits::LANE_MASK) == 0u) && (rowB <= 16384u);
            if (canPack) {
                const uint32_t packR = ((32768u / rowB) < CHUNK) ? (32768u / rowB) : CHUNK;
                const uint16_t rowBlks = static_cast<uint16_t>(rowB >> 5u);
                const uint8_t  rowReps = static_cast<uint8_t>(outM >> Traits::LANE_SHIFT);
                const uint32_t numB = (curC + packR - 1u) / packR;
                __gm__ T *mg = reinterpret_cast<__gm__ T *>(matGm);
                __gm__ T *og = reinterpret_cast<__gm__ T *>(out);
                const uint32_t b0 = (curC < packR) ? curC : packR;
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offIn[0]),
                                mg + static_cast<uint64_t>(rStart + base) * outM,
                                0, 1, static_cast<uint16_t>(b0 * rowBlks), 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, ev[0]);
                #pragma clang loop unroll(disable)
                for (uint32_t bi = 0u; bi < numB; ++bi) {
                    const uint32_t s = bi & 1u, ns = s ^ 1u;
                    const uint32_t rowOff = bi * packR;
                    const uint32_t b = ((curC - rowOff) < packR) ? (curC - rowOff) : packR;
                    if (bi + 1u < numB) {
                        if (bi >= 1u) wait_flag(PIPE_V, PIPE_MTE2, ev[ns]);
                        const uint32_t nRowOff = rowOff + packR;
                        const uint32_t nb = ((curC - nRowOff) < packR) ? (curC - nRowOff) : packR;
                        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offIn[ns]),
                                        mg + static_cast<uint64_t>(rStart + base + nRowOff) * outM,
                                        0, 1, static_cast<uint16_t>(nb * rowBlks), 0, 0);
                        set_flag(PIPE_MTE2, PIPE_V, ev[ns]);
                    }
                    wait_flag(PIPE_MTE2, PIPE_V, ev[s]);
                    if (bi >= 2u) wait_flag(PIPE_MTE3, PIPE_V, ev[s]);
                    __ubuf__ T *pIn = reinterpret_cast<__ubuf__ T *>(offIn[s]);
                    __ubuf__ T *pO  = reinterpret_cast<__ubuf__ T *>(offOut[s]);
                    #pragma clang loop unroll(disable)
                    for (uint32_t k = 0u; k < b; ++k) {
                        __ubuf__ T *pInk = pIn + static_cast<uint64_t>(k) * outM;
                        __ubuf__ T *pOk  = pO  + static_cast<uint64_t>(k) * outM;
                        __ubuf__ T *pSc  = pBrcT + (rowOff + k) * Traits::BLK_ELEMS;
                        if (useMul) {
                            vmul(pOk, pInk, pSc, rowReps, 1, 1, 0, 8, 8, 0);
                        } else if (!colRev) {
                            vdiv(pOk, pInk, pSc, rowReps, 1, 1, 0, 8, 8, 0);
                        } else {
                            vdiv(pOk, pSc, pInk, rowReps, 1, 0, 1, 8, 0, 8);
                        }
                    }
                    set_flag(PIPE_V, PIPE_MTE3, ev[s]);
                    if (bi + 2u < numB) set_flag(PIPE_V, PIPE_MTE2, ev[s]);
                    wait_flag(PIPE_V, PIPE_MTE3, ev[s]);
                    copy_ubuf_to_gm(og + static_cast<uint64_t>(rStart + base + rowOff) * outM,
                                    pO, 0, 1, static_cast<uint16_t>(b * rowBlks), 0, 0);
                    if (bi + 2u < numB) set_flag(PIPE_MTE3, PIPE_V, ev[s]);
                }
            } else {
                const uint32_t totalSteps = curC * colTiles;
                const uint32_t cur0 = (outM < TILE) ? outM : TILE;
                LoadReal(offIn[0], matGm, static_cast<uint64_t>(rStart + base) * outM, cur0);
                set_flag(PIPE_MTE2, PIPE_V, ev[0]);

                uint32_t j = 0u, ct = 0u;
                #pragma clang loop unroll(disable)
                for (uint32_t st = 0u; st < totalSteps; ++st) {
                    const uint32_t s = st & 1u, ns = s ^ 1u;
                    const uint32_t col0 = ct * TILE;
                    const uint32_t cur = ((outM - col0) < TILE) ? (outM - col0) : TILE;
                    const uint8_t reps = static_cast<uint8_t>((cur + Traits::LANE_MASK) >> Traits::LANE_SHIFT);
                    if (st + 1u < totalSteps) {
                        if (st >= 1u) wait_flag(PIPE_V, PIPE_MTE2, ev[ns]);
                        const uint32_t nct = (ct + 1u < colTiles) ? (ct + 1u) : 0u;
                        const uint32_t nj  = (ct + 1u < colTiles) ? j : (j + 1u);
                        const uint32_t ncol0 = nct * TILE;
                        const uint32_t ncur = ((outM - ncol0) < TILE) ? (outM - ncol0) : TILE;
                        LoadReal(offIn[ns], matGm, static_cast<uint64_t>(rStart + base + nj) * outM + ncol0, ncur);
                        set_flag(PIPE_MTE2, PIPE_V, ev[ns]);
                    }
                    wait_flag(PIPE_MTE2, PIPE_V, ev[s]);
                    if (st >= 2u) wait_flag(PIPE_MTE3, PIPE_V, ev[s]);
                    __ubuf__ T *pIn = reinterpret_cast<__ubuf__ T *>(offIn[s]);
                    __ubuf__ T *pO  = reinterpret_cast<__ubuf__ T *>(offOut[s]);
                    __ubuf__ T *pSc = pBrcT + j * Traits::BLK_ELEMS;
                    if (useMul) {
                        vmul(pO, pIn, pSc, reps, 1, 1, 0, 8, 8, 0);
                    } else if (!colRev) {
                        vdiv(pO, pIn, pSc, reps, 1, 1, 0, 8, 8, 0);
                    } else {
                        vdiv(pO, pSc, pIn, reps, 1, 0, 1, 8, 0, 8);
                    }
                    set_flag(PIPE_V, PIPE_MTE3, ev[s]);
                    if (st + 2u < totalSteps) set_flag(PIPE_V, PIPE_MTE2, ev[s]);
                    wait_flag(PIPE_V, PIPE_MTE3, ev[s]);
                    StoreReal(out, static_cast<uint64_t>(rStart + base + j) * outM + col0, offOut[s], cur);
                    if (st + 2u < totalSteps) set_flag(PIPE_MTE3, PIPE_V, ev[s]);
                    if (++ct == colTiles) { ct = 0u; ++j; }
                }
            }
            if (base + CHUNK < nRows) {
                pipe_barrier(PIPE_ALL);
            }
        }
    }
};

// KEY 4: General tiny broadcast kernel
__aicore__ inline void RunBcastGenReal(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
    const __gm__ uint32_t *tp = reinterpret_cast<const __gm__ uint32_t *>(tilingAddr);
    if ((tp[7] & 0xfu) != 0u) {
        TinyGeneralDivKernel<RealT> tinyKernel;
        tinyKernel.Init(dividend, divisor, out, tilingAddr);
        tinyKernel.Process();
    }
}

// KEY 6: General multi-core streaming & fallback kernel
// Dispatches generalized multi-core 1D SAME/SCALAR, packed BCAST_OUTER, packed BCAST_COL, and huge-M 2D fallback.
__aicore__ inline void RunGenStreamReal(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
    const __gm__ uint32_t *tp = reinterpret_cast<const __gm__ uint32_t *>(tilingAddr);
    const uint32_t p7 = tp[7];
    const uint32_t mode = p7 & 0xfu;
    if (mode == GEN_BCAST_OUTER) {
        const uint32_t M = tp[0], q = tp[1], r = tp[2], side = tp[3];
        const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t nRows = q + (bid < r ? 1u : 0u);
        if (nRows == 0u) return;
        const uint64_t rStart = static_cast<uint64_t>(bid) * q + (bid < r ? bid : r);
        BcastOuterStreamKernel<RealT>::Execute(dividend, divisor, out, M, nRows, rStart, side == SIDE_DIVIDEND);
        return;
    }
    if (mode >= GEN_CONTIG_SAME) {
        ContigStreamRealKernel<RealT>::Execute(dividend, divisor, out, tilingAddr, mode);
        return;
    }
    const uint32_t outN = tp[0], outM = tp[1], n0 = tp[2], m0 = tp[3], n1 = tp[4], m1 = tp[5];
    if (outN == 0u || outM == 0u) return;
    const uint32_t q = tp[6], r = p7 >> 4u;
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t nRows = q + (bid < r ? 1u : 0u);
    if (nRows == 0u) return;
    const uint32_t rStart = bid * q + (bid < r ? bid : r);
    if (n0 == outN && n1 == outN && ((m0 == outM && m1 == 1u) || (m0 == 1u && m1 == outM))) {
        BcastColStreamKernel<RealT>::Execute(dividend, divisor, out, outM, rStart, nRows, (m0 == 1u));
        return;
    }
    const uint32_t rEnd = rStart + nRows;
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    constexpr uint32_t TILE = IS_F16 ? 16384u : 8192u;
    constexpr uint32_t BUF_B = TILE * ESZ;
    for (uint32_t rr = rStart; rr < rEnd; ++rr) {
        const uint64_t r0 = (n0 == 1u) ? 0ull : static_cast<uint64_t>(rr);
        const uint64_t r1 = (n1 == 1u) ? 0ull : static_cast<uint64_t>(rr);
        RealT sv0 = static_cast<RealT>(0), sv1 = static_cast<RealT>(1);
        if (m0 == 1u) {
            LoadReal(32ull, dividend, r0, 1u);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            sv0 = *reinterpret_cast<__ubuf__ RealT *>(32ull);
        }
        if (m1 == 1u) {
            LoadReal(32ull, divisor, r1, 1u);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            sv1 = *reinterpret_cast<__ubuf__ RealT *>(32ull);
        }
        for (uint32_t col0 = 0u; col0 < outM; col0 += TILE) {
            const uint32_t cur = ((outM - col0) < TILE) ? (outM - col0) : TILE;
            const uint8_t reps = static_cast<uint8_t>((cur + LANE_MASK) >> LANE_SHIFT);
            if (m0 != 1u) LoadReal(64ull, dividend, r0 * m0 + col0, cur);
            if (m1 != 1u) LoadReal(64ull + BUF_B, divisor, r1 * m1 + col0, cur);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if (m0 == 1u) vector_dup(reinterpret_cast<__ubuf__ RealT *>(64ull), sv0, reps, 1, 1, 8, 0);
            if (m1 == 1u) vector_dup(reinterpret_cast<__ubuf__ RealT *>(64ull + BUF_B), sv1, reps, 1, 1, 8, 0);
            if (m0 == 1u || m1 == 1u) pipe_barrier(PIPE_V);
            vdiv(reinterpret_cast<__ubuf__ RealT *>(64ull), reinterpret_cast<__ubuf__ RealT *>(64ull),
                 reinterpret_cast<__ubuf__ RealT *>(64ull + BUF_B), reps, 1, 1, 1, 8, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            StoreReal(out, static_cast<uint64_t>(rr) * outM + col0, 64ull, cur);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
}

#else  // ORIG_DTYPE_DIVIDEND == DT_COMPLEX64 (6-Key Page-0 Tiny + Outer + D=3 Row + Contig + Gen!)

#ifndef C64_OUTER_MAX_BURST
#define C64_OUTER_MAX_BURST 57344u
#endif
#ifndef C64_OUTER_VAXPY
#define C64_OUTER_VAXPY 1
#endif
#ifndef C64_OUTER_USE_VMULS
#define C64_OUTER_USE_VMULS 1
#endif
#ifndef C64_ROW_STAGGER
#define C64_ROW_STAGGER 256u
#endif
#ifndef C64_ROW_FLT_STAGGER
#define C64_ROW_FLT_STAGGER 256u
#endif
#ifndef C64_ROW_D2
#define C64_ROW_D2 0
#endif
#ifndef C64_USE_VGATHER
#define C64_USE_VGATHER 0
#endif
#ifndef C64_ROW_GEN_TWO_VDIV
#define C64_ROW_GEN_TWO_VDIV 1
#endif
#ifndef C64_PRECOMP_4OP
#define C64_PRECOMP_4OP 1
#endif
#ifndef C64_ROW_DVD_MODE
#define C64_ROW_DVD_MODE 0
#endif
#ifndef C64_PRELOAD_B1
#define C64_PRELOAD_B1 4u
#endif
#ifndef C64_PRELOAD_B2
#define C64_PRELOAD_B2 8u
#endif
#ifndef C64_PRELOAD_B3
#define C64_PRELOAD_B3 8u
#endif

__aicore__ inline void LoadC64(uint64_t ubOff, GM_ADDR gm, uint64_t elemOff, uint32_t cnt) {
    if (((elemOff & 3ull) == 0ull) && ((cnt & 3u) == 0u)) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(ubOff),
                        reinterpret_cast<__gm__ void *>(reinterpret_cast<uint64_t>(gm) + (elemOff << 3u)),
                        0, 1, static_cast<uint16_t>(cnt >> 2u), 0, 0);
    } else {
        RawLoadB32(ubOff, gm, elemOff << 3u, cnt << 3u);
    }
}

__aicore__ inline void StoreC64(GM_ADDR gm, uint64_t elemOff, uint64_t ubOff, uint32_t cnt) {
    if (((elemOff & 3ull) == 0ull) && ((cnt & 3u) == 0u)) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(reinterpret_cast<uint64_t>(gm) + (elemOff << 3u)),
                        reinterpret_cast<__ubuf__ void *>(ubOff),
                        0, 1, static_cast<uint16_t>(cnt >> 2u), 0, 0);
    } else {
        RawStoreB32(gm, elemOff << 3u, ubOff, cnt << 3u);
    }
}

__aicore__ inline void LoadPairC64(uint32_t uxOff, uint32_t uyOff,
                                   __gm__ float *xg, __gm__ float *yg, uint16_t blks, bool swapXY) {
#if STAGGER_XY_C64
    if (swapXY) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(uyOff)), yg, 0, 1, blks, 0, 0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(uxOff)), xg, 0, 1, blks, 0, 0);
        return;
    }
#else
    (void)swapXY;
#endif
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(uxOff)), xg, 0, 1, blks, 0, 0);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(uyOff)), yg, 0, 1, blks, 0, 0);
}

__aicore__ inline void FillDeintVA(uint64_t d0[8], uint64_t d1[8], uint64_t s0[8], uint64_t s1[8],
                                   uint64_t dstAOff, uint64_t dstBOff, uint64_t srcXOff) {
    d0[0] = dstAOff + 0u;   d0[1] = dstAOff + 32u;  d0[2] = dstBOff + 0u;   d0[3] = dstBOff + 32u;
    d0[4] = dstAOff + 64u;  d0[5] = dstAOff + 96u;  d0[6] = dstBOff + 64u;  d0[7] = dstBOff + 96u;
    d1[0] = dstAOff + 128u; d1[1] = dstAOff + 160u; d1[2] = dstBOff + 128u; d1[3] = dstBOff + 160u;
    d1[4] = dstAOff + 192u; d1[5] = dstAOff + 224u; d1[6] = dstBOff + 192u; d1[7] = dstBOff + 224u;
    s0[0] = srcXOff + 0u;   s0[1] = srcXOff + 32u;  s0[2] = srcXOff + 64u;  s0[3] = srcXOff + 96u;
    s0[4] = srcXOff + 128u; s0[5] = srcXOff + 160u; s0[6] = srcXOff + 192u; s0[7] = srcXOff + 224u;
    s1[0] = srcXOff + 256u; s1[1] = srcXOff + 288u; s1[2] = srcXOff + 320u; s1[3] = srcXOff + 352u;
    s1[4] = srcXOff + 384u; s1[5] = srcXOff + 416u; s1[6] = srcXOff + 448u; s1[7] = srcXOff + 480u;
}

__aicore__ inline void FillReintVA(uint64_t d0[8], uint64_t d1[8], uint64_t s0[8], uint64_t s1[8],
                                   uint64_t dstOutOff, uint64_t srcReOff, uint64_t srcImOff) {
    d0[0] = dstOutOff + 0u * 32u;  d0[1] = dstOutOff + 8u * 32u;
    d0[2] = dstOutOff + 1u * 32u;  d0[3] = dstOutOff + 9u * 32u;
    d0[4] = dstOutOff + 2u * 32u;  d0[5] = dstOutOff + 10u * 32u;
    d0[6] = dstOutOff + 3u * 32u;  d0[7] = dstOutOff + 11u * 32u;
    d1[0] = dstOutOff + 4u * 32u;  d1[1] = dstOutOff + 12u * 32u;
    d1[2] = dstOutOff + 5u * 32u;  d1[3] = dstOutOff + 13u * 32u;
    d1[4] = dstOutOff + 6u * 32u;  d1[5] = dstOutOff + 14u * 32u;
    d1[6] = dstOutOff + 7u * 32u;  d1[7] = dstOutOff + 15u * 32u;
    s0[0] = srcReOff + 0u;   s0[1] = srcImOff + 0u;   s0[2] = srcReOff + 64u;  s0[3] = srcImOff + 64u;
    s0[4] = srcReOff + 128u; s0[5] = srcImOff + 128u; s0[6] = srcReOff + 192u; s0[7] = srcImOff + 192u;
    s1[0] = srcReOff + 32u;  s1[1] = srcImOff + 32u;  s1[2] = srcReOff + 96u;  s1[3] = srcImOff + 96u;
    s1[4] = srcReOff + 160u; s1[5] = srcImOff + 160u; s1[6] = srcReOff + 224u; s1[7] = srcImOff + 224u;
}

__aicore__ inline void InlineDeintC64(uint64_t dstAOff, uint64_t dstBOff, uint64_t srcXOff, uint8_t rep) {
    uint64_t d0[8], d1[8], s0[8], s1[8];
    FillDeintVA(d0, d1, s0, s1, dstAOff, dstBOff, srcXOff);
    set_va_reg_sb(VA0, d0); set_va_reg_sb(VA1, d1); set_va_reg_sb(VA2, s0); set_va_reg_sb(VA3, s1);
    if (rep == 1u) scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
    else           scatter_vnchwconv_b32(VA0, VA2, rep, 8, 16);
}

__aicore__ inline void InlineReintC64(uint64_t dstOutOff, uint64_t srcReOff, uint64_t srcImOff, uint8_t rep) {
    uint64_t d0[8], d1[8], s0[8], s1[8];
    FillReintVA(d0, d1, s0, s1, dstOutOff, srcReOff, srcImOff);
    set_va_reg_sb(VA0, d0); set_va_reg_sb(VA1, d1); set_va_reg_sb(VA2, s0); set_va_reg_sb(VA3, s1);
    if (rep == 1u) scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
    else           scatter_vnchwconv_b32(VA0, VA2, rep, 16, 8);
}

__attribute__((noinline)) __aicore__ void DeinterleaveC64(uint64_t dstAOff, uint64_t dstBOff, uint64_t srcXOff, uint32_t nPad) {
    InlineDeintC64(dstAOff, dstBOff, srcXOff, static_cast<uint8_t>(nPad >> 6u));
}

__attribute__((noinline)) __aicore__ void ReinterleaveC64(uint64_t dstOutOff, uint64_t srcReOff, uint64_t srcImOff, uint32_t nPad) {
    InlineReintC64(dstOutOff, srcReOff, srcImOff, static_cast<uint8_t>(nPad >> 6u));
}

__attribute__((noinline)) __aicore__ void ComputeC64Lean4Bar(__ubuf__ float *pA, __ubuf__ float *pB,
                                          __ubuf__ float *pC, __ubuf__ float *pD,
                                          __ubuf__ float *pT1, __ubuf__ float *pT2,
                                          __ubuf__ float *pOne256, uint8_t reps) {
    vmul(pT1, pA, pC, reps, 1, 1, 1, 8, 8, 8);
    vmul(pT2, pB, pC, reps, 1, 1, 1, 8, 8, 8);
    vmul(pA,  pA, pD, reps, 1, 1, 1, 8, 8, 8);
    vmul(pC,  pC, pC, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(pC,  pD, pD, reps, 1, 1, 1, 8, 8, 8);
    vmla(pT1, pB, pD, reps, 1, 1, 1, 8, 8, 8);
    vsub(pT2, pT2, pA, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(pA, pOne256, pC, reps, 1, 1, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    vmul(pT1, pT1, pA, reps, 1, 1, 1, 8, 8, 8);
    vmul(pT2, pT2, pA, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void ComputeC64Lean4BarToBD(__ubuf__ float *pA, __ubuf__ float *pB,
                                              __ubuf__ float *pC, __ubuf__ float *pD,
                                              __ubuf__ float *pT1, __ubuf__ float *pT2,
                                              __ubuf__ float *pConst256, uint8_t reps) {
    vmul(pT1, pA, pC, reps, 1, 1, 1, 8, 8, 8);
    vmul(pT2, pB, pC, reps, 1, 1, 1, 8, 8, 8);
    vmul(pA,  pA, pD, reps, 1, 1, 1, 8, 8, 8);
    vmul(pC,  pC, pC, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(pC,  pD, pD, reps, 1, 1, 1, 8, 8, 8);
    vsub(pT2, pT2, pA, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(pA, pConst256, pC, reps, 1, 1, 1, 8, 0, 8);
    vmla(pT1, pB, pD, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(pB, pT1, pA, reps, 1, 1, 1, 8, 8, 8);
    vmul(pD, pT2, pA, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

#ifndef C64_ARCH
#define C64_ARCH 35
#endif
#ifndef C64_O_OFF
#define C64_O_OFF 0u
#endif

#ifndef C64_BID_PERM
#define C64_BID_PERM 0
#endif

__aicore__ inline void ComputeC64_5BufToBA(__ubuf__ float *pA, __ubuf__ float *pB,
                                           __ubuf__ float *pC, __ubuf__ float *pD,
                                           __ubuf__ float *pT1, __ubuf__ float *pOne256, uint8_t reps) {
    vmul(pT1, pA, pC, reps, 1, 1, 1, 8, 8, 8);
    vmul(pA,  pA, pD, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(pT1, pB, pD, reps, 1, 1, 1, 8, 8, 8);
    vmul(pB,  pB, pC, reps, 1, 1, 1, 8, 8, 8);
    vmul(pC,  pC, pC, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(pC,  pD, pD, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(pD, pOne256, pC, reps, 1, 1, 1, 8, 0, 8);
    vsub(pB, pB, pA, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(pA, pB,  pD, reps, 1, 1, 1, 8, 8, 8);
    vmul(pB, pT1, pD, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void SetDeintSrcVAReg(uint64_t base) {
    uint64_t s0[8] = {base+0u, base+32u, base+64u, base+96u, base+128u, base+160u, base+192u, base+224u};
    uint64_t s1[8] = {base+256u, base+288u, base+320u, base+352u, base+384u, base+416u, base+448u, base+480u};
    set_va_reg_sb(VA2, s0);
    set_va_reg_sb(VA3, s1);
}

__aicore__ inline void SetReintDstVAReg(uint64_t base) {
    uint64_t d0[8] = {base+0u*32u, base+8u*32u, base+1u*32u, base+9u*32u, base+2u*32u, base+10u*32u, base+3u*32u, base+11u*32u};
    uint64_t d1[8] = {base+4u*32u, base+12u*32u, base+5u*32u, base+13u*32u, base+6u*32u, base+14u*32u, base+7u*32u, base+15u*32u};
    set_va_reg_sb(VA2, d0);
    set_va_reg_sb(VA3, d1);
}

// 3-barrier 2-vdiv complex reciprocal: (c, d) -> (c/(c^2+d^2), d/(c^2+d^2)), ZERO pOne/vector_dup!
__aicore__ inline void PrecomputeC64Inv2Div(__ubuf__ float *pC, __ubuf__ float *pD,
                                            __ubuf__ float *pT1, uint8_t reps) {
    vmul(pT1, pC, pC, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(pT1, pD, pD, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(pC, pC, pT1, reps, 1, 1, 1, 8, 8, 8);
    vdiv(pD, pD, pT1, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void PrecomputeC64InvRaw(__ubuf__ float *pC, __ubuf__ float *pD,
                                           __ubuf__ float *pT1, __ubuf__ float *pT2,
                                           __ubuf__ float *pOne256, uint8_t reps) {
    vmul(pT1, pC, pC, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(pT1, pD, pD, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(pT2, pOne256, pT1, reps, 1, 1, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    vmul(pC, pC, pT2, reps, 1, 1, 1, 8, 8, 8);
    vmul(pD, pD, pT2, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

// 2-barrier precomputed complex multiply: (a + bi) * (cHat - dHat*i) -> Re=pT1, Im=pT2 (destroys pA!)
__aicore__ inline void ComputeC64PrecompNoT3(__ubuf__ float *pA, __ubuf__ float *pB,
                                             __ubuf__ float *pCHat, __ubuf__ float *pDHat,
                                             __ubuf__ float *pT1, __ubuf__ float *pT2, uint8_t reps) {
    vmul(pT1, pA, pCHat, reps, 1, 1, 1, 8, 8, 8);
    vmul(pT2, pB, pCHat, reps, 1, 1, 1, 8, 8, 8);
    vmul(pA,  pA, pDHat, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(pT1, pB, pDHat, reps, 1, 1, 1, 8, 8, 8);
    vsub(pT2, pT2, pA,   reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

// Build 8KB pair-swap byte-offset LUT [4, 0, 12, 8, ..., 8188, 8184] for vgather (2048 floats = 32 reps)
__aicore__ inline void BuildPairSwapIdx(uint64_t idxOff) {
    __ubuf__ uint32_t *pU32 = reinterpret_cast<__ubuf__ uint32_t *>(idxOff);
    for (uint32_t i = 0u; i < 32u; ++i) {
        pU32[i << 1u]        = (i << 3u) + 4u;
        pU32[(i << 1u) + 1u] = (i << 3u);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    __ubuf__ int32_t *pI32 = reinterpret_cast<__ubuf__ int32_t *>(idxOff);
    vadds(pI32 +   64u, pI32,  256,  1u, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vadds(pI32 +  128u, pI32,  512,  2u, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vadds(pI32 +  256u, pI32, 1024,  4u, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vadds(pI32 +  512u, pI32, 2048,  8u, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vadds(pI32 + 1024u, pI32, 4096, 16u, 1, 1, 8, 8); pipe_barrier(PIPE_V);
}

// Bit-exact masked tail merge using uint16_t vor (zero NaN/OOB-canary alteration!)
__aicore__ inline void MergeTailBlockBitExact(uint64_t lastDstOff, uint64_t tailSrcOff, uint32_t tailB) {
    const uint32_t tailU16 = tailB >> 1u; // 4, 8, or 12 for C64 (8B elements)
    const uint64_t keepMask = ((1ull << (16u - tailU16)) - 1ull) << tailU16;
    set_vector_mask(0ull, keepMask);
    __ubuf__ uint16_t *pLast = reinterpret_cast<__ubuf__ uint16_t *>(lastDstOff);
    __ubuf__ uint16_t *pTail = reinterpret_cast<__ubuf__ uint16_t *>(tailSrcOff);
    vor(pLast, pTail, pTail, 1, 1, 1, 1, 8, 8, 8);
}

// 2-barrier 4-op precomputed complex multiply using pNegD = -dHat: (a + bi)*(cHat - dHat*i) -> Re=pT1, Im=pT2!
__aicore__ inline void ComputeC64Precomp4Op(__ubuf__ float *pA, __ubuf__ float *pB,
                                            __ubuf__ float *pCHat, __ubuf__ float *pDHat,
                                            __ubuf__ float *pNegD,
                                            __ubuf__ float *pT1, __ubuf__ float *pT2, uint8_t reps) {
#if C64_PRECOMP_4OP
    vmul(pT1, pA, pCHat, reps, 1, 1, 1, 8, 8, 8);
    vmul(pT2, pB, pCHat, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(pT1, pB, pDHat, reps, 1, 1, 1, 8, 8, 8);
    vmla(pT2, pA, pNegD, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
#else
    (void)pNegD;
    ComputeC64PrecompNoT3(pA, pB, pCHat, pDHat, pT1, pT2, reps);
#endif
}

// 4-barrier 9-op (1 vdiv + 2 vmlas overlapped!) OR 3-barrier 8-op complex division with 4-quadrant bank-free layout!
// Quadrant map: pC=0, pD=128, pA=256, pB=384, pNegA=256, pT1=0, pT2=384, pT3=256, pOne=128!
__aicore__ inline void ComputeC64DivByStream8Op(__ubuf__ float *pA, __ubuf__ float *pB, __ubuf__ float *pNegA,
                                                __ubuf__ float *pC, __ubuf__ float *pD,
                                                __ubuf__ float *pT1, __ubuf__ float *pT2, __ubuf__ float *pT3,
                                                __ubuf__ float *pOne256, uint8_t reps) {
    (void)pOne256;
    __ubuf__ float *pBC = (pT3 != nullptr) ? pT3 : pB;
    vmul(pT1, pA,  pC, reps, 1, 1, 1, 8, 8, 8);
    vmul(pT2, pBC, pC, reps, 1, 1, 1, 8, 8, 8);
    vmul(pC,  pC, pC, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
#if C64_ROW_GEN_TWO_VDIV
    vmla(pT1, pB,    pD, reps, 1, 1, 1, 8, 8, 8);
    vmla(pT2, pNegA, pD, reps, 1, 1, 1, 8, 8, 8);
    vmla(pC,  pD,    pD, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(pT1, pT1, pC, reps, 1, 1, 1, 8, 8, 8);
    vdiv(pT2, pT2, pC, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
#else
    vmla(pC,  pD,    pD, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(pT3, pOne256, pC, reps, 1, 1, 1, 8, 0, 8);
    vmla(pT1, pB,      pD, reps, 1, 1, 1, 8, 8, 8);
    vmla(pT2, pNegA,   pD, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(pT1, pT1, pT3, reps, 1, 1, 1, 8, 8, 8);
    vmul(pT2, pT2, pT3, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
#endif
}

// 8-op (2-vdiv) or 9-op (overlapped 1-vdiv+2-vmul) in-place complex division writing (oRe, oIm) back to (pC, pD)
__aicore__ inline void ComputeC64DivByStreamInPlace(__ubuf__ float *pA, __ubuf__ float *pB, __ubuf__ float *pNegA,
                                                    __ubuf__ float *pC, __ubuf__ float *pD,
                                                    __ubuf__ float *pT1, __ubuf__ float *pT2,
                                                    __ubuf__ float *pOne256, uint8_t reps) {
    (void)pOne256;
    vmul(pT1, pA, pC, reps, 1, 1, 1, 8, 8, 8);
    vmul(pT2, pB, pC, reps, 1, 1, 1, 8, 8, 8);
    vmul(pC,  pC, pC, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
#if C64_ROW_DVD_MODE == 1
    vmla(pC, pD, pD, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(pC,  pOne256, pC, reps, 1, 1, 1, 8, 0, 8);
    vmla(pT1, pB,      pD, reps, 1, 1, 1, 8, 8, 8);
    vmla(pT2, pNegA,   pD, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(pD, pT2, pC, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(pC, pT1, pC, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
#else
    vmla(pT1, pB,    pD, reps, 1, 1, 1, 8, 8, 8);
    vmla(pT2, pNegA, pD, reps, 1, 1, 1, 8, 8, 8);
    vmla(pC,  pD,    pD, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(pD, pT2, pC, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(pC, pT1, pC, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
#endif
}

// KEY 0: Tiny Scalar Dividend C64 ([1,1]/[N,M], 1 <= cnt <= 1024)
// Inline Deint/Reint (zero out-of-page call) + MTE2->S overlapped behind Deint + 8-op scalar vmuls/vaxpy + 2-vdiv (3 barriers, zero pOne/vbrcb)!
class TinyScalarDivC64Kernel {
public:
    static constexpr uint64_t OFF_Y    = 0ull;       // <= 8KB (%512==0)
    static constexpr uint64_t OFF_C    = 8192ull;    // <= 4KB (%512==0)
    static constexpr uint64_t OFF_D    = 12544ull;   // <= 4KB (%512==256, |0-256|=256!)
    static constexpr uint64_t OFF_T1   = 16768ull;   // <= 4KB (%512==128)
    static constexpr uint64_t OFF_T2   = 21120ull;   // <= 4KB (%512==384, |128-384|=256!)
    static constexpr uint64_t OFF_SC   = 25600ull;   // 32B    (%512==0)
    static constexpr uint64_t OFF_TAIL = 25856ull;   // 32B    (%512==256) -> 25.3KB total!

    __aicore__ inline void Init(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
        out_ = out;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(OFF_SC), reinterpret_cast<__gm__ void *>(dividend), 0, 1, 1, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        const uint32_t p0 = *reinterpret_cast<const __gm__ uint32_t *>(tilingAddr);
        bytes_ = p0 & 0x3fffu;
        blks_  = static_cast<uint16_t>((p0 >> 14u) & 0x3ffu);
        reps_  = static_cast<uint8_t>((p0 >> 24u) & 0x3fu);
        tailB_ = bytes_ & 31u;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(OFF_Y), reinterpret_cast<__gm__ void *>(divisor), 0, 1, blks_, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        if (tailB_ != 0u) {
            const uint64_t lastOff = static_cast<uint64_t>(blks_ - 1u) << 5u;
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(OFF_TAIL),
                            reinterpret_cast<__gm__ void *>(reinterpret_cast<uint64_t>(out_) + lastOff), 0, 1, 1, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        }
    }

    __aicore__ inline void Process() {
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        __ubuf__ float *pC  = reinterpret_cast<__ubuf__ float *>(OFF_C);
        __ubuf__ float *pD  = reinterpret_cast<__ubuf__ float *>(OFF_D);
        __ubuf__ float *pT1 = reinterpret_cast<__ubuf__ float *>(OFF_T1);
        __ubuf__ float *pT2 = reinterpret_cast<__ubuf__ float *>(OFF_T2);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        InlineDeintC64(OFF_C, OFF_D, OFF_Y, reps_);
        pipe_barrier(PIPE_V);

        // Read scalar (a, b) after queueing Deint -> zero scalar stall!
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        __ubuf__ float *pSc = reinterpret_cast<__ubuf__ float *>(OFF_SC);
        float a = pSc[0];
        float b = pSc[1];
        float negA = -a;

        vmuls(pT1, pC, a, reps_, 1, 1, 8, 8);
        vmuls(pT2, pC, b, reps_, 1, 1, 8, 8);
        vmul(pC, pC, pC, reps_, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vaxpy(pT1, pD, b,    reps_, 1, 1, 8, 8);
        vaxpy(pT2, pD, negA, reps_, 1, 1, 8, 8);
        vmla(pC, pD, pD, reps_, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vdiv(pT1, pT1, pC, reps_, 1, 1, 1, 8, 8, 8);
        vdiv(pT2, pT2, pC, reps_, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        InlineReintC64(OFF_Y, OFF_T1, OFF_T2, reps_);
        if (tailB_ != 0u) {
            pipe_barrier(PIPE_V);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            MergeTailBlockBitExact(OFF_Y + (static_cast<uint64_t>(blks_ - 1u) << 5u), OFF_TAIL, tailB_);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(out_), reinterpret_cast<__ubuf__ void *>(OFF_Y), 0, 1, blks_, 0, 0);
    }

private:
    GM_ADDR out_;
    uint32_t bytes_;
    uint32_t tailB_;
    uint16_t blks_;
    uint8_t reps_;
};

template <uint64_t DST_OUT_OFF, uint64_t TMP_OFF, uint64_t SRC_RE_OFF, uint64_t SRC_IM_OFF>
__aicore__ inline void LinearReinterleaveC64ReuseVA(uint8_t rep) {
    const uint16_t d8  = (rep == 1u) ? 0u : 8u;
    const uint16_t d16 = (rep == 1u) ? 0u : 16u;
    uint64_t d0[8], d1[8], s0[8], s1[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        s0[i] = SRC_RE_OFF + i * 32ull;
        s1[i] = SRC_IM_OFF + i * 32ull;
        d0[i] = TMP_OFF    + i * 32ull;
        d1[i] = TMP_OFF    + (8u + i) * 32ull;
    }
    set_va_reg_sb(VA0, d0); set_va_reg_sb(VA1, d1); set_va_reg_sb(VA2, s0); set_va_reg_sb(VA3, s1);
    scatter_vnchwconv_b32(VA0, VA2, rep, d16, d8);
    pipe_barrier(PIPE_V);
    // Reuse VA0/VA1 (already pointing to TMP_OFF!) as Pass-2 source -> saves 2 set_va_reg_sb + 16 scalar builds!
    for (uint32_t i = 0u; i < 8u; ++i) {
        d0[i] = DST_OUT_OFF + i * 32ull;
        d1[i] = DST_OUT_OFF + (8u + i) * 32ull;
    }
    set_va_reg_sb(VA2, d0); set_va_reg_sb(VA3, d1);
    scatter_vnchwconv_b32(VA2, VA0, rep, d16, d16);
}

// KEY 1: Tiny Col Divisor C64 ([N,M]/[N,1], N<=8, M<=16, 1 < cnt <= 128)
// 2-vdiv PrecomputeC64Inv2Div (zero OFF_ONE) + overlapped vreducev2(OFF_A/B) + VA0/VA1-reused LinearReint + bit-exact vor tail store!
class TinyColDivC64Kernel {
public:
    // 256B dual-read paired & 3-way disjoint vreducev2 UB layout (11,296 B < 196,608 B)
    static constexpr uint64_t OFF_DIV     = 0ull;     // 512B  (%512==0,   Q0)
    static constexpr uint64_t OFF_X       = 512ull;   // 1024B (%512==0,   Q0)
    static constexpr uint64_t OFF_C_RAW   = 1792ull;  // 256B  (%512==256, Q2, disjoint from DIV[Q0] & MASK_EV[Q1])
    static constexpr uint64_t OFF_D_RAW   = 2304ull;  // 256B  (%512==256, Q2, disjoint from DIV[Q0] & MASK_OD[Q3])
    static constexpr uint64_t OFF_TMP1    = 2560ull;  // 256B  (%512==0,   Q0, |C_RAW-TMP1|=256 for vdiv)
    static constexpr uint64_t OFF_MASK    = 2944ull;  // 256B  (%512==384, Q3, disjoint from C/D[Q0] & BRC[Q2])
    static constexpr uint64_t OFF_BRC_C   = 3328ull;  // 512B  (%512==256, Q2)
    static constexpr uint64_t OFF_BRC_D   = 4352ull;  // 512B  (%512==256, Q2)
    static constexpr uint64_t OFF_A       = 5376ull;  // 512B  (%512==256, Q2, paired with C/D[Q0])
    static constexpr uint64_t OFF_B       = 5888ull;  // 512B  (%512==256, Q2, paired with C/D[Q0])
    static constexpr uint64_t OFF_C       = 6656ull;  // 512B  (%512==0,   Q0)
    static constexpr uint64_t OFF_D       = 7168ull;  // 512B  (%512==0,   Q0)
    static constexpr uint64_t OFF_T1      = 7808ull;  // 512B  (%512==128, Q1, dst disjoint from {Q0, Q2})
    static constexpr uint64_t OFF_T2      = 8576ull;  // 512B  (%512==384, Q3, |T1-T2|=256 for reinterleave)
    static constexpr uint64_t OFF_MASK_EV = 9344ull;  // 256B  (%512==128, Q1)
    static constexpr uint64_t OFF_MASK_OD = 9600ull;  // 256B  (%512==384, Q3)
    static constexpr uint64_t OFF_TMP_RI  = 10240ull; // 1024B (%512==0,   Q0)
    static constexpr uint64_t OFF_TAIL    = 11264ull; // 32B   (%512==0,   Q0)

    __aicore__ inline void Init(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
        out_ = out;
        const uint64_t pk64 = *reinterpret_cast<const __gm__ uint64_t *>(tilingAddr);
        const uint32_t pk = static_cast<uint32_t>(pk64);
        vmask_    = static_cast<uint32_t>(pk64 >> 32u);
        outBytes_ = pk & 0x7ffu;
        tailB_    = outBytes_ & 31u;
        xBlks_    = static_cast<uint16_t>((pk >> 11u) & 0x3fu);
        const uint16_t divBlks = static_cast<uint16_t>((pk >> 17u) & 3u);
        reps_     = static_cast<uint8_t>((pk >> 19u) & 3u);
        isWide_   = ((pk >> 21u) & 1u) != 0u;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(OFF_DIV), reinterpret_cast<__gm__ void *>(divisor), 0, 1, divBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(OFF_X), reinterpret_cast<__gm__ void *>(dividend), 0, 1, xBlks_, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        if (tailB_ != 0u) {
            const uint64_t lastOff = static_cast<uint64_t>(xBlks_ - 1u) << 5u;
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(OFF_TAIL),
                            reinterpret_cast<__gm__ void *>(reinterpret_cast<uint64_t>(out_) + lastOff), 0, 1, 1, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        }
    }

    __aicore__ inline void Process() {
        uint32_t evM = 0x55555555u, odM = 0xAAAAAAAAu;
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(OFF_MASK_EV), evM, 1, 1, 1, 8, 0);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(OFF_MASK_OD), odM, 1, 1, 1, 8, 0);
        const bool fullBlk = (vmask_ == 0u);
        if (!fullBlk) {
            if (isWide_) {
                vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(OFF_MASK), static_cast<uint16_t>(vmask_), 1, 1, 1, 8, 0);
            } else {
                vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(OFF_MASK), vmask_, 1, 1, 1, 8, 0);
            }
        }
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(OFF_C_RAW), reinterpret_cast<__ubuf__ uint32_t *>(OFF_DIV),
                  reinterpret_cast<__ubuf__ uint32_t *>(OFF_MASK_EV), 1, 1, 0, 8, 1);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(OFF_D_RAW), reinterpret_cast<__ubuf__ uint32_t *>(OFF_DIV),
                  reinterpret_cast<__ubuf__ uint32_t *>(OFF_MASK_OD), 1, 1, 0, 8, 1);
        pipe_barrier(PIPE_V);

        __ubuf__ float *pCF = reinterpret_cast<__ubuf__ float *>(OFF_C_RAW);
        __ubuf__ float *pDF = reinterpret_cast<__ubuf__ float *>(OFF_D_RAW);
        __ubuf__ float *pT1 = reinterpret_cast<__ubuf__ float *>(OFF_TMP1);
        vmul(pT1, pCF, pCF, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(pT1, pDF, pDF, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(pCF, pCF, pT1, 1, 1, 1, 1, 8, 8, 8);
        vdiv(pDF, pDF, pT1, 1, 1, 1, 1, 8, 8, 8);
        // Overlap dividend deinterleave behind 2-vdiv barrier!
        const uint8_t xDeintReps = static_cast<uint8_t>(reps_ << 1u);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(OFF_A), reinterpret_cast<__ubuf__ uint32_t *>(OFF_X),
                  reinterpret_cast<__ubuf__ uint32_t *>(OFF_MASK_EV), xDeintReps, 1, 0, 8, 1);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(OFF_B), reinterpret_cast<__ubuf__ uint32_t *>(OFF_X),
                  reinterpret_cast<__ubuf__ uint32_t *>(OFF_MASK_OD), xDeintReps, 1, 0, 8, 1);
        pipe_barrier(PIPE_V);

        __ubuf__ uint32_t *pCRaw = reinterpret_cast<__ubuf__ uint32_t *>(OFF_C_RAW);
        __ubuf__ uint32_t *pDRaw = reinterpret_cast<__ubuf__ uint32_t *>(OFF_D_RAW);
        __ubuf__ uint32_t *pBrcC = reinterpret_cast<__ubuf__ uint32_t *>(OFF_BRC_C);
        __ubuf__ uint32_t *pBrcD = reinterpret_cast<__ubuf__ uint32_t *>(OFF_BRC_D);
        if (isWide_) {
            vbrcb(pBrcC,      pCRaw, 2, 16, 1);
            vbrcb(pBrcC + 8u, pCRaw, 2, 16, 1);
            vbrcb(pBrcD,      pDRaw, 2, 16, 1);
            vbrcb(pBrcD + 8u, pDRaw, 2, 16, 1);
        } else {
            vbrcb(pBrcC, pCRaw, 1, 8, 1);
            vbrcb(pBrcD, pDRaw, 1, 8, 1);
        }
        pipe_barrier(PIPE_V);

        __ubuf__ float *pC = reinterpret_cast<__ubuf__ float *>(fullBlk ? OFF_BRC_C : OFF_C);
        __ubuf__ float *pD = reinterpret_cast<__ubuf__ float *>(fullBlk ? OFF_BRC_D : OFF_D);
        if (!fullBlk) {
            const uint8_t rReps = isWide_ ? 2u : 1u;
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(OFF_C), pBrcC,
                      reinterpret_cast<__ubuf__ uint32_t *>(OFF_MASK), rReps, 1, 0, 8, 1);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(OFF_D), pBrcD,
                      reinterpret_cast<__ubuf__ uint32_t *>(OFF_MASK), rReps, 1, 0, 8, 1);
            pipe_barrier(PIPE_V);
        }

        ComputeC64PrecompNoT3(reinterpret_cast<__ubuf__ float *>(OFF_A),
                              reinterpret_cast<__ubuf__ float *>(OFF_B),
                              pC, pD,
                              reinterpret_cast<__ubuf__ float *>(OFF_T1),
                              reinterpret_cast<__ubuf__ float *>(OFF_T2), reps_);

        LinearReinterleaveC64ReuseVA<OFF_X, OFF_TMP_RI, OFF_T1, OFF_T2>(reps_);
        if (tailB_ != 0u) {
            pipe_barrier(PIPE_V);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            MergeTailBlockBitExact(OFF_X + (static_cast<uint64_t>(xBlks_ - 1u) << 5u), OFF_TAIL, tailB_);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(out_), reinterpret_cast<__ubuf__ void *>(OFF_X), 0, 1, xBlks_, 0, 0);
    }

private:
    GM_ADDR out_;
    uint32_t vmask_;
    uint32_t outBytes_;
    uint32_t tailB_;
    uint16_t xBlks_;
    uint8_t reps_;
    bool isWide_;
};

// KEY 2: Multi-Core Complex64 Outer Broadcast ([1,M]/[N,1] & [N,1]/[1,M], M <= 4096)
// Zero-vnchwconv interleaved vmuls + vaxpy engine (2 instrs/row, 1 barrier/burst, 3-slot 48-56KB ring + progressive ramp!)
class Complex64BcastOuterKernel {
public:
    __aicore__ inline void Init(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
        dividend_ = dividend; divisor_ = divisor; out_ = out; tilingAddr_ = tilingAddr;
    }

    __aicore__ inline void Process() const {
        uint32_t M, q, r, side;
        DecodeRowTiling(tilingAddr_, M, q, r, side);
        const bool is1M_N1 = (side == SIDE_DIVIDEND);
        const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t nRows = q + (bid < r ? 1u : 0u);
        if (nRows == 0u) return;
        const uint64_t rStart = static_cast<uint64_t>(bid) * q + (bid < r ? bid : r);

        const uint32_t mPad = AlignUp32(M, 64u);
        const uint8_t reps = static_cast<uint8_t>(mPad >> 6u);
        const uint32_t rawB = mPad * 8u;
        const uint32_t fltS = mPad * 4u + 256u; // %512 == 256
        const bool mVecAligned = ((M & 63u) == 0u);
        const uint16_t rowBlks = static_cast<uint16_t>(rawB >> 5u);

        constexpr uint32_t CHUNK = 64u;
        constexpr uint64_t offCol    = 0ull;     // 512B (%512==0)
        constexpr uint64_t offColRe  = 512ull;   // 256B (%512==0)
        constexpr uint64_t offColIm  = 768ull;   // 256B (%512==256)
        constexpr uint64_t offColT1  = 1152ull;  // 256B (%512==128, disjoint from Re[0] & Im[256]!)
        constexpr uint64_t offColT2  = 1408ull;  // 256B (%512==384)
        constexpr uint64_t offOne    = 1536ull;  // 256B (fallback only)
        constexpr uint64_t offMaskEv = 1920ull;  // 256B (%512==384, Q3, disjoint from offCol[Q0] & offColRe[Q0])
        constexpr uint64_t offMaskOd = 2176ull;  // 256B (%512==128, Q1, disjoint from offCol[Q0] & offColIm[Q2])

#if C64_OUTER_VAXPY
        const uint8_t  fltReps   = static_cast<uint8_t>(mPad >> 5u); // 2*M floats / 64 <= 128
        const uint32_t rowFloats = mPad << 1u;
        constexpr uint64_t offRSame = 2816ull; // %1024 == 768 (Q2, upper 512B half, paired with baseO[%1024==0])
        const uint64_t offRAlt  = static_cast<uint64_t>(AlignUp32(static_cast<uint32_t>(offRSame + rawB), 1024u)) + 768ull; // %1024 == 768
        const uint64_t baseO    = static_cast<uint64_t>(AlignUp32(static_cast<uint32_t>(offRAlt + rawB), 1024u));           // %1024 == 0

        uint32_t packR = 1u;
        if (mVecAligned && (rawB <= C64_OUTER_MAX_BURST)) {
            packR = C64_OUTER_MAX_BURST / rawB;
            if (packR > 8u) packR = 8u;
            if (packR > nRows) packR = nRows;
            if (packR < 1u) packR = 1u;
        }
        while (packR > 1u && (baseO + 3ull * static_cast<uint64_t>(AlignUp32(packR * rawB, 1024u)) > 196608ull)) --packR;
        const uint64_t tileS = static_cast<uint64_t>(AlignUp32(packR * rawB, 1024u)); // %1024 == 0
        const uint32_t outD  = 3u;
        const uint64_t offO[3] = {baseO, baseO + tileS, baseO + 2ull * tileS};

        GM_ADDR rowGm = is1M_N1 ? dividend_ : divisor_;
        GM_ADDR colGm = is1M_N1 ? divisor_  : dividend_;
        __gm__ float *og = reinterpret_cast<__gm__ float *>(out_);

        const uint32_t curC0 = (nRows < CHUNK) ? nRows : CHUNK;
        // Load tiny col chunk (<=512B) FIRST so PrecomputeC64Inv2Div + V->S hide behind 8KB row DMA + R_alt build!
        LoadC64(offCol, colGm, rStart, curC0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        LoadC64(offRSame, rowGm, 0ull, M);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);

        float negOneF = -1.0f;
        uint32_t evM = 0x55555555u, odM = 0xAAAAAAAAu;
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        __ubuf__ float *pRSame = reinterpret_cast<__ubuf__ float *>(offRSame);
        __ubuf__ float *pRAlt  = reinterpret_cast<__ubuf__ float *>(offRAlt);
        __ubuf__ float *pColRe = reinterpret_cast<__ubuf__ float *>(offColRe);
        __ubuf__ float *pColIm = reinterpret_cast<__ubuf__ float *>(offColIm);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(offMaskEv), evM, 1, 1, 1, 8, 0);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(offMaskOd), odM, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);

        // Process col chunk 0 FIRST while row DMA is in flight! (2-vdiv: zero pOne, 1 fewer barrier!)
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offColRe), reinterpret_cast<__ubuf__ uint32_t *>(offCol),
                  reinterpret_cast<__ubuf__ uint32_t *>(offMaskEv), 2, 1, 0, 8, 1);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offColIm), reinterpret_cast<__ubuf__ uint32_t *>(offCol),
                  reinterpret_cast<__ubuf__ uint32_t *>(offMaskOd), 2, 1, 0, 8, 1);
        pipe_barrier(PIPE_V);
        if (is1M_N1) {
            PrecomputeC64Inv2Div(pColRe, pColIm, reinterpret_cast<__ubuf__ float *>(offColT1), 1u);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID5);

        const event_t evO[3] = {EVENT_ID0, EVENT_ID1, EVENT_ID2};
        uint32_t gStep = 0u, s = 0u;
        const bool useRamp = mVecAligned && (packR >= 4u);

        // Queue full R_alt build onto PIPE_V BEFORE wait_flag(V->S, EVENT_ID5) so PIPE_V never stalls waiting on PIPE_S!
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        if (is1M_N1) {
            const bool useSlot2W = (static_cast<uint64_t>(2u * fltS + 128u) <= tileS);
            const uint64_t offW0 = (useSlot2W ? offO[2] : baseO) + 128ull; // %512 == 128
            const uint64_t offW1 = offW0 + fltS;                           // %512 == 384 (|128-384|=256!)
            __ubuf__ float *pW0 = reinterpret_cast<__ubuf__ float *>(offW0);
            InlineDeintC64(offW0, offW1, offRSame, reps);
            pipe_barrier(PIPE_V);
            vmuls(pW0, pW0, negOneF, reps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            InlineReintC64(offRAlt, offW1, offW0, reps);
            // When offW0/W1 live in offO[2], first burst vmuls writes offO[0] safely with ZERO trailing barrier!
            if (!useSlot2W) pipe_barrier(PIPE_V);
        } else {
            BuildOuterSlowPrologue(baseO, fltS, offRSame, offRAlt, mPad, reps, false);
        }

        #pragma clang loop unroll(disable)
        for (uint32_t base = 0u; base < nRows; base += CHUNK) {
            const uint32_t curC = ((nRows - base) < CHUNK) ? (nRows - base) : CHUNK;
            if (base > 0u) {
                LoadC64(offCol, colGm, rStart + base, curC);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offColRe), reinterpret_cast<__ubuf__ uint32_t *>(offCol),
                          reinterpret_cast<__ubuf__ uint32_t *>(offMaskEv), 2, 1, 0, 8, 1);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offColIm), reinterpret_cast<__ubuf__ uint32_t *>(offCol),
                          reinterpret_cast<__ubuf__ uint32_t *>(offMaskOd), 2, 1, 0, 8, 1);
                pipe_barrier(PIPE_V);
                if (is1M_N1) {
                    PrecomputeC64Inv2Div(pColRe, pColIm, reinterpret_cast<__ubuf__ float *>(offColT1), 1u);
                }
                set_flag(PIPE_V, PIPE_S, EVENT_ID5);
            }
            wait_flag(PIPE_V, PIPE_S, EVENT_ID5);

            uint32_t j = 0u;
            #pragma clang loop unroll(disable)
            for (; j < curC; ) {
                const uint32_t cap = (useRamp && gStep == 0u) ? 1u
                                   : ((useRamp && gStep == 1u) ? 4u : packR);
                const uint32_t b = ((curC - j) < cap) ? (curC - j) : cap;
                if (gStep >= outD) wait_flag(PIPE_MTE3, PIPE_V, evO[s]);
                const uint64_t oBase = offO[s];
                __ubuf__ float *pO = reinterpret_cast<__ubuf__ float *>(oBase);
                __ubuf__ float *pRe = pColRe + j;
                __ubuf__ float *pIm = pColIm + j;
                if (b == 7u) {
                    float r0 = pRe[0], r1 = pRe[1], r2 = pRe[2], r3 = pRe[3];
                    float r4 = pRe[4], r5 = pRe[5], r6 = pRe[6];
                    __ubuf__ float *pOC = pO;
                    vmuls(pOC, pRSame, r0, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vmuls(pOC, pRSame, r1, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vmuls(pOC, pRSame, r2, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vmuls(pOC, pRSame, r3, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vmuls(pOC, pRSame, r4, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vmuls(pOC, pRSame, r5, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vmuls(pOC, pRSame, r6, fltReps, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    float i0 = pIm[0], i1 = pIm[1], i2 = pIm[2], i3 = pIm[3];
                    float i4 = pIm[4], i5 = pIm[5], i6 = pIm[6];
                    pOC = pO;
                    vaxpy(pOC, pRAlt, i0, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vaxpy(pOC, pRAlt, i1, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vaxpy(pOC, pRAlt, i2, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vaxpy(pOC, pRAlt, i3, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vaxpy(pOC, pRAlt, i4, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vaxpy(pOC, pRAlt, i5, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vaxpy(pOC, pRAlt, i6, fltReps, 1, 1, 8, 8);
                } else if (b == 4u || b == 5u) {
                    float r0 = pRe[0], r1 = pRe[1], r2 = pRe[2], r3 = pRe[3];
                    __ubuf__ float *pOC = pO;
                    vmuls(pOC, pRSame, r0, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vmuls(pOC, pRSame, r1, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vmuls(pOC, pRSame, r2, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vmuls(pOC, pRSame, r3, fltReps, 1, 1, 8, 8);
                    if (b == 5u) { float r4 = pRe[4]; vmuls(pOC + rowFloats, pRSame, r4, fltReps, 1, 1, 8, 8); }
                    pipe_barrier(PIPE_V);
                    float i0 = pIm[0], i1 = pIm[1], i2 = pIm[2], i3 = pIm[3];
                    pOC = pO;
                    vaxpy(pOC, pRAlt, i0, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vaxpy(pOC, pRAlt, i1, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vaxpy(pOC, pRAlt, i2, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    vaxpy(pOC, pRAlt, i3, fltReps, 1, 1, 8, 8);
                    if (b == 5u) { float i4 = pIm[4]; vaxpy(pOC + rowFloats, pRAlt, i4, fltReps, 1, 1, 8, 8); }
                } else {
                    uint32_t k = 0u;
                    __ubuf__ float *pOC = pO;
                    for (; k + 3u < b; k += 4u, pRe += 4u) {
                        float r0 = pRe[0], r1 = pRe[1], r2 = pRe[2], r3 = pRe[3];
                        vmuls(pOC, pRSame, r0, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                        vmuls(pOC, pRSame, r1, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                        vmuls(pOC, pRSame, r2, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                        vmuls(pOC, pRSame, r3, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    }
                    for (; k < b; ++k, ++pRe) {
                        float r0 = pRe[0];
                        vmuls(pOC, pRSame, r0, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    }
                    pipe_barrier(PIPE_V);
                    k = 0u;
                    pOC = pO;
                    for (; k + 3u < b; k += 4u, pIm += 4u) {
                        float i0 = pIm[0], i1 = pIm[1], i2 = pIm[2], i3 = pIm[3];
                        vaxpy(pOC, pRAlt, i0, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                        vaxpy(pOC, pRAlt, i1, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                        vaxpy(pOC, pRAlt, i2, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                        vaxpy(pOC, pRAlt, i3, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    }
                    for (; k < b; ++k, ++pIm) {
                        float i0 = pIm[0];
                        vaxpy(pOC, pRAlt, i0, fltReps, 1, 1, 8, 8); pOC += rowFloats;
                    }
                }
                set_flag(PIPE_V, PIPE_MTE3, evO[s]);
                wait_flag(PIPE_V, PIPE_MTE3, evO[s]);
                const uint64_t dstElem = (rStart + base + j) * M;
                if (mVecAligned) {
                    copy_ubuf_to_gm(og + (dstElem << 1u), reinterpret_cast<__ubuf__ void *>(oBase),
                                    0, 1, static_cast<uint16_t>(b * rowBlks), 0, 0);
                } else {
                    StoreC64(out_, dstElem, oBase, M);
                }
                set_flag(PIPE_MTE3, PIPE_V, evO[s]);
                j += b;
                ++gStep;
                if (++s == outD) s = 0u;
            }
            if (base + CHUNK < nRows) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            }
        }
        const uint32_t usedSlots = (gStep < outD) ? gStep : outD;
        for (uint32_t i = 0u; i < usedSlots; ++i) {
            wait_flag(PIPE_MTE3, PIPE_V, evO[i]);
        }
#else
        const uint16_t d8  = (reps == 1u) ? 0u : 8u;
        const uint16_t d16 = (reps == 1u) ? 0u : 16u;
#if C64_OUTER_USE_VMULS
        constexpr uint64_t offR0     = 2560ull;  // %512 == 0! (no offBrcRe/Im needed!)
#else
        constexpr uint64_t offBrcRe  = 2304ull;  // 2048B (64*32)
        constexpr uint64_t offBrcIm  = 4352ull;  // 2048B (64*32)
        constexpr uint64_t offR0     = 6656ull;  // %512 == 0!
#endif
        const uint64_t offR1  = offR0  + fltS;   // %512 == 256
        const uint64_t offT1a = offR1  + fltS;   // %512 == 0
        const uint64_t offT2a = offT1a + fltS;   // %512 == 256
        const uint64_t offT3a = offT2a + fltS;   // %512 == 0
#if C64_OUTER_USE_VMULS
        const uint64_t offT4a = offT3a + fltS;   // %512 == 256
        const uint64_t offT1b = offT4a + fltS;   // %512 == 0
        const uint64_t offT2b = offT1b + fltS;   // %512 == 256
        const uint64_t offT3b = offT2b + fltS;   // %512 == 0
        const uint64_t offT4b = offT3b + fltS;   // %512 == 256
        const uint64_t baseO_pair = AlignUp32(static_cast<uint32_t>(offT4b + fltS), 256u);
        const uint64_t baseO_sng  = AlignUp32(static_cast<uint32_t>(offT4a + fltS), 256u);
#else
        const uint64_t offT1b = offT3a + fltS;   // %512 == 256
        const uint64_t offT2b = offT1b + fltS;   // %512 == 0
        const uint64_t offT3b = offT2b + fltS;   // %512 == 256
        const uint64_t baseO_pair = AlignUp32(static_cast<uint32_t>(offT3b + fltS), 256u);
        const uint64_t baseO_sng  = AlignUp32(static_cast<uint32_t>(offT3a + fltS), 256u);
#endif
        const bool canPair = (mVecAligned && (baseO_pair + 3ull * (2ull * rawB + 256ull) <= 192ull * 1024ull));
        const uint64_t baseO = canPair ? baseO_pair : baseO_sng;

        uint32_t packR = 1u;
        if (mVecAligned && (rawB <= C64_OUTER_MAX_BURST)) {
            packR = C64_OUTER_MAX_BURST / rawB;
            if (packR > 8u) packR = 8u;
            if (packR > nRows) packR = nRows;
            if (packR < 1u) packR = 1u;
        }
        while (packR > 1u && (baseO + 3ull * (static_cast<uint64_t>(packR) * rawB + 256ull) > 192ull * 1024ull)) --packR;
        const uint64_t tileS = static_cast<uint64_t>(packR) * rawB + 256ull;
        const uint32_t outD  = (baseO + 3ull * tileS <= 192ull * 1024ull) ? 3u : 2u;
        const uint64_t offO[3] = {baseO, baseO + tileS, baseO + 2ull * tileS};

        GM_ADDR rowGm = is1M_N1 ? dividend_ : divisor_;
        GM_ADDR colGm = is1M_N1 ? divisor_  : dividend_;
        __gm__ float *og = reinterpret_cast<__gm__ float *>(out_);

        const uint32_t curC0 = (nRows < CHUNK) ? nRows : CHUNK;
        LoadC64(offO[0], rowGm, 0ull, M);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        LoadC64(offCol, colGm, rStart, curC0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

        float oneF = 1.0f;
        uint32_t evM = 0x55555555u, odM = 0xAAAAAAAAu;
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        __ubuf__ float *pOne   = reinterpret_cast<__ubuf__ float *>(offOne);
        __ubuf__ float *pR0    = reinterpret_cast<__ubuf__ float *>(offR0);
        __ubuf__ float *pR1    = reinterpret_cast<__ubuf__ float *>(offR1);
        __ubuf__ float *pT1a   = reinterpret_cast<__ubuf__ float *>(offT1a);
        __ubuf__ float *pT2a   = reinterpret_cast<__ubuf__ float *>(offT2a);
        __ubuf__ float *pT3a   = reinterpret_cast<__ubuf__ float *>(offT3a);
        __ubuf__ float *pT1b   = reinterpret_cast<__ubuf__ float *>(offT1b);
        __ubuf__ float *pT2b   = reinterpret_cast<__ubuf__ float *>(offT2b);
        __ubuf__ float *pT3b   = reinterpret_cast<__ubuf__ float *>(offT3b);
#if C64_OUTER_USE_VMULS
        __ubuf__ float *pT4a   = reinterpret_cast<__ubuf__ float *>(offT4a);
        __ubuf__ float *pT4b   = reinterpret_cast<__ubuf__ float *>(offT4b);
        __ubuf__ float *pColRe = reinterpret_cast<__ubuf__ float *>(offColRe);
        __ubuf__ float *pColIm = reinterpret_cast<__ubuf__ float *>(offColIm);
#else
        __ubuf__ float *pBrcRe = reinterpret_cast<__ubuf__ float *>(offBrcRe);
        __ubuf__ float *pBrcIm = reinterpret_cast<__ubuf__ float *>(offBrcIm);
#endif
        vector_dup(pOne, oneF, 1, 1, 1, 8, 0);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(offMaskEv), evM, 1, 1, 1, 8, 0);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(offMaskOd), odM, 1, 1, 1, 8, 0);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        DeinterleaveC64(offR0, offR1, offO[0], mPad);
        pipe_barrier(PIPE_V);
        if (!is1M_N1) {
            PrecomputeC64InvRaw(pR0, pR1, pT1a, pT2a, pOne, reps);
        }

        uint64_t dm[8], sRa0[8], sRa1[8], sRb0[8], sRb1[8];
        FillReintVA(dm, dm, sRa0, sRa1, 0ull, offT1a, offT2a);
        set_va_reg_sb(VA6, sRa0);
        set_va_reg_sb(VA7, sRa1);
        if (canPair) {
            FillReintVA(dm, dm, sRb0, sRb1, 0ull, offT1b, offT2b);
            set_va_reg_sb(VA4, sRb0);
            set_va_reg_sb(VA5, sRb1);
        }

        const uint32_t fullChunks   = nRows / CHUNK;
        const uint32_t lastChunk    = nRows - fullChunks * CHUNK;
        const uint32_t stepsPerFull = (CHUNK + packR - 1u) / packR;
        const uint32_t totalSteps   = fullChunks * stepsPerFull + ((lastChunk > 0u) ? ((lastChunk + packR - 1u) / packR) : 0u);
        const event_t evO[3] = {EVENT_ID0, EVENT_ID1, EVENT_ID2};
        uint32_t gStep = 0u, s = 0u;

        #pragma clang loop unroll(disable)
        for (uint32_t base = 0u; base < nRows; base += CHUNK) {
            const uint32_t curC = ((nRows - base) < CHUNK) ? (nRows - base) : CHUNK;
            if (base > 0u) {
                LoadC64(offCol, colGm, rStart + base, curC);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            }
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offColRe), reinterpret_cast<__ubuf__ uint32_t *>(offCol),
                      reinterpret_cast<__ubuf__ uint32_t *>(offMaskEv), 2, 1, 0, 8, 1);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offColIm), reinterpret_cast<__ubuf__ uint32_t *>(offCol),
                      reinterpret_cast<__ubuf__ uint32_t *>(offMaskOd), 2, 1, 0, 8, 1);
            pipe_barrier(PIPE_V);
            if (is1M_N1) {
                PrecomputeC64InvRaw(reinterpret_cast<__ubuf__ float *>(offColRe),
                                    reinterpret_cast<__ubuf__ float *>(offColIm),
                                    reinterpret_cast<__ubuf__ float *>(offColT1),
                                    reinterpret_cast<__ubuf__ float *>(offColT2),
                                    pOne, 1u);
            }
#if C64_OUTER_USE_VMULS
            set_flag(PIPE_V, PIPE_S, EVENT_ID5);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
#else
            const uint8_t brcReps = static_cast<uint8_t>((curC + 7u) >> 3u);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(offBrcRe), reinterpret_cast<__ubuf__ uint32_t *>(offColRe), 1, 8, brcReps);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(offBrcIm), reinterpret_cast<__ubuf__ uint32_t *>(offColIm), 1, 8, brcReps);
            pipe_barrier(PIPE_V);
#endif

            #pragma clang loop unroll(disable)
            for (uint32_t j = 0u; j < curC; j += packR, ++gStep) {
                const uint32_t b = ((curC - j) < packR) ? (curC - j) : packR;
                if (gStep >= outD) wait_flag(PIPE_MTE3, PIPE_V, evO[s]);
                const uint64_t oBase = offO[s];
                uint32_t k = 0u;
                if (canPair) {
                    for (; k + 1u < b; k += 2u) {
#if C64_OUTER_USE_VMULS
                        float a0 = pColRe[j + k],      a1 = pColIm[j + k];
                        float b0 = pColRe[j + k + 1u], b1 = pColIm[j + k + 1u];
                        if (is1M_N1) {
                            vmuls(pT1a, pR0, a0, reps, 1, 1, 8, 8);
                            vmuls(pT2a, pR1, a1, reps, 1, 1, 8, 8);
                            vmuls(pT3a, pR1, a0, reps, 1, 1, 8, 8);
                            vmuls(pT4a, pR0, a1, reps, 1, 1, 8, 8);
                            vmuls(pT1b, pR0, b0, reps, 1, 1, 8, 8);
                            vmuls(pT2b, pR1, b1, reps, 1, 1, 8, 8);
                            vmuls(pT3b, pR1, b0, reps, 1, 1, 8, 8);
                            vmuls(pT4b, pR0, b1, reps, 1, 1, 8, 8);
                        } else {
                            vmuls(pT1a, pR0, a0, reps, 1, 1, 8, 8);
                            vmuls(pT2a, pR1, a1, reps, 1, 1, 8, 8);
                            vmuls(pT3a, pR0, a1, reps, 1, 1, 8, 8);
                            vmuls(pT4a, pR1, a0, reps, 1, 1, 8, 8);
                            vmuls(pT1b, pR0, b0, reps, 1, 1, 8, 8);
                            vmuls(pT2b, pR1, b1, reps, 1, 1, 8, 8);
                            vmuls(pT3b, pR0, b1, reps, 1, 1, 8, 8);
                            vmuls(pT4b, pR1, b0, reps, 1, 1, 8, 8);
                        }
                        pipe_barrier(PIPE_V);
                        vadd(pT1a, pT1a, pT2a, reps, 1, 1, 1, 8, 8, 8);
                        vsub(pT2a, pT3a, pT4a, reps, 1, 1, 1, 8, 8, 8);
                        vadd(pT1b, pT1b, pT2b, reps, 1, 1, 1, 8, 8, 8);
                        vsub(pT2b, pT3b, pT4b, reps, 1, 1, 1, 8, 8, 8);
#else
                        __ubuf__ float *pS0a = pBrcRe + ((j + k) << 3u);
                        __ubuf__ float *pS1a = pBrcIm + ((j + k) << 3u);
                        __ubuf__ float *pS0b = pS0a + 8u;
                        __ubuf__ float *pS1b = pS1a + 8u;
                        if (is1M_N1) {
                            vmul(pT1a, pR0, pS0a, reps, 1, 1, 0, 8, 8, 0);
                            vmul(pT2a, pR1, pS0a, reps, 1, 1, 0, 8, 8, 0);
                            vmul(pT3a, pR0, pS1a, reps, 1, 1, 0, 8, 8, 0);
                            vmul(pT1b, pR0, pS0b, reps, 1, 1, 0, 8, 8, 0);
                            vmul(pT2b, pR1, pS0b, reps, 1, 1, 0, 8, 8, 0);
                            vmul(pT3b, pR0, pS1b, reps, 1, 1, 0, 8, 8, 0);
                        } else {
                            vmul(pT1a, pR0, pS0a, reps, 1, 1, 0, 8, 8, 0);
                            vmul(pT2a, pR0, pS1a, reps, 1, 1, 0, 8, 8, 0);
                            vmul(pT3a, pR1, pS0a, reps, 1, 1, 0, 8, 8, 0);
                            vmul(pT1b, pR0, pS0b, reps, 1, 1, 0, 8, 8, 0);
                            vmul(pT2b, pR0, pS1b, reps, 1, 1, 0, 8, 8, 0);
                            vmul(pT3b, pR1, pS0b, reps, 1, 1, 0, 8, 8, 0);
                        }
                        pipe_barrier(PIPE_V);
                        vmla(pT1a, pR1, pS1a, reps, 1, 1, 0, 8, 8, 0);
                        vsub(pT2a, pT2a, pT3a, reps, 1, 1, 1, 8, 8, 8);
                        vmla(pT1b, pR1, pS1b, reps, 1, 1, 0, 8, 8, 0);
                        vsub(pT2b, pT2b, pT3b, reps, 1, 1, 1, 8, 8, 8);
#endif
                        pipe_barrier(PIPE_V);
                        SetReintDstVAReg(oBase + static_cast<uint64_t>(k) * rawB);
                        scatter_vnchwconv_b32(VA2, VA6, reps, d16, d8);
                        SetReintDstVAReg(oBase + static_cast<uint64_t>(k + 1u) * rawB);
                        scatter_vnchwconv_b32(VA2, VA4, reps, d16, d8);
                        pipe_barrier(PIPE_V);
                    }
                }
                for (; k < b; ++k) {
#if C64_OUTER_USE_VMULS
                    float a0 = pColRe[j + k], a1 = pColIm[j + k];
                    if (is1M_N1) {
                        vmuls(pT1a, pR0, a0, reps, 1, 1, 8, 8);
                        vmuls(pT2a, pR1, a1, reps, 1, 1, 8, 8);
                        vmuls(pT3a, pR1, a0, reps, 1, 1, 8, 8);
                        vmuls(pT4a, pR0, a1, reps, 1, 1, 8, 8);
                    } else {
                        vmuls(pT1a, pR0, a0, reps, 1, 1, 8, 8);
                        vmuls(pT2a, pR1, a1, reps, 1, 1, 8, 8);
                        vmuls(pT3a, pR0, a1, reps, 1, 1, 8, 8);
                        vmuls(pT4a, pR1, a0, reps, 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                    vadd(pT1a, pT1a, pT2a, reps, 1, 1, 1, 8, 8, 8);
                    vsub(pT2a, pT3a, pT4a, reps, 1, 1, 1, 8, 8, 8);
#else
                    __ubuf__ float *pS0 = pBrcRe + ((j + k) << 3u);
                    __ubuf__ float *pS1 = pBrcIm + ((j + k) << 3u);
                    if (is1M_N1) {
                        vmul(pT1a, pR0, pS0, reps, 1, 1, 0, 8, 8, 0);
                        vmul(pT2a, pR1, pS0, reps, 1, 1, 0, 8, 8, 0);
                        vmul(pT3a, pR0, pS1, reps, 1, 1, 0, 8, 8, 0);
                    } else {
                        vmul(pT1a, pR0, pS0, reps, 1, 1, 0, 8, 8, 0);
                        vmul(pT2a, pR0, pS1, reps, 1, 1, 0, 8, 8, 0);
                        vmul(pT3a, pR1, pS0, reps, 1, 1, 0, 8, 8, 0);
                    }
                    pipe_barrier(PIPE_V);
                    vmla(pT1a, pR1, pS1, reps, 1, 1, 0, 8, 8, 0);
                    vsub(pT2a, pT2a, pT3a, reps, 1, 1, 1, 8, 8, 8);
#endif
                    pipe_barrier(PIPE_V);
                    SetReintDstVAReg(oBase + static_cast<uint64_t>(k) * rawB);
                    scatter_vnchwconv_b32(VA2, VA6, reps, d16, d8);
                    pipe_barrier(PIPE_V);
                }
                set_flag(PIPE_V, PIPE_MTE3, evO[s]);
                wait_flag(PIPE_V, PIPE_MTE3, evO[s]);
                const uint64_t dstElem = (rStart + base + j) * M;
                if (mVecAligned) {
                    copy_ubuf_to_gm(og + (dstElem << 1u), reinterpret_cast<__ubuf__ void *>(oBase),
                                    0, 1, static_cast<uint16_t>(b * rowBlks), 0, 0);
                } else {
                    StoreC64(out_, dstElem, oBase, M);
                }
                if (gStep + outD < totalSteps) set_flag(PIPE_MTE3, PIPE_V, evO[s]);
                if (++s == outD) s = 0u;
            }
            if (base + CHUNK < nRows) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            }
        }
#endif
    }

private:
    __attribute__((noinline)) static __aicore__ void BuildOuterSlowPrologue(
            uint64_t baseO, uint32_t fltS, uint64_t offRSame, uint64_t offRAlt,
            uint32_t mPad, uint8_t reps, bool is1M_N1) {
        const uint64_t offW0 = baseO + 128ull;
        const uint64_t offW1 = offW0 + fltS;
        const uint64_t offT1 = offW1 + fltS;
        __ubuf__ float *pW0 = reinterpret_cast<__ubuf__ float *>(offW0);
        __ubuf__ float *pW1 = reinterpret_cast<__ubuf__ float *>(offW1);
        __ubuf__ float *pT1 = reinterpret_cast<__ubuf__ float *>(offT1);
        float negOneF = -1.0f;
        DeinterleaveC64(offW0, offW1, offRSame, mPad);
        pipe_barrier(PIPE_V);
        if (is1M_N1) {
            vmuls(pW0, pW0, negOneF, reps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            ReinterleaveC64(offRAlt, offW1, offW0, mPad);
        } else {
            PrecomputeC64Inv2Div(pW0, pW1, pT1, reps);
            ReinterleaveC64(offRAlt, offW1, offW0, mPad);
            vmuls(pW1, pW1, negOneF, reps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            ReinterleaveC64(offRSame, offW0, offW1, mPad);
            pipe_barrier(PIPE_V);
        }
    }

    GM_ADDR dividend_;
    GM_ADDR divisor_;
    GM_ADDR out_;
    GM_ADDR tilingAddr_;
};

// KEY 3: Preload-All Complex64 Row Divisor Kernel (M <= 512, nRows in [4, 26], mVecAligned)
// 5-burst progressive preload with 2-row reciprocal and overlapped burst-0 deinterleave
class Complex64RowPreloadKernel {
public:
    template <uint32_t POS, uint32_t WANT, event_t EV>
    static __aicore__ inline void RunPreloadBurst(uint32_t nRows, uint32_t M, uint32_t rowB, uint16_t rowBlks,
                                                  uint8_t mReps, uint8_t m2Reps, uint64_t offData,
                                                  __ubuf__ float *pW0P, __ubuf__ float *pW1P,
                                                  __ubuf__ float *pT1P, __ubuf__ float *pT2P,
                                                  __ubuf__ float *pResReA, __ubuf__ float *pResReP,
                                                  __ubuf__ float *pResImP, __ubuf__ float *pResNegD,
                                                  __gm__ float *ogBase) {
        if (POS >= nRows) return;
        const uint32_t c_ = ((nRows - POS) < WANT) ? (nRows - POS) : WANT;
        const uint64_t curOff_ = offData + static_cast<uint64_t>(POS) * rowB;
        const uint8_t bReps_ = static_cast<uint8_t>(c_ * mReps);
        const uint16_t d8_  = (bReps_ == 1u) ? 0u : 8u;
        const uint16_t d16_ = (bReps_ == 1u) ? 0u : 16u;
        wait_flag(PIPE_MTE2, PIPE_V, EV);
        SetDeintSrcVAReg(curOff_);
        scatter_vnchwconv_b32(VA0, VA2, bReps_, d8_, d16_);
        pipe_barrier(PIPE_V);
        if constexpr (WANT == 8u) {
            if (c_ == 8u) {
                const uint32_t m2_ = M << 1u, m4_ = M << 2u, m6_ = m4_ + m2_;
                vmul(pT1P,       pW0P,       pResReA, m2Reps, 1, 1, 1, 8, 8, 8);
                vmul(pT2P,       pW1P,       pResReP, m2Reps, 1, 1, 1, 8, 8, 8);
                vmul(pT1P + m2_, pW0P + m2_, pResReA, m2Reps, 1, 1, 1, 8, 8, 8);
                vmul(pT2P + m2_, pW1P + m2_, pResReP, m2Reps, 1, 1, 1, 8, 8, 8);
                vmul(pT1P + m4_, pW0P + m4_, pResReA, m2Reps, 1, 1, 1, 8, 8, 8);
                vmul(pT2P + m4_, pW1P + m4_, pResReP, m2Reps, 1, 1, 1, 8, 8, 8);
                vmul(pT1P + m6_, pW0P + m6_, pResReA, m2Reps, 1, 1, 1, 8, 8, 8);
                vmul(pT2P + m6_, pW1P + m6_, pResReP, m2Reps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vmla(pT1P,       pW1P,       pResImP,  m2Reps, 1, 1, 1, 8, 8, 8);
                vmla(pT2P,       pW0P,       pResNegD, m2Reps, 1, 1, 1, 8, 8, 8);
                vmla(pT1P + m2_, pW1P + m2_, pResImP,  m2Reps, 1, 1, 1, 8, 8, 8);
                vmla(pT2P + m2_, pW0P + m2_, pResNegD, m2Reps, 1, 1, 1, 8, 8, 8);
                vmla(pT1P + m4_, pW1P + m4_, pResImP,  m2Reps, 1, 1, 1, 8, 8, 8);
                vmla(pT2P + m4_, pW0P + m4_, pResNegD, m2Reps, 1, 1, 1, 8, 8, 8);
                vmla(pT1P + m6_, pW1P + m6_, pResImP,  m2Reps, 1, 1, 1, 8, 8, 8);
                vmla(pT2P + m6_, pW0P + m6_, pResNegD, m2Reps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                SetReintDstVAReg(curOff_);
                scatter_vnchwconv_b32(VA2, VA6, bReps_, d16_, d8_);
                set_flag(PIPE_V, PIPE_MTE3, EV);
                wait_flag(PIPE_V, PIPE_MTE3, EV);
                copy_ubuf_to_gm(ogBase + static_cast<uint64_t>(POS) * (M << 1u),
                                reinterpret_cast<__ubuf__ void *>(curOff_), 0, 1, static_cast<uint16_t>(8u * rowBlks), 0, 0);
                return;
            }
        } else if constexpr (WANT == 4u) {
            if (c_ == 4u) {
                const uint32_t m2_ = M << 1u;
                vmul(pT1P,       pW0P,       pResReA, m2Reps, 1, 1, 1, 8, 8, 8);
                vmul(pT2P,       pW1P,       pResReP, m2Reps, 1, 1, 1, 8, 8, 8);
                vmul(pT1P + m2_, pW0P + m2_, pResReA, m2Reps, 1, 1, 1, 8, 8, 8);
                vmul(pT2P + m2_, pW1P + m2_, pResReP, m2Reps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vmla(pT1P,       pW1P,       pResImP,  m2Reps, 1, 1, 1, 8, 8, 8);
                vmla(pT2P,       pW0P,       pResNegD, m2Reps, 1, 1, 1, 8, 8, 8);
                vmla(pT1P + m2_, pW1P + m2_, pResImP,  m2Reps, 1, 1, 1, 8, 8, 8);
                vmla(pT2P + m2_, pW0P + m2_, pResNegD, m2Reps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                SetReintDstVAReg(curOff_);
                scatter_vnchwconv_b32(VA2, VA6, bReps_, d16_, d8_);
                set_flag(PIPE_V, PIPE_MTE3, EV);
                wait_flag(PIPE_V, PIPE_MTE3, EV);
                copy_ubuf_to_gm(ogBase + static_cast<uint64_t>(POS) * (M << 1u),
                                reinterpret_cast<__ubuf__ void *>(curOff_), 0, 1, static_cast<uint16_t>(4u * rowBlks), 0, 0);
                return;
            }
        }
        RunPreloadTailMath(c_, M, mReps, m2Reps, pW0P, pW1P, pT1P, pT2P, pResReA, pResReP, pResImP, pResNegD);
        SetReintDstVAReg(curOff_);
        scatter_vnchwconv_b32(VA2, VA6, bReps_, d16_, d8_);
        set_flag(PIPE_V, PIPE_MTE3, EV);
        wait_flag(PIPE_V, PIPE_MTE3, EV);
        copy_ubuf_to_gm(ogBase + static_cast<uint64_t>(POS) * (M << 1u),
                        reinterpret_cast<__ubuf__ void *>(curOff_), 0, 1, static_cast<uint16_t>(c_ * rowBlks), 0, 0);
    }

    static __aicore__ __attribute__((noinline)) void RunPreloadTailMath(
        uint32_t c_, uint32_t M, uint8_t mReps, uint8_t m2Reps,
        __ubuf__ float *pW0P, __ubuf__ float *pW1P, __ubuf__ float *pT1P, __ubuf__ float *pT2P,
        __ubuf__ float *pResReA, __ubuf__ float *pResReP, __ubuf__ float *pResImP, __ubuf__ float *pResNegD) {
        uint32_t rr_ = 0u;
        for (; rr_ + 1u < c_; rr_ += 2u) {
            const uint32_t offR_ = rr_ * M;
            vmul(pT1P + offR_, pW0P + offR_, pResReA, m2Reps, 1, 1, 1, 8, 8, 8);
            vmul(pT2P + offR_, pW1P + offR_, pResReP, m2Reps, 1, 1, 1, 8, 8, 8);
        }
        if (rr_ < c_) {
            const uint32_t offR_ = rr_ * M;
            vmul(pT1P + offR_, pW0P + offR_, pResReA, mReps, 1, 1, 1, 8, 8, 8);
            vmul(pT2P + offR_, pW1P + offR_, pResReP, mReps, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        rr_ = 0u;
        for (; rr_ + 1u < c_; rr_ += 2u) {
            const uint32_t offR_ = rr_ * M;
            vmla(pT1P + offR_, pW1P + offR_, pResImP,  m2Reps, 1, 1, 1, 8, 8, 8);
            vmla(pT2P + offR_, pW0P + offR_, pResNegD, m2Reps, 1, 1, 1, 8, 8, 8);
        }
        if (rr_ < c_) {
            const uint32_t offR_ = rr_ * M;
            vmla(pT1P + offR_, pW1P + offR_, pResImP,  mReps, 1, 1, 1, 8, 8, 8);
            vmla(pT2P + offR_, pW0P + offR_, pResNegD, mReps, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
    }

    __aicore__ inline void Init(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
        dividend_ = dividend; divisor_ = divisor; out_ = out; tilingAddr_ = tilingAddr;
    }

    __aicore__ inline void Process() const {
        uint32_t M, q, r, side;
        DecodeRowTiling(tilingAddr_, M, q, r, side);
        (void)side;
        const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t nRows = q + (bid < r ? 1u : 0u);
        if (nRows == 0u) return;
        const uint64_t rStart = static_cast<uint64_t>(bid) * q + (bid < r ? bid : r);

        const uint32_t rowB = M << 3u;                  // <= 4096B
        const uint16_t rowBlks = static_cast<uint16_t>(rowB >> 5u);
        const uint8_t  mReps = static_cast<uint8_t>(M >> 6u);
        const uint8_t  m2Reps = static_cast<uint8_t>(mReps << 1u);
        __gm__ float *sgBase = reinterpret_cast<__gm__ float *>(dividend_) + ((rStart * M) << 1u);
        __gm__ float *ogBase = reinterpret_cast<__gm__ float *>(out_) + ((rStart * M) << 1u);

        // 16-bank + 256B dual-read paired UB map (190,336 B < 196,608 B; offW0P reused as prologue raw buffer):
        // src pair {Q1=128, Q3=384} (|src0-src1|=256 on all 4 vmul/vmla), dst pair {Q0=0, Q2=256} (|T1-T2|=256)
        constexpr uint64_t offResReP  = 640ull;    // %1024==640, Q1, <= 4096B (2 rows, paired with W1P[896])
        constexpr uint64_t offResImP  = 4736ull;   // %1024==640, Q1, <= 4096B (2 rows, paired with W1P[896])
        constexpr uint64_t offResNegD = 9088ull;   // %1024==896, Q3, <= 4096B (2 rows, paired with W0P[640])
        constexpr uint64_t offW0P     = 13952ull;  // %1024==640, Q1, <= 16384B (8 rows)
        constexpr uint64_t offW1P     = 30592ull;  // %1024==896, Q3, <= 16384B (8 rows, |W0-W1|=256)
        constexpr uint64_t offT1P     = 47104ull;  // %1024==0,   Q0, <= 16384B (8 rows; prologue raw buffer)
        constexpr uint64_t offT2P     = 63744ull;  // %1024==256, Q2, <= 16384B (8 rows, |T1-T2|=256)
        constexpr uint64_t offData    = 80384ull;  // %1024==512, Q0, <= 106496B (26 rows -> 186,880)
        constexpr uint64_t offResReA  = 187264ull; // %1024==896, Q3, <= 4096B (2 rows, paired with W0P[640] -> 191,360)

        constexpr uint32_t P1 = 2u;
        constexpr uint32_t P2 = P1 + C64_PRELOAD_B1;
        constexpr uint32_t P3 = P2 + C64_PRELOAD_B2;
        constexpr uint32_t P4 = P3 + C64_PRELOAD_B3;

        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offT1P), reinterpret_cast<__gm__ void *>(divisor_), 0, 1, rowBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
#define C64_PRELOAD_LD(POS, WANT, EV) do { \
            if ((POS) < nRows) { \
                const uint32_t c_ = ((nRows - (POS)) < (WANT)) ? (nRows - (POS)) : (WANT); \
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offData + static_cast<uint64_t>(POS) * rowB), \
                                sgBase + static_cast<uint64_t>(POS) * (M << 1u), \
                                0, 1, static_cast<uint16_t>(c_ * rowBlks), 0, 0); \
                set_flag(PIPE_MTE2, PIPE_V, (EV)); \
            } \
        } while (0)
        C64_PRELOAD_LD(0u, 2u,             EVENT_ID0);
        C64_PRELOAD_LD(P1, C64_PRELOAD_B1, EVENT_ID1);
        C64_PRELOAD_LD(P2, C64_PRELOAD_B2, EVENT_ID2);
        C64_PRELOAD_LD(P3, C64_PRELOAD_B3, EVENT_ID3);
        C64_PRELOAD_LD(P4, 8u,             EVENT_ID4);
#undef C64_PRELOAD_LD

        float negOneFp = -1.0f, zeroFp = 0.0f;
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        __ubuf__ float *pResReP  = reinterpret_cast<__ubuf__ float *>(offResReP);
        __ubuf__ float *pResReA  = reinterpret_cast<__ubuf__ float *>(offResReA);
        __ubuf__ float *pResImP  = reinterpret_cast<__ubuf__ float *>(offResImP);
        __ubuf__ float *pResNegD = reinterpret_cast<__ubuf__ float *>(offResNegD);
        __ubuf__ float *pW0P     = reinterpret_cast<__ubuf__ float *>(offW0P);
        __ubuf__ float *pW1P     = reinterpret_cast<__ubuf__ float *>(offW1P);
        __ubuf__ float *pT1P     = reinterpret_cast<__ubuf__ float *>(offT1P);
        __ubuf__ float *pT2P     = reinterpret_cast<__ubuf__ float *>(offT2P);

        // Prebuild Reint VA6/VA7 and Deint destination addresses behind initial MTE2 DMA!
        uint64_t dWp0[8], dWp1[8], sRp0[8], sRp1[8], dmp[8];
        FillDeintVA(dWp0, dWp1, dmp, dmp, offW0P, offW1P, 0ull);
        FillReintVA(dmp, dmp, sRp0, sRp1, 0ull, offT1P, offT2P);
        set_va_reg_sb(VA6, sRp0); set_va_reg_sb(VA7, sRp1);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        InlineDeintC64(offResReA, offResImP, offT1P, mReps);
        pipe_barrier(PIPE_V);
        PrecomputeC64Inv2Div(pResReA, pResImP, pT1P, mReps);

        vadds(pResReA + M, pResReA, zeroFp, mReps, 1, 1, 8, 8);
        vadds(pResImP + M, pResImP, zeroFp, mReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        set_va_reg_sb(VA0, dWp0); set_va_reg_sb(VA1, dWp1);
        vmuls(pResNegD, pResImP, negOneFp, m2Reps, 1, 1, 8, 8);
        vadds(pResReP,  pResReA, zeroFp,   m2Reps, 1, 1, 8, 8);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        SetDeintSrcVAReg(offData);
        scatter_vnchwconv_b32(VA0, VA2, m2Reps, 8, 16);
        pipe_barrier(PIPE_V);

        // Burst 0 (2 rows) already deinterleaved! (ALL 4 ops 100% 3-way disjoint!)
        vmul(pT1P, pW0P, pResReA, m2Reps, 1, 1, 1, 8, 8, 8);
        vmul(pT2P, pW1P, pResReP, m2Reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(pT1P, pW1P, pResImP,  m2Reps, 1, 1, 1, 8, 8, 8);
        vmla(pT2P, pW0P, pResNegD, m2Reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        SetReintDstVAReg(offData);
        scatter_vnchwconv_b32(VA2, VA6, m2Reps, 16, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(ogBase, reinterpret_cast<__ubuf__ void *>(offData), 0, 1, static_cast<uint16_t>(2u * rowBlks), 0, 0);

        RunPreloadBurst<P1, C64_PRELOAD_B1, EVENT_ID1>(nRows, M, rowB, rowBlks, mReps, m2Reps, offData, pW0P, pW1P, pT1P, pT2P, pResReA, pResReP, pResImP, pResNegD, ogBase);
        RunPreloadBurst<P2, C64_PRELOAD_B2, EVENT_ID2>(nRows, M, rowB, rowBlks, mReps, m2Reps, offData, pW0P, pW1P, pT1P, pT2P, pResReA, pResReP, pResImP, pResNegD, ogBase);
        RunPreloadBurst<P3, C64_PRELOAD_B3, EVENT_ID3>(nRows, M, rowB, rowBlks, mReps, m2Reps, offData, pW0P, pW1P, pT1P, pT2P, pResReA, pResReP, pResImP, pResNegD, ogBase);
        RunPreloadBurst<P4, 4u,             EVENT_ID4>(nRows, M, rowB, rowBlks, mReps, m2Reps, offData, pW0P, pW1P, pT1P, pT2P, pResReA, pResReP, pResImP, pResNegD, ogBase);
    }

private:
    GM_ADDR dividend_;
    GM_ADDR divisor_;
    GM_ADDR out_;
    GM_ADDR tilingAddr_;
};

// KEY 4: Complex64 Row Divisor Big Kernel (M in (1024, 2048], nRows >= 3, isDivisor, mVecAligned)
// D=2 32KB separate-buffer 2-step unrolled pipeline with 2-vdiv reciprocal prologue
class Complex64RowDivisorBigKernel {
public:
    __aicore__ inline void Init(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
        dividend_ = dividend; divisor_ = divisor; out_ = out; tilingAddr_ = tilingAddr;
    }

    // 256B dual-read paired layout (196,224 B < 196,608 B): src pair {Q1, Q3}, dst pair {Q0, Q2}
    static constexpr uint8_t  S2_R0B_REPS  = 28u;
    static constexpr uint32_t S2_R0B_ELEMS = static_cast<uint32_t>(S2_R0B_REPS) << 6u; // 1792 floats = 7168B (%512==0)
    static constexpr uint64_t S2_FLT_S = 16640ull;  // %512==256 (|T1-T2|=256 on both slots)
    static constexpr uint64_t S2_IN0   = 0ull;      // %512==0   (T1=Q0, T2=Q2 -> 33024)
    static constexpr uint64_t S2_IN1   = 33024ull;  // %512==256 (T1=Q2, T2=Q0 -> 66048)
    static constexpr uint64_t S2_OUT0  = 66048ull;  // %512==0   (-> 98816)
    static constexpr uint64_t S2_OUT1  = 98816ull;  // %512==0   (-> 131584)
    // Contiguous same-quadrant grouping saves 768B padding -> +4 paired reps (24 -> 28, 87.5% paired!)
    static constexpr uint64_t S2_W0    = 131712ull; // %512==128 (Q1, 16384B -> 148096)
    static constexpr uint64_t S2_R1    = 148096ull; // %512==128 (Q1,  8192B -> 156288, paired with W1[Q3])
    static constexpr uint64_t S2_R0B   = 156288ull; // %512==128 (Q1,  7168B -> 163456, 28 reps paired with W1[Q3])
    static constexpr uint64_t S2_W1    = 163712ull; // %512==384 (Q3, 16384B -> 180096, |W0-W1|=256)
    static constexpr uint64_t S2_R0    = 180096ull; // %512==384 (Q3,  8192B -> 188288, paired with W0[Q1])
    static constexpr uint64_t S2_RN    = 188288ull; // %512==384 (Q3,  8192B -> 196480 < 196608, paired with W0[Q1])

    template <uint32_t S, uint32_t NS, event_t EV_S, event_t EV_NS>
    static __aicore__ inline void StepC64RowSep2(__gm__ float *sgNext, __gm__ float *ogCur,
                                                 uint32_t M, uint8_t mReps2, uint8_t r0bReps, uint8_t r0Tail,
                                                 uint8_t repsFull, uint16_t blksFull,
                                                 bool waitV2M2, bool waitM32V) {
        constexpr uint64_t IN_S   = (S  == 0u) ? S2_IN0  : S2_IN1;
        constexpr uint64_t IN_NS  = (NS == 0u) ? S2_IN0  : S2_IN1;
        constexpr uint64_t OUT_S  = (S  == 0u) ? S2_OUT0 : S2_OUT1;
        __ubuf__ float *pW02    = reinterpret_cast<__ubuf__ float *>(S2_W0);
        __ubuf__ float *pW12    = reinterpret_cast<__ubuf__ float *>(S2_W1);
        __ubuf__ float *pR02    = reinterpret_cast<__ubuf__ float *>(S2_R0);
        __ubuf__ float *pR0B2   = reinterpret_cast<__ubuf__ float *>(S2_R0B);
        __ubuf__ float *pR12    = reinterpret_cast<__ubuf__ float *>(S2_R1);
        __ubuf__ float *pRNegD2 = reinterpret_cast<__ubuf__ float *>(S2_RN);

        if (waitV2M2) wait_flag(PIPE_V, PIPE_MTE2, EV_NS);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(IN_NS), sgNext, 0, 1, blksFull, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_NS);

        wait_flag(PIPE_MTE2, PIPE_V, EV_S);
        SetDeintSrcVAReg(IN_S);
        scatter_vnchwconv_b32(VA0, VA2, repsFull, 8, 16);
        pipe_barrier(PIPE_V);

        __ubuf__ float *pT1s = reinterpret_cast<__ubuf__ float *>(IN_S);
        __ubuf__ float *pT2s = reinterpret_cast<__ubuf__ float *>(IN_S + S2_FLT_S);
        vmul(pT1s,     pW02,     pR02,  mReps2,  1, 1, 1, 8, 8, 8);
        vmul(pT1s + M, pW02 + M, pR02,  mReps2,  1, 1, 1, 8, 8, 8);
        vmul(pT2s,     pW12,     pR0B2, r0bReps, 1, 1, 1, 8, 8, 8);
        vmul(pT2s + M, pW12 + M, pR0B2, r0bReps, 1, 1, 1, 8, 8, 8);
        if (r0Tail != 0u) {
            vmul(pT2s + S2_R0B_ELEMS,     pW12 + S2_R0B_ELEMS,     pR02 + S2_R0B_ELEMS, r0Tail, 1, 1, 1, 8, 8, 8);
            vmul(pT2s + M + S2_R0B_ELEMS, pW12 + M + S2_R0B_ELEMS, pR02 + S2_R0B_ELEMS, r0Tail, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        vmla(pT1s,     pW12,     pR12,    mReps2, 1, 1, 1, 8, 8, 8);
        vmla(pT2s,     pW02,     pRNegD2, mReps2, 1, 1, 1, 8, 8, 8);
        vmla(pT1s + M, pW12 + M, pR12,    mReps2, 1, 1, 1, 8, 8, 8);
        vmla(pT2s + M, pW02 + M, pRNegD2, mReps2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        if (waitM32V) wait_flag(PIPE_MTE3, PIPE_V, EV_S);
        SetReintDstVAReg(OUT_S);
        if constexpr (S == 0u) scatter_vnchwconv_b32(VA2, VA4, repsFull, 16, 8);
        else                   scatter_vnchwconv_b32(VA2, VA6, repsFull, 16, 8);
        set_flag(PIPE_V, PIPE_MTE2, EV_S);
        set_flag(PIPE_V, PIPE_MTE3, EV_S);
        wait_flag(PIPE_V, PIPE_MTE3, EV_S);
        copy_ubuf_to_gm(ogCur, reinterpret_cast<__ubuf__ void *>(OUT_S), 0, 1, blksFull, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, EV_S);
    }

    __aicore__ inline void Process() const {
        uint32_t M, q, r, side;
        DecodeRowTiling(tilingAddr_, M, q, r, side);
        (void)side;
        const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t nRows = q + (bid < r ? 1u : 0u);
        if (nRows == 0u) return;
        const uint64_t rStart = static_cast<uint64_t>(bid) * q + (bid < r ? bid : r);
        const uint32_t rEnd = static_cast<uint32_t>(rStart) + nRows;

        const uint64_t totalRows = static_cast<uint64_t>(q) * static_cast<uint32_t>(GetBlockNum()) + r;
        const uint64_t totalStreamBytes = (totalRows * M) << 3u;
        __gm__ float *sg = MaybeTagL2StreamRead(reinterpret_cast<__gm__ float *>(dividend_), (totalRows * M) << 1u, totalStreamBytes);
        __gm__ float *og = reinterpret_cast<__gm__ float *>(out_);
        const uint16_t rowBlks2 = static_cast<uint16_t>(M >> 2u);
        const uint8_t  mReps2   = static_cast<uint8_t>(M >> 6u);
        const uint32_t fullB2   = nRows >> 1u;
        const uint32_t numB2    = (nRows + 1u) >> 1u;

        __ubuf__ float *pW02    = reinterpret_cast<__ubuf__ float *>(S2_W0);
        __ubuf__ float *pW12    = reinterpret_cast<__ubuf__ float *>(S2_W1);
        __ubuf__ float *pR02    = reinterpret_cast<__ubuf__ float *>(S2_R0);
        __ubuf__ float *pR12    = reinterpret_cast<__ubuf__ float *>(S2_R1);
        __ubuf__ float *pRNegD2 = reinterpret_cast<__ubuf__ float *>(S2_RN);
        const event_t ev2[2]    = {EVENT_ID0, EVENT_ID1};

        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(S2_OUT0), reinterpret_cast<__gm__ void *>(divisor_), 0, 1, rowBlks2, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(S2_IN0), sg + ((rStart * M) << 1u), 0, 1, static_cast<uint16_t>(rowBlks2 << 1u), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, ev2[0]);

        float negOneF2 = -1.0f, zeroF2 = 0.0f;
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        InlineDeintC64(S2_R0, S2_R1, S2_OUT0, mReps2);
        pipe_barrier(PIPE_V);
        PrecomputeC64Inv2Div(pR02, pR12, reinterpret_cast<__ubuf__ float *>(S2_OUT1), mReps2);
        const uint8_t r0bReps = (mReps2 < S2_R0B_REPS) ? mReps2 : S2_R0B_REPS;
        vmuls(pRNegD2, pR12, negOneF2, mReps2,  1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ float *>(S2_R0B), pR02, zeroF2, r0bReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        uint64_t dW02[8], dW12[8], sR0a[8], sR1a[8], sR0b[8], sR1b[8], dm2[8];
        FillDeintVA(dW02, dW12, dm2, dm2, S2_W0, S2_W1, 0ull);
        FillReintVA(dm2, dm2, sR0a, sR1a, 0ull, S2_IN0, S2_IN0 + S2_FLT_S);
        FillReintVA(dm2, dm2, sR0b, sR1b, 0ull, S2_IN1, S2_IN1 + S2_FLT_S);
        set_va_reg_sb(VA0, dW02); set_va_reg_sb(VA1, dW12);
        set_va_reg_sb(VA4, sR0a); set_va_reg_sb(VA5, sR1a);
        set_va_reg_sb(VA6, sR0b); set_va_reg_sb(VA7, sR1b);

        const uint32_t steadyStop = (fullB2 > 2u) ? (fullB2 - 2u) : 0u;
        uint32_t it = 0u;
        if (steadyStop >= 2u) {
            const uint8_t  repsFull = static_cast<uint8_t>(mReps2 << 1u);
            const uint16_t blksFull = static_cast<uint16_t>(rowBlks2 << 1u);
            const uint32_t stepFlt  = M << 2u;
            __gm__ float *sgN = sg + (((rStart + 2u) * M) << 1u);
            __gm__ float *ogC = og + ((rStart * M) << 1u);
            const uint8_t r0Tail = (mReps2 > S2_R0B_REPS) ? static_cast<uint8_t>(mReps2 - S2_R0B_REPS) : 0u;
            while (it + 2u <= steadyStop) {
                const bool wM3 = (it >= 2u);
                StepC64RowSep2<0u, 1u, EVENT_ID0, EVENT_ID1>(sgN,           ogC,           M, mReps2, r0bReps, r0Tail, repsFull, blksFull, (it >= 1u), wM3);
                StepC64RowSep2<1u, 0u, EVENT_ID1, EVENT_ID0>(sgN + stepFlt, ogC + stepFlt, M, mReps2, r0bReps, r0Tail, repsFull, blksFull, true,       wM3);
                it += 2u; sgN += (stepFlt << 1u); ogC += (stepFlt << 1u);
            }
        }
        #pragma clang loop unroll(disable)
        for (; it < numB2; ++it) {
            const uint32_t s = it & 1u, ns = s ^ 1u;
            const uint32_t rb = static_cast<uint32_t>(rStart) + (it << 1u);
            const uint32_t rc = ((rEnd - rb) < 2u) ? (rEnd - rb) : 2u;
            const uint64_t inS  = (s  == 0u) ? S2_IN0  : S2_IN1;
            const uint64_t inNs = (ns == 0u) ? S2_IN0  : S2_IN1;
            const uint64_t outS = (s  == 0u) ? S2_OUT0 : S2_OUT1;
            if (it + 1u < numB2) {
                if (it >= 1u) wait_flag(PIPE_V, PIPE_MTE2, ev2[ns]);
                const uint32_t nrb = rb + 2u;
                const uint32_t nrc = ((rEnd - nrb) < 2u) ? (rEnd - nrb) : 2u;
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(inNs),
                                sg + static_cast<uint64_t>(nrb) * M * 2ull,
                                0, 1, static_cast<uint16_t>(nrc * rowBlks2), 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, ev2[ns]);
            }
            const uint8_t reps2 = static_cast<uint8_t>((rc == 2u) ? (mReps2 << 1u) : mReps2);
            wait_flag(PIPE_MTE2, PIPE_V, ev2[s]);
            SetDeintSrcVAReg(inS);
            scatter_vnchwconv_b32(VA0, VA2, reps2, 8, 16);
            pipe_barrier(PIPE_V);

            __ubuf__ float *pT1s = reinterpret_cast<__ubuf__ float *>(inS);
            __ubuf__ float *pT2s = reinterpret_cast<__ubuf__ float *>(inS + S2_FLT_S);
            if (rc == 2u) {
                vmul(pT1s,     pW02,     pR02, mReps2, 1, 1, 1, 8, 8, 8);
                vmul(pT2s,     pW12,     pR02, mReps2, 1, 1, 1, 8, 8, 8);
                vmul(pT1s + M, pW02 + M, pR02, mReps2, 1, 1, 1, 8, 8, 8);
                vmul(pT2s + M, pW12 + M, pR02, mReps2, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vmla(pT1s,     pW12,     pR12,    mReps2, 1, 1, 1, 8, 8, 8);
                vmla(pT2s,     pW02,     pRNegD2, mReps2, 1, 1, 1, 8, 8, 8);
                vmla(pT1s + M, pW12 + M, pR12,    mReps2, 1, 1, 1, 8, 8, 8);
                vmla(pT2s + M, pW02 + M, pRNegD2, mReps2, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            } else {
                ComputeC64Precomp4Op(pW02, pW12, pR02, pR12, pRNegD2, pT1s, pT2s, mReps2);
            }

            if (it >= 2u) wait_flag(PIPE_MTE3, PIPE_V, ev2[s]);
            SetReintDstVAReg(outS);
            if (s == 0u) scatter_vnchwconv_b32(VA2, VA4, reps2, 16, 8);
            else         scatter_vnchwconv_b32(VA2, VA6, reps2, 16, 8);
            if (it + 2u < numB2) set_flag(PIPE_V, PIPE_MTE2, ev2[s]);
            set_flag(PIPE_V, PIPE_MTE3, ev2[s]);
            wait_flag(PIPE_V, PIPE_MTE3, ev2[s]);
            copy_ubuf_to_gm(og + static_cast<uint64_t>(rb) * M * 2ull,
                            reinterpret_cast<__ubuf__ void *>(outS),
                            0, 1, static_cast<uint16_t>(rc * rowBlks2), 0, 0);
            if (it + 2u < numB2) set_flag(PIPE_MTE3, PIPE_V, ev2[s]);
        }
    }

private:
    GM_ADDR dividend_;
    GM_ADDR divisor_;
    GM_ADDR out_;
    GM_ADDR tilingAddr_;
};

// KEY 5: Complex64 Row Dividend Big Kernel (M in (2048, 4096], nRows >= 3, !isDivisor, mVecAligned)
// Full-row 32KB D=3 in-place pipeline with 3-way disjoint UB layout and 3-step unrolled loop
class Complex64RowDividendBigKernel {
public:
    __aicore__ inline void Init(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
        dividend_ = dividend; divisor_ = divisor; out_ = out; tilingAddr_ = tilingAddr;
    }

    // D=3 x 32KB full-row (98,304B, 64KB in-flight) + 1024B super-banked 61/64 pDen layout (196,480B < 196,608B)
    // Lower 512B half: slots/T1/T2 (%1024==0), {RI, DEN} (%1024==256); upper half: {W0, RN} (640), {W1, RR} (896)
    static constexpr uint8_t  DEN_REPS  = 61u;
    static constexpr uint32_t DEN_ELEMS = static_cast<uint32_t>(DEN_REPS) << 6u; // 3904 floats
    static constexpr uint64_t RAW_S_C   = 32768ull;  // %1024==0   (Q0, 3 slots -> 98304)
    static constexpr uint64_t OFF_RI    = 98560ull;  // %1024==256 (Q2, 16384B -> 114944)
    static constexpr uint64_t OFF_DEN   = 114944ull; // %1024==256 (Q2, 15616B -> 130560)
    static constexpr uint64_t OFF_W0    = 130688ull; // %1024==640 (Q1, 16384B -> 147072)
    static constexpr uint64_t OFF_RN    = 147072ull; // %1024==640 (Q1, 16384B -> 163456)
    static constexpr uint64_t OFF_W1    = 163712ull; // %1024==896 (Q3, 16384B -> 180096)
    static constexpr uint64_t OFF_RR    = 180096ull; // %1024==896 (Q3, 16384B -> 196480 < 196608)

    static __aicore__ inline void ComputeRowDen(uint64_t offS, uint8_t reps, uint8_t denR, uint8_t denT, bool useVA4) {
        __ubuf__ float *pW0   = reinterpret_cast<__ubuf__ float *>(OFF_W0);
        __ubuf__ float *pW1   = reinterpret_cast<__ubuf__ float *>(OFF_W1);
        __ubuf__ float *pRRe  = reinterpret_cast<__ubuf__ float *>(OFF_RR);
        __ubuf__ float *pRIm  = reinterpret_cast<__ubuf__ float *>(OFF_RI);
        __ubuf__ float *pRNeg = reinterpret_cast<__ubuf__ float *>(OFF_RN);
        __ubuf__ float *pDen  = reinterpret_cast<__ubuf__ float *>(OFF_DEN);
        __ubuf__ float *pT1   = reinterpret_cast<__ubuf__ float *>(offS);
        __ubuf__ float *pT2   = reinterpret_cast<__ubuf__ float *>(offS + 16384ull);

        if (useVA4) {
            scatter_vnchwconv_b32(VA0, VA4, reps, 8, 16);
        } else {
            SetDeintSrcVAReg(offS);
            scatter_vnchwconv_b32(VA0, VA2, reps, 8, 16);
        }
        pipe_barrier(PIPE_V);

        vmul(pT1,  pRRe, pW0, reps, 1, 1, 1, 8, 8, 8);
        vmul(pT2,  pRIm, pW0, reps, 1, 1, 1, 8, 8, 8);
        vmul(pDen, pW0,  pW0, denR, 1, 1, 1, 8, 8, 8);
        if (denT != 0u) vmul(pW0 + DEN_ELEMS, pW0 + DEN_ELEMS, pW0 + DEN_ELEMS, denT, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmla(pT1,  pRIm,  pW1, reps, 1, 1, 1, 8, 8, 8);
        vmla(pT2,  pRNeg, pW1, reps, 1, 1, 1, 8, 8, 8);
        vmla(pDen, pW1,   pW1, denR, 1, 1, 1, 8, 8, 8);
        if (denT != 0u) vmla(pW0 + DEN_ELEMS, pW1 + DEN_ELEMS, pW1 + DEN_ELEMS, denT, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vdiv(pW0, pT1, pDen, denR, 1, 1, 1, 8, 8, 8);
        vdiv(pW1, pT2, pDen, denR, 1, 1, 1, 8, 8, 8);
        if (denT != 0u) {
            vdiv(pW1 + DEN_ELEMS, pT2 + DEN_ELEMS, pW0 + DEN_ELEMS, denT, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vdiv(pW0 + DEN_ELEMS, pT1 + DEN_ELEMS, pW0 + DEN_ELEMS, denT, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);

        SetReintDstVAReg(offS);
        scatter_vnchwconv_b32(VA2, VA6, reps, 16, 8);
    }

    template <uint32_t S, uint32_t PM, event_t EV_S, event_t EV_PM>
    static __aicore__ inline void StepD3(__gm__ float *sgNext, __gm__ float *ogCur,
                                         uint8_t reps, uint8_t denR, uint8_t denT, uint16_t rowBlks, bool waitM3M2) {
        constexpr uint64_t OFF_S  = static_cast<uint64_t>(S)  * RAW_S_C;
        constexpr uint64_t OFF_PM = static_cast<uint64_t>(PM) * RAW_S_C;
        if (waitM3M2) wait_flag(PIPE_MTE3, PIPE_MTE2, EV_PM);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(OFF_PM), sgNext, 0, 1, rowBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV_PM);
        wait_flag(PIPE_MTE2, PIPE_V, EV_S);
        ComputeRowDen(OFF_S, reps, denR, denT, (S == 0u));
        set_flag(PIPE_V, PIPE_MTE3, EV_S);
        wait_flag(PIPE_V, PIPE_MTE3, EV_S);
        copy_ubuf_to_gm(ogCur, reinterpret_cast<__ubuf__ void *>(OFF_S), 0, 1, rowBlks, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EV_S);
    }

    __aicore__ inline void Process() const {
        uint32_t M, q, r, side;
        DecodeRowTiling(tilingAddr_, M, q, r, side);
        (void)side;
        const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t nRows = q + (bid < r ? 1u : 0u);
        if (nRows == 0u) return;
        const uint64_t rStart = static_cast<uint64_t>(bid) * q + (bid < r ? bid : r);

        const uint16_t rowBlks = static_cast<uint16_t>(M >> 2u);
        const uint8_t  mReps   = static_cast<uint8_t>(M >> 6u);
        const uint8_t  denR    = (mReps < DEN_REPS) ? mReps : DEN_REPS;
        const uint8_t  denT    = (mReps > DEN_REPS) ? static_cast<uint8_t>(mReps - DEN_REPS) : 0u;
        const uint32_t rowFlt  = M << 1u;
        const uint64_t totalRows = static_cast<uint64_t>(q) * static_cast<uint32_t>(GetBlockNum()) + r;
        const uint64_t totalStreamBytes = (totalRows * M) << 3u;
        __gm__ float *sgBase = MaybeTagL2StreamRead(reinterpret_cast<__gm__ float *>(divisor_) + ((rStart * M) << 1u), static_cast<uint64_t>(nRows) * rowFlt, totalStreamBytes);
        __gm__ float *ogBase = reinterpret_cast<__gm__ float *>(out_)     + ((rStart * M) << 1u);

        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(2ull * RAW_S_C), reinterpret_cast<__gm__ void *>(dividend_), 0, 1, rowBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(0ull), sgBase, 0, 1, rowBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(RAW_S_C), sgBase + rowFlt, 0, 1, rowBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        float negOneF = -1.0f, zeroF = 0.0f;
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        // Deint dividend into RR[Q3] & W0[Q1] (|Q3-Q1|=256!), then copy W0->RI[Q2] and negate RR->RN[Q1]
        InlineDeintC64(OFF_RR, OFF_W0, 2ull * RAW_S_C, mReps);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        vmuls(reinterpret_cast<__ubuf__ float *>(OFF_RN), reinterpret_cast<__ubuf__ float *>(OFF_RR), negOneF, mReps, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ float *>(OFF_RI), reinterpret_cast<__ubuf__ float *>(OFF_W0), zeroF,   mReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        uint64_t dW0[8], dW1[8], sR0[8], sR1[8], dm[8];
        FillDeintVA(dW0, dW1, dm, dm, OFF_W0, OFF_W1, 0ull);
        FillReintVA(dm, dm, sR0, sR1, 0ull, OFF_W0, OFF_W1);
        uint64_t ds0[8] = {0u, 32u, 64u, 96u, 128u, 160u, 192u, 224u};
        uint64_t ds1[8] = {256u, 288u, 320u, 352u, 384u, 416u, 448u, 480u};
        set_va_reg_sb(VA0, dW0); set_va_reg_sb(VA1, dW1);
        set_va_reg_sb(VA4, ds0); set_va_reg_sb(VA5, ds1);
        set_va_reg_sb(VA6, sR0); set_va_reg_sb(VA7, sR1);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);

        const uint32_t steadyStop = (nRows > 3u) ? (nRows - 3u) : 0u;
        uint32_t it = 0u;
        if (steadyStop >= 3u) {
            __gm__ float *sgN = sgBase + 2ull * rowFlt;
            __gm__ float *ogC = ogBase;
            while (it + 3u <= steadyStop) {
                StepD3<0u, 2u, EVENT_ID0, EVENT_ID2>(sgN,               ogC,               mReps, denR, denT, rowBlks, (it >= 1u));
                StepD3<1u, 0u, EVENT_ID1, EVENT_ID0>(sgN + rowFlt,      ogC + rowFlt,      mReps, denR, denT, rowBlks, true);
                StepD3<2u, 1u, EVENT_ID2, EVENT_ID1>(sgN + 2u * rowFlt, ogC + 2u * rowFlt, mReps, denR, denT, rowBlks, true);
                it += 3u; sgN += 3u * rowFlt; ogC += 3u * rowFlt;
            }
        }
        const event_t ev3[3] = {EVENT_ID0, EVENT_ID1, EVENT_ID2};
        uint32_t s3 = it % 3u, pm3 = (it + 2u) % 3u;
        #pragma clang loop unroll(disable)
        for (; it < nRows; ++it) {
            const uint64_t offS  = (s3  == 0u) ? 0ull : ((s3  == 1u) ? RAW_S_C : (2ull * RAW_S_C));
            const uint64_t offPm = (pm3 == 0u) ? 0ull : ((pm3 == 1u) ? RAW_S_C : (2ull * RAW_S_C));
            if (it + 2u < nRows) {
                if (it >= 1u) wait_flag(PIPE_MTE3, PIPE_MTE2, ev3[pm3]);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offPm), sgBase + static_cast<uint64_t>(it + 2u) * rowFlt, 0, 1, rowBlks, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, ev3[pm3]);
            }
            wait_flag(PIPE_MTE2, PIPE_V, ev3[s3]);
            ComputeRowDen(offS, mReps, denR, denT, (s3 == 0u));
            set_flag(PIPE_V, PIPE_MTE3, ev3[s3]);
            wait_flag(PIPE_V, PIPE_MTE3, ev3[s3]);
            copy_ubuf_to_gm(ogBase + static_cast<uint64_t>(it) * rowFlt, reinterpret_cast<__ubuf__ void *>(offS), 0, 1, rowBlks, 0, 0);
            if (it + 3u < nRows) set_flag(PIPE_MTE3, PIPE_MTE2, ev3[s3]);
            if (++s3 == 3u) s3 = 0u;
            if (++pm3 == 3u) pm3 = 0u;
        }
    }

private:
    GM_ADDR dividend_;
    GM_ADDR divisor_;
    GM_ADDR out_;
    GM_ADDR tilingAddr_;
};

// KEY 6: Multi-Core Complex64 Row Broadcast Engine (general M <= 4096)
// Compact lean D=3 16KB engine + 16-bank vnchwconv + 4-quadrant + 4-op pNegD / 8-op 2-vdiv (zero 12-copy code bloat!)
class Complex64RowGeneralKernel {
public:
    __aicore__ inline void Init(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
        dividend_ = dividend; divisor_ = divisor; out_ = out; tilingAddr_ = tilingAddr;
    }

    __aicore__ inline void Process() const {
        uint32_t M, q, r, side;
        DecodeRowTiling(tilingAddr_, M, q, r, side);
        const bool isDivisor = (side == SIDE_DIVISOR);
        const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t nRows = q + (bid < r ? 1u : 0u);
        if (nRows == 0u) return;
        const uint64_t rStart = static_cast<uint64_t>(bid) * q + (bid < r ? bid : r);
        const uint32_t rEnd = static_cast<uint32_t>(rStart) + nRows;

        GM_ADDR resGm    = isDivisor ? divisor_  : dividend_;
        GM_ADDR streamGm = isDivisor ? dividend_ : divisor_;
        const uint64_t totalRows = static_cast<uint64_t>(q) * static_cast<uint32_t>(GetBlockNum()) + r;
        const uint64_t totalStreamBytes = (totalRows * M) << 3u;
        __gm__ float *sg = MaybeTagL2StreamRead(reinterpret_cast<__gm__ float *>(streamGm), (totalRows * M) << 1u, totalStreamBytes);
        __gm__ float *og = reinterpret_cast<__gm__ float *>(out_);
        const bool mVecAligned = ((M & 63u) == 0u);

        constexpr uint32_t D     = 3u;
        constexpr uint32_t TILE  = 2048u;
        constexpr uint32_t RAW_S = TILE * 8u;
        const uint64_t offX[3] = {0ull, RAW_S, 2ull * RAW_S};
        const uint64_t offO[3] = {3ull * RAW_S, 4ull * RAW_S, 5ull * RAW_S};
        // 256B dual-read paired quadrants: src pair {Q0, Q2}, dst pair {Q1, Q3} (190,208 B < 196,608 B)
        constexpr uint64_t offW0      = 6ull * RAW_S;                 // 98304  (%512 == 0,   Q0)
        constexpr uint64_t offW1      = offW0    + 8192ull + 256ull;  // 106752 (%512 == 256, Q2, |W0-W1|=256)
        constexpr uint64_t offT1      = offW1    + 8192ull + 384ull;  // 115328 (%512 == 128, Q1)
        constexpr uint64_t offT2      = offT1    + 8192ull + 256ull;  // 123776 (%512 == 384, Q3, |T1-T2|=256)
        constexpr uint64_t offT3      = offT2    + 8192ull + 128ull;  // 132096 (%512 == 0,   Q0, ResReB copy)
        constexpr uint64_t offResRe   = offT3    + 8192ull + 256ull;  // 140544 (%512 == 256, Q2, paired with W0[Q0])
        constexpr uint64_t offResIm   = offResRe + 16384ull + 256ull; // 157184 (%512 == 0,   Q0, paired with W1[Q2])
        constexpr uint64_t offResNeg  = offResIm + 16384ull + 256ull; // 173824 (%512 == 256, Q2 -> 190208 < 196608)

        __ubuf__ float *pW0     = reinterpret_cast<__ubuf__ float *>(offW0);
        __ubuf__ float *pW1     = reinterpret_cast<__ubuf__ float *>(offW1);
        __ubuf__ float *pT1     = reinterpret_cast<__ubuf__ float *>(offT1);
        __ubuf__ float *pT2     = reinterpret_cast<__ubuf__ float *>(offT2);
        __ubuf__ float *pT3     = reinterpret_cast<__ubuf__ float *>(offT3);
        __ubuf__ float *pResRe  = reinterpret_cast<__ubuf__ float *>(offResRe);
        __ubuf__ float *pResIm  = reinterpret_cast<__ubuf__ float *>(offResIm);
        __ubuf__ float *pResNeg = reinterpret_cast<__ubuf__ float *>(offResNeg);

        const bool canPack = mVecAligned && (M <= 1024u) && (nRows >= 2u);
        const event_t evM[3] = {EVENT_ID0, EVENT_ID1, EVENT_ID2};
        const event_t evO[3] = {EVENT_ID3, EVENT_ID4, EVENT_ID5};

        const uint32_t resC0 = (M < TILE) ? M : TILE;
        const uint32_t resC1 = (M > TILE) ? (M - TILE) : 0u;
        LoadC64(offO[0], resGm, 0ull, resC0);
        if (resC1 > 0u) LoadC64(offO[1], resGm, TILE, resC1);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);

        uint32_t packR = 1u;
        if (canPack) {
            packR = TILE / M;
            if (packR > nRows) packR = nRows;
            if (packR < 1u) packR = 1u;
        }
        const uint32_t colTiles   = (M > TILE) ? 2u : 1u;
        const uint32_t totalSteps = canPack ? ((nRows + packR - 1u) / packR) : (nRows * colTiles);
        constexpr uint32_t PRE_CAP = D - 1u;
        const uint32_t preLoad    = (totalSteps < PRE_CAP) ? totalSteps : PRE_CAP;
        const uint16_t rowBlks    = static_cast<uint16_t>((M * 8u) >> 5u);

        if (canPack) {
            for (uint32_t k = 0u; k < preLoad; ++k) {
                const uint32_t rb = static_cast<uint32_t>(rStart) + k * packR;
                const uint32_t rc = ((rEnd - rb) < packR) ? (rEnd - rb) : packR;
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offX[k]),
                                sg + static_cast<uint64_t>(rb) * M * 2ull,
                                0, 1, static_cast<uint16_t>(rc * rowBlks), 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, evM[k]);
            }
        } else {
            for (uint32_t k = 0u; k < preLoad; ++k) {
                const uint32_t kr   = (colTiles == 2u) ? (k >> 1u) : k;
                const uint32_t kct  = (colTiles == 2u) ? (k & 1u) : 0u;
                const uint32_t kcol = kct * TILE;
                const uint32_t kcur = ((M - kcol) < TILE) ? (M - kcol) : TILE;
                const uint64_t elem = (rStart + kr) * M + kcol;
                if (mVecAligned) {
                    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offX[k]),
                                    sg + (elem << 1u), 0, 1, static_cast<uint16_t>(kcur >> 2u), 0, 0);
                } else {
                    LoadC64(offX[k], streamGm, elem, kcur);
                }
                set_flag(PIPE_MTE2, PIPE_V, evM[k]);
            }
        }

        float negOneF = -1.0f, zeroF = 0.0f;
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        const uint32_t pad0 = AlignUp32(resC0, 64u);
        const uint8_t reps0 = static_cast<uint8_t>(pad0 >> 6u);
        const uint8_t reps1 = (resC1 > 0u) ? static_cast<uint8_t>(AlignUp32(resC1, 64u) >> 6u) : 0u;
        DeinterleaveC64(offResRe, offResIm, offO[0], pad0);
        if (resC1 > 0u) {
            const uint32_t pad1 = AlignUp32(resC1, 64u);
            DeinterleaveC64(offResRe + 8192ull, offResIm + 8192ull, offO[1], pad1);
        }
        pipe_barrier(PIPE_V);
        if (isDivisor) {
            PrecomputeC64Inv2Div(pResRe, pResIm, pT1, reps0);
            if (resC1 > 0u) {
                PrecomputeC64Inv2Div(pResRe + TILE, pResIm + TILE, pT1, reps1);
            }
        }
        if (canPack && packR > 1u) {
            uint32_t filled = 1u;
            while (filled < packR) {
                const uint32_t c = ((packR - filled) < filled) ? (packR - filled) : filled;
                const uint8_t cReps = static_cast<uint8_t>((c * M) >> 6u);
                vadds(pResRe + filled * M, pResRe, zeroF, cReps, 1, 1, 8, 8);
                vadds(pResIm + filled * M, pResIm, zeroF, cReps, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                filled += c;
            }
        }
        // For stream-divisor mode, offset pResNeg by +256B (Q0, paired with W1[Q2], end 190,464B < 196,608B)
        // and mirror packed pResIm into pT3+64 (Q2, paired with W0[Q0], end 140,544B == offResRe)
        __ubuf__ float *pNegDst = isDivisor ? pResNeg : (pResNeg + 64u);
        __ubuf__ float *pImPair = pT3 + 64u;
        __ubuf__ float *pNegSrc = isDivisor ? pResIm : pResRe;
        if (canPack) {
            const uint8_t packReps = static_cast<uint8_t>((packR * M) >> 6u);
            vmuls(pNegDst, pNegSrc, negOneF, packReps, 1, 1, 8, 8);
            if (isDivisor) vadds(pT3,     pResRe, zeroF, packReps, 1, 1, 8, 8);
            else           vadds(pImPair, pResIm, zeroF, packReps, 1, 1, 8, 8);
        } else {
            vmuls(pNegDst, pNegSrc, negOneF, reps0, 1, 1, 8, 8);
            if (resC1 > 0u) vmuls(pNegDst + TILE, pNegSrc + TILE, negOneF, reps1, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);

        uint64_t dW0[8], dW1[8], sR0[8], sR1[8], dm[8];
        FillDeintVA(dW0, dW1, dm, dm, offW0, offW1, 0ull);
        FillReintVA(dm, dm, sR0, sR1, 0ull, offT1, offT2);
        set_va_reg_sb(VA0, dW0); set_va_reg_sb(VA1, dW1);
        set_va_reg_sb(VA6, sR0); set_va_reg_sb(VA7, sR1);

        uint32_t s = 0u, pm = PRE_CAP;
        if (canPack) {
            #pragma clang loop unroll(disable)
            for (uint32_t st = 0u; st < totalSteps; ++st) {
                if (st + PRE_CAP < totalSteps) {
                    if (st >= 1u) wait_flag(PIPE_V, PIPE_MTE2, evM[pm]);
                    const uint32_t nrb = static_cast<uint32_t>(rStart) + (st + PRE_CAP) * packR;
                    const uint32_t nrc = ((rEnd - nrb) < packR) ? (rEnd - nrb) : packR;
                    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offX[pm]),
                                    sg + static_cast<uint64_t>(nrb) * M * 2ull,
                                    0, 1, static_cast<uint16_t>(nrc * rowBlks), 0, 0);
                    set_flag(PIPE_MTE2, PIPE_V, evM[pm]);
                }
                const uint32_t rb = static_cast<uint32_t>(rStart) + st * packR;
                const uint32_t rc = ((rEnd - rb) < packR) ? (rEnd - rb) : packR;
                const uint8_t reps = static_cast<uint8_t>((rc * M) >> 6u);
                const uint16_t d8  = (reps == 1u) ? 0u : 8u;
                const uint16_t d16 = (reps == 1u) ? 0u : 16u;

                wait_flag(PIPE_MTE2, PIPE_V, evM[s]);
                SetDeintSrcVAReg(offX[s]);
                scatter_vnchwconv_b32(VA0, VA2, reps, d8, d16);
                pipe_barrier(PIPE_V);
                if (st + D < totalSteps) set_flag(PIPE_V, PIPE_MTE2, evM[s]);

                if (isDivisor) {
                    vmul(pT1, pW0, pResRe,  reps, 1, 1, 1, 8, 8, 8);
                    vmul(pT2, pW1, pT3,     reps, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmla(pT1, pW1, pResIm,  reps, 1, 1, 1, 8, 8, 8);
                    vmla(pT2, pW0, pResNeg, reps, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                } else {
                    ComputeC64DivByStream8Op(pResRe, pResIm, pNegDst, pW0, pW1, pT1, pT2, pImPair, nullptr, reps);
                }

                if (st >= D) wait_flag(PIPE_MTE3, PIPE_V, evO[s]);
                SetReintDstVAReg(offO[s]);
                scatter_vnchwconv_b32(VA2, VA6, reps, d16, d8);
                set_flag(PIPE_V, PIPE_MTE3, evO[s]);
                wait_flag(PIPE_V, PIPE_MTE3, evO[s]);
                copy_ubuf_to_gm(og + static_cast<uint64_t>(rb) * M * 2ull,
                                reinterpret_cast<__ubuf__ void *>(offO[s]),
                                0, 1, static_cast<uint16_t>(rc * rowBlks), 0, 0);
                if (st + D < totalSteps) set_flag(PIPE_MTE3, PIPE_V, evO[s]);

                if (++s == D) s = 0u;
                if (++pm == D) pm = 0u;
            }
        } else {
            uint32_t curR = 0u, curC = 0u;
            uint32_t nxtR = (colTiles == 2u) ? (PRE_CAP >> 1u) : PRE_CAP;
            uint32_t nxtC = (colTiles == 2u) ? (PRE_CAP & 1u) : 0u;
            #pragma clang loop unroll(disable)
            for (uint32_t st = 0u; st < totalSteps; ++st) {
                if (st + PRE_CAP < totalSteps) {
                    if (st >= 1u) wait_flag(PIPE_V, PIPE_MTE2, evM[pm]);
                    const uint32_t ncol = nxtC * TILE;
                    const uint32_t ncur = ((M - ncol) < TILE) ? (M - ncol) : TILE;
                    const uint64_t nelem = (rStart + nxtR) * M + ncol;
                    if (mVecAligned) {
                        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offX[pm]),
                                        sg + (nelem << 1u), 0, 1, static_cast<uint16_t>(ncur >> 2u), 0, 0);
                    } else {
                        LoadC64(offX[pm], streamGm, nelem, ncur);
                    }
                    set_flag(PIPE_MTE2, PIPE_V, evM[pm]);
                    if (++nxtC == colTiles) { nxtC = 0u; ++nxtR; }
                }
                const uint32_t col0 = curC * TILE;
                const uint32_t cur  = ((M - col0) < TILE) ? (M - col0) : TILE;
                const uint8_t reps  = static_cast<uint8_t>(AlignUp32(cur, 64u) >> 6u);
                const uint16_t d8   = (reps == 1u) ? 0u : 8u;
                const uint16_t d16  = (reps == 1u) ? 0u : 16u;

                wait_flag(PIPE_MTE2, PIPE_V, evM[s]);
                SetDeintSrcVAReg(offX[s]);
                scatter_vnchwconv_b32(VA0, VA2, reps, d8, d16);
                pipe_barrier(PIPE_V);
                if (st + D < totalSteps) set_flag(PIPE_V, PIPE_MTE2, evM[s]);

                __ubuf__ float *pRR = pResRe  + col0;
                __ubuf__ float *pRI = pResIm  + col0;
                __ubuf__ float *pRN = pNegDst + col0;
                if (isDivisor) ComputeC64Precomp4Op(pW0, pW1, pRR, pRI, pRN, pT1, pT2, reps);
                else           ComputeC64DivByStream8Op(pRR, pRI, pRN, pW0, pW1, pT1, pT2, nullptr, nullptr, reps);

                if (st >= D) wait_flag(PIPE_MTE3, PIPE_V, evO[s]);
                SetReintDstVAReg(offO[s]);
                scatter_vnchwconv_b32(VA2, VA6, reps, d16, d8);
                set_flag(PIPE_V, PIPE_MTE3, evO[s]);
                wait_flag(PIPE_V, PIPE_MTE3, evO[s]);
                const uint64_t elem = (rStart + curR) * M + col0;
                if (mVecAligned) {
                    copy_ubuf_to_gm(og + (elem << 1u), reinterpret_cast<__ubuf__ void *>(offO[s]),
                                    0, 1, static_cast<uint16_t>(cur >> 2u), 0, 0);
                } else {
                    StoreC64(out_, elem, offO[s], cur);
                }
                if (st + D < totalSteps) set_flag(PIPE_MTE3, PIPE_V, evO[s]);

                if (++curC == colTiles) { curC = 0u; ++curR; }
                if (++s == D) s = 0u;
                if (++pm == D) pm = 0u;
            }
        }
    }

private:
    GM_ADDR dividend_;
    GM_ADDR divisor_;
    GM_ADDR out_;
    GM_ADDR tilingAddr_;
};

// KEY 4: CONTIG_STREAM C64 (C64_ARCH: 35=D2 2880, 34=D3 2048)
__aicore__ inline void RunContigC64(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
    const __gm__ uint32_t *tp = reinterpret_cast<const __gm__ uint32_t *>(tilingAddr);
    const uint32_t p0 = tp[0], p1 = tp[1];
    const uint32_t uShift = ((p0 >> 31u) != 0u) ? 11u : 6u;
    const uint32_t q = p0 & 0x7fffffffu;
    const uint32_t r = p1 & 0xffu, lastBlk = (p1 >> 8u) & 0xffu, finalTail = p1 >> 16u;
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const bool swapXY = ((bid & 1u) != 0u);
    const uint32_t totalBlks = lastBlk + 1u;
    const uint64_t totalLen = ((static_cast<uint64_t>(q) * totalBlks + r) << uShift) + finalTail;
    const uint32_t units = q + (bid < r ? 1u : 0u);
    const uint32_t tail = (bid == lastBlk) ? finalTail : 0u;
    const uint64_t start = (static_cast<uint64_t>(bid) * q + (bid < r ? bid : r)) << uShift;
    const uint64_t len = (static_cast<uint64_t>(units) << uShift) + tail;

    __gm__ float *xg = reinterpret_cast<__gm__ float *>(dividend);
    __gm__ float *yg = reinterpret_cast<__gm__ float *>(divisor);
    __gm__ float *og = reinterpret_cast<__gm__ float *>(out);

#if C64_ARCH == 34
    if (len == 0ull) return;
    // D=3, TILE=2048 (16KB exact bursts!), 5-buf vdiv/vsub overlap, PAD=256, mul-free loop, reg-VA (14.6KB .o!), split prologue!
    constexpr uint32_t TILE = 2048u;
    constexpr uint8_t  TILE_REPS = 32u;
    constexpr uint32_t RAW_B = TILE * 8u;
    constexpr uint32_t RAW_S = RAW_B + 256u;
    constexpr uint32_t FLT_B = TILE * 4u;
    constexpr uint32_t FLT_S = FLT_B + 256u;
    constexpr uint32_t offA = 9u * RAW_S;
    constexpr uint32_t offB = offA + FLT_S;
    constexpr uint32_t offC = offB + FLT_B;
    constexpr uint32_t offD = offC + FLT_S;
    constexpr uint32_t offT1 = offD + FLT_S;
    constexpr uint32_t offConst = offT1 + FLT_S;
    constexpr uint16_t TILE_BLKS = static_cast<uint16_t>(RAW_B >> 5u);
    __ubuf__ float *pA     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offA));
    __ubuf__ float *pB     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offB));
    __ubuf__ float *pC     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offC));
    __ubuf__ float *pD     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offD));
    __ubuf__ float *pT1    = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT1));
    __ubuf__ float *pConst = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offConst));

    const uint32_t numTiles = static_cast<uint32_t>((len + TILE - 1ull) / TILE);
    const uint32_t fullTiles = static_cast<uint32_t>(len / TILE);
    const uint32_t tailCur = static_cast<uint32_t>(len - static_cast<uint64_t>(fullTiles) * TILE);

    if (fullTiles > 0u) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(0ull), xg + start * 2ull, 0, 1, TILE_BLKS, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(3ull * RAW_S), yg + start * 2ull, 0, 1, TILE_BLKS, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    } else {
        LoadC64(0ull, dividend, start, tailCur);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        LoadC64(3ull * RAW_S, divisor, start, tailCur);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    }
    if (numTiles >= 2u) {
        const uint64_t o1 = start + TILE;
        if (1u < fullTiles) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(1ull * RAW_S), xg + o1 * 2ull, 0, 1, TILE_BLKS, 0, 0);
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(4ull * RAW_S), yg + o1 * 2ull, 0, 1, TILE_BLKS, 0, 0);
        } else {
            LoadC64(1ull * RAW_S, dividend, o1, tailCur);
            LoadC64(4ull * RAW_S, divisor, o1, tailCur);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    uint64_t dA0[8], dA1[8], dC0[8], dC1[8], sR0[8], sR1[8], dm[8];
    FillDeintVA(dA0, dA1, dm, dm, offA, offB, 0ull);
    FillDeintVA(dC0, dC1, dm, dm, offC, offD, 0ull);
    FillReintVA(dm, dm, sR0, sR1, 0ull, offB, offA);
    float constF = 1.0f;
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vector_dup(pConst, constF, 1, 1, 1, 8, 0);
    set_va_reg_sb(VA0, dA0); set_va_reg_sb(VA1, dA1);
    set_va_reg_sb(VA4, dC0); set_va_reg_sb(VA5, dC1);
    set_va_reg_sb(VA6, sR0); set_va_reg_sb(VA7, sR1);

    uint32_t m = 0u, pm = 2u;
    uint64_t ox = 0ull, oxP = 2ull * RAW_S;
    uint64_t off = start;
    __gm__ float *xgCur = xg + (start + 2ull * TILE) * 2ull;
    __gm__ float *ygCur = yg + (start + 2ull * TILE) * 2ull;
    __gm__ float *ogCur = og + start * 2ull;
    for (uint32_t it = 0u; it < fullTiles; ++it) {
        if (it + 2u < numTiles) {
            event_t evPM = static_cast<event_t>(pm);
            if (it >= 1u) wait_flag(PIPE_V, PIPE_MTE2, evPM);
            const uint64_t oyP = oxP + 3ull * RAW_S;
            if (it + 2u < fullTiles) {
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(oxP), xgCur, 0, 1, TILE_BLKS, 0, 0);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(oyP), ygCur, 0, 1, TILE_BLKS, 0, 0);
            } else {
                LoadC64(oxP, dividend, off + 2ull * TILE, tailCur);
                LoadC64(oyP, divisor, off + 2ull * TILE, tailCur);
            }
            set_flag(PIPE_MTE2, PIPE_V, evPM);
        }
        event_t evM = static_cast<event_t>(m);
        event_t evO = static_cast<event_t>(3u + m);
        const uint64_t oy = ox + 3ull * RAW_S;
        const uint64_t oo = ox + 6ull * RAW_S;

        wait_flag(PIPE_MTE2, PIPE_V, evM);
        SetDeintSrcVAReg(ox);
        scatter_vnchwconv_b32(VA0, VA2, TILE_REPS, 8, 16);
        if (it == 0u) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        SetDeintSrcVAReg(oy);
        scatter_vnchwconv_b32(VA4, VA2, TILE_REPS, 8, 16);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, evM);

        ComputeC64_5BufToBA(pA, pB, pC, pD, pT1, pConst, TILE_REPS);

        if (it >= 3u) wait_flag(PIPE_MTE3, PIPE_V, evO);
        SetReintDstVAReg(oo);
        scatter_vnchwconv_b32(VA2, VA6, TILE_REPS, 16, 8);
        set_flag(PIPE_V, PIPE_MTE3, evO);
        wait_flag(PIPE_V, PIPE_MTE3, evO);
        copy_ubuf_to_gm(ogCur, reinterpret_cast<__ubuf__ void *>(oo), 0, 1, TILE_BLKS, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, evO);

        off += TILE;
        xgCur += 2u * TILE;
        ygCur += 2u * TILE;
        ogCur += 2u * TILE;
        if (m == 2u) { m = 0u; ox = 0ull; } else { ++m; ox += RAW_S; }
        if (pm == 2u) { pm = 0u; oxP = 0ull; } else { ++pm; oxP += RAW_S; }
    }

    if (fullTiles < numTiles) {
        const uint32_t it = fullTiles;
        const uint64_t oy = ox + 3ull * RAW_S;
        const uint64_t oo = ox + 6ull * RAW_S;
        event_t evM = static_cast<event_t>(m);
        event_t evO = static_cast<event_t>(3u + m);
        const uint32_t nPad = AlignUp32(tailCur, 64u);
        const uint8_t reps = static_cast<uint8_t>(nPad >> 6u);
        wait_flag(PIPE_MTE2, PIPE_V, evM);
        SetDeintSrcVAReg(ox);
        if (reps == 1u) scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA0, VA2, reps, 8, 16);
        if (it == 0u) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        SetDeintSrcVAReg(oy);
        if (reps == 1u) scatter_vnchwconv_b32(VA4, VA2, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA4, VA2, reps, 8, 16);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, evM);
        ComputeC64_5BufToBA(pA, pB, pC, pD, pT1, pConst, reps);
        if (it >= 3u) wait_flag(PIPE_MTE3, PIPE_V, evO);
        SetReintDstVAReg(oo);
        if (reps == 1u) scatter_vnchwconv_b32(VA2, VA6, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA2, VA6, reps, 16, 8);
        set_flag(PIPE_V, PIPE_MTE3, evO);
        wait_flag(PIPE_V, PIPE_MTE3, evO);
        StoreC64(out, off, oo, tailCur);
        set_flag(PIPE_MTE3, PIPE_V, evO);
    }
    const uint32_t us = (numTiles < 3u) ? numTiles : 3u;
    for (uint32_t s = 0u; s < us; ++s) {
        wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(s));
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(3u + s));
    }
#elif C64_ARCH == 35
    if (len == 0ull) return;
    // D=2, TILE=2816 (44 reps, 22KB bursts), 16-bank vnchwconv + 4-quadrant bank-free! (188.5KB < 192KB!)
    // Quadrant map: A=0, B=256 (|0-256|=256!), C=128, D=384 (|128-384|=256!), T1=128, Const=256!
    constexpr uint32_t TILE = 2816u;
    constexpr uint8_t  TILE_REPS = 44u;
    constexpr uint32_t RAW_B = TILE * 8u;
    constexpr uint32_t FLT_B = TILE * 4u;
    constexpr uint32_t offA = 6u * RAW_B;                   // 135168 (%512 == 0)
    constexpr uint32_t offB = offA + FLT_B + 256u;          // 146688 (%512 == 256)
    constexpr uint32_t offC = offB + FLT_B + 384u;          // 158336 (%512 == 128)
    constexpr uint32_t offD = offC + FLT_B + 256u;          // 169856 (%512 == 384)
    constexpr uint32_t offT1 = offD + FLT_B + 256u;         // 181376 (%512 == 128)
    constexpr uint32_t offConst = offT1 + FLT_B + 128u;     // 192768 (%512 == 256 -> 193024 < 196608!)
    constexpr uint16_t TILE_BLKS = static_cast<uint16_t>(RAW_B >> 5u);
    __ubuf__ float *pA     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offA));
    __ubuf__ float *pB     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offB));
    __ubuf__ float *pC     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offC));
    __ubuf__ float *pD     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offD));
    __ubuf__ float *pT1    = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT1));
    __ubuf__ float *pConst = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offConst));

    const uint32_t numTiles = static_cast<uint32_t>((len + TILE - 1ull) / TILE);
    const uint32_t fullTiles = static_cast<uint32_t>(len / TILE);
    const uint32_t tailCur = static_cast<uint32_t>(len - static_cast<uint64_t>(fullTiles) * TILE);

    if (fullTiles > 0u) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(0ull), xg + start * 2ull, 0, 1, TILE_BLKS, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(2ull * RAW_B), yg + start * 2ull, 0, 1, TILE_BLKS, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    } else {
        LoadC64(0ull, dividend, start, tailCur);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        LoadC64(2ull * RAW_B, divisor, start, tailCur);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    }

    uint64_t dA0[8], dA1[8], dC0[8], dC1[8], sR0[8], sR1[8], dm[8];
    FillDeintVA(dA0, dA1, dm, dm, offA, offB, 0ull);
    FillDeintVA(dC0, dC1, dm, dm, offC, offD, 0ull);
    FillReintVA(dm, dm, sR0, sR1, 0ull, offB, offA);
    float constF = 1.0f;
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vector_dup(pConst, constF, 1, 1, 1, 8, 0);
    set_va_reg_sb(VA0, dA0); set_va_reg_sb(VA1, dA1);
    set_va_reg_sb(VA4, dC0); set_va_reg_sb(VA5, dC1);
    set_va_reg_sb(VA6, sR0); set_va_reg_sb(VA7, sR1);

    uint64_t off = start;
    __gm__ float *xgCur = xg + (start + TILE) * 2ull;
    __gm__ float *ygCur = yg + (start + TILE) * 2ull;
    __gm__ float *ogCur = og + start * 2ull;
    for (uint32_t it = 0u; it < fullTiles; ++it) {
        const uint32_t s = it & 1u, ns = s ^ 1u;
        const uint64_t ox = static_cast<uint64_t>(s) * RAW_B;
        const uint64_t oxN = static_cast<uint64_t>(ns) * RAW_B;
        event_t evS = static_cast<event_t>(s);
        event_t evNS = static_cast<event_t>(ns);
        if (it + 1u < numTiles) {
            if (it >= 1u) wait_flag(PIPE_V, PIPE_MTE2, evNS);
            if (it + 1u < fullTiles) {
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(oxN), xgCur, 0, 1, TILE_BLKS, 0, 0);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(oxN + 2ull * RAW_B), ygCur, 0, 1, TILE_BLKS, 0, 0);
            } else {
                LoadC64(oxN, dividend, off + TILE, tailCur);
                LoadC64(oxN + 2ull * RAW_B, divisor, off + TILE, tailCur);
            }
            set_flag(PIPE_MTE2, PIPE_V, evNS);
        }
        wait_flag(PIPE_MTE2, PIPE_V, evS);
        SetDeintSrcVAReg(ox);
        scatter_vnchwconv_b32(VA0, VA2, TILE_REPS, 8, 16);
        if (it == 0u) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        SetDeintSrcVAReg(ox + 2ull * RAW_B);
        scatter_vnchwconv_b32(VA4, VA2, TILE_REPS, 8, 16);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, evS);

        ComputeC64_5BufToBA(pA, pB, pC, pD, pT1, pConst, TILE_REPS);

        if (it >= 2u) wait_flag(PIPE_MTE3, PIPE_V, evS);
        SetReintDstVAReg(ox + 4ull * RAW_B);
        scatter_vnchwconv_b32(VA2, VA6, TILE_REPS, 16, 8);
        set_flag(PIPE_V, PIPE_MTE3, evS);
        wait_flag(PIPE_V, PIPE_MTE3, evS);
        copy_ubuf_to_gm(ogCur, reinterpret_cast<__ubuf__ void *>(ox + 4ull * RAW_B), 0, 1, TILE_BLKS, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, evS);

        off += TILE; xgCur += 2u * TILE; ygCur += 2u * TILE; ogCur += 2u * TILE;
    }

    if (fullTiles < numTiles) {
        const uint32_t it = fullTiles, s = it & 1u;
        const uint64_t ox = static_cast<uint64_t>(s) * RAW_B;
        event_t evS = static_cast<event_t>(s);
        const uint32_t nPad = AlignUp32(tailCur, 64u);
        const uint8_t reps = static_cast<uint8_t>(nPad >> 6u);
        const uint16_t d8 = (reps == 1u) ? 0u : 8u;
        const uint16_t d16 = (reps == 1u) ? 0u : 16u;
        wait_flag(PIPE_MTE2, PIPE_V, evS);
        SetDeintSrcVAReg(ox);
        scatter_vnchwconv_b32(VA0, VA2, reps, d8, d16);
        if (it == 0u) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        SetDeintSrcVAReg(ox + 2ull * RAW_B);
        scatter_vnchwconv_b32(VA4, VA2, reps, d8, d16);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, evS);
        ComputeC64_5BufToBA(pA, pB, pC, pD, pT1, pConst, reps);
        if (it >= 2u) wait_flag(PIPE_MTE3, PIPE_V, evS);
        SetReintDstVAReg(ox + 4ull * RAW_B);
        scatter_vnchwconv_b32(VA2, VA6, reps, d16, d8);
        set_flag(PIPE_V, PIPE_MTE3, evS);
        wait_flag(PIPE_V, PIPE_MTE3, evS);
        StoreC64(out, off, ox + 4ull * RAW_B, tailCur);
        set_flag(PIPE_MTE3, PIPE_V, evS);
    }
    const uint32_t us = (numTiles < 2u) ? numTiles : 2u;
    for (uint32_t s = 0u; s < us; ++s) {
        wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(s));
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(s));
    }
#elif C64_ARCH == 12
    if (len == 0ull) return;
    // D=2, TILE=3392 (53 ODD reps, 26.5 KB bursts!), single-tile in-place offO[s]=offX[s]! 190.5KB < 192KB!
    constexpr uint32_t TILE = 3392u;
    constexpr uint8_t  TILE_REPS = 53u;
    constexpr uint16_t TILE_BLKS = static_cast<uint16_t>((TILE * 8u) >> 5u);
    constexpr uint32_t RAW_B = TILE * 8u;
    constexpr uint32_t FLT_B = TILE * 4u;
    const uint32_t offX[2] = {0u * RAW_B, 1u * RAW_B}; // reused in-place as offO[2]!
    const uint32_t offY[2] = {2u * RAW_B, 3u * RAW_B};
    const uint32_t offA    = 4u * RAW_B;
    const uint32_t offB    = offA + FLT_B;
    const uint32_t offC    = offB + FLT_B + 256u;
    const uint32_t offD    = offC + FLT_B;
    const uint32_t offT1   = offD + FLT_B;
    const uint32_t offT2   = offT1 + FLT_B;
    const uint32_t offConst = offT2 + FLT_B;

    __ubuf__ float *pA     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offA));
    __ubuf__ float *pB     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offB));
    __ubuf__ float *pC     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offC));
    __ubuf__ float *pD     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offD));
    __ubuf__ float *pT1    = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT1));
    __ubuf__ float *pT2    = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT2));
    __ubuf__ float *pConst = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offConst));

    const event_t ev[2] = {EVENT_ID0, EVENT_ID1};
    const uint32_t numTiles = static_cast<uint32_t>((len + TILE - 1ull) / TILE);
    const uint32_t fullTiles = static_cast<uint32_t>(len / TILE);
    if (fullTiles > 0u) {
        LoadPairC64(offX[0], offY[0], xg + start * 2ull, yg + start * 2ull, TILE_BLKS, swapXY);
    } else {
        LoadC64(offX[0], dividend, start, static_cast<uint32_t>(len));
        LoadC64(offY[0], divisor, start, static_cast<uint32_t>(len));
    }
    set_flag(PIPE_MTE2, PIPE_V, ev[0]);

    uint64_t dA0[8], dA1[8], sX0[2][8], sX1[2][8];
    uint64_t dC0[8], dC1[8], sY0[2][8], sY1[2][8];
    uint64_t dO0[2][8], dO1[2][8], sR0[8], sR1[8];
    for (uint32_t k = 0u; k < 2u; ++k) {
        FillDeintVA(dA0, dA1, sX0[k], sX1[k], offA, offB, offX[k]);
        FillDeintVA(dC0, dC1, sY0[k], sY1[k], offC, offD, offY[k]);
        FillReintVA(dO0[k], dO1[k], sR0, sR1, offX[k], offB, offD);
    }
    float constF = 1.0f;
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vector_dup(pConst, constF, 1, 1, 1, 8, 0);
    set_va_reg_sb(VA0, dA0); set_va_reg_sb(VA1, dA1);
    set_va_reg_sb(VA4, dC0); set_va_reg_sb(VA5, dC1);
    set_va_reg_sb(VA6, sR0); set_va_reg_sb(VA7, sR1);

    for (uint32_t it = 0u; it < fullTiles; ++it) {
        const uint32_t s = it & 1u, ns = s ^ 1u;
        const uint64_t off = start + static_cast<uint64_t>(it) * TILE;
        if (it + 1u < numTiles) {
            if (it >= 1u) wait_flag(PIPE_MTE3, PIPE_MTE2, ev[ns]);
            const uint64_t noff = off + TILE;
            if (it + 1u < fullTiles) {
                LoadPairC64(offX[ns], offY[ns], xg + noff * 2ull, yg + noff * 2ull, TILE_BLKS, swapXY);
            } else {
                const uint32_t ncur = static_cast<uint32_t>(len - static_cast<uint64_t>(it + 1u) * TILE);
                LoadC64(offX[ns], dividend, noff, ncur);
                LoadC64(offY[ns], divisor, noff, ncur);
            }
            set_flag(PIPE_MTE2, PIPE_V, ev[ns]);
        }
        wait_flag(PIPE_MTE2, PIPE_V, ev[s]);
        set_va_reg_sb(VA2, sX0[s]); set_va_reg_sb(VA3, sX1[s]);
        scatter_vnchwconv_b32(VA0, VA2, TILE_REPS, 8, 16);
        set_va_reg_sb(VA2, sY0[s]); set_va_reg_sb(VA3, sY1[s]);
        scatter_vnchwconv_b32(VA4, VA2, TILE_REPS, 8, 16);
        pipe_barrier(PIPE_V);
        ComputeC64Lean4BarToBD(pA, pB, pC, pD, pT1, pT2, pConst, TILE_REPS);
        set_va_reg_sb(VA2, dO0[s]); set_va_reg_sb(VA3, dO1[s]);
        scatter_vnchwconv_b32(VA2, VA6, TILE_REPS, 16, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev[s]);
        wait_flag(PIPE_V, PIPE_MTE3, ev[s]);
        copy_ubuf_to_gm(og + off * 2ull, reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(offX[s])), 0, 1, TILE_BLKS, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev[s]);
    }
    if (fullTiles < numTiles) {
        const uint32_t it = fullTiles, s = it & 1u;
        const uint64_t off = start + static_cast<uint64_t>(it) * TILE;
        const uint32_t cur = static_cast<uint32_t>(len - static_cast<uint64_t>(it) * TILE);
        const uint32_t nPad = AlignUp32(cur, 64u);
        const uint8_t reps = static_cast<uint8_t>(nPad >> 6u);
        wait_flag(PIPE_MTE2, PIPE_V, ev[s]);
        set_va_reg_sb(VA2, sX0[s]); set_va_reg_sb(VA3, sX1[s]);
        if (reps == 1u) scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA0, VA2, reps, 8, 16);
        set_va_reg_sb(VA2, sY0[s]); set_va_reg_sb(VA3, sY1[s]);
        if (reps == 1u) scatter_vnchwconv_b32(VA4, VA2, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA4, VA2, reps, 8, 16);
        pipe_barrier(PIPE_V);
        ComputeC64Lean4BarToBD(pA, pB, pC, pD, pT1, pT2, pConst, reps);
        set_va_reg_sb(VA2, dO0[s]); set_va_reg_sb(VA3, dO1[s]);
        if (reps == 1u) scatter_vnchwconv_b32(VA2, VA6, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA2, VA6, reps, 16, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev[s]);
        wait_flag(PIPE_V, PIPE_MTE3, ev[s]);
        StoreC64(out, off, offX[s], cur);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev[s]);
    }
    const uint32_t us = (numTiles < 2u) ? numTiles : 2u;
    for (uint32_t s = 0u; s < us; ++s) wait_flag(PIPE_MTE3, PIPE_MTE2, ev[s]);
#elif C64_ARCH == 13
    if (len == 0ull) return;
    // D=3, TILE=2048 (EXACT 16KB bursts!), single-tile in-place offO[s]=offX[s]! 149KB < 192KB!
    constexpr uint32_t TILE = 2048u;
    constexpr uint8_t  TILE_REPS = 32u;
    constexpr uint16_t TILE_BLKS = static_cast<uint16_t>((TILE * 8u) >> 5u);
    constexpr uint32_t RAW_B = TILE * 8u;
    constexpr uint32_t FLT_B = TILE * 4u;
    constexpr uint32_t FLT_S = FLT_B + 256u;
    const uint32_t offX[3] = {0u * RAW_B, 1u * RAW_B, 2u * RAW_B}; // reused in-place as offO[3]!
    const uint32_t offY[3] = {3u * RAW_B, 4u * RAW_B, 5u * RAW_B};
    const uint32_t offA    = 6u * RAW_B;
    const uint32_t offB    = offA + FLT_S;
    const uint32_t offC    = offB + FLT_B;
    const uint32_t offD    = offC + FLT_S;
    const uint32_t offT1   = offD + FLT_S;
    const uint32_t offT2   = offT1 + FLT_S;
    const uint32_t offConst = offT2 + FLT_S;

    __ubuf__ float *pA     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offA));
    __ubuf__ float *pB     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offB));
    __ubuf__ float *pC     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offC));
    __ubuf__ float *pD     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offD));
    __ubuf__ float *pT1    = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT1));
    __ubuf__ float *pT2    = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT2));
    __ubuf__ float *pConst = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offConst));

    const event_t ev[3] = {EVENT_ID0, EVENT_ID1, EVENT_ID2};
    const uint32_t numTiles = static_cast<uint32_t>((len + TILE - 1ull) / TILE);
    const uint32_t fullTiles = static_cast<uint32_t>(len / TILE);
    const uint32_t preLoad = (numTiles < 2u) ? numTiles : 2u;

    for (uint32_t k = 0u; k < preLoad; ++k) {
        const uint64_t ok = start + static_cast<uint64_t>(k) * TILE;
        if (k < fullTiles) {
            LoadPairC64(offX[k], offY[k], xg + ok * 2ull, yg + ok * 2ull, TILE_BLKS, swapXY);
        } else {
            const uint32_t ck = static_cast<uint32_t>(len - static_cast<uint64_t>(k) * TILE);
            LoadC64(offX[k], dividend, ok, ck);
            LoadC64(offY[k], divisor, ok, ck);
        }
        set_flag(PIPE_MTE2, PIPE_V, ev[k]);
    }

    uint64_t dA0[8], dA1[8], sX0[3][8], sX1[3][8];
    uint64_t dC0[8], dC1[8], sY0[3][8], sY1[3][8];
    uint64_t dO0[3][8], dO1[3][8], sR0[8], sR1[8];
    for (uint32_t k = 0u; k < 3u; ++k) {
        FillDeintVA(dA0, dA1, sX0[k], sX1[k], offA, offB, offX[k]);
        FillDeintVA(dC0, dC1, sY0[k], sY1[k], offC, offD, offY[k]);
        FillReintVA(dO0[k], dO1[k], sR0, sR1, offX[k], offB, offD);
    }
    float constF = 1.0f;
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vector_dup(pConst, constF, 1, 1, 1, 8, 0);
    set_va_reg_sb(VA0, dA0); set_va_reg_sb(VA1, dA1);
    set_va_reg_sb(VA4, dC0); set_va_reg_sb(VA5, dC1);
    set_va_reg_sb(VA6, sR0); set_va_reg_sb(VA7, sR1);

    uint32_t m = 0u, pm = 2u;
    for (uint32_t it = 0u; it < fullTiles; ++it) {
        const uint64_t off = start + static_cast<uint64_t>(it) * TILE;
        if (it + 2u < numTiles) {
            if (it >= 1u) wait_flag(PIPE_MTE3, PIPE_MTE2, ev[pm]);
            const uint64_t noff = off + 2ull * TILE;
            if (it + 2u < fullTiles) {
                LoadPairC64(offX[pm], offY[pm], xg + noff * 2ull, yg + noff * 2ull, TILE_BLKS, swapXY);
            } else {
                const uint32_t ncur = static_cast<uint32_t>(len - static_cast<uint64_t>(it + 2u) * TILE);
                LoadC64(offX[pm], dividend, noff, ncur);
                LoadC64(offY[pm], divisor, noff, ncur);
            }
            set_flag(PIPE_MTE2, PIPE_V, ev[pm]);
        }
        wait_flag(PIPE_MTE2, PIPE_V, ev[m]);
        set_va_reg_sb(VA2, sX0[m]); set_va_reg_sb(VA3, sX1[m]);
        scatter_vnchwconv_b32(VA0, VA2, TILE_REPS, 8, 16);
        set_va_reg_sb(VA2, sY0[m]); set_va_reg_sb(VA3, sY1[m]);
        scatter_vnchwconv_b32(VA4, VA2, TILE_REPS, 8, 16);
        pipe_barrier(PIPE_V);
        ComputeC64Lean4BarToBD(pA, pB, pC, pD, pT1, pT2, pConst, TILE_REPS);
        set_va_reg_sb(VA2, dO0[m]); set_va_reg_sb(VA3, dO1[m]);
        scatter_vnchwconv_b32(VA2, VA6, TILE_REPS, 16, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev[m]);
        wait_flag(PIPE_V, PIPE_MTE3, ev[m]);
        copy_ubuf_to_gm(og + off * 2ull, reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(offX[m])), 0, 1, TILE_BLKS, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev[m]);
        m  = (m  == 2u) ? 0u : (m  + 1u);
        pm = (pm == 2u) ? 0u : (pm + 1u);
    }
    if (fullTiles < numTiles) {
        const uint32_t it = fullTiles;
        const uint64_t off = start + static_cast<uint64_t>(it) * TILE;
        const uint32_t cur = static_cast<uint32_t>(len - static_cast<uint64_t>(it) * TILE);
        const uint32_t nPad = AlignUp32(cur, 64u);
        const uint8_t reps = static_cast<uint8_t>(nPad >> 6u);
        wait_flag(PIPE_MTE2, PIPE_V, ev[m]);
        set_va_reg_sb(VA2, sX0[m]); set_va_reg_sb(VA3, sX1[m]);
        if (reps == 1u) scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA0, VA2, reps, 8, 16);
        set_va_reg_sb(VA2, sY0[m]); set_va_reg_sb(VA3, sY1[m]);
        if (reps == 1u) scatter_vnchwconv_b32(VA4, VA2, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA4, VA2, reps, 8, 16);
        pipe_barrier(PIPE_V);
        ComputeC64Lean4BarToBD(pA, pB, pC, pD, pT1, pT2, pConst, reps);
        set_va_reg_sb(VA2, dO0[m]); set_va_reg_sb(VA3, dO1[m]);
        if (reps == 1u) scatter_vnchwconv_b32(VA2, VA6, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA2, VA6, reps, 16, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev[m]);
        wait_flag(PIPE_V, PIPE_MTE3, ev[m]);
        StoreC64(out, off, offX[m], cur);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev[m]);
    }
    const uint32_t us = (numTiles < 3u) ? numTiles : 3u;
    for (uint32_t s = 0u; s < us; ++s) wait_flag(PIPE_MTE3, PIPE_MTE2, ev[s]);
#elif C64_ARCH == 6
    if (len == 0ull) return;
    // D=4, TILE=1472 (23 ODD reps, 11.5 KB)! 4 slots on BOTH MTE2 & MTE3, bitwise s=it&3, 177KB < 192KB!
    constexpr uint32_t TILE = 1472u;
    constexpr uint8_t  TILE_REPS = 23u;
    constexpr uint16_t TILE_BLKS = static_cast<uint16_t>((TILE * 8u) >> 5u);
    constexpr uint32_t RAW_B = TILE * 8u;
    constexpr uint32_t FLT_B = TILE * 4u;
    const uint32_t offX[4] = {0u * RAW_B, 1u * RAW_B, 2u * RAW_B, 3u * RAW_B};
    const uint32_t offY[4] = {4u * RAW_B, 5u * RAW_B, 6u * RAW_B, 7u * RAW_B};
    const uint32_t offO[4] = {8u * RAW_B, 9u * RAW_B, 10u * RAW_B, 11u * RAW_B};
    const uint32_t offA    = 12u * RAW_B;
    const uint32_t offB    = offA + FLT_B;
    const uint32_t offC    = offB + FLT_B + 256u;
    const uint32_t offD    = offC + FLT_B;
    const uint32_t offT1   = offD + FLT_B;
    const uint32_t offT2   = offT1 + FLT_B;
    const uint32_t offConst = offT2 + FLT_B;

    __ubuf__ float *pA     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offA));
    __ubuf__ float *pB     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offB));
    __ubuf__ float *pC     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offC));
    __ubuf__ float *pD     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offD));
    __ubuf__ float *pT1    = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT1));
    __ubuf__ float *pT2    = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT2));
    __ubuf__ float *pConst = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offConst));

    const event_t evM[4] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
    const event_t evO[4] = {EVENT_ID4, EVENT_ID5, EVENT_ID6, EVENT_ID7};
    const uint32_t numTiles = static_cast<uint32_t>((len + TILE - 1ull) / TILE);
    const uint32_t fullTiles = static_cast<uint32_t>(len / TILE);
    const uint32_t preLoad = (numTiles < 3u) ? numTiles : 3u;

    for (uint32_t k = 0u; k < preLoad; ++k) {
        const uint64_t ok = start + static_cast<uint64_t>(k) * TILE;
        if (k < fullTiles) {
            LoadPairC64(offX[k], offY[k], xg + ok * 2ull, yg + ok * 2ull, TILE_BLKS, swapXY);
        } else {
            const uint32_t ck = static_cast<uint32_t>(len - static_cast<uint64_t>(k) * TILE);
            LoadC64(offX[k], dividend, ok, ck);
            LoadC64(offY[k], divisor, ok, ck);
        }
        set_flag(PIPE_MTE2, PIPE_V, evM[k]);
    }

    uint64_t dA0[8], dA1[8], sX0[4][8], sX1[4][8];
    uint64_t dC0[8], dC1[8], sY0[4][8], sY1[4][8];
    uint64_t dO0[4][8], dO1[4][8], sR0[8], sR1[8];
    for (uint32_t k = 0u; k < 4u; ++k) {
        FillDeintVA(dA0, dA1, sX0[k], sX1[k], offA, offB, offX[k]);
        FillDeintVA(dC0, dC1, sY0[k], sY1[k], offC, offD, offY[k]);
        FillReintVA(dO0[k], dO1[k], sR0, sR1, offO[k], offB, offD);
    }
    float constF = 1.0f;
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vector_dup(pConst, constF, 1, 1, 1, 8, 0);
    set_va_reg_sb(VA0, dA0); set_va_reg_sb(VA1, dA1);
    set_va_reg_sb(VA4, dC0); set_va_reg_sb(VA5, dC1);
    set_va_reg_sb(VA6, sR0); set_va_reg_sb(VA7, sR1);

    for (uint32_t it = 0u; it < fullTiles; ++it) {
        const uint32_t s = it & 3u, pm = (it + 3u) & 3u;
        const uint64_t off = start + static_cast<uint64_t>(it) * TILE;
        if (it + 3u < numTiles) {
            if (it >= 1u) wait_flag(PIPE_V, PIPE_MTE2, evM[pm]);
            const uint64_t noff = off + 3ull * TILE;
            if (it + 3u < fullTiles) {
                LoadPairC64(offX[pm], offY[pm], xg + noff * 2ull, yg + noff * 2ull, TILE_BLKS, swapXY);
            } else {
                const uint32_t ncur = static_cast<uint32_t>(len - static_cast<uint64_t>(it + 3u) * TILE);
                LoadC64(offX[pm], dividend, noff, ncur);
                LoadC64(offY[pm], divisor, noff, ncur);
            }
            set_flag(PIPE_MTE2, PIPE_V, evM[pm]);
        }
        wait_flag(PIPE_MTE2, PIPE_V, evM[s]);
        set_va_reg_sb(VA2, sX0[s]); set_va_reg_sb(VA3, sX1[s]);
        scatter_vnchwconv_b32(VA0, VA2, TILE_REPS, 8, 16);
        set_va_reg_sb(VA2, sY0[s]); set_va_reg_sb(VA3, sY1[s]);
        scatter_vnchwconv_b32(VA4, VA2, TILE_REPS, 8, 16);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, evM[s]);
        ComputeC64Lean4BarToBD(pA, pB, pC, pD, pT1, pT2, pConst, TILE_REPS);
        if (it >= 4u) wait_flag(PIPE_MTE3, PIPE_V, evO[s]);
        set_va_reg_sb(VA2, dO0[s]); set_va_reg_sb(VA3, dO1[s]);
        scatter_vnchwconv_b32(VA2, VA6, TILE_REPS, 16, 8);
        set_flag(PIPE_V, PIPE_MTE3, evO[s]);
        wait_flag(PIPE_V, PIPE_MTE3, evO[s]);
        copy_ubuf_to_gm(og + off * 2ull, reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(offO[s])), 0, 1, TILE_BLKS, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, evO[s]);
    }
    if (fullTiles < numTiles) {
        const uint32_t it = fullTiles, s = it & 3u;
        const uint64_t off = start + static_cast<uint64_t>(it) * TILE;
        const uint32_t cur = static_cast<uint32_t>(len - static_cast<uint64_t>(it) * TILE);
        const uint32_t nPad = AlignUp32(cur, 64u);
        const uint8_t reps = static_cast<uint8_t>(nPad >> 6u);
        wait_flag(PIPE_MTE2, PIPE_V, evM[s]);
        set_va_reg_sb(VA2, sX0[s]); set_va_reg_sb(VA3, sX1[s]);
        if (reps == 1u) scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA0, VA2, reps, 8, 16);
        set_va_reg_sb(VA2, sY0[s]); set_va_reg_sb(VA3, sY1[s]);
        if (reps == 1u) scatter_vnchwconv_b32(VA4, VA2, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA4, VA2, reps, 8, 16);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, evM[s]);
        ComputeC64Lean4BarToBD(pA, pB, pC, pD, pT1, pT2, pConst, reps);
        if (it >= 4u) wait_flag(PIPE_MTE3, PIPE_V, evO[s]);
        set_va_reg_sb(VA2, dO0[s]); set_va_reg_sb(VA3, dO1[s]);
        if (reps == 1u) scatter_vnchwconv_b32(VA2, VA6, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA2, VA6, reps, 16, 8);
        set_flag(PIPE_V, PIPE_MTE3, evO[s]);
        wait_flag(PIPE_V, PIPE_MTE3, evO[s]);
        StoreC64(out, off, offO[s], cur);
        set_flag(PIPE_MTE3, PIPE_V, evO[s]);
    }
    const uint32_t us = (numTiles < 4u) ? numTiles : 4u;
    for (uint32_t s = 0u; s < us; ++s) { wait_flag(PIPE_V, PIPE_MTE2, evM[s]); wait_flag(PIPE_MTE3, PIPE_V, evO[s]); }
#elif C64_ARCH == 11
    if (len == 0ull) return;
    // D=2, TILE=2624 (20.5KB), SEPARATE offO[2] + Diamond 4KB (512 c64) head & 4KB tail!
    constexpr uint32_t TILE = 2624u;
    constexpr uint8_t  TILE_REPS = 41u;
    constexpr uint16_t TILE_BLKS = static_cast<uint16_t>((TILE * 8u) >> 5u);
    constexpr uint32_t RAW_B = TILE * 8u;
    constexpr uint32_t FLT_B = TILE * 4u;
    const uint32_t offX[2] = {0u * RAW_B, 1u * RAW_B};
    const uint32_t offY[2] = {2u * RAW_B, 3u * RAW_B};
    const uint32_t offO[2] = {4u * RAW_B, 5u * RAW_B};
    const uint32_t offA    = 6u * RAW_B;
    const uint32_t offB    = offA + FLT_B;
    const uint32_t offC    = offB + FLT_B + 256u;
    const uint32_t offD    = offC + FLT_B;
    const uint32_t offT1   = offD + FLT_B;
    const uint32_t offT2   = offT1 + FLT_B;
    const uint32_t offConst = offT2 + FLT_B;

    __ubuf__ float *pA     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offA));
    __ubuf__ float *pB     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offB));
    __ubuf__ float *pC     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offC));
    __ubuf__ float *pD     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offD));
    __ubuf__ float *pT1    = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT1));
    __ubuf__ float *pT2    = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT2));
    __ubuf__ float *pConst = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offConst));

    const event_t ev[2] = {EVENT_ID0, EVENT_ID1};
    const bool useDia = (len >= 512ull + TILE + 512ull);
    const uint32_t pre = useDia ? 512u : 0u;
    const uint64_t mainStart = start + pre;
    const uint64_t mainLen = len - pre;
    const uint32_t fullTiles = static_cast<uint32_t>(mainLen / TILE);
    const uint32_t remTail = static_cast<uint32_t>(mainLen - static_cast<uint64_t>(fullTiles) * TILE);
    const bool splitTail = useDia && (remTail > 512u);
    const uint32_t t0Len = splitTail ? (remTail - 512u) : remTail;
    const uint32_t t1Len = splitTail ? 512u : 0u;
    const uint32_t nExtra = (t0Len > 0u ? 1u : 0u) + (t1Len > 0u ? 1u : 0u);
    const uint32_t totalSteps = (pre > 0u ? 1u : 0u) + fullTiles + nExtra;

    if (pre > 0u) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(offX[0])), xg + start * 2ull, 0, 1, 128u, 0, 0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(offY[0])), yg + start * 2ull, 0, 1, 128u, 0, 0);
    } else if (fullTiles > 0u) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(offX[0])), xg + start * 2ull, 0, 1, TILE_BLKS, 0, 0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(offY[0])), yg + start * 2ull, 0, 1, TILE_BLKS, 0, 0);
    } else {
        LoadC64(offX[0], dividend, start, static_cast<uint32_t>(len));
        LoadC64(offY[0], divisor, start, static_cast<uint32_t>(len));
    }
    set_flag(PIPE_MTE2, PIPE_V, ev[0]);

    uint64_t dA0[8], dA1[8], sX0[2][8], sX1[2][8];
    uint64_t dC0[8], dC1[8], sY0[2][8], sY1[2][8];
    uint64_t dO0[2][8], dO1[2][8], sR0[8], sR1[8];
    for (uint32_t k = 0u; k < 2u; ++k) {
        FillDeintVA(dA0, dA1, sX0[k], sX1[k], offA, offB, offX[k]);
        FillDeintVA(dC0, dC1, sY0[k], sY1[k], offC, offD, offY[k]);
        FillReintVA(dO0[k], dO1[k], sR0, sR1, offO[k], offB, offD);
    }
    float constF = 1.0f;
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vector_dup(pConst, constF, 1, 1, 1, 8, 0);
    set_va_reg_sb(VA0, dA0); set_va_reg_sb(VA1, dA1);
    set_va_reg_sb(VA4, dC0); set_va_reg_sb(VA5, dC1);
    set_va_reg_sb(VA6, sR0); set_va_reg_sb(VA7, sR1);

    uint32_t step = 0u;
    if (pre > 0u) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(offX[1])), xg + mainStart * 2ull, 0, 1, TILE_BLKS, 0, 0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(offY[1])), yg + mainStart * 2ull, 0, 1, TILE_BLKS, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, ev[1]);
        wait_flag(PIPE_MTE2, PIPE_V, ev[0]);
        set_va_reg_sb(VA2, sX0[0]); set_va_reg_sb(VA3, sX1[0]);
        scatter_vnchwconv_b32(VA0, VA2, 8u, 8, 16);
        set_va_reg_sb(VA2, sY0[0]); set_va_reg_sb(VA3, sY1[0]);
        scatter_vnchwconv_b32(VA4, VA2, 8u, 8, 16);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, ev[0]);
        ComputeC64Lean4BarToBD(pA, pB, pC, pD, pT1, pT2, pConst, 8u);
        set_va_reg_sb(VA2, dO0[0]); set_va_reg_sb(VA3, dO1[0]);
        scatter_vnchwconv_b32(VA2, VA6, 8u, 16, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev[0]);
        wait_flag(PIPE_V, PIPE_MTE3, ev[0]);
        copy_ubuf_to_gm(og + start * 2ull, reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(offO[0])), 0, 1, 128u, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, ev[0]);
        step = 1u;
    }

    for (uint32_t it = 0u; it < fullTiles; ++it, ++step) {
        const uint32_t s = step & 1u, ns = s ^ 1u;
        const uint64_t off = mainStart + static_cast<uint64_t>(it) * TILE;
        if (step + 1u < totalSteps) {
            if (step >= 1u) wait_flag(PIPE_V, PIPE_MTE2, ev[ns]);
            const uint64_t noff = off + TILE;
            if (it + 1u < fullTiles) {
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(offX[ns])), xg + noff * 2ull, 0, 1, TILE_BLKS, 0, 0);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(offY[ns])), yg + noff * 2ull, 0, 1, TILE_BLKS, 0, 0);
            } else {
                LoadC64(offX[ns], dividend, noff, t0Len);
                LoadC64(offY[ns], divisor, noff, t0Len);
            }
            set_flag(PIPE_MTE2, PIPE_V, ev[ns]);
        }
        wait_flag(PIPE_MTE2, PIPE_V, ev[s]);
        set_va_reg_sb(VA2, sX0[s]); set_va_reg_sb(VA3, sX1[s]);
        scatter_vnchwconv_b32(VA0, VA2, TILE_REPS, 8, 16);
        set_va_reg_sb(VA2, sY0[s]); set_va_reg_sb(VA3, sY1[s]);
        scatter_vnchwconv_b32(VA4, VA2, TILE_REPS, 8, 16);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, ev[s]);
        ComputeC64Lean4BarToBD(pA, pB, pC, pD, pT1, pT2, pConst, TILE_REPS);
        if (step >= 2u) wait_flag(PIPE_MTE3, PIPE_V, ev[s]);
        set_va_reg_sb(VA2, dO0[s]); set_va_reg_sb(VA3, dO1[s]);
        scatter_vnchwconv_b32(VA2, VA6, TILE_REPS, 16, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev[s]);
        wait_flag(PIPE_V, PIPE_MTE3, ev[s]);
        copy_ubuf_to_gm(og + off * 2ull, reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(offO[s])), 0, 1, TILE_BLKS, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, ev[s]);
    }

    uint64_t tailOff = mainStart + static_cast<uint64_t>(fullTiles) * TILE;
    for (uint32_t e = 0u; e < nExtra; ++e, ++step) {
        const uint32_t s = step & 1u, ns = s ^ 1u;
        const uint32_t cur = (e == 0u) ? t0Len : t1Len;
        const uint32_t nPad = AlignUp32(cur, 64u);
        const uint8_t reps = static_cast<uint8_t>(nPad >> 6u);
        if (e + 1u < nExtra) {
            if (step >= 1u) wait_flag(PIPE_V, PIPE_MTE2, ev[ns]);
            LoadC64(offX[ns], dividend, tailOff + cur, t1Len);
            LoadC64(offY[ns], divisor, tailOff + cur, t1Len);
            set_flag(PIPE_MTE2, PIPE_V, ev[ns]);
        }
        wait_flag(PIPE_MTE2, PIPE_V, ev[s]);
        set_va_reg_sb(VA2, sX0[s]); set_va_reg_sb(VA3, sX1[s]);
        if (reps == 1u) scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA0, VA2, reps, 8, 16);
        set_va_reg_sb(VA2, sY0[s]); set_va_reg_sb(VA3, sY1[s]);
        if (reps == 1u) scatter_vnchwconv_b32(VA4, VA2, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA4, VA2, reps, 8, 16);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, ev[s]);
        ComputeC64Lean4BarToBD(pA, pB, pC, pD, pT1, pT2, pConst, reps);
        if (step >= 2u) wait_flag(PIPE_MTE3, PIPE_V, ev[s]);
        set_va_reg_sb(VA2, dO0[s]); set_va_reg_sb(VA3, dO1[s]);
        if (reps == 1u) scatter_vnchwconv_b32(VA2, VA6, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA2, VA6, reps, 16, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev[s]);
        wait_flag(PIPE_V, PIPE_MTE3, ev[s]);
        StoreC64(out, tailOff, offO[s], cur);
        set_flag(PIPE_MTE3, PIPE_V, ev[s]);
        tailOff += cur;
    }
    const uint32_t us = (totalSteps < 2u) ? totalSteps : 2u;
    for (uint32_t s = 0u; s < us; ++s) { wait_flag(PIPE_V, PIPE_MTE2, ev[s]); wait_flag(PIPE_MTE3, PIPE_V, ev[s]); }
#elif C64_ARCH == 2
    // D=3, TILE=1984 (31 ODD reps, 15.5 KB)
    constexpr uint32_t TILE = 1984u;
    constexpr uint8_t  TILE_REPS = 31u;
    constexpr uint16_t TILE_BLKS = static_cast<uint16_t>((TILE * 8u) >> 5u);
    constexpr uint32_t RAW_B = TILE * 8u;
    constexpr uint32_t FLT_B = TILE * 4u;
    const uint32_t offX[3] = {0u * RAW_B, 1u * RAW_B, 2u * RAW_B};
    const uint32_t offY[3] = {3u * RAW_B, 4u * RAW_B, 5u * RAW_B};
    const uint32_t offO[3] = {6u * RAW_B + C64_O_OFF, 7u * RAW_B + C64_O_OFF, 8u * RAW_B + C64_O_OFF};
    const uint32_t offA    = 9u * RAW_B + C64_O_OFF;
    const uint32_t offB    = offA + FLT_B;
    const uint32_t offC    = offB + FLT_B + 256u;
    const uint32_t offD    = offC + FLT_B;
    const uint32_t offT1   = offD + FLT_B;
    const uint32_t offT2   = offT1 + FLT_B;
    const uint32_t offConst = offT2 + FLT_B;

    __ubuf__ float *pA     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offA));
    __ubuf__ float *pB     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offB));
    __ubuf__ float *pC     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offC));
    __ubuf__ float *pD     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offD));
    __ubuf__ float *pT1    = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT1));
    __ubuf__ float *pT2    = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT2));
    __ubuf__ float *pConst = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offConst));

    const event_t evM[3] = {EVENT_ID0, EVENT_ID1, EVENT_ID2};
    const event_t evO[3] = {EVENT_ID3, EVENT_ID4, EVENT_ID5};
#if CONTIG_GRID_STRIDE_C64
    const uint32_t totalTiles = static_cast<uint32_t>((totalLen + TILE - 1ull) / TILE);
    const uint32_t numTiles = (bid < totalTiles) ? (1u + (totalTiles - 1u - bid) / totalBlks) : 0u;
    if (numTiles == 0u) return;
    const uint64_t lastOff = (static_cast<uint64_t>(numTiles - 1u) * totalBlks + bid) * TILE;
    const bool hasTail = (lastOff + TILE > totalLen);
    const uint32_t fullTiles = hasTail ? (numTiles - 1u) : numTiles;
    const uint32_t tailCur = hasTail ? static_cast<uint32_t>(totalLen - lastOff) : 0u;
    const uint64_t baseOff = static_cast<uint64_t>(bid) * TILE;
    const uint64_t tileStep = static_cast<uint64_t>(totalBlks) * TILE;
#else
    if (len == 0ull) return;
    const uint32_t numTiles = static_cast<uint32_t>((len + TILE - 1ull) / TILE);
    const uint32_t fullTiles = static_cast<uint32_t>(len / TILE);
    const uint32_t tailCur = static_cast<uint32_t>(len - static_cast<uint64_t>(fullTiles) * TILE);
    const uint64_t baseOff = start;
    const uint64_t tileStep = TILE;
#endif
    const uint32_t preLoad = (numTiles < 2u) ? numTiles : 2u;

    for (uint32_t k = 0u; k < preLoad; ++k) {
        const uint64_t ok = baseOff + static_cast<uint64_t>(k) * tileStep;
        if (k < fullTiles) {
            LoadPairC64(offX[k], offY[k], xg + ok * 2ull, yg + ok * 2ull, TILE_BLKS, swapXY);
        } else {
            LoadC64(offX[k], dividend, ok, tailCur);
            LoadC64(offY[k], divisor, ok, tailCur);
        }
        set_flag(PIPE_MTE2, PIPE_V, evM[k]);
    }

    uint64_t dA0[8], dA1[8], sX0[3][8], sX1[3][8];
    uint64_t dC0[8], dC1[8], sY0[3][8], sY1[3][8];
    uint64_t dO0[3][8], dO1[3][8], sR0[8], sR1[8];
    for (uint32_t k = 0u; k < 3u; ++k) {
        FillDeintVA(dA0, dA1, sX0[k], sX1[k], offA, offB, offX[k]);
        FillDeintVA(dC0, dC1, sY0[k], sY1[k], offC, offD, offY[k]);
        FillReintVA(dO0[k], dO1[k], sR0, sR1, offO[k], offB, offD);
    }
    float constF = 1.0f;
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vector_dup(pConst, constF, 1, 1, 1, 8, 0);
    set_va_reg_sb(VA0, dA0); set_va_reg_sb(VA1, dA1);
    set_va_reg_sb(VA4, dC0); set_va_reg_sb(VA5, dC1);
    set_va_reg_sb(VA6, sR0); set_va_reg_sb(VA7, sR1);

    uint32_t m = 0u, pm = 2u;
    for (uint32_t it = 0u; it < fullTiles; ++it) {
        const uint64_t off = baseOff + static_cast<uint64_t>(it) * tileStep;
        if (it + 2u < numTiles) {
            if (it >= 1u) wait_flag(PIPE_V, PIPE_MTE2, evM[pm]);
            const uint64_t noff = off + 2ull * tileStep;
            if (it + 2u < fullTiles) {
                LoadPairC64(offX[pm], offY[pm], xg + noff * 2ull, yg + noff * 2ull, TILE_BLKS, swapXY);
            } else {
                LoadC64(offX[pm], dividend, noff, tailCur);
                LoadC64(offY[pm], divisor, noff, tailCur);
            }
            set_flag(PIPE_MTE2, PIPE_V, evM[pm]);
        }
        wait_flag(PIPE_MTE2, PIPE_V, evM[m]);
        set_va_reg_sb(VA2, sX0[m]); set_va_reg_sb(VA3, sX1[m]);
        scatter_vnchwconv_b32(VA0, VA2, TILE_REPS, 8, 16);
        set_va_reg_sb(VA2, sY0[m]); set_va_reg_sb(VA3, sY1[m]);
        scatter_vnchwconv_b32(VA4, VA2, TILE_REPS, 8, 16);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, evM[m]);

        ComputeC64Lean4BarToBD(pA, pB, pC, pD, pT1, pT2, pConst, TILE_REPS);

        if (it >= 3u) wait_flag(PIPE_MTE3, PIPE_V, evO[m]);
        set_va_reg_sb(VA2, dO0[m]); set_va_reg_sb(VA3, dO1[m]);
        scatter_vnchwconv_b32(VA2, VA6, TILE_REPS, 16, 8);
        set_flag(PIPE_V, PIPE_MTE3, evO[m]);
        wait_flag(PIPE_V, PIPE_MTE3, evO[m]);
        copy_ubuf_to_gm(og + off * 2ull, reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(offO[m])), 0, 1, TILE_BLKS, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, evO[m]);

        m  = (m  == 2u) ? 0u : (m  + 1u);
        pm = (pm == 2u) ? 0u : (pm + 1u);
    }

    if (fullTiles < numTiles) {
        const uint32_t it = fullTiles;
        const uint64_t off = baseOff + static_cast<uint64_t>(it) * tileStep;
        const uint32_t cur = tailCur;
        const uint32_t nPad = AlignUp32(cur, 64u);
        const uint8_t reps = static_cast<uint8_t>(nPad >> 6u);
        wait_flag(PIPE_MTE2, PIPE_V, evM[m]);
        set_va_reg_sb(VA2, sX0[m]); set_va_reg_sb(VA3, sX1[m]);
        if (reps == 1u) scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA0, VA2, reps, 8, 16);
        set_va_reg_sb(VA2, sY0[m]); set_va_reg_sb(VA3, sY1[m]);
        if (reps == 1u) scatter_vnchwconv_b32(VA4, VA2, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA4, VA2, reps, 8, 16);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, evM[m]);
        ComputeC64Lean4BarToBD(pA, pB, pC, pD, pT1, pT2, pConst, reps);
        if (it >= 3u) wait_flag(PIPE_MTE3, PIPE_V, evO[m]);
        set_va_reg_sb(VA2, dO0[m]); set_va_reg_sb(VA3, dO1[m]);
        if (reps == 1u) scatter_vnchwconv_b32(VA2, VA6, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA2, VA6, reps, 16, 8);
        set_flag(PIPE_V, PIPE_MTE3, evO[m]);
        wait_flag(PIPE_V, PIPE_MTE3, evO[m]);
        StoreC64(out, off, offO[m], cur);
        set_flag(PIPE_MTE3, PIPE_V, evO[m]);
    }
    const uint32_t us = (numTiles < 3u) ? numTiles : 3u;
    for (uint32_t s = 0u; s < us; ++s) {
        wait_flag(PIPE_V, PIPE_MTE2, evM[s]);
        wait_flag(PIPE_MTE3, PIPE_V, evO[s]);
    }
#else
    // D=2: C64_ARCH==10 -> TILE=2048 (EXACT 16KB power-of-2!); else TILE=2624 (20.5KB ODD reps!)
#if C64_ARCH == 10
    constexpr uint32_t TILE = 2048u;
    constexpr uint8_t  TILE_REPS = 32u;
    constexpr uint32_t RAW_B = TILE * 8u;
    constexpr uint32_t FLT_B = TILE * 4u;
    constexpr uint32_t FLT_S = FLT_B + 256u; // 8448B (%512==256)
    const uint32_t offX[2] = {0u * RAW_B, 1u * RAW_B};
    const uint32_t offY[2] = {2u * RAW_B, 3u * RAW_B};
    const uint32_t offO[2] = {4u * RAW_B + C64_O_OFF, 5u * RAW_B + C64_O_OFF};
    const uint32_t offA    = 6u * RAW_B + C64_O_OFF;
    const uint32_t offB    = offA + FLT_S;
    const uint32_t offC    = offB + FLT_B;
    const uint32_t offD    = offC + FLT_S;
    const uint32_t offT1   = offD + FLT_S;
    const uint32_t offT2   = offT1 + FLT_S;
    const uint32_t offConst = offT2 + FLT_S;
#else
    constexpr uint32_t TILE = 2624u;
    constexpr uint8_t  TILE_REPS = 41u;
    constexpr uint32_t RAW_B = TILE * 8u;
    constexpr uint32_t FLT_B = TILE * 4u;
    const uint32_t offX[2] = {0u * RAW_B, 1u * RAW_B};
    const uint32_t offY[2] = {2u * RAW_B, 3u * RAW_B};
    const uint32_t offO[2] = {4u * RAW_B + C64_O_OFF, 5u * RAW_B + C64_O_OFF};
    const uint32_t offA    = 6u * RAW_B + C64_O_OFF;
    const uint32_t offB    = offA + FLT_B;
    const uint32_t offC    = offB + FLT_B + 256u;
    const uint32_t offD    = offC + FLT_B;
    const uint32_t offT1   = offD + FLT_B;
    const uint32_t offT2   = offT1 + FLT_B;
    const uint32_t offConst = offT2 + FLT_B;
#endif
    constexpr uint16_t TILE_BLKS = static_cast<uint16_t>((TILE * 8u) >> 5u);

    __ubuf__ float *pA     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offA));
    __ubuf__ float *pB     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offB));
    __ubuf__ float *pC     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offC));
    __ubuf__ float *pD     = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offD));
    __ubuf__ float *pT1    = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT1));
    __ubuf__ float *pT2    = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT2));
    __ubuf__ float *pConst = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offConst));

    const event_t ev[2] = {EVENT_ID0, EVENT_ID1};
#if CONTIG_GRID_STRIDE_C64
    const uint32_t totalTiles = static_cast<uint32_t>((totalLen + TILE - 1ull) / TILE);
    const uint32_t numTiles = (bid < totalTiles) ? (1u + (totalTiles - 1u - bid) / totalBlks) : 0u;
    if (numTiles == 0u) return;
    const uint64_t lastOff = (static_cast<uint64_t>(numTiles - 1u) * totalBlks + bid) * TILE;
    const bool hasTail = (lastOff + TILE > totalLen);
    const uint32_t fullTiles = hasTail ? (numTiles - 1u) : numTiles;
    const uint32_t tailCur = hasTail ? static_cast<uint32_t>(totalLen - lastOff) : 0u;
    const uint64_t baseOff = static_cast<uint64_t>(bid) * TILE;
    const uint64_t tileStep = static_cast<uint64_t>(totalBlks) * TILE;
#else
    if (len == 0ull) return;
    const uint32_t numTiles = static_cast<uint32_t>((len + TILE - 1ull) / TILE);
    const uint32_t fullTiles = static_cast<uint32_t>(len / TILE);
    const uint32_t tailCur = static_cast<uint32_t>(len - static_cast<uint64_t>(fullTiles) * TILE);
    const uint64_t baseOff = start;
    const uint64_t tileStep = TILE;
#endif
    if (fullTiles > 0u) {
        LoadPairC64(offX[0], offY[0], xg + baseOff * 2ull, yg + baseOff * 2ull, TILE_BLKS, swapXY);
    } else {
        LoadC64(offX[0], dividend, baseOff, tailCur);
        LoadC64(offY[0], divisor, baseOff, tailCur);
    }
    set_flag(PIPE_MTE2, PIPE_V, ev[0]);

    uint64_t dA0[8], dA1[8], sX0[2][8], sX1[2][8];
    uint64_t dC0[8], dC1[8], sY0[2][8], sY1[2][8];
    uint64_t dO0[2][8], dO1[2][8], sR0[8], sR1[8];
    for (uint32_t k = 0u; k < 2u; ++k) {
        FillDeintVA(dA0, dA1, sX0[k], sX1[k], offA, offB, offX[k]);
        FillDeintVA(dC0, dC1, sY0[k], sY1[k], offC, offD, offY[k]);
        FillReintVA(dO0[k], dO1[k], sR0, sR1, offO[k], offB, offD);
    }
    float constF = 1.0f;
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vector_dup(pConst, constF, 1, 1, 1, 8, 0);
    set_va_reg_sb(VA0, dA0); set_va_reg_sb(VA1, dA1);
    set_va_reg_sb(VA4, dC0); set_va_reg_sb(VA5, dC1);
    set_va_reg_sb(VA6, sR0); set_va_reg_sb(VA7, sR1);

    for (uint32_t it = 0u; it < fullTiles; ++it) {
        const uint32_t s = it & 1u, ns = s ^ 1u;
        const uint64_t off = baseOff + static_cast<uint64_t>(it) * tileStep;
        if (it + 1u < numTiles) {
            if (it >= 1u) wait_flag(PIPE_V, PIPE_MTE2, ev[ns]);
            const uint64_t noff = off + tileStep;
            if (it + 1u < fullTiles) {
                LoadPairC64(offX[ns], offY[ns], xg + noff * 2ull, yg + noff * 2ull, TILE_BLKS, swapXY);
            } else {
                LoadC64(offX[ns], dividend, noff, tailCur);
                LoadC64(offY[ns], divisor, noff, tailCur);
            }
            set_flag(PIPE_MTE2, PIPE_V, ev[ns]);
        }
        wait_flag(PIPE_MTE2, PIPE_V, ev[s]);
        set_va_reg_sb(VA2, sX0[s]); set_va_reg_sb(VA3, sX1[s]);
        scatter_vnchwconv_b32(VA0, VA2, TILE_REPS, 8, 16);
        set_va_reg_sb(VA2, sY0[s]); set_va_reg_sb(VA3, sY1[s]);
        scatter_vnchwconv_b32(VA4, VA2, TILE_REPS, 8, 16);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, ev[s]);

        ComputeC64Lean4BarToBD(pA, pB, pC, pD, pT1, pT2, pConst, TILE_REPS);

        if (it >= 2u) wait_flag(PIPE_MTE3, PIPE_V, ev[s]);
        set_va_reg_sb(VA2, dO0[s]); set_va_reg_sb(VA3, dO1[s]);
        scatter_vnchwconv_b32(VA2, VA6, TILE_REPS, 16, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev[s]);
        wait_flag(PIPE_V, PIPE_MTE3, ev[s]);
        copy_ubuf_to_gm(og + off * 2ull, reinterpret_cast<__ubuf__ void *>(static_cast<uint64_t>(offO[s])), 0, 1, TILE_BLKS, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, ev[s]);
    }

    if (fullTiles < numTiles) {
        const uint32_t it = fullTiles;
        const uint32_t s = it & 1u;
        const uint64_t off = baseOff + static_cast<uint64_t>(it) * tileStep;
        const uint32_t cur = tailCur;
        const uint32_t nPad = AlignUp32(cur, 64u);
        const uint8_t reps = static_cast<uint8_t>(nPad >> 6u);
        wait_flag(PIPE_MTE2, PIPE_V, ev[s]);
        set_va_reg_sb(VA2, sX0[s]); set_va_reg_sb(VA3, sX1[s]);
        if (reps == 1u) scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA0, VA2, reps, 8, 16);
        set_va_reg_sb(VA2, sY0[s]); set_va_reg_sb(VA3, sY1[s]);
        if (reps == 1u) scatter_vnchwconv_b32(VA4, VA2, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA4, VA2, reps, 8, 16);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, ev[s]);
        ComputeC64Lean4BarToBD(pA, pB, pC, pD, pT1, pT2, pConst, reps);
        if (it >= 2u) wait_flag(PIPE_MTE3, PIPE_V, ev[s]);
        set_va_reg_sb(VA2, dO0[s]); set_va_reg_sb(VA3, dO1[s]);
        if (reps == 1u) scatter_vnchwconv_b32(VA2, VA6, 1, 0, 0);
        else            scatter_vnchwconv_b32(VA2, VA6, reps, 16, 8);
        set_flag(PIPE_V, PIPE_MTE3, ev[s]);
        wait_flag(PIPE_V, PIPE_MTE3, ev[s]);
        StoreC64(out, off, offO[s], cur);
        set_flag(PIPE_MTE3, PIPE_V, ev[s]);
    }
    const uint32_t us = (numTiles < 2u) ? numTiles : 2u;
    for (uint32_t s = 0u; s < us; ++s) {
        wait_flag(PIPE_V, PIPE_MTE2, ev[s]);
        wait_flag(PIPE_MTE3, PIPE_V, ev[s]);
    }
#endif
}

// KEY 1: Generalized Class Template for TINY C64 (<= 1024 complex64 elems)
// Fast zero-scalar-copy paths for SAME, SCALAR_DIVISOR, SCALAR_DIVIDEND + general 2D UB gather.
template <bool EnableFastPaths = true>
class TinyComplex64DivKernel {
public:
    __aicore__ inline void Init(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
        dividend_ = dividend; divisor_ = divisor; out_ = out;
        const __gm__ uint32_t *tp = reinterpret_cast<const __gm__ uint32_t *>(tilingAddr);
        outN_ = tp[0]; outM_ = tp[1]; n0_ = tp[2]; m0_ = tp[3];
        n1_ = tp[4]; m1_ = tp[5]; sub_ = tp[6];
    }

    __aicore__ inline void Process() {
        const uint32_t cnt = outN_ * outM_;
        if (cnt == 0u) return;
        const uint32_t nPad = AlignUp32(cnt, 64u);
        const uint8_t reps = static_cast<uint8_t>(nPad >> 6u);
        const uint32_t rawB = nPad * 8u, fltB = nPad * 4u;
        const uint32_t offX = 0u, offY = rawB;
        const uint32_t offA = 2u * rawB, offB = offA + fltB, offC = offB + fltB, offD = offC + fltB;
        const uint32_t offT1 = offD + fltB, offT2 = offT1 + fltB, offOne = offT2 + fltB;
        const uint32_t xSrcOff = offOne + 256u;
        const uint32_t ySrcOff = xSrcOff + AlignUp32(n0_ * m0_ * 8u, 32u);

        float oneF = 1.0f;
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vector_dup(reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offOne)), oneF, 1, 1, 1, 8, 0);

        if constexpr (EnableFastPaths) {
            if (sub_ == TINY_SAME) {
                RawLoadBaseBlk(offX, dividend_, cnt * 8u);
                RawLoadBaseBlk(offY, divisor_,  cnt * 8u);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                DeinterleaveC64(offA, offB, offX, nPad);
                DeinterleaveC64(offC, offD, offY, nPad);
                pipe_barrier(PIPE_V);
            } else if (sub_ == TINY_SCALAR_DIVISOR || sub_ == TINY_SCALAR_DIVIDEND) {
                const bool isScDivisor = (sub_ == TINY_SCALAR_DIVISOR);
                GM_ADDR vecGm = isScDivisor ? dividend_ : divisor_;
                GM_ADDR scGm  = isScDivisor ? divisor_  : dividend_;
                RawLoadBaseBlk(offX, vecGm, cnt * 8u);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                RawLoadBaseBlk(xSrcOff, scGm, 8u);
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
                float scRe = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(xSrcOff))[0];
                float scIm = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(xSrcOff))[1];
                const uint64_t dstRe = isScDivisor ? offC : offA;
                const uint64_t dstIm = isScDivisor ? offD : offB;
                vector_dup(reinterpret_cast<__ubuf__ float *>(dstRe), scRe, reps, 1, 1, 8, 0);
                vector_dup(reinterpret_cast<__ubuf__ float *>(dstIm), scIm, reps, 1, 1, 8, 0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                DeinterleaveC64(isScDivisor ? offA : offC, isScDivisor ? offB : offD, offX, nPad);
                pipe_barrier(PIPE_V);
            } else {
                LoadAndGather2D(offX, offY, offA, offB, offC, offD, xSrcOff, ySrcOff, nPad);
            }
        } else {
            LoadAndGather2D(offX, offY, offA, offB, offC, offD, xSrcOff, ySrcOff, nPad);
        }

        ComputeC64Lean4Bar(reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offA)),
                           reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offB)),
                           reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offC)),
                           reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offD)),
                           reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT1)),
                           reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT2)),
                           reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offOne)), reps);
        ReinterleaveC64(offX, offT1, offT2, nPad);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        StoreC64(out_, 0ull, offX, cnt);
    }

private:
    __aicore__ inline void LoadAndGather2D(uint32_t offX, uint32_t offY, uint32_t offA, uint32_t offB,
                                           uint32_t offC, uint32_t offD, uint32_t xSrcOff, uint32_t ySrcOff,
                                           uint32_t nPad) {
        RawLoadBaseBlk(xSrcOff, dividend_, n0_ * m0_ * 8u);
        RawLoadBaseBlk(ySrcOff, divisor_,  n1_ * m1_ * 8u);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        __ubuf__ uint64_t *pXR64 = reinterpret_cast<__ubuf__ uint64_t *>(static_cast<uint64_t>(xSrcOff));
        __ubuf__ uint64_t *pYR64 = reinterpret_cast<__ubuf__ uint64_t *>(static_cast<uint64_t>(ySrcOff));
        __ubuf__ uint64_t *pXE64 = reinterpret_cast<__ubuf__ uint64_t *>(static_cast<uint64_t>(offX));
        __ubuf__ uint64_t *pYE64 = reinterpret_cast<__ubuf__ uint64_t *>(static_cast<uint64_t>(offY));
        for (uint32_t r = 0u; r < outN_; ++r) {
            const uint32_t r0 = (n0_ == 1u) ? 0u : r;
            const uint32_t r1 = (n1_ == 1u) ? 0u : r;
            const uint32_t base = r * outM_;
            for (uint32_t c = 0u; c < outM_; ++c) {
                pXE64[base + c] = pXR64[r0 * m0_ + ((m0_ == 1u) ? 0u : c)];
                pYE64[base + c] = pYR64[r1 * m1_ + ((m1_ == 1u) ? 0u : c)];
            }
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        DeinterleaveC64(offA, offB, offX, nPad);
        DeinterleaveC64(offC, offD, offY, nPad);
        pipe_barrier(PIPE_V);
    }

    GM_ADDR dividend_;
    GM_ADDR divisor_;
    GM_ADDR out_;
    uint32_t outN_, outM_, n0_, m0_, n1_, m1_, sub_;
};

// KEY 8: Generalized Complex64 Stream & Fallback Kernel
// Handles GEN_TINY (tiny <=1024), 1D SCALAR_DIVISOR/DIVIDEND, BCAST_COL, and huge-M/general 2D fallback.
class Complex64BcastStreamKernel {
public:
    __aicore__ inline void Init(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
        dividend_ = dividend; divisor_ = divisor; out_ = out; tilingAddr_ = tilingAddr;
    }

    __aicore__ inline void Process() const {
        const __gm__ uint32_t *tp = reinterpret_cast<const __gm__ uint32_t *>(tilingAddr_);
        const uint32_t p7 = tp[7];
        const uint32_t mode = p7 & 0xfu;
        if (mode == GEN_TINY) {
            TinyComplex64DivKernel<true> tinyKernel;
            tinyKernel.Init(dividend_, divisor_, out_, tilingAddr_);
            tinyKernel.Process();
            return;
        }
        if (mode == GEN_SCALAR_DIVISOR || mode == GEN_SCALAR_DIVIDEND) {
            RunScalar1D(mode == GEN_SCALAR_DIVISOR);
            return;
        }
        const uint32_t outN = tp[0], outM = tp[1], n0 = tp[2], m0 = tp[3], n1 = tp[4], m1 = tp[5];
        const uint32_t q = tp[6], r = p7 >> 4u;
        const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t nRows = q + (bid < r ? 1u : 0u);
        if (nRows == 0u || outM == 0u) return;
        const uint32_t rStart = bid * q + (bid < r ? bid : r);
        if (n0 == outN && n1 == outN && ((m0 == outM && m1 == 1u) || (m0 == 1u && m1 == outM))) {
            RunBcastCol(outM, rStart, nRows, m0 == 1u);
            return;
        }
        RunFallback2D(outM, n0, m0, n1, m1, rStart, nRows);
    }

private:

    __attribute__((noinline)) __aicore__ void RunScalar1D(bool isScDsr) const {
        const __gm__ uint32_t *tp = reinterpret_cast<const __gm__ uint32_t *>(tilingAddr_);
        const uint32_t q = tp[0], r = tp[1], lastBlk = tp[2], finalTail = tp[3];
        const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t units = q + (bid < r ? 1u : 0u);
        const uint32_t tail  = (bid == lastBlk) ? finalTail : 0u;
        const uint64_t start = (static_cast<uint64_t>(bid) * q + (bid < r ? bid : r)) << 6u;
        const uint64_t len   = (static_cast<uint64_t>(units) << 6u) + tail;
        if (len == 0ull) return;

        constexpr uint32_t TILE = 2048u;
        constexpr uint32_t RAW_S = TILE * 8u + 256u; // 16640
        constexpr uint32_t FLT_S = TILE * 4u + 256u; // 8448
        constexpr uint16_t TILE_BLKS = static_cast<uint16_t>((TILE * 8u) >> 5u);
        const uint64_t offX[2] = {0ull, RAW_S};
        const uint64_t offO[2] = {2ull * RAW_S, 3ull * RAW_S};
        const uint64_t offA   = 4ull * RAW_S;
        const uint64_t offB   = offA + FLT_S;
        const uint64_t offC   = offB + FLT_S;
        const uint64_t offD   = offC + FLT_S;
        const uint64_t offT1  = offD + FLT_S;
        const uint64_t offT2  = offT1 + FLT_S;
        const uint64_t offOne = offT2 + FLT_S;
        const uint64_t offSc  = offOne + 256ull; // ~117KB < 192KB

        GM_ADDR vecGm = isScDsr ? dividend_ : divisor_;
        GM_ADDR scGm  = isScDsr ? divisor_  : dividend_;
        __gm__ float *vg = reinterpret_cast<__gm__ float *>(vecGm);
        __gm__ float *og = reinterpret_cast<__gm__ float *>(out_);

        const uint32_t fullTiles = static_cast<uint32_t>(len / TILE);
        const uint32_t tailCur   = static_cast<uint32_t>(len - static_cast<uint64_t>(fullTiles) * TILE);
        const uint32_t numTiles  = fullTiles + (tailCur > 0u ? 1u : 0u);

        RawLoadBaseBlk(offSc, scGm, 8u);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        if (fullTiles > 0u) copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offX[0]), vg + start * 2ull, 0, 1, TILE_BLKS, 0, 0);
        else                LoadC64(offX[0], vecGm, start, tailCur);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        float oneF = 1.0f;
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vector_dup(reinterpret_cast<__ubuf__ float *>(offOne), oneF, 1, 1, 1, 8, 0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        float sRe = reinterpret_cast<__ubuf__ float *>(offSc)[0];
        float sIm = reinterpret_cast<__ubuf__ float *>(offSc)[1];
        const float den = sRe * sRe + sIm * sIm;
        const bool fastDsr = isScDsr && (den >= 1e-30f);
        float ic = fastDsr ? (sRe / den) : 0.0f;
        float id = fastDsr ? (sIm / den) : 0.0f;
        __ubuf__ float *pA   = reinterpret_cast<__ubuf__ float *>(offA);
        __ubuf__ float *pB   = reinterpret_cast<__ubuf__ float *>(offB);
        __ubuf__ float *pC   = reinterpret_cast<__ubuf__ float *>(offC);
        __ubuf__ float *pD   = reinterpret_cast<__ubuf__ float *>(offD);
        __ubuf__ float *pT1  = reinterpret_cast<__ubuf__ float *>(offT1);
        __ubuf__ float *pT2  = reinterpret_cast<__ubuf__ float *>(offT2);
        __ubuf__ float *pOne = reinterpret_cast<__ubuf__ float *>(offOne);
        pipe_barrier(PIPE_V);

        const event_t ev[2] = {EVENT_ID0, EVENT_ID1};
        #pragma clang loop unroll(disable)
        for (uint32_t it = 0u; it < numTiles; ++it) {
            const uint32_t s = it & 1u, ns = s ^ 1u;
            const uint64_t off = start + static_cast<uint64_t>(it) * TILE;
            const bool isFull = (it < fullTiles);
            const uint32_t cur = isFull ? TILE : tailCur;
            const uint32_t nPad = AlignUp32(cur, 64u);
            const uint8_t reps = static_cast<uint8_t>(nPad >> 6u);
            if (it + 1u < numTiles) {
                if (it >= 1u) wait_flag(PIPE_V, PIPE_MTE2, ev[ns]);
                const uint64_t noff = off + TILE;
                if (it + 1u < fullTiles) copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offX[ns]), vg + noff * 2ull, 0, 1, TILE_BLKS, 0, 0);
                else                     LoadC64(offX[ns], vecGm, noff, tailCur);
                set_flag(PIPE_MTE2, PIPE_V, ev[ns]);
            }
            wait_flag(PIPE_MTE2, PIPE_V, ev[s]);
            if (isScDsr) DeinterleaveC64(offA, offB, offX[s], nPad);
            else         DeinterleaveC64(offC, offD, offX[s], nPad);
            pipe_barrier(PIPE_V);
            if (it + 2u < numTiles) set_flag(PIPE_V, PIPE_MTE2, ev[s]);

            if (fastDsr) {
                vmuls(pT1, pA, ic, reps, 1, 1, 8, 8);
                vmuls(pT2, pB, ic, reps, 1, 1, 8, 8);
                vmuls(pC,  pB, id, reps, 1, 1, 8, 8);
                vmuls(pD,  pA, id, reps, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(pT1, pT1, pC, reps, 1, 1, 1, 8, 8, 8);
                vsub(pT2, pT2, pD, reps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            } else {
                if (isScDsr) {
                    vector_dup(pC, sRe, reps, 1, 1, 8, 0);
                    vector_dup(pD, sIm, reps, 1, 1, 8, 0);
                } else {
                    vector_dup(pA, sRe, reps, 1, 1, 8, 0);
                    vector_dup(pB, sIm, reps, 1, 1, 8, 0);
                }
                pipe_barrier(PIPE_V);
                ComputeC64Lean4Bar(pA, pB, pC, pD, pT1, pT2, pOne, reps);
            }
            if (it >= 2u) wait_flag(PIPE_MTE3, PIPE_V, ev[s]);
            ReinterleaveC64(offO[s], offT1, offT2, nPad);
            set_flag(PIPE_V, PIPE_MTE3, ev[s]);
            wait_flag(PIPE_V, PIPE_MTE3, ev[s]);
            if (isFull) copy_ubuf_to_gm(og + off * 2ull, reinterpret_cast<__ubuf__ void *>(offO[s]), 0, 1, TILE_BLKS, 0, 0);
            else        StoreC64(out_, off, offO[s], cur);
            if (it + 2u < numTiles) set_flag(PIPE_MTE3, PIPE_V, ev[s]);
        }
    }

    __attribute__((noinline)) __aicore__ void RunBcastCol(uint32_t outM, uint32_t rStart, uint32_t nRows, bool colRev) const {
        GM_ADDR matGm = colRev ? divisor_  : dividend_;
        GM_ADDR colGm = colRev ? dividend_ : divisor_;
        constexpr uint32_t TILE  = 2048u;
        constexpr uint32_t RAW_S = TILE * 8u + 256u; // 16640
        constexpr uint32_t FLT_S = TILE * 4u + 256u; // 8448
        const uint64_t offX[2] = {0ull, RAW_S};
        const uint64_t offO[2] = {2ull * RAW_S, 3ull * RAW_S};
        const uint64_t offA   = 4ull * RAW_S;
        const uint64_t offB   = offA + FLT_S;
        const uint64_t offC   = offB + FLT_S;
        const uint64_t offD   = offC + FLT_S;
        const uint64_t offT1  = offD + FLT_S;
        const uint64_t offT2  = offT1 + FLT_S;
        const uint64_t offOne = offT2 + FLT_S;
        const uint64_t offCol = offOne + 256ull; // 128*8 = 1KB -> ~118.5KB < 192KB

        float oneF = 1.0f;
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        __ubuf__ float *pA   = reinterpret_cast<__ubuf__ float *>(offA);
        __ubuf__ float *pB   = reinterpret_cast<__ubuf__ float *>(offB);
        __ubuf__ float *pC   = reinterpret_cast<__ubuf__ float *>(offC);
        __ubuf__ float *pD   = reinterpret_cast<__ubuf__ float *>(offD);
        __ubuf__ float *pT1  = reinterpret_cast<__ubuf__ float *>(offT1);
        __ubuf__ float *pT2  = reinterpret_cast<__ubuf__ float *>(offT2);
        __ubuf__ float *pOne = reinterpret_cast<__ubuf__ float *>(offOne);
        __ubuf__ float *pCol = reinterpret_cast<__ubuf__ float *>(offCol);
        vector_dup(pOne, oneF, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);

        const uint32_t colTiles = (outM + TILE - 1u) / TILE;
        const event_t ev[2] = {EVENT_ID0, EVENT_ID1};
        #pragma clang loop unroll(disable)
        for (uint32_t base = 0u; base < nRows; base += 128u) {
            const uint32_t curC = ((nRows - base) < 128u) ? (nRows - base) : 128u;
            LoadC64(offCol, colGm, rStart + base, curC);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
            const uint32_t cur0 = (outM < TILE) ? outM : TILE;
            LoadC64(offX[0], matGm, static_cast<uint64_t>(rStart + base) * outM, cur0);
            set_flag(PIPE_MTE2, PIPE_V, ev[0]);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);

            const uint32_t totalSteps = curC * colTiles;
            uint32_t j = 0u, ct = 0u;
            #pragma clang loop unroll(disable)
            for (uint32_t st = 0u; st < totalSteps; ++st) {
                const uint32_t s = st & 1u, ns = s ^ 1u;
                const uint32_t col0 = ct * TILE;
                const uint32_t cur = ((outM - col0) < TILE) ? (outM - col0) : TILE;
                const uint32_t nPad = AlignUp32(cur, 64u);
                const uint8_t reps = static_cast<uint8_t>(nPad >> 6u);
                if (st + 1u < totalSteps) {
                    if (st >= 1u) wait_flag(PIPE_V, PIPE_MTE2, ev[ns]);
                    const uint32_t nct = (ct + 1u < colTiles) ? (ct + 1u) : 0u;
                    const uint32_t nj  = (ct + 1u < colTiles) ? j : (j + 1u);
                    const uint32_t ncol0 = nct * TILE;
                    const uint32_t ncur = ((outM - ncol0) < TILE) ? (outM - ncol0) : TILE;
                    LoadC64(offX[ns], matGm, static_cast<uint64_t>(rStart + base + nj) * outM + ncol0, ncur);
                    set_flag(PIPE_MTE2, PIPE_V, ev[ns]);
                }
                wait_flag(PIPE_MTE2, PIPE_V, ev[s]);
                if (!colRev) DeinterleaveC64(offA, offB, offX[s], nPad);
                else         DeinterleaveC64(offC, offD, offX[s], nPad);
                pipe_barrier(PIPE_V);
                if (st + 2u < totalSteps) set_flag(PIPE_V, PIPE_MTE2, ev[s]);

                float sRe = pCol[2u * j];
                float sIm = pCol[2u * j + 1u];
                const float den = sRe * sRe + sIm * sIm;
                if (!colRev && den >= 1e-30f) {
                    float ic = sRe / den, id = sIm / den;
                    vmuls(pT1, pA, ic, reps, 1, 1, 8, 8);
                    vmuls(pT2, pB, ic, reps, 1, 1, 8, 8);
                    vmuls(pC,  pB, id, reps, 1, 1, 8, 8);
                    vmuls(pD,  pA, id, reps, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadd(pT1, pT1, pC, reps, 1, 1, 1, 8, 8, 8);
                    vsub(pT2, pT2, pD, reps, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                } else {
                    if (!colRev) { vector_dup(pC, sRe, reps, 1, 1, 8, 0); vector_dup(pD, sIm, reps, 1, 1, 8, 0); }
                    else         { vector_dup(pA, sRe, reps, 1, 1, 8, 0); vector_dup(pB, sIm, reps, 1, 1, 8, 0); }
                    pipe_barrier(PIPE_V);
                    ComputeC64Lean4Bar(pA, pB, pC, pD, pT1, pT2, pOne, reps);
                }
                if (st >= 2u) wait_flag(PIPE_MTE3, PIPE_V, ev[s]);
                ReinterleaveC64(offO[s], offT1, offT2, nPad);
                set_flag(PIPE_V, PIPE_MTE3, ev[s]);
                wait_flag(PIPE_V, PIPE_MTE3, ev[s]);
                StoreC64(out_, static_cast<uint64_t>(rStart + base + j) * outM + col0, offO[s], cur);
                if (st + 2u < totalSteps) set_flag(PIPE_MTE3, PIPE_V, ev[s]);
                if (++ct == colTiles) { ct = 0u; ++j; }
            }
            if (base + 128u < nRows) pipe_barrier(PIPE_ALL);
        }
    }

    __attribute__((noinline)) __aicore__ void RunFallback2D(uint32_t outM, uint32_t n0, uint32_t m0,
                                                            uint32_t n1, uint32_t m1, uint32_t rStart, uint32_t nRows) const {
        const uint32_t rEnd = rStart + nRows;
        float oneF = 1.0f;
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        constexpr uint32_t TILE = 4096u, RAW_B = TILE * 8u, FLT_B = TILE * 4u;
        const uint32_t offX = 64u, offY = 64u + RAW_B;
        const uint32_t offA = 64u + 2u * RAW_B, offB = offA + FLT_B, offC = offB + FLT_B, offD = offC + FLT_B;
        const uint32_t offT1 = offD + FLT_B, offT2 = offT1 + FLT_B, offOne = offT2 + FLT_B;
        vector_dup(reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offOne)), oneF, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        #pragma clang loop unroll(disable)
        for (uint32_t rr = rStart; rr < rEnd; ++rr) {
            const uint64_t r0 = (n0 == 1u) ? 0ull : static_cast<uint64_t>(rr);
            const uint64_t r1 = (n1 == 1u) ? 0ull : static_cast<uint64_t>(rr);
            float av = 0.0f, bv = 0.0f, cv = 1.0f, dv = 0.0f;
            if (m0 == 1u) {
                LoadC64(32ull, dividend_, r0, 1u);
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                av = reinterpret_cast<__ubuf__ float *>(32ull)[0]; bv = reinterpret_cast<__ubuf__ float *>(32ull)[1];
            }
            if (m1 == 1u) {
                LoadC64(32ull, divisor_, r1, 1u);
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                cv = reinterpret_cast<__ubuf__ float *>(32ull)[0]; dv = reinterpret_cast<__ubuf__ float *>(32ull)[1];
            }
            #pragma clang loop unroll(disable)
            for (uint32_t col0 = 0u; col0 < outM; col0 += TILE) {
                const uint32_t cur = ((outM - col0) < TILE) ? (outM - col0) : TILE;
                const uint32_t nPad = AlignUp32(cur, 64u);
                const uint8_t reps = static_cast<uint8_t>(nPad >> 6u);
                if (m0 != 1u) LoadC64(offX, dividend_, r0 * m0 + col0, cur);
                if (m1 != 1u) LoadC64(offY, divisor_, r1 * m1 + col0, cur);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                if (m0 == 1u) { vector_dup(reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offA)), av, reps, 1, 1, 8, 0); vector_dup(reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offB)), bv, reps, 1, 1, 8, 0); }
                else          { DeinterleaveC64(offA, offB, offX, nPad); }
                if (m1 == 1u) { vector_dup(reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offC)), cv, reps, 1, 1, 8, 0); vector_dup(reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offD)), dv, reps, 1, 1, 8, 0); }
                else          { DeinterleaveC64(offC, offD, offY, nPad); }
                pipe_barrier(PIPE_V);
                ComputeC64Lean4Bar(reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offA)),
                                   reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offB)),
                                   reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offC)),
                                   reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offD)),
                                   reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT1)),
                                   reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offT2)),
                                   reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(offOne)), reps);
                ReinterleaveC64(offX, offT1, offT2, nPad);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                StoreC64(out_, static_cast<uint64_t>(rr) * outM + col0, offX, cur);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            }
        }
    }

    GM_ADDR dividend_;
    GM_ADDR divisor_;
    GM_ADDR out_;
    GM_ADDR tilingAddr_;
};

__aicore__ inline void RunBcastGenC64(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tilingAddr) {
    Complex64BcastStreamKernel kernel;
    kernel.Init(dividend, divisor, out, tilingAddr);
    kernel.Process();
}

#endif

}  // namespace

#ifndef F32_AIV_ONLY
#define F32_AIV_ONLY 0
#endif
#ifndef C64_AIV_ONLY
#define C64_AIV_ONLY 0
#endif

extern "C" __global__ __aicore__ void complex_div(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                                  GM_ADDR workspace, GM_ADDR tiling) {
#if ORIG_DTYPE_DIVIDEND == DT_FLOAT16
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#elif ORIG_DTYPE_DIVIDEND == DT_FLOAT
#if F32_AIV_ONLY
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#endif
#else
#if C64_AIV_ONLY
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#endif
#endif
    REGISTER_TILING_DEFAULT(ComplexDivTilingData);
    (void)workspace;
#if (ORIG_DTYPE_DIVIDEND == DT_FLOAT16) || (ORIG_DTYPE_DIVIDEND == DT_FLOAT)
    if TILING_KEY_IS(0) {
        TinyScalarDivKernel<RealT, false> kernel;
        kernel.Init(dividend, divisor, out, tiling);
        kernel.Process();
    } else if TILING_KEY_IS(1) {
        TinyColDivKernel<RealT, false> kernel;
        kernel.Init(dividend, divisor, out, tiling);
        kernel.Process();
    } else if TILING_KEY_IS(2) {
        TinyColDivKernel<RealT, true> kernel;
        kernel.Init(dividend, divisor, out, tiling);
        kernel.Process();
    } else if TILING_KEY_IS(3) {
        RunBcastOuterReal(dividend, divisor, out, tiling);
    } else if TILING_KEY_IS(4) {
        RunBcastRowPreloadReal(dividend, divisor, out, tiling);
    } else if TILING_KEY_IS(5) {
        RunBcastRowReal(dividend, divisor, out, tiling);
    } else if TILING_KEY_IS(6) {
        RunGenStreamReal(dividend, divisor, out, tiling);
    } else if TILING_KEY_IS(7) {
        RunBcastGenReal(dividend, divisor, out, tiling);
    }
#else
    if TILING_KEY_IS(0) {
        TinyScalarDivC64Kernel kernel;
        kernel.Init(dividend, divisor, out, tiling);
        kernel.Process();
    } else if TILING_KEY_IS(1) {
        TinyColDivC64Kernel kernel;
        kernel.Init(dividend, divisor, out, tiling);
        kernel.Process();
    } else if TILING_KEY_IS(2) {
        Complex64BcastOuterKernel kernel;
        kernel.Init(dividend, divisor, out, tiling);
        kernel.Process();
    } else if TILING_KEY_IS(3) {
        Complex64RowPreloadKernel kernel;
        kernel.Init(dividend, divisor, out, tiling);
        kernel.Process();
    } else if TILING_KEY_IS(4) {
        Complex64RowDivisorBigKernel kernel;
        kernel.Init(dividend, divisor, out, tiling);
        kernel.Process();
    } else if TILING_KEY_IS(5) {
        Complex64RowDividendBigKernel kernel;
        kernel.Init(dividend, divisor, out, tiling);
        kernel.Process();
    } else if TILING_KEY_IS(6) {
        Complex64RowGeneralKernel kernel;
        kernel.Init(dividend, divisor, out, tiling);
        kernel.Process();
    } else if TILING_KEY_IS(7) {
        RunContigC64(dividend, divisor, out, tiling);
    } else if TILING_KEY_IS(8) {
        RunBcastGenC64(dividend, divisor, out, tiling);
    }
#endif
}
