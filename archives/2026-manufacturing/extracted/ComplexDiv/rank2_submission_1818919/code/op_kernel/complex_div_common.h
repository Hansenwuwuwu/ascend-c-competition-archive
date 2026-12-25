// Shared Level-0 CCE helpers: 2D Padded Multi-Row DMA, 1D Gather, vbrcb, 1-Step & 2-Step Complex Transpose
#pragma once

#include "kernel_operator.h"
#include "complex_div_tiling.h"

namespace ComplexDivCommon {

using namespace AscendC;

template <typename T, typename Dummy = void>
struct DtypeKind {
    static constexpr uint32_t value = 1U;  // half
};
template <typename Dummy>
struct DtypeKind<float, Dummy> {
    static constexpr uint32_t value = 2U;  // float
};
template <typename Dummy>
struct DtypeKind<void, Dummy> {
    static constexpr uint32_t value = 3U;  // complex64
};

template <typename T>
__aicore__ inline __ubuf__ T *UbPtr(uint32_t byteOff) {
    return reinterpret_cast<__ubuf__ T *>(get_imm(0) + byteOff);
}

template <typename RealT>
__aicore__ inline void SetFullMask() {
    if constexpr (sizeof(RealT) == 2) {
        set_vector_mask(~0ULL, ~0ULL);
    } else {
        set_vector_mask(0ULL, ~0ULL);
    }
}

template <typename RealT>
__aicore__ inline void SetRowMask(uint32_t n) {
    if constexpr (sizeof(RealT) == 4) {
        if (n >= 64U) {
            set_vector_mask(0ULL, ~0ULL);
        } else {
            set_vector_mask(0ULL, (1ULL << n) - 1ULL);
        }
    } else {
        if (n >= 128U) {
            set_vector_mask(~0ULL, ~0ULL);
        } else if (n >= 64U) {
            set_vector_mask((1ULL << (n - 64U)) - 1ULL, ~0ULL);
        } else {
            set_vector_mask(0ULL, (1ULL << n) - 1ULL);
        }
    }
}

__aicore__ inline void LoadBytes(__ubuf__ void *dst, __gm__ const void *src, uint32_t bytes) {
    __ubuf__ uint8_t *d = reinterpret_cast<__ubuf__ uint8_t *>(dst);
    __gm__ uint8_t *s = const_cast<__gm__ uint8_t *>(reinterpret_cast<__gm__ const uint8_t *>(src));
    if (((reinterpret_cast<uint64_t>(s) | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
        copy_gm_to_ubuf(d, s, 0, 1U, static_cast<uint16_t>(bytes >> 5), 0U, 0U);
    } else {
        copy_gm_to_ubuf_align_b8(d, s, 0, 1U, bytes, 0U, 0U, 0U, 0U);
    }
}

__aicore__ inline void StoreBytes(__gm__ void *dst, __ubuf__ const void *src, uint32_t bytes) {
    __gm__ uint8_t *d = reinterpret_cast<__gm__ uint8_t *>(dst);
    __ubuf__ uint8_t *s = const_cast<__ubuf__ uint8_t *>(reinterpret_cast<__ubuf__ const uint8_t *>(src));
    if (((reinterpret_cast<uint64_t>(d) | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
        copy_ubuf_to_gm(d, s, 0, 1U, static_cast<uint16_t>(bytes >> 5), 0U, 0U);
    } else {
        copy_ubuf_to_gm_align_b8(d, s, 0, 1U, bytes, 0U, 0U, 0U, 0U);
    }
}

template <uint32_t ElemBytes>
__aicore__ inline void LoadRows2D(
    __ubuf__ void *dst, __gm__ const void *src, uint32_t numRows, uint32_t outM, uint32_t rowPitchElems) {
    uint32_t rowBytes = outM * ElemBytes;
    uint32_t pitchBytes = rowPitchElems * ElemBytes;
    if ((rowBytes & 31U) == 0U) {
        uint16_t rowBlks = static_cast<uint16_t>(rowBytes >> 5);
        uint16_t extraBlks = static_cast<uint16_t>((pitchBytes - rowBytes) >> 5);
        __ubuf__ uint8_t *d = reinterpret_cast<__ubuf__ uint8_t *>(dst);
        __gm__ uint8_t *s = const_cast<__gm__ uint8_t *>(reinterpret_cast<__gm__ const uint8_t *>(src));
        if (extraBlks == 0U) {
            copy_gm_to_ubuf(d, s, 0, 1U, static_cast<uint16_t>(numRows * rowBlks), 0U, 0U);
        } else {
            copy_gm_to_ubuf(d, s, 0, static_cast<uint16_t>(numRows), rowBlks, 0U, extraBlks);
        }
    } else {
        uint32_t ceilBlks = (rowBytes + 31U) >> 5;
        uint32_t extraBlks = (pitchBytes >> 5) - ceilBlks;
        if constexpr (ElemBytes == 2U) {
            copy_gm_to_ubuf_align_b16(
                reinterpret_cast<__ubuf__ half *>(dst),
                const_cast<__gm__ half *>(reinterpret_cast<__gm__ const half *>(src)),
                0, static_cast<uint16_t>(numRows), rowBytes, 0U, 0U, 0U, extraBlks);
        } else {
            copy_gm_to_ubuf_align_b32(
                reinterpret_cast<__ubuf__ float *>(dst),
                const_cast<__gm__ float *>(reinterpret_cast<__gm__ const float *>(src)),
                0, static_cast<uint16_t>(numRows), rowBytes, 0U, 0U, 0U, extraBlks);
        }
    }
}

template <uint32_t ElemBytes>
__aicore__ inline void StoreRows2D(
    __gm__ void *dst, __ubuf__ const void *src, uint32_t numRows, uint32_t outM, uint32_t rowPitchElems) {
    uint32_t rowBytes = outM * ElemBytes;
    uint32_t pitchBytes = rowPitchElems * ElemBytes;
    if ((rowBytes & 31U) == 0U) {
        uint16_t rowBlks = static_cast<uint16_t>(rowBytes >> 5);
        uint16_t extraBlks = static_cast<uint16_t>((pitchBytes - rowBytes) >> 5);
        __gm__ uint8_t *d = reinterpret_cast<__gm__ uint8_t *>(dst);
        __ubuf__ uint8_t *s = const_cast<__ubuf__ uint8_t *>(reinterpret_cast<__ubuf__ const uint8_t *>(src));
        if (extraBlks == 0U) {
            copy_ubuf_to_gm(d, s, 0, 1U, static_cast<uint16_t>(numRows * rowBlks), 0U, 0U);
        } else {
            copy_ubuf_to_gm(d, s, 0, static_cast<uint16_t>(numRows), rowBlks, extraBlks, 0U);
        }
    } else {
        uint32_t ceilBlks = (rowBytes + 31U) >> 5;
        uint32_t extraBlks = (pitchBytes >> 5) - ceilBlks;
        if constexpr (ElemBytes == 2U) {
            copy_ubuf_to_gm_align_b16(
                reinterpret_cast<__gm__ half *>(dst),
                const_cast<__ubuf__ half *>(reinterpret_cast<__ubuf__ const half *>(src)),
                0, static_cast<uint16_t>(numRows), rowBytes, 0U, 0U, extraBlks, 0U);
        } else {
            copy_ubuf_to_gm_align_b32(
                reinterpret_cast<__gm__ float *>(dst),
                const_cast<__ubuf__ float *>(reinterpret_cast<__ubuf__ const float *>(src)),
                0, static_cast<uint16_t>(numRows), rowBytes, 0U, 0U, extraBlks, 0U);
        }
    }
}

template <typename ValT>
__aicore__ inline void GatherElems(__ubuf__ ValT *dst, __ubuf__ const ValT *srcBase, __ubuf__ uint32_t *idxBuf, uint8_t rep) {
    uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(srcBase));
    if constexpr (sizeof(ValT) == 2U) {
        vgather(reinterpret_cast<__ubuf__ uint16_t *>(dst), idxBuf, baseAddr, 8U, rep);
    } else {
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(dst), idxBuf, baseAddr, 8U, rep);
    }
}

__aicore__ inline void ReplicateUbRow(__ubuf__ void *buf, uint32_t rowBytes, uint32_t rowsPerTile) {
    __ubuf__ uint8_t *p = reinterpret_cast<__ubuf__ uint8_t *>(buf);
    uint32_t blks = rowBytes >> 5;
    uint32_t done = 1U;
    while (done < rowsPerTile) {
        uint32_t chunk = (done * 2U <= rowsPerTile) ? done : (rowsPerTile - done);
        copy_ubuf_to_ubuf(p + done * rowBytes, p, 0, 1U, static_cast<uint16_t>(chunk * blks), 0U, 0U);
        pipe_barrier(PIPE_V);
        done += chunk;
    }
}

__aicore__ inline void ExpandScalarsB32(__ubuf__ float *dst, __ubuf__ float *src, uint32_t curR, uint32_t rowBlks) {
    uint8_t rep = static_cast<uint8_t>((curR + 7U) >> 3);
    __ubuf__ uint32_t *d32 = reinterpret_cast<__ubuf__ uint32_t *>(dst);
    __ubuf__ uint32_t *s32 = reinterpret_cast<__ubuf__ uint32_t *>(src);
    for (uint32_t j = 0U; j < rowBlks; ++j) {
        vbrcb(d32 + j * 8U, s32, static_cast<uint16_t>(rowBlks), static_cast<uint16_t>(8U * rowBlks), rep);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ inline void ExpandScalarsB16(__ubuf__ half *dst, __ubuf__ half *src, uint32_t curR, uint32_t rowBlks) {
    uint8_t rep = static_cast<uint8_t>((curR + 7U) >> 3);
    __ubuf__ uint16_t *d16 = reinterpret_cast<__ubuf__ uint16_t *>(dst);
    __ubuf__ uint16_t *s16 = reinterpret_cast<__ubuf__ uint16_t *>(src);
    for (uint32_t j = 0U; j < rowBlks; ++j) {
        vbrcb(d16 + j * 16U, s16, static_cast<uint16_t>(rowBlks), static_cast<uint16_t>(8U * rowBlks), rep);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ inline void VectorFillRangeI32(__ubuf__ int32_t *base, uint32_t start, uint32_t len, int32_t val) {
    uint32_t cur = start;
    uint32_t end = start + len;
    while (cur < end) {
        uint32_t blk = cur & ~63U;
        uint32_t lo = cur - blk;
        uint32_t hi = (end - blk < 64U) ? (end - blk) : 64U;
        if (lo == 0U && hi == 64U) {
            uint32_t fullReps = (end - cur) >> 6U;
            set_vector_mask(0ULL, ~0ULL);
            vector_dup(base + blk, val, static_cast<uint8_t>(fullReps), 1U, 1U, 8U, 0U);
            cur += fullReps << 6U;
        } else {
            uint64_t m = ((hi == 64U) ? ~0ULL : ((1ULL << hi) - 1ULL)) & ~((1ULL << lo) - 1ULL);
            set_vector_mask(0ULL, m);
            vector_dup(base + blk, val, 1U, 1U, 1U, 8U, 0U);
            cur = blk + hi;
        }
    }
}

__aicore__ inline void VectorAddsRangeI32(__ubuf__ int32_t *base, uint32_t start, uint32_t len, int32_t delta) {
    uint32_t cur = start;
    uint32_t end = start + len;
    while (cur < end) {
        uint32_t blk = cur & ~63U;
        uint32_t lo = cur - blk;
        uint32_t hi = (end - blk < 64U) ? (end - blk) : 64U;
        if (lo == 0U && hi == 64U) {
            uint32_t fullReps = (end - cur) >> 6U;
            set_vector_mask(0ULL, ~0ULL);
            vadds(base + blk, base + blk, delta, static_cast<uint8_t>(fullReps), 1, 1, 8, 8);
            cur += fullReps << 6U;
        } else {
            uint64_t m = ((hi == 64U) ? ~0ULL : ((1ULL << hi) - 1ULL)) & ~((1ULL << lo) - 1ULL);
            set_vector_mask(0ULL, m);
            vadds(base + blk, base + blk, delta, 1U, 1, 1, 8, 8);
            cur = blk + hi;
        }
    }
}

__aicore__ inline void BuildModRampIdx(__ubuf__ int32_t *ubIdx, uint32_t rowGroup, uint32_t rowLen, int32_t stepBytes, uint32_t padTotal) {
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        *(ubIdx + i) = i * stepBytes;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    // Grow 8 -> 64 inside first 256B block using masks
    set_vector_mask(0ULL, 0x00FFULL);
    vadds(ubIdx + 8,  ubIdx, 8  * stepBytes, 1U, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(ubIdx + 16, ubIdx, 16 * stepBytes, 1U, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(ubIdx + 32, ubIdx, 32 * stepBytes, 1U, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, ~0ULL);
    uint32_t done = 64U;
    while (done < padTotal) {
        uint32_t chunk = (done * 2U <= padTotal) ? done : (padTotal - done);
        uint8_t rep = static_cast<uint8_t>((chunk + 63U) >> 6U);
        vadds(ubIdx + done, ubIdx, static_cast<int32_t>(done) * stepBytes, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        done += chunk;
    }
    uint32_t grpTotal = rowGroup * rowLen;
    int32_t rowSpanBytes = static_cast<int32_t>(rowLen) * stepBytes;
    for (uint32_t g = 1U; g < rowGroup; ++g) {
        VectorAddsRangeI32(ubIdx, g * rowLen, rowLen, -static_cast<int32_t>(g) * rowSpanBytes);
    }
    if (grpTotal < padTotal) {
        VectorFillRangeI32(ubIdx, grpTotal, padTotal - grpTotal, 0);
    }
    set_vector_mask(0ULL, ~0ULL);
    pipe_barrier(PIPE_V);
}

__aicore__ inline uint32_t Pos1Step(uint32_t r) {
    return (r & ~63U) | ((r & 3U) << 4U) | ((r >> 2U) & 15U);
}

__aicore__ inline void Preload1StepVA(
    __ubuf__ float *a, __ubuf__ float *b,
    __ubuf__ float *ubSplit, __ubuf__ float *ubMerge,
    __ubuf__ float *re, __ubuf__ float *im) {
    uint64_t d0[8], d1[8], s0[8], s1[8];
    uint64_t ab = reinterpret_cast<uint64_t>(a);
    uint64_t bb = reinterpret_cast<uint64_t>(b);
    uint64_t xb = reinterpret_cast<uint64_t>(ubSplit);
    uint64_t ob = reinterpret_cast<uint64_t>(ubMerge);
    uint64_t rb = reinterpret_cast<uint64_t>(re);
    uint64_t ib = reinterpret_cast<uint64_t>(im);

    #pragma unroll
    for (uint32_t k = 0U; k < 2U; ++k) {
        uint64_t off0 = static_cast<uint64_t>(k) * 64ULL;
        uint64_t off1 = static_cast<uint64_t>(k + 2U) * 64ULL;
        d0[4U * k + 0U] = ab + off0;
        d0[4U * k + 1U] = ab + off0 + 32ULL;
        d0[4U * k + 2U] = bb + off0;
        d0[4U * k + 3U] = bb + off0 + 32ULL;
        d1[4U * k + 0U] = ab + off1;
        d1[4U * k + 1U] = ab + off1 + 32ULL;
        d1[4U * k + 2U] = bb + off1;
        d1[4U * k + 3U] = bb + off1 + 32ULL;
    }
    #pragma unroll
    for (uint32_t i = 0U; i < 8U; ++i) {
        s0[i] = xb + static_cast<uint64_t>(i) * 32ULL;
        s1[i] = xb + static_cast<uint64_t>(i + 8U) * 32ULL;
    }
    AscendC::ResetMask();
    AscendC::SetMaskNorm();
    set_va_reg_sb(VA0, d0);
    set_va_reg_sb(VA1, d1);
    set_va_reg_sb(VA2, s0);
    set_va_reg_sb(VA3, s1);

    #pragma unroll
    for (uint32_t j = 0U; j < 4U; ++j) {
        uint64_t off0 = static_cast<uint64_t>(j) * 32ULL;
        uint64_t off1 = static_cast<uint64_t>(j + 4U) * 32ULL;
        d0[2U * j + 0U] = ob + off0;
        d0[2U * j + 1U] = ob + 256ULL + off0;
        d1[2U * j + 0U] = ob + off1;
        d1[2U * j + 1U] = ob + 256ULL + off1;
    }
    #pragma unroll
    for (uint32_t k = 0U; k < 4U; ++k) {
        uint64_t off = static_cast<uint64_t>(k) * 64ULL;
        s0[2U * k + 0U] = rb + off;
        s0[2U * k + 1U] = ib + off;
        s1[2U * k + 0U] = rb + off + 32ULL;
        s1[2U * k + 1U] = ib + off + 32ULL;
    }
    set_va_reg_sb(VA4, d0);
    set_va_reg_sb(VA5, d1);
    set_va_reg_sb(VA6, s0);
    set_va_reg_sb(VA7, s1);
    set_vector_mask(0ULL, ~0ULL);
}

__aicore__ inline void SplitComplex1Step(__ubuf__ float *a, __ubuf__ float *b, __ubuf__ float *ubX, uint8_t rep1) {
    uint64_t d0[8], d1[8], s0[8], s1[8];
    uint64_t ab = reinterpret_cast<uint64_t>(a);
    uint64_t bb = reinterpret_cast<uint64_t>(b);
    uint64_t xb = reinterpret_cast<uint64_t>(ubX);
    #pragma unroll
    for (uint32_t i = 0U; i < 8U; ++i) {
        s0[i] = xb + static_cast<uint64_t>(i) * 32ULL;
        s1[i] = xb + static_cast<uint64_t>(i + 8U) * 32ULL;
    }
    #pragma unroll
    for (uint32_t k = 0U; k < 2U; ++k) {
        uint64_t off0 = static_cast<uint64_t>(k) * 64ULL;
        uint64_t off1 = static_cast<uint64_t>(k + 2U) * 64ULL;
        d0[4U * k + 0U] = ab + off0;
        d0[4U * k + 1U] = ab + off0 + 32ULL;
        d0[4U * k + 2U] = bb + off0;
        d0[4U * k + 3U] = bb + off0 + 32ULL;
        d1[4U * k + 0U] = ab + off1;
        d1[4U * k + 1U] = ab + off1 + 32ULL;
        d1[4U * k + 2U] = bb + off1;
        d1[4U * k + 3U] = bb + off1 + 32ULL;
    }
    set_va_reg_sb(VA0, d0);
    set_va_reg_sb(VA1, d1);
    set_va_reg_sb(VA2, s0);
    set_va_reg_sb(VA3, s1);
    scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
}

__aicore__ inline void MergeComplex1Step(__ubuf__ float *ubO, __ubuf__ float *re, __ubuf__ float *im, uint8_t rep1) {
    uint64_t d0[8], d1[8], s0[8], s1[8];
    uint64_t ob = reinterpret_cast<uint64_t>(ubO);
    uint64_t rb = reinterpret_cast<uint64_t>(re);
    uint64_t ib = reinterpret_cast<uint64_t>(im);
    #pragma unroll
    for (uint32_t k = 0U; k < 4U; ++k) {
        uint64_t off = static_cast<uint64_t>(k) * 64ULL;
        s0[2U * k + 0U] = rb + off;
        s0[2U * k + 1U] = ib + off;
        s1[2U * k + 0U] = rb + off + 32ULL;
        s1[2U * k + 1U] = ib + off + 32ULL;
    }
    #pragma unroll
    for (uint32_t j = 0U; j < 4U; ++j) {
        uint64_t off0 = static_cast<uint64_t>(j) * 32ULL;
        uint64_t off1 = static_cast<uint64_t>(j + 4U) * 32ULL;
        d0[2U * j + 0U] = ob + off0;
        d0[2U * j + 1U] = ob + 256ULL + off0;
        d1[2U * j + 0U] = ob + off1;
        d1[2U * j + 1U] = ob + 256ULL + off1;
    }
    set_va_reg_sb(VA4, d0);
    set_va_reg_sb(VA5, d1);
    set_va_reg_sb(VA6, s0);
    set_va_reg_sb(VA7, s1);
    scatter_vnchwconv_b32(VA4, VA6, rep1, (rep1 == 1U) ? 0U : 16U, (rep1 == 1U) ? 0U : 8U);
}

__aicore__ inline void SplitComplexNatural(
    __ubuf__ float *re, __ubuf__ float *im, __ubuf__ float *ubX, __ubuf__ float *scr, uint8_t rep1) {
    if (rep1 <= 4U) {
        uint8_t rep2 = static_cast<uint8_t>(static_cast<uint32_t>(rep1) << 1U);
        __ubuf__ uint32_t *x32  = reinterpret_cast<__ubuf__ uint32_t *>(ubX);
        __ubuf__ uint32_t *re32 = reinterpret_cast<__ubuf__ uint32_t *>(re);
        __ubuf__ uint32_t *im32 = reinterpret_cast<__ubuf__ uint32_t *>(im);
        __ubuf__ uint32_t *dum  = reinterpret_cast<__ubuf__ uint32_t *>(scr);
        vreducev2(re32, x32, dum, rep2, 1U, 1U, 8U, 0U);
        vreducev2(im32, x32, dum, rep2, 1U, 2U, 8U, 0U);
        return;
    }
    uint64_t va_s[16], va_d[16];
    uint16_t step16 = (rep1 == 1U) ? 0U : 16U;
    uint16_t step8  = (rep1 == 1U) ? 0U : 8U;
    #pragma unroll
    for (uint32_t k = 0U; k < 8U; ++k) {
        va_s[k]          = reinterpret_cast<uint64_t>(ubX + (2U * k) * 8U);
        va_s[8U + k]     = reinterpret_cast<uint64_t>(ubX + (2U * k + 1U) * 8U);
        va_d[2U * k]     = reinterpret_cast<uint64_t>(scr + k * 8U);
        va_d[2U * k + 1] = reinterpret_cast<uint64_t>(scr + (8U + k) * 8U);
    }
    AscendC::TransDataTo5HD<float>(va_d, va_s, AscendC::TransDataTo5HDParams(false, false, rep1, step16, step16));
    pipe_barrier(PIPE_V);
    #pragma unroll
    for (uint32_t k = 0U; k < 8U; ++k) {
        va_s[k]          = reinterpret_cast<uint64_t>(scr + (2U * k) * 8U);
        va_s[8U + k]     = reinterpret_cast<uint64_t>(scr + (2U * k + 1U) * 8U);
        va_d[2U * k]     = reinterpret_cast<uint64_t>(re + k * 8U);
        va_d[2U * k + 1] = reinterpret_cast<uint64_t>(im + k * 8U);
    }
    AscendC::TransDataTo5HD<float>(va_d, va_s, AscendC::TransDataTo5HDParams(false, false, rep1, step8, step16));
}

__aicore__ inline void InterleaveComplex(
    __ubuf__ float *ubO, __ubuf__ float *re, __ubuf__ float *im, __ubuf__ float *scr, uint8_t rep1) {
    uint64_t va_s[16], va_d[16];
    uint16_t step16 = (rep1 == 1U) ? 0U : 16U;
    uint16_t step8  = (rep1 == 1U) ? 0U : 8U;
    #pragma unroll
    for (uint32_t k = 0U; k < 8U; ++k) {
        va_s[k]          = reinterpret_cast<uint64_t>(re + k * 8U);
        va_s[8U + k]     = reinterpret_cast<uint64_t>(im + k * 8U);
        va_d[2U * k]     = reinterpret_cast<uint64_t>(scr + k * 16U);
        va_d[2U * k + 1] = reinterpret_cast<uint64_t>(scr + k * 16U + 8U);
    }
    AscendC::TransDataTo5HD<float>(va_d, va_s, AscendC::TransDataTo5HDParams(false, false, rep1, step16, step8));
    pipe_barrier(PIPE_V);
    #pragma unroll
    for (uint32_t k = 0U; k < 8U; ++k) {
        va_s[2U * k]     = reinterpret_cast<uint64_t>(scr + k * 16U);
        va_s[2U * k + 1] = reinterpret_cast<uint64_t>(scr + k * 16U + 8U);
        va_d[2U * k]     = reinterpret_cast<uint64_t>(ubO + k * 16U);
        va_d[2U * k + 1] = reinterpret_cast<uint64_t>(ubO + k * 16U + 8U);
    }
    AscendC::TransDataTo5HD<float>(va_d, va_s, AscendC::TransDataTo5HDParams(false, false, rep1, step16, step16));
}

__aicore__ inline void ComplexDivTileZeroConflict(__ubuf__ float *ubX, __ubuf__ float *ubY, __ubuf__ float *ubO, uint8_t rep1) {
    __ubuf__ float *re   = UbPtr<float>(0x08000U);
    __ubuf__ float *im   = UbPtr<float>(0x0A000U);
    __ubuf__ float *tmp  = UbPtr<float>(0x0C000U);
    __ubuf__ float *one8 = UbPtr<float>(0x0E100U);
    __ubuf__ float *a    = UbPtr<float>(0x18000U);
    __ubuf__ float *b    = UbPtr<float>(0x1A000U);
    __ubuf__ float *den  = UbPtr<float>(0x1C100U);
    __ubuf__ float *c    = UbPtr<float>(0x28100U);
    __ubuf__ float *d    = UbPtr<float>(0x2A100U);
    __ubuf__ float *inv  = UbPtr<float>(0x2C100U);

    SplitComplex1Step(a, b, ubX, rep1);
    SplitComplex1Step(c, d, ubY, rep1);
    pipe_barrier(PIPE_V);

    vmul(tmp, c, c, rep1, 1, 1, 1, 8, 8, 8);
    vmul(re,  a, c, rep1, 1, 1, 1, 8, 8, 8);
    vmul(im,  b, c, rep1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmla(tmp, d, d, rep1, 1, 1, 1, 8, 8, 8);
    vmla(re,  b, d, rep1, 1, 1, 1, 8, 8, 8);
    vmul(inv, a, d, rep1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vsub(a,   im, inv, rep1, 1, 1, 1, 8, 8, 8);
    vdiv(den, one8, tmp, rep1, 1, 0, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);

    vmul(re, re, den, rep1, 1, 1, 1, 8, 8, 8);
    vmul(im, a,  den, rep1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    MergeComplex1Step(ubO, re, im, rep1);
}

}  // namespace ComplexDivCommon
