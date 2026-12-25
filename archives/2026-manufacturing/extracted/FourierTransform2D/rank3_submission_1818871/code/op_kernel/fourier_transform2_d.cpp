// Kernel侧核函数实现
#include "kernel_operator.h"

#include "fourier_transform2_d_tiling.h"
#include "tiling_key_fourier_transform2_d.h"

using namespace AscendC;

// Mixed wrapper initializes registers; this kernel has no KFC workspace.
namespace matmul {
__aicore__ inline void clearWorkspace(GM_ADDR) {
    SetAtomicNone();
    if ASCEND_IS_AIC {
        SetMaskNorm();
        SetLoadDataBoundary(uint64_t{0});
        SetLoadDataPaddingValue(uint64_t{0});
    }
}
}

namespace {

constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kInvSqrt2 = 0.70710678118654752440f;

__aicore__ inline uint32_t AlignUp8(uint32_t v) {
    return (v + 7U) & ~7U;
}

__aicore__ inline float U32ToFloat(uint32_t v) {
    return static_cast<float>(static_cast<int32_t>(v));
}

__aicore__ inline void CosSinScalar(float u, float &cOut, float &sOut) {
    float u2 = u * u;
    float c = 1.0f / 479001600.0f;
    c = c * u2 - 1.0f / 3628800.0f;
    c = c * u2 + 1.0f / 40320.0f;
    c = c * u2 - 1.0f / 720.0f;
    c = c * u2 + 1.0f / 24.0f;
    c = c * u2 - 0.5f;
    c = c * u2 + 1.0f;

    float s = 1.0f / 6227020800.0f;
    s = s * u2 - 1.0f / 39916800.0f;
    s = s * u2 + 1.0f / 362880.0f;
    s = s * u2 - 1.0f / 5040.0f;
    s = s * u2 + 1.0f / 120.0f;
    s = s * u2 - 1.0f / 6.0f;
    s = s * u2 + 1.0f;
    s = s * u;

    cOut = c;
    sOut = s;
}

__aicore__ inline void FillArithI32(const LocalTensor<int32_t> &dst, int32_t base, int32_t step, uint32_t len) {
    uint32_t initLen = (len < 8U) ? len : 8U;
    for (uint32_t i = 0; i < initLen; ++i) {
        dst.SetValue(i, base + static_cast<int32_t>(i) * step);
    }
    PipeBarrier<PIPE_ALL>();
    for (uint32_t d = 8U; d < len; d <<= 1U) {
        Adds(dst[d], dst[0], static_cast<int32_t>(d) * step, d);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void BuildTwiddle(
    const LocalTensor<float> &twRe,
    const LocalTensor<float> &twIm,
    const LocalTensor<float> &scratchA,
    const LocalTensor<float> &scratchB,
    uint32_t L,
    uint32_t inverse) {
    float sign = (inverse != 0U) ? 1.0f : -1.0f;
    if (L == 2U) {
        twRe.SetValue(0, 1.0f);
        twIm.SetValue(0, 0.0f);
        PipeBarrier<PIPE_ALL>();
        return;
    }
    if (L < 32U) {
        uint32_t q = L >> 2U;
        float step = kTwoPi / U32ToFloat(L);
        for (uint32_t k = 0; k < q; ++k) {
            float c = 0.0f;
            float s = 0.0f;
            CosSinScalar(U32ToFloat(k) * step, c, s);
            twRe.SetValue(k, c);
            twIm.SetValue(k, sign * s);
            twRe.SetValue(q + k, -s);
            twIm.SetValue(q + k, sign * c);
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }

    uint32_t q = L >> 2U;
    float step = kTwoPi / U32ToFloat(L);
    LocalTensor<float> u = scratchA[0];
    LocalTensor<float> u2 = scratchA[q];
    LocalTensor<float> c = scratchB[0];
    LocalTensor<float> s = scratchB[q];

    for (uint32_t i = 0; i < 8U; ++i) {
        u.SetValue(i, U32ToFloat(i) * step);
    }
    PipeBarrier<PIPE_ALL>();
    for (uint32_t d = 8U; d < q; d <<= 1U) {
        Adds(u[d], u[0], U32ToFloat(d) * step, d);
        PipeBarrier<PIPE_V>();
    }

    Mul(u2, u, u, q);
    PipeBarrier<PIPE_V>();

    Duplicate(c, 1.0f / 479001600.0f, q);
    Duplicate(s, 1.0f / 6227020800.0f, q);
    PipeBarrier<PIPE_V>();
    Mul(c, c, u2, q); Mul(s, s, u2, q); PipeBarrier<PIPE_V>();
    Adds(c, c, -1.0f / 3628800.0f, q); Adds(s, s, -1.0f / 39916800.0f, q); PipeBarrier<PIPE_V>();
    Mul(c, c, u2, q); Mul(s, s, u2, q); PipeBarrier<PIPE_V>();
    Adds(c, c,  1.0f / 40320.0f, q);   Adds(s, s,  1.0f / 362880.0f, q);   PipeBarrier<PIPE_V>();
    Mul(c, c, u2, q); Mul(s, s, u2, q); PipeBarrier<PIPE_V>();
    Adds(c, c, -1.0f / 720.0f, q);     Adds(s, s, -1.0f / 5040.0f, q);     PipeBarrier<PIPE_V>();
    Mul(c, c, u2, q); Mul(s, s, u2, q); PipeBarrier<PIPE_V>();
    Adds(c, c,  1.0f / 24.0f, q);      Adds(s, s,  1.0f / 120.0f, q);      PipeBarrier<PIPE_V>();
    Mul(c, c, u2, q); Mul(s, s, u2, q); PipeBarrier<PIPE_V>();
    Adds(c, c, -0.5f, q);              Adds(s, s, -1.0f / 6.0f, q);        PipeBarrier<PIPE_V>();
    Mul(c, c, u2, q); Mul(s, s, u2, q); PipeBarrier<PIPE_V>();
    Adds(c, c,  1.0f, q);              Adds(s, s,  1.0f, q);               PipeBarrier<PIPE_V>();
    Mul(s, s, u, q);
    PipeBarrier<PIPE_V>();

    DataCopy(twRe[0], c, q);
    Muls(twIm[0], s, sign, q);
    Muls(twRe[q], s, -1.0f, q);
    Muls(twIm[q], c, sign, q);
    PipeBarrier<PIPE_ALL>();
}

// Log2-doubling transpose offsets: off[c * R + r] = (r * C + c) * elemStrideBytes for c in [0, numCols)
__aicore__ inline void BuildTransposeOffsets(
    const LocalTensor<int32_t> &off,
    uint32_t R,
    uint32_t C,
    uint32_t numCols,
    int32_t elemStrideBytes) {
    FillArithI32(off[0], 0, static_cast<int32_t>(C) * elemStrideBytes, R);
    for (uint32_t d = 1U; d < numCols; d <<= 1U) {
        Adds(off[d * R], off[0], static_cast<int32_t>(d) * elemStrideBytes, d * R);
        PipeBarrier<PIPE_V>();
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void BuildInterleaveOffsets(
    const LocalTensor<int32_t> &off,
    uint32_t chunk,
    uint32_t planarStride,
    int32_t elemStrideBytes = 4) {
    uint32_t totalFloats = chunk * 2U;
    int32_t imBaseBytes = static_cast<int32_t>(planarStride) * 4;
    uint32_t initComplex = (chunk < 4U) ? chunk : 4U;
    for (uint32_t i = 0; i < initComplex; ++i) {
        off.SetValue(2U * i, static_cast<int32_t>(i) * elemStrideBytes);
        off.SetValue(2U * i + 1U, imBaseBytes + static_cast<int32_t>(i) * elemStrideBytes);
    }
    PipeBarrier<PIPE_ALL>();
    for (uint32_t d = 8U; d < totalFloats; d <<= 1U) {
        Adds(off[d], off[0], static_cast<int32_t>(d >> 1U) * elemStrideBytes, d);
        PipeBarrier<PIPE_V>();
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void ReadTwiddleSym(
    const LocalTensor<float> &twRe,
    const LocalTensor<float> &twIm,
    uint32_t idx,
    uint32_t halfL,
    float &wr,
    float &wi) {
    if (idx < halfL) {
        wr = twRe.GetValue(idx);
        wi = twIm.GetValue(idx);
    } else {
        wr = -twRe.GetValue(idx - halfL);
        wi = -twIm.GetValue(idx - halfL);
    }
}

// Transform the eight branch-major input vectors and leave the result in B.
__aicore__ inline void FirstRadix8(
    const LocalTensor<float> &aRe, const LocalTensor<float> &aIm,
    const LocalTensor<float> &bRe, const LocalTensor<float> &bIm,
    const LocalTensor<float> &tmpBuf, uint32_t q8, uint32_t inverse) {
    LocalTensor<float> tmp1 = tmpBuf[0];
    LocalTensor<float> tmp2 = tmpBuf[256];
    LocalTensor<float> tmp3 = tmpBuf[512];
    LocalTensor<float> tmp4 = tmpBuf[768];

    // Radix-8 Stage 0: A -> B
    Add(bRe[0 * q8], aRe[0 * q8], aRe[4 * q8], q8); Sub(bRe[1 * q8], aRe[0 * q8], aRe[4 * q8], q8);
    Add(bIm[0 * q8], aIm[0 * q8], aIm[4 * q8], q8); Sub(bIm[1 * q8], aIm[0 * q8], aIm[4 * q8], q8);
    Add(bRe[2 * q8], aRe[1 * q8], aRe[5 * q8], q8); Sub(bRe[3 * q8], aRe[1 * q8], aRe[5 * q8], q8);
    Add(bIm[2 * q8], aIm[1 * q8], aIm[5 * q8], q8); Sub(bIm[3 * q8], aIm[1 * q8], aIm[5 * q8], q8);
    Add(bRe[4 * q8], aRe[2 * q8], aRe[6 * q8], q8); Sub(bRe[5 * q8], aRe[2 * q8], aRe[6 * q8], q8);
    Add(bIm[4 * q8], aIm[2 * q8], aIm[6 * q8], q8); Sub(bIm[5 * q8], aIm[2 * q8], aIm[6 * q8], q8);
    Add(bRe[6 * q8], aRe[3 * q8], aRe[7 * q8], q8); Sub(bRe[7 * q8], aRe[3 * q8], aRe[7 * q8], q8);
    Add(bIm[6 * q8], aIm[3 * q8], aIm[7 * q8], q8); Sub(bIm[7 * q8], aIm[3 * q8], aIm[7 * q8], q8);
    PipeBarrier<PIPE_V>();

    // Radix-8 Stage 1: B -> A
    Add(aRe[0 * q8], bRe[0 * q8], bRe[4 * q8], q8); Sub(aRe[2 * q8], bRe[0 * q8], bRe[4 * q8], q8);
    Add(aIm[0 * q8], bIm[0 * q8], bIm[4 * q8], q8); Sub(aIm[2 * q8], bIm[0 * q8], bIm[4 * q8], q8);
    Add(aRe[4 * q8], bRe[2 * q8], bRe[6 * q8], q8); Sub(aRe[6 * q8], bRe[2 * q8], bRe[6 * q8], q8);
    Add(aIm[4 * q8], bIm[2 * q8], bIm[6 * q8], q8); Sub(aIm[6 * q8], bIm[2 * q8], bIm[6 * q8], q8);
    if (inverse == 0U) {
        Add(aRe[1 * q8], bRe[1 * q8], bIm[5 * q8], q8); Sub(aRe[3 * q8], bRe[1 * q8], bIm[5 * q8], q8);
        Sub(aIm[1 * q8], bIm[1 * q8], bRe[5 * q8], q8); Add(aIm[3 * q8], bIm[1 * q8], bRe[5 * q8], q8);
        Add(aRe[5 * q8], bRe[3 * q8], bIm[7 * q8], q8); Sub(aRe[7 * q8], bRe[3 * q8], bIm[7 * q8], q8);
        Sub(aIm[5 * q8], bIm[3 * q8], bRe[7 * q8], q8); Add(aIm[7 * q8], bIm[3 * q8], bRe[7 * q8], q8);
    } else {
        Sub(aRe[1 * q8], bRe[1 * q8], bIm[5 * q8], q8); Add(aRe[3 * q8], bRe[1 * q8], bIm[5 * q8], q8);
        Add(aIm[1 * q8], bIm[1 * q8], bRe[5 * q8], q8); Sub(aIm[3 * q8], bIm[1 * q8], bRe[5 * q8], q8);
        Sub(aRe[5 * q8], bRe[3 * q8], bIm[7 * q8], q8); Add(aRe[7 * q8], bRe[3 * q8], bIm[7 * q8], q8);
        Add(aIm[5 * q8], bIm[3 * q8], bRe[7 * q8], q8); Sub(aIm[7 * q8], bIm[3 * q8], bRe[7 * q8], q8);
    }
    PipeBarrier<PIPE_V>();

    // Radix-8 Stage 2: A -> B
    Add(bRe[0 * q8], aRe[0 * q8], aRe[4 * q8], q8); Sub(bRe[4 * q8], aRe[0 * q8], aRe[4 * q8], q8);
    Add(bIm[0 * q8], aIm[0 * q8], aIm[4 * q8], q8); Sub(bIm[4 * q8], aIm[0 * q8], aIm[4 * q8], q8);
    if (inverse == 0U) {
        Add(bRe[2 * q8], aRe[2 * q8], aIm[6 * q8], q8); Sub(bRe[6 * q8], aRe[2 * q8], aIm[6 * q8], q8);
        Sub(bIm[2 * q8], aIm[2 * q8], aRe[6 * q8], q8); Add(bIm[6 * q8], aIm[2 * q8], aRe[6 * q8], q8);
    } else {
        Sub(bRe[2 * q8], aRe[2 * q8], aIm[6 * q8], q8); Add(bRe[6 * q8], aRe[2 * q8], aIm[6 * q8], q8);
        Add(bIm[2 * q8], aIm[2 * q8], aRe[6 * q8], q8); Sub(bIm[6 * q8], aIm[2 * q8], aRe[6 * q8], q8);
    }

    uint32_t c8 = (q8 < 256U) ? q8 : 256U;
    for (uint32_t off = 0; off < q8; off += c8) {
        if (inverse == 0U) {
            Add(tmp1, aRe[5 * q8 + off], aIm[5 * q8 + off], c8);
            Sub(tmp2, aIm[5 * q8 + off], aRe[5 * q8 + off], c8);
            Sub(tmp3, aIm[7 * q8 + off], aRe[7 * q8 + off], c8);
            Add(tmp4, aRe[7 * q8 + off], aIm[7 * q8 + off], c8);
            PipeBarrier<PIPE_V>();
            Muls(tmp1, tmp1, kInvSqrt2, c8);  Muls(tmp2, tmp2, kInvSqrt2, c8);
            Muls(tmp3, tmp3, kInvSqrt2, c8);  Muls(tmp4, tmp4, -kInvSqrt2, c8);
            PipeBarrier<PIPE_V>();
        } else {
            Sub(tmp1, aRe[5 * q8 + off], aIm[5 * q8 + off], c8);
            Add(tmp2, aIm[5 * q8 + off], aRe[5 * q8 + off], c8);
            Add(tmp3, aRe[7 * q8 + off], aIm[7 * q8 + off], c8);
            Sub(tmp4, aRe[7 * q8 + off], aIm[7 * q8 + off], c8);
            PipeBarrier<PIPE_V>();
            Muls(tmp1, tmp1, kInvSqrt2, c8);  Muls(tmp2, tmp2, kInvSqrt2, c8);
            Muls(tmp3, tmp3, -kInvSqrt2, c8); Muls(tmp4, tmp4, kInvSqrt2, c8);
            PipeBarrier<PIPE_V>();
        }
        Add(bRe[1 * q8 + off], aRe[1 * q8 + off], tmp1, c8); Sub(bRe[5 * q8 + off], aRe[1 * q8 + off], tmp1, c8);
        Add(bIm[1 * q8 + off], aIm[1 * q8 + off], tmp2, c8); Sub(bIm[5 * q8 + off], aIm[1 * q8 + off], tmp2, c8);
        Add(bRe[3 * q8 + off], aRe[3 * q8 + off], tmp3, c8); Sub(bRe[7 * q8 + off], aRe[3 * q8 + off], tmp3, c8);
        Add(bIm[3 * q8 + off], aIm[3 * q8 + off], tmp4, c8); Sub(bIm[7 * q8 + off], aIm[3 * q8 + off], tmp4, c8);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void CombineRadix16(
    const LocalTensor<float> &dstRe, const LocalTensor<float> &dstIm,
    const LocalTensor<float> &srcRe, const LocalTensor<float> &srcIm,
    const LocalTensor<float> &scratch, uint32_t width, uint32_t inverse) {
    constexpr float c1 = 0.9238795325112867f;
    constexpr float s1 = 0.3826834323650898f;
    const float wr[8] = {1.0f, c1, kInvSqrt2, s1, 0.0f, -s1, -kInvSqrt2, -c1};
    const float wi[8] = {0.0f, s1, kInvSqrt2, c1, 1.0f, c1, kInvSqrt2, s1};
    const float sign = inverse == 0U ? -1.0f : 1.0f;
    const uint32_t chunk = width < 256U ? width : 256U;
    LocalTensor<float> real = scratch[0];
    LocalTensor<float> imag = scratch[256];
    LocalTensor<float> imagTerm = scratch[512];
    LocalTensor<float> realTerm = scratch[768];

    Add(dstRe[0], srcRe[0], srcRe[width], width);
    Sub(dstRe[8U * width], srcRe[0], srcRe[width], width);
    Add(dstIm[0], srcIm[0], srcIm[width], width);
    Sub(dstIm[8U * width], srcIm[0], srcIm[width], width);
    for (uint32_t k = 1U; k < 8U; ++k) {
        for (uint32_t off = 0; off < width; off += chunk) {
            const uint32_t even = 2U * k * width + off;
            const uint32_t odd = even + width;
            const uint32_t lo = k * width + off;
            const uint32_t hi = lo + 8U * width;
            Muls(real, srcRe[odd], wr[k], chunk);
            Muls(imag, srcIm[odd], wr[k], chunk);
            Muls(imagTerm, srcRe[odd], sign * wi[k], chunk);
            Muls(realTerm, srcIm[odd], sign * wi[k], chunk);
            PipeBarrier<PIPE_V>();
            Sub(real, real, realTerm, chunk);
            Add(imag, imag, imagTerm, chunk);
            PipeBarrier<PIPE_V>();
            Add(dstRe[lo], srcRe[even], real, chunk);
            Sub(dstRe[hi], srcRe[even], real, chunk);
            Add(dstIm[lo], srcIm[even], imag, chunk);
            Sub(dstIm[hi], srcIm[even], imag, chunk);
            PipeBarrier<PIPE_V>();
        }
    }
}

// The other axis supplies independent FFTs in lanes, padded to at least one vector block.
__aicore__ inline bool ShortAxisFft(
    const LocalTensor<float> &aRe, const LocalTensor<float> &aIm,
    const LocalTensor<float> &bRe, const LocalTensor<float> &bIm,
    const LocalTensor<float> &scratch, uint32_t length, uint32_t width, uint32_t inverse) {
    if (length >= 8U) {
        FirstRadix8(aRe, aIm, bRe, bIm, scratch, length * width / 8U, inverse);
        if (length == 16U) {
            CombineRadix16(aRe, aIm, bRe, bIm, scratch, width, inverse);
            return true;
        }
        return false;
    }

    if (length == 2U) {
        Add(bRe, aRe, aRe[width], width);
        Add(bIm, aIm, aIm[width], width);
        Sub(bRe[width], aRe, aRe[width], width);
        Sub(bIm[width], aIm, aIm[width], width);
    } else {
        LocalTensor<float> evenRe = scratch[0];
        LocalTensor<float> evenIm = scratch[width];
        LocalTensor<float> oddRe = scratch[2U * width];
        LocalTensor<float> oddIm = scratch[3U * width];
        LocalTensor<float> evenDiffRe = scratch[4U * width];
        LocalTensor<float> evenDiffIm = scratch[5U * width];
        LocalTensor<float> oddDiffRe = scratch[6U * width];
        LocalTensor<float> oddDiffIm = scratch[7U * width];
        Add(evenRe, aRe, aRe[2U * width], width);
        Add(evenIm, aIm, aIm[2U * width], width);
        Add(oddRe, aRe[width], aRe[3U * width], width);
        Add(oddIm, aIm[width], aIm[3U * width], width);
        Sub(evenDiffRe, aRe, aRe[2U * width], width);
        Sub(evenDiffIm, aIm, aIm[2U * width], width);
        Sub(oddDiffRe, aRe[width], aRe[3U * width], width);
        Sub(oddDiffIm, aIm[width], aIm[3U * width], width);
        PipeBarrier<PIPE_V>();
        Add(bRe, evenRe, oddRe, width);
        Add(bIm, evenIm, oddIm, width);
        Sub(bRe[2U * width], evenRe, oddRe, width);
        Sub(bIm[2U * width], evenIm, oddIm, width);
        // Store E1 +/- i*O1 in inverse order for the positive exponent.
        const uint32_t positive = inverse ? width : 3U * width;
        const uint32_t negative = inverse ? 3U * width : width;
        Sub(bRe[positive], evenDiffRe, oddDiffIm, width);
        Add(bIm[positive], evenDiffIm, oddDiffRe, width);
        Add(bRe[negative], evenDiffRe, oddDiffIm, width);
        Sub(bIm[negative], evenDiffIm, oddDiffRe, width);
    }
    PipeBarrier<PIPE_V>();
    return false;
}

struct ComplexPoint {
    float real;
    float imag;
};

template <uint32_t Length, uint32_t Stride>
__aicore__ inline void TinyAxisFft(ComplexPoint *points, float sign) {
    const ComplexPoint a = points[0];
    const ComplexPoint b = points[Stride];
    if constexpr (Length == 2U) {
        points[0] = {a.real + b.real, a.imag + b.imag};
        points[Stride] = {a.real - b.real, a.imag - b.imag};
    } else {
        const ComplexPoint c = points[2U * Stride];
        const ComplexPoint d = points[3U * Stride];
        const ComplexPoint evenSum{a.real + c.real, a.imag + c.imag};
        const ComplexPoint oddSum{b.real + d.real, b.imag + d.imag};
        const ComplexPoint evenDiff{a.real - c.real, a.imag - c.imag};
        const ComplexPoint oddRotated{sign * (d.imag - b.imag), sign * (b.real - d.real)};
        points[0] = {evenSum.real + oddSum.real, evenSum.imag + oddSum.imag};
        points[Stride] = {evenDiff.real + oddRotated.real, evenDiff.imag + oddRotated.imag};
        points[2U * Stride] = {evenSum.real - oddSum.real, evenSum.imag - oddSum.imag};
        points[3U * Stride] = {evenDiff.real - oddRotated.real, evenDiff.imag - oddRotated.imag};
    }
}

__aicore__ inline void TransposeFirstStage(
    const LocalTensor<float> &dstRe, const LocalTensor<float> &dstIm,
    const LocalTensor<float> &srcRe, const LocalTensor<float> &srcIm,
    const LocalTensor<int32_t> &scratch, uint32_t capacity, uint32_t radix,
    uint32_t groups, uint32_t width) {
    const uint32_t groupStride = radix * width;
    const uint32_t maxGroups = capacity / groupStride;
    const uint32_t chunkGroups = groups < maxGroups ? groups : maxGroups;
    const uint32_t branchStride = groups * width;
    FillArithI32(scratch, 0, 4, width);
    for (uint32_t branches = 1U; branches < radix; branches <<= 1U) {
        const uint32_t count = branches * width;
        Adds(scratch[count], scratch, static_cast<int32_t>(branches * branchStride * 4U), count);
        PipeBarrier<PIPE_V>();
    }
    for (uint32_t rows = 1U; rows < chunkGroups; rows <<= 1U) {
        const uint32_t count = rows * groupStride;
        Adds(scratch[count], scratch, static_cast<int32_t>(rows * width * 4U), count);
        PipeBarrier<PIPE_V>();
    }
    LocalTensor<uint32_t> offsets = scratch.ReinterpretCast<uint32_t>();
    for (uint32_t j = 0; j < groups; j += chunkGroups) {
        const uint32_t count = chunkGroups * groupStride;
        Gather(dstRe[j * groupStride], srcRe[j * width], offsets, 0U, count);
        Gather(dstIm[j * groupStride], srcIm[j * width], offsets, 0U, count);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void BroadcastTwiddleRows(const LocalTensor<float> &dstRe, const LocalTensor<float> &dstIm,
    const LocalTensor<float> &srcRe, const LocalTensor<float> &srcIm, uint32_t width, uint32_t count) {
    const BrcbRepeatParams params(static_cast<uint16_t>(width / 8U), static_cast<uint16_t>(width));
    const uint8_t repeats = static_cast<uint8_t>(count / 8U);
    for (uint32_t lane = 0; lane < width; lane += 8U) {
        Brcb(dstRe[lane], srcRe, repeats, params);
        Brcb(dstIm[lane], srcIm, repeats, params);
    }
}

// Stockham FFT along L with W contiguous lanes per point (W >= 8).
// workBuf has 16 * r4Chunk floats. Returns true if output is in A.
__aicore__ inline bool StockhamOuterDimRadix4(
    const LocalTensor<float> &aRe,
    const LocalTensor<float> &aIm,
    const LocalTensor<float> &bRe,
    const LocalTensor<float> &bIm,
    const LocalTensor<float> &twRe,
    const LocalTensor<float> &twIm,
    const LocalTensor<float> &workBuf,
    uint32_t L,
    uint32_t W,
    uint32_t r4Chunk,
    uint32_t inverse,
    bool wideRadix = false) {
    LocalTensor<float> curRe = aRe;
    LocalTensor<float> curIm = aIm;
    LocalTensor<float> nxtRe = bRe;
    LocalTensor<float> nxtIm = bIm;
    bool inA = true;
    uint32_t halfL = L >> 1U;

    LocalTensor<float> b1Re = workBuf[0 * r4Chunk];
    LocalTensor<float> b1Im = workBuf[1 * r4Chunk];
    LocalTensor<float> b2Re = workBuf[2 * r4Chunk];
    LocalTensor<float> b2Im = workBuf[3 * r4Chunk];
    LocalTensor<float> b3Re = workBuf[4 * r4Chunk];
    LocalTensor<float> b3Im = workBuf[5 * r4Chunk];
    LocalTensor<float> tA   = workBuf[6 * r4Chunk];
    LocalTensor<float> tB   = workBuf[7 * r4Chunk];
    LocalTensor<float> tC   = workBuf[8 * r4Chunk];
    LocalTensor<float> tD   = workBuf[9 * r4Chunk];
    LocalTensor<float> w1Re = workBuf[10 * r4Chunk];
    LocalTensor<float> w1Im = workBuf[11 * r4Chunk];
    LocalTensor<float> w2Re = workBuf[12 * r4Chunk];
    LocalTensor<float> w2Im = workBuf[13 * r4Chunk];
    LocalTensor<float> w3Re = workBuf[14 * r4Chunk];
    LocalTensor<float> w3Im = workBuf[15 * r4Chunk];

    uint32_t m = 1U;
    if (wideRadix && L >= 32U && W >= 8U && W <= 256U) {
        FirstRadix8(aRe, aIm, bRe, bIm, workBuf, (L >> 3U) * W, inverse);
        const uint32_t workElems = 16U * r4Chunk;
        const bool useRadix16 = (L & 0x55555555U) != 0U;
        LocalTensor<int32_t> offsets = workBuf.ReinterpretCast<int32_t>();
        if (useRadix16) {
            CombineRadix16(aRe, aIm, bRe, bIm, workBuf, (L >> 4U) * W, inverse);
            TransposeFirstStage(bRe, bIm, aRe, aIm, offsets, workElems, 16U, L >> 4U, W);
            inA = false;
            m = 16U;
        } else {
            TransposeFirstStage(aRe, aIm, bRe, bIm, offsets, workElems, 8U, L >> 3U, W);
            m = 8U;
        }
        curRe = inA ? aRe : bRe;
        curIm = inA ? aIm : bIm;
        nxtRe = inA ? bRe : aRe;
        nxtIm = inA ? bIm : aIm;
    } else if (L >= 8U && W >= 8U && W <= 256U) {
        const uint32_t groups = L >> 2U;
        const uint64_t lanes = (W < 64U) ? W : 64U;
        const uint32_t maxGroups = r4Chunk / lanes;
        const uint8_t packedStride = static_cast<uint8_t>(lanes / 8U);
        const uint8_t inputStride = static_cast<uint8_t>(W / 8U);
        const uint8_t outputStride = static_cast<uint8_t>(W / 2U);
        const BinaryRepeatParams load(1, 1, 1, packedStride, inputStride, inputStride);
        const BinaryRepeatParams store(1, 1, 1, outputStride, packedStride, packedStride);
        const uint32_t quarter = groups * W;
        for (uint32_t j = 0; j < groups; j += maxGroups) {
            const uint8_t repeats = static_cast<uint8_t>(
                (groups - j < maxGroups) ? groups - j : maxGroups);
            for (uint32_t col = 0; col < W; col += lanes) {
                const uint32_t x0 = j * W + col;
                const uint32_t x1 = x0 + quarter;
                const uint32_t x2 = x1 + quarter;
                const uint32_t x3 = x2 + quarter;
                const uint32_t y0 = 4U * j * W + col;
                const uint32_t y1 = y0 + W;
                const uint32_t y2 = y1 + W;
                const uint32_t y3 = y2 + W;

                Add(tA, curRe[x0], curRe[x2], lanes, repeats, load);
                Sub(tB, curRe[x0], curRe[x2], lanes, repeats, load);
                Add(tC, curRe[x1], curRe[x3], lanes, repeats, load);
                Sub(tD, curRe[x1], curRe[x3], lanes, repeats, load);
                Add(b2Re, curIm[x0], curIm[x2], lanes, repeats, load);
                Sub(b2Im, curIm[x0], curIm[x2], lanes, repeats, load);
                Add(b1Re, curIm[x1], curIm[x3], lanes, repeats, load);
                Sub(b3Re, curIm[x1], curIm[x3], lanes, repeats, load);
                PipeBarrier<PIPE_V>();
                Add(nxtRe[y0], tA, tC, lanes, repeats, store);
                Sub(nxtRe[y2], tA, tC, lanes, repeats, store);
                Add(nxtIm[y0], b2Re, b1Re, lanes, repeats, store);
                Sub(nxtIm[y2], b2Re, b1Re, lanes, repeats, store);
                if (inverse == 0U) {
                    Add(nxtRe[y1], tB, b3Re, lanes, repeats, store);
                    Sub(nxtRe[y3], tB, b3Re, lanes, repeats, store);
                    Sub(nxtIm[y1], b2Im, tD, lanes, repeats, store);
                    Add(nxtIm[y3], b2Im, tD, lanes, repeats, store);
                } else {
                    Sub(nxtRe[y1], tB, b3Re, lanes, repeats, store);
                    Add(nxtRe[y3], tB, b3Re, lanes, repeats, store);
                    Add(nxtIm[y1], b2Im, tD, lanes, repeats, store);
                    Sub(nxtIm[y3], b2Im, tD, lanes, repeats, store);
                }
                PipeBarrier<PIPE_V>();
            }
        }
        curRe = bRe;
        curIm = bIm;
        nxtRe = aRe;
        nxtIm = aIm;
        inA = false;
        m = 4U;
    }
    while (4U * m <= L) {
        uint32_t q = L / (4U * m);
        uint32_t sliceLen = m * W;
        uint32_t chunk = (sliceLen < r4Chunk) ? sliceLen : r4Chunk;

        for (uint32_t off = 0; off < sliceLen; off += chunk) {
            if (m > 1U) {
                if (q == 1U && W <= 32U && chunk >= 8U * W) {
                    const uint32_t count = chunk / W;
                    const auto re = twRe[off / W];
                    const auto im = twIm[off / W];
                    BroadcastTwiddleRows(w1Re, w1Im, re, im, W, count);

                    // Form the second and third powers before expanding each frequency into lanes.
                    Mul(tA, re, re, count);
                    Mul(tB, im, im, count);
                    Mul(tC, re, im, count);
                    PipeBarrier<PIPE_V>();
                    Sub(b1Re, tA, tB, count);
                    Muls(b1Im, tC, 2.0f, count);
                    PipeBarrier<PIPE_V>();
                    BroadcastTwiddleRows(w2Re, w2Im, b1Re, b1Im, W, count);

                    Mul(tA, b1Re, re, count);
                    Mul(tB, b1Im, im, count);
                    Mul(tC, b1Re, im, count);
                    Mul(tD, b1Im, re, count);
                    PipeBarrier<PIPE_V>();
                    Sub(b2Re, tA, tB, count);
                    Add(b2Im, tC, tD, count);
                    PipeBarrier<PIPE_V>();
                    BroadcastTwiddleRows(w3Re, w3Im, b2Re, b2Im, W, count);
                } else if (W >= chunk) {
                    uint32_t k = off / W;
                    float r1, i1, r2, i2, r3, i3;
                    ReadTwiddleSym(twRe, twIm, k * q, halfL, r1, i1);
                    ReadTwiddleSym(twRe, twIm, 2U * k * q, halfL, r2, i2);
                    ReadTwiddleSym(twRe, twIm, 3U * k * q, halfL, r3, i3);
                    Duplicate(w1Re, r1, chunk); Duplicate(w1Im, i1, chunk);
                    Duplicate(w2Re, r2, chunk); Duplicate(w2Im, i2, chunk);
                    Duplicate(w3Re, r3, chunk); Duplicate(w3Im, i3, chunk);
                } else {
                    uint32_t kStart = off / W;
                    uint32_t kCount = chunk / W;
                    for (uint32_t kk = 0; kk < kCount; ++kk) {
                        uint32_t k = kStart + kk;
                        uint32_t dstOff = kk * W;
                        float r1, i1, r2, i2, r3, i3;
                        ReadTwiddleSym(twRe, twIm, k * q, halfL, r1, i1);
                        ReadTwiddleSym(twRe, twIm, 2U * k * q, halfL, r2, i2);
                        ReadTwiddleSym(twRe, twIm, 3U * k * q, halfL, r3, i3);
                        Duplicate(w1Re[dstOff], r1, W); Duplicate(w1Im[dstOff], i1, W);
                        Duplicate(w2Re[dstOff], r2, W); Duplicate(w2Im[dstOff], i2, W);
                        Duplicate(w3Re[dstOff], r3, W); Duplicate(w3Im[dstOff], i3, W);
                    }
                }
                PipeBarrier<PIPE_V>();
            }

            for (uint32_t j = 0; j < q; ++j) {
                uint32_t oA0 = (j + 0U * q) * sliceLen + off;
                uint32_t oA1 = (j + 1U * q) * sliceLen + off;
                uint32_t oA2 = (j + 2U * q) * sliceLen + off;
                uint32_t oA3 = (j + 3U * q) * sliceLen + off;

                uint32_t oY0 = (4U * j + 0U) * sliceLen + off;
                uint32_t oY1 = (4U * j + 1U) * sliceLen + off;
                uint32_t oY2 = (4U * j + 2U) * sliceLen + off;
                uint32_t oY3 = (4U * j + 3U) * sliceLen + off;

                if (m == 1U) {
                    // Twiddles are all 1 -> pure 4-point butterfly, 2 barriers
                    Add(tA, curRe[oA0], curRe[oA2], chunk); Sub(tB, curRe[oA0], curRe[oA2], chunk);
                    Add(tC, curRe[oA1], curRe[oA3], chunk); Sub(tD, curRe[oA1], curRe[oA3], chunk);
                    Add(b2Re, curIm[oA0], curIm[oA2], chunk); Sub(b2Im, curIm[oA0], curIm[oA2], chunk);
                    Add(b1Re, curIm[oA1], curIm[oA3], chunk); Sub(b3Re, curIm[oA1], curIm[oA3], chunk);
                    PipeBarrier<PIPE_V>();

                    Add(nxtRe[oY0], tA, tC, chunk); Sub(nxtRe[oY2], tA, tC, chunk);
                    Add(nxtIm[oY0], b2Re, b1Re, chunk); Sub(nxtIm[oY2], b2Re, b1Re, chunk);
                    if (inverse == 0U) {
                        Add(nxtRe[oY1], tB, b3Re, chunk); Sub(nxtRe[oY3], tB, b3Re, chunk);
                        Sub(nxtIm[oY1], b2Im, tD, chunk); Add(nxtIm[oY3], b2Im, tD, chunk);
                    } else {
                        Sub(nxtRe[oY1], tB, b3Re, chunk); Add(nxtRe[oY3], tB, b3Re, chunk);
                        Add(nxtIm[oY1], b2Im, tD, chunk); Sub(nxtIm[oY3], b2Im, tD, chunk);
                    }
                    PipeBarrier<PIPE_V>();
                } else {
                    // Multiply a1*w1, a2*w2, a3*w3
                    Mul(b1Re, curRe[oA1], w1Re, chunk); Mul(tA, curIm[oA1], w1Im, chunk);
                    Mul(b1Im, curRe[oA1], w1Im, chunk); Mul(tB, curIm[oA1], w1Re, chunk);
                    Mul(b2Re, curRe[oA2], w2Re, chunk); Mul(tC, curIm[oA2], w2Im, chunk);
                    Mul(b2Im, curRe[oA2], w2Im, chunk); Mul(tD, curIm[oA2], w2Re, chunk);
                    PipeBarrier<PIPE_V>();
                    Sub(b1Re, b1Re, tA, chunk); Add(b1Im, b1Im, tB, chunk);
                    Sub(b2Re, b2Re, tC, chunk); Add(b2Im, b2Im, tD, chunk);
                    Mul(b3Re, curRe[oA3], w3Re, chunk); Mul(tA, curIm[oA3], w3Im, chunk);
                    Mul(b3Im, curRe[oA3], w3Im, chunk); Mul(tB, curIm[oA3], w3Re, chunk);
                    PipeBarrier<PIPE_V>();
                    Sub(b3Re, b3Re, tA, chunk); Add(b3Im, b3Im, tB, chunk);
                    PipeBarrier<PIPE_V>();

                    // 4-point butterfly on (a0, b1, b2, b3)
                    Add(tA, curRe[oA0], b2Re, chunk); Sub(tB, curRe[oA0], b2Re, chunk);
                    Add(tC, b1Re, b3Re, chunk);       Sub(tD, b1Re, b3Re, chunk);
                    Add(b2Re, curIm[oA0], b2Im, chunk); Sub(b2Im, curIm[oA0], b2Im, chunk);
                    Add(b1Re, b1Im, b3Im, chunk);       Sub(b3Re, b1Im, b3Im, chunk);
                    PipeBarrier<PIPE_V>();

                    Add(nxtRe[oY0], tA, tC, chunk); Sub(nxtRe[oY2], tA, tC, chunk);
                    Add(nxtIm[oY0], b2Re, b1Re, chunk); Sub(nxtIm[oY2], b2Re, b1Re, chunk);
                    if (inverse == 0U) {
                        Add(nxtRe[oY1], tB, b3Re, chunk); Sub(nxtRe[oY3], tB, b3Re, chunk);
                        Sub(nxtIm[oY1], b2Im, tD, chunk); Add(nxtIm[oY3], b2Im, tD, chunk);
                    } else {
                        Sub(nxtRe[oY1], tB, b3Re, chunk); Add(nxtRe[oY3], tB, b3Re, chunk);
                        Add(nxtIm[oY1], b2Im, tD, chunk); Sub(nxtIm[oY3], b2Im, tD, chunk);
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        LocalTensor<float> tR = curRe; curRe = nxtRe; nxtRe = tR;
        LocalTensor<float> tI = curIm; curIm = nxtIm; nxtIm = tI;
        inA = !inA;
        m <<= 2U;
    }

    // Optional final Radix-2 stage (2*m == L, q == 1)
    if (m < L) {
        uint32_t sliceLen = m * W;
        if (m == 1U) {
            Add(nxtRe[0], curRe[0], curRe[W], W);
            Sub(nxtRe[W], curRe[0], curRe[W], W);
            Add(nxtIm[0], curIm[0], curIm[W], W);
            Sub(nxtIm[W], curIm[0], curIm[W], W);
            PipeBarrier<PIPE_V>();
        } else {
            uint32_t chunk = (sliceLen < r4Chunk) ? sliceLen : r4Chunk;
            for (uint32_t off = 0; off < sliceLen; off += chunk) {
                if (W <= 32U && chunk >= 8U * W) {
                    const uint32_t start = off / W;
                    BroadcastTwiddleRows(w1Re, w1Im, twRe[start], twIm[start], W, chunk / W);
                } else if (W >= chunk) {
                    uint32_t k = off / W;
                    Duplicate(w1Re, twRe.GetValue(k), chunk);
                    Duplicate(w1Im, twIm.GetValue(k), chunk);
                } else {
                    uint32_t kStart = off / W;
                    uint32_t kCount = chunk / W;
                    for (uint32_t kk = 0; kk < kCount; ++kk) {
                        uint32_t k = kStart + kk;
                        Duplicate(w1Re[kk * W], twRe.GetValue(k), W);
                        Duplicate(w1Im[kk * W], twIm.GetValue(k), W);
                    }
                }
                PipeBarrier<PIPE_V>();

                Mul(b1Re, curRe[sliceLen + off], w1Re, chunk); Mul(tA, curIm[sliceLen + off], w1Im, chunk);
                Mul(b1Im, curRe[sliceLen + off], w1Im, chunk); Mul(tB, curIm[sliceLen + off], w1Re, chunk);
                PipeBarrier<PIPE_V>();
                Sub(b1Re, b1Re, tA, chunk);
                Add(b1Im, b1Im, tB, chunk);
                PipeBarrier<PIPE_V>();
                Add(nxtRe[off], curRe[off], b1Re, chunk); Sub(nxtRe[sliceLen + off], curRe[off], b1Re, chunk);
                Add(nxtIm[off], curIm[off], b1Im, chunk); Sub(nxtIm[sliceLen + off], curIm[off], b1Im, chunk);
                PipeBarrier<PIPE_V>();
            }
        }
        inA = !inA;
    }

    return inA;
}

__aicore__ inline uint32_t Log2PowerOfTwo(uint32_t value) {
    uint32_t log = 0;
    for (; value > 1U; value >>= 1U) ++log;
    return log;
}

// Group the same butterfly branch from all subtransforms into one contiguous vector.
__aicore__ inline void PackDifBranches(const LocalTensor<float> &dst,
    const LocalTensor<float> &src, const LocalTensor<int32_t> &offsets,
    const LocalTensor<int32_t> &ordinal, uint32_t size, uint32_t span, uint32_t shift) {
    const uint32_t count = size / 4U;
    ShiftRight(offsets, ordinal, static_cast<int32_t>(shift + 2U), count);
    PipeBarrier<PIPE_V>();
    Muls(offsets, offsets, static_cast<int32_t>(12U * span), count);
    PipeBarrier<PIPE_V>();
    Add(offsets, offsets, ordinal, count);
    PipeBarrier<PIPE_V>();
    for (uint32_t branch = 1U; branch < 4U; ++branch) {
        Adds(offsets[branch * count], offsets, static_cast<int32_t>(branch * span * 4U), count);
    }
    PipeBarrier<PIPE_V>();
    const auto gather = offsets.ReinterpretCast<uint32_t>();
    Gather(dst, src, gather, 0U, size);
    Gather(dst[size], src[size], gather, 0U, size);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void DifRadix4(const LocalTensor<float> &dst, const LocalTensor<float> &src,
    const LocalTensor<float> &tmp, uint32_t size, uint32_t inverse, uint32_t terminalWidth = 0U) {
    const uint32_t q = size / 4U;
    const auto im = src[size];
    const auto outIm = dst[size];
    const auto t0 = tmp[0];
    const auto t1 = tmp[q];
    const auto t2 = tmp[2U * q];
    const auto t3 = tmp[3U * q];
    const auto t4 = tmp[4U * q];
    const auto t5 = tmp[5U * q];
    const auto t6 = tmp[6U * q];
    const auto t7 = tmp[7U * q];
    if (terminalWidth == 0U) {
        Add(t0, src, src[2U * q], q);
        Add(t1, src[q], src[3U * q], q);
        Sub(t2, src, src[2U * q], q);
        Sub(t3, src[q], src[3U * q], q);
        Add(t4, im, im[2U * q], q);
        Add(t5, im[q], im[3U * q], q);
        Sub(t6, im, im[2U * q], q);
        Sub(t7, im[q], im[3U * q], q);
    } else {
        const uint32_t width = terminalWidth;
        const uint32_t mask = width < 64U ? width : 64U;
        const uint8_t repeats = static_cast<uint8_t>(q / width);
        const BinaryRepeatParams strides(1, 1, 1, static_cast<uint8_t>(width / 8U),
            static_cast<uint8_t>(width / 2U), static_cast<uint8_t>(width / 2U));
        for (uint32_t lane = 0; lane < width; lane += mask) {
            const uint32_t p1 = width + lane;
            const uint32_t p2 = 2U * width + lane;
            const uint32_t p3 = 3U * width + lane;
            Add(t0[lane], src[lane], src[p2], mask, repeats, strides);
            Add(t1[lane], src[p1], src[p3], mask, repeats, strides);
            Sub(t2[lane], src[lane], src[p2], mask, repeats, strides);
            Sub(t3[lane], src[p1], src[p3], mask, repeats, strides);
            Add(t4[lane], im[lane], im[p2], mask, repeats, strides);
            Add(t5[lane], im[p1], im[p3], mask, repeats, strides);
            Sub(t6[lane], im[lane], im[p2], mask, repeats, strides);
            Sub(t7[lane], im[p1], im[p3], mask, repeats, strides);
        }
    }
    PipeBarrier<PIPE_V>();
    const uint32_t pos = inverse ? q : 3U * q;
    const uint32_t neg = inverse ? 3U * q : q;
    Add(dst, t0, t1, q);
    Sub(dst[2U * q], t0, t1, q);
    Add(outIm, t4, t5, q);
    Sub(outIm[2U * q], t4, t5, q);
    Sub(dst[pos], t2, t7, q);
    Add(dst[neg], t2, t7, q);
    Add(outIm[pos], t6, t3, q);
    Sub(outIm[neg], t6, t3, q);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ApplyDifTwiddle(const LocalTensor<float> &dst, const LocalTensor<float> &scratch,
    const LocalTensor<float> &twRe, const LocalTensor<float> &twIm,
    const LocalTensor<int32_t> &offsets, const LocalTensor<int32_t> &ordinal,
    uint32_t size, uint32_t logWidth, uint32_t logLength, uint32_t step) {
    const uint32_t q = size / 4U;
    const uint32_t count = 3U * q;
    const auto k = offsets[count];
    ShiftRight(k, ordinal, static_cast<int32_t>(logWidth + 2U), q);
    ShiftRight(offsets, ordinal, static_cast<int32_t>(logWidth + logLength + 2U), q);
    PipeBarrier<PIPE_V>();
    ShiftLeft(offsets, offsets, static_cast<int32_t>(logLength), q);
    PipeBarrier<PIPE_V>();
    Sub(k, k, offsets, q);
    PipeBarrier<PIPE_V>();
    Muls(offsets, k, static_cast<int32_t>(4U * step), q);
    Muls(offsets[q], k, static_cast<int32_t>(8U * step), q);
    Muls(offsets[2U * q], k, static_cast<int32_t>(12U * step), q);
    PipeBarrier<PIPE_V>();

    const auto r = dst[q];
    const auto i = dst[size + q];
    const auto wr = scratch[0];
    const auto wi = scratch[count];
    const auto rr = scratch[2U * count];
    const auto ii = scratch[3U * count];
    const auto ri = scratch[4U * count];
    const auto ir = scratch[5U * count];
    const auto gather = offsets.ReinterpretCast<uint32_t>();
    Gather(wr, twRe, gather, 0U, count);
    Gather(wi, twIm, gather, 0U, count);
    PipeBarrier<PIPE_V>();
    Mul(rr, r, wr, count);
    Mul(ii, i, wi, count);
    Mul(ri, r, wi, count);
    Mul(ir, i, wr, count);
    PipeBarrier<PIPE_V>();
    Sub(r, rr, ii, count);
    Add(i, ri, ir, count);
    PipeBarrier<PIPE_V>();
}

// Each output branch becomes a group for the next stage. Storing the new digit first keeps final frequencies in order.
__aicore__ inline bool BatchDifAxis(const LocalTensor<float> &a, const LocalTensor<float> &b,
    const LocalTensor<float> &scratch, const LocalTensor<float> &twRe, const LocalTensor<float> &twIm,
    const LocalTensor<int32_t> &offsets, const LocalTensor<int32_t> &ordinal,
    uint32_t length, uint32_t width, uint32_t inverse) {
    const uint32_t size = length * width;
    const uint32_t logWidth = Log2PowerOfTwo(width);
    uint32_t logLength = Log2PowerOfTwo(length);
    auto input = a;
    auto output = b;
    bool inA = true;
    for (uint32_t group = length; group >= 4U; group >>= 2U) {
        logLength -= 2U;
        const uint32_t step = length / group;
        const bool gatherBranches = step > 1U && group > 4U;
        if (gatherBranches) {
            PackDifBranches(scratch, input, offsets, ordinal, size, group * width / 4U, logWidth + logLength);
        }
        DifRadix4(output, gatherBranches ? scratch : input, scratch[2U * size], size, inverse,
            group == 4U ? width : 0U);
        if (group > 4U) ApplyDifTwiddle(output, scratch, twRe, twIm, offsets, ordinal, size, logWidth, logLength, step);
        const auto previous = input;
        input = output;
        output = previous;
        inA = !inA;
    }
    if (logLength == 1U) {
        const uint32_t half = size / 2U;
        const uint32_t mask = width < 64U ? width : 64U;
        const uint8_t repeats = static_cast<uint8_t>(half / width);
        const BinaryRepeatParams strides(1, 1, 1, static_cast<uint8_t>(width / 8U),
            static_cast<uint8_t>(width / 4U), static_cast<uint8_t>(width / 4U));
        for (uint32_t lane = 0; lane < width; lane += mask) {
            const uint32_t other = width + lane;
            Add(output[lane], input[lane], input[other], mask, repeats, strides);
            Sub(output[half + lane], input[lane], input[other], mask, repeats, strides);
            Add(output[size + lane], input[size + lane], input[size + other], mask, repeats, strides);
            Sub(output[size + half + lane], input[size + lane], input[size + other], mask, repeats, strides);
        }
        PipeBarrier<PIPE_V>();
        inA = !inA;
    }
    return inA;
}

__aicore__ inline bool Fft1DSingleRowSmall(
    const LocalTensor<float> &aRe,
    const LocalTensor<float> &aIm,
    const LocalTensor<float> &bRe,
    const LocalTensor<float> &bIm,
    const LocalTensor<float> &twRe,
    const LocalTensor<float> &twIm,
    uint32_t L) {
    PipeBarrier<PIPE_ALL>();
    LocalTensor<float> curRe = aRe;
    LocalTensor<float> curIm = aIm;
    LocalTensor<float> nxtRe = bRe;
    LocalTensor<float> nxtIm = bIm;
    bool inA = true;

    for (uint32_t m = 1U; m < L; m <<= 1U) {
        uint32_t q = L / (2U * m);
        for (uint32_t j = 0; j < q; ++j) {
            for (uint32_t k = 0; k < m; ++k) {
                uint32_t uIdx = j * m + k;
                uint32_t vIdx = (j + q) * m + k;
                uint32_t o0 = 2U * j * m + k;
                uint32_t o1 = (2U * j + 1U) * m + k;

                float ur = curRe.GetValue(uIdx);
                float ui = curIm.GetValue(uIdx);
                float vr = curRe.GetValue(vIdx);
                float vi = curIm.GetValue(vIdx);
                float wr = twRe.GetValue(k * q);
                float wi = twIm.GetValue(k * q);

                float tr = vr * wr - vi * wi;
                float ti = vr * wi + vi * wr;
                nxtRe.SetValue(o0, ur + tr);
                nxtRe.SetValue(o1, ur - tr);
                nxtIm.SetValue(o0, ui + ti);
                nxtIm.SetValue(o1, ui - ti);
            }
        }
        LocalTensor<float> tRe = curRe; curRe = nxtRe; nxtRe = tRe;
        LocalTensor<float> tIm = curIm; curIm = nxtIm; nxtIm = tIm;
        inA = !inA;
    }
    PipeBarrier<PIPE_ALL>();
    return inA;
}

// Single-row vectorized 1D FFT (L >= 64, power of 2 up to 8192)
// tmpBuf has 1024 floats (4 x 256), twStageRe/Im have 256 floats each.
__aicore__ inline bool Fft1DSingleRowVector(
    const LocalTensor<float> &aRe,
    const LocalTensor<float> &aIm,
    const LocalTensor<float> &bRe,
    const LocalTensor<float> &bIm,
    const LocalTensor<float> &twFullRe,
    const LocalTensor<float> &twFullIm,
    const LocalTensor<float> &twStageRe,
    const LocalTensor<float> &twStageIm,
    const LocalTensor<float> &tmpBuf,
    const LocalTensor<int32_t> &offTrans8,
    const LocalTensor<int32_t> &offWork,
    uint32_t L,
    uint32_t inverse) {
    const uint32_t q8 = L >> 3U;
    FirstRadix8(aRe, aIm, bRe, bIm, tmpBuf, q8, inverse);

    // Transpose (8, q8) -> (q8, 8): B -> A
    uint32_t colChunk = (q8 < 128U) ? q8 : 128U;
    LocalTensor<uint32_t> offTrans8U32 = offTrans8.ReinterpretCast<uint32_t>();
    for (uint32_t c0 = 0; c0 < q8; c0 += colChunk) {
        Gather(aRe[c0 * 8U], bRe[c0], offTrans8U32, 0U, colChunk * 8U);
        Gather(aIm[c0 * 8U], bIm[c0], offTrans8U32, 0U, colChunk * 8U);
    }
    PipeBarrier<PIPE_V>();

    // Stages s = 3 .. log2(L)-1
    LocalTensor<float> tmp1 = tmpBuf[0];
    LocalTensor<float> tmp2 = tmpBuf[256];
    LocalTensor<float> tmp3 = tmpBuf[512];
    LocalTensor<float> tmp4 = tmpBuf[768];
    LocalTensor<float> curRe = aRe;
    LocalTensor<float> curIm = aIm;
    LocalTensor<float> nxtRe = bRe;
    LocalTensor<float> nxtIm = bIm;
    bool inA = true;
    LocalTensor<uint32_t> offWorkU32 = offWork.ReinterpretCast<uint32_t>();

    for (uint32_t m = 8U; m < L; m <<= 1U) {
        uint32_t q = L / (2U * m);
        uint32_t chunkK = (m < 256U) ? m : 256U;
        for (uint32_t k0 = 0; k0 < m; k0 += chunkK) {
            LocalTensor<float> wRe = twStageRe;
            LocalTensor<float> wIm = twStageIm;
            if (q == 1U) {
                wRe = twFullRe[k0];
                wIm = twFullIm[k0];
            } else {
                FillArithI32(offWork, static_cast<int32_t>(k0 * q) * 4, static_cast<int32_t>(q) * 4, chunkK);
                Gather(twStageRe, twFullRe, offWorkU32, 0U, chunkK);
                Gather(twStageIm, twFullIm, offWorkU32, 0U, chunkK);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t j = 0; j < q; ++j) {
                uint32_t uOff = j * m + k0;
                uint32_t vOff = (j + q) * m + k0;
                uint32_t o0 = 2U * j * m + k0;
                uint32_t o1 = (2U * j + 1U) * m + k0;

                Mul(tmp1, curRe[vOff], wRe, chunkK); Mul(tmp2, curIm[vOff], wIm, chunkK);
                Mul(tmp3, curRe[vOff], wIm, chunkK); Mul(tmp4, curIm[vOff], wRe, chunkK);
                PipeBarrier<PIPE_V>();
                Sub(tmp1, tmp1, tmp2, chunkK);
                Add(tmp3, tmp3, tmp4, chunkK);
                PipeBarrier<PIPE_V>();
                Add(nxtRe[o0], curRe[uOff], tmp1, chunkK); Sub(nxtRe[o1], curRe[uOff], tmp1, chunkK);
                Add(nxtIm[o0], curIm[uOff], tmp3, chunkK); Sub(nxtIm[o1], curIm[uOff], tmp3, chunkK);
                PipeBarrier<PIPE_V>();
            }
        }
        LocalTensor<float> tRe = curRe; curRe = nxtRe; nxtRe = tRe;
        LocalTensor<float> tIm = curIm; curIm = nxtIm; nxtIm = tIm;
        inA = !inA;
    }

    return inA;
}

__aicore__ inline void BuildOffTrans8(const LocalTensor<int32_t> &off1, uint32_t q8, uint32_t colChunk) {
    for (uint32_t r = 0; r < 8U; ++r) {
        off1.SetValue(r, static_cast<int32_t>(r * q8) * 4);
    }
    PipeBarrier<PIPE_ALL>();
    for (uint32_t d = 1U; d < colChunk; d <<= 1U) {
        Adds(off1[d * 8U], off1[0], static_cast<int32_t>(d) * 4, d * 8U);
        PipeBarrier<PIPE_V>();
    }
    PipeBarrier<PIPE_ALL>();
}

// === BEGIN INLINED small_plane.h ===
// Keep the compact W32 table in IEEE float bits so two coefficients can share a store.
constexpr uint32_t kSmallCosBits[32] = {
    0x3f800000U, 0x3f7b14beU, 0x3f6c835eU, 0x3f54db31U, 0x3f3504f3U, 0x3f0e39daU, 0x3ec3ef15U, 0x3e47c5c2U,
    0x00000000U, 0xbe47c5c2U, 0xbec3ef15U, 0xbf0e39daU, 0xbf3504f3U, 0xbf54db31U, 0xbf6c835eU, 0xbf7b14beU,
    0xbf800000U, 0xbf7b14beU, 0xbf6c835eU, 0xbf54db31U, 0xbf3504f3U, 0xbf0e39daU, 0xbec3ef15U, 0xbe47c5c2U,
    0x00000000U, 0x3e47c5c2U, 0x3ec3ef15U, 0x3f0e39daU, 0x3f3504f3U, 0x3f54db31U, 0x3f6c835eU, 0x3f7b14beU,
};

template <uint32_t Length>
__aicore__ inline void SmallInitTwiddleTable(
    const LocalTensor<float> &dstRe, const LocalTensor<float> &dstIm,
    const LocalTensor<float> &compact, uint32_t width) {
    constexpr uint32_t count = Length == 16U ? 16U : 32U;
    constexpr uint32_t step = 32U / Length;
    const auto packed = compact.ReinterpretCast<uint64_t>();
#pragma unroll
    for (uint32_t i = 0; i < count; i += 2U) {
        const uint32_t digit = i / 4U + 1U;
        const uint32_t e0 = (digit * (i % 4U) * step) & 31U;
        const uint32_t e1 = (e0 + digit * step) & 31U;
        packed.SetValue(i / 2U, kSmallCosBits[e0] |
            (static_cast<uint64_t>(kSmallCosBits[e1]) << 32U));
        packed.SetValue((count + i) / 2U, kSmallCosBits[(e0 + 8U) & 31U] |
            (static_cast<uint64_t>(kSmallCosBits[(e1 + 8U) & 31U]) << 32U));
    }
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    const uint8_t blocks = width / 8U;
    const BrcbRepeatParams broadcast{blocks, static_cast<uint8_t>(8U * blocks)};
    Brcb(dstRe, compact, count / 8U, broadcast);
    Brcb(dstIm, compact[count], count / 8U, broadcast);
    if (width >= 16U) {
        Brcb(dstRe[8U], compact, count / 8U, broadcast);
        Brcb(dstIm[8U], compact[count], count / 8U, broadcast);
    }
    if (width == 32U) {
        Brcb(dstRe[16U], compact, count / 8U, broadcast);
        Brcb(dstIm[16U], compact[count], count / 8U, broadcast);
        Brcb(dstRe[24U], compact, count / 8U, broadcast);
        Brcb(dstIm[24U], compact[count], count / 8U, broadcast);
    }
    PipeBarrier<PIPE_V>();
}

// The first DIF stage transforms the branch-major inputs and leaves the result in B.
__aicore__ inline void SmallRadix8(
    const LocalTensor<float> &aRe, const LocalTensor<float> &aIm,
    const LocalTensor<float> &bRe, const LocalTensor<float> &bIm,
    const LocalTensor<float> &tmp, uint32_t q) {
    Add(bRe, aRe, aRe[4U * q], 4U * q);
    Sub(bRe[4U * q], aRe, aRe[4U * q], 4U * q);
    Add(bIm, aIm, aIm[4U * q], 4U * q);
    Sub(bIm[4U * q], aIm, aIm[4U * q], 4U * q);
    PipeBarrier<PIPE_V>();
    Add(aRe, bRe, bRe[2U * q], 2U * q);
    Sub(aRe[2U * q], bRe, bRe[2U * q], 2U * q);
    Add(aIm, bIm, bIm[2U * q], 2U * q);
    Sub(aIm[2U * q], bIm, bIm[2U * q], 2U * q);
    Add(aRe[4U * q], bRe[4U * q], bIm[6U * q], 2U * q);
    Sub(aIm[4U * q], bIm[4U * q], bRe[6U * q], 2U * q);
    Sub(aRe[6U * q], bRe[4U * q], bIm[6U * q], 2U * q);
    Add(aIm[6U * q], bIm[4U * q], bRe[6U * q], 2U * q);
    PipeBarrier<PIPE_V>();
    Add(tmp, aRe[5U * q], aIm[5U * q], q);
    Sub(tmp[q], aIm[5U * q], aRe[5U * q], q);
    Sub(tmp[2U * q], aIm[7U * q], aRe[7U * q], q);
    Add(tmp[3U * q], aRe[7U * q], aIm[7U * q], q);
    Add(bRe, aRe, aRe[q], q);
    Sub(bRe[4U * q], aRe, aRe[q], q);
    Add(bIm, aIm, aIm[q], q);
    Sub(bIm[4U * q], aIm, aIm[q], q);
    Add(bRe[2U * q], aRe[2U * q], aIm[3U * q], q);
    Sub(bRe[6U * q], aRe[2U * q], aIm[3U * q], q);
    Sub(bIm[2U * q], aIm[2U * q], aRe[3U * q], q);
    Add(bIm[6U * q], aIm[2U * q], aRe[3U * q], q);
    PipeBarrier<PIPE_V>();
    Muls(tmp, tmp, kInvSqrt2, 4U * q);
    PipeBarrier<PIPE_V>();
    Add(bRe[q], aRe[4U * q], tmp, q);
    Sub(bRe[5U * q], aRe[4U * q], tmp, q);
    Add(bIm[q], aIm[4U * q], tmp[q], q);
    Sub(bIm[5U * q], aIm[4U * q], tmp[q], q);
    Add(bRe[3U * q], aRe[6U * q], tmp[2U * q], q);
    Sub(bRe[7U * q], aRe[6U * q], tmp[2U * q], q);
    Sub(bIm[3U * q], aIm[6U * q], tmp[3U * q], q);
    Add(bIm[7U * q], aIm[6U * q], tmp[3U * q], q);
    PipeBarrier<PIPE_V>();
}

// Finish all low frequency digits together and store the high digit on the outside.
__aicore__ inline void SmallFinishRadix4(
    const LocalTensor<float> &dstRe, const LocalTensor<float> &dstIm,
    const LocalTensor<float> &srcRe, const LocalTensor<float> &srcIm,
    const LocalTensor<float> &tmp, uint32_t width, uint8_t repeats) {
    const uint32_t span = width * repeats;
    const BinaryRepeatParams load{1, 1, 1, static_cast<uint8_t>(width / 8U),
        static_cast<uint8_t>(width / 2U), static_cast<uint8_t>(width / 2U)};
    const auto evenRe = tmp;
    const auto oddRe = tmp[span];
    const auto evenDiffRe = tmp[2U * span];
    const auto oddDiffRe = tmp[3U * span];
    const auto evenIm = tmp[4U * span];
    const auto oddIm = tmp[5U * span];
    const auto evenDiffIm = tmp[6U * span];
    const auto oddDiffIm = tmp[7U * span];
    Add(evenRe, srcRe, srcRe[2U * width], width, repeats, load);
    Add(oddRe, srcRe[width], srcRe[3U * width], width, repeats, load);
    Sub(evenDiffRe, srcRe, srcRe[2U * width], width, repeats, load);
    Sub(oddDiffRe, srcRe[width], srcRe[3U * width], width, repeats, load);
    Add(evenIm, srcIm, srcIm[2U * width], width, repeats, load);
    Add(oddIm, srcIm[width], srcIm[3U * width], width, repeats, load);
    Sub(evenDiffIm, srcIm, srcIm[2U * width], width, repeats, load);
    Sub(oddDiffIm, srcIm[width], srcIm[3U * width], width, repeats, load);
    PipeBarrier<PIPE_V>();
    Add(dstRe, evenRe, oddRe, span);
    Sub(dstRe[2U * span], evenRe, oddRe, span);
    Add(dstIm, evenIm, oddIm, span);
    Sub(dstIm[2U * span], evenIm, oddIm, span);
    Add(dstRe[span], evenDiffRe, oddDiffIm, span);
    Sub(dstRe[3U * span], evenDiffRe, oddDiffIm, span);
    Sub(dstIm[span], evenDiffIm, oddDiffRe, span);
    Add(dstIm[3U * span], evenDiffIm, oddDiffRe, span);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline bool SmallAxisFft(
    const LocalTensor<float> &aRe, const LocalTensor<float> &aIm,
    const LocalTensor<float> &bRe, const LocalTensor<float> &bIm,
    const LocalTensor<float> &scratch, const LocalTensor<float> &twRe,
    const LocalTensor<float> &twIm, uint32_t length, uint32_t width) {
    if (length == 1U) {
        return true;
    }
    if (length <= 4U) {
        return ShortAxisFft(aRe, aIm, bRe, bIm, scratch, length, width, 0U);
    }
    if (length == 8U) {
        SmallRadix8(aRe, aIm, bRe, bIm, scratch, width);
        return false;
    }

    const uint32_t q = 4U * width;
    const uint32_t count = length * width - q;
    if (length == 16U) {
        ShortAxisFft(aRe, aIm, bRe, bIm, scratch, 4U, q, 0U);
    } else {
        SmallRadix8(aRe, aIm, bRe, bIm, scratch, q);
    }
    const auto real = bRe[q];
    const auto imag = bIm[q];
    const auto rr = scratch;
    const auto ii = scratch[count];
    const auto ri = scratch[2U * count];
    const auto ir = scratch[3U * count];
    Mul(rr, real, twRe, count);
    Mul(ii, imag, twIm, count);
    Mul(ri, real, twIm, count);
    Mul(ir, imag, twRe, count);
    PipeBarrier<PIPE_V>();
    Sub(real, rr, ii, count);
    Add(imag, ri, ir, count);
    PipeBarrier<PIPE_V>();
    SmallFinishRadix4(aRe, aIm, bRe, bIm, scratch, width, length / 4U);
    return true;
}

// A B32 VNCHWCONV takes sixteen source blocks and writes eight pairs of blocks.
__aicore__ inline void SmallTranspose(
    const LocalTensor<float> &dst, const LocalTensor<float> &src,
    uint32_t rows, uint32_t srcWidth, uint32_t dstWidth) {
    const uint8_t repeats = srcWidth / 8U;
    TransDataTo5HDParams params{false, false, repeats,
        static_cast<uint16_t>(repeats == 1U ? 0U : dstWidth),
        static_cast<uint16_t>(repeats == 1U ? 0U : 1U)};
    for (uint32_t r = 0; r < rows; r += 16U) {
        uint64_t in[16], out[16];
#pragma unroll
        for (uint32_t i = 0; i < 16U; ++i) {
            const uint32_t row = r + i;
            in[i] = reinterpret_cast<uint64_t>(src[(row < rows ? row : 0U) * srcWidth].GetPhyAddr());
            out[i] = reinterpret_cast<uint64_t>(dst[(i / 2U) * dstWidth + r + (i % 2U) * 8U].GetPhyAddr());
        }
        TransDataTo5HD<float>(out, in, params);
    }
}

// One transpose carries both components when each axis lane fits in one block.
__aicore__ inline void SmallTransposePair(
    const LocalTensor<float> &dstRe, const LocalTensor<float> &dstIm,
    const LocalTensor<float> &srcRe, const LocalTensor<float> &srcIm,
    uint32_t rows, uint32_t width) {
    const uint8_t repeats = width / 8U;
    const uint16_t stride = repeats == 1U ? 0U : 1U;
    const TransDataTo5HDParams params{false, false, repeats,
        static_cast<uint16_t>(8U * stride), stride};
    uint64_t in[16], out[16];
#pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) {
        const uint32_t offset = (i < rows ? i : 0U) * width;
        in[i] = reinterpret_cast<uint64_t>(srcRe[offset].GetPhyAddr());
        in[8U + i] = reinterpret_cast<uint64_t>(srcIm[offset].GetPhyAddr());
        out[2U * i] = reinterpret_cast<uint64_t>(dstRe[i * 8U].GetPhyAddr());
        out[2U * i + 1U] = reinterpret_cast<uint64_t>(dstIm[i * 8U].GetPhyAddr());
    }
    TransDataTo5HD<float>(out, in, params);
}

__aicore__ inline void SmallInterleave(
    const LocalTensor<float> &dst, const LocalTensor<float> &re, const LocalTensor<float> &im,
    uint32_t rows, uint32_t srcWidth, uint32_t width) {
    const uint8_t repeats = width / 8U;
    const uint16_t stride = repeats == 1U ? 0U : 1U;
    const TransDataTo5HDParams params{false, false, repeats,
        static_cast<uint16_t>(2U * stride), static_cast<uint16_t>(srcWidth * stride)};
    for (uint32_t r = 0; r < rows; r += 8U) {
        uint64_t in[16], out[16];
#pragma unroll
        for (uint32_t i = 0; i < 8U; ++i) {
            const uint32_t offset = i * srcWidth + r;
            in[2U * i] = reinterpret_cast<uint64_t>(re[offset].GetPhyAddr());
            in[2U * i + 1U] = reinterpret_cast<uint64_t>(im[offset].GetPhyAddr());
            out[2U * i] = reinterpret_cast<uint64_t>(dst[(r + i) * 2U * width].GetPhyAddr());
            out[2U * i + 1U] = out[2U * i] + 32U;
        }
        TransDataTo5HD<float>(out, in, params);
    }
}

template <uint32_t N = 0U, uint32_t M = 0U>
__aicore__ inline void RunSmallPlaneShape(GM_ADDR x, GM_ADDR y, const FourierTransform2DTilingData &t) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    const uint32_t n = N == 0U ? t.N : N;
    const uint32_t m = M == 0U ? t.M : M;
    const uint32_t rowWidth = m < 8U ? 8U : m;
    const uint32_t colWidth = n < 8U ? 8U : n;
    const uint32_t size = n * m;
    const uint32_t span = rowWidth * colWidth;
    const uint32_t nTwSpan = n * rowWidth;
    const uint32_t mTwSpan = m * colWidth;
    const bool shareTw = n == m;
    const uint32_t twFloats = 2U * ((n >= 16U ? nTwSpan : 0U) +
        (m >= 16U && !shareTw ? mTwSpan : 0U));
    pipe.InitBuffer(storage, (10U * span + twFloats) * sizeof(float));

    const auto aRe = storage.Get<float>();
    const auto aIm = aRe[span];
    const auto bRe = aRe[2U * span];
    const auto bIm = aRe[3U * span];
    const auto io = aRe[4U * span];
    const auto scratch = aRe[6U * span];
    const auto nTwRe = aRe[10U * span];
    const auto nTwIm = nTwRe[nTwSpan];
    const auto mTwRe = nTwRe[n >= 16U && !shareTw ? 2U * nTwSpan : 0U];
    const auto mTwIm = mTwRe[mTwSpan];

    GlobalTensor<float> xGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y));
    const uint32_t core = GetBlockIdx();
    for (uint32_t batch = core; batch < t.B; batch += t.numCores) {
        const uint64_t offset = static_cast<uint64_t>(batch) * (2U * size);
        if (m >= 8U) {
            DataCopy(io, xGm[offset], 2U * size);
        } else {
            const DataCopyExtParams load{static_cast<uint16_t>(n), 8U * m, 0U, 0U, 0U};
            const DataCopyPadExtParams<float> pad{true, 0U, 8U, 0.0f};
            DataCopyPad(io, xGm[offset], load, pad);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if ((n >= 16U || m >= 16U) && batch == core) {
            if (n == 16U) {
                SmallInitTwiddleTable<16U>(nTwRe, nTwIm, scratch, rowWidth);
            } else if (n == 32U) {
                SmallInitTwiddleTable<32U>(nTwRe, nTwIm, scratch, rowWidth);
            }
            if (!shareTw) {
                if (m == 16U) {
                    SmallInitTwiddleTable<16U>(mTwRe, mTwIm, scratch[64U], colWidth);
                } else if (m == 32U) {
                    SmallInitTwiddleTable<32U>(mTwRe, mTwIm, scratch[64U], colWidth);
                }
            }
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        const uint32_t rowSpan = n * rowWidth;
        const GatherMaskParams gather{1U, static_cast<uint16_t>((rowSpan + 31U) / 32U), 8U, 0U};
        uint64_t count;
        GatherMask(aRe, io, uint8_t(1), false, 0U, gather, count);
        GatherMask(aIm, io, uint8_t(2), false, 0U, gather, count);
        PipeBarrier<PIPE_V>();
        if (t.inverse) {
            Muls(aIm, aIm, -1.0f, rowSpan);
            PipeBarrier<PIPE_V>();
        }
        const bool firstInA = SmallAxisFft(aRe, aIm, bRe, bIm, scratch, nTwRe, nTwIm, n, rowWidth);
        const auto firstRe = firstInA ? aRe : bRe;
        const auto firstIm = firstInA ? aIm : bIm;
        const auto secondRe = firstInA ? bRe : aRe;
        const auto secondIm = firstInA ? bIm : aIm;
        if (n <= 8U) {
            SmallTransposePair(secondRe, secondIm, firstRe, firstIm, n, rowWidth);
        } else {
            SmallTranspose(secondRe, firstRe, n, rowWidth, colWidth);
            SmallTranspose(secondIm, firstIm, n, rowWidth, colWidth);
        }
        PipeBarrier<PIPE_V>();

        const bool secondInSecond = SmallAxisFft(secondRe, secondIm, firstRe, firstIm,
            scratch, mTwRe, mTwIm, m, colWidth);
        const auto outRe = secondInSecond ? secondRe : firstRe;
        const auto outIm = secondInSecond ? secondIm : firstIm;
        if (t.inverse) {
            const float scale = 1.0f / U32ToFloat(size);
            Muls(outRe, outRe, scale, mTwSpan);
            Muls(outIm, outIm, -scale, mTwSpan);
            PipeBarrier<PIPE_V>();
        }
        SmallInterleave(io, outRe, outIm, n, colWidth, rowWidth);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (m >= 8U) {
            DataCopy(yGm[offset], io, 2U * size);
        } else {
            const DataCopyExtParams store{static_cast<uint16_t>(n), 8U * m, 1U, 0U, 0U};
            DataCopyPad(yGm[offset], io, store);
        }
        if (batch + t.numCores < t.B) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

__aicore__ inline void RunSmallPlane(GM_ADDR x, GM_ADDR y, const FourierTransform2DTilingData &t) {
    if (t.N == 8U && t.M == 8U) {
        RunSmallPlaneShape<8U, 8U>(x, y, t);
    } else if (t.N == 4U && t.M == 16U) {
        RunSmallPlaneShape<4U, 16U>(x, y, t);
    } else if (t.N == 16U && t.M == 32U) {
        RunSmallPlaneShape<16U, 32U>(x, y, t);
    } else if (t.N == 32U && t.M == 32U) {
        RunSmallPlaneShape<32U, 32U>(x, y, t);
    } else {
        RunSmallPlaneShape(x, y, t);
    }
}

// === END INLINED small_plane.h ===
// === BEGIN INLINED mid_plane_128.h ===
constexpr uint32_t kMidTile = 16U * 128U;
constexpr uint32_t kMidSlice = 2U * kMidTile;

constexpr float kMidCos128[128] = {
    1.0000000000f, 0.9987954562f, 0.9951847267f, 0.9891765100f, 0.9807852804f, 0.9700312532f, 0.9569403357f, 0.9415440652f,
    0.9238795325f, 0.9039892931f, 0.8819212643f, 0.8577286100f, 0.8314696123f, 0.8032075315f, 0.7730104534f, 0.7409511254f,
    0.7071067812f, 0.6715589548f, 0.6343932842f, 0.5956993045f, 0.5555702330f, 0.5141027442f, 0.4713967368f, 0.4275550934f,
    0.3826834324f, 0.3368898534f, 0.2902846773f, 0.2429801799f, 0.1950903220f, 0.1467304745f, 0.0980171403f, 0.0490676743f,
    0.0f, -0.0490676743f, -0.0980171403f, -0.1467304745f, -0.1950903220f, -0.2429801799f, -0.2902846773f, -0.3368898534f,
    -0.3826834324f, -0.4275550934f, -0.4713967368f, -0.5141027442f, -0.5555702330f, -0.5956993045f, -0.6343932842f, -0.6715589548f,
    -0.7071067812f, -0.7409511254f, -0.7730104534f, -0.8032075315f, -0.8314696123f, -0.8577286100f, -0.8819212643f, -0.9039892931f,
    -0.9238795325f, -0.9415440652f, -0.9569403357f, -0.9700312532f, -0.9807852804f, -0.9891765100f, -0.9951847267f, -0.9987954562f,
    -1.0000000000f, -0.9987954562f, -0.9951847267f, -0.9891765100f, -0.9807852804f, -0.9700312532f, -0.9569403357f, -0.9415440652f,
    -0.9238795325f, -0.9039892931f, -0.8819212643f, -0.8577286100f, -0.8314696123f, -0.8032075315f, -0.7730104534f, -0.7409511254f,
    -0.7071067812f, -0.6715589548f, -0.6343932842f, -0.5956993045f, -0.5555702330f, -0.5141027442f, -0.4713967368f, -0.4275550934f,
    -0.3826834324f, -0.3368898534f, -0.2902846773f, -0.2429801799f, -0.1950903220f, -0.1467304745f, -0.0980171403f, -0.0490676743f,
    0.0f, 0.0490676743f, 0.0980171403f, 0.1467304745f, 0.1950903220f, 0.2429801799f, 0.2902846773f, 0.3368898534f,
    0.3826834324f, 0.4275550934f, 0.4713967368f, 0.5141027442f, 0.5555702330f, 0.5956993045f, 0.6343932842f, 0.6715589548f,
    0.7071067812f, 0.7409511254f, 0.7730104534f, 0.8032075315f, 0.8314696123f, 0.8577286100f, 0.8819212643f, 0.9039892931f,
    0.9238795325f, 0.9415440652f, 0.9569403357f, 0.9700312532f, 0.9807852804f, 0.9891765100f, 0.9951847267f, 0.9987954562f,
};

__aicore__ inline void MidDeinterleave(
    const LocalTensor<float> &re, const LocalTensor<float> &im,
    const LocalTensor<float> &raw, uint32_t count) {
    const GatherMaskParams params{1U, static_cast<uint16_t>(count / 32U), 8U, 0U};
    uint64_t valid;
    GatherMask(re, raw, uint8_t(1), false, 0U, params, valid);
    GatherMask(im, raw, uint8_t(2), false, 0U, params, valid);
}

// Fold one frequency digit of the N axis, leaving only sixteen rows per core.
__aicore__ inline void MidFold(
    const LocalTensor<float> &re, const LocalTensor<float> &im,
    const LocalTensor<float> &raw, const LocalTensor<float> &rot,
    uint32_t n, uint32_t branch, bool inverse) {
    const bool radix8 = n == 128U;
    const uint32_t rotation = radix8 ? branch : 2U * branch;
    if (radix8) {
        if (branch & 1U) {
            Sub(raw, raw, raw[4U * kMidSlice], 4U * kMidSlice);
        } else {
            Add(raw, raw, raw[4U * kMidSlice], 4U * kMidSlice);
        }
        PipeBarrier<PIPE_V>();
    }

    const auto evenOddRe = raw[4U * kMidSlice];
    const auto evenOddIm = evenOddRe[kMidSlice];
    if (radix8 && (branch & 1U)) {
        const auto otherRe = evenOddIm[kMidSlice];
        const auto otherIm = otherRe[kMidSlice];
        MidDeinterleave(evenOddRe, evenOddIm, raw, kMidSlice);
        MidDeinterleave(otherRe, otherIm, raw[2U * kMidSlice], kMidSlice);
        PipeBarrier<PIPE_V>();
        if (inverse) {
            Muls(evenOddIm, evenOddIm, -1.0f, kMidSlice);
            Muls(otherIm, otherIm, -1.0f, kMidSlice);
            PipeBarrier<PIPE_V>();
        }
        if (branch & 2U) {
            Sub(evenOddRe, evenOddRe, otherIm, kMidSlice);
            Add(evenOddIm, evenOddIm, otherRe, kMidSlice);
        } else {
            Add(evenOddRe, evenOddRe, otherIm, kMidSlice);
            Sub(evenOddIm, evenOddIm, otherRe, kMidSlice);
        }
        PipeBarrier<PIPE_V>();
    } else {
        const bool subtract = radix8 ? (branch & 2U) : (branch & 1U);
        if (subtract) {
            Sub(raw, raw, raw[2U * kMidSlice], 2U * kMidSlice);
        } else {
            Add(raw, raw, raw[2U * kMidSlice], 2U * kMidSlice);
        }
        PipeBarrier<PIPE_V>();
        if ((rotation & 3U) == 0U) {
            if (rotation == 0U) {
                Add(raw, raw, raw[kMidSlice], kMidSlice);
            } else {
                Sub(raw, raw, raw[kMidSlice], kMidSlice);
            }
            PipeBarrier<PIPE_V>();
            MidDeinterleave(re, im, raw, kMidTile);
            PipeBarrier<PIPE_V>();
            if (inverse) {
                Muls(im, im, -1.0f, kMidTile);
                PipeBarrier<PIPE_V>();
            }
            return;
        }
        MidDeinterleave(evenOddRe, evenOddIm, raw, kMidSlice);
        PipeBarrier<PIPE_V>();
        if (inverse) {
            Muls(evenOddIm, evenOddIm, -1.0f, kMidSlice);
            PipeBarrier<PIPE_V>();
        }
    }

    const auto oddRe = evenOddRe[kMidTile];
    const auto oddIm = evenOddIm[kMidTile];
    if (rotation == 2U) {
        Add(re, evenOddRe, oddIm, kMidTile);
        Sub(im, evenOddIm, oddRe, kMidTile);
    } else if (rotation == 6U) {
        Sub(re, evenOddRe, oddIm, kMidTile);
        Add(im, evenOddIm, oddRe, kMidTile);
    } else {
        const float wr = (rotation == 1U || rotation == 7U) ? kInvSqrt2 : -kInvSqrt2;
        const float wi = rotation < 4U ? -kInvSqrt2 : kInvSqrt2;
        const auto rotIm = rot[kMidTile];
        Muls(rot, oddRe, wr, kMidTile);
        Muls(rotIm, oddIm, wr, kMidTile);
        PipeBarrier<PIPE_V>();
        Axpy(rot, oddIm, -wi, kMidTile);
        Axpy(rotIm, oddRe, wi, kMidTile);
        PipeBarrier<PIPE_V>();
        Add(re, evenOddRe, rot, kMidTile);
        Add(im, evenOddIm, rotIm, kMidTile);
    }
    PipeBarrier<PIPE_V>();
}

// Finish from four contiguous sums followed by four contiguous differences.
template <uint32_t q>
__aicore__ inline void FinishPackedRadix8(
    const LocalTensor<float> &aRe, const LocalTensor<float> &aIm,
    const LocalTensor<float> &bRe, const LocalTensor<float> &bIm,
    const LocalTensor<float> &tmp) {
    Add(aRe, bRe, bRe[2U * q], 2U * q);
    Sub(aRe[2U * q], bRe, bRe[2U * q], 2U * q);
    Add(aIm, bIm, bIm[2U * q], 2U * q);
    Sub(aIm[2U * q], bIm, bIm[2U * q], 2U * q);
    Add(aRe[4U * q], bRe[4U * q], bIm[6U * q], 2U * q);
    Sub(aIm[4U * q], bIm[4U * q], bRe[6U * q], 2U * q);
    Sub(aRe[6U * q], bRe[4U * q], bIm[6U * q], 2U * q);
    Add(aIm[6U * q], bIm[4U * q], bRe[6U * q], 2U * q);
    PipeBarrier<PIPE_V>();
    Add(tmp, aRe[5U * q], aIm[5U * q], q);
    Sub(tmp[q], aIm[5U * q], aRe[5U * q], q);
    Sub(tmp[2U * q], aIm[7U * q], aRe[7U * q], q);
    Add(tmp[3U * q], aRe[7U * q], aIm[7U * q], q);
    Add(bRe, aRe, aRe[q], q);
    Sub(bRe[4U * q], aRe, aRe[q], q);
    Add(bIm, aIm, aIm[q], q);
    Sub(bIm[4U * q], aIm, aIm[q], q);
    Add(bRe[2U * q], aRe[2U * q], aIm[3U * q], q);
    Sub(bRe[6U * q], aRe[2U * q], aIm[3U * q], q);
    Sub(bIm[2U * q], aIm[2U * q], aRe[3U * q], q);
    Add(bIm[6U * q], aIm[2U * q], aRe[3U * q], q);
    PipeBarrier<PIPE_V>();
    Muls(tmp, tmp, kInvSqrt2, 4U * q);
    PipeBarrier<PIPE_V>();
    Add(bRe[q], aRe[4U * q], tmp, q);
    Sub(bRe[5U * q], aRe[4U * q], tmp, q);
    Add(bIm[q], aIm[4U * q], tmp[q], q);
    Sub(bIm[5U * q], aIm[4U * q], tmp[q], q);
    Add(bRe[3U * q], aRe[6U * q], tmp[2U * q], q);
    Sub(bRe[7U * q], aRe[6U * q], tmp[2U * q], q);
    Sub(bIm[3U * q], aIm[6U * q], tmp[3U * q], q);
    Add(bIm[7U * q], aIm[6U * q], tmp[3U * q], q);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void MidRadix8(
    const LocalTensor<float> &aRe, const LocalTensor<float> &aIm,
    const LocalTensor<float> &bRe, const LocalTensor<float> &bIm,
    const LocalTensor<float> &tmp) {
    constexpr uint32_t q = 256U;
    Add(bRe, aRe, aRe[4U * q], 4U * q);
    Sub(bRe[4U * q], aRe, aRe[4U * q], 4U * q);
    Add(bIm, aIm, aIm[4U * q], 4U * q);
    Sub(bIm[4U * q], aIm, aIm[4U * q], 4U * q);
    PipeBarrier<PIPE_V>();
    FinishPackedRadix8<q>(aRe, aIm, bRe, bIm, tmp);
}

// Expand one coefficient to a data block. Each Mul repeat broadcasts that
// block across 64 columns, and the second set covers the other 64 columns.
template <uint8_t Rows, uint8_t SourceStride>
__aicore__ inline void MidRotateRows(
    const LocalTensor<float> &dstRe, const LocalTensor<float> &dstIm,
    const LocalTensor<float> &srcRe, const LocalTensor<float> &srcIm,
    const LocalTensor<float> &smallRe, const LocalTensor<float> &smallIm,
    const LocalTensor<float> &tmp) {
    constexpr uint32_t span = Rows * 128U;
    const auto twRe = tmp;
    const auto twIm = twRe[Rows * 8U];
    const auto rr = twIm[Rows * 8U];
    const auto ii = rr[span];
    const auto ri = ii[span];
    const auto ir = ri[span];
    Brcb(twRe, smallRe, Rows / 8U, {1, 8});
    Brcb(twIm, smallIm, Rows / 8U, {1, 8});
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams broadcast{1, 1, 0, 16, SourceStride, 1};
#pragma unroll
    for (uint32_t lane = 0U; lane < 128U; lane += 64U) {
        Mul(rr[lane], srcRe[lane], twRe, 64U, Rows, broadcast);
        Mul(ii[lane], srcIm[lane], twIm, 64U, Rows, broadcast);
        Mul(ri[lane], srcRe[lane], twIm, 64U, Rows, broadcast);
        Mul(ir[lane], srcIm[lane], twRe, 64U, Rows, broadcast);
    }
    PipeBarrier<PIPE_V>();
    Sub(dstRe, rr, ii, span);
    Add(dstIm, ri, ir, span);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void MidStockham16(
    const LocalTensor<float> &dstRe, const LocalTensor<float> &dstIm,
    const LocalTensor<float> &srcRe, const LocalTensor<float> &srcIm,
    const LocalTensor<float> &tw, const LocalTensor<float> &tmp) {
    const auto oddRe = tmp;
    const auto oddIm = tmp[1024U];
    MidRotateRows<8U, 32U>(oddRe, oddIm, srcRe[128U], srcIm[128U], tw, tw[8U], tmp[2048U]);
    const BinaryRepeatParams combine{1, 1, 1, 16, 32, 16};
#pragma unroll
    for (uint32_t lane = 0U; lane < 128U; lane += 64U) {
        Add(dstRe[lane], srcRe[lane], oddRe[lane], 64U, 8U, combine);
        Sub(dstRe[1024U + lane], srcRe[lane], oddRe[lane], 64U, 8U, combine);
        Add(dstIm[lane], srcIm[lane], oddIm[lane], 64U, 8U, combine);
        Sub(dstIm[1024U + lane], srcIm[lane], oddIm[lane], 64U, 8U, combine);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void MidInitTwiddles(const LocalTensor<float> &tw) {
#pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) {
        tw.SetValue(i, kMidCos128[i]);
        tw.SetValue(112U + i, kMidCos128[32U + i]);
    }
#pragma unroll
    for (uint32_t i = 0U; i < 8U; ++i) {
        tw.SetValue(224U + i, kMidCos128[i * 8U]);
        tw.SetValue(232U + i, kMidCos128[i * 8U + 32U]);
    }
#pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) {
        const uint32_t exponent = (i / 4U + 1U) * (i % 4U) * 8U;
        tw.SetValue(240U + i, kMidCos128[exponent]);
        tw.SetValue(256U + i, kMidCos128[(exponent + 32U) & 127U]);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

// Form w^2, then w^3..w^4, then w^5..w^7 in three vector passes.
template <uint8_t Powers>
__aicore__ inline void MidTwiddlePowers(
    const LocalTensor<float> &tw, const LocalTensor<float> &tmp) {
    const auto re = tw;
    const auto im = tw[112U];
    const auto rr = tmp;
    const auto ii = tmp[48U];
    const auto ri = tmp[96U];
    const auto ir = tmp[144U];
    constexpr uint32_t offset = (Powers == 3U ? 4U : Powers) * 16U;
    const auto wr = re[offset - 16U];
    const auto wi = im[offset - 16U];
    const BinaryRepeatParams product{1, 1, 1, 2, 2, 0};
    Mul(rr, re, wr, 16U, Powers, product);
    Mul(ii, im, wi, 16U, Powers, product);
    Mul(ri, re, wi, 16U, Powers, product);
    Mul(ir, im, wr, 16U, Powers, product);
    PipeBarrier<PIPE_V>();
    Sub(re[offset], rr, ii, 16U * Powers);
    Add(im[offset], ri, ir, 16U * Powers);
    PipeBarrier<PIPE_V>();
}

// Each output digit is the outer index. The last stage writes natural order.
template <uint32_t Width, uint8_t Repeats>
__aicore__ inline void MidRadix4(
    const LocalTensor<float> &dstRe, const LocalTensor<float> &dstIm,
    const LocalTensor<float> &srcRe, const LocalTensor<float> &srcIm,
    const LocalTensor<float> &tmp) {
    constexpr uint32_t span = Width * Repeats;
    const BinaryRepeatParams load{1, 1, 1, Width / 8U, Width / 2U, Width / 2U};
    const auto evenRe = tmp;
    const auto oddRe = tmp[span];
    const auto evenDiffRe = tmp[2U * span];
    const auto oddDiffRe = tmp[3U * span];
    const auto evenIm = tmp[4U * span];
    const auto oddIm = tmp[5U * span];
    const auto evenDiffIm = tmp[6U * span];
    const auto oddDiffIm = tmp[7U * span];
    Add(evenRe, srcRe, srcRe[2U * Width], Width, Repeats, load);
    Add(oddRe, srcRe[Width], srcRe[3U * Width], Width, Repeats, load);
    Sub(evenDiffRe, srcRe, srcRe[2U * Width], Width, Repeats, load);
    Sub(oddDiffRe, srcRe[Width], srcRe[3U * Width], Width, Repeats, load);
    Add(evenIm, srcIm, srcIm[2U * Width], Width, Repeats, load);
    Add(oddIm, srcIm[Width], srcIm[3U * Width], Width, Repeats, load);
    Sub(evenDiffIm, srcIm, srcIm[2U * Width], Width, Repeats, load);
    Sub(oddDiffIm, srcIm[Width], srcIm[3U * Width], Width, Repeats, load);
    PipeBarrier<PIPE_V>();
    Add(dstRe, evenRe, oddRe, span);
    Sub(dstRe[2U * span], evenRe, oddRe, span);
    Add(dstIm, evenIm, oddIm, span);
    Sub(dstIm[2U * span], evenIm, oddIm, span);
    Add(dstRe[span], evenDiffRe, oddDiffIm, span);
    Sub(dstRe[3U * span], evenDiffRe, oddDiffIm, span);
    Sub(dstIm[span], evenDiffIm, oddDiffRe, span);
    Add(dstIm[3U * span], evenDiffIm, oddDiffRe, span);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void MidExpandTwiddles(
    const LocalTensor<float> &dst, const LocalTensor<float> &src, uint8_t repeats) {
    const BrcbRepeatParams params{2, 16};
    Brcb(dst, src, repeats, params);
    Brcb(dst[8U], src, repeats, params);
}

template <uint32_t Length, uint32_t Radix>
__aicore__ inline void MidDifTwiddles(
    const LocalTensor<float> &re, const LocalTensor<float> &im,
    const LocalTensor<float> &tmp, const LocalTensor<float> &smallRe) {
    constexpr uint32_t subLength = Length / Radix;
    constexpr uint32_t subSpan = kMidTile / Radix;
    constexpr uint32_t count = kMidTile - subSpan;
    constexpr uint32_t twCount = ((Radix - 1U) * subLength + 7U) / 8U * 8U;
    constexpr uint32_t expanded = twCount * 16U;
    const auto smallIm = smallRe[twCount];
    const auto twRe = tmp;
    const auto twIm = twRe[expanded];
    const auto rr = twIm[expanded];
    const auto ii = rr[count];
    const auto ri = ii[count];
    const auto ir = ri[count];
    MidExpandTwiddles(twRe, smallRe, twCount / 8U);
    MidExpandTwiddles(twIm, smallIm, twCount / 8U);
    PipeBarrier<PIPE_V>();
    if constexpr (Length == 128U) {
        Mul(rr, re[subSpan], twRe, count);
        Mul(ii, im[subSpan], twIm, count);
        Mul(ri, re[subSpan], twIm, count);
        Mul(ir, im[subSpan], twRe, count);
    } else {
        const BinaryRepeatParams broadcast{1, 1, 1, 8, 8, 0};
        for (uint32_t p = 0; p < Radix - 1U; ++p) {
            const uint32_t o = p * subSpan;
            const auto real = re[subSpan + o];
            const auto imag = im[subSpan + o];
            Mul(rr[o], real, twRe[p * 64U], 64U, 8U, broadcast);
            Mul(ii[o], imag, twIm[p * 64U], 64U, 8U, broadcast);
            Mul(ri[o], real, twIm[p * 64U], 64U, 8U, broadcast);
            Mul(ir[o], imag, twRe[p * 64U], 64U, 8U, broadcast);
        }
    }
    PipeBarrier<PIPE_V>();
    Sub(re[subSpan], rr, ii, count);
    Add(im[subSpan], ri, ir, count);
    PipeBarrier<PIPE_V>();
}

// Advance repeats along columns so only two address lists are needed.
__aicore__ inline void MidInterleave(
    const LocalTensor<float> &dst, const LocalTensor<float> &re, const LocalTensor<float> &im) {
    const TransDataTo5HDParams params{false, false, 16U, 2U, 16U};
#pragma unroll
    for (uint32_t r = 0U; r < 16U; r += 8U) {
        uint64_t in[16], out[16];
#pragma unroll
        for (uint32_t c = 0U; c < 8U; ++c) {
            const uint32_t src = c * 16U + r;
            const uint32_t to = (r + c) * 256U;
            in[2U * c] = reinterpret_cast<uint64_t>(re[src].GetPhyAddr());
            in[2U * c + 1U] = reinterpret_cast<uint64_t>(im[src].GetPhyAddr());
            out[2U * c] = reinterpret_cast<uint64_t>(dst[to].GetPhyAddr());
            out[2U * c + 1U] = reinterpret_cast<uint64_t>(dst[to + 8U].GetPhyAddr());
        }
        TransDataTo5HD<float>(out, in, params);
    }
}

__aicore__ inline void RunMidPlane128(GM_ADDR x, GM_ADDR y, const FourierTransform2DTilingData &t) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, (4U * kMidTile + 8U * kMidSlice + 272U) * sizeof(float));
    const auto aRe = storage.Get<float>();
    const auto aIm = aRe[kMidTile];
    const auto bRe = aIm[kMidTile];
    const auto bIm = bRe[kMidTile];
    const auto raw = bIm[kMidTile];
    const auto smallTwiddles = raw[8U * kMidSlice];
    const uint32_t n = t.N;
    const uint32_t branches = n / 16U;
    const uint32_t branch = GetBlockIdx() & (branches - 1U);
    const uint32_t batch = GetBlockIdx() >> (n == 128U ? 3U : 2U);
    const uint64_t batchOffset = static_cast<uint64_t>(batch) * n * 256U;

    GlobalTensor<float> xGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y));
    DataCopy(raw, xGm[batchOffset], 4U * kMidSlice);
    if (n == 128U) {
        DataCopy(raw[4U * kMidSlice], xGm[batchOffset + 4U * kMidSlice], 4U * kMidSlice);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    MidInitTwiddles(smallTwiddles);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    MidFold(aRe, aIm, raw, bRe, n, branch, t.inverse);
    MidTwiddlePowers<1U>(smallTwiddles, raw);
    MidTwiddlePowers<2U>(smallTwiddles, raw);
    MidTwiddlePowers<3U>(smallTwiddles, raw);

    if (branch != 0U) {
        const uint32_t digit = branch * (n == 128U ? 1U : 2U);
        const auto tw = smallTwiddles[(digit - 1U) * 16U];
        MidRotateRows<16U, 16U>(bRe, bIm, aRe, aIm, tw, tw[112U], raw);
    }
    const auto rowRe = branch == 0U ? aRe : bRe;
    const auto rowIm = branch == 0U ? aIm : bIm;
    const auto colRe = branch == 0U ? bRe : aRe;
    const auto colIm = branch == 0U ? bIm : aIm;
    MidRadix8(rowRe, rowIm, colRe, colIm, raw);
    MidStockham16(rowRe, rowIm, colRe, colIm, smallTwiddles[224U], raw);
    SmallTranspose(colRe, rowRe, 16U, 128U, 16U);
    SmallTranspose(colIm, rowIm, 16U, 128U, 16U);
    PipeBarrier<PIPE_V>();

    MidRadix8(colRe, colIm, rowRe, rowIm, raw);
    MidDifTwiddles<128U, 8U>(rowRe, rowIm, raw, smallTwiddles);
    MidRadix4<64U, 8U>(colRe, colIm, rowRe, rowIm, raw);
    MidDifTwiddles<16U, 4U>(colRe, colIm, raw, smallTwiddles[240U]);
    MidRadix4<16U, 32U>(rowRe, rowIm, colRe, colIm, raw);
    if (t.inverse) {
        const float scale = n == 128U ? 1.0f / 16384.0f : 1.0f / 8192.0f;
        Muls(rowRe, rowRe, scale, kMidTile);
        Muls(rowIm, rowIm, -scale, kMidTile);
        PipeBarrier<PIPE_V>();
    }
    MidInterleave(raw, rowRe, rowIm);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const DataCopyParams store{16U, 32U, 0U, static_cast<uint16_t>(32U * (branches - 1U))};
    DataCopy(yGm[batchOffset + branch * 256U], raw, store);
}

// === END INLINED mid_plane_128.h ===
// === BEGIN INLINED pure_aic_dft.h ===

namespace PureAicDft {
constexpr uint16_t kRows = 64;
constexpr uint16_t kWidth = 256;
constexpr uint16_t kRhsChunk = 128;
constexpr uint16_t kOutWidth = 128;

template <typename T, uint32_t Size>
struct Table {
    T values[Size];
};

constexpr Table<double, 128> Cosine() {
    Table<double, 128> result{};
    for (uint32_t i = 0; i <= 32; ++i) {
        const double angle = i * (3.14159265358979323846 / 64.0);
        double term = 1.0;
        double sum = term;
        for (uint32_t j = 1; j <= 10; ++j) {
            term *= -angle * angle / ((2U * j - 1U) * (2U * j));
            sum += term;
        }
        result.values[i] = sum;
    }
    result.values[32] = 0.0;
    for (uint32_t i = 33; i < 128; ++i) {
        const uint32_t reflected = i > 64 ? 128 - i : i;
        result.values[i] = reflected > 32 ? -result.values[64 - reflected] : result.values[reflected];
    }
    return result;
}

constexpr uint16_t HalfBits(double value) {
    const uint16_t sign = value < 0.0 ? 0x8000 : 0;
    double fraction = value < 0.0 ? -value : value;
    if (fraction == 0.0) {
        return 0;
    }
    // All nonzero phase coefficients used here are normal binary16 values.
    uint16_t exponent = 15;
    while (fraction < 1.0) {
        fraction *= 2.0;
        --exponent;
    }
    const double scaled = (fraction - 1.0) * 1024.0;
    const uint16_t lower = static_cast<uint16_t>(scaled);
    const double rest = scaled - lower;
    const uint16_t roundUp = rest > 0.5 || (rest == 0.5 && (lower & 1U));
    return sign | ((exponent << 10U) + lower + roundUp);
}

template <uint32_t N, uint32_t kTile = N == 128 ? 32 : 64>
constexpr Table<float, 2 * N * N> MakeLeft() {
    constexpr uint32_t kParts = N / kTile;
    constexpr uint32_t tileElems = kRows * kTile;
    constexpr auto phase = Cosine();
    Table<float, 2 * N * N> result{};
    for (uint32_t tile = 0; tile < N / kRows; ++tile) {
        for (uint32_t row = 0; row < kRows; ++row) {
            for (uint32_t col = 0; col < N; ++col) {
                const uint32_t p = ((tile * kRows + row) * col * (128 / N)) & 127U;
                const uint32_t k = col % kTile;
                const uint32_t offset = ((row / 16 * (kTile / 8) + k / 8) * 16 + row % 16) * 8 + k % 8;
                const uint32_t base = (tile * kParts * 2 + col / kTile * 2) * tileElems + offset;
                result.values[base] = static_cast<float>(phase.values[p] / N);
                result.values[base + tileElems] = static_cast<float>(phase.values[(32 + 128 - p) & 127U] / N);
            }
        }
    }
    return result;
}

template <bool Rotated, bool FullWidth = false>
constexpr Table<uint16_t, kWidth * kWidth> MakeRight() {
    constexpr auto phase = Cosine();
    Table<uint16_t, 128> coeff{};
    for (uint32_t p = 0; p < 128; ++p) {
        coeff.values[p] = HalfBits(phase.values[p] / 128);
    }
    Table<uint16_t, kWidth * kWidth> result{};
    for (uint32_t k = 0; k < kWidth; ++k) {
        for (uint32_t n = 0; n < kWidth; ++n) {
            const uint32_t p = ((k / 2) * (n / 2)) & 127U;
            const bool sine = ((k ^ n) & 1U) != Rotated;
            const bool negate = Rotated ? ((n & 1U) == 0 || (k & 1U) != 0)
                                        : ((k & 1U) != 0 && (n & 1U) == 0);
            const uint16_t value = coeff.values[sine ? (32 + 128 - p) & 127U : p];
            constexpr uint32_t width = FullWidth ? kWidth : kOutWidth;
            const uint32_t slab = n / width;
            const uint32_t offset = slab * kWidth * width +
                ((k / 16 * (width / 16) + n % width / 16) * 16 + n % 16) * 16 + k % 16;
            result.values[offset] = value ^ (negate ? 0x8000 : 0);
        }
    }
    return result;
}

alignas(4096) static __gm__ constexpr auto left64 = MakeLeft<64>();
alignas(4096) static __gm__ constexpr auto left64Early = MakeLeft<64, 32>();
alignas(4096) static __gm__ constexpr auto left128 = MakeLeft<128>();
alignas(4096) static __gm__ constexpr auto right = MakeRight<false>();
alignas(4096) static __gm__ constexpr auto rightRotated = MakeRight<true>();
alignas(4096) static __gm__ constexpr auto rightFull = MakeRight<false, true>();

// AoS complex multiplication by +i, exactly representable in binary16.
template <uint32_t Width>
constexpr auto MakeRotate() {
    Table<uint16_t, Width * Width> table{};
    for (uint32_t k = 0; k < Width; ++k) {
        const uint32_t n = k ^ 1U;
        const uint32_t nz = ((k / 16 * (Width / 16) + n / 16) * 16 + n % 16) * 16 + k % 16;
        table.values[nz] = (k & 1U) ? 0xbc00U : 0x3c00U;
    }
    return table;
}
alignas(4096) static __gm__ constexpr auto rotate16 = MakeRotate<16>();
alignas(4096) static __gm__ constexpr auto rotate64 = MakeRotate<64>();

template <HardEvent event>
__aicore__ inline void Sync() {
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

template <typename T>
__aicore__ inline void Multiply(const LocalTensor<float> &acc, const LocalTensor<T> &a,
    const LocalTensor<T> &b, uint16_t k, uint16_t n, bool clear, uint8_t unit = 0) {
    MmadParams mm{};
    mm.m = kRows;
    mm.k = k;
    mm.n = n;
    mm.cmatrixInitVal = clear;
    mm.unitFlag = unit;
    Mmad(acc, a, b, mm);
}

template <uint16_t K = kRhsChunk>
__aicore__ inline void LoadHalfA(const LocalTensor<half> &dst, const LocalTensor<half> &src) {
    const LoadData2DParams load{0, K / 16, kRows / 16, 0, 0, false, 0};
    #pragma unroll
    for (uint32_t row = 0; row < kRows / 16; ++row) {
        LoadData(dst[row * 16 * K], src[row * 256], load);
    }
}

template <uint32_t N>
__aicore__ inline void Run(GM_ADDR x, GM_ADDR y, const FourierTransform2DTilingData *t) {
    constexpr uint16_t kTile = N == 128 ? 32 : 64;
    constexpr uint32_t kParts = N / kTile;
    constexpr uint16_t stageWidth = kWidth / 2;
    constexpr uint32_t parts = kWidth / stageWidth;
    constexpr uint16_t rhsK = kRhsChunk;
    constexpr uint16_t rhsWidth = kOutWidth;
    constexpr uint32_t chunks = 4;
    constexpr uint32_t chunksPerGroup = 1;
    constexpr uint32_t rhsChunkElems = rhsK * rhsWidth;
    constexpr uint32_t aChunkElems = rhsK * kRows;
    constexpr uint32_t bSlotBytes = rhsChunkElems * sizeof(half);
    constexpr uint32_t xBytes = N * kWidth * sizeof(float);
    constexpr uint32_t leftElems = kRows * kTile;
    constexpr uint32_t allLeftElems = 2 * kParts * leftElems;
    constexpr uint32_t rightElems = kWidth * kOutWidth;
    constexpr uint32_t rightAddr = xBytes + allLeftElems * sizeof(float);
    constexpr uint32_t rhsSlabs = 2;
    constexpr uint32_t intermediateAddr = rightAddr + rhsSlabs * rightElems * sizeof(half);
    constexpr uint32_t tileElems = kRows * kWidth;
    constexpr uint32_t outTileElems = kRows * rhsWidth;
    static_assert(intermediateAddr + 2 * tileElems * sizeof(half) <= 512 * 1024);
    const uint32_t colTile = GetBlockIdx() & 1U;

    const LocalTensor<float> x1(TPosition::B1, 0, N * kWidth);
    const LocalTensor<float> left1(TPosition::A1, xBytes, allLeftElems);
    const LocalTensor<half> r1(TPosition::B1, rightAddr, rhsSlabs * rightElems);
    const LocalTensor<half> intermediate(TPosition::A1, intermediateAddr, 2 * tileElems);
    const LocalTensor<float> aFloat(TPosition::A2, N == 64 ? 2 * aChunkElems * sizeof(half) : 0, allLeftElems);
    const LocalTensor<float> bFloat(TPosition::B2, 0, 2 * bSlotBytes / sizeof(float));
    const LocalTensor<float> stage1Acc(TPosition::CO1, 0, 2 * tileElems);
    const LocalTensor<half> aHalf(TPosition::A2, 0, 2 * aChunkElems);
    const LocalTensor<half> bHalf(TPosition::B2, 0, 2 * rhsChunkElems);
    const LocalTensor<float> result(TPosition::CO1, 0, outTileElems);

    GlobalTensor<float> in;
    GlobalTensor<float> out;
    GlobalTensor<float> left;
    GlobalTensor<half> rhs;
    GlobalTensor<half> rhsRotated;
    in.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y));
    if constexpr (N == 128) {
        left.SetGlobalBuffer((__gm__ float *)left128.values);
    } else {
        left.SetGlobalBuffer((__gm__ float *)left64.values);
    }
    rhs.SetGlobalBuffer((__gm__ half *)right.values);
    rhsRotated.SetGlobalBuffer((__gm__ half *)rightRotated.values);
    const LoadData2DParams loadLeft{0, static_cast<uint8_t>(2 * leftElems / 128), 1, 0, 0, false, 0};
    const Nd2NzParams packK{kTile / 16, 16, kWidth, 16 * kWidth, kWidth, 16, 1, 16 * kWidth};
    const LoadData2dTransposeParams loadX{0, stageWidth / 16, 1, 0, stageWidth / 16 - 1};
    const FixpipeParamsV220 toL1{stageWidth, kRows, kRows, kRows, false,
        QuantMode_t::F322F16, 0, 1, 0, 0, 0};
    const LoadData2DParams loadRight{0, rhsChunkElems / 256, 1, 0, 0, false, 0};
    const FixpipeParamsV220 toGm{rhsWidth, kRows, kRows, kWidth, false,
        QuantMode_t::NoQuant, 0, 1, 0, 0, 0};
    constexpr decltype(EVENT_ID0) xReady[] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
    constexpr decltype(EVENT_ID0) leftReady[] = {EVENT_ID2, EVENT_ID3};
    constexpr decltype(EVENT_ID0) rhsReady[] = {EVENT_ID4, EVENT_ID5, EVENT_ID6, EVENT_ID7};
    constexpr decltype(EVENT_ID0) fixReady[] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
    constexpr decltype(EVENT_ID0) slots[] = {EVENT_ID0, EVENT_ID1};

    const uint32_t firstBlockTile = GetBlockIdx() / 2U;
    uint32_t tile = firstBlockTile;
    const uint32_t totalTiles = t->B * (N / kRows);
    const uint32_t tileStep = t->numCores / 2U;
    if (tile >= totalTiles) {
        return;
    }
    do {
        const uint32_t batch = tile / (N / kRows);
        const uint32_t rowTile = tile % (N / kRows);
        const uint32_t leftBase = rowTile * allLeftElems;
        #pragma unroll
        for (uint32_t kPart = 0; kPart < kParts; ++kPart) {
            const uint32_t leftOffset = kPart * 2 * leftElems;
            const uint32_t xOffset = kPart * kTile * kWidth;
            DataCopy(left1[leftOffset], left[leftBase + leftOffset], 2 * leftElems);
            if constexpr (N != 128) {
                SetFlag<HardEvent::MTE2_MTE1>(leftReady[kPart]);
            }
            DataCopy(x1[xOffset], in[batch * N * kWidth + xOffset], packK);
            SetFlag<HardEvent::MTE2_MTE1>(xReady[kPart]);
        }
        const bool firstTile = tile == firstBlockTile;
        if (firstTile) {
            #pragma unroll
            for (uint32_t chunk = 0; chunk < 4; ++chunk) {
                const auto &table = chunk < 2 ? rhs : rhsRotated;
                DataCopy(r1[chunk * chunksPerGroup * rhsChunkElems],
                    table[colTile * rightElems + (chunk % 2) * chunksPerGroup * rhsChunkElems],
                    chunksPerGroup * rhsChunkElems);
                SetFlag<HardEvent::MTE2_MTE1>(rhsReady[chunk]);
            }
        }
        SetHF32Mode(HF32Mode::ENABLE);
        #pragma unroll
        for (uint32_t kPart = 0; kPart < kParts; ++kPart) {
            if constexpr (N == 128) {
                WaitFlag<HardEvent::MTE2_MTE1>(xReady[kPart]);
            } else {
                WaitFlag<HardEvent::MTE2_MTE1>(leftReady[kPart]);
            }
            const uint32_t aBase = kPart * 2 * leftElems;
            LoadData(aFloat[aBase], left1[aBase], loadLeft);
            if constexpr (N != 128) {
                WaitFlag<HardEvent::MTE2_MTE1>(xReady[kPart]);
            }
            if constexpr (N == 128) {
                #pragma unroll
                for (uint32_t part = 0; part < parts; ++part) {
                    const auto slot = slots[part];
                    const auto b = bFloat[part * bSlotBytes / sizeof(float)];
                    if (kPart != 0) {
                        WaitFlag<HardEvent::M_MTE1>(slot);
                    }
                    #pragma unroll
                    for (uint32_t k = 0; k < kTile / 16; ++k) {
                        const uint32_t source = kPart * kTile * kWidth + k * kWidth * 16 + part * stageWidth * 16;
                        LoadDataWithTranspose(b[k * stageWidth * 16], x1[source], loadX);
                    }
                    SetFlag<HardEvent::MTE1_M>(slot);
                    WaitFlag<HardEvent::MTE1_M>(slot);
                    const uint32_t start = part * kRows * stageWidth;
                    const bool finished = kPart + 1 == kParts;
                    Multiply(stage1Acc[start], aFloat[aBase], b, kTile, stageWidth, kPart == 0);
                    if (finished) {
                        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                    }
                    Multiply(stage1Acc[tileElems + start], aFloat[aBase + leftElems], b, kTile, stageWidth, kPart == 0);
                    SetFlag<HardEvent::M_MTE1>(slot);
                    if (finished) {
                        SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                        Fixpipe<half, float, CFG_NZ>(intermediate[start], stage1Acc[start], toL1);
                        SetFlag<HardEvent::FIX_MTE1>(fixReady[part]);
                        WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                        Fixpipe<half, float, CFG_NZ>(intermediate[tileElems + start], stage1Acc[tileElems + start], toL1);
                        SetFlag<HardEvent::FIX_MTE1>(fixReady[2 + part]);

                    }
                }
                if (kPart + 1 == kParts) {
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    if (firstTile) {
                        WaitFlag<HardEvent::MTE2_MTE1>(rhsReady[0]);
                    }
                    LoadData(bHalf, r1, loadRight);
                    WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
                    LoadHalfA<rhsK>(aHalf, intermediate);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                }
            } else {
                #pragma unroll
                for (uint32_t part = 0; part < parts; ++part) {
                    const auto slot = slots[part];
                    const auto b = bFloat[part * bSlotBytes / sizeof(float)];
                    if (kPart != 0) {
                        WaitFlag<HardEvent::M_MTE1>(slot);
                    }
                    #pragma unroll
                    for (uint32_t k = 0; k < kTile / 16; ++k) {
                        const uint32_t source = kPart * kTile * kWidth + k * kWidth * 16 + part * stageWidth * 16;
                        LoadDataWithTranspose(b[k * stageWidth * 16], x1[source], loadX);
                    }
                    SetFlag<HardEvent::MTE1_M>(slot);
                }
                #pragma unroll
                for (uint32_t part = 0; part < parts; ++part) {
                    const auto slot = slots[part];
                    const auto b = bFloat[part * bSlotBytes / sizeof(float)];
                    WaitFlag<HardEvent::MTE1_M>(slot);
                    const uint32_t start = part * kRows * stageWidth;
                    const bool finished = kPart + 1 == kParts;
                    Multiply(stage1Acc[start], aFloat[aBase], b, kTile, stageWidth, kPart == 0);
                    if (finished) {
                        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                    }
                    Multiply(stage1Acc[tileElems + start], aFloat[aBase + leftElems], b, kTile, stageWidth, kPart == 0);
                    SetFlag<HardEvent::M_MTE1>(slot);
                    if (finished) {
                        SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                        Fixpipe<half, float, CFG_NZ>(intermediate[start], stage1Acc[start], toL1);
                        SetFlag<HardEvent::FIX_MTE1>(fixReady[part]);
                        WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                        Fixpipe<half, float, CFG_NZ>(intermediate[tileElems + start], stage1Acc[tileElems + start], toL1);
                        SetFlag<HardEvent::FIX_MTE1>(fixReady[2 + part]);
                        if (part == 0) {
                            // Both stage-1 B tiles are queued. Refill the first slot
                            // while Cube and Fixpipe finish the second tile.
                            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                            if (firstTile) {
                                WaitFlag<HardEvent::MTE2_MTE1>(rhsReady[0]);
                            }
                            LoadData(bHalf, r1, loadRight);
                            WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
                            LoadHalfA<rhsK>(aHalf, intermediate);
                            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                        }
                    }
                }
            }
        }
        SetHF32Mode(HF32Mode::DISABLE);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        Multiply(result, aHalf, bHalf, rhsK, rhsWidth, true);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);

        #pragma unroll
        for (uint32_t chunk = 1; chunk < chunks; ++chunk) {
            const auto slot = slots[chunk % 2];
            const auto a = aHalf[(chunk % 2) * aChunkElems];
            const auto b = bHalf[(chunk % 2) * rhsChunkElems];
            WaitFlag<HardEvent::M_MTE1>(slot);
            const uint32_t group = chunk / chunksPerGroup;
            if (firstTile && chunk % chunksPerGroup == 0) {
                WaitFlag<HardEvent::MTE2_MTE1>(rhsReady[group]);
            }
            LoadData(b, r1[chunk * rhsChunkElems], loadRight);
            if (chunk % chunksPerGroup == 0) {
                WaitFlag<HardEvent::FIX_MTE1>(fixReady[group]);
            }
            LoadHalfA<rhsK>(a, intermediate[chunk * aChunkElems]);
            SetFlag<HardEvent::MTE1_M>(slot);
            WaitFlag<HardEvent::MTE1_M>(slot);
            Multiply(result, a, b, rhsK, rhsWidth, false);
            if (chunk + 2 < chunks) {
                SetFlag<HardEvent::M_MTE1>(slot);
            }
        }
        Sync<HardEvent::M_FIX>();
        Fixpipe<float, float, CFG_ROW_MAJOR>(out[tile * tileElems + colTile * kOutWidth], result, toGm);
        tile += tileStep;
        if (tile >= totalTiles) {
            break;
        }
        Sync<HardEvent::M_MTE1>();
        Sync<HardEvent::FIX_M>();
        Sync<HardEvent::MTE1_MTE2>();
    } while (true);
}

template <uint32_t N>
__aicore__ inline void RunSingleTile(GM_ADDR x, GM_ADDR y) {
    constexpr uint32_t kTile = 32;
    constexpr uint32_t kParts = N / kTile;
    constexpr uint32_t leftElems = kRows * kTile;
    constexpr uint32_t allLeft = 2 * kParts * leftElems;
    constexpr uint32_t tileElems = kRows * kWidth;
    constexpr uint32_t rhsChunk = 64 * kWidth;
    constexpr uint32_t aChunk = 64 * kRows;
    constexpr uint32_t xBytes = N * kWidth * sizeof(float);
    constexpr uint32_t rhsAddr = xBytes + allLeft * sizeof(float);
    constexpr uint32_t rotAddr = rhsAddr + 4 * rhsChunk * sizeof(half);
    constexpr uint32_t rotWidth = N == 128 ? 16 : 64;
    constexpr uint32_t rotElems = rotWidth * rotWidth;
    constexpr uint32_t midAddr = rotAddr + rotElems * sizeof(half);
    static_assert(midAddr + 2 * tileElems * sizeof(half) <= 512 * 1024);
    const uint32_t tile = GetBlockIdx();
    const uint32_t batch = tile / (N / kRows);
    const uint32_t rowTile = tile % (N / kRows);

    GlobalTensor<float> in, out, left;
    GlobalTensor<half> rhs, rot;
    in.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y));
    if constexpr (N == 128) {
        left.SetGlobalBuffer((__gm__ float *)left128.values);
    } else {
        left.SetGlobalBuffer((__gm__ float *)left64Early.values);
    }
    rhs.SetGlobalBuffer((__gm__ half *)rightFull.values);
    if constexpr (N == 128) {
        rot.SetGlobalBuffer((__gm__ half *)rotate16.values);
    } else {
        rot.SetGlobalBuffer((__gm__ half *)rotate64.values);
    }

    const LocalTensor<float> x1(TPosition::B1, 0, N * kWidth);
    const LocalTensor<float> left1(TPosition::A1, xBytes, allLeft);
    const LocalTensor<half> right1(TPosition::B1, rhsAddr, 4 * rhsChunk);
    const LocalTensor<half> rotate1(TPosition::B1, rotAddr, rotElems);
    const LocalTensor<half> ph(TPosition::A1, midAddr, tileElems);
    const LocalTensor<half> sh(TPosition::A1, midAddr + tileElems * sizeof(half), tileElems);
    const LocalTensor<float> af(TPosition::A2, N == 64 ? 16384 : 0, allLeft);
    const LocalTensor<float> bf(TPosition::B2, 0, 16384);
    const LocalTensor<half> ar(TPosition::A2, 0, 4 * aChunk);
    const LocalTensor<half> a0(TPosition::A2, 4 * aChunk * sizeof(half), 2 * aChunk);
    const LocalTensor<half> b0(TPosition::B2, 0, 2 * rhsChunk);
    const LocalTensor<float> c(TPosition::CO1, 0, 2 * tileElems);
    const auto result = c[tileElems];
    const Nd2NzParams pack{kTile / 16, 16, kWidth, 16 * kWidth, kWidth, 16, 1, 16 * kWidth};
    const LoadData2DParams loadLeft{0, static_cast<uint8_t>(2 * leftElems / 128), 1, 0, 0, false, 0};
    const LoadData2dTransposeParams loadX{0, 8, 1, 0, 7};
    const FixpipeParamsV220 toL1{128, kRows, kRows, kRows, false, QuantMode_t::F322F16, 0, 1, 0, 0, 3};
    const LoadData2DParams loadRot{0, rotElems / 256, 1, 0, 0, false, 0};
    const LoadData2DParams loadRhs{0, 64, 1, 0, 0, false, 0};
    constexpr decltype(EVENT_ID0) events[] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
    constexpr decltype(EVENT_ID0) ready[] = {EVENT_ID4, EVENT_ID5, EVENT_ID6, EVENT_ID7};

    #pragma unroll
    for (uint32_t kp = 0; kp < kParts; ++kp) {
        const uint32_t lo = kp * 2 * leftElems;
        const uint32_t xo = kp * kTile * kWidth;
        DataCopy(left1[lo], left[rowTile * allLeft + lo], 2 * leftElems);
        if constexpr (N == 64) {
            SetFlag<HardEvent::MTE2_MTE1>(events[kp + 2]);
        }
        DataCopy(x1[xo], in[batch * N * kWidth + xo], pack);
        SetFlag<HardEvent::MTE2_MTE1>(events[kp]);
    }
    DataCopy(rotate1, rot, rotElems);
    #pragma unroll
    for (uint32_t chunk = 0; chunk < 4; ++chunk) {
        DataCopy(right1[chunk * rhsChunk], rhs[chunk * rhsChunk], rhsChunk);
        SetFlag<HardEvent::MTE2_MTE1>(ready[chunk]);
    }

    SetHF32Mode(HF32Mode::ENABLE);
    #pragma unroll
    for (uint32_t kp = 0; kp < kParts; ++kp) {
        if constexpr (N == 128) {
            WaitFlag<HardEvent::MTE2_MTE1>(events[kp]);
        } else {
            WaitFlag<HardEvent::MTE2_MTE1>(events[kp + 2]);
        }
        const uint32_t ab = kp * 2 * leftElems;
        LoadData(af[ab], left1[ab], loadLeft);
        if constexpr (N == 64) {
            WaitFlag<HardEvent::MTE2_MTE1>(events[kp]);
        }
        // Two independent B2 slots. Retain the cosine accumulators in CO1.
        #pragma unroll
        for (uint32_t part = 0; part < 2; ++part) {
            const auto slot = events[part];
            const auto b = bf[part * 8192];
            if (kp) {
                WaitFlag<HardEvent::M_MTE1>(slot);
            }
            #pragma unroll
            for (uint32_t k = 0; k < kTile / 16; ++k) {
                const uint32_t src = kp * kTile * kWidth + k * kWidth * 16 + part * 128 * 16;
                LoadDataWithTranspose(b[k * 128 * 16], x1[src], loadX);
            }
            SetFlag<HardEvent::MTE1_M>(slot);
            WaitFlag<HardEvent::MTE1_M>(slot);
            const uint32_t offset = part * kRows * 128;
            Multiply(c[offset], af[ab], b, kTile, 128, kp == 0);
            Multiply(c[tileElems + offset], af[ab + leftElems], b, kTile, 128,
                kp == 0, kp + 1 == kParts ? 3 : 2);
            SetFlag<HardEvent::M_MTE1>(slot);
            if (kp + 1 == kParts) {
                // Only sine rows must leave L0C for the in-place rotation.
                Fixpipe<half, float, CFG_NZ>(sh[offset], c[tileElems + offset], toL1);
                SetFlag<HardEvent::FIX_MTE1>(events[2 + part]);
            }
        }
    }
    SetHF32Mode(HF32Mode::DISABLE);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_MTE1>(ready[0]);
    LoadData(b0, rotate1, loadRot);

    if constexpr (N == 128) {
        // NZ [N/16][M][16] is also an M'=M*N/16, K=16 L0A.
        // Fold eight column fractals per half into M, updating the
        // identical physical CO1 offsets with a single signed permutation.
        constexpr uint32_t slab = kRows * 128;
        #pragma unroll
        for (uint32_t part = 0; part < 2; ++part) {
            WaitFlag<HardEvent::FIX_MTE1>(events[2 + part]);
            LoadData(ar[part * slab], sh[part * slab],
                LoadData2DParams{0, slab / 256, 1, 0, 0, false, 0});
            SetFlag<HardEvent::MTE1_M>(events[part]);
        }
        #pragma unroll
        for (uint32_t part = 0; part < 2; ++part) {
            WaitFlag<HardEvent::MTE1_M>(events[part]);
            MmadParams mm{};
            mm.m = slab / 16;
            mm.k = 16;
            mm.n = 16;
            mm.cmatrixInitVal = false;
            mm.unitFlag = 3;
            Mmad(c[part * slab], ar[part * slab], b0, mm);
            if (part == 1) {
                SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            }
            Fixpipe<half, float, CFG_NZ>(ph[part * slab], c[part * slab], toL1);
            SetFlag<HardEvent::FIX_MTE1>(events[part]);
            if (part == 0) {
                LoadData(b0[rhsChunk], right1, loadRhs);
            }
        }
    } else {
        // P = C*X + (S*X)*J, retaining the cosine result in FP32 CO1.
        #pragma unroll
        for (uint32_t group = 0; group < 4; ++group) {
            if ((group & 1U) == 0) {
                WaitFlag<HardEvent::FIX_MTE1>(events[2 + group / 2]);
            }
            // Independent A2 addresses keep RHS prefetch off the S load path.
            LoadHalfA<64>(ar[group * aChunk], sh[group * aChunk]);
            SetFlag<HardEvent::MTE1_M>(events[group]);
        }
        #pragma unroll
        for (uint32_t group = 0; group < 4; ++group) {
            WaitFlag<HardEvent::MTE1_M>(events[group]);
            Multiply(c[group * aChunk], ar[group * aChunk], b0, 64, 64, false, 3);
            if (group == 3) {
                SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            }
            if (group & 1U) {
                const uint32_t offset = (group - 1) * aChunk;
                Fixpipe<half, float, CFG_NZ>(ph[offset], c[offset], toL1);
                SetFlag<HardEvent::FIX_MTE1>(events[group / 2]);
                if (group == 1) {
                    LoadData(b0[rhsChunk], right1, loadRhs);
                }
            }
        }
    }
    // S's two Fixpipe events were consumed above. Reuse its disjoint
    // CO1 region for the output, without waiting for the second P store.
    #pragma unroll
    for (uint32_t chunk = 0; chunk < 4; ++chunk) {
        const auto slot = events[chunk % 2];
        const auto a = a0[(chunk % 2) * aChunk];
        const auto b = b0[((chunk + 1) % 2) * rhsChunk];
        if (chunk) {
            WaitFlag<HardEvent::M_MTE1>(slot);
            WaitFlag<HardEvent::MTE2_MTE1>(ready[chunk]);
            LoadData(b, right1[chunk * rhsChunk], loadRhs);
        }
        if ((chunk & 1U) == 0) {
            WaitFlag<HardEvent::FIX_MTE1>(events[chunk / 2]);
        }
        LoadHalfA<64>(a, ph[chunk * aChunk]);
        SetFlag<HardEvent::MTE1_M>(slot);
        WaitFlag<HardEvent::MTE1_M>(slot);
        Multiply(result, a, b, 64, kWidth, chunk == 0, chunk == 3 ? 3 : 2);
        if (chunk < 2) {
            SetFlag<HardEvent::M_MTE1>(slot);
        }
    }
    const FixpipeParamsV220 toGm{kWidth, kRows, kRows, kWidth, false, QuantMode_t::NoQuant, 0, 1, 0, 0, 3};
    Fixpipe<float, float, CFG_ROW_MAJOR>(out[tile * tileElems], result, toGm);
} // RunSingleTile
}

__aicore__ inline void RunPureAicDft(GM_ADDR x, GM_ADDR y, const FourierTransform2DTilingData &t) {
    if ASCEND_IS_AIC {
        if (t.N == 128U) {
            PureAicDft::Run<128>(x, y, &t);
        } else {
            PureAicDft::Run<64>(x, y, &t);
        }
    }
}


// === END INLINED pure_aic_dft.h ===
// === BEGIN INLINED pure_aic_small.h ===

namespace PureAicSmall {
using PureAicDft::Cosine;
using PureAicDft::HalfBits;
using PureAicDft::Sync;
using PureAicDft::Table;

template <uint32_t N, uint32_t Rows, uint32_t K, bool Inverse>
constexpr auto MakeLeft() {
    constexpr auto phase = Cosine();
    Table<float, 2 * Rows * K> table{};
    for (uint32_t row = 0; row < N; ++row) {
        for (uint32_t col = 0; col < N; ++col) {
            const uint32_t p = (row * col * (128 / N)) & 127U;
            const uint32_t offset = ((row / 16 * (K / 8) + col / 8) * 16 + row % 16) * 8 + col % 8;
            table.values[offset] = static_cast<float>(phase.values[p] / (Inverse ? N : 1));
            table.values[Rows * K + offset] =
                static_cast<float>(phase.values[(160 - p) & 127U] * (Inverse ? 1.0 / N : -1.0));
        }
    }
    return table;
}

template <uint32_t M, bool Inverse, uint32_t width = 2 * M>
constexpr auto MakeRight() {
    constexpr auto phase = Cosine();
    using Coeff = std::conditional_t<Inverse, uint16_t, float>;
    Table<Coeff, 2 * width * width> table{};
    for (uint32_t term = 0; term < 2; ++term) {
        for (uint32_t k = 0; k < 2 * M; ++k) {
            for (uint32_t n = 0; n < 2 * M; ++n) {
                const uint32_t p = (k / 2 * (n / 2) * (128 / M)) & 127U;
                const bool sine = ((k ^ n) & 1U) != term;
                const bool negate = term == 1 ? ((n & 1U) == 0 || (k & 1U) != 0)
                                              : ((k & 1U) != 0 && (n & 1U) == 0);
                const double value = phase.values[sine ? (160 - p) & 127U : p] *
                    (negate != (!Inverse && sine) ? -1.0 : 1.0);
                if constexpr (Inverse) {
                    const uint32_t offset = ((k / 16 * (width / 16) + n / 16) * 16 + n % 16) * 16 + k % 16;
                    table.values[term * width * width + offset] = HalfBits(value / M);
                } else {
                    // FP32 weights are stored directly in K8/N16 L0B fractals.
                    const uint32_t offset = ((k / 8 * (width / 16) + n / 16) * 16 + n % 16) * 8 + k % 8;
                    table.values[term * width * width + offset] = static_cast<float>(value);
                }
            }
        }
    }
    return table;
}

alignas(4096) static __gm__ constexpr auto left4 = MakeLeft<4, 16, 16, true>();
alignas(4096) static __gm__ constexpr auto right16 = MakeRight<16, true, 64>();
alignas(4096) static __gm__ constexpr auto left16 = MakeLeft<16, 16, 16, true>();
alignas(4096) static __gm__ constexpr auto right32 = MakeRight<32, true>();

// [tile][term][K16][N16][n][k]: contiguous K128/N32 B2 per column tile.
constexpr auto MakeRight32HalfColumns() {
    constexpr auto full = MakeRight<32, true>();
    Table<uint16_t, 2 * 64 * 64> split{};
    for (uint32_t t = 0; t < 2; ++t) {
        for (uint32_t term = 0; term < 2; ++term) {
            for (uint32_t k = 0; k < 4; ++k) {
                for (uint32_t i = 0; i < 512; ++i) {
                    split.values[t * 4096 + term * 2048 + k * 512 + i] =
                        full.values[term * 4096 + (k * 2 + t) * 512 + i];
                }
            }
        }
    }
    return split;
}
// H1[k,n] = (-1)^k H0[k^1,n]. Each packed B2 fractal is
// already a 16x16 row-major H0^T and can be a ZZ A2 fractal.
constexpr auto MakeCompactRight32() {
    constexpr auto full = MakeRight32HalfColumns();
    Table<uint16_t, 2 * (2048 + 256)> compact{};
    for (uint32_t tile = 0; tile < 2; ++tile) {
        const uint32_t base = tile * 2304;
        for (uint32_t i = 0; i < 2048; ++i) {
            compact.values[base + i] = full.values[tile * 4096 + i];
        }
        for (uint32_t k = 0; k < 16; ++k) {
            compact.values[base + 2048 + k * 16 + (k ^ 1U)] =
                (k & 1U) ? 0xbc00U : 0x3c00U;
        }
    }
    return compact;
}
constexpr bool CheckCompactRight32() {
    constexpr auto full = MakeRight32HalfColumns();
    for (uint32_t tile = 0; tile < 2; ++tile) {
        for (uint32_t i = 0; i < 2048; ++i) {
            const uint16_t got = full.values[tile * 4096 + (i ^ 1U)] ^ ((i & 1U) ? 0x8000U : 0U);
            const uint16_t expected = full.values[tile * 4096 + 2048 + i];
            if (got != expected && ((got | expected) & 0x7fffU) != 0) {
                return false;
            }
        }
    }
    return true;
}
static_assert(CheckCompactRight32());
alignas(4096) static __gm__ constexpr auto right32Compact = MakeCompactRight32();

constexpr auto MakeFullRowRight32() {
    constexpr auto full = MakeRight<32, true>();
    Table<uint16_t, 4352> compact{};
    for (uint32_t i = 0; i < 4096; ++i) {
        compact.values[i] = full.values[i];
    }
    for (uint32_t k = 0; k < 16; ++k) {
        compact.values[4096 + k * 16 + (k ^ 1U)] =
            (k & 1U) ? 0xbc00U : 0x3c00U;
    }
    return compact;
}
constexpr auto MakeHalfRowLeft16() {
    constexpr auto full = MakeLeft<16, 16, 16, true>();
    Table<float, 1024> result{};
    for (uint32_t tile = 0; tile < 2; ++tile) {
        for (uint32_t term = 0; term < 2; ++term) {
            for (uint32_t k = 0; k < 2; ++k) {
                for (uint32_t row = 0; row < 8; ++row) {
                    for (uint32_t i = 0; i < 8; ++i) {
                        result.values[tile * 512 + term * 256 + k * 128 + row * 8 + i] =
                            full.values[term * 256 + k * 128 + (tile * 8 + row) * 8 + i];
                    }
                }
            }
        }
    }
    return result;
}
alignas(4096) static __gm__ constexpr auto right32FullRows = MakeFullRowRight32();
alignas(4096) static __gm__ constexpr auto left16HalfRows = MakeHalfRowLeft16();
constexpr auto MakePairedLeft32Forward() {
    constexpr auto original = MakeLeft<32, 32, 32, false>();
    Table<float, 2048> table{};
    // C0,S0,C1,S1: the K64 correction operand is also the K128 output operand.
    for (uint32_t m = 0; m < 4; ++m) {
        for (uint32_t i = 0; i < 512; ++i) {
            table.values[m * 512 + i] = original.values[((m % 2) * 2 + m / 2) * 512 + i];
        }
    }
    return table;
}
alignas(4096) static __gm__ constexpr auto left32Forward = MakePairedLeft32Forward();

// Correction coefficients may be binary16 subnormals.
constexpr uint16_t SplitHalfBits(double x) {
    const uint16_t sign = x < 0.0 ? 0x8000U : 0U;
    const double ax = x < 0.0 ? -x : x;
    if (ax >= 1.0 / 16384.0) {
        return HalfBits(x);
    }
    const double scaled = ax * 16777216.0;
    const uint16_t base = static_cast<uint16_t>(scaled);
    const double rem = scaled - base;
    return sign | (base + (rem > 0.5 || (rem == 0.5 && (base & 1U))));
}

constexpr double SplitHalfValue(uint16_t bits) {
    const uint16_t exp = (bits >> 10) & 31U;
    double value = (bits & 1023U) * (1.0 / 16777216.0);
    if (exp != 0U) {
        value += 1.0 / 16384.0;
        for (uint32_t i = 1; i < exp; ++i) {
            value *= 2.0;
        }
    }
    return (bits & 0x8000U) ? -value : value;
}

constexpr auto MakeHarmonicForwardWeights() {
    constexpr auto full = MakeRight<32, false>();
    constexpr auto phase = Cosine();
    // Rounded complex roots contain only Fourier modes l=1 mod 4.
    // W_half = F*A = A^T*F, A[p,n] = sum_{l*n=p} a_l.
    Table<double, 32 * 32> d{};
    for (uint32_t i = 0; i < 32; ++i) {
        d.values[i * 32 + i] = 1.0;
    }
    for (uint32_t l = 1; l < 32; l += 4) {
        double coeff = 0.0;
        for (uint32_t q = 0; q < 32; ++q) {
            const double c = SplitHalfValue(SplitHalfBits(static_cast<float>(phase.values[4 * q])));
            const double s = SplitHalfValue(SplitHalfBits(static_cast<float>(phase.values[(160 - 4 * q) & 127U])));
            const uint32_t p = (4 * l * q) & 127U;
            coeff += c * phase.values[p] + s * phase.values[(160 - p) & 127U];
        }
        coeff /= 32.0;
        for (uint32_t n = 0; n < 32; ++n) {
            d.values[(l * n % 32) * 32 + n] -= coeff;
        }
    }
    // A^-1 - I = D + D^2 + D^3 + ..., D=I-A, ||D||_1 < 0.0003.
    Table<double, 32 * 32> d2{}, d3{};
    for (uint32_t k = 0; k < 32; ++k) {
        for (uint32_t n = 0; n < 32; ++n) {
            for (uint32_t j = 0; j < 32; ++j) {
                d2.values[k * 32 + n] += d.values[k * 32 + j] * d.values[j * 32 + n];
            }
        }
    }
    for (uint32_t k = 0; k < 32; ++k) {
        for (uint32_t n = 0; n < 32; ++n) {
            for (uint32_t j = 0; j < 32; ++j) {
                d3.values[k * 32 + n] += d2.values[k * 32 + j] * d.values[j * 32 + n];
            }
        }
    }
    // [-I64 + pre-correction][repeated diagonal rounding residual I16]
    // [high DFT K128,N64]. The diagonal depends only on the index mod 8
    // in complex coordinates, so all N16 fractals share its correction.
    Table<uint16_t, 256 + 3 * 64 * 64> table{};
    for (uint32_t k = 0; k < 64; ++k) {
        for (uint32_t n = k % 2; n < 64; n += 2) {
            const uint32_t off = n / 2 * 32 + k / 2;
            const uint32_t nz = ((k / 16 * 4 + n / 16) * 16 + n % 16) * 16 + k % 16;
            const double v = d.values[off] + d2.values[off] + d3.values[off] - (k == n ? 1.0 : 0.0);
            const uint16_t hi = SplitHalfBits(v);
            table.values[nz] = hi;
            if (k == n && k < 16) {
                table.values[4096 + k * 17] = SplitHalfBits(v - SplitHalfValue(hi));
            }
        }
    }
    for (uint32_t k = 0; k < 128; ++k) {
        for (uint32_t n = 0; n < 64; ++n) {
            const uint32_t localK = k % 64;
            const uint32_t old = k / 64 * 4096 +
                ((localK / 8 * 4 + n / 16) * 16 + n % 16) * 8 + localK % 8;
            const uint32_t nz = ((k / 16 * 4 + n / 16) * 16 + n % 16) * 16 + k % 16;
            table.values[4352 + nz] = SplitHalfBits(full.values[old]);
        }
    }
    return table;
}
alignas(4096) static __gm__ constexpr auto harmonic32Forward = MakeHarmonicForwardWeights();

template <uint16_t K, uint16_t Width>
__aicore__ inline void LoadFloatB(const LocalTensor<float> &dst, const LocalTensor<float> &src) {
    const LoadData2dTransposeParams load{0, Width / 16, 1, 0, Width / 16 - 1};
    #pragma unroll
    for (uint32_t k = 0; k < K / 16; ++k) {
        LoadDataWithTranspose(dst[k * Width * 16], src[k * Width * 16], load);
    }
}

template <uint16_t Rows, uint16_t K, uint16_t Width, typename T>
__aicore__ inline void Multiply(const LocalTensor<float> &c, const LocalTensor<T> &a,
    const LocalTensor<T> &b, bool clear) {
    MmadParams mm{};
    mm.m = Rows;
    mm.k = K;
    mm.n = Width;
    mm.cmatrixInitVal = clear;
    Mmad(c, a, b, mm);
}


template <uint16_t N, uint16_t OutputWidth>
__aicore__ inline void Inverse(GM_ADDR x, GM_ADDR y) {
    constexpr uint16_t rows = 16;
    constexpr uint16_t inner = 16;
    // Four-row input uses the same 64-column L0C-to-L1 layout as the 16-row path.
    constexpr uint16_t Width = 64;
    constexpr uint32_t leftElems = rows * inner;
    constexpr uint32_t planeElems = rows * Width;
    constexpr uint32_t xElems = inner * Width;
    constexpr uint32_t rightElems = Width * Width;
    constexpr uint32_t rhsAddr = (2 * leftElems + xElems) * sizeof(float);
    const uint32_t offset = GetBlockIdx() * N * OutputWidth;

    GlobalTensor<float> in, out, lhs;
    GlobalTensor<half> rhs;
    in.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y));
    if constexpr (N == 4) {
        lhs.SetGlobalBuffer((__gm__ float *)left4.values);
        rhs.SetGlobalBuffer((__gm__ half *)right16.values);
    } else {
        lhs.SetGlobalBuffer((__gm__ float *)left16.values);
        rhs.SetGlobalBuffer((__gm__ half *)right32.values);
    }

    const LocalTensor<float> left1(TPosition::A1, 0, 2 * leftElems);
    const LocalTensor<float> x1(TPosition::B1, 2 * leftElems * sizeof(float), xElems);
    const LocalTensor<half> right1(TPosition::B1, rhsAddr, 2 * rightElems);
    const LocalTensor<half> intermediate(TPosition::A1, rhsAddr + 2 * rightElems * sizeof(half), 2 * planeElems);
    const LocalTensor<float> left0(TPosition::A2, 0, 2 * leftElems);
    const LocalTensor<float> x0(TPosition::B2, 0, xElems);
    const LocalTensor<half> a0(TPosition::A2, 0, 2 * planeElems);
    const LocalTensor<half> b0(TPosition::B2, xElems * sizeof(float), 2 * rightElems);
    const LocalTensor<float> acc(TPosition::CO1, 0, 2 * planeElems);

    if constexpr (N < inner) {
        InitConstValue<float>(x1, {1, xElems / 8, 0, 0.0f});
        PipeBarrier<PIPE_MTE2>();
    }
    DataCopy(left1, lhs, 2 * leftElems);
    DataCopy(x1, in[offset], Nd2NzParams{1, N, OutputWidth, N * OutputWidth, OutputWidth, inner, 1, inner * Width});
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    DataCopy(right1, rhs, 2 * rightElems);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);

    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    LoadData(left0, left1, LoadData2DParams{0, 2 * leftElems / 128, 1, 0, 0, false, 0});
    LoadFloatB<inner, Width>(x0, x1);
    Sync<HardEvent::MTE1_M>();
    SetHF32Mode(HF32Mode::ENABLE);
    Multiply<rows, inner, Width>(acc, left0, x0, true);
    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
    Multiply<rows, inner, Width>(acc[planeElems], left0[leftElems], x0, true);
    SetFlag<HardEvent::M_FIX>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    const LoadData2DParams loadB{0, 2 * rightElems / 256, 1, 0, 0, false, 0};
    LoadData(b0, right1, loadB);
    const FixpipeParamsV220 toL1{Width, rows, rows, rows, false, QuantMode_t::F322F16, 0, 1, 0, 0, 0};
    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    Fixpipe<half, float, CFG_NZ>(intermediate, acc, toL1);
    WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
    Fixpipe<half, float, CFG_NZ>(intermediate[planeElems], acc[planeElems], toL1);
    SetHF32Mode(HF32Mode::DISABLE);
    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
    Sync<HardEvent::FIX_MTE1>();
    const LoadData2DParams loadA{0, Width / 16, rows / 16, 0, 0, false, 0};
    #pragma unroll
    for (uint32_t term = 0; term < 2; ++term) {
        #pragma unroll
        for (uint32_t row = 0; row < rows / 16; ++row) {
            LoadData(a0[term * planeElems + row * 16 * Width], intermediate[term * planeElems + row * 256], loadA);
        }
        SetFlag<HardEvent::MTE1_M>(term == 0 ? EVENT_ID0 : EVENT_ID1);
    }
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    Multiply<rows, Width, Width>(acc, a0, b0, true);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
    PipeBarrier<PIPE_M>();
    Multiply<rows, Width, Width>(acc, a0[planeElems], b0[rightElems], false);
    Sync<HardEvent::M_MTE1>();
    Sync<HardEvent::M_FIX>();
    const FixpipeParamsV220 toGm{OutputWidth, N, rows, OutputWidth, false, QuantMode_t::NoQuant, 0, 1, 0, 0, 0};
    Fixpipe<float, float, CFG_ROW_MAJOR>(out[offset], acc, toGm);
}

// Two independent column tiles: preserve one-wave launch and halve RHS bytes.
__aicore__ inline void Inverse16HalfColumns(GM_ADDR x, GM_ADDR y) {
    const uint32_t block = GetBlockIdx();
    const uint32_t batch = block / 2;
    const uint32_t tile = block % 2;
    GlobalTensor<float> in, out, lhs;
    GlobalTensor<half> rhs;
    in.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y));
    lhs.SetGlobalBuffer((__gm__ float *)left16HalfRows.values);
    rhs.SetGlobalBuffer((__gm__ half *)right32FullRows.values);
    // Keep generated H1 and the first-axis intermediate independent.
    const LocalTensor<float> left1(TPosition::A1, 0, 512);
    const LocalTensor<float> x1(TPosition::B1, 2048, 1024);
    const LocalTensor<half> right1(TPosition::B1, 6144, 4352);
    const LocalTensor<half> intermediate(TPosition::A1, 14848, 2048);
    const LocalTensor<half> rotated(TPosition::B1, 18944, 4096);
    const LocalTensor<float> af(TPosition::A2, 0, 512);
    const LocalTensor<float> bf(TPosition::B2, 0, 1024);
    const LocalTensor<half> hTransposed(TPosition::A2, 2048, 4096);
    const LocalTensor<half> ah(TPosition::A2, 10240, 2048);
    const LocalTensor<half> bh(TPosition::B2, 4096, 8192);
    const LocalTensor<half> perm(TPosition::B2, 20480, 256);
    const LocalTensor<float> acc(TPosition::CO1, 0, 2048);
    const LocalTensor<float> weightAcc(TPosition::CO1, 8192, 4096);
    // Weight generation is independent of the input plane. Start it first.
    DataCopy(right1, rhs, 4352);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    DataCopy(left1, lhs[tile * 512], 512);
    DataCopy(x1, in[batch * 1024], Nd2NzParams{1, 16, 64, 0, 64, 16, 1, 0});
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    LoadData(hTransposed, right1, LoadData2DParams{0, 16, 1, 0, 0, false, 0});
    LoadData(perm, right1[4096], LoadData2DParams{0, 1, 1, 0, 0, false, 0});
    SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
    LoadData(bh, right1, LoadData2DParams{0, 16, 1, 0, 0, false, 0});
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    LoadData(af, left1, LoadData2DParams{0, 4, 1, 0, 0, false, 0});
    LoadFloatB<16, 64>(bf, x1);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

    WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
    SetHF32Mode(HF32Mode::DISABLE);
    Multiply<256, 16, 16>(weightAcc, hTransposed, perm, true);
    SetFlag<HardEvent::M_FIX>(EVENT_ID1);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
    SetHF32Mode(HF32Mode::ENABLE);
    Multiply<32, 16, 64>(acc, af, bf, true);
    SetFlag<HardEvent::M_FIX>(EVENT_ID0);

    WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
    Fixpipe<half, float, CFG_NZ>(rotated, weightAcc,
        FixpipeParamsV220{16, 256, 256, 256, false, QuantMode_t::F322F16, 0, 1, 0, 0, 0});
    SetFlag<HardEvent::FIX_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    Fixpipe<half, float, CFG_NZ>(intermediate, acc,
        FixpipeParamsV220{64, 32, 32, 32, false, QuantMode_t::F322F16, 0, 1, 0, 0, 0});
    SetFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
    SetHF32Mode(HF32Mode::DISABLE);

    WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID1);
    LoadData(bh[4096], rotated, LoadData2DParams{0, 16, 1, 0, 0, false, 0});
    WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
    const LoadData2DParams loadA{0, 4, 2, 0, 0, false, 0};
    LoadData(ah, intermediate, loadA);
    LoadData(ah[1024], intermediate[256], loadA);
    Sync<HardEvent::MTE1_M>();
    Multiply<8, 128, 64>(acc, ah, bh, true);
    Sync<HardEvent::M_FIX>();
    const FixpipeParamsV220 toGm{64, 8, 16, 64, false, QuantMode_t::NoQuant, 0, 1, 0, 0, 0};
    Fixpipe<float, float, CFG_ROW_MAJOR>(out[batch * 1024 + tile * 512], acc, toGm);
}

__aicore__ inline void Forward32(GM_ADDR x, GM_ADDR y) {
    constexpr uint16_t rows = 32;
    constexpr uint16_t width = 64;
    constexpr uint32_t planeElems = rows * width;
    constexpr uint32_t packed = 2 * planeElems;
    constexpr uint32_t leftElems = 2 * rows * rows;
    constexpr uint32_t weightsElems = 256 + 3 * width * width;
    constexpr uint32_t xAddr = leftElems * sizeof(float);
    constexpr uint32_t weightsAddr = xAddr + planeElems * sizeof(float);
    constexpr uint32_t highAddr = weightsAddr + weightsElems * sizeof(half);
    constexpr uint32_t lowAddr = highAddr + packed * sizeof(half);
    constexpr uint32_t correction = width * width;
    constexpr uint32_t hiWeight = correction + 256;
    static_assert(lowAddr + packed * sizeof(half) <= 512 * 1024);
    static_assert(planeElems * sizeof(float) + weightsElems * sizeof(half) <= 64 * 1024);
    const uint32_t offset = GetBlockIdx() * planeElems;

    GlobalTensor<float> in, out, lhs;
    GlobalTensor<half> coeff;
    in.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y));
    lhs.SetGlobalBuffer((__gm__ float *)left32Forward.values);
    coeff.SetGlobalBuffer((__gm__ half *)harmonic32Forward.values);
    const LocalTensor<float> left1(TPosition::A1, 0, leftElems);
    const LocalTensor<float> x1(TPosition::B1, xAddr, planeElems);
    const LocalTensor<half> weights(TPosition::B1, weightsAddr, weightsElems);
    const LocalTensor<half> high(TPosition::A1, highAddr, packed);
    const LocalTensor<half> low(TPosition::A1, lowAddr, packed);
    const LocalTensor<float> af(TPosition::A2, 0, leftElems);
    const LocalTensor<float> bf(TPosition::B2, 0, planeElems);
    const LocalTensor<half> a(TPosition::A2, 0, 2 * packed);
    const LocalTensor<half> b(TPosition::B2, planeElems * sizeof(float), weightsElems);
    const LocalTensor<float> acc(TPosition::CO1, 0, packed);

    const Nd2NzParams pack{2, 16, width, 16 * width, width, 16, 1, 16 * width};
    DataCopy(left1, lhs, leftElems);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    DataCopy(x1, in[offset], pack);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    DataCopy(weights, coeff, hiWeight);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    DataCopy(weights[hiWeight], coeff[hiWeight], 2 * width * width);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    LoadData(af, left1, LoadData2DParams{0, leftElems / 128, 1, 0, 0, false, 0});
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    LoadFloatB<rows, width>(bf, x1);
    Sync<HardEvent::MTE1_M>();
    SetHF32Mode(HF32Mode::DISABLE);
    // Full precision first-axis result, in C0,S0,C1,S1 row-fractal order.
    Multiply<64, 32, 64>(acc, af, bf, true);
    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    LoadData(b, weights, LoadData2DParams{0, hiWeight / 256, 1, 0, 0, false, 0});
    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    const FixpipeParamsV220 toL1{width, 64, 64, 64, false, QuantMode_t::F322F16, 0, 1, 0, 0, 0};
    Fixpipe<half, float, CFG_NZ>(high, acc, toL1);
    Sync<HardEvent::FIX_MTE1>();
    const LoadData2DParams load{0, 4, 4, 0, 0, false, 0};
    #pragma unroll
    for (uint32_t m = 0; m < 4; ++m) {
        LoadData(a[m * 1024], high[m * 256], load);
    }
    Sync<HardEvent::MTE1_M>();
    Sync<HardEvent::FIX_M>();
    // L = round_half(P - H + H*(A^-T - I)). The omitted correction of
    // P-H is second order in half rounding and the small harmonic error.
    // First accumulate H*(-I + Dpre) with the large diagonal rounded.
    Multiply<64, 64, 64>(acc, a, b, false);
    LoadData(a[packed], high, LoadData2DParams{0, packed / 256, 1, 0, 0, false, 0});
    SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
    LoadData(b[hiWeight], weights[hiWeight], LoadData2DParams{0, 2 * width * width / 256, 1, 0, 0, false, 0});
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
    // Matrix shapes alias CO1, so serialize the two accumulator views.
    PipeBarrier<PIPE_M>();
    Multiply<256, 16, 16>(acc, a[packed], b[correction], false);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
    Sync<HardEvent::M_FIX>();
    Fixpipe<half, float, CFG_NZ>(low, acc, toL1);
    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
    SetFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
    Multiply<32, 128, 64>(acc, a, b[hiWeight], true);
    WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
    #pragma unroll
    for (uint32_t m = 0; m < 4; ++m) {
        LoadData(a[packed + m * 1024], low[m * 256], load);
    }
    Sync<HardEvent::MTE1_M>();
    Multiply<32, 128, 64>(acc, a[packed], b[hiWeight], false);
    Sync<HardEvent::M_FIX>();
    const FixpipeParamsV220 toGm{width, rows, rows, width, false, QuantMode_t::NoQuant, 0, 1, 0, 0, 0};
    Fixpipe<float, float, CFG_ROW_MAJOR>(out[offset], acc, toGm);
} // Forward32
}

// === END INLINED pure_aic_small.h ===
// === BEGIN INLINED large_plane_256x512.h ===

// === BEGIN INLINED large_plane_twiddles.h ===

// Forward DIF twiddles, in branch order. Each pass stores real then imaginary coefficients.
alignas(4096) static __gm__ constexpr float kLargeTwiddle512[1512] = {
    1.0000000000f, 0.9999247018f, 0.9996988187f, 0.9993223846f, 0.9987954562f, 0.9981181129f, 0.9972904567f, 0.9963126122f,
    0.9951847267f, 0.9939069700f, 0.9924795346f, 0.9909026354f, 0.9891765100f, 0.9873014182f, 0.9852776424f, 0.9831054874f,
    0.9807852804f, 0.9783173707f, 0.9757021300f, 0.9729399522f, 0.9700312532f, 0.9669764710f, 0.9637760658f, 0.9604305194f,
    0.9569403357f, 0.9533060404f, 0.9495281806f, 0.9456073254f, 0.9415440652f, 0.9373390119f, 0.9329927988f, 0.9285060805f,
    0.9238795325f, 0.9191138517f, 0.9142097557f, 0.9091679831f, 0.9039892931f, 0.8986744657f, 0.8932243012f, 0.8876396204f,
    0.8819212643f, 0.8760700942f, 0.8700869911f, 0.8639728561f, 0.8577286100f, 0.8513551931f, 0.8448535652f, 0.8382247056f,
    0.8314696123f, 0.8245893028f, 0.8175848132f, 0.8104571983f, 0.8032075315f, 0.7958369046f, 0.7883464276f, 0.7807372286f,
    0.7730104534f, 0.7651672656f, 0.7572088465f, 0.7491363945f, 0.7409511254f, 0.7326542717f, 0.7242470830f, 0.7157308253f,
    1.0000000000f, 0.9996988187f, 0.9987954562f, 0.9972904567f, 0.9951847267f, 0.9924795346f, 0.9891765100f, 0.9852776424f,
    0.9807852804f, 0.9757021300f, 0.9700312532f, 0.9637760658f, 0.9569403357f, 0.9495281806f, 0.9415440652f, 0.9329927988f,
    0.9238795325f, 0.9142097557f, 0.9039892931f, 0.8932243012f, 0.8819212643f, 0.8700869911f, 0.8577286100f, 0.8448535652f,
    0.8314696123f, 0.8175848132f, 0.8032075315f, 0.7883464276f, 0.7730104534f, 0.7572088465f, 0.7409511254f, 0.7242470830f,
    0.7071067812f, 0.6895405447f, 0.6715589548f, 0.6531728430f, 0.6343932842f, 0.6152315906f, 0.5956993045f, 0.5758081914f,
    0.5555702330f, 0.5349976199f, 0.5141027442f, 0.4928981922f, 0.4713967368f, 0.4496113297f, 0.4275550934f, 0.4052413140f,
    0.3826834324f, 0.3598950365f, 0.3368898534f, 0.3136817404f, 0.2902846773f, 0.2667127575f, 0.2429801799f, 0.2191012402f,
    0.1950903220f, 0.1709618888f, 0.1467304745f, 0.1224106752f, 0.0980171403f, 0.0735645636f, 0.0490676743f, 0.0245412285f,
    1.0000000000f, 0.9993223846f, 0.9972904567f, 0.9939069700f, 0.9891765100f, 0.9831054874f, 0.9757021300f, 0.9669764710f,
    0.9569403357f, 0.9456073254f, 0.9329927988f, 0.9191138517f, 0.9039892931f, 0.8876396204f, 0.8700869911f, 0.8513551931f,
    0.8314696123f, 0.8104571983f, 0.7883464276f, 0.7651672656f, 0.7409511254f, 0.7157308253f, 0.6895405447f, 0.6624157776f,
    0.6343932842f, 0.6055110414f, 0.5758081914f, 0.5453249884f, 0.5141027442f, 0.4821837721f, 0.4496113297f, 0.4164295601f,
    0.3826834324f, 0.3484186802f, 0.3136817404f, 0.2785196894f, 0.2429801799f, 0.2071113762f, 0.1709618888f, 0.1345807085f,
    0.0980171403f, 0.0613207363f, 0.0245412285f, -0.0122715383f, -0.0490676743f, -0.0857973123f, -0.1224106752f, -0.1588581433f,
    -0.1950903220f, -0.2310581083f, -0.2667127575f, -0.3020059493f, -0.3368898534f, -0.3713171940f, -0.4052413140f, -0.4386162385f,
    -0.4713967368f, -0.5035383837f, -0.5349976199f, -0.5657318108f, -0.5956993045f, -0.6248594881f, -0.6531728430f, -0.6806009978f,
    1.0000000000f, 0.9987954562f, 0.9951847267f, 0.9891765100f, 0.9807852804f, 0.9700312532f, 0.9569403357f, 0.9415440652f,
    0.9238795325f, 0.9039892931f, 0.8819212643f, 0.8577286100f, 0.8314696123f, 0.8032075315f, 0.7730104534f, 0.7409511254f,
    0.7071067812f, 0.6715589548f, 0.6343932842f, 0.5956993045f, 0.5555702330f, 0.5141027442f, 0.4713967368f, 0.4275550934f,
    0.3826834324f, 0.3368898534f, 0.2902846773f, 0.2429801799f, 0.1950903220f, 0.1467304745f, 0.0980171403f, 0.0490676743f,
    0.0f, -0.0490676743f, -0.0980171403f, -0.1467304745f, -0.1950903220f, -0.2429801799f, -0.2902846773f, -0.3368898534f,
    -0.3826834324f, -0.4275550934f, -0.4713967368f, -0.5141027442f, -0.5555702330f, -0.5956993045f, -0.6343932842f, -0.6715589548f,
    -0.7071067812f, -0.7409511254f, -0.7730104534f, -0.8032075315f, -0.8314696123f, -0.8577286100f, -0.8819212643f, -0.9039892931f,
    -0.9238795325f, -0.9415440652f, -0.9569403357f, -0.9700312532f, -0.9807852804f, -0.9891765100f, -0.9951847267f, -0.9987954562f,
    1.0000000000f, 0.9981181129f, 0.9924795346f, 0.9831054874f, 0.9700312532f, 0.9533060404f, 0.9329927988f, 0.9091679831f,
    0.8819212643f, 0.8513551931f, 0.8175848132f, 0.7807372286f, 0.7409511254f, 0.6983762494f, 0.6531728430f, 0.6055110414f,
    0.5555702330f, 0.5035383837f, 0.4496113297f, 0.3939920401f, 0.3368898534f, 0.2785196894f, 0.2191012402f, 0.1588581433f,
    0.0980171403f, 0.0368072229f, -0.0245412285f, -0.0857973123f, -0.1467304745f, -0.2071113762f, -0.2667127575f, -0.3253102922f,
    -0.3826834324f, -0.4386162385f, -0.4928981922f, -0.5453249884f, -0.5956993045f, -0.6438315429f, -0.6895405447f, -0.7326542717f,
    -0.7730104534f, -0.8104571983f, -0.8448535652f, -0.8760700942f, -0.9039892931f, -0.9285060805f, -0.9495281806f, -0.9669764710f,
    -0.9807852804f, -0.9909026354f, -0.9972904567f, -0.9999247018f, -0.9987954562f, -0.9939069700f, -0.9852776424f, -0.9729399522f,
    -0.9569403357f, -0.9373390119f, -0.9142097557f, -0.8876396204f, -0.8577286100f, -0.8245893028f, -0.7883464276f, -0.7491363945f,
    1.0000000000f, 0.9972904567f, 0.9891765100f, 0.9757021300f, 0.9569403357f, 0.9329927988f, 0.9039892931f, 0.8700869911f,
    0.8314696123f, 0.7883464276f, 0.7409511254f, 0.6895405447f, 0.6343932842f, 0.5758081914f, 0.5141027442f, 0.4496113297f,
    0.3826834324f, 0.3136817404f, 0.2429801799f, 0.1709618888f, 0.0980171403f, 0.0245412285f, -0.0490676743f, -0.1224106752f,
    -0.1950903220f, -0.2667127575f, -0.3368898534f, -0.4052413140f, -0.4713967368f, -0.5349976199f, -0.5956993045f, -0.6531728430f,
    -0.7071067812f, -0.7572088465f, -0.8032075315f, -0.8448535652f, -0.8819212643f, -0.9142097557f, -0.9415440652f, -0.9637760658f,
    -0.9807852804f, -0.9924795346f, -0.9987954562f, -0.9996988187f, -0.9951847267f, -0.9852776424f, -0.9700312532f, -0.9495281806f,
    -0.9238795325f, -0.8932243012f, -0.8577286100f, -0.8175848132f, -0.7730104534f, -0.7242470830f, -0.6715589548f, -0.6152315906f,
    -0.5555702330f, -0.4928981922f, -0.4275550934f, -0.3598950365f, -0.2902846773f, -0.2191012402f, -0.1467304745f, -0.0735645636f,
    1.0000000000f, 0.9963126122f, 0.9852776424f, 0.9669764710f, 0.9415440652f, 0.9091679831f, 0.8700869911f, 0.8245893028f,
    0.7730104534f, 0.7157308253f, 0.6531728430f, 0.5857978575f, 0.5141027442f, 0.4386162385f, 0.3598950365f, 0.2785196894f,
    0.1950903220f, 0.1102222073f, 0.0245412285f, -0.0613207363f, -0.1467304745f, -0.2310581083f, -0.3136817404f, -0.3939920401f,
    -0.4713967368f, -0.5453249884f, -0.6152315906f, -0.6806009978f, -0.7409511254f, -0.7958369046f, -0.8448535652f, -0.8876396204f,
    -0.9238795325f, -0.9533060404f, -0.9757021300f, -0.9909026354f, -0.9987954562f, -0.9993223846f, -0.9924795346f, -0.9783173707f,
    -0.9569403357f, -0.9285060805f, -0.8932243012f, -0.8513551931f, -0.8032075315f, -0.7491363945f, -0.6895405447f, -0.6248594881f,
    -0.5555702330f, -0.4821837721f, -0.4052413140f, -0.3253102922f, -0.2429801799f, -0.1588581433f, -0.0735645636f, 0.0122715383f,
    0.0980171403f, 0.1830398880f, 0.2667127575f, 0.3484186802f, 0.4275550934f, 0.5035383837f, 0.5758081914f, 0.6438315429f,
    0.0f, -0.0122715383f, -0.0245412285f, -0.0368072229f, -0.0490676743f, -0.0613207363f, -0.0735645636f, -0.0857973123f,
    -0.0980171403f, -0.1102222073f, -0.1224106752f, -0.1345807085f, -0.1467304745f, -0.1588581433f, -0.1709618888f, -0.1830398880f,
    -0.1950903220f, -0.2071113762f, -0.2191012402f, -0.2310581083f, -0.2429801799f, -0.2548656596f, -0.2667127575f, -0.2785196894f,
    -0.2902846773f, -0.3020059493f, -0.3136817404f, -0.3253102922f, -0.3368898534f, -0.3484186802f, -0.3598950365f, -0.3713171940f,
    -0.3826834324f, -0.3939920401f, -0.4052413140f, -0.4164295601f, -0.4275550934f, -0.4386162385f, -0.4496113297f, -0.4605387110f,
    -0.4713967368f, -0.4821837721f, -0.4928981922f, -0.5035383837f, -0.5141027442f, -0.5245896827f, -0.5349976199f, -0.5453249884f,
    -0.5555702330f, -0.5657318108f, -0.5758081914f, -0.5857978575f, -0.5956993045f, -0.6055110414f, -0.6152315906f, -0.6248594881f,
    -0.6343932842f, -0.6438315429f, -0.6531728430f, -0.6624157776f, -0.6715589548f, -0.6806009978f, -0.6895405447f, -0.6983762494f,
    0.0f, -0.0245412285f, -0.0490676743f, -0.0735645636f, -0.0980171403f, -0.1224106752f, -0.1467304745f, -0.1709618888f,
    -0.1950903220f, -0.2191012402f, -0.2429801799f, -0.2667127575f, -0.2902846773f, -0.3136817404f, -0.3368898534f, -0.3598950365f,
    -0.3826834324f, -0.4052413140f, -0.4275550934f, -0.4496113297f, -0.4713967368f, -0.4928981922f, -0.5141027442f, -0.5349976199f,
    -0.5555702330f, -0.5758081914f, -0.5956993045f, -0.6152315906f, -0.6343932842f, -0.6531728430f, -0.6715589548f, -0.6895405447f,
    -0.7071067812f, -0.7242470830f, -0.7409511254f, -0.7572088465f, -0.7730104534f, -0.7883464276f, -0.8032075315f, -0.8175848132f,
    -0.8314696123f, -0.8448535652f, -0.8577286100f, -0.8700869911f, -0.8819212643f, -0.8932243012f, -0.9039892931f, -0.9142097557f,
    -0.9238795325f, -0.9329927988f, -0.9415440652f, -0.9495281806f, -0.9569403357f, -0.9637760658f, -0.9700312532f, -0.9757021300f,
    -0.9807852804f, -0.9852776424f, -0.9891765100f, -0.9924795346f, -0.9951847267f, -0.9972904567f, -0.9987954562f, -0.9996988187f,
    0.0f, -0.0368072229f, -0.0735645636f, -0.1102222073f, -0.1467304745f, -0.1830398880f, -0.2191012402f, -0.2548656596f,
    -0.2902846773f, -0.3253102922f, -0.3598950365f, -0.3939920401f, -0.4275550934f, -0.4605387110f, -0.4928981922f, -0.5245896827f,
    -0.5555702330f, -0.5857978575f, -0.6152315906f, -0.6438315429f, -0.6715589548f, -0.6983762494f, -0.7242470830f, -0.7491363945f,
    -0.7730104534f, -0.7958369046f, -0.8175848132f, -0.8382247056f, -0.8577286100f, -0.8760700942f, -0.8932243012f, -0.9091679831f,
    -0.9238795325f, -0.9373390119f, -0.9495281806f, -0.9604305194f, -0.9700312532f, -0.9783173707f, -0.9852776424f, -0.9909026354f,
    -0.9951847267f, -0.9981181129f, -0.9996988187f, -0.9999247018f, -0.9987954562f, -0.9963126122f, -0.9924795346f, -0.9873014182f,
    -0.9807852804f, -0.9729399522f, -0.9637760658f, -0.9533060404f, -0.9415440652f, -0.9285060805f, -0.9142097557f, -0.8986744657f,
    -0.8819212643f, -0.8639728561f, -0.8448535652f, -0.8245893028f, -0.8032075315f, -0.7807372286f, -0.7572088465f, -0.7326542717f,
    0.0f, -0.0490676743f, -0.0980171403f, -0.1467304745f, -0.1950903220f, -0.2429801799f, -0.2902846773f, -0.3368898534f,
    -0.3826834324f, -0.4275550934f, -0.4713967368f, -0.5141027442f, -0.5555702330f, -0.5956993045f, -0.6343932842f, -0.6715589548f,
    -0.7071067812f, -0.7409511254f, -0.7730104534f, -0.8032075315f, -0.8314696123f, -0.8577286100f, -0.8819212643f, -0.9039892931f,
    -0.9238795325f, -0.9415440652f, -0.9569403357f, -0.9700312532f, -0.9807852804f, -0.9891765100f, -0.9951847267f, -0.9987954562f,
    -1.0000000000f, -0.9987954562f, -0.9951847267f, -0.9891765100f, -0.9807852804f, -0.9700312532f, -0.9569403357f, -0.9415440652f,
    -0.9238795325f, -0.9039892931f, -0.8819212643f, -0.8577286100f, -0.8314696123f, -0.8032075315f, -0.7730104534f, -0.7409511254f,
    -0.7071067812f, -0.6715589548f, -0.6343932842f, -0.5956993045f, -0.5555702330f, -0.5141027442f, -0.4713967368f, -0.4275550934f,
    -0.3826834324f, -0.3368898534f, -0.2902846773f, -0.2429801799f, -0.1950903220f, -0.1467304745f, -0.0980171403f, -0.0490676743f,
    0.0f, -0.0613207363f, -0.1224106752f, -0.1830398880f, -0.2429801799f, -0.3020059493f, -0.3598950365f, -0.4164295601f,
    -0.4713967368f, -0.5245896827f, -0.5758081914f, -0.6248594881f, -0.6715589548f, -0.7157308253f, -0.7572088465f, -0.7958369046f,
    -0.8314696123f, -0.8639728561f, -0.8932243012f, -0.9191138517f, -0.9415440652f, -0.9604305194f, -0.9757021300f, -0.9873014182f,
    -0.9951847267f, -0.9993223846f, -0.9996988187f, -0.9963126122f, -0.9891765100f, -0.9783173707f, -0.9637760658f, -0.9456073254f,
    -0.9238795325f, -0.8986744657f, -0.8700869911f, -0.8382247056f, -0.8032075315f, -0.7651672656f, -0.7242470830f, -0.6806009978f,
    -0.6343932842f, -0.5857978575f, -0.5349976199f, -0.4821837721f, -0.4275550934f, -0.3713171940f, -0.3136817404f, -0.2548656596f,
    -0.1950903220f, -0.1345807085f, -0.0735645636f, -0.0122715383f, 0.0490676743f, 0.1102222073f, 0.1709618888f, 0.2310581083f,
    0.2902846773f, 0.3484186802f, 0.4052413140f, 0.4605387110f, 0.5141027442f, 0.5657318108f, 0.6152315906f, 0.6624157776f,
    0.0f, -0.0735645636f, -0.1467304745f, -0.2191012402f, -0.2902846773f, -0.3598950365f, -0.4275550934f, -0.4928981922f,
    -0.5555702330f, -0.6152315906f, -0.6715589548f, -0.7242470830f, -0.7730104534f, -0.8175848132f, -0.8577286100f, -0.8932243012f,
    -0.9238795325f, -0.9495281806f, -0.9700312532f, -0.9852776424f, -0.9951847267f, -0.9996988187f, -0.9987954562f, -0.9924795346f,
    -0.9807852804f, -0.9637760658f, -0.9415440652f, -0.9142097557f, -0.8819212643f, -0.8448535652f, -0.8032075315f, -0.7572088465f,
    -0.7071067812f, -0.6531728430f, -0.5956993045f, -0.5349976199f, -0.4713967368f, -0.4052413140f, -0.3368898534f, -0.2667127575f,
    -0.1950903220f, -0.1224106752f, -0.0490676743f, 0.0245412285f, 0.0980171403f, 0.1709618888f, 0.2429801799f, 0.3136817404f,
    0.3826834324f, 0.4496113297f, 0.5141027442f, 0.5758081914f, 0.6343932842f, 0.6895405447f, 0.7409511254f, 0.7883464276f,
    0.8314696123f, 0.8700869911f, 0.9039892931f, 0.9329927988f, 0.9569403357f, 0.9757021300f, 0.9891765100f, 0.9972904567f,
    0.0f, -0.0857973123f, -0.1709618888f, -0.2548656596f, -0.3368898534f, -0.4164295601f, -0.4928981922f, -0.5657318108f,
    -0.6343932842f, -0.6983762494f, -0.7572088465f, -0.8104571983f, -0.8577286100f, -0.8986744657f, -0.9329927988f, -0.9604305194f,
    -0.9807852804f, -0.9939069700f, -0.9996988187f, -0.9981181129f, -0.9891765100f, -0.9729399522f, -0.9495281806f, -0.9191138517f,
    -0.8819212643f, -0.8382247056f, -0.7883464276f, -0.7326542717f, -0.6715589548f, -0.6055110414f, -0.5349976199f, -0.4605387110f,
    -0.3826834324f, -0.3020059493f, -0.2191012402f, -0.1345807085f, -0.0490676743f, 0.0368072229f, 0.1224106752f, 0.2071113762f,
    0.2902846773f, 0.3713171940f, 0.4496113297f, 0.5245896827f, 0.5956993045f, 0.6624157776f, 0.7242470830f, 0.7807372286f,
    0.8314696123f, 0.8760700942f, 0.9142097557f, 0.9456073254f, 0.9700312532f, 0.9873014182f, 0.9972904567f, 0.9999247018f,
    0.9951847267f, 0.9831054874f, 0.9637760658f, 0.9373390119f, 0.9039892931f, 0.8639728561f, 0.8175848132f, 0.7651672656f,
    -0.0f, 0.0122715383f, 0.0245412285f, 0.0368072229f, 0.0490676743f, 0.0613207363f, 0.0735645636f, 0.0857973123f,
    0.0980171403f, 0.1102222073f, 0.1224106752f, 0.1345807085f, 0.1467304745f, 0.1588581433f, 0.1709618888f, 0.1830398880f,
    0.1950903220f, 0.2071113762f, 0.2191012402f, 0.2310581083f, 0.2429801799f, 0.2548656596f, 0.2667127575f, 0.2785196894f,
    0.2902846773f, 0.3020059493f, 0.3136817404f, 0.3253102922f, 0.3368898534f, 0.3484186802f, 0.3598950365f, 0.3713171940f,
    0.3826834324f, 0.3939920401f, 0.4052413140f, 0.4164295601f, 0.4275550934f, 0.4386162385f, 0.4496113297f, 0.4605387110f,
    0.4713967368f, 0.4821837721f, 0.4928981922f, 0.5035383837f, 0.5141027442f, 0.5245896827f, 0.5349976199f, 0.5453249884f,
    0.5555702330f, 0.5657318108f, 0.5758081914f, 0.5857978575f, 0.5956993045f, 0.6055110414f, 0.6152315906f, 0.6248594881f,
    0.6343932842f, 0.6438315429f, 0.6531728430f, 0.6624157776f, 0.6715589548f, 0.6806009978f, 0.6895405447f, 0.6983762494f,
    -0.0f, 0.0245412285f, 0.0490676743f, 0.0735645636f, 0.0980171403f, 0.1224106752f, 0.1467304745f, 0.1709618888f,
    0.1950903220f, 0.2191012402f, 0.2429801799f, 0.2667127575f, 0.2902846773f, 0.3136817404f, 0.3368898534f, 0.3598950365f,
    0.3826834324f, 0.4052413140f, 0.4275550934f, 0.4496113297f, 0.4713967368f, 0.4928981922f, 0.5141027442f, 0.5349976199f,
    0.5555702330f, 0.5758081914f, 0.5956993045f, 0.6152315906f, 0.6343932842f, 0.6531728430f, 0.6715589548f, 0.6895405447f,
    0.7071067812f, 0.7242470830f, 0.7409511254f, 0.7572088465f, 0.7730104534f, 0.7883464276f, 0.8032075315f, 0.8175848132f,
    0.8314696123f, 0.8448535652f, 0.8577286100f, 0.8700869911f, 0.8819212643f, 0.8932243012f, 0.9039892931f, 0.9142097557f,
    0.9238795325f, 0.9329927988f, 0.9415440652f, 0.9495281806f, 0.9569403357f, 0.9637760658f, 0.9700312532f, 0.9757021300f,
    0.9807852804f, 0.9852776424f, 0.9891765100f, 0.9924795346f, 0.9951847267f, 0.9972904567f, 0.9987954562f, 0.9996988187f,
    -0.0f, 0.0368072229f, 0.0735645636f, 0.1102222073f, 0.1467304745f, 0.1830398880f, 0.2191012402f, 0.2548656596f,
    0.2902846773f, 0.3253102922f, 0.3598950365f, 0.3939920401f, 0.4275550934f, 0.4605387110f, 0.4928981922f, 0.5245896827f,
    0.5555702330f, 0.5857978575f, 0.6152315906f, 0.6438315429f, 0.6715589548f, 0.6983762494f, 0.7242470830f, 0.7491363945f,
    0.7730104534f, 0.7958369046f, 0.8175848132f, 0.8382247056f, 0.8577286100f, 0.8760700942f, 0.8932243012f, 0.9091679831f,
    0.9238795325f, 0.9373390119f, 0.9495281806f, 0.9604305194f, 0.9700312532f, 0.9783173707f, 0.9852776424f, 0.9909026354f,
    0.9951847267f, 0.9981181129f, 0.9996988187f, 0.9999247018f, 0.9987954562f, 0.9963126122f, 0.9924795346f, 0.9873014182f,
    0.9807852804f, 0.9729399522f, 0.9637760658f, 0.9533060404f, 0.9415440652f, 0.9285060805f, 0.9142097557f, 0.8986744657f,
    0.8819212643f, 0.8639728561f, 0.8448535652f, 0.8245893028f, 0.8032075315f, 0.7807372286f, 0.7572088465f, 0.7326542717f,
    -0.0f, 0.0490676743f, 0.0980171403f, 0.1467304745f, 0.1950903220f, 0.2429801799f, 0.2902846773f, 0.3368898534f,
    0.3826834324f, 0.4275550934f, 0.4713967368f, 0.5141027442f, 0.5555702330f, 0.5956993045f, 0.6343932842f, 0.6715589548f,
    0.7071067812f, 0.7409511254f, 0.7730104534f, 0.8032075315f, 0.8314696123f, 0.8577286100f, 0.8819212643f, 0.9039892931f,
    0.9238795325f, 0.9415440652f, 0.9569403357f, 0.9700312532f, 0.9807852804f, 0.9891765100f, 0.9951847267f, 0.9987954562f,
    1.0000000000f, 0.9987954562f, 0.9951847267f, 0.9891765100f, 0.9807852804f, 0.9700312532f, 0.9569403357f, 0.9415440652f,
    0.9238795325f, 0.9039892931f, 0.8819212643f, 0.8577286100f, 0.8314696123f, 0.8032075315f, 0.7730104534f, 0.7409511254f,
    0.7071067812f, 0.6715589548f, 0.6343932842f, 0.5956993045f, 0.5555702330f, 0.5141027442f, 0.4713967368f, 0.4275550934f,
    0.3826834324f, 0.3368898534f, 0.2902846773f, 0.2429801799f, 0.1950903220f, 0.1467304745f, 0.0980171403f, 0.0490676743f,
    -0.0f, 0.0613207363f, 0.1224106752f, 0.1830398880f, 0.2429801799f, 0.3020059493f, 0.3598950365f, 0.4164295601f,
    0.4713967368f, 0.5245896827f, 0.5758081914f, 0.6248594881f, 0.6715589548f, 0.7157308253f, 0.7572088465f, 0.7958369046f,
    0.8314696123f, 0.8639728561f, 0.8932243012f, 0.9191138517f, 0.9415440652f, 0.9604305194f, 0.9757021300f, 0.9873014182f,
    0.9951847267f, 0.9993223846f, 0.9996988187f, 0.9963126122f, 0.9891765100f, 0.9783173707f, 0.9637760658f, 0.9456073254f,
    0.9238795325f, 0.8986744657f, 0.8700869911f, 0.8382247056f, 0.8032075315f, 0.7651672656f, 0.7242470830f, 0.6806009978f,
    0.6343932842f, 0.5857978575f, 0.5349976199f, 0.4821837721f, 0.4275550934f, 0.3713171940f, 0.3136817404f, 0.2548656596f,
    0.1950903220f, 0.1345807085f, 0.0735645636f, 0.0122715383f, -0.0490676743f, -0.1102222073f, -0.1709618888f, -0.2310581083f,
    -0.2902846773f, -0.3484186802f, -0.4052413140f, -0.4605387110f, -0.5141027442f, -0.5657318108f, -0.6152315906f, -0.6624157776f,
    -0.0f, 0.0735645636f, 0.1467304745f, 0.2191012402f, 0.2902846773f, 0.3598950365f, 0.4275550934f, 0.4928981922f,
    0.5555702330f, 0.6152315906f, 0.6715589548f, 0.7242470830f, 0.7730104534f, 0.8175848132f, 0.8577286100f, 0.8932243012f,
    0.9238795325f, 0.9495281806f, 0.9700312532f, 0.9852776424f, 0.9951847267f, 0.9996988187f, 0.9987954562f, 0.9924795346f,
    0.9807852804f, 0.9637760658f, 0.9415440652f, 0.9142097557f, 0.8819212643f, 0.8448535652f, 0.8032075315f, 0.7572088465f,
    0.7071067812f, 0.6531728430f, 0.5956993045f, 0.5349976199f, 0.4713967368f, 0.4052413140f, 0.3368898534f, 0.2667127575f,
    0.1950903220f, 0.1224106752f, 0.0490676743f, -0.0245412285f, -0.0980171403f, -0.1709618888f, -0.2429801799f, -0.3136817404f,
    -0.3826834324f, -0.4496113297f, -0.5141027442f, -0.5758081914f, -0.6343932842f, -0.6895405447f, -0.7409511254f, -0.7883464276f,
    -0.8314696123f, -0.8700869911f, -0.9039892931f, -0.9329927988f, -0.9569403357f, -0.9757021300f, -0.9891765100f, -0.9972904567f,
    -0.0f, 0.0857973123f, 0.1709618888f, 0.2548656596f, 0.3368898534f, 0.4164295601f, 0.4928981922f, 0.5657318108f,
    0.6343932842f, 0.6983762494f, 0.7572088465f, 0.8104571983f, 0.8577286100f, 0.8986744657f, 0.9329927988f, 0.9604305194f,
    0.9807852804f, 0.9939069700f, 0.9996988187f, 0.9981181129f, 0.9891765100f, 0.9729399522f, 0.9495281806f, 0.9191138517f,
    0.8819212643f, 0.8382247056f, 0.7883464276f, 0.7326542717f, 0.6715589548f, 0.6055110414f, 0.5349976199f, 0.4605387110f,
    0.3826834324f, 0.3020059493f, 0.2191012402f, 0.1345807085f, 0.0490676743f, -0.0368072229f, -0.1224106752f, -0.2071113762f,
    -0.2902846773f, -0.3713171940f, -0.4496113297f, -0.5245896827f, -0.5956993045f, -0.6624157776f, -0.7242470830f, -0.7807372286f,
    -0.8314696123f, -0.8760700942f, -0.9142097557f, -0.9456073254f, -0.9700312532f, -0.9873014182f, -0.9972904567f, -0.9999247018f,
    -0.9951847267f, -0.9831054874f, -0.9637760658f, -0.9373390119f, -0.9039892931f, -0.8639728561f, -0.8175848132f, -0.7651672656f,
    1.0000000000f, 0.9951847267f, 0.9807852804f, 0.9569403357f, 0.9238795325f, 0.8819212643f, 0.8314696123f, 0.7730104534f,
    1.0000000000f, 0.9807852804f, 0.9238795325f, 0.8314696123f, 0.7071067812f, 0.5555702330f, 0.3826834324f, 0.1950903220f,
    1.0000000000f, 0.9569403357f, 0.8314696123f, 0.6343932842f, 0.3826834324f, 0.0980171403f, -0.1950903220f, -0.4713967368f,
    1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f, 0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f,
    1.0000000000f, 0.8819212643f, 0.5555702330f, 0.0980171403f, -0.3826834324f, -0.7730104534f, -0.9807852804f, -0.9569403357f,
    1.0000000000f, 0.8314696123f, 0.3826834324f, -0.1950903220f, -0.7071067812f, -0.9807852804f, -0.9238795325f, -0.5555702330f,
    1.0000000000f, 0.7730104534f, 0.1950903220f, -0.4713967368f, -0.9238795325f, -0.9569403357f, -0.5555702330f, 0.0980171403f,
    0.0f, -0.0980171403f, -0.1950903220f, -0.2902846773f, -0.3826834324f, -0.4713967368f, -0.5555702330f, -0.6343932842f,
    0.0f, -0.1950903220f, -0.3826834324f, -0.5555702330f, -0.7071067812f, -0.8314696123f, -0.9238795325f, -0.9807852804f,
    0.0f, -0.2902846773f, -0.5555702330f, -0.7730104534f, -0.9238795325f, -0.9951847267f, -0.9807852804f, -0.8819212643f,
    0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f, -1.0000000000f, -0.9238795325f, -0.7071067812f, -0.3826834324f,
    0.0f, -0.4713967368f, -0.8314696123f, -0.9951847267f, -0.9238795325f, -0.6343932842f, -0.1950903220f, 0.2902846773f,
    0.0f, -0.5555702330f, -0.9238795325f, -0.9807852804f, -0.7071067812f, -0.1950903220f, 0.3826834324f, 0.8314696123f,
    0.0f, -0.6343932842f, -0.9807852804f, -0.8819212643f, -0.3826834324f, 0.2902846773f, 0.8314696123f, 0.9951847267f,
    -0.0f, 0.0980171403f, 0.1950903220f, 0.2902846773f, 0.3826834324f, 0.4713967368f, 0.5555702330f, 0.6343932842f,
    -0.0f, 0.1950903220f, 0.3826834324f, 0.5555702330f, 0.7071067812f, 0.8314696123f, 0.9238795325f, 0.9807852804f,
    -0.0f, 0.2902846773f, 0.5555702330f, 0.7730104534f, 0.9238795325f, 0.9951847267f, 0.9807852804f, 0.8819212643f,
    -0.0f, 0.3826834324f, 0.7071067812f, 0.9238795325f, 1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f,
    -0.0f, 0.4713967368f, 0.8314696123f, 0.9951847267f, 0.9238795325f, 0.6343932842f, 0.1950903220f, -0.2902846773f,
    -0.0f, 0.5555702330f, 0.9238795325f, 0.9807852804f, 0.7071067812f, 0.1950903220f, -0.3826834324f, -0.8314696123f,
    -0.0f, 0.6343932842f, 0.9807852804f, 0.8819212643f, 0.3826834324f, -0.2902846773f, -0.8314696123f, -0.9951847267f,
};

alignas(4096) static __gm__ constexpr float kLargeTwiddle256[840] = {
    1.0000000000f, 0.9996988187f, 0.9987954562f, 0.9972904567f, 0.9951847267f, 0.9924795346f, 0.9891765100f, 0.9852776424f,
    0.9807852804f, 0.9757021300f, 0.9700312532f, 0.9637760658f, 0.9569403357f, 0.9495281806f, 0.9415440652f, 0.9329927988f,
    0.9238795325f, 0.9142097557f, 0.9039892931f, 0.8932243012f, 0.8819212643f, 0.8700869911f, 0.8577286100f, 0.8448535652f,
    0.8314696123f, 0.8175848132f, 0.8032075315f, 0.7883464276f, 0.7730104534f, 0.7572088465f, 0.7409511254f, 0.7242470830f,
    1.0000000000f, 0.9987954562f, 0.9951847267f, 0.9891765100f, 0.9807852804f, 0.9700312532f, 0.9569403357f, 0.9415440652f,
    0.9238795325f, 0.9039892931f, 0.8819212643f, 0.8577286100f, 0.8314696123f, 0.8032075315f, 0.7730104534f, 0.7409511254f,
    0.7071067812f, 0.6715589548f, 0.6343932842f, 0.5956993045f, 0.5555702330f, 0.5141027442f, 0.4713967368f, 0.4275550934f,
    0.3826834324f, 0.3368898534f, 0.2902846773f, 0.2429801799f, 0.1950903220f, 0.1467304745f, 0.0980171403f, 0.0490676743f,
    1.0000000000f, 0.9972904567f, 0.9891765100f, 0.9757021300f, 0.9569403357f, 0.9329927988f, 0.9039892931f, 0.8700869911f,
    0.8314696123f, 0.7883464276f, 0.7409511254f, 0.6895405447f, 0.6343932842f, 0.5758081914f, 0.5141027442f, 0.4496113297f,
    0.3826834324f, 0.3136817404f, 0.2429801799f, 0.1709618888f, 0.0980171403f, 0.0245412285f, -0.0490676743f, -0.1224106752f,
    -0.1950903220f, -0.2667127575f, -0.3368898534f, -0.4052413140f, -0.4713967368f, -0.5349976199f, -0.5956993045f, -0.6531728430f,
    1.0000000000f, 0.9951847267f, 0.9807852804f, 0.9569403357f, 0.9238795325f, 0.8819212643f, 0.8314696123f, 0.7730104534f,
    0.7071067812f, 0.6343932842f, 0.5555702330f, 0.4713967368f, 0.3826834324f, 0.2902846773f, 0.1950903220f, 0.0980171403f,
    0.0f, -0.0980171403f, -0.1950903220f, -0.2902846773f, -0.3826834324f, -0.4713967368f, -0.5555702330f, -0.6343932842f,
    -0.7071067812f, -0.7730104534f, -0.8314696123f, -0.8819212643f, -0.9238795325f, -0.9569403357f, -0.9807852804f, -0.9951847267f,
    1.0000000000f, 0.9924795346f, 0.9700312532f, 0.9329927988f, 0.8819212643f, 0.8175848132f, 0.7409511254f, 0.6531728430f,
    0.5555702330f, 0.4496113297f, 0.3368898534f, 0.2191012402f, 0.0980171403f, -0.0245412285f, -0.1467304745f, -0.2667127575f,
    -0.3826834324f, -0.4928981922f, -0.5956993045f, -0.6895405447f, -0.7730104534f, -0.8448535652f, -0.9039892931f, -0.9495281806f,
    -0.9807852804f, -0.9972904567f, -0.9987954562f, -0.9852776424f, -0.9569403357f, -0.9142097557f, -0.8577286100f, -0.7883464276f,
    1.0000000000f, 0.9891765100f, 0.9569403357f, 0.9039892931f, 0.8314696123f, 0.7409511254f, 0.6343932842f, 0.5141027442f,
    0.3826834324f, 0.2429801799f, 0.0980171403f, -0.0490676743f, -0.1950903220f, -0.3368898534f, -0.4713967368f, -0.5956993045f,
    -0.7071067812f, -0.8032075315f, -0.8819212643f, -0.9415440652f, -0.9807852804f, -0.9987954562f, -0.9951847267f, -0.9700312532f,
    -0.9238795325f, -0.8577286100f, -0.7730104534f, -0.6715589548f, -0.5555702330f, -0.4275550934f, -0.2902846773f, -0.1467304745f,
    1.0000000000f, 0.9852776424f, 0.9415440652f, 0.8700869911f, 0.7730104534f, 0.6531728430f, 0.5141027442f, 0.3598950365f,
    0.1950903220f, 0.0245412285f, -0.1467304745f, -0.3136817404f, -0.4713967368f, -0.6152315906f, -0.7409511254f, -0.8448535652f,
    -0.9238795325f, -0.9757021300f, -0.9987954562f, -0.9924795346f, -0.9569403357f, -0.8932243012f, -0.8032075315f, -0.6895405447f,
    -0.5555702330f, -0.4052413140f, -0.2429801799f, -0.0735645636f, 0.0980171403f, 0.2667127575f, 0.4275550934f, 0.5758081914f,
    0.0f, -0.0245412285f, -0.0490676743f, -0.0735645636f, -0.0980171403f, -0.1224106752f, -0.1467304745f, -0.1709618888f,
    -0.1950903220f, -0.2191012402f, -0.2429801799f, -0.2667127575f, -0.2902846773f, -0.3136817404f, -0.3368898534f, -0.3598950365f,
    -0.3826834324f, -0.4052413140f, -0.4275550934f, -0.4496113297f, -0.4713967368f, -0.4928981922f, -0.5141027442f, -0.5349976199f,
    -0.5555702330f, -0.5758081914f, -0.5956993045f, -0.6152315906f, -0.6343932842f, -0.6531728430f, -0.6715589548f, -0.6895405447f,
    0.0f, -0.0490676743f, -0.0980171403f, -0.1467304745f, -0.1950903220f, -0.2429801799f, -0.2902846773f, -0.3368898534f,
    -0.3826834324f, -0.4275550934f, -0.4713967368f, -0.5141027442f, -0.5555702330f, -0.5956993045f, -0.6343932842f, -0.6715589548f,
    -0.7071067812f, -0.7409511254f, -0.7730104534f, -0.8032075315f, -0.8314696123f, -0.8577286100f, -0.8819212643f, -0.9039892931f,
    -0.9238795325f, -0.9415440652f, -0.9569403357f, -0.9700312532f, -0.9807852804f, -0.9891765100f, -0.9951847267f, -0.9987954562f,
    0.0f, -0.0735645636f, -0.1467304745f, -0.2191012402f, -0.2902846773f, -0.3598950365f, -0.4275550934f, -0.4928981922f,
    -0.5555702330f, -0.6152315906f, -0.6715589548f, -0.7242470830f, -0.7730104534f, -0.8175848132f, -0.8577286100f, -0.8932243012f,
    -0.9238795325f, -0.9495281806f, -0.9700312532f, -0.9852776424f, -0.9951847267f, -0.9996988187f, -0.9987954562f, -0.9924795346f,
    -0.9807852804f, -0.9637760658f, -0.9415440652f, -0.9142097557f, -0.8819212643f, -0.8448535652f, -0.8032075315f, -0.7572088465f,
    0.0f, -0.0980171403f, -0.1950903220f, -0.2902846773f, -0.3826834324f, -0.4713967368f, -0.5555702330f, -0.6343932842f,
    -0.7071067812f, -0.7730104534f, -0.8314696123f, -0.8819212643f, -0.9238795325f, -0.9569403357f, -0.9807852804f, -0.9951847267f,
    -1.0000000000f, -0.9951847267f, -0.9807852804f, -0.9569403357f, -0.9238795325f, -0.8819212643f, -0.8314696123f, -0.7730104534f,
    -0.7071067812f, -0.6343932842f, -0.5555702330f, -0.4713967368f, -0.3826834324f, -0.2902846773f, -0.1950903220f, -0.0980171403f,
    0.0f, -0.1224106752f, -0.2429801799f, -0.3598950365f, -0.4713967368f, -0.5758081914f, -0.6715589548f, -0.7572088465f,
    -0.8314696123f, -0.8932243012f, -0.9415440652f, -0.9757021300f, -0.9951847267f, -0.9996988187f, -0.9891765100f, -0.9637760658f,
    -0.9238795325f, -0.8700869911f, -0.8032075315f, -0.7242470830f, -0.6343932842f, -0.5349976199f, -0.4275550934f, -0.3136817404f,
    -0.1950903220f, -0.0735645636f, 0.0490676743f, 0.1709618888f, 0.2902846773f, 0.4052413140f, 0.5141027442f, 0.6152315906f,
    0.0f, -0.1467304745f, -0.2902846773f, -0.4275550934f, -0.5555702330f, -0.6715589548f, -0.7730104534f, -0.8577286100f,
    -0.9238795325f, -0.9700312532f, -0.9951847267f, -0.9987954562f, -0.9807852804f, -0.9415440652f, -0.8819212643f, -0.8032075315f,
    -0.7071067812f, -0.5956993045f, -0.4713967368f, -0.3368898534f, -0.1950903220f, -0.0490676743f, 0.0980171403f, 0.2429801799f,
    0.3826834324f, 0.5141027442f, 0.6343932842f, 0.7409511254f, 0.8314696123f, 0.9039892931f, 0.9569403357f, 0.9891765100f,
    0.0f, -0.1709618888f, -0.3368898534f, -0.4928981922f, -0.6343932842f, -0.7572088465f, -0.8577286100f, -0.9329927988f,
    -0.9807852804f, -0.9996988187f, -0.9891765100f, -0.9495281806f, -0.8819212643f, -0.7883464276f, -0.6715589548f, -0.5349976199f,
    -0.3826834324f, -0.2191012402f, -0.0490676743f, 0.1224106752f, 0.2902846773f, 0.4496113297f, 0.5956993045f, 0.7242470830f,
    0.8314696123f, 0.9142097557f, 0.9700312532f, 0.9972904567f, 0.9951847267f, 0.9637760658f, 0.9039892931f, 0.8175848132f,
    -0.0f, 0.0245412285f, 0.0490676743f, 0.0735645636f, 0.0980171403f, 0.1224106752f, 0.1467304745f, 0.1709618888f,
    0.1950903220f, 0.2191012402f, 0.2429801799f, 0.2667127575f, 0.2902846773f, 0.3136817404f, 0.3368898534f, 0.3598950365f,
    0.3826834324f, 0.4052413140f, 0.4275550934f, 0.4496113297f, 0.4713967368f, 0.4928981922f, 0.5141027442f, 0.5349976199f,
    0.5555702330f, 0.5758081914f, 0.5956993045f, 0.6152315906f, 0.6343932842f, 0.6531728430f, 0.6715589548f, 0.6895405447f,
    -0.0f, 0.0490676743f, 0.0980171403f, 0.1467304745f, 0.1950903220f, 0.2429801799f, 0.2902846773f, 0.3368898534f,
    0.3826834324f, 0.4275550934f, 0.4713967368f, 0.5141027442f, 0.5555702330f, 0.5956993045f, 0.6343932842f, 0.6715589548f,
    0.7071067812f, 0.7409511254f, 0.7730104534f, 0.8032075315f, 0.8314696123f, 0.8577286100f, 0.8819212643f, 0.9039892931f,
    0.9238795325f, 0.9415440652f, 0.9569403357f, 0.9700312532f, 0.9807852804f, 0.9891765100f, 0.9951847267f, 0.9987954562f,
    -0.0f, 0.0735645636f, 0.1467304745f, 0.2191012402f, 0.2902846773f, 0.3598950365f, 0.4275550934f, 0.4928981922f,
    0.5555702330f, 0.6152315906f, 0.6715589548f, 0.7242470830f, 0.7730104534f, 0.8175848132f, 0.8577286100f, 0.8932243012f,
    0.9238795325f, 0.9495281806f, 0.9700312532f, 0.9852776424f, 0.9951847267f, 0.9996988187f, 0.9987954562f, 0.9924795346f,
    0.9807852804f, 0.9637760658f, 0.9415440652f, 0.9142097557f, 0.8819212643f, 0.8448535652f, 0.8032075315f, 0.7572088465f,
    -0.0f, 0.0980171403f, 0.1950903220f, 0.2902846773f, 0.3826834324f, 0.4713967368f, 0.5555702330f, 0.6343932842f,
    0.7071067812f, 0.7730104534f, 0.8314696123f, 0.8819212643f, 0.9238795325f, 0.9569403357f, 0.9807852804f, 0.9951847267f,
    1.0000000000f, 0.9951847267f, 0.9807852804f, 0.9569403357f, 0.9238795325f, 0.8819212643f, 0.8314696123f, 0.7730104534f,
    0.7071067812f, 0.6343932842f, 0.5555702330f, 0.4713967368f, 0.3826834324f, 0.2902846773f, 0.1950903220f, 0.0980171403f,
    -0.0f, 0.1224106752f, 0.2429801799f, 0.3598950365f, 0.4713967368f, 0.5758081914f, 0.6715589548f, 0.7572088465f,
    0.8314696123f, 0.8932243012f, 0.9415440652f, 0.9757021300f, 0.9951847267f, 0.9996988187f, 0.9891765100f, 0.9637760658f,
    0.9238795325f, 0.8700869911f, 0.8032075315f, 0.7242470830f, 0.6343932842f, 0.5349976199f, 0.4275550934f, 0.3136817404f,
    0.1950903220f, 0.0735645636f, -0.0490676743f, -0.1709618888f, -0.2902846773f, -0.4052413140f, -0.5141027442f, -0.6152315906f,
    -0.0f, 0.1467304745f, 0.2902846773f, 0.4275550934f, 0.5555702330f, 0.6715589548f, 0.7730104534f, 0.8577286100f,
    0.9238795325f, 0.9700312532f, 0.9951847267f, 0.9987954562f, 0.9807852804f, 0.9415440652f, 0.8819212643f, 0.8032075315f,
    0.7071067812f, 0.5956993045f, 0.4713967368f, 0.3368898534f, 0.1950903220f, 0.0490676743f, -0.0980171403f, -0.2429801799f,
    -0.3826834324f, -0.5141027442f, -0.6343932842f, -0.7409511254f, -0.8314696123f, -0.9039892931f, -0.9569403357f, -0.9891765100f,
    -0.0f, 0.1709618888f, 0.3368898534f, 0.4928981922f, 0.6343932842f, 0.7572088465f, 0.8577286100f, 0.9329927988f,
    0.9807852804f, 0.9996988187f, 0.9891765100f, 0.9495281806f, 0.8819212643f, 0.7883464276f, 0.6715589548f, 0.5349976199f,
    0.3826834324f, 0.2191012402f, 0.0490676743f, -0.1224106752f, -0.2902846773f, -0.4496113297f, -0.5956993045f, -0.7242470830f,
    -0.8314696123f, -0.9142097557f, -0.9700312532f, -0.9972904567f, -0.9951847267f, -0.9637760658f, -0.9039892931f, -0.8175848132f,
    1.0000000000f, 1.0000000000f, 0.9807852804f, 0.9807852804f, 0.9238795325f, 0.9238795325f, 0.8314696123f, 0.8314696123f,
    1.0000000000f, 1.0000000000f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, 0.3826834324f, 0.3826834324f,
    1.0000000000f, 1.0000000000f, 0.8314696123f, 0.8314696123f, 0.3826834324f, 0.3826834324f, -0.1950903220f, -0.1950903220f,
    1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f, 0.0f, 0.0f, -0.7071067812f, -0.7071067812f,
    1.0000000000f, 1.0000000000f, 0.5555702330f, 0.5555702330f, -0.3826834324f, -0.3826834324f, -0.9807852804f, -0.9807852804f,
    1.0000000000f, 1.0000000000f, 0.3826834324f, 0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    1.0000000000f, 1.0000000000f, 0.1950903220f, 0.1950903220f, -0.9238795325f, -0.9238795325f, -0.5555702330f, -0.5555702330f,
    0.0f, 0.0f, -0.1950903220f, -0.1950903220f, -0.3826834324f, -0.3826834324f, -0.5555702330f, -0.5555702330f,
    0.0f, 0.0f, -0.3826834324f, -0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    0.0f, 0.0f, -0.5555702330f, -0.5555702330f, -0.9238795325f, -0.9238795325f, -0.9807852804f, -0.9807852804f,
    0.0f, 0.0f, -0.7071067812f, -0.7071067812f, -1.0000000000f, -1.0000000000f, -0.7071067812f, -0.7071067812f,
    0.0f, 0.0f, -0.8314696123f, -0.8314696123f, -0.9238795325f, -0.9238795325f, -0.1950903220f, -0.1950903220f,
    0.0f, 0.0f, -0.9238795325f, -0.9238795325f, -0.7071067812f, -0.7071067812f, 0.3826834324f, 0.3826834324f,
    0.0f, 0.0f, -0.9807852804f, -0.9807852804f, -0.3826834324f, -0.3826834324f, 0.8314696123f, 0.8314696123f,
    -0.0f, -0.0f, 0.1950903220f, 0.1950903220f, 0.3826834324f, 0.3826834324f, 0.5555702330f, 0.5555702330f,
    -0.0f, -0.0f, 0.3826834324f, 0.3826834324f, 0.7071067812f, 0.7071067812f, 0.9238795325f, 0.9238795325f,
    -0.0f, -0.0f, 0.5555702330f, 0.5555702330f, 0.9238795325f, 0.9238795325f, 0.9807852804f, 0.9807852804f,
    -0.0f, -0.0f, 0.7071067812f, 0.7071067812f, 1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f,
    -0.0f, -0.0f, 0.8314696123f, 0.8314696123f, 0.9238795325f, 0.9238795325f, 0.1950903220f, 0.1950903220f,
    -0.0f, -0.0f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, -0.3826834324f, -0.3826834324f,
    -0.0f, -0.0f, 0.9807852804f, 0.9807852804f, 0.3826834324f, 0.3826834324f, -0.8314696123f, -0.8314696123f,
};


alignas(4096) static __gm__ constexpr float kLargeTwiddle64Repeated[1344] = {
    1.0000000000f, 0.9951847267f, 0.9807852804f, 0.9569403357f, 0.9238795325f, 0.8819212643f, 0.8314696123f, 0.7730104534f,
    1.0000000000f, 0.9951847267f, 0.9807852804f, 0.9569403357f, 0.9238795325f, 0.8819212643f, 0.8314696123f, 0.7730104534f,
    1.0000000000f, 0.9951847267f, 0.9807852804f, 0.9569403357f, 0.9238795325f, 0.8819212643f, 0.8314696123f, 0.7730104534f,
    1.0000000000f, 0.9951847267f, 0.9807852804f, 0.9569403357f, 0.9238795325f, 0.8819212643f, 0.8314696123f, 0.7730104534f,
    1.0000000000f, 0.9951847267f, 0.9807852804f, 0.9569403357f, 0.9238795325f, 0.8819212643f, 0.8314696123f, 0.7730104534f,
    1.0000000000f, 0.9951847267f, 0.9807852804f, 0.9569403357f, 0.9238795325f, 0.8819212643f, 0.8314696123f, 0.7730104534f,
    1.0000000000f, 0.9951847267f, 0.9807852804f, 0.9569403357f, 0.9238795325f, 0.8819212643f, 0.8314696123f, 0.7730104534f,
    1.0000000000f, 0.9951847267f, 0.9807852804f, 0.9569403357f, 0.9238795325f, 0.8819212643f, 0.8314696123f, 0.7730104534f,
    1.0000000000f, 0.9807852804f, 0.9238795325f, 0.8314696123f, 0.7071067812f, 0.5555702330f, 0.3826834324f, 0.1950903220f,
    1.0000000000f, 0.9807852804f, 0.9238795325f, 0.8314696123f, 0.7071067812f, 0.5555702330f, 0.3826834324f, 0.1950903220f,
    1.0000000000f, 0.9807852804f, 0.9238795325f, 0.8314696123f, 0.7071067812f, 0.5555702330f, 0.3826834324f, 0.1950903220f,
    1.0000000000f, 0.9807852804f, 0.9238795325f, 0.8314696123f, 0.7071067812f, 0.5555702330f, 0.3826834324f, 0.1950903220f,
    1.0000000000f, 0.9807852804f, 0.9238795325f, 0.8314696123f, 0.7071067812f, 0.5555702330f, 0.3826834324f, 0.1950903220f,
    1.0000000000f, 0.9807852804f, 0.9238795325f, 0.8314696123f, 0.7071067812f, 0.5555702330f, 0.3826834324f, 0.1950903220f,
    1.0000000000f, 0.9807852804f, 0.9238795325f, 0.8314696123f, 0.7071067812f, 0.5555702330f, 0.3826834324f, 0.1950903220f,
    1.0000000000f, 0.9807852804f, 0.9238795325f, 0.8314696123f, 0.7071067812f, 0.5555702330f, 0.3826834324f, 0.1950903220f,
    1.0000000000f, 0.9569403357f, 0.8314696123f, 0.6343932842f, 0.3826834324f, 0.0980171403f, -0.1950903220f, -0.4713967368f,
    1.0000000000f, 0.9569403357f, 0.8314696123f, 0.6343932842f, 0.3826834324f, 0.0980171403f, -0.1950903220f, -0.4713967368f,
    1.0000000000f, 0.9569403357f, 0.8314696123f, 0.6343932842f, 0.3826834324f, 0.0980171403f, -0.1950903220f, -0.4713967368f,
    1.0000000000f, 0.9569403357f, 0.8314696123f, 0.6343932842f, 0.3826834324f, 0.0980171403f, -0.1950903220f, -0.4713967368f,
    1.0000000000f, 0.9569403357f, 0.8314696123f, 0.6343932842f, 0.3826834324f, 0.0980171403f, -0.1950903220f, -0.4713967368f,
    1.0000000000f, 0.9569403357f, 0.8314696123f, 0.6343932842f, 0.3826834324f, 0.0980171403f, -0.1950903220f, -0.4713967368f,
    1.0000000000f, 0.9569403357f, 0.8314696123f, 0.6343932842f, 0.3826834324f, 0.0980171403f, -0.1950903220f, -0.4713967368f,
    1.0000000000f, 0.9569403357f, 0.8314696123f, 0.6343932842f, 0.3826834324f, 0.0980171403f, -0.1950903220f, -0.4713967368f,
    1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f, 0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f,
    1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f, 0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f,
    1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f, 0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f,
    1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f, 0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f,
    1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f, 0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f,
    1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f, 0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f,
    1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f, 0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f,
    1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f, 0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f,
    1.0000000000f, 0.8819212643f, 0.5555702330f, 0.0980171403f, -0.3826834324f, -0.7730104534f, -0.9807852804f, -0.9569403357f,
    1.0000000000f, 0.8819212643f, 0.5555702330f, 0.0980171403f, -0.3826834324f, -0.7730104534f, -0.9807852804f, -0.9569403357f,
    1.0000000000f, 0.8819212643f, 0.5555702330f, 0.0980171403f, -0.3826834324f, -0.7730104534f, -0.9807852804f, -0.9569403357f,
    1.0000000000f, 0.8819212643f, 0.5555702330f, 0.0980171403f, -0.3826834324f, -0.7730104534f, -0.9807852804f, -0.9569403357f,
    1.0000000000f, 0.8819212643f, 0.5555702330f, 0.0980171403f, -0.3826834324f, -0.7730104534f, -0.9807852804f, -0.9569403357f,
    1.0000000000f, 0.8819212643f, 0.5555702330f, 0.0980171403f, -0.3826834324f, -0.7730104534f, -0.9807852804f, -0.9569403357f,
    1.0000000000f, 0.8819212643f, 0.5555702330f, 0.0980171403f, -0.3826834324f, -0.7730104534f, -0.9807852804f, -0.9569403357f,
    1.0000000000f, 0.8819212643f, 0.5555702330f, 0.0980171403f, -0.3826834324f, -0.7730104534f, -0.9807852804f, -0.9569403357f,
    1.0000000000f, 0.8314696123f, 0.3826834324f, -0.1950903220f, -0.7071067812f, -0.9807852804f, -0.9238795325f, -0.5555702330f,
    1.0000000000f, 0.8314696123f, 0.3826834324f, -0.1950903220f, -0.7071067812f, -0.9807852804f, -0.9238795325f, -0.5555702330f,
    1.0000000000f, 0.8314696123f, 0.3826834324f, -0.1950903220f, -0.7071067812f, -0.9807852804f, -0.9238795325f, -0.5555702330f,
    1.0000000000f, 0.8314696123f, 0.3826834324f, -0.1950903220f, -0.7071067812f, -0.9807852804f, -0.9238795325f, -0.5555702330f,
    1.0000000000f, 0.8314696123f, 0.3826834324f, -0.1950903220f, -0.7071067812f, -0.9807852804f, -0.9238795325f, -0.5555702330f,
    1.0000000000f, 0.8314696123f, 0.3826834324f, -0.1950903220f, -0.7071067812f, -0.9807852804f, -0.9238795325f, -0.5555702330f,
    1.0000000000f, 0.8314696123f, 0.3826834324f, -0.1950903220f, -0.7071067812f, -0.9807852804f, -0.9238795325f, -0.5555702330f,
    1.0000000000f, 0.8314696123f, 0.3826834324f, -0.1950903220f, -0.7071067812f, -0.9807852804f, -0.9238795325f, -0.5555702330f,
    1.0000000000f, 0.7730104534f, 0.1950903220f, -0.4713967368f, -0.9238795325f, -0.9569403357f, -0.5555702330f, 0.0980171403f,
    1.0000000000f, 0.7730104534f, 0.1950903220f, -0.4713967368f, -0.9238795325f, -0.9569403357f, -0.5555702330f, 0.0980171403f,
    1.0000000000f, 0.7730104534f, 0.1950903220f, -0.4713967368f, -0.9238795325f, -0.9569403357f, -0.5555702330f, 0.0980171403f,
    1.0000000000f, 0.7730104534f, 0.1950903220f, -0.4713967368f, -0.9238795325f, -0.9569403357f, -0.5555702330f, 0.0980171403f,
    1.0000000000f, 0.7730104534f, 0.1950903220f, -0.4713967368f, -0.9238795325f, -0.9569403357f, -0.5555702330f, 0.0980171403f,
    1.0000000000f, 0.7730104534f, 0.1950903220f, -0.4713967368f, -0.9238795325f, -0.9569403357f, -0.5555702330f, 0.0980171403f,
    1.0000000000f, 0.7730104534f, 0.1950903220f, -0.4713967368f, -0.9238795325f, -0.9569403357f, -0.5555702330f, 0.0980171403f,
    1.0000000000f, 0.7730104534f, 0.1950903220f, -0.4713967368f, -0.9238795325f, -0.9569403357f, -0.5555702330f, 0.0980171403f,
    0.0f, -0.0980171403f, -0.1950903220f, -0.2902846773f, -0.3826834324f, -0.4713967368f, -0.5555702330f, -0.6343932842f,
    0.0f, -0.0980171403f, -0.1950903220f, -0.2902846773f, -0.3826834324f, -0.4713967368f, -0.5555702330f, -0.6343932842f,
    0.0f, -0.0980171403f, -0.1950903220f, -0.2902846773f, -0.3826834324f, -0.4713967368f, -0.5555702330f, -0.6343932842f,
    0.0f, -0.0980171403f, -0.1950903220f, -0.2902846773f, -0.3826834324f, -0.4713967368f, -0.5555702330f, -0.6343932842f,
    0.0f, -0.0980171403f, -0.1950903220f, -0.2902846773f, -0.3826834324f, -0.4713967368f, -0.5555702330f, -0.6343932842f,
    0.0f, -0.0980171403f, -0.1950903220f, -0.2902846773f, -0.3826834324f, -0.4713967368f, -0.5555702330f, -0.6343932842f,
    0.0f, -0.0980171403f, -0.1950903220f, -0.2902846773f, -0.3826834324f, -0.4713967368f, -0.5555702330f, -0.6343932842f,
    0.0f, -0.0980171403f, -0.1950903220f, -0.2902846773f, -0.3826834324f, -0.4713967368f, -0.5555702330f, -0.6343932842f,
    0.0f, -0.1950903220f, -0.3826834324f, -0.5555702330f, -0.7071067812f, -0.8314696123f, -0.9238795325f, -0.9807852804f,
    0.0f, -0.1950903220f, -0.3826834324f, -0.5555702330f, -0.7071067812f, -0.8314696123f, -0.9238795325f, -0.9807852804f,
    0.0f, -0.1950903220f, -0.3826834324f, -0.5555702330f, -0.7071067812f, -0.8314696123f, -0.9238795325f, -0.9807852804f,
    0.0f, -0.1950903220f, -0.3826834324f, -0.5555702330f, -0.7071067812f, -0.8314696123f, -0.9238795325f, -0.9807852804f,
    0.0f, -0.1950903220f, -0.3826834324f, -0.5555702330f, -0.7071067812f, -0.8314696123f, -0.9238795325f, -0.9807852804f,
    0.0f, -0.1950903220f, -0.3826834324f, -0.5555702330f, -0.7071067812f, -0.8314696123f, -0.9238795325f, -0.9807852804f,
    0.0f, -0.1950903220f, -0.3826834324f, -0.5555702330f, -0.7071067812f, -0.8314696123f, -0.9238795325f, -0.9807852804f,
    0.0f, -0.1950903220f, -0.3826834324f, -0.5555702330f, -0.7071067812f, -0.8314696123f, -0.9238795325f, -0.9807852804f,
    0.0f, -0.2902846773f, -0.5555702330f, -0.7730104534f, -0.9238795325f, -0.9951847267f, -0.9807852804f, -0.8819212643f,
    0.0f, -0.2902846773f, -0.5555702330f, -0.7730104534f, -0.9238795325f, -0.9951847267f, -0.9807852804f, -0.8819212643f,
    0.0f, -0.2902846773f, -0.5555702330f, -0.7730104534f, -0.9238795325f, -0.9951847267f, -0.9807852804f, -0.8819212643f,
    0.0f, -0.2902846773f, -0.5555702330f, -0.7730104534f, -0.9238795325f, -0.9951847267f, -0.9807852804f, -0.8819212643f,
    0.0f, -0.2902846773f, -0.5555702330f, -0.7730104534f, -0.9238795325f, -0.9951847267f, -0.9807852804f, -0.8819212643f,
    0.0f, -0.2902846773f, -0.5555702330f, -0.7730104534f, -0.9238795325f, -0.9951847267f, -0.9807852804f, -0.8819212643f,
    0.0f, -0.2902846773f, -0.5555702330f, -0.7730104534f, -0.9238795325f, -0.9951847267f, -0.9807852804f, -0.8819212643f,
    0.0f, -0.2902846773f, -0.5555702330f, -0.7730104534f, -0.9238795325f, -0.9951847267f, -0.9807852804f, -0.8819212643f,
    0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f, -1.0000000000f, -0.9238795325f, -0.7071067812f, -0.3826834324f,
    0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f, -1.0000000000f, -0.9238795325f, -0.7071067812f, -0.3826834324f,
    0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f, -1.0000000000f, -0.9238795325f, -0.7071067812f, -0.3826834324f,
    0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f, -1.0000000000f, -0.9238795325f, -0.7071067812f, -0.3826834324f,
    0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f, -1.0000000000f, -0.9238795325f, -0.7071067812f, -0.3826834324f,
    0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f, -1.0000000000f, -0.9238795325f, -0.7071067812f, -0.3826834324f,
    0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f, -1.0000000000f, -0.9238795325f, -0.7071067812f, -0.3826834324f,
    0.0f, -0.3826834324f, -0.7071067812f, -0.9238795325f, -1.0000000000f, -0.9238795325f, -0.7071067812f, -0.3826834324f,
    0.0f, -0.4713967368f, -0.8314696123f, -0.9951847267f, -0.9238795325f, -0.6343932842f, -0.1950903220f, 0.2902846773f,
    0.0f, -0.4713967368f, -0.8314696123f, -0.9951847267f, -0.9238795325f, -0.6343932842f, -0.1950903220f, 0.2902846773f,
    0.0f, -0.4713967368f, -0.8314696123f, -0.9951847267f, -0.9238795325f, -0.6343932842f, -0.1950903220f, 0.2902846773f,
    0.0f, -0.4713967368f, -0.8314696123f, -0.9951847267f, -0.9238795325f, -0.6343932842f, -0.1950903220f, 0.2902846773f,
    0.0f, -0.4713967368f, -0.8314696123f, -0.9951847267f, -0.9238795325f, -0.6343932842f, -0.1950903220f, 0.2902846773f,
    0.0f, -0.4713967368f, -0.8314696123f, -0.9951847267f, -0.9238795325f, -0.6343932842f, -0.1950903220f, 0.2902846773f,
    0.0f, -0.4713967368f, -0.8314696123f, -0.9951847267f, -0.9238795325f, -0.6343932842f, -0.1950903220f, 0.2902846773f,
    0.0f, -0.4713967368f, -0.8314696123f, -0.9951847267f, -0.9238795325f, -0.6343932842f, -0.1950903220f, 0.2902846773f,
    0.0f, -0.5555702330f, -0.9238795325f, -0.9807852804f, -0.7071067812f, -0.1950903220f, 0.3826834324f, 0.8314696123f,
    0.0f, -0.5555702330f, -0.9238795325f, -0.9807852804f, -0.7071067812f, -0.1950903220f, 0.3826834324f, 0.8314696123f,
    0.0f, -0.5555702330f, -0.9238795325f, -0.9807852804f, -0.7071067812f, -0.1950903220f, 0.3826834324f, 0.8314696123f,
    0.0f, -0.5555702330f, -0.9238795325f, -0.9807852804f, -0.7071067812f, -0.1950903220f, 0.3826834324f, 0.8314696123f,
    0.0f, -0.5555702330f, -0.9238795325f, -0.9807852804f, -0.7071067812f, -0.1950903220f, 0.3826834324f, 0.8314696123f,
    0.0f, -0.5555702330f, -0.9238795325f, -0.9807852804f, -0.7071067812f, -0.1950903220f, 0.3826834324f, 0.8314696123f,
    0.0f, -0.5555702330f, -0.9238795325f, -0.9807852804f, -0.7071067812f, -0.1950903220f, 0.3826834324f, 0.8314696123f,
    0.0f, -0.5555702330f, -0.9238795325f, -0.9807852804f, -0.7071067812f, -0.1950903220f, 0.3826834324f, 0.8314696123f,
    0.0f, -0.6343932842f, -0.9807852804f, -0.8819212643f, -0.3826834324f, 0.2902846773f, 0.8314696123f, 0.9951847267f,
    0.0f, -0.6343932842f, -0.9807852804f, -0.8819212643f, -0.3826834324f, 0.2902846773f, 0.8314696123f, 0.9951847267f,
    0.0f, -0.6343932842f, -0.9807852804f, -0.8819212643f, -0.3826834324f, 0.2902846773f, 0.8314696123f, 0.9951847267f,
    0.0f, -0.6343932842f, -0.9807852804f, -0.8819212643f, -0.3826834324f, 0.2902846773f, 0.8314696123f, 0.9951847267f,
    0.0f, -0.6343932842f, -0.9807852804f, -0.8819212643f, -0.3826834324f, 0.2902846773f, 0.8314696123f, 0.9951847267f,
    0.0f, -0.6343932842f, -0.9807852804f, -0.8819212643f, -0.3826834324f, 0.2902846773f, 0.8314696123f, 0.9951847267f,
    0.0f, -0.6343932842f, -0.9807852804f, -0.8819212643f, -0.3826834324f, 0.2902846773f, 0.8314696123f, 0.9951847267f,
    0.0f, -0.6343932842f, -0.9807852804f, -0.8819212643f, -0.3826834324f, 0.2902846773f, 0.8314696123f, 0.9951847267f,
    -0.0f, 0.0980171403f, 0.1950903220f, 0.2902846773f, 0.3826834324f, 0.4713967368f, 0.5555702330f, 0.6343932842f,
    -0.0f, 0.0980171403f, 0.1950903220f, 0.2902846773f, 0.3826834324f, 0.4713967368f, 0.5555702330f, 0.6343932842f,
    -0.0f, 0.0980171403f, 0.1950903220f, 0.2902846773f, 0.3826834324f, 0.4713967368f, 0.5555702330f, 0.6343932842f,
    -0.0f, 0.0980171403f, 0.1950903220f, 0.2902846773f, 0.3826834324f, 0.4713967368f, 0.5555702330f, 0.6343932842f,
    -0.0f, 0.0980171403f, 0.1950903220f, 0.2902846773f, 0.3826834324f, 0.4713967368f, 0.5555702330f, 0.6343932842f,
    -0.0f, 0.0980171403f, 0.1950903220f, 0.2902846773f, 0.3826834324f, 0.4713967368f, 0.5555702330f, 0.6343932842f,
    -0.0f, 0.0980171403f, 0.1950903220f, 0.2902846773f, 0.3826834324f, 0.4713967368f, 0.5555702330f, 0.6343932842f,
    -0.0f, 0.0980171403f, 0.1950903220f, 0.2902846773f, 0.3826834324f, 0.4713967368f, 0.5555702330f, 0.6343932842f,
    -0.0f, 0.1950903220f, 0.3826834324f, 0.5555702330f, 0.7071067812f, 0.8314696123f, 0.9238795325f, 0.9807852804f,
    -0.0f, 0.1950903220f, 0.3826834324f, 0.5555702330f, 0.7071067812f, 0.8314696123f, 0.9238795325f, 0.9807852804f,
    -0.0f, 0.1950903220f, 0.3826834324f, 0.5555702330f, 0.7071067812f, 0.8314696123f, 0.9238795325f, 0.9807852804f,
    -0.0f, 0.1950903220f, 0.3826834324f, 0.5555702330f, 0.7071067812f, 0.8314696123f, 0.9238795325f, 0.9807852804f,
    -0.0f, 0.1950903220f, 0.3826834324f, 0.5555702330f, 0.7071067812f, 0.8314696123f, 0.9238795325f, 0.9807852804f,
    -0.0f, 0.1950903220f, 0.3826834324f, 0.5555702330f, 0.7071067812f, 0.8314696123f, 0.9238795325f, 0.9807852804f,
    -0.0f, 0.1950903220f, 0.3826834324f, 0.5555702330f, 0.7071067812f, 0.8314696123f, 0.9238795325f, 0.9807852804f,
    -0.0f, 0.1950903220f, 0.3826834324f, 0.5555702330f, 0.7071067812f, 0.8314696123f, 0.9238795325f, 0.9807852804f,
    -0.0f, 0.2902846773f, 0.5555702330f, 0.7730104534f, 0.9238795325f, 0.9951847267f, 0.9807852804f, 0.8819212643f,
    -0.0f, 0.2902846773f, 0.5555702330f, 0.7730104534f, 0.9238795325f, 0.9951847267f, 0.9807852804f, 0.8819212643f,
    -0.0f, 0.2902846773f, 0.5555702330f, 0.7730104534f, 0.9238795325f, 0.9951847267f, 0.9807852804f, 0.8819212643f,
    -0.0f, 0.2902846773f, 0.5555702330f, 0.7730104534f, 0.9238795325f, 0.9951847267f, 0.9807852804f, 0.8819212643f,
    -0.0f, 0.2902846773f, 0.5555702330f, 0.7730104534f, 0.9238795325f, 0.9951847267f, 0.9807852804f, 0.8819212643f,
    -0.0f, 0.2902846773f, 0.5555702330f, 0.7730104534f, 0.9238795325f, 0.9951847267f, 0.9807852804f, 0.8819212643f,
    -0.0f, 0.2902846773f, 0.5555702330f, 0.7730104534f, 0.9238795325f, 0.9951847267f, 0.9807852804f, 0.8819212643f,
    -0.0f, 0.2902846773f, 0.5555702330f, 0.7730104534f, 0.9238795325f, 0.9951847267f, 0.9807852804f, 0.8819212643f,
    -0.0f, 0.3826834324f, 0.7071067812f, 0.9238795325f, 1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f,
    -0.0f, 0.3826834324f, 0.7071067812f, 0.9238795325f, 1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f,
    -0.0f, 0.3826834324f, 0.7071067812f, 0.9238795325f, 1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f,
    -0.0f, 0.3826834324f, 0.7071067812f, 0.9238795325f, 1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f,
    -0.0f, 0.3826834324f, 0.7071067812f, 0.9238795325f, 1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f,
    -0.0f, 0.3826834324f, 0.7071067812f, 0.9238795325f, 1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f,
    -0.0f, 0.3826834324f, 0.7071067812f, 0.9238795325f, 1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f,
    -0.0f, 0.3826834324f, 0.7071067812f, 0.9238795325f, 1.0000000000f, 0.9238795325f, 0.7071067812f, 0.3826834324f,
    -0.0f, 0.4713967368f, 0.8314696123f, 0.9951847267f, 0.9238795325f, 0.6343932842f, 0.1950903220f, -0.2902846773f,
    -0.0f, 0.4713967368f, 0.8314696123f, 0.9951847267f, 0.9238795325f, 0.6343932842f, 0.1950903220f, -0.2902846773f,
    -0.0f, 0.4713967368f, 0.8314696123f, 0.9951847267f, 0.9238795325f, 0.6343932842f, 0.1950903220f, -0.2902846773f,
    -0.0f, 0.4713967368f, 0.8314696123f, 0.9951847267f, 0.9238795325f, 0.6343932842f, 0.1950903220f, -0.2902846773f,
    -0.0f, 0.4713967368f, 0.8314696123f, 0.9951847267f, 0.9238795325f, 0.6343932842f, 0.1950903220f, -0.2902846773f,
    -0.0f, 0.4713967368f, 0.8314696123f, 0.9951847267f, 0.9238795325f, 0.6343932842f, 0.1950903220f, -0.2902846773f,
    -0.0f, 0.4713967368f, 0.8314696123f, 0.9951847267f, 0.9238795325f, 0.6343932842f, 0.1950903220f, -0.2902846773f,
    -0.0f, 0.4713967368f, 0.8314696123f, 0.9951847267f, 0.9238795325f, 0.6343932842f, 0.1950903220f, -0.2902846773f,
    -0.0f, 0.5555702330f, 0.9238795325f, 0.9807852804f, 0.7071067812f, 0.1950903220f, -0.3826834324f, -0.8314696123f,
    -0.0f, 0.5555702330f, 0.9238795325f, 0.9807852804f, 0.7071067812f, 0.1950903220f, -0.3826834324f, -0.8314696123f,
    -0.0f, 0.5555702330f, 0.9238795325f, 0.9807852804f, 0.7071067812f, 0.1950903220f, -0.3826834324f, -0.8314696123f,
    -0.0f, 0.5555702330f, 0.9238795325f, 0.9807852804f, 0.7071067812f, 0.1950903220f, -0.3826834324f, -0.8314696123f,
    -0.0f, 0.5555702330f, 0.9238795325f, 0.9807852804f, 0.7071067812f, 0.1950903220f, -0.3826834324f, -0.8314696123f,
    -0.0f, 0.5555702330f, 0.9238795325f, 0.9807852804f, 0.7071067812f, 0.1950903220f, -0.3826834324f, -0.8314696123f,
    -0.0f, 0.5555702330f, 0.9238795325f, 0.9807852804f, 0.7071067812f, 0.1950903220f, -0.3826834324f, -0.8314696123f,
    -0.0f, 0.5555702330f, 0.9238795325f, 0.9807852804f, 0.7071067812f, 0.1950903220f, -0.3826834324f, -0.8314696123f,
    -0.0f, 0.6343932842f, 0.9807852804f, 0.8819212643f, 0.3826834324f, -0.2902846773f, -0.8314696123f, -0.9951847267f,
    -0.0f, 0.6343932842f, 0.9807852804f, 0.8819212643f, 0.3826834324f, -0.2902846773f, -0.8314696123f, -0.9951847267f,
    -0.0f, 0.6343932842f, 0.9807852804f, 0.8819212643f, 0.3826834324f, -0.2902846773f, -0.8314696123f, -0.9951847267f,
    -0.0f, 0.6343932842f, 0.9807852804f, 0.8819212643f, 0.3826834324f, -0.2902846773f, -0.8314696123f, -0.9951847267f,
    -0.0f, 0.6343932842f, 0.9807852804f, 0.8819212643f, 0.3826834324f, -0.2902846773f, -0.8314696123f, -0.9951847267f,
    -0.0f, 0.6343932842f, 0.9807852804f, 0.8819212643f, 0.3826834324f, -0.2902846773f, -0.8314696123f, -0.9951847267f,
    -0.0f, 0.6343932842f, 0.9807852804f, 0.8819212643f, 0.3826834324f, -0.2902846773f, -0.8314696123f, -0.9951847267f,
    -0.0f, 0.6343932842f, 0.9807852804f, 0.8819212643f, 0.3826834324f, -0.2902846773f, -0.8314696123f, -0.9951847267f,
};

alignas(4096) static __gm__ constexpr float kLargeTwiddle32Repeated[1344] = {
    1.0000000000f, 1.0000000000f, 0.9807852804f, 0.9807852804f, 0.9238795325f, 0.9238795325f, 0.8314696123f, 0.8314696123f,
    1.0000000000f, 1.0000000000f, 0.9807852804f, 0.9807852804f, 0.9238795325f, 0.9238795325f, 0.8314696123f, 0.8314696123f,
    1.0000000000f, 1.0000000000f, 0.9807852804f, 0.9807852804f, 0.9238795325f, 0.9238795325f, 0.8314696123f, 0.8314696123f,
    1.0000000000f, 1.0000000000f, 0.9807852804f, 0.9807852804f, 0.9238795325f, 0.9238795325f, 0.8314696123f, 0.8314696123f,
    1.0000000000f, 1.0000000000f, 0.9807852804f, 0.9807852804f, 0.9238795325f, 0.9238795325f, 0.8314696123f, 0.8314696123f,
    1.0000000000f, 1.0000000000f, 0.9807852804f, 0.9807852804f, 0.9238795325f, 0.9238795325f, 0.8314696123f, 0.8314696123f,
    1.0000000000f, 1.0000000000f, 0.9807852804f, 0.9807852804f, 0.9238795325f, 0.9238795325f, 0.8314696123f, 0.8314696123f,
    1.0000000000f, 1.0000000000f, 0.9807852804f, 0.9807852804f, 0.9238795325f, 0.9238795325f, 0.8314696123f, 0.8314696123f,
    1.0000000000f, 1.0000000000f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, 0.3826834324f, 0.3826834324f,
    1.0000000000f, 1.0000000000f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, 0.3826834324f, 0.3826834324f,
    1.0000000000f, 1.0000000000f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, 0.3826834324f, 0.3826834324f,
    1.0000000000f, 1.0000000000f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, 0.3826834324f, 0.3826834324f,
    1.0000000000f, 1.0000000000f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, 0.3826834324f, 0.3826834324f,
    1.0000000000f, 1.0000000000f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, 0.3826834324f, 0.3826834324f,
    1.0000000000f, 1.0000000000f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, 0.3826834324f, 0.3826834324f,
    1.0000000000f, 1.0000000000f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, 0.3826834324f, 0.3826834324f,
    1.0000000000f, 1.0000000000f, 0.8314696123f, 0.8314696123f, 0.3826834324f, 0.3826834324f, -0.1950903220f, -0.1950903220f,
    1.0000000000f, 1.0000000000f, 0.8314696123f, 0.8314696123f, 0.3826834324f, 0.3826834324f, -0.1950903220f, -0.1950903220f,
    1.0000000000f, 1.0000000000f, 0.8314696123f, 0.8314696123f, 0.3826834324f, 0.3826834324f, -0.1950903220f, -0.1950903220f,
    1.0000000000f, 1.0000000000f, 0.8314696123f, 0.8314696123f, 0.3826834324f, 0.3826834324f, -0.1950903220f, -0.1950903220f,
    1.0000000000f, 1.0000000000f, 0.8314696123f, 0.8314696123f, 0.3826834324f, 0.3826834324f, -0.1950903220f, -0.1950903220f,
    1.0000000000f, 1.0000000000f, 0.8314696123f, 0.8314696123f, 0.3826834324f, 0.3826834324f, -0.1950903220f, -0.1950903220f,
    1.0000000000f, 1.0000000000f, 0.8314696123f, 0.8314696123f, 0.3826834324f, 0.3826834324f, -0.1950903220f, -0.1950903220f,
    1.0000000000f, 1.0000000000f, 0.8314696123f, 0.8314696123f, 0.3826834324f, 0.3826834324f, -0.1950903220f, -0.1950903220f,
    1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f, 0.0f, 0.0f, -0.7071067812f, -0.7071067812f,
    1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f, 0.0f, 0.0f, -0.7071067812f, -0.7071067812f,
    1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f, 0.0f, 0.0f, -0.7071067812f, -0.7071067812f,
    1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f, 0.0f, 0.0f, -0.7071067812f, -0.7071067812f,
    1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f, 0.0f, 0.0f, -0.7071067812f, -0.7071067812f,
    1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f, 0.0f, 0.0f, -0.7071067812f, -0.7071067812f,
    1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f, 0.0f, 0.0f, -0.7071067812f, -0.7071067812f,
    1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f, 0.0f, 0.0f, -0.7071067812f, -0.7071067812f,
    1.0000000000f, 1.0000000000f, 0.5555702330f, 0.5555702330f, -0.3826834324f, -0.3826834324f, -0.9807852804f, -0.9807852804f,
    1.0000000000f, 1.0000000000f, 0.5555702330f, 0.5555702330f, -0.3826834324f, -0.3826834324f, -0.9807852804f, -0.9807852804f,
    1.0000000000f, 1.0000000000f, 0.5555702330f, 0.5555702330f, -0.3826834324f, -0.3826834324f, -0.9807852804f, -0.9807852804f,
    1.0000000000f, 1.0000000000f, 0.5555702330f, 0.5555702330f, -0.3826834324f, -0.3826834324f, -0.9807852804f, -0.9807852804f,
    1.0000000000f, 1.0000000000f, 0.5555702330f, 0.5555702330f, -0.3826834324f, -0.3826834324f, -0.9807852804f, -0.9807852804f,
    1.0000000000f, 1.0000000000f, 0.5555702330f, 0.5555702330f, -0.3826834324f, -0.3826834324f, -0.9807852804f, -0.9807852804f,
    1.0000000000f, 1.0000000000f, 0.5555702330f, 0.5555702330f, -0.3826834324f, -0.3826834324f, -0.9807852804f, -0.9807852804f,
    1.0000000000f, 1.0000000000f, 0.5555702330f, 0.5555702330f, -0.3826834324f, -0.3826834324f, -0.9807852804f, -0.9807852804f,
    1.0000000000f, 1.0000000000f, 0.3826834324f, 0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    1.0000000000f, 1.0000000000f, 0.3826834324f, 0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    1.0000000000f, 1.0000000000f, 0.3826834324f, 0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    1.0000000000f, 1.0000000000f, 0.3826834324f, 0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    1.0000000000f, 1.0000000000f, 0.3826834324f, 0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    1.0000000000f, 1.0000000000f, 0.3826834324f, 0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    1.0000000000f, 1.0000000000f, 0.3826834324f, 0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    1.0000000000f, 1.0000000000f, 0.3826834324f, 0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    1.0000000000f, 1.0000000000f, 0.1950903220f, 0.1950903220f, -0.9238795325f, -0.9238795325f, -0.5555702330f, -0.5555702330f,
    1.0000000000f, 1.0000000000f, 0.1950903220f, 0.1950903220f, -0.9238795325f, -0.9238795325f, -0.5555702330f, -0.5555702330f,
    1.0000000000f, 1.0000000000f, 0.1950903220f, 0.1950903220f, -0.9238795325f, -0.9238795325f, -0.5555702330f, -0.5555702330f,
    1.0000000000f, 1.0000000000f, 0.1950903220f, 0.1950903220f, -0.9238795325f, -0.9238795325f, -0.5555702330f, -0.5555702330f,
    1.0000000000f, 1.0000000000f, 0.1950903220f, 0.1950903220f, -0.9238795325f, -0.9238795325f, -0.5555702330f, -0.5555702330f,
    1.0000000000f, 1.0000000000f, 0.1950903220f, 0.1950903220f, -0.9238795325f, -0.9238795325f, -0.5555702330f, -0.5555702330f,
    1.0000000000f, 1.0000000000f, 0.1950903220f, 0.1950903220f, -0.9238795325f, -0.9238795325f, -0.5555702330f, -0.5555702330f,
    1.0000000000f, 1.0000000000f, 0.1950903220f, 0.1950903220f, -0.9238795325f, -0.9238795325f, -0.5555702330f, -0.5555702330f,
    0.0f, 0.0f, -0.1950903220f, -0.1950903220f, -0.3826834324f, -0.3826834324f, -0.5555702330f, -0.5555702330f,
    0.0f, 0.0f, -0.1950903220f, -0.1950903220f, -0.3826834324f, -0.3826834324f, -0.5555702330f, -0.5555702330f,
    0.0f, 0.0f, -0.1950903220f, -0.1950903220f, -0.3826834324f, -0.3826834324f, -0.5555702330f, -0.5555702330f,
    0.0f, 0.0f, -0.1950903220f, -0.1950903220f, -0.3826834324f, -0.3826834324f, -0.5555702330f, -0.5555702330f,
    0.0f, 0.0f, -0.1950903220f, -0.1950903220f, -0.3826834324f, -0.3826834324f, -0.5555702330f, -0.5555702330f,
    0.0f, 0.0f, -0.1950903220f, -0.1950903220f, -0.3826834324f, -0.3826834324f, -0.5555702330f, -0.5555702330f,
    0.0f, 0.0f, -0.1950903220f, -0.1950903220f, -0.3826834324f, -0.3826834324f, -0.5555702330f, -0.5555702330f,
    0.0f, 0.0f, -0.1950903220f, -0.1950903220f, -0.3826834324f, -0.3826834324f, -0.5555702330f, -0.5555702330f,
    0.0f, 0.0f, -0.3826834324f, -0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    0.0f, 0.0f, -0.3826834324f, -0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    0.0f, 0.0f, -0.3826834324f, -0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    0.0f, 0.0f, -0.3826834324f, -0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    0.0f, 0.0f, -0.3826834324f, -0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    0.0f, 0.0f, -0.3826834324f, -0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    0.0f, 0.0f, -0.3826834324f, -0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    0.0f, 0.0f, -0.3826834324f, -0.3826834324f, -0.7071067812f, -0.7071067812f, -0.9238795325f, -0.9238795325f,
    0.0f, 0.0f, -0.5555702330f, -0.5555702330f, -0.9238795325f, -0.9238795325f, -0.9807852804f, -0.9807852804f,
    0.0f, 0.0f, -0.5555702330f, -0.5555702330f, -0.9238795325f, -0.9238795325f, -0.9807852804f, -0.9807852804f,
    0.0f, 0.0f, -0.5555702330f, -0.5555702330f, -0.9238795325f, -0.9238795325f, -0.9807852804f, -0.9807852804f,
    0.0f, 0.0f, -0.5555702330f, -0.5555702330f, -0.9238795325f, -0.9238795325f, -0.9807852804f, -0.9807852804f,
    0.0f, 0.0f, -0.5555702330f, -0.5555702330f, -0.9238795325f, -0.9238795325f, -0.9807852804f, -0.9807852804f,
    0.0f, 0.0f, -0.5555702330f, -0.5555702330f, -0.9238795325f, -0.9238795325f, -0.9807852804f, -0.9807852804f,
    0.0f, 0.0f, -0.5555702330f, -0.5555702330f, -0.9238795325f, -0.9238795325f, -0.9807852804f, -0.9807852804f,
    0.0f, 0.0f, -0.5555702330f, -0.5555702330f, -0.9238795325f, -0.9238795325f, -0.9807852804f, -0.9807852804f,
    0.0f, 0.0f, -0.7071067812f, -0.7071067812f, -1.0000000000f, -1.0000000000f, -0.7071067812f, -0.7071067812f,
    0.0f, 0.0f, -0.7071067812f, -0.7071067812f, -1.0000000000f, -1.0000000000f, -0.7071067812f, -0.7071067812f,
    0.0f, 0.0f, -0.7071067812f, -0.7071067812f, -1.0000000000f, -1.0000000000f, -0.7071067812f, -0.7071067812f,
    0.0f, 0.0f, -0.7071067812f, -0.7071067812f, -1.0000000000f, -1.0000000000f, -0.7071067812f, -0.7071067812f,
    0.0f, 0.0f, -0.7071067812f, -0.7071067812f, -1.0000000000f, -1.0000000000f, -0.7071067812f, -0.7071067812f,
    0.0f, 0.0f, -0.7071067812f, -0.7071067812f, -1.0000000000f, -1.0000000000f, -0.7071067812f, -0.7071067812f,
    0.0f, 0.0f, -0.7071067812f, -0.7071067812f, -1.0000000000f, -1.0000000000f, -0.7071067812f, -0.7071067812f,
    0.0f, 0.0f, -0.7071067812f, -0.7071067812f, -1.0000000000f, -1.0000000000f, -0.7071067812f, -0.7071067812f,
    0.0f, 0.0f, -0.8314696123f, -0.8314696123f, -0.9238795325f, -0.9238795325f, -0.1950903220f, -0.1950903220f,
    0.0f, 0.0f, -0.8314696123f, -0.8314696123f, -0.9238795325f, -0.9238795325f, -0.1950903220f, -0.1950903220f,
    0.0f, 0.0f, -0.8314696123f, -0.8314696123f, -0.9238795325f, -0.9238795325f, -0.1950903220f, -0.1950903220f,
    0.0f, 0.0f, -0.8314696123f, -0.8314696123f, -0.9238795325f, -0.9238795325f, -0.1950903220f, -0.1950903220f,
    0.0f, 0.0f, -0.8314696123f, -0.8314696123f, -0.9238795325f, -0.9238795325f, -0.1950903220f, -0.1950903220f,
    0.0f, 0.0f, -0.8314696123f, -0.8314696123f, -0.9238795325f, -0.9238795325f, -0.1950903220f, -0.1950903220f,
    0.0f, 0.0f, -0.8314696123f, -0.8314696123f, -0.9238795325f, -0.9238795325f, -0.1950903220f, -0.1950903220f,
    0.0f, 0.0f, -0.8314696123f, -0.8314696123f, -0.9238795325f, -0.9238795325f, -0.1950903220f, -0.1950903220f,
    0.0f, 0.0f, -0.9238795325f, -0.9238795325f, -0.7071067812f, -0.7071067812f, 0.3826834324f, 0.3826834324f,
    0.0f, 0.0f, -0.9238795325f, -0.9238795325f, -0.7071067812f, -0.7071067812f, 0.3826834324f, 0.3826834324f,
    0.0f, 0.0f, -0.9238795325f, -0.9238795325f, -0.7071067812f, -0.7071067812f, 0.3826834324f, 0.3826834324f,
    0.0f, 0.0f, -0.9238795325f, -0.9238795325f, -0.7071067812f, -0.7071067812f, 0.3826834324f, 0.3826834324f,
    0.0f, 0.0f, -0.9238795325f, -0.9238795325f, -0.7071067812f, -0.7071067812f, 0.3826834324f, 0.3826834324f,
    0.0f, 0.0f, -0.9238795325f, -0.9238795325f, -0.7071067812f, -0.7071067812f, 0.3826834324f, 0.3826834324f,
    0.0f, 0.0f, -0.9238795325f, -0.9238795325f, -0.7071067812f, -0.7071067812f, 0.3826834324f, 0.3826834324f,
    0.0f, 0.0f, -0.9238795325f, -0.9238795325f, -0.7071067812f, -0.7071067812f, 0.3826834324f, 0.3826834324f,
    0.0f, 0.0f, -0.9807852804f, -0.9807852804f, -0.3826834324f, -0.3826834324f, 0.8314696123f, 0.8314696123f,
    0.0f, 0.0f, -0.9807852804f, -0.9807852804f, -0.3826834324f, -0.3826834324f, 0.8314696123f, 0.8314696123f,
    0.0f, 0.0f, -0.9807852804f, -0.9807852804f, -0.3826834324f, -0.3826834324f, 0.8314696123f, 0.8314696123f,
    0.0f, 0.0f, -0.9807852804f, -0.9807852804f, -0.3826834324f, -0.3826834324f, 0.8314696123f, 0.8314696123f,
    0.0f, 0.0f, -0.9807852804f, -0.9807852804f, -0.3826834324f, -0.3826834324f, 0.8314696123f, 0.8314696123f,
    0.0f, 0.0f, -0.9807852804f, -0.9807852804f, -0.3826834324f, -0.3826834324f, 0.8314696123f, 0.8314696123f,
    0.0f, 0.0f, -0.9807852804f, -0.9807852804f, -0.3826834324f, -0.3826834324f, 0.8314696123f, 0.8314696123f,
    0.0f, 0.0f, -0.9807852804f, -0.9807852804f, -0.3826834324f, -0.3826834324f, 0.8314696123f, 0.8314696123f,
    -0.0f, -0.0f, 0.1950903220f, 0.1950903220f, 0.3826834324f, 0.3826834324f, 0.5555702330f, 0.5555702330f,
    -0.0f, -0.0f, 0.1950903220f, 0.1950903220f, 0.3826834324f, 0.3826834324f, 0.5555702330f, 0.5555702330f,
    -0.0f, -0.0f, 0.1950903220f, 0.1950903220f, 0.3826834324f, 0.3826834324f, 0.5555702330f, 0.5555702330f,
    -0.0f, -0.0f, 0.1950903220f, 0.1950903220f, 0.3826834324f, 0.3826834324f, 0.5555702330f, 0.5555702330f,
    -0.0f, -0.0f, 0.1950903220f, 0.1950903220f, 0.3826834324f, 0.3826834324f, 0.5555702330f, 0.5555702330f,
    -0.0f, -0.0f, 0.1950903220f, 0.1950903220f, 0.3826834324f, 0.3826834324f, 0.5555702330f, 0.5555702330f,
    -0.0f, -0.0f, 0.1950903220f, 0.1950903220f, 0.3826834324f, 0.3826834324f, 0.5555702330f, 0.5555702330f,
    -0.0f, -0.0f, 0.1950903220f, 0.1950903220f, 0.3826834324f, 0.3826834324f, 0.5555702330f, 0.5555702330f,
    -0.0f, -0.0f, 0.3826834324f, 0.3826834324f, 0.7071067812f, 0.7071067812f, 0.9238795325f, 0.9238795325f,
    -0.0f, -0.0f, 0.3826834324f, 0.3826834324f, 0.7071067812f, 0.7071067812f, 0.9238795325f, 0.9238795325f,
    -0.0f, -0.0f, 0.3826834324f, 0.3826834324f, 0.7071067812f, 0.7071067812f, 0.9238795325f, 0.9238795325f,
    -0.0f, -0.0f, 0.3826834324f, 0.3826834324f, 0.7071067812f, 0.7071067812f, 0.9238795325f, 0.9238795325f,
    -0.0f, -0.0f, 0.3826834324f, 0.3826834324f, 0.7071067812f, 0.7071067812f, 0.9238795325f, 0.9238795325f,
    -0.0f, -0.0f, 0.3826834324f, 0.3826834324f, 0.7071067812f, 0.7071067812f, 0.9238795325f, 0.9238795325f,
    -0.0f, -0.0f, 0.3826834324f, 0.3826834324f, 0.7071067812f, 0.7071067812f, 0.9238795325f, 0.9238795325f,
    -0.0f, -0.0f, 0.3826834324f, 0.3826834324f, 0.7071067812f, 0.7071067812f, 0.9238795325f, 0.9238795325f,
    -0.0f, -0.0f, 0.5555702330f, 0.5555702330f, 0.9238795325f, 0.9238795325f, 0.9807852804f, 0.9807852804f,
    -0.0f, -0.0f, 0.5555702330f, 0.5555702330f, 0.9238795325f, 0.9238795325f, 0.9807852804f, 0.9807852804f,
    -0.0f, -0.0f, 0.5555702330f, 0.5555702330f, 0.9238795325f, 0.9238795325f, 0.9807852804f, 0.9807852804f,
    -0.0f, -0.0f, 0.5555702330f, 0.5555702330f, 0.9238795325f, 0.9238795325f, 0.9807852804f, 0.9807852804f,
    -0.0f, -0.0f, 0.5555702330f, 0.5555702330f, 0.9238795325f, 0.9238795325f, 0.9807852804f, 0.9807852804f,
    -0.0f, -0.0f, 0.5555702330f, 0.5555702330f, 0.9238795325f, 0.9238795325f, 0.9807852804f, 0.9807852804f,
    -0.0f, -0.0f, 0.5555702330f, 0.5555702330f, 0.9238795325f, 0.9238795325f, 0.9807852804f, 0.9807852804f,
    -0.0f, -0.0f, 0.5555702330f, 0.5555702330f, 0.9238795325f, 0.9238795325f, 0.9807852804f, 0.9807852804f,
    -0.0f, -0.0f, 0.7071067812f, 0.7071067812f, 1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f,
    -0.0f, -0.0f, 0.7071067812f, 0.7071067812f, 1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f,
    -0.0f, -0.0f, 0.7071067812f, 0.7071067812f, 1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f,
    -0.0f, -0.0f, 0.7071067812f, 0.7071067812f, 1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f,
    -0.0f, -0.0f, 0.7071067812f, 0.7071067812f, 1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f,
    -0.0f, -0.0f, 0.7071067812f, 0.7071067812f, 1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f,
    -0.0f, -0.0f, 0.7071067812f, 0.7071067812f, 1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f,
    -0.0f, -0.0f, 0.7071067812f, 0.7071067812f, 1.0000000000f, 1.0000000000f, 0.7071067812f, 0.7071067812f,
    -0.0f, -0.0f, 0.8314696123f, 0.8314696123f, 0.9238795325f, 0.9238795325f, 0.1950903220f, 0.1950903220f,
    -0.0f, -0.0f, 0.8314696123f, 0.8314696123f, 0.9238795325f, 0.9238795325f, 0.1950903220f, 0.1950903220f,
    -0.0f, -0.0f, 0.8314696123f, 0.8314696123f, 0.9238795325f, 0.9238795325f, 0.1950903220f, 0.1950903220f,
    -0.0f, -0.0f, 0.8314696123f, 0.8314696123f, 0.9238795325f, 0.9238795325f, 0.1950903220f, 0.1950903220f,
    -0.0f, -0.0f, 0.8314696123f, 0.8314696123f, 0.9238795325f, 0.9238795325f, 0.1950903220f, 0.1950903220f,
    -0.0f, -0.0f, 0.8314696123f, 0.8314696123f, 0.9238795325f, 0.9238795325f, 0.1950903220f, 0.1950903220f,
    -0.0f, -0.0f, 0.8314696123f, 0.8314696123f, 0.9238795325f, 0.9238795325f, 0.1950903220f, 0.1950903220f,
    -0.0f, -0.0f, 0.8314696123f, 0.8314696123f, 0.9238795325f, 0.9238795325f, 0.1950903220f, 0.1950903220f,
    -0.0f, -0.0f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, -0.3826834324f, -0.3826834324f,
    -0.0f, -0.0f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, -0.3826834324f, -0.3826834324f,
    -0.0f, -0.0f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, -0.3826834324f, -0.3826834324f,
    -0.0f, -0.0f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, -0.3826834324f, -0.3826834324f,
    -0.0f, -0.0f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, -0.3826834324f, -0.3826834324f,
    -0.0f, -0.0f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, -0.3826834324f, -0.3826834324f,
    -0.0f, -0.0f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, -0.3826834324f, -0.3826834324f,
    -0.0f, -0.0f, 0.9238795325f, 0.9238795325f, 0.7071067812f, 0.7071067812f, -0.3826834324f, -0.3826834324f,
    -0.0f, -0.0f, 0.9807852804f, 0.9807852804f, 0.3826834324f, 0.3826834324f, -0.8314696123f, -0.8314696123f,
    -0.0f, -0.0f, 0.9807852804f, 0.9807852804f, 0.3826834324f, 0.3826834324f, -0.8314696123f, -0.8314696123f,
    -0.0f, -0.0f, 0.9807852804f, 0.9807852804f, 0.3826834324f, 0.3826834324f, -0.8314696123f, -0.8314696123f,
    -0.0f, -0.0f, 0.9807852804f, 0.9807852804f, 0.3826834324f, 0.3826834324f, -0.8314696123f, -0.8314696123f,
    -0.0f, -0.0f, 0.9807852804f, 0.9807852804f, 0.3826834324f, 0.3826834324f, -0.8314696123f, -0.8314696123f,
    -0.0f, -0.0f, 0.9807852804f, 0.9807852804f, 0.3826834324f, 0.3826834324f, -0.8314696123f, -0.8314696123f,
    -0.0f, -0.0f, 0.9807852804f, 0.9807852804f, 0.3826834324f, 0.3826834324f, -0.8314696123f, -0.8314696123f,
    -0.0f, -0.0f, 0.9807852804f, 0.9807852804f, 0.3826834324f, 0.3826834324f, -0.8314696123f, -0.8314696123f,
};

// === END INLINED large_plane_twiddles.h ===

constexpr uint32_t kLargeTile = 4096U;
constexpr uint32_t kLargeBranch = 512U;

template <uint8_t Width, uint8_t Groups>
__aicore__ inline void LargeRadix8(
    const LocalTensor<float> &aRe, const LocalTensor<float> &aIm,
    const LocalTensor<float> &bRe, const LocalTensor<float> &bIm,
    const LocalTensor<float> &tmp) {
    static_assert(Width * Groups == kLargeBranch);
    constexpr uint32_t q = kLargeBranch;
    const BinaryRepeatParams pack{1, 1, 1, Width / 8U, Width, Width};
#pragma unroll
    for (uint32_t i = 0; i < 4U; ++i) {
        Add(bRe[i * q], aRe[i * Width], aRe[(i + 4U) * Width], Width, Groups, pack);
        Sub(bRe[(i + 4U) * q], aRe[i * Width], aRe[(i + 4U) * Width], Width, Groups, pack);
        Add(bIm[i * q], aIm[i * Width], aIm[(i + 4U) * Width], Width, Groups, pack);
        Sub(bIm[(i + 4U) * q], aIm[i * Width], aIm[(i + 4U) * Width], Width, Groups, pack);
    }
    PipeBarrier<PIPE_V>();
    FinishPackedRadix8<q>(aRe, aIm, bRe, bIm, tmp);
}

template <uint32_t Width, bool SecondStage>
__aicore__ inline void LargeRotate(
    const LocalTensor<float> &dstRe, const LocalTensor<float> &dstIm,
    const LocalTensor<float> &srcRe, const LocalTensor<float> &srcIm,
    const LocalTensor<float> &coeff, const LocalTensor<float> &tmp) {
    constexpr uint32_t count = 7U * kLargeBranch;
    constexpr uint32_t compactCount = SecondStage ? 56U : count / Width;
    const auto twRe = tmp;
    const auto twIm = tmp[count];
    const auto twNegIm = tmp[2U * count];
    if constexpr (SecondStage) {
        Brcb(twRe, coeff, 168U, {1, 8});
    } else if constexpr (Width == 16U) {
        MidExpandTwiddles(twRe, coeff, 3U * compactCount / 8U);
    } else {
        Brcb(twRe, coeff, 3U * compactCount / 8U, {1, 8});
    }
    Adds(dstRe, srcRe, 0.0f, kLargeBranch);
    Adds(dstIm, srcIm, 0.0f, kLargeBranch);
    PipeBarrier<PIPE_V>();
    Mul(dstRe[kLargeBranch], srcRe[kLargeBranch], twRe, count);
    Mul(dstIm[kLargeBranch], srcRe[kLargeBranch], twIm, count);
    PipeBarrier<PIPE_V>();
    MulAddDst(dstRe[kLargeBranch], srcIm[kLargeBranch], twNegIm, count);
    MulAddDst(dstIm[kLargeBranch], srcIm[kLargeBranch], twRe, count);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void LargePackedRadix8(
    const LocalTensor<float> &aRe, const LocalTensor<float> &aIm,
    const LocalTensor<float> &bRe, const LocalTensor<float> &bIm,
    const LocalTensor<float> &tmp) {
    constexpr uint32_t half = 4U * kLargeBranch;
    Add(bRe, aRe, aRe[half], half);
    Sub(bRe[half], aRe, aRe[half], half);
    Add(bIm, aIm, aIm[half], half);
    Sub(bIm[half], aIm, aIm[half], half);
    PipeBarrier<PIPE_V>();
    FinishPackedRadix8<kLargeBranch>(aRe, aIm, bRe, bIm, tmp);
}

__aicore__ inline void LargeStridedRadix4(
    const LocalTensor<float> &aRe, const LocalTensor<float> &aIm,
    const LocalTensor<float> &bRe, const LocalTensor<float> &bIm) {
    constexpr uint32_t q = kLargeTile / 4U;
    const BinaryRepeatParams pack{1, 1, 1, 2, 8, 8};
    Add(bRe, aRe, aRe[32U], 16U, 64U, pack);
    Sub(bRe[2U * q], aRe, aRe[32U], 16U, 64U, pack);
    Add(bRe[q], aRe[16U], aRe[48U], 16U, 64U, pack);
    Sub(bRe[3U * q], aRe[16U], aRe[48U], 16U, 64U, pack);
    Add(bIm, aIm, aIm[32U], 16U, 64U, pack);
    Sub(bIm[2U * q], aIm, aIm[32U], 16U, 64U, pack);
    Add(bIm[q], aIm[16U], aIm[48U], 16U, 64U, pack);
    Sub(bIm[3U * q], aIm[16U], aIm[48U], 16U, 64U, pack);
    PipeBarrier<PIPE_V>();
    Add(aRe, bRe, bRe[q], q);
    Sub(aRe[2U * q], bRe, bRe[q], q);
    Add(aIm, bIm, bIm[q], q);
    Sub(aIm[2U * q], bIm, bIm[q], q);
    Add(aRe[q], bRe[2U * q], bIm[3U * q], q);
    Sub(aRe[3U * q], bRe[2U * q], bIm[3U * q], q);
    Sub(aIm[q], bIm[2U * q], bRe[3U * q], q);
    Add(aIm[3U * q], bIm[2U * q], bRe[3U * q], q);
    PipeBarrier<PIPE_V>();
}

// Swap the final radix digit with the group index while preserving the lanes.
template <uint32_t Width>
__aicore__ inline void LargePackFinalDigit(
    const LocalTensor<float> &dstRe, const LocalTensor<float> &dstIm,
    const LocalTensor<float> &srcRe, const LocalTensor<float> &srcIm,
    const LocalTensor<float> &tmp) {
    uint64_t in[16], packed[16], out[16];
#pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) {
        constexpr uint32_t branches = 64U / Width;
        constexpr uint32_t span = Width * 64U;
        const uint32_t src = (i % branches) * Width + (i / branches) * 8U;
        const uint32_t dst = (i % branches) * span + (i / branches) * 8U;
        in[i] = reinterpret_cast<uint64_t>(srcRe[src].GetPhyAddr());
        in[i + 8U] = reinterpret_cast<uint64_t>(srcIm[src].GetPhyAddr());
        packed[2U * i] = reinterpret_cast<uint64_t>(tmp[i * 8U].GetPhyAddr());
        packed[2U * i + 1U] = reinterpret_cast<uint64_t>(tmp[kLargeTile + i * 8U].GetPhyAddr());
        out[2U * i] = reinterpret_cast<uint64_t>(dstRe[dst].GetPhyAddr());
        out[2U * i + 1U] = reinterpret_cast<uint64_t>(dstIm[dst].GetPhyAddr());
    }
    TransDataTo5HD<float>(packed, in, {false, false, 64U, 8U, 8U});
    PipeBarrier<PIPE_V>();
#pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) {
        in[i] = packed[2U * i];
        in[i + 8U] = packed[2U * i + 1U];
    }
    TransDataTo5HD<float>(out, in, {false, false, 64U, Width / 8U, 8U});
    PipeBarrier<PIPE_V>();
}

template <uint32_t Width>
__aicore__ inline void LargeFft(
    const LocalTensor<float> &aRe, const LocalTensor<float> &aIm,
    const LocalTensor<float> &bRe, const LocalTensor<float> &bIm,
    const LocalTensor<float> &coeff, const LocalTensor<float> &tmp,
    const LocalTensor<float> &stage2) {
    LargePackedRadix8(aRe, aIm, bRe, bIm, tmp);
    LargeRotate<Width, false>(aRe, aIm, bRe, bIm, coeff, tmp);
    LargeRadix8<64U, 8U>(aRe, aIm, bRe, bIm, tmp);
    LargeRotate<Width, true>(aRe, aIm, bRe, bIm, stage2, tmp);
    if constexpr (Width == 8U) {
        LargePackFinalDigit<Width>(bRe, bIm, aRe, aIm, tmp);
        LargePackedRadix8(bRe, bIm, aRe, aIm, tmp);
    } else {
        LargeStridedRadix4(aRe, aIm, bRe, bIm);
    }
}

__aicore__ inline void LargeRowDeinterleave(
    const LocalTensor<float> &re, const LocalTensor<float> &im,
    const LocalTensor<float> &src) {
    uint64_t in[16], out[16];
#pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) {
        in[i] = reinterpret_cast<uint64_t>(src[i * 1024U].GetPhyAddr());
        in[i + 8U] = reinterpret_cast<uint64_t>(src[i * 1024U + 512U].GetPhyAddr());
        const auto dst = i % 2U == 0U ? re : im;
        out[2U * i] = reinterpret_cast<uint64_t>(dst[(i / 2U) * 8U].GetPhyAddr());
        out[2U * i + 1U] = reinterpret_cast<uint64_t>(dst[(256U + i / 2U) * 8U].GetPhyAddr());
    }
    TransDataTo5HD<float>(out, in, {false, false, 64U, 4U, 1U});
}

// A tile holds 16 complex columns of each of the eight rows.
__aicore__ inline void LargeStoreRowTiles(
    const LocalTensor<float> &dst, const LocalTensor<float> &re, const LocalTensor<float> &im) {
#pragma unroll
    for (uint32_t half = 0; half < 2U; ++half) {
        uint64_t in[16], out[16];
#pragma unroll
        for (uint32_t i = 0; i < 8U; ++i) {
            in[2U * i] = reinterpret_cast<uint64_t>(re[i * 8U + half * 64U].GetPhyAddr());
            in[2U * i + 1U] = reinterpret_cast<uint64_t>(im[i * 8U + half * 64U].GetPhyAddr());
            out[2U * i] = reinterpret_cast<uint64_t>(dst[i * 32U + half * 16U].GetPhyAddr());
            out[2U * i + 1U] = reinterpret_cast<uint64_t>(dst[i * 32U + half * 16U + 8U].GetPhyAddr());
        }
        TransDataTo5HD<float>(out, in, {false, false, 32U, 32U, 16U});
    }
}

__aicore__ inline void LargeColumnTranspose(
    const LocalTensor<float> &dst, const LocalTensor<float> &src) {
#pragma unroll
    for (uint32_t half = 0; half < 16U; half += 8U) {
        uint64_t in[16], out[16];
#pragma unroll
        for (uint32_t i = 0; i < 8U; ++i) {
            in[i] = reinterpret_cast<uint64_t>(src[i * 16U + half].GetPhyAddr());
            in[8U + i] = reinterpret_cast<uint64_t>(src[(8U + i) * 16U + half].GetPhyAddr());
            out[2U * i] = reinterpret_cast<uint64_t>(dst[(half + i) * 8U].GetPhyAddr());
            out[2U * i + 1U] = reinterpret_cast<uint64_t>(dst[(half + i) * 8U + 128U].GetPhyAddr());
        }
        TransDataTo5HD<float>(out, in, {false, false, 16U, 32U, 32U});
    }
}

__aicore__ inline void LargeColumnInterleave(
    const LocalTensor<float> &dst, const LocalTensor<float> &re, const LocalTensor<float> &im,
    const LocalTensor<float> &tempRe, const LocalTensor<float> &tempIm) {
    LargeColumnTranspose(tempRe, re);
    LargeColumnTranspose(tempIm, im);
    PipeBarrier<PIPE_V>();
#pragma unroll
    for (uint32_t half = 0; half < 16U; half += 8U) {
        uint64_t in[16], out[16];
#pragma unroll
        for (uint32_t i = 0; i < 8U; ++i) {
            in[2U * i] = reinterpret_cast<uint64_t>(tempRe[(half + i) * 8U].GetPhyAddr());
            in[2U * i + 1U] = reinterpret_cast<uint64_t>(tempIm[(half + i) * 8U].GetPhyAddr());
            out[2U * i] = reinterpret_cast<uint64_t>(dst[i * 32U + half * 2U].GetPhyAddr());
            out[2U * i + 1U] = reinterpret_cast<uint64_t>(dst[i * 32U + half * 2U + 8U].GetPhyAddr());
        }
        TransDataTo5HD<float>(out, in, {false, false, 32U, 32U, 16U});
    }
}

template <bool SingleBatchForward = false>
__aicore__ inline void RunLargePlane256x512(GM_ADDR x, GM_ADDR y, const FourierTransform2DTilingData *t = nullptr) {
    constexpr uint32_t coeffSize = 3U * 448U;
    constexpr uint32_t stage2Size = 3U * 56U * 8U;
    constexpr uint32_t tmpSize = 3U * 7U * kLargeBranch;
    constexpr uint32_t batchStride = 256U * 512U * 2U;
    constexpr uint32_t colCoeffSize = 3U * 224U;
    constexpr uint32_t kBufSkew = 64U;
    constexpr uint32_t stride = kLargeTile + kBufSkew;
    const LocalTensor<float> aRe(TPosition::VECCALC, 0U,
        6U * kLargeTile + 5U * kBufSkew + coeffSize + colCoeffSize + 2U * stage2Size + tmpSize);
    const auto aIm = aRe[stride];
    const auto bRe = aIm[stride];
    const auto bIm = bRe[stride];
    const auto io = bIm[stride];
    const auto tmp = io[2U * kLargeTile + kBufSkew];
    const auto coeff = tmp[tmpSize];
    const auto colCoeff = coeff[coeffSize];
    const auto stage2 = colCoeff[colCoeffSize];
    const auto colStage2 = stage2[stage2Size];
    GlobalTensor<float> rowTwiddle, columnTwiddle, stage2Twiddle, colStage2Twiddle;
    colStage2Twiddle.SetGlobalBuffer((__gm__ float *)kLargeTwiddle32Repeated);
    stage2Twiddle.SetGlobalBuffer((__gm__ float *)kLargeTwiddle64Repeated);
    rowTwiddle.SetGlobalBuffer((__gm__ float *)kLargeTwiddle512);
    columnTwiddle.SetGlobalBuffer((__gm__ float *)kLargeTwiddle256);

    GlobalTensor<float> xGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y));
    const uint32_t core = GetBlockIdx();
    uint32_t batches = 1U;
    bool inverse = false;
    if constexpr (!SingleBatchForward) {
        batches = t->B;
        inverse = t->inverse != 0U;
    }
    for (uint32_t batch = 0; batch < batches; ++batch) {
        const uint64_t offset = static_cast<uint64_t>(batch) * batchStride + core * 2U * kLargeTile;
        DataCopy(io, xGm[offset], 2U * kLargeTile);
        if (SingleBatchForward || batch == 0U) {
            DataCopy(coeff, rowTwiddle, coeffSize);
            DataCopy(stage2, stage2Twiddle, stage2Size);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (SingleBatchForward || batch == 0U) {
            DataCopy(colCoeff, columnTwiddle, colCoeffSize);
            DataCopy(colStage2, colStage2Twiddle, stage2Size);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        LargeRowDeinterleave(aRe, aIm, io);
        PipeBarrier<PIPE_V>();
        if (!SingleBatchForward && inverse) {
            Muls(aIm, aIm, -1.0f, kLargeTile);
            PipeBarrier<PIPE_V>();
        }
        LargeFft<8U>(aRe, aIm, bRe, bIm, coeff, tmp, stage2);
        LargeStoreRowTiles(io, aRe, aIm);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const uint64_t tileOffset = static_cast<uint64_t>(batch) * batchStride + core * 256U;
        DataCopy(yGm[tileOffset], io, {32U, 32U, 0U, 992U});
        if constexpr (SingleBatchForward) {
            break;
        }
        if (batch + 1U < batches) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }

    CrossCoreSetFlag<0, PIPE_MTE3>(1U);
    CrossCoreWaitFlag<0>(1U);

    const DataCopyParams store{256U, 4U, 0U, 124U};
    for (uint32_t batch = 0; batch < batches; ++batch) {
        const uint64_t offset = static_cast<uint64_t>(batch) * batchStride + core * 32U;
        const uint64_t tileOffset = static_cast<uint64_t>(batch) * batchStride + core * 8192U;
        DataCopy(io, yGm[tileOffset], 8192U);
        CrossCoreSetFlag<0, PIPE_MTE2>(0U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        MidDeinterleave(aRe, aIm, io, kLargeTile);
        PipeBarrier<PIPE_V>();
        LargeFft<16U>(aRe, aIm, bRe, bIm, colCoeff, tmp, colStage2);
        if (!SingleBatchForward && inverse) {
            constexpr float scale = 1.0f / (256U * 512U);
            Muls(aRe, aRe, scale, kLargeTile);
            Muls(aIm, aIm, -scale, kLargeTile);
            PipeBarrier<PIPE_V>();
        }
        LargeColumnInterleave(io, aRe, aIm, bRe, bIm);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        CrossCoreWaitFlag<0, PIPE_MTE3>(0U);
        DataCopy(yGm[offset], io, store);
        if constexpr (SingleBatchForward) {
            break;
        }
        if (batch + 1U < batches) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}


// === END INLINED large_plane_256x512.h ===
#include "large_owner_fft.h"
#include "large_band_fft.h"
#include "mix_groupf_fft.h"
#include "coexec_128_inv.h"

// === BEGIN INLINED tiny_vector_plane.h ===

// Fixed UB element offsets for the 8x8 complex plane. Both axis transforms
// reuse these exact addresses; no LocalTensor metadata is needed on this path.
namespace TinyNative8 {
constexpr uint32_t A = 0;
constexpr uint32_t B = 128;
constexpr uint32_t IO = 256;
constexpr uint32_t T = 384;

__aicore__ inline __ubuf__ float *Ub(uint32_t elem) {
    return reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(elem) * sizeof(float));
}

template <uint32_t Count>
__aicore__ inline void Mask() {
    set_vector_mask(0, (1ULL << Count) - 1ULL);
}

template <uint8_t Repeat = 1, uint8_t Src1Rep = 8>
__aicore__ inline void AddAt(uint32_t d, uint32_t a, uint32_t b) {
    vadd(Ub(d), Ub(a), Ub(b), Repeat, 1, 1, 1, 8, 8, Src1Rep);
}

template <uint8_t Repeat = 1, uint8_t Src1Rep = 8>
__aicore__ inline void SubAt(uint32_t d, uint32_t a, uint32_t b) {
    vsub(Ub(d), Ub(a), Ub(b), Repeat, 1, 1, 1, 8, 8, Src1Rep);
}

// Same radix on both axes, one compact body and fixed UB operands.
__aicore__ __attribute__((noinline)) void Radix() {
    Mask<32>();
    AddAt<2>(B, A, A + 32);
    SubAt<2>(B + 32, A, A + 32);
    PipeBarrier<PIPE_V>();

    Mask<16>();
    AddAt<2>(A, B, B + 16);
    SubAt<2>(A + 16, B, B + 16);
    AddAt(A + 32, B + 32, B + 112);
    SubAt(A + 96, B + 96, B + 48);
    SubAt(A + 48, B + 32, B + 112);
    AddAt(A + 112, B + 96, B + 48);
    PipeBarrier<PIPE_V>();

    Mask<8>();
    AddAt(T, A + 40, A + 104);
    SubAt(T + 8, A + 104, A + 40);
    SubAt(T + 16, A + 120, A + 56);
    AddAt(T + 24, A + 56, A + 120);
    AddAt<2>(B, A, A + 8);
    SubAt<2>(B + 32, A, A + 8);
    AddAt(B + 16, A + 16, A + 88);
    SubAt(B + 48, A + 16, A + 88);
    SubAt(B + 80, A + 80, A + 24);
    AddAt(B + 112, A + 80, A + 24);
    PipeBarrier<PIPE_V>();

    Mask<32>();
    float scale = kInvSqrt2;
    vmuls(Ub(T), Ub(T), scale, 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    Mask<8>();
    AddAt<2, 1>(B + 8, A + 32, T);
    SubAt<2, 1>(B + 40, A + 32, T);
    AddAt(B + 24, A + 48, T + 16);
    SubAt(B + 56, A + 48, T + 16);
    SubAt(B + 88, A + 112, T + 24);
    AddAt(B + 120, A + 112, T + 24);
    PipeBarrier<PIPE_V>();
}

template <bool Interleave>
__aicore__ inline void Transpose() {
    uint64_t src[16], dst[16];
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        if constexpr (Interleave) {
            src[2 * i] = (B + i * 8) * sizeof(float);
            src[2 * i + 1] = (B + 64 + i * 8) * sizeof(float);
            dst[2 * i] = (IO + i * 16) * sizeof(float);
            dst[2 * i + 1] = dst[2 * i] + 32;
        } else {
            src[i] = (B + i * 8) * sizeof(float);
            src[8 + i] = (B + 64 + i * 8) * sizeof(float);
            dst[2 * i] = (A + i * 8) * sizeof(float);
            dst[2 * i + 1] = (A + 64 + i * 8) * sizeof(float);
        }
    }
    set_va_reg_sb(VA0, dst);
    set_va_reg_sb(VA1, dst + 8);
    set_va_reg_sb(VA2, src);
    set_va_reg_sb(VA3, src + 8);
    scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
}
} // namespace TinyNative8

__aicore__ inline void RunTinyVectorPlane(GM_ADDR x, GM_ADDR y) {
    using namespace TinyNative8;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(Ub(IO)), x, 0, 1, 16, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0, 0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto raw = reinterpret_cast<__ubuf__ uint32_t *>(Ub(IO));
    auto ignored = raw + 1024;
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(Ub(A)), raw, ignored, 2, 1, 1, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(Ub(A + 64)), raw, ignored, 2, 1, 2, 8, 0);
    PipeBarrier<PIPE_V>();
    Radix();
    Transpose<false>();
    PipeBarrier<PIPE_V>();
    Radix();
    Transpose<true>();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(y, reinterpret_cast<__ubuf__ void *>(Ub(IO)), 0, 1, 16, 0, 0);
}

// Two 4x16 planes fill the eight row lanes of a single vector core.
namespace NativeInversePair4x16 {
using TinyNative8::Ub;
template <uint32_t Count>
__aicore__ inline void Mask() {
    if constexpr (Count == 64) {
        set_vector_mask(0, ~0ULL);
    } else {
        set_vector_mask(0, (1ULL << Count) - 1ULL);
    }
}
constexpr uint32_t pitch = 192;
constexpr uint32_t a = 0, b = 2 * pitch, io = 4 * pitch, tw = io + 512;
// Real/imaginary components occupy 128 floats each; pitch separates bank groups.
// IO is reused for butterfly scratch. Twiddle holds 1 KiB of prebroadcast roots.

constexpr auto MakeTwiddle() {
    constexpr auto phase = PureAicDft::Cosine();
    PureAicDft::Table<float, 256> table{};
    for (uint32_t k = 1; k < 4; ++k) {
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t p = k * j * 8;
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t at = ((k - 1) * 4 + j) * 8 + i;
                table.values[at] = phase.values[p & 127U];
                table.values[128 + at] = phase.values[(160 - p) & 127U];
            }
        }
    }
    return table;
}
alignas(4096) static __gm__ constexpr auto twiddle = MakeTwiddle();

template <uint32_t Count>
__aicore__ inline void Add(uint32_t d, uint32_t x, uint32_t y) {
    vadd(Ub(d), Ub(x), Ub(y), 1, 1, 1, 1, 8, 8, 8);
}
template <uint32_t Count>
__aicore__ inline void Sub(uint32_t d, uint32_t x, uint32_t y) {
    vsub(Ub(d), Ub(x), Ub(y), 1, 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void RadixRows() {
    Mask<32>();
    vadd(Ub(io), Ub(a), Ub(a + 32), 2, 1, 1, 1, 4, 8, 8);
    vsub(Ub(io + 64), Ub(a), Ub(a + 32), 2, 1, 1, 1, 4, 8, 8);
    vadd(Ub(io + 128), Ub(a + pitch), Ub(a + pitch + 32), 2, 1, 1, 1, 4, 8, 8);
    vsub(Ub(io + 192), Ub(a + pitch), Ub(a + pitch + 32), 2, 1, 1, 1, 4, 8, 8);
    PipeBarrier<PIPE_V>();
    Mask<16>();
    vadd(Ub(b), Ub(io), Ub(io + 16), 2, 1, 1, 1, 8, 4, 4);
    vsub(Ub(b + 32), Ub(io), Ub(io + 16), 2, 1, 1, 1, 8, 4, 4);
    vadd(Ub(b + pitch), Ub(io + 128), Ub(io + 144), 2, 1, 1, 1, 8, 4, 4);
    vsub(Ub(b + pitch + 32), Ub(io + 128), Ub(io + 144), 2, 1, 1, 1, 8, 4, 4);
    vsub(Ub(b + 16), Ub(io + 64), Ub(io + 208), 2, 1, 1, 1, 8, 4, 4);
    vadd(Ub(b + 48), Ub(io + 64), Ub(io + 208), 2, 1, 1, 1, 8, 4, 4);
    vadd(Ub(b + pitch + 16), Ub(io + 192), Ub(io + 80), 2, 1, 1, 1, 8, 4, 4);
    vsub(Ub(b + pitch + 48), Ub(io + 192), Ub(io + 80), 2, 1, 1, 1, 8, 4, 4);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void RadixColumns() {
    Mask<64>();
    Add<64>(io, a, a + 64);
    Sub<64>(io + 64, a, a + 64);
    Add<64>(io + 128, a + pitch, a + pitch + 64);
    Sub<64>(io + 192, a + pitch, a + pitch + 64);
    PipeBarrier<PIPE_V>();
    Mask<32>();
    Add<32>(b, io, io + 32);
    Sub<32>(b + 64, io, io + 32);
    Add<32>(b + pitch, io + 128, io + 160);
    Sub<32>(b + pitch + 64, io + 128, io + 160);
    Sub<32>(b + 32, io + 64, io + 224);
    Add<32>(b + 96, io + 64, io + 224);
    Add<32>(b + pitch + 32, io + 192, io + 96);
    Sub<32>(b + pitch + 96, io + 192, io + 96);
    PipeBarrier<PIPE_V>();
    vmul(Ub(io), Ub(b + 32), Ub(tw), 3, 1, 1, 1, 4, 4, 4);
    vmul(Ub(io + 96), Ub(b + pitch + 32), Ub(tw + 128), 3, 1, 1, 1, 4, 4, 4);
    vmul(Ub(io + 192), Ub(b + 32), Ub(tw + 128), 3, 1, 1, 1, 4, 4, 4);
    vmul(Ub(io + 288), Ub(b + pitch + 32), Ub(tw), 3, 1, 1, 1, 4, 4, 4);
    PipeBarrier<PIPE_V>();
    vsub(Ub(b + 32), Ub(io), Ub(io + 96), 3, 1, 1, 1, 4, 4, 4);
    vadd(Ub(b + pitch + 32), Ub(io + 192), Ub(io + 288), 3, 1, 1, 1, 4, 4, 4);
    PipeBarrier<PIPE_V>();
    Mask<8>();
    vadd(Ub(io), Ub(b), Ub(b + 16), 4, 1, 1, 1, 1, 4, 4);
    vadd(Ub(io + 32), Ub(b + 8), Ub(b + 24), 4, 1, 1, 1, 1, 4, 4);
    vsub(Ub(io + 64), Ub(b), Ub(b + 16), 4, 1, 1, 1, 1, 4, 4);
    vsub(Ub(io + 96), Ub(b + 8), Ub(b + 24), 4, 1, 1, 1, 1, 4, 4);
    vadd(Ub(io + 128), Ub(b + pitch), Ub(b + pitch + 16), 4, 1, 1, 1, 1, 4, 4);
    vadd(Ub(io + 160), Ub(b + pitch + 8), Ub(b + pitch + 24), 4, 1, 1, 1, 1, 4, 4);
    vsub(Ub(io + 192), Ub(b + pitch), Ub(b + pitch + 16), 4, 1, 1, 1, 1, 4, 4);
    vsub(Ub(io + 224), Ub(b + pitch + 8), Ub(b + pitch + 24), 4, 1, 1, 1, 1, 4, 4);
    PipeBarrier<PIPE_V>();
    Mask<32>();
    Add<32>(a, io, io + 32);
    Sub<32>(a + 64, io, io + 32);
    Add<32>(a + pitch, io + 128, io + 160);
    Sub<32>(a + pitch + 64, io + 128, io + 160);
    Sub<32>(a + 32, io + 64, io + 224);
    Add<32>(a + 96, io + 64, io + 224);
    Add<32>(a + pitch + 32, io + 192, io + 96);
    Sub<32>(a + pitch + 96, io + 192, io + 96);
    PipeBarrier<PIPE_V>();
}

template <bool Interleave>
__aicore__ __attribute__((noinline)) void Transpose() {
    uint64_t src[16], dst[16];
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        if constexpr (Interleave) {
            // VNCHWCONV uses aligned addresses; source is column-major.
            src[2 * i] = (a + i * 8) * 4ULL;
            src[2 * i + 1] = (a + pitch + i * 8) * 4ULL;
            dst[2 * i] = (io + i * 32) * 4ULL;
            dst[2 * i + 1] = dst[2 * i] + 32;
        } else {
            src[i] = (b + i * 16) * 4ULL;
            src[8 + i] = (b + pitch + i * 16) * 4ULL;
            dst[2 * i] = (a + i * 8) * 4ULL;
            dst[2 * i + 1] = (a + pitch + i * 8) * 4ULL;
        }
    }
    set_va_reg_sb(VA0, dst);
    set_va_reg_sb(VA1, dst + 8);
    set_va_reg_sb(VA2, src);
    set_va_reg_sb(VA3, src + 8);
    if constexpr (Interleave) {
        scatter_vnchwconv_b32(VA0, VA2, 2, 2, 8);
    } else {
        scatter_vnchwconv_b32(VA0, VA2, 2, 8, 1);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void Run(GM_ADDR x, GM_ADDR y) {
    const uint64_t offset = static_cast<uint64_t>(GetBlockIdx()) * 1024U;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(Ub(io)), x + offset, 0, 1, 32, 0, 0);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(Ub(tw)),
        (__gm__ uint8_t *)twiddle.values, 0, 1, 32, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_norm();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_vector_mask(0, 0);
    auto raw = reinterpret_cast<__ubuf__ uint32_t *>(Ub(io));
    auto ignored = reinterpret_cast<__ubuf__ uint32_t *>(Ub(tw + 256));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(Ub(a)), raw, ignored, 4, 1, 1, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(Ub(a + pitch)), raw, ignored, 4, 1, 2, 8, 0);
    PipeBarrier<PIPE_V>();
    Mask<64>();
    vmuls(Ub(a), Ub(a), 0.015625f, 2, 1, 1, 8, 8);
    vmuls(Ub(a + pitch), Ub(a + pitch), 0.015625f, 2, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    RadixRows();
    Transpose<false>();
    RadixColumns();
    Transpose<true>();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(y + offset, reinterpret_cast<__ubuf__ void *>(Ub(io)), 0, 1, 32, 0, 0);
}
} // namespace NativeInversePair4x16

// === END INLINED tiny_vector_plane.h ===

template <uint32_t Rows, uint32_t Columns>
__aicore__ inline void RunScalarTinyShape(
    const GlobalTensor<float> &xGm, const GlobalTensor<float> &yGm,
    const LocalTensor<float> &io, uint32_t blockIdx, uint32_t B,
    uint32_t numCores, uint32_t inverse) {
    constexpr uint32_t size = Rows * Columns;
    const float sign = inverse ? 1.0f : -1.0f;
    const float scale = inverse ? 1.0f / size : 1.0f;
    for (uint32_t batch = blockIdx; batch < B; batch += numCores) {
        const uint64_t offset = static_cast<uint64_t>(batch) * (2U * size);
        DataCopy(io, xGm[offset], 2U * size);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        ComplexPoint points[size];
#pragma unroll
        for (uint32_t i = 0; i < size; ++i) {
            points[i] = {io.GetValue(2U * i), io.GetValue(2U * i + 1U)};
        }
#pragma unroll
        for (uint32_t row = 0; row < Rows; ++row) {
            TinyAxisFft<Columns, 1U>(points + row * Columns, sign);
        }
#pragma unroll
        for (uint32_t col = 0; col < Columns; ++col) {
            TinyAxisFft<Rows, Columns>(points + col, sign);
        }
#pragma unroll
        for (uint32_t i = 0; i < size; ++i) {
            io.SetValue(2U * i, points[i].real * scale);
            io.SetValue(2U * i + 1U, points[i].imag * scale);
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopy(yGm[offset], io, 2U * size);
        if (batch + numCores < B) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

__aicore__ inline void RunScalarTiny(
    const GlobalTensor<float> &xGm, const GlobalTensor<float> &yGm,
    const LocalTensor<float> &io, uint32_t blockIdx, uint32_t B,
    uint32_t numCores, uint32_t inverse, uint32_t n, uint32_t m) {
    if (n == 2U && m == 2U) {
        RunScalarTinyShape<2U, 2U>(xGm, yGm, io, blockIdx, B, numCores, inverse);
    } else if (n == 2U) {
        RunScalarTinyShape<2U, 4U>(xGm, yGm, io, blockIdx, B, numCores, inverse);
    } else if (m == 2U) {
        RunScalarTinyShape<4U, 2U>(xGm, yGm, io, blockIdx, B, numCores, inverse);
    } else {
        RunScalarTinyShape<4U, 4U>(xGm, yGm, io, blockIdx, B, numCores, inverse);
    }
}

__aicore__ inline void RunTinyForward2x2(GM_ADDR x, GM_ADDR y) {
    GlobalTensor<float> xGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y));
    const LocalTensor<float> io(TPosition::VECCALC, 0, 16U);
    const auto output = io[8U];
    DataCopy(io, xGm, 8U);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
#pragma unroll
    for (uint32_t i = 0; i < 2U; ++i) {
        const float a = io.GetValue(i);
        const float b = io.GetValue(2U + i);
        const float c = io.GetValue(4U + i);
        const float d = io.GetValue(6U + i);
        const float lo0 = a + b, hi0 = a - b;
        const float lo1 = c + d, hi1 = c - d;
        output.SetValue(i, lo0 + lo1);
        output.SetValue(2U + i, hi0 + hi1);
        output.SetValue(4U + i, lo0 - lo1);
        output.SetValue(6U + i, hi0 - hi1);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(yGm, output, 8U);
}



}  // namespace

template <uint32_t Key>
class KernelFourierTransform2D {
public:
    __aicore__ inline KernelFourierTransform2D() {}

    __aicore__ inline void Init(
        GM_ADDR x,
        GM_ADDR y,
        GM_ADDR workspace,
        const FourierTransform2DTilingData &tiling) {
        B = tiling.B;
        N = tiling.N;
        M = tiling.M;
        inverse = tiling.inverse;
        subMode = tiling.subMode;
        tileR1 = tiling.tileR1;
        tileR2 = tiling.tileR2;
        numCores = tiling.numCores;
        blockIdx = GetBlockIdx();

        uint64_t totalFloats = static_cast<uint64_t>(B) * static_cast<uint64_t>(N) * static_cast<uint64_t>(M) * 2ULL;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x), totalFloats);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y), totalFloats);
        if constexpr (Key == 4U) {
            uint64_t wsBatches = (subMode == 1U) ? static_cast<uint64_t>(numCores) : static_cast<uint64_t>(B);
            uint64_t wsFloats = wsBatches * static_cast<uint64_t>(N) * static_cast<uint64_t>(M) * 2ULL;
            GM_ADDR userWorkspace = GetUserWorkspace(workspace);
            wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(userWorkspace), wsFloats);
        }

        if constexpr (Key == 0U) {
            pipe.InitBuffer(bufA, 2U * N * M * sizeof(float));
        } else if constexpr (Key <= 2U) {
            if (subMode == 4U) {
                N >>= 1U;
            }
            uint32_t S = N * M;
            shortPlane = N <= 16U && M <= 16U && subMode != 1U;
            batchDifPlane = (subMode == 0U && N >= 32U && M >= 32U && S <= 4096U) ||
                (subMode == 4U && S <= 2048U);
            if (batchDifPlane) {
                pipe.InitBuffer(bufA, 2U * S * sizeof(float));
                pipe.InitBuffer(bufB, 2U * S * sizeof(float));
                pipe.InitBuffer(bufWork, 18U * (S / 4U) * sizeof(float));
                pipe.InitBuffer(bufOff1, (S / 4U) * sizeof(int32_t));
                pipe.InitBuffer(bufOffIo, 2U * S * sizeof(int32_t));
                pipe.InitBuffer(bufTwN, 3U * N / 2U * sizeof(float));
                if (N != M) pipe.InitBuffer(bufTwM, 3U * M / 2U * sizeof(float));
                if (subMode == 4U && (blockIdx & 1U)) {
                    pipe.InitBuffer(bufTwFull, 2U * N * sizeof(float));
                }
            } else if (shortPlane) {
                const uint32_t rowPlane = N * AlignUp8(M);
                const uint32_t colPlane = M * AlignUp8(N);
                const uint32_t span = rowPlane > colPlane ? rowPlane : colPlane;
                pipe.InitBuffer(bufA, 2U * span * sizeof(float));
                pipe.InitBuffer(bufB, 2U * span * sizeof(float));
                pipe.InitBuffer(bufWork, 1024U * sizeof(float));
                pipe.InitBuffer(bufOff1, rowPlane * sizeof(int32_t));
                pipe.InitBuffer(bufOff2, colPlane * sizeof(int32_t));
                pipe.InitBuffer(bufOffIo, 2U * S * sizeof(int32_t));
            } else if (subMode == 0U || subMode == 4U) {
                r4Chunk = (S <= 4096U) ? 512U : 256U;
                uint32_t transCap = (S <= 4096U) ? S : 4096U;
                uint32_t ioChunk = (S < 512U) ? S : 512U;
                uint32_t twNLen = AlignUp8(N >> 1U);
                uint32_t twMLen = AlignUp8(M >> 1U);
                pipe.InitBuffer(bufA, 2U * S * sizeof(float));
                pipe.InitBuffer(bufB, 2U * S * sizeof(float));
                pipe.InitBuffer(bufWork, 16U * r4Chunk * sizeof(float));
                pipe.InitBuffer(bufTwN, 2U * twNLen * sizeof(float));
                pipe.InitBuffer(bufTwM, 2U * twMLen * sizeof(float));
                pipe.InitBuffer(bufOff1, transCap * sizeof(int32_t));
                pipe.InitBuffer(bufOff2, ((S <= 4096U && N != M) ? S : 8U) * sizeof(int32_t));
                pipe.InitBuffer(bufOffIo, 4U * ioChunk * sizeof(int32_t));
                if (subMode == 4U && (blockIdx & 1U) != 0U) {
                    pipe.InitBuffer(bufTwFull, 2U * N * sizeof(float));
                }
            } else if (subMode == 1U) {
                pipe.InitBuffer(bufA, 2U * S * sizeof(float));
            } else if (subMode == 5U) {
                const uint32_t longDim = N > M ? N : M;
                const uint32_t padded = 8U * longDim;
                r4Chunk = 512U;
                pipe.InitBuffer(bufA, 2U * padded * sizeof(float));
                pipe.InitBuffer(bufB, 2U * padded * sizeof(float));
                pipe.InitBuffer(bufWork, 16U * r4Chunk * sizeof(float));
                pipe.InitBuffer(bufTwM, longDim * sizeof(float));
                pipe.InitBuffer(bufOff1, 2U * S * sizeof(int32_t));
                pipe.InitBuffer(bufOff2, padded * sizeof(int32_t));
                pipe.InitBuffer(bufOffIo, 2U * S * sizeof(int32_t));
            } else {
                // Narrow: subMode 2 (N<8, M>=8) or subMode 3 (N>=8, M<8), S <= 8192
                uint32_t Dbig = (subMode == 2U) ? M : N;
                r4Chunk = 256U;
                uint32_t twBigLen = AlignUp8(Dbig >> 1U);
                pipe.InitBuffer(bufA, 2U * S * sizeof(float));
                pipe.InitBuffer(bufB, 2U * S * sizeof(float));
                pipe.InitBuffer(bufWork, 16U * r4Chunk * sizeof(float));
                pipe.InitBuffer(bufTwM, 2U * twBigLen * sizeof(float));
                pipe.InitBuffer(bufOff1, 3072U * sizeof(int32_t));  // offTrans8(1024) + offWork(1024) + offIo(1024)
            }
        } else if constexpr (Key == 3U) {
            uint32_t S1 = tileR1 * M;
            uint32_t S2 = tileR2 * N;
            uint32_t Smax = (S1 > S2) ? S1 : S2;
            r4Chunk = 512U;
            uint32_t twNLen = AlignUp8(N >> 1U);
            uint32_t twMLen = AlignUp8(M >> 1U);
            pipe.InitBuffer(bufA, 2U * Smax * sizeof(float));
            pipe.InitBuffer(bufB, 2U * Smax * sizeof(float));
            pipe.InitBuffer(bufWork, 16U * r4Chunk * sizeof(float));
            pipe.InitBuffer(bufTwN, 2U * twNLen * sizeof(float));
            pipe.InitBuffer(bufTwM, 2U * twMLen * sizeof(float));
            pipe.InitBuffer(bufOff1, Smax * sizeof(int32_t));
            pipe.InitBuffer(bufOff2, Smax * sizeof(int32_t));
            pipe.InitBuffer(bufOffIo, 2U * Smax * sizeof(int32_t));
        } else {
            uint32_t Lmax = (N > M) ? N : M;
            bufCap = (Lmax < 1024U) ? 1024U : Lmax;
            pipe.InitBuffer(bufA, 2U * bufCap * sizeof(float));
            pipe.InitBuffer(bufB, 2U * bufCap * sizeof(float));
            pipe.InitBuffer(bufTwFull, bufCap * sizeof(float));
            pipe.InitBuffer(bufTwStage, 2U * 256U * sizeof(float));
            pipe.InitBuffer(bufWork, 1024U * sizeof(float));
            pipe.InitBuffer(bufOff1, 2048U * sizeof(int32_t));
        }
    }

    __aicore__ inline void Process() {
        if constexpr (Key == 0U) {
            ProcessMode0Tiny();
        } else if constexpr (Key <= 2U) {
            if (batchDifPlane) {
                ProcessBatchDifPlane();
            } else if (shortPlane) {
                ProcessShortPlane();
            } else if (subMode == 0U || subMode == 4U) {
                ProcessMode0Vec();
            } else if (subMode == 1U) {
                ProcessMode0Tiny();
            } else if (subMode == 5U) {
                ProcessPaddedNarrow();
            } else {
                ProcessMode0Narrow();
            }
        } else if constexpr (Key == 3U) {
            ProcessMode1();
        } else {
            ProcessMode2();
        }
    }

private:
    __aicore__ inline void ProcessBatchDifPlane() {
        const uint32_t size = N * M;
        const bool split = subMode == 4U;
        const bool odd = split && (blockIdx & 1U);
        const uint32_t batchSize = split ? 2U * size : size;
        const uint32_t firstBatch = split ? blockIdx >> 1U : blockIdx;
        const uint32_t batchStep = split ? numCores >> 1U : numCores;
        const float invScale = 1.0f / U32ToFloat(batchSize);
        const auto a = bufA.Get<float>();
        const auto b = bufB.Get<float>();
        const auto scratch = bufWork.Get<float>();
        const auto offsets = bufOffIo.Get<int32_t>();
        const auto gather = offsets.ReinterpretCast<uint32_t>();
        const auto ordinal = bufOff1.Get<int32_t>();
        const auto nr = bufTwN.Get<float>();
        const auto ni = nr[3U * N / 4U];
        const auto mr = N == M ? nr : bufTwM.Get<float>();
        const auto mi = mr[3U * M / 4U];
        LocalTensor<float> full;

        FillArithI32(ordinal, 0, 4, size / 4U);
        if (odd) {
            full = bufTwFull.Get<float>();
            BuildTwiddle(full, full[N], a, b, 2U * N, inverse);
            FillArithI32(offsets, 0, 8, N / 2U);
            Gather(nr, full, gather, 0U, N / 2U);
            Gather(ni, full[N], gather, 0U, N / 2U);
            PipeBarrier<PIPE_V>();
            Muls(nr[N / 2U], nr, -1.0f, N / 4U);
            Muls(ni[N / 2U], ni, -1.0f, N / 4U);
            PipeBarrier<PIPE_V>();
        } else {
            PrepareDifTwiddle(nr, ni, a, b, N);
        }
        if (N != M) PrepareDifTwiddle(mr, mi, a, b, M);

        for (uint32_t batch = firstBatch; batch < B; batch += batchStep) {
            const uint64_t offset = static_cast<uint64_t>(batch) * batchSize * 2ULL;
            DataCopy(b, xGm[offset], 2U * size);
            if (split) DataCopy(a, xGm[offset + 2U * size], 2U * size);
            FillArithI32(offsets, 0, 8, size);
            PipeBarrier<PIPE_ALL>();
            if (split) {
                if (odd) Sub(b, b, a, 2U * size);
                else Add(b, b, a, 2U * size);
                PipeBarrier<PIPE_V>();
            }
            Gather(a, b, gather, 0U, size);
            Gather(a[size], b, gather, 4U, size);
            PipeBarrier<PIPE_V>();
            if (odd) {
                FillArithI32(offsets, 0, 1, size);
                ShiftRight(offsets, offsets, static_cast<int32_t>(Log2PowerOfTwo(M)), size);
                PipeBarrier<PIPE_V>();
                Muls(offsets, offsets, 4, size);
                PipeBarrier<PIPE_V>();
                const auto re = scratch[0];
                const auto im = scratch[size];
                const auto rr = scratch[2U * size];
                const auto ii = scratch[3U * size];
                Gather(re, full, gather, 0U, size);
                Gather(im, full[N], gather, 0U, size);
                PipeBarrier<PIPE_V>();
                Mul(rr, a, re, size);
                Mul(ii, a[size], im, size);
                Mul(b, a, im, size);
                Mul(b[size], a[size], re, size);
                PipeBarrier<PIPE_V>();
                Sub(a, rr, ii, size);
                Add(a[size], b, b[size], size);
                PipeBarrier<PIPE_V>();
            }

            const bool firstInA = BatchDifAxis(a, b, scratch, nr, ni, offsets, ordinal, N, M, inverse);
            const auto first = firstInA ? a : b;
            const auto transposed = firstInA ? b : a;
            BuildTransposeOffsets(offsets, N, M, M, 4);
            Gather(transposed, first, gather, 0U, size);
            Gather(transposed[size], first[size], gather, 0U, size);
            PipeBarrier<PIPE_V>();

            const bool secondInInput =
                BatchDifAxis(transposed, first, scratch, mr, mi, offsets, ordinal, M, N, inverse);
            const auto planar = secondInInput ? transposed : first;
            const auto output = secondInInput ? first : transposed;
            // Gather row-major complex pairs directly from transposed planar data.
            BuildInterleaveOffsets(offsets, M, size, static_cast<int32_t>(4U * N));
            for (uint32_t rows = 1U; rows < N; rows <<= 1U) {
                const uint32_t count = 2U * rows * M;
                Adds(offsets[count], offsets, static_cast<int32_t>(4U * rows), count);
                PipeBarrier<PIPE_V>();
            }
            Gather(output, planar, gather, 0U, 2U * size);
            if (inverse) {
                PipeBarrier<PIPE_V>();
                Muls(output, output, invScale, 2U * size);
            }
            PipeBarrier<PIPE_ALL>();
            if (split) {
                const uint16_t rowBlocks = static_cast<uint16_t>(M / 4U);
                const DataCopyParams rows{static_cast<uint16_t>(N), rowBlocks, 0U, rowBlocks};
                DataCopy(yGm[offset + (odd ? 2U * M : 0U)], output, rows);
            } else {
                DataCopy(yGm[offset], output, 2U * size);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void PrepareDifTwiddle(const LocalTensor<float> &re, const LocalTensor<float> &im,
        const LocalTensor<float> &a, const LocalTensor<float> &b, uint32_t length) {
        BuildTwiddle(re, im, a, b, length, inverse);
        Muls(re[length / 2U], re, -1.0f, length / 4U);
        Muls(im[length / 2U], im, -1.0f, length / 4U);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProcessShortPlane() {
        const uint32_t rowWidth = AlignUp8(M);
        const uint32_t colWidth = AlignUp8(N);
        const uint32_t rowPlane = N * rowWidth;
        const uint32_t colPlane = M * colWidth;
        const uint32_t span = rowPlane > colPlane ? rowPlane : colPlane;
        const uint32_t size = N * M;
        const float invScale = 1.0f / U32ToFloat(size);
        LocalTensor<float> a = bufA.Get<float>();
        LocalTensor<float> b = bufB.Get<float>();
        LocalTensor<float> scratch = bufWork.Get<float>();
        LocalTensor<int32_t> load = bufOff1.Get<int32_t>();
        LocalTensor<int32_t> transpose = bufOff2.Get<int32_t>();
        LocalTensor<int32_t> store = bufOffIo.Get<int32_t>();

        for (uint32_t i = 0; i < 8U; ++i) {
            load.SetValue(i, static_cast<int32_t>((i & (M - 1U)) * 8U));
            transpose.SetValue(i, static_cast<int32_t>((i & (N - 1U)) * rowWidth * 4U));
            const uint32_t point = i / 2U;
            const uint32_t column = point & (M - 1U);
            const uint32_t row = M == 2U ? point >> 1U : 0U;
            const uint32_t src = column * colWidth + row + (i & 1U) * span;
            store.SetValue(i, static_cast<int32_t>(src * 4U));
        }
        PipeBarrier<PIPE_ALL>();
        if (rowWidth == 16U) Adds(load[8], load, 64, 8U);
        if (colWidth == 16U) Adds(transpose[8], transpose, static_cast<int32_t>(rowWidth * 32U), 8U);
        PipeBarrier<PIPE_V>();
        // Build row-major input gathers and transposed planar gathers together.
        for (uint32_t rows = 1U; rows < N; rows <<= 1U) {
            const uint32_t count = rows * rowWidth;
            Adds(load[count], load, static_cast<int32_t>(rows * M * 8U), count);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t cols = 1U; cols < M; cols <<= 1U) {
            const uint32_t count = cols * colWidth;
            Adds(transpose[count], transpose, static_cast<int32_t>(cols * 4U), count);
            PipeBarrier<PIPE_V>();
        }
        // Fuse the second transpose and real/imaginary interleave into one gather.
        for (uint32_t cols = 4U; cols < M; cols <<= 1U) {
            Adds(store[2U * cols], store, static_cast<int32_t>(cols * colWidth * 4U), 2U * cols);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t rows = M == 2U ? 2U : 1U; rows < N; rows <<= 1U) {
            const uint32_t count = 2U * rows * M;
            Adds(store[count], store, static_cast<int32_t>(rows * 4U), count);
            PipeBarrier<PIPE_V>();
        }

        const auto loadOffsets = load.ReinterpretCast<uint32_t>();
        const auto transposeOffsets = transpose.ReinterpretCast<uint32_t>();
        const auto storeOffsets = store.ReinterpretCast<uint32_t>();
        for (uint32_t batch = blockIdx; batch < B; batch += numCores) {
            const uint64_t offset = static_cast<uint64_t>(batch) * size * 2ULL;
            DataCopy(b, xGm[offset], 2U * size);
            PipeBarrier<PIPE_ALL>();
            Gather(a, b, loadOffsets, 0U, rowPlane);
            Gather(a[span], b, loadOffsets, 4U, rowPlane);
            PipeBarrier<PIPE_V>();

            const bool firstInA = ShortAxisFft(a, a[span], b, b[span], scratch, N, rowWidth, inverse);
            const auto first = firstInA ? a : b;
            const auto transposed = firstInA ? b : a;
            Gather(transposed, first, transposeOffsets, 0U, colPlane);
            Gather(transposed[span], first[span], transposeOffsets, 0U, colPlane);
            PipeBarrier<PIPE_V>();

            const bool secondInInput = ShortAxisFft(transposed, transposed[span], first, first[span],
                scratch, M, colWidth, inverse);
            const auto planar = secondInInput ? transposed : first;
            const auto output = secondInInput ? first : transposed;
            Gather(output, planar, storeOffsets, 0U, 2U * size);
            if (inverse != 0U) {
                PipeBarrier<PIPE_V>();
                Muls(output, output, invScale, 2U * size);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(yGm[offset], output, 2U * size);
            PipeBarrier<PIPE_ALL>();
        }
    }

    // =========================================================================
    // Mode 0A: Full 2D FFT in UB (N*M <= 8192, N >= 8, M >= 8)
    // =========================================================================
    __aicore__ inline void TransposeInUB(
        const LocalTensor<float> &dstRe,
        const LocalTensor<float> &dstIm,
        const LocalTensor<float> &srcRe,
        const LocalTensor<float> &srcIm,
        const LocalTensor<int32_t> &offTrans,
        uint32_t R,
        uint32_t C,
        uint32_t S,
        bool prebuilt) {
        LocalTensor<uint32_t> offU32 = offTrans.ReinterpretCast<uint32_t>();
        if (S <= 4096U) {
            if (!prebuilt) {
                BuildTransposeOffsets(offTrans, R, C, C, 4);
            }
            Gather(dstRe, srcRe, offU32, 0U, S);
            Gather(dstIm, srcIm, offU32, 0U, S);
            PipeBarrier<PIPE_V>();
        } else {
            // S == 8192: chunk in 2 halves of C/2 columns (4096 floats each)
            uint32_t halfC = C >> 1U;
            BuildTransposeOffsets(offTrans, R, C, halfC, 4);
            Gather(dstRe[0], srcRe, offU32, 0U, 4096U);
            Gather(dstIm[0], srcIm, offU32, 0U, 4096U);
            PipeBarrier<PIPE_V>();
            Adds(offTrans, offTrans, static_cast<int32_t>(halfC) * 4, 4096U);
            PipeBarrier<PIPE_V>();
            Gather(dstRe[4096], srcRe, offU32, 0U, 4096U);
            Gather(dstIm[4096], srcIm, offU32, 0U, 4096U);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ProcessMode0Vec() {
        uint32_t S = N * M;
        const bool splitRows = subMode == 4U;
        const bool oddRows = splitRows && (blockIdx & 1U) != 0U;
        uint32_t ioChunk = (S < 512U) ? S : 512U;
        uint32_t twNLen = AlignUp8(N >> 1U);
        uint32_t twMLen = AlignUp8(M >> 1U);

        LocalTensor<float> aAll = bufA.Get<float>();
        LocalTensor<float> bAll = bufB.Get<float>();
        LocalTensor<float> aRe = aAll[0];
        LocalTensor<float> aIm = aAll[S];
        LocalTensor<float> bRe = bAll[0];
        LocalTensor<float> bIm = bAll[S];
        LocalTensor<float> workBuf = bufWork.Get<float>();

        LocalTensor<float> twNAll = bufTwN.Get<float>();
        LocalTensor<float> twNRe = twNAll[0];
        LocalTensor<float> twNIm = twNAll[twNLen];
        LocalTensor<float> twMAll = bufTwM.Get<float>();
        LocalTensor<float> twMRe = twMAll[0];
        LocalTensor<float> twMIm = twMAll[twMLen];

        LocalTensor<int32_t> offTransNM = bufOff1.Get<int32_t>();
        LocalTensor<int32_t> offTransMN = (S <= 4096U && N != M) ? bufOff2.Get<int32_t>() : offTransNM;
        LocalTensor<int32_t> offIo = bufOffIo.Get<int32_t>();

        LocalTensor<float> fullRowTwRe;
        LocalTensor<float> fullRowTwIm;
        if (oddRows) {
            fullRowTwRe = bufTwFull.Get<float>();
            fullRowTwIm = fullRowTwRe[N];
            BuildTwiddle(fullRowTwRe, fullRowTwIm, aAll, bAll, 2U * N, inverse);
            LocalTensor<int32_t> evenTw = workBuf.ReinterpretCast<int32_t>();
            FillArithI32(evenTw, 0, 8, N >> 1U);
            LocalTensor<uint32_t> offsets = evenTw.ReinterpretCast<uint32_t>();
            Gather(twNRe, fullRowTwRe, offsets, 0U, N >> 1U);
            Gather(twNIm, fullRowTwIm, offsets, 0U, N >> 1U);
            PipeBarrier<PIPE_ALL>();
        } else {
            BuildTwiddle(twNRe, twNIm, aAll, bAll, N, inverse);
        }
        if (N == M) {
            twMRe = twNRe;
            twMIm = twNIm;
        } else {
            BuildTwiddle(twMRe, twMIm, aAll, bAll, M, inverse);
        }

        bool prebuiltTrans = (S <= 4096U);
        if (prebuiltTrans) {
            BuildTransposeOffsets(offTransNM, N, M, M, 4);
            if (N != M) {
                BuildTransposeOffsets(offTransMN, M, N, N, 4);
            }
        }
        LocalTensor<int32_t> offDeintRe = offIo[0];
        LocalTensor<int32_t> offDeintIm = offIo[ioChunk];
        LocalTensor<int32_t> offInterleave = offIo[2U * ioChunk];
        LocalTensor<uint32_t> offDeintReU32 = offDeintRe.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> offDeintImU32 = offDeintIm.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> offInterleaveU32 = offInterleave.ReinterpretCast<uint32_t>();
        FillArithI32(offDeintRe, 0, 8, ioChunk);
        Adds(offDeintIm, offDeintRe, 4, ioChunk);
        PipeBarrier<PIPE_V>();
        BuildInterleaveOffsets(offInterleave, ioChunk, S);

        const uint32_t batchElems = splitRows ? 2U * S : S;
        const uint32_t firstBatch = splitRows ? blockIdx >> 1U : blockIdx;
        const uint32_t batchStep = splitRows ? numCores >> 1U : numCores;
        const float invScale = 1.0f / U32ToFloat(batchElems);

        for (uint32_t b = firstBatch; b < B; b += batchStep) {
            uint64_t gmOff = static_cast<uint64_t>(b) * batchElems * 2ULL;
            DataCopy(bAll, xGm[gmOff], 2U * S);
            if (splitRows) {
                DataCopy(aAll, xGm[gmOff + 2U * S], 2U * S);
                PipeBarrier<PIPE_ALL>();
                if (oddRows) {
                    Sub(bAll, bAll, aAll, 2U * S);
                } else {
                    Add(bAll, bAll, aAll, 2U * S);
                }
            }
            PipeBarrier<PIPE_ALL>();

            for (uint32_t base = 0; base < S; base += ioChunk) {
                Gather(aRe[base], bAll[base * 2U], offDeintReU32, 0U, ioChunk);
                Gather(aIm[base], bAll[base * 2U], offDeintImU32, 0U, ioChunk);
            }
            PipeBarrier<PIPE_V>();

            if (oddRows) {
                // Radix-2 DIF leaves W_(2N)^row on the odd-frequency branch.
                LocalTensor<float> wr = workBuf[0];
                LocalTensor<float> wi = workBuf[ioChunk];
                LocalTensor<float> realTerm = workBuf[2U * ioChunk];
                LocalTensor<float> imagTerm = workBuf[3U * ioChunk];
                LocalTensor<int32_t> rowOffsets = workBuf[4U * ioChunk].ReinterpretCast<int32_t>();
                LocalTensor<uint32_t> rowOffsetsU32 = rowOffsets.ReinterpretCast<uint32_t>();
                int32_t logM = 0;
                for (uint32_t cols = M; cols > 1U; cols >>= 1U) {
                    ++logM;
                }
                FillArithI32(rowOffsets, 0, 1, ioChunk);
                ShiftRight(rowOffsets, rowOffsets, logM, ioChunk);
                PipeBarrier<PIPE_V>();
                Muls(rowOffsets, rowOffsets, 4, ioChunk);
                PipeBarrier<PIPE_V>();
                for (uint32_t base = 0; base < S; base += ioChunk) {
                    const uint32_t twStart = (base / M) * 4U;
                    Gather(wr, fullRowTwRe, rowOffsetsU32, twStart, ioChunk);
                    Gather(wi, fullRowTwIm, rowOffsetsU32, twStart, ioChunk);
                    PipeBarrier<PIPE_V>();
                    Mul(bRe[base], aRe[base], wr, ioChunk);
                    Mul(bIm[base], aIm[base], wr, ioChunk);
                    Mul(realTerm, aIm[base], wi, ioChunk);
                    Mul(imagTerm, aRe[base], wi, ioChunk);
                    PipeBarrier<PIPE_V>();
                    Sub(aRe[base], bRe[base], realTerm, ioChunk);
                    Add(aIm[base], bIm[base], imagTerm, ioChunk);
                    PipeBarrier<PIPE_V>();
                }
            }

            // 1. Column FFT (length N, width M)
            bool inA = StockhamOuterDimRadix4(aRe, aIm, bRe, bIm, twNRe, twNIm, workBuf, N, M, r4Chunk, inverse);

            // 2. Transpose (N, M) -> (M, N)
            if (inA) {
                TransposeInUB(bRe, bIm, aRe, aIm, offTransNM, N, M, S, prebuiltTrans);
            } else {
                TransposeInUB(aRe, aIm, bRe, bIm, offTransNM, N, M, S, prebuiltTrans);
            }
            inA = !inA;

            // 3. Row FFT (length M, width N)
            if (inA) {
                inA = StockhamOuterDimRadix4(aRe, aIm, bRe, bIm, twMRe, twMIm, workBuf, M, N, r4Chunk, inverse);
            } else {
                bool resInB = StockhamOuterDimRadix4(bRe, bIm, aRe, aIm, twMRe, twMIm, workBuf, M, N, r4Chunk, inverse);
                inA = !resInB;
            }

            // 4. Transpose (M, N) -> (N, M)
            if (inA) {
                TransposeInUB(bRe, bIm, aRe, aIm, offTransMN, M, N, S, prebuiltTrans);
            } else {
                TransposeInUB(aRe, aIm, bRe, bIm, offTransMN, M, N, S, prebuiltTrans);
            }
            inA = !inA;

            // 5. Optional inverse scaling + Interleave + Store
            LocalTensor<float> srcPlanar = inA ? aAll : bAll;
            LocalTensor<float> dstInter = inA ? bAll : aAll;
            if (inverse != 0U) {
                Muls(srcPlanar, srcPlanar, invScale, 2U * S);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t base = 0; base < S; base += ioChunk) {
                Gather(dstInter[base * 2U], srcPlanar[base], offInterleaveU32, 0U, ioChunk * 2U);
            }
            PipeBarrier<PIPE_ALL>();
            if (splitRows) {
                const uint16_t rowBlocks = static_cast<uint16_t>(M / 4U);
                const DataCopyParams output{static_cast<uint16_t>(N), rowBlocks, 0U, rowBlocks};
                const uint64_t outOffset = gmOff + (oddRows ? 2U * M : 0U);
                DataCopy(yGm[outOffset], dstInter, output);
            } else {
                DataCopy(yGm[gmOff], dstInter, 2U * S);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

    // =========================================================================
    // Mode 0B: Tiny 2D FFT in UB (N < 8 && M < 8, S <= 16, 0 workspace, 0 SyncAll)
    // =========================================================================
    __aicore__ inline void ProcessMode0Tiny() {
        RunScalarTiny(xGm, yGm, bufA.Get<float>(), blockIdx, B, numCores, inverse, N, M);
    }

    // =========================================================================
    // Mode 0C: Narrow 2D FFT in UB (S <= 8192, one dim in {2,4}, other >= 8)
    // =========================================================================
    __aicore__ inline void ProcessMode0Narrow() {
        uint32_t S = N * M;
        bool isWide = (subMode == 2U);  // N in {2,4}, M >= 8
        uint32_t Dsmall = isWide ? N : M;
        uint32_t Dbig = isWide ? M : N;
        uint32_t twBigLen = AlignUp8(Dbig >> 1U);

        LocalTensor<float> aAll = bufA.Get<float>();
        LocalTensor<float> bAll = bufB.Get<float>();
        LocalTensor<float> aRe = aAll[0];
        LocalTensor<float> aIm = aAll[S];
        LocalTensor<float> bRe = bAll[0];
        LocalTensor<float> bIm = bAll[S];

        LocalTensor<float> workBuf = bufWork.Get<float>();  // 16 * 256 = 4096 floats
        LocalTensor<float> twStageRe = workBuf[0];          // 256 floats
        LocalTensor<float> twStageIm = workBuf[256];        // 256 floats
        LocalTensor<float> vecTmp = workBuf[1024];          // 1024 floats

        LocalTensor<float> twBigAll = bufTwM.Get<float>();
        LocalTensor<float> twBigRe = twBigAll[0];
        LocalTensor<float> twBigIm = twBigAll[twBigLen];

        LocalTensor<int32_t> offAll = bufOff1.Get<int32_t>();  // 3072 int32
        LocalTensor<int32_t> offTrans8 = offAll[0];            // 1024 int32
        LocalTensor<int32_t> offWork = offAll[1024];           // 1024 int32
        LocalTensor<int32_t> offIo = offAll[2048];             // 1024 int32
        LocalTensor<uint32_t> offWorkU32 = offWork.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> offIoU32 = offIo.ReinterpretCast<uint32_t>();

        BuildTwiddle(twBigRe, twBigIm, aAll, bAll, Dbig, inverse);
        if (Dbig >= 64U) {
            uint32_t q8 = Dbig >> 3U;
            uint32_t colChunk = (q8 < 128U) ? q8 : 128U;
            BuildOffTrans8(offTrans8, q8, colChunk);
        }

        // Precompute output interleave/transpose+interleave offsets in offIo (<= 1024 int32)
        uint32_t ioChunk = (S < 512U) ? S : 512U;
        uint32_t nChunk3 = (Dbig < (512U / Dsmall)) ? Dbig : (512U / Dsmall);
        if (isWide) {
            BuildInterleaveOffsets(offIo, ioChunk, S);
        } else {
            // Fused transpose+interleave [Dsmall, Dbig] -> [Dbig, Dsmall, 2] for nChunk3 rows
            uint32_t initN = (nChunk3 < 4U) ? nChunk3 : 4U;
            for (uint32_t nl = 0; nl < initN; ++nl) {
                for (uint32_t dm = 0; dm < Dsmall; ++dm) {
                    uint32_t pos = (nl * Dsmall + dm) * 2U;
                    offIo.SetValue(pos, static_cast<int32_t>(dm * Dbig + nl) * 4);
                    offIo.SetValue(pos + 1U, static_cast<int32_t>(S + dm * Dbig + nl) * 4);
                }
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t d = initN; d < nChunk3; d <<= 1U) {
                uint32_t cnt = d * Dsmall * 2U;
                Adds(offIo[cnt], offIo[0], static_cast<int32_t>(d) * 4, cnt);
                PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();
        }

        float invScale = 1.0f / U32ToFloat(S);

        for (uint32_t b = blockIdx; b < B; b += numCores) {
            uint64_t gmOff = static_cast<uint64_t>(b) * static_cast<uint64_t>(2U * S);
            DataCopy(bAll, xGm[gmOff], 2U * S);
            PipeBarrier<PIPE_ALL>();

            // Load into aRe[Dsmall, Dbig], aIm[Dsmall, Dbig]
            if (isWide) {
                uint32_t dChunk = (S < 512U) ? S : 512U;
                FillArithI32(offWork, 0, 8, dChunk);
                for (uint32_t base = 0; base < S; base += dChunk) {
                    Gather(aRe[base], bAll[base * 2U], offWorkU32, 0U, dChunk);
                }
                PipeBarrier<PIPE_V>();
                Adds(offWork, offWork, 4, dChunk);
                PipeBarrier<PIPE_V>();
                for (uint32_t base = 0; base < S; base += dChunk) {
                    Gather(aIm[base], bAll[base * 2U], offWorkU32, 0U, dChunk);
                }
                PipeBarrier<PIPE_V>();
            } else {
                uint32_t cN = (Dbig < 1024U) ? Dbig : 1024U;
                for (uint32_t dm = 0; dm < Dsmall; ++dm) {
                    FillArithI32(offWork, static_cast<int32_t>(dm) * 8, static_cast<int32_t>(Dsmall) * 8, cN);
                    for (uint32_t n0 = 0; n0 < Dbig; n0 += cN) {
                        Gather(aRe[dm * Dbig + n0], bAll[n0 * Dsmall * 2U], offWorkU32, 0U, cN);
                    }
                    PipeBarrier<PIPE_V>();
                    Adds(offWork, offWork, 4, cN);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t n0 = 0; n0 < Dbig; n0 += cN) {
                        Gather(aIm[dm * Dbig + n0], bAll[n0 * Dsmall * 2U], offWorkU32, 0U, cN);
                    }
                    PipeBarrier<PIPE_V>();
                }
            }

            // 1. FFT along Dsmall (2 or 4) with width Dbig >= 8 (no twiddle muls!)
            bool inA = StockhamOuterDimRadix4(aRe, aIm, bRe, bIm, twBigRe, twBigIm, workBuf, Dsmall, Dbig, r4Chunk, inverse);
            if (!inA) {
                DataCopy(aAll, bAll, 2U * S);
                PipeBarrier<PIPE_V>();
            }

            // 2. FFT along Dbig for each of the Dsmall rows (using bRe[0..Dbig-1], bIm[0..Dbig-1] as scratch)
            for (uint32_t r = 0; r < Dsmall; ++r) {
                LocalTensor<float> rARe = aRe[r * Dbig];
                LocalTensor<float> rAIm = aIm[r * Dbig];
                bool rowInA = true;
                if (Dbig >= 64U) {
                    rowInA = Fft1DSingleRowVector(
                        rARe, rAIm, bRe, bIm,
                        twBigRe, twBigIm, twStageRe, twStageIm,
                        vecTmp, offTrans8, offWork, Dbig, inverse);
                } else {
                    rowInA = Fft1DSingleRowSmall(rARe, rAIm, bRe, bIm, twBigRe, twBigIm, Dbig);
                }
                if (!rowInA) {
                    DataCopy(rARe, bRe, Dbig);
                    DataCopy(rAIm, bIm, Dbig);
                    PipeBarrier<PIPE_V>();
                }
            }

            // 3. Optional inverse scale + Interleave/(Transpose+Interleave) + Store
            if (inverse != 0U) {
                Muls(aAll, aAll, invScale, 2U * S);
                PipeBarrier<PIPE_V>();
            }
            if (isWide) {
                for (uint32_t base = 0; base < S; base += ioChunk) {
                    Gather(bAll[base * 2U], aAll[base], offIoU32, 0U, ioChunk * 2U);
                }
            } else {
                for (uint32_t n0 = 0; n0 < Dbig; n0 += nChunk3) {
                    Gather(bAll[n0 * Dsmall * 2U], aAll[n0], offIoU32, 0U, nChunk3 * Dsmall * 2U);
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(yGm[gmOff], bAll, 2U * S);
            PipeBarrier<PIPE_ALL>();
        }
    }

    // =========================================================================
    // Mode 1: Two-stage fused Radix-4 FFT + transpose in UB (8 <= N,M <= 512)
    // =========================================================================
    __aicore__ inline void ProcessPaddedNarrow() {
        const bool wide = N < 8U;
        const uint32_t smallDim = wide ? N : M;
        const uint32_t longDim = wide ? M : N;
        const uint32_t elements = smallDim * longDim;
        const uint32_t padded = 8U * longDim;
        LocalTensor<float> a = bufA.Get<float>();
        LocalTensor<float> b = bufB.Get<float>();
        LocalTensor<float> work = bufWork.Get<float>();
        LocalTensor<float> twRe = bufTwM.Get<float>();
        LocalTensor<float> twIm = twRe[longDim / 2U];
        LocalTensor<int32_t> inputRe = bufOff1.Get<int32_t>();
        LocalTensor<int32_t> inputIm = inputRe[elements];
        LocalTensor<int32_t> pad = bufOff2.Get<int32_t>();
        LocalTensor<int32_t> output = bufOffIo.Get<int32_t>();

        BuildTwiddle(twRe, twIm, a, b, longDim, inverse);
        if (wide) {
            FillArithI32(inputRe, 0, 8, elements);
        } else {
            BuildTransposeOffsets(inputRe, longDim, smallDim, smallDim, 8);
        }
        Adds(inputIm, inputRe, 4, elements);
        for (uint32_t lane = 0; lane < 8U; ++lane) {
            pad.SetValue(lane, static_cast<int32_t>((lane % smallDim) * longDim * 4U));
        }
        PipeBarrier<PIPE_ALL>();
        for (uint32_t rows = 1U; rows < longDim; rows <<= 1U) {
            Adds(pad[rows * 8U], pad, static_cast<int32_t>(rows * 4U), rows * 8U);
            PipeBarrier<PIPE_V>();
        }

        if (wide) {
            BuildInterleaveOffsets(output, longDim, padded, 32);
        } else {
            const uint32_t firstRows = 4U / smallDim;
            for (uint32_t i = 0; i < 4U; ++i) {
                const uint32_t offset = (i / smallDim) * 8U + i % smallDim;
                output.SetValue(i * 2U, static_cast<int32_t>(offset * 4U));
                output.SetValue(i * 2U + 1U, static_cast<int32_t>((offset + padded) * 4U));
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t rows = firstRows; rows < longDim; rows <<= 1U) {
                const uint32_t count = rows * smallDim * 2U;
                Adds(output[count], output, static_cast<int32_t>(rows * 32U), count);
                PipeBarrier<PIPE_V>();
            }
        }

        LocalTensor<uint32_t> loadRe = inputRe.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> loadIm = inputIm.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> padOffsets = pad.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> store = output.ReinterpretCast<uint32_t>();
        const float invScale = 1.0f / U32ToFloat(elements);

        for (uint32_t batch = blockIdx; batch < B; batch += numCores) {
            const uint64_t offset = static_cast<uint64_t>(batch) * elements * 2ULL;
            DataCopy(b, xGm[offset], elements * 2U);
            PipeBarrier<PIPE_ALL>();
            Gather(a, b, loadRe, 0U, elements);
            Gather(a[padded], b, loadIm, 0U, elements);
            PipeBarrier<PIPE_V>();
            const bool smallInA = StockhamOuterDimRadix4(a, a[padded], b, b[padded],
                twRe, twIm, work, smallDim, longDim, r4Chunk, inverse);
            LocalTensor<float> narrow = smallInA ? a : b;
            LocalTensor<float> lanes = smallInA ? b : a;

            // Repeating each valid lane fills an aligned eight-lane vector.
            Gather(lanes, narrow, padOffsets, 0U, padded);
            Gather(lanes[padded], narrow[padded], padOffsets, 0U, padded);
            PipeBarrier<PIPE_V>();
            const bool longInLanes = StockhamOuterDimRadix4(lanes, lanes[padded], narrow, narrow[padded],
                twRe, twIm, work, longDim, 8U, r4Chunk, inverse, true);
            LocalTensor<float> planar = longInLanes ? lanes : narrow;
            LocalTensor<float> inter = longInLanes ? narrow : lanes;
            if (inverse != 0U) {
                Muls(planar, planar, invScale, 2U * padded);
                PipeBarrier<PIPE_V>();
            }
            if (wide) {
                for (uint32_t d = 0; d < smallDim; ++d) {
                    Gather(inter[d * longDim * 2U], planar, store, d * 4U, longDim * 2U);
                }
            } else {
                Gather(inter, planar, store, 0U, elements * 2U);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(yGm[offset], inter, elements * 2U);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void ProcessMode1() {
        const uint32_t rowElems = tileR1 * M;
        const uint32_t colElems = tileR2 * N;
        const uint32_t rowTiles = N / tileR1;
        const uint32_t colTiles = M / tileR2;
        const bool independentBatch = subMode == 1U;
        const uint32_t firstBatch = independentBatch ? blockIdx : 0U;
        const uint32_t batchStep = independentBatch ? numCores : B;
        const uint32_t batchCount = independentBatch ? 1U : B;
        const uint32_t firstTile = independentBatch ? 0U : blockIdx;
        const uint32_t tileStep = independentBatch ? 1U : numCores;
        const float invScale = 1.0f / U32ToFloat(N * M);

        LocalTensor<float> aAll = bufA.Get<float>();
        LocalTensor<float> bAll = bufB.Get<float>();
        LocalTensor<float> work = bufWork.Get<float>();
        LocalTensor<float> twNRe = bufTwN.Get<float>();
        LocalTensor<float> twNIm = twNRe[AlignUp8(N >> 1U)];
        LocalTensor<float> twMRe = bufTwM.Get<float>();
        LocalTensor<float> twMIm = twMRe[AlignUp8(M >> 1U)];
        BuildTwiddle(twNRe, twNIm, aAll, bAll, N, inverse);
        if (M == N) {
            twMRe = twNRe;
            twMIm = twNIm;
        } else {
            BuildTwiddle(twMRe, twMIm, aAll, bAll, M, inverse);
        }

        LocalTensor<int32_t> offRe = bufOff1.Get<int32_t>();
        LocalTensor<int32_t> offIm = bufOff2.Get<int32_t>();
        LocalTensor<int32_t> offInter = bufOffIo.Get<int32_t>();
        LocalTensor<uint32_t> reOffsets = offRe.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> imOffsets = offIm.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> interOffsets = offInter.ReinterpretCast<uint32_t>();

        const uint16_t columnBlocks = static_cast<uint16_t>(tileR2 / 4U);
        const uint16_t columnGap = static_cast<uint16_t>((M - tileR2) / 4U);
        const DataCopyParams loadColumns{static_cast<uint16_t>(N), columnBlocks, columnGap, 0U};
        const DataCopyParams storeColumns{static_cast<uint16_t>(N), columnBlocks, 0U, columnGap};

        for (uint32_t b0 = firstBatch; b0 < B; b0 += batchStep) {
            BuildTransposeOffsets(offRe, tileR1, M, M, 8);
            Adds(offIm, offRe, 4, rowElems);
            PipeBarrier<PIPE_V>();
            BuildInterleaveOffsets(offInter, M, rowElems, static_cast<int32_t>(tileR1 * 4U));
            for (uint32_t rows = 1U; rows < tileR1; rows <<= 1U) {
                const uint32_t count = rows * M * 2U;
                Adds(offInter[count], offInter, static_cast<int32_t>(rows * 4U), count);
                PipeBarrier<PIPE_V>();
            }

            // Stage 1 leaves the row FFT in the final output's row-major layout.
            for (uint32_t tile = firstTile; tile < batchCount * rowTiles; tile += tileStep) {
                const uint32_t b = b0 + tile / rowTiles;
                const uint32_t row = (tile % rowTiles) * tileR1;
                const uint64_t offset = (static_cast<uint64_t>(b) * N + row) * M * 2ULL;
                DataCopy(bAll, xGm[offset], rowElems * 2U);
                PipeBarrier<PIPE_ALL>();
                Gather(aAll, bAll, reOffsets, 0U, rowElems);
                Gather(aAll[rowElems], bAll, imOffsets, 0U, rowElems);
                PipeBarrier<PIPE_V>();

                const bool inA = StockhamOuterDimRadix4(aAll, aAll[rowElems], bAll, bAll[rowElems],
                    twMRe, twMIm, work, M, tileR1, r4Chunk, inverse, true);
                LocalTensor<float> planar = inA ? aAll : bAll;
                LocalTensor<float> inter = inA ? bAll : aAll;
                Gather(inter, planar, interOffsets, 0U, rowElems * 2U);
                PipeBarrier<PIPE_ALL>();
                DataCopy(yGm[offset], inter, rowElems * 2U);
                PipeBarrier<PIPE_ALL>();
            }

            if (!independentBatch && numCores > 1U) {
                SyncAll<true>();
                PipeBarrier<PIPE_ALL>();
            }

            FillArithI32(offRe, 0, 8, colElems);
            Adds(offIm, offRe, 4, colElems);
            PipeBarrier<PIPE_V>();
            BuildInterleaveOffsets(offInter, colElems, colElems);

            // Each stage-2 tile reads and replaces its own disjoint column band.
            for (uint32_t tile = firstTile; tile < batchCount * colTiles; tile += tileStep) {
                const uint32_t b = b0 + tile / colTiles;
                const uint32_t col = (tile % colTiles) * tileR2;
                const uint64_t offset = (static_cast<uint64_t>(b) * N * M + col) * 2ULL;
                DataCopy(bAll, yGm[offset], loadColumns);
                PipeBarrier<PIPE_ALL>();
                Gather(aAll, bAll, reOffsets, 0U, colElems);
                Gather(aAll[colElems], bAll, imOffsets, 0U, colElems);
                PipeBarrier<PIPE_V>();

                const bool inA = StockhamOuterDimRadix4(aAll, aAll[colElems], bAll, bAll[colElems],
                    twNRe, twNIm, work, N, tileR2, r4Chunk, inverse, true);
                LocalTensor<float> planar = inA ? aAll : bAll;
                LocalTensor<float> inter = inA ? bAll : aAll;
                if (inverse != 0U) {
                    Muls(planar, planar, invScale, colElems * 2U);
                    PipeBarrier<PIPE_V>();
                }
                Gather(inter, planar, interOffsets, 0U, colElems * 2U);
                PipeBarrier<PIPE_ALL>();
                DataCopy(yGm[offset], inter, storeColumns);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

    // =========================================================================
    // Mode 2: General two-stage 2D FFT (handles up to 8192 and huge narrow)
    // =========================================================================
    __aicore__ inline void RunBatchedRowFftRange(
        const GlobalTensor<float> &srcGm,
        const GlobalTensor<float> &dstGm,
        uint64_t srcBaseFloats,
        uint64_t dstBaseFloats,
        uint32_t totalRows,
        uint32_t rowStart,
        uint32_t rowStep,
        uint32_t L,
        bool applyInvScale,
        float invScale) {
        LocalTensor<float> aAll = bufA.Get<float>();
        LocalTensor<float> bAll = bufB.Get<float>();
        LocalTensor<float> twFullAll = bufTwFull.Get<float>();
        LocalTensor<float> twFullRe = twFullAll[0];
        LocalTensor<float> twFullIm = twFullAll[bufCap >> 1U];
        LocalTensor<float> twStageAll = bufTwStage.Get<float>();
        LocalTensor<float> twStageRe = twStageAll[0];
        LocalTensor<float> twStageIm = twStageAll[256];
        LocalTensor<float> tmpBuf = bufWork.Get<float>();
        LocalTensor<int32_t> offAll = bufOff1.Get<int32_t>();
        LocalTensor<int32_t> off0 = offAll[0];
        LocalTensor<int32_t> off1 = offAll[1024];

        BuildTwiddle(twFullRe, twFullIm, aAll, bAll, L, inverse);

        if (L >= 64U) {
            uint32_t q8 = L >> 3U;
            uint32_t colChunk = (q8 < 128U) ? q8 : 128U;
            BuildOffTrans8(off1, q8, colChunk);

            LocalTensor<float> aRe = aAll[0];
            LocalTensor<float> aIm = aAll[L];
            LocalTensor<float> bRe = bAll[0];
            LocalTensor<float> bIm = bAll[L];
            LocalTensor<uint32_t> off0U32 = off0.ReinterpretCast<uint32_t>();

            uint32_t deintChunk = (L < 512U) ? L : 512U;
            uint32_t intChunk = (L < 512U) ? L : 512U;

            for (uint32_t r = rowStart; r < totalRows; r += rowStep) {
                uint64_t rowOff = static_cast<uint64_t>(r) * static_cast<uint64_t>(2U * L);
                DataCopy(bAll, srcGm[srcBaseFloats + rowOff], 2U * L);
                PipeBarrier<PIPE_ALL>();

                FillArithI32(off0, 0, 8, deintChunk);
                for (uint32_t base = 0; base < L; base += deintChunk) {
                    Gather(aRe[base], bAll[base * 2U], off0U32, 0U, deintChunk);
                }
                PipeBarrier<PIPE_V>();
                Adds(off0, off0, 4, deintChunk);
                PipeBarrier<PIPE_V>();
                for (uint32_t base = 0; base < L; base += deintChunk) {
                    Gather(aIm[base], bAll[base * 2U], off0U32, 0U, deintChunk);
                }
                PipeBarrier<PIPE_V>();

                bool inA = Fft1DSingleRowVector(
                    aRe, aIm, bRe, bIm,
                    twFullRe, twFullIm, twStageRe, twStageIm,
                    tmpBuf, off1, off0, L, inverse);

                LocalTensor<float> srcPlanar = inA ? aAll : bAll;
                LocalTensor<float> dstInter = inA ? bAll : aAll;

                if (applyInvScale) {
                    Muls(srcPlanar, srcPlanar, invScale, 2U * L);
                    PipeBarrier<PIPE_V>();
                }
                BuildInterleaveOffsets(off0, intChunk, L);
                for (uint32_t base = 0; base < L; base += intChunk) {
                    Gather(dstInter[base * 2U], srcPlanar[base], off0U32, 0U, intChunk * 2U);
                }
                PipeBarrier<PIPE_ALL>();
                DataCopy(dstGm[dstBaseFloats + rowOff], dstInter, 2U * L);
                PipeBarrier<PIPE_ALL>();
            }
        } else {
            uint32_t rowsPerStep = (L == 2U) ? 2U : 1U;
            uint32_t totalSteps = totalRows / rowsPerStep;
            uint32_t stepFloats = rowsPerStep * L * 2U;

            LocalTensor<float> aRe = aAll[0];
            LocalTensor<float> aIm = aAll[64];
            LocalTensor<float> bRe = bAll[0];
            LocalTensor<float> bIm = bAll[64];
            LocalTensor<float> ioBuf = aAll[128];

            for (uint32_t st = rowStart; st < totalSteps; st += rowStep) {
                uint64_t stepOff = static_cast<uint64_t>(st) * static_cast<uint64_t>(stepFloats);
                DataCopy(ioBuf, srcGm[srcBaseFloats + stepOff], stepFloats);
                PipeBarrier<PIPE_ALL>();

                for (uint32_t rr = 0; rr < rowsPerStep; ++rr) {
                    uint32_t baseF = rr * 2U * L;
                    for (uint32_t i = 0; i < L; ++i) {
                        aRe.SetValue(i, ioBuf.GetValue(baseF + 2U * i));
                        aIm.SetValue(i, ioBuf.GetValue(baseF + 2U * i + 1U));
                    }
                    bool inA = Fft1DSingleRowSmall(aRe, aIm, bRe, bIm, twFullRe, twFullIm, L);
                    LocalTensor<float> outRe = inA ? aRe : bRe;
                    LocalTensor<float> outIm = inA ? aIm : bIm;
                    for (uint32_t i = 0; i < L; ++i) {
                        float rv = outRe.GetValue(i);
                        float iv = outIm.GetValue(i);
                        if (applyInvScale) {
                            rv *= invScale;
                            iv *= invScale;
                        }
                        ioBuf.SetValue(baseF + 2U * i, rv);
                        ioBuf.SetValue(baseF + 2U * i + 1U, iv);
                    }
                }
                PipeBarrier<PIPE_ALL>();
                DataCopy(dstGm[dstBaseFloats + stepOff], ioBuf, stepFloats);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

    __aicore__ inline void TransposeGMRange(
        const GlobalTensor<float> &srcGm,
        const GlobalTensor<float> &dstGm,
        uint64_t srcBaseFloats,
        uint64_t dstBaseFloats,
        uint32_t batchCount,
        uint32_t Rows,
        uint32_t Cols,
        uint32_t tileStart,
        uint32_t tileStep) {
        uint32_t TR = (Rows < 32U) ? Rows : 32U;
        uint32_t TC = (Cols < 32U) ? Cols : 32U;
        uint32_t tileElems = TR * TC;

        LocalTensor<float> aAll = bufA.Get<float>();
        LocalTensor<float> bAll = bufB.Get<float>();
        LocalTensor<int32_t> offInt = bufOff1.Get<int32_t>();
        LocalTensor<int32_t> offTransRe = bufTwFull.Get<int32_t>();
        LocalTensor<uint32_t> offTransReU32 = offTransRe.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> offIntU32 = offInt.ReinterpretCast<uint32_t>();

        uint32_t tilesR = Rows / TR;
        uint32_t tilesC = Cols / TC;
        uint32_t tilesPerBatch = tilesR * tilesC;
        uint32_t totalTiles = batchCount * tilesPerBatch;

        bool useVecTrans = (TR >= 8U && TC >= 8U);
        if (useVecTrans) {
            BuildTransposeOffsets(offTransRe, TR, TC, TC, 8);
            BuildInterleaveOffsets(offInt, tileElems, tileElems);
        }

        for (uint32_t t = tileStart; t < totalTiles; t += tileStep) {
            uint32_t b = t / tilesPerBatch;
            uint32_t rem = t % tilesPerBatch;
            uint32_t r0 = (rem / tilesC) * TR;
            uint32_t c0 = (rem % tilesC) * TC;

            uint64_t srcOff = srcBaseFloats + (static_cast<uint64_t>(b) * Rows * Cols + static_cast<uint64_t>(r0) * Cols + c0) * 2ULL;
            uint64_t dstOff = dstBaseFloats + (static_cast<uint64_t>(b) * Cols * Rows + static_cast<uint64_t>(c0) * Rows + r0) * 2ULL;

            if (TC == Cols) {
                DataCopy(bAll, srcGm[srcOff], 2U * tileElems);
            } else {
                DataCopyParams loadP;
                loadP.blockCount = static_cast<uint16_t>(TR);
                loadP.blockLen = static_cast<uint16_t>(TC >> 2U);
                loadP.srcStride = static_cast<uint16_t>((Cols - TC) >> 2U);
                loadP.dstStride = 0U;
                DataCopy(bAll, srcGm[srcOff], loadP);
            }
            PipeBarrier<PIPE_ALL>();

            if (useVecTrans) {
                Gather(aAll[0], bAll, offTransReU32, 0U, tileElems);
                PipeBarrier<PIPE_V>();
                Adds(offTransRe, offTransRe, 4, tileElems);
                PipeBarrier<PIPE_V>();
                Gather(aAll[tileElems], bAll, offTransReU32, 0U, tileElems);
                PipeBarrier<PIPE_V>();
                Adds(offTransRe, offTransRe, -4, tileElems);
                PipeBarrier<PIPE_V>();
                Gather(bAll, aAll, offIntU32, 0U, 2U * tileElems);
                PipeBarrier<PIPE_ALL>();
            } else {
                for (uint32_t r = 0; r < TR; ++r) {
                    for (uint32_t c = 0; c < TC; ++c) {
                        uint32_t sIdx = (r * TC + c) * 2U;
                        uint32_t dIdx = (c * TR + r) * 2U;
                        aAll.SetValue(dIdx, bAll.GetValue(sIdx));
                        aAll.SetValue(dIdx + 1U, bAll.GetValue(sIdx + 1U));
                    }
                }
                PipeBarrier<PIPE_ALL>();
                DataCopy(bAll, aAll, 2U * tileElems);
                PipeBarrier<PIPE_ALL>();
            }

            if (TR == Rows) {
                DataCopy(dstGm[dstOff], bAll, 2U * tileElems);
            } else {
                DataCopyParams storeP;
                storeP.blockCount = static_cast<uint16_t>(TC);
                storeP.blockLen = static_cast<uint16_t>(TR >> 2U);
                storeP.srcStride = 0U;
                storeP.dstStride = static_cast<uint16_t>((Rows - TR) >> 2U);
                DataCopy(dstGm[dstOff], bAll, storeP);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void ProcessMode2() {
        float invScale = 1.0f / U32ToFloat(N * M);

        if (subMode == 1U) {
            // Per-batch independent: ZERO SyncAll!
            uint64_t sliceFloats = static_cast<uint64_t>(N) * M * 2ULL;
            uint64_t wsBase = static_cast<uint64_t>(blockIdx) * sliceFloats;
            for (uint32_t b = blockIdx; b < B; b += numCores) {
                uint64_t bBase = static_cast<uint64_t>(b) * sliceFloats;
                RunBatchedRowFftRange(xGm, yGm, bBase, bBase, N, 0U, 1U, M, false, 1.0f);
                PipeBarrier<PIPE_ALL>();
                TransposeGMRange(yGm, wsGm, bBase, wsBase, 1U, N, M, 0U, 1U);
                PipeBarrier<PIPE_ALL>();
                RunBatchedRowFftRange(wsGm, wsGm, wsBase, wsBase, M, 0U, 1U, N, (inverse != 0U), invScale);
                PipeBarrier<PIPE_ALL>();
                TransposeGMRange(wsGm, yGm, wsBase, bBase, 1U, M, N, 0U, 1U);
                PipeBarrier<PIPE_ALL>();
            }
            return;
        }

        RunBatchedRowFftRange(xGm, yGm, 0ULL, 0ULL, B * N, blockIdx, numCores, M, false, 1.0f);
        PipeBarrier<PIPE_ALL>();
        if (numCores > 1U) { SyncAll<true>(); PipeBarrier<PIPE_ALL>(); }

        TransposeGMRange(yGm, wsGm, 0ULL, 0ULL, B, N, M, blockIdx, numCores);
        PipeBarrier<PIPE_ALL>();
        if (numCores > 1U) { SyncAll<true>(); PipeBarrier<PIPE_ALL>(); }

        RunBatchedRowFftRange(wsGm, wsGm, 0ULL, 0ULL, B * M, blockIdx, numCores, N, (inverse != 0U), invScale);
        PipeBarrier<PIPE_ALL>();
        if (numCores > 1U) { SyncAll<true>(); PipeBarrier<PIPE_ALL>(); }

        TransposeGMRange(wsGm, yGm, 0ULL, 0ULL, B, M, N, blockIdx, numCores);
        PipeBarrier<PIPE_ALL>();
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> bufA;
    TBuf<TPosition::VECCALC> bufB;
    TBuf<TPosition::VECCALC> bufWork;
    TBuf<TPosition::VECCALC> bufTwN;
    TBuf<TPosition::VECCALC> bufTwM;
    TBuf<TPosition::VECCALC> bufTwFull;
    TBuf<TPosition::VECCALC> bufTwStage;
    TBuf<TPosition::VECCALC> bufOff1;
    TBuf<TPosition::VECCALC> bufOff2;
    TBuf<TPosition::VECCALC> bufOffIo;

    GlobalTensor<float> xGm;
    GlobalTensor<float> yGm;
    GlobalTensor<float> wsGm;

    uint32_t B{0};
    uint32_t N{0};
    uint32_t M{0};
    uint32_t inverse{0};
    uint32_t subMode{0};
    uint32_t tileR1{0};
    uint32_t tileR2{0};
    uint32_t numCores{1};
    uint32_t blockIdx{0};
    uint32_t bufCap{1024};
    uint32_t r4Chunk{512};
    bool shortPlane{false};
    bool batchDifPlane{false};
};

template <uint32_t Key>
__global__ __aicore__ void fourier_transform2_d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(FourierTransform2DTilingData);
    if constexpr (Key == 0U) {
        RunTinyForward2x2(x, y);
    } else if constexpr (Key == 9U) {
        RunTinyVectorPlane(x, y);
    } else if constexpr (Key == 8U) {
        NativeInversePair4x16::Run(x, y);
    } else if constexpr (Key == 16U) {
        GET_TILING_DATA_WITH_STRUCT(FourierTransform2DTilingData, tiling_data, tiling);
        // The shared routine expects mixed core pairs and doubles this count.
        tiling_data.numCores /= 2U;
        if (tiling_data.N == 512U) {
            MixGroupF::Run512x2048InvH(x, y, tiling_data);
        } else {
            MixGroupF::Run1024x2048InvH(x, y, tiling_data);
        }
    } else if constexpr (Key == 15U) {
        GET_TILING_DATA_WITH_STRUCT(FourierTransform2DTilingData, tiling_data, tiling);
        if (tiling_data.subMode == 19U) {
            CoExec128Inv::Run(x, y, tiling_data);
        } else if (tiling_data.subMode == 18U) {
            MixGroupF::Run1024x2048InvH(x, y, tiling_data);
        } else {
            MixGroupF::Run(x, y, tiling_data);
        }
    } else if constexpr (Key >= 10U && Key <= 13U) {
        if ASCEND_IS_AIC {
            if constexpr (Key == 10U) {
                PureAicSmall::Inverse16HalfColumns(x, y);
            } else if constexpr (Key == 11U) {
                PureAicSmall::Forward32(x, y);
            } else if constexpr (Key == 12U) {
                PureAicDft::RunSingleTile<128>(x, y);
            } else {
                PureAicDft::RunSingleTile<64>(x, y);
            }
        }
    } else if constexpr (Key == 14U) {
        LargeOwnerFFT::Run(x, y);
    } else {
        GET_TILING_DATA_WITH_STRUCT(FourierTransform2DTilingData, tiling_data, tiling);
        if constexpr (Key == 1U) {
            RunSmallPlane(x, y, tiling_data);
        } else if constexpr (Key == 7U) {
            if (tiling_data.N == 4U) {
                PureAicSmall::Inverse<4, 32>(x, y);
            } else if (tiling_data.N == 16U) {
                PureAicSmall::Inverse<16, 64>(x, y);
            } else {
                RunPureAicDft(x, y, tiling_data);
            }
        } else if constexpr (Key == 5U) {
            RunMidPlane128(x, y, tiling_data);
        } else if constexpr (Key == 6U) {
            RunLargePlane256x512(x, y, &tiling_data);
        } else if constexpr (Key == 4U) {
            LargeBandFFT::Run(x, y, tiling_data);
        } else {
            KernelFourierTransform2D<Key> op;
            op.Init(x, y, workspace, tiling_data);
            op.Process();
        }
    }
}
