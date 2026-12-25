#include <type_traits>

#define K_MAX_SHAPE_DIM 0
#include "kernel_operator.h"
#include "cylinder_query_tiling.h"
#include "tiling_key_cylinder_query.h"

#ifndef DTYPE_XYZ
#define DTYPE_XYZ float
#endif

namespace {
constexpr uint32_t kRowsPerBurst = 16;

__aicore__ constexpr uint32_t AlignUp(uint32_t value, uint32_t alignment) {
    return (value + alignment - 1U) & ~(alignment - 1U);
}

__aicore__ constexpr uint32_t BankSlice(uint32_t offset, uint32_t slice) {

    const uint32_t repeat = AlignUp(offset, 256U) / 256U;
    return (repeat + (slice + 6U - repeat % 6U) % 6U) * 256U;
}

template <uint32_t Capacity, uint32_t IndexCapacity = Capacity,
          uint32_t CompactRows = (Capacity == 2048U ? 4U : Capacity == 1024U ? 16U : 8U),
          uint32_t CompactStride = IndexCapacity + 64U>
struct Buffers {
    static constexpr uint32_t points = Capacity;
    static constexpr uint32_t plane = Capacity * sizeof(float);

    static constexpr uint32_t dx = BankSlice(0, 3);
    static constexpr uint32_t dy = BankSlice(dx + plane, 5);
    static constexpr uint32_t dz = BankSlice(dy + plane, 1);
    static constexpr uint32_t x = BankSlice(dz + plane, 0);
    static constexpr uint32_t y = BankSlice(x + plane, 2);
    static constexpr uint32_t z = BankSlice(y + plane, 4);

    static constexpr uint32_t xl = BankSlice(z + plane, 0);
    static constexpr uint32_t yl = BankSlice(xl + plane, 2);
    static constexpr uint32_t zl = BankSlice(yl + plane, 4);

    static constexpr uint32_t xyzMask = AlignUp(zl + plane, 256U);
    static constexpr uint32_t xyzMaskBytes = ((Capacity * 3U / 8U + 64U + 95U) / 96U) * 96U;
    static constexpr uint32_t sequence = AlignUp(xyzMask + xyzMaskBytes, 256U);

    static constexpr uint32_t maskBytes = 288;
    static constexpr uint32_t sequenceBytes = (Capacity > IndexCapacity ? Capacity : IndexCapacity) * sizeof(int32_t);
    static constexpr uint32_t masks = AlignUp(sequence + sequenceBytes + 256U, 256U);
    static constexpr uint32_t query = AlignUp(masks + 4U * maskBytes, 256U);
    static constexpr uint32_t rotation = query + kRowsPerBurst * 3U * sizeof(float);
    static constexpr uint32_t compact = AlignUp(rotation + kRowsPerBurst * 9U * sizeof(float), 256U);

    static constexpr uint32_t compactRows = CompactRows;
    static constexpr uint32_t compactStride = CompactStride;
    static constexpr uint32_t broadcast = compact + compactRows * compactStride * sizeof(int32_t);
    static constexpr uint32_t output = AlignUp(broadcast + compactRows * 256U, 256U);
    static constexpr uint32_t savedMasks = output + kRowsPerBurst * 64U * sizeof(int32_t);
    static_assert(dz + plane >= Capacity * 3U * sizeof(float));
    static_assert(output + kRowsPerBurst * 64U * sizeof(int32_t) <= 192U * 1024U);
};

struct Wide512Ub {
    static constexpr uint32_t kPlane = 7U * 512U * sizeof(float);
    static constexpr uint32_t dx = BankSlice(0, 3);
    static constexpr uint32_t dy = BankSlice(dx + kPlane, 5);
    static constexpr uint32_t dz = BankSlice(dy + kPlane, 1);
    static constexpr uint32_t xl = BankSlice(dz + kPlane, 0);
    static constexpr uint32_t yl = BankSlice(xl + kPlane, 2);
    static constexpr uint32_t zl = BankSlice(yl + kPlane, 4);
    static constexpr uint32_t endWork = AlignUp(zl + kPlane, 256U);

    static constexpr uint32_t x = BankSlice(endWork, 0);
    static constexpr uint32_t y = BankSlice(x + 2048U, 2);
    static constexpr uint32_t z = BankSlice(y + 2048U, 4);

    static constexpr uint32_t raw0 = BankSlice(z + 2048U, 3);
    static constexpr uint32_t raw1 = BankSlice(raw0 + 6144U, 3);

    static constexpr uint32_t xyzMask = AlignUp(raw1 + 6144U, 256U);
    static constexpr uint32_t queryRaw = xyzMask + 512U;
    static constexpr uint32_t rotRaw = queryRaw + 256U;
    static constexpr uint32_t queryF = rotRaw + 768U;
    static constexpr uint32_t rotF = queryF + 256U;

    static constexpr uint32_t hMask = AlignUp(rotF + 768U, 256U);
    static constexpr uint32_t rMask = hMask + 512U;

    static constexpr uint32_t kMaskStride = 160U;
    static constexpr uint32_t savedMasks = AlignUp(rMask + 512U, 256U);

    static constexpr uint32_t sequence = AlignUp(savedMasks + 13U * kMaskStride, 256U);
    static constexpr uint32_t kCompactStride = 1088U;
    static constexpr uint32_t compact = AlignUp(sequence + 4608U, 256U);
    static constexpr uint32_t broadcast = compact + 13U * kCompactStride * sizeof(int32_t);
    static constexpr uint32_t output = AlignUp(broadcast + 13U * 256U, 256U);
    static constexpr uint32_t gatherOff = AlignUp(output + 4096U, 256U);
    static constexpr uint32_t kthVals = gatherOff + 256U;
    static constexpr uint32_t pendingBits = kthVals + 256U;
    static_assert(pendingBits + 256U <= 192U * 1024U);
};

template <typename T>
__aicore__ inline __ubuf__ T *Ub(uint32_t offset) {
    return reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(offset));
}

template <AscendC::HardEvent event>
__aicore__ inline void Fence() {
    AscendC::SetFlag<event>(EVENT_ID0);
    AscendC::WaitFlag<event>(EVENT_ID0);
}

__aicore__ inline uint64_t LowBits(uint32_t count) {
    return count >= 64U ? ~0ULL : (1ULL << count) - 1ULL;
}

__aicore__ constexpr uint32_t Min(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

__aicore__ inline void LaneMask(uint32_t lanes) {
    set_vector_mask(lanes > 64U ? LowBits(lanes - 64U) : 0ULL, LowBits(lanes));
}

template <typename In>
__aicore__ inline void Load(uint32_t offset, __gm__ In *src, uint32_t elems) {
    const uint32_t bytes = elems * sizeof(In);
    __ubuf__ void *dst = Ub<uint8_t>(offset);
    if constexpr (std::is_same_v<In, half>) {
        copy_gm_to_ubuf_align_b16(dst, src, 0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(dst, src, 0, 1, bytes, 0, 0, 0, 0);
    }
}

template <uint32_t Elements, typename In>
__aicore__ inline void LoadFixed(uint32_t offset, __gm__ In *src) {
    constexpr uint32_t bytes = Elements * sizeof(In);
    if constexpr (bytes % 32U == 0) {
        copy_gm_to_ubuf(Ub<In>(offset), src, 0, 1, bytes / 32U, 0, 0);
    } else if constexpr (std::is_same_v<In, half>) {
        copy_gm_to_ubuf_align_b16(Ub<In>(offset), src, 0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(Ub<In>(offset), src, 0, 1, bytes, 0, 0, 0, 0);
    }
}

__aicore__ inline void Store(__gm__ int32_t *dst, __ubuf__ int32_t *src, uint32_t rows, uint32_t width) {
    if (((width | (reinterpret_cast<uintptr_t>(dst) >> 2U)) & 7U) == 0U) {
        copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>(rows * width / 8U), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dst, src, 0, static_cast<uint16_t>(rows), width * sizeof(int32_t), 0, 0, 0, 0);
    }
}

template <class L, bool Sentinel, uint32_t CoordinateLimit = L::points>
__aicore__ inline void InitVectors(uint32_t points) {
    constexpr uint64_t masks[] = {0x9249249249249249ULL, 0x4924924924924924ULL, 0x2492492492492492ULL};
    auto xyzMask = Ub<uint64_t>(L::xyzMask);
    auto pairs = Ub<uint64_t>(L::sequence);
    #pragma unroll
    for (uint32_t i = 0; i < 12U; ++i) {
        xyzMask[i] = masks[i % 3U];
    }
    #pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) {
        pairs[i] = (static_cast<uint64_t>(2U * i + 1U) << 32U) | (2U * i);
    }
    const uint32_t aligned = AlignUp(points, 64U);
    if constexpr (Sentinel) {
        Ub<uint64_t>(L::masks)[aligned / 64U] = ~0ULL;
    }

    Fence<AscendC::HardEvent::S_V>();
    AscendC::SetMaskNorm();
    auto sequence = Ub<int32_t>(L::sequence);
    auto xyzPattern = Ub<int32_t>(L::xyzMask);
    set_vector_mask(0ULL, LowBits(24U));
    const uint32_t maskBytes = Min(points, CoordinateLimit) * 3U / 8U + 64U;
    const uint8_t copies = static_cast<uint8_t>((maskBytes + 95U) / 96U - 1U);
    if (copies != 0) vadds(xyzPattern + 24U, xyzPattern, 0, copies, 1, 1, 3, 0);
    set_vector_mask(0ULL, LowBits(16U));
    vadds(sequence + 16U, sequence, 16, 1, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, LowBits(32U));
    vadds(sequence + 32U, sequence, 32, 1, 1, 1, 8, 8);
    set_vector_mask(~0ULL, ~0ULL);
    for (uint32_t span = 64U; span < aligned; span *= 2U) {
        AscendC::PipeBarrier<PIPE_V>();
        const uint8_t repeats = static_cast<uint8_t>(Min(span, aligned - span) / 64U);
        vadds(sequence + span, sequence, static_cast<int32_t>(span), repeats, 1, 1, 8, 8);
    }
    if constexpr (Sentinel) {
        AscendC::PipeBarrier<PIPE_V>();
        if (points != aligned) {
            set_vector_mask(0ULL, ~LowBits(points % 64U));
            vector_dup(sequence + aligned - 64U, 0, 1, 1, 1, 8, 0);
            set_vector_mask(~0ULL, ~0ULL);
        }
        vector_dup(sequence + aligned, 0, 1, 1, 1, 8, 0);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

template <class L, typename In>
__aicore__ inline void Deinterleave(uint32_t count, uint32_t inputOffset = 0, uint32_t dstPointOff = 0) {
    AscendC::SetMaskCount();
    set_vector_mask(0ULL, count * 3U);
    if constexpr (std::is_same_v<In, half>) {
        auto src = Ub<uint16_t>(inputOffset);
        vreducev2(Ub<uint16_t>(L::xl), src, Ub<uint16_t>(L::xyzMask), 1, 1, 0, 8, 1);
        vreducev2(Ub<uint16_t>(L::yl), src, Ub<uint16_t>(L::xyzMask + 64U), 1, 1, 0, 8, 1);
        vreducev2(Ub<uint16_t>(L::zl), src, Ub<uint16_t>(L::xyzMask + 32U), 1, 1, 0, 8, 1);
        AscendC::SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
        AscendC::PipeBarrier<PIPE_V>();
        const uint8_t reps = static_cast<uint8_t>((count + 63U) / 64U);
        vconv_f162f32(Ub<float>(L::x) + dstPointOff, Ub<half>(L::xl), reps, 1, 1, 8, 4);
        vconv_f162f32(Ub<float>(L::y) + dstPointOff, Ub<half>(L::yl), reps, 1, 1, 8, 4);
        vconv_f162f32(Ub<float>(L::z) + dstPointOff, Ub<half>(L::zl), reps, 1, 1, 8, 4);
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        auto src = Ub<uint32_t>(inputOffset);
        vreducev2(Ub<uint32_t>(L::x) + dstPointOff, src, Ub<uint32_t>(L::xyzMask), 1, 1, 0, 8, 1);
        vreducev2(Ub<uint32_t>(L::y) + dstPointOff, src, Ub<uint32_t>(L::xyzMask + 64U), 1, 1, 0, 8, 1);
        vreducev2(Ub<uint32_t>(L::z) + dstPointOff, src, Ub<uint32_t>(L::xyzMask + 32U), 1, 1, 0, 8, 1);
        AscendC::SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
        AscendC::PipeBarrier<PIPE_V>();
    }
}

template <class L, bool SymHeight = true>
__aicore__ inline void FinishVaxpyMask(uint8_t reps, float radiusSq, float hmin, float hmax,
                                       __ubuf__ uint16_t *hitMask) {
    auto dx = Ub<float>(L::dx), dy = Ub<float>(L::dy);
    auto xl = Ub<float>(L::xl), yl = Ub<float>(L::yl), zl = Ub<float>(L::zl);
    auto low = Ub<uint8_t>(L::masks + L::maskBytes);
    auto high = Ub<uint8_t>(L::masks + 2U * L::maskBytes);
    auto radial = Ub<uint8_t>(L::masks + 3U * L::maskBytes);

    if constexpr (SymHeight) {
        if (reps >= 8U) {
            auto dz = Ub<float>(L::dz);
            vmul(dx, yl, yl, reps, 1, 1, 1, 8, 8, 8);
            vmul(dy, zl, zl, reps, 1, 1, 1, 8, 8, 8);
            vabs(dz, xl, reps, 1, 1, 8, 8);
            vadd(zl, dy, dx, reps, 1, 1, 1, 8, 8, 8);
            vcmpvs_lt(low, dz, hmax, reps, 1, 1, 8, 8);
            vcmpvs_lt(radial, zl, radiusSq, reps, 1, 1, 8, 8);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            vmul(dx, yl, yl, reps, 1, 1, 1, 8, 8, 8);
            vabs(dy, xl, reps, 1, 1, 8, 8);
            AscendC::PipeBarrier<PIPE_V>();
            vmla(dx, zl, zl, reps, 1, 1, 1, 8, 8, 8);
            vcmpvs_lt(low, dy, hmax, reps, 1, 1, 8, 8);
            AscendC::PipeBarrier<PIPE_V>();
            vcmpvs_lt(radial, dx, radiusSq, reps, 1, 1, 8, 8);
            AscendC::PipeBarrier<PIPE_V>();
        }
    } else {
        vmul(dx, yl, yl, reps, 1, 1, 1, 8, 8, 8);
        vcmpvs_gt(low, xl, hmin, reps, 1, 1, 8, 8);
        vcmpvs_lt(high, xl, hmax, reps, 1, 1, 8, 8);
        if (reps < 12U) AscendC::PipeBarrier<PIPE_V>();
        vmla(dx, zl, zl, reps, 1, 1, 1, 8, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        vcmpvs_lt(radial, dx, radiusSq, reps, 1, 1, 8, 8);
        const uint8_t vReps = static_cast<uint8_t>((4U * reps + 127U) / 128U);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(low), reinterpret_cast<__ubuf__ uint16_t *>(low),
             reinterpret_cast<__ubuf__ uint16_t *>(high), vReps, 1, 1, 1, 8, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }
    const uint32_t maskElems = 4U * reps;
    if (maskElems <= 128U) {
        LaneMask(maskElems);
        vand(hitMask, reinterpret_cast<__ubuf__ uint16_t *>(low),
             reinterpret_cast<__ubuf__ uint16_t *>(radial), 1, 1, 1, 1, 8, 8, 8);
        set_vector_mask(~0ULL, ~0ULL);
    } else {
        const uint8_t vReps = static_cast<uint8_t>((maskElems + 127U) / 128U);
        vand(hitMask, reinterpret_cast<__ubuf__ uint16_t *>(low),
             reinterpret_cast<__ubuf__ uint16_t *>(radial), vReps, 1, 1, 1, 8, 8, 8);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

template <class L, typename In, bool FastSym = true>
__aicore__ inline void CylinderMaskAt(const __ubuf__ In *q, const __ubuf__ In *r, uint8_t reps, float radiusSq,
                                      float hmin, float hmax, __ubuf__ uint16_t *hitMask = Ub<uint16_t>(L::masks),
                                      uint32_t pointStart = 0) {
    float q0 = -static_cast<float>(q[0]), q1 = -static_cast<float>(q[1]), q2 = -static_cast<float>(q[2]);
    float r0 = static_cast<float>(r[0]), r1 = static_cast<float>(r[1]), r2 = static_cast<float>(r[2]);
    float r3 = static_cast<float>(r[3]), r4 = static_cast<float>(r[4]), r5 = static_cast<float>(r[5]);
    float r6 = static_cast<float>(r[6]), r7 = static_cast<float>(r[7]), r8 = static_cast<float>(r[8]);

    auto dx = Ub<float>(L::dx), dy = Ub<float>(L::dy), dz = Ub<float>(L::dz);
    auto xl = Ub<float>(L::xl), yl = Ub<float>(L::yl), zl = Ub<float>(L::zl);
    vadds(dx, Ub<float>(L::x) + pointStart, q0, reps, 1, 1, 8, 8);
    vadds(dy, Ub<float>(L::y) + pointStart, q1, reps, 1, 1, 8, 8);
    vadds(dz, Ub<float>(L::z) + pointStart, q2, reps, 1, 1, 8, 8);
    if (reps < 8U) AscendC::PipeBarrier<PIPE_V>();
    vmuls(yl, dx, r1, reps, 1, 1, 8, 8);
    vmuls(zl, dx, r2, reps, 1, 1, 8, 8);
    vmuls(xl, dx, r0, reps, 1, 1, 8, 8);
    if (reps < 8U) AscendC::PipeBarrier<PIPE_V>();
    vaxpy(yl, dy, r4, reps, 1, 1, 8, 8);
    vaxpy(zl, dy, r5, reps, 1, 1, 8, 8);
    vaxpy(xl, dy, r3, reps, 1, 1, 8, 8);
    if (reps < 8U) AscendC::PipeBarrier<PIPE_V>();
    vaxpy(yl, dz, r7, reps, 1, 1, 8, 8);
    vaxpy(zl, dz, r8, reps, 1, 1, 8, 8);
    vaxpy(xl, dz, r6, reps, 1, 1, 8, 8);
    if (reps < 8U) AscendC::PipeBarrier<PIPE_V>();
    FinishVaxpyMask<L, FastSym>(reps, radiusSq, hmin, hmax, hitMask);
}

template <class L, typename In, bool FastSym = true>
__aicore__ inline void CylinderMask(uint32_t queryRow, uint8_t reps, float radiusSq, float hmin, float hmax,
                                    __ubuf__ uint16_t *hitMask = Ub<uint16_t>(L::masks), uint32_t pointStart = 0) {
    CylinderMaskAt<L, In, FastSym>(Ub<In>(L::query) + queryRow * 3U, Ub<In>(L::rotation) + queryRow * 9U, reps,
                                   radiusSq, hmin, hmax, hitMask, pointStart);
}

template <class L>
__aicore__ inline void Compact(__ubuf__ int32_t *dst, uint32_t extent,
                               __ubuf__ uint32_t *mask = Ub<uint32_t>(L::masks)) {
    AscendC::SetMaskCount();
    set_vector_mask(0ULL, extent);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(dst), Ub<uint32_t>(L::sequence),
              mask, 1, 1, 0, 8, 1);
    AscendC::SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
}

template <class L>
__aicore__ inline void PadRows(uint32_t rows, uint32_t k, __ubuf__ int32_t *out) {
    AscendC::PipeBarrier<PIPE_V>();
    auto hits = Ub<int32_t>(L::compact);
    auto first = Ub<int32_t>(L::broadcast);
    for (uint32_t row = 0; row < rows; ++row) {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(first + row * 64U),
              reinterpret_cast<__ubuf__ uint32_t *>(hits + row * L::compactStride), 1, 8, 1);
    }
    AscendC::PipeBarrier<PIPE_V>();
    const uint32_t rowStride = AlignUp(k, 8U);
    set_vector_mask(0ULL, LowBits(k));
    if constexpr (L::compactStride / 8U <= 255U) {
        vmax(out, hits, first, rows, 1, 1, 0, rowStride / 8U, L::compactStride / 8U, 8);
    } else {
        for (uint32_t row = 0; row < rows; ++row) {
            vmax(out + row * rowStride, hits + row * L::compactStride, first + row * 64U,
                 1, 1, 1, 0, 8, 8, 0);
        }
    }
    set_vector_mask(~0ULL, ~0ULL);
}

template <class L, typename In>
__aicore__ inline bool WithinCylinder(const CylinderQueryLimits &limits) {
    constexpr float coordinateBound = 1.0f / 128.0f;
    constexpr float axisBound = 6.0f * coordinateBound;
    vcmpvs_ge(Ub<uint8_t>(L::zl), Ub<In>(0), static_cast<In>(-coordinateBound), 1, 1, 1, 8, 8);
    vcmpvs_le(Ub<uint8_t>(L::zl + 32U), Ub<In>(0), static_cast<In>(coordinateBound), 1, 1, 1, 8, 8);
    vcmpvs_ge(Ub<uint8_t>(L::zl + 64U), Ub<In>(L::rotation), static_cast<In>(-1.0f), 1, 1, 1, 8, 8);
    vcmpvs_le(Ub<uint8_t>(L::zl + 96U), Ub<In>(L::rotation), static_cast<In>(1.0f), 1, 1, 1, 8, 8);
    Fence<AscendC::HardEvent::V_S>();
    constexpr uint64_t xyzBits = (1ULL << 60) - 1, rotBits = (1ULL << 36) - 1;
    const uint64_t xyzMask = (*Ub<uint64_t>(L::zl)) & (*Ub<uint64_t>(L::zl + 32U));
    const uint64_t rotMask = (*Ub<uint64_t>(L::zl + 64U)) & (*Ub<uint64_t>(L::zl + 96U));
    return (xyzMask & xyzBits) == xyzBits && (rotMask & rotBits) == rotBits &&
           -axisBound > limits.hmin && axisBound < limits.hmax && 2.0f * axisBound * axisBound < limits.radiusSq;
}

template <class L, uint32_t N>
__aicore__ inline void InitTinyAxes() {
    constexpr uint64_t a = 0x9249249249249249ULL;
    constexpr uint64_t b = 0x4924924924924924ULL;
    constexpr uint64_t c = 0x2492492492492492ULL;
    auto axes = Ub<uint64_t>(L::xyzMask);
    axes[0] = a;
    axes[1] = b;
    axes[4] = b;
    axes[5] = c;
    axes[8] = c;
    axes[9] = a;
    if constexpr (N >= 64) {
        axes[2] = c;
        axes[6] = a;
        axes[10] = b;
    }
    if constexpr (N == 128) {
        axes[3] = a;
        axes[7] = b;
        axes[11] = c;
        axes[12] = a;
        axes[13] = b;
    }
}

template <class L, uint32_t N, uint32_t Rows>
__aicore__ inline void PackedVmlaMask(uint32_t brcQ, uint32_t brcR, float radiusSq, float hmin, float hmax,
                                      uint32_t liveRows = Rows) {
    constexpr bool needBar = (N * Rows / 64U) < 8U;
    LaneMask(Min(N, 64U));
    #pragma unroll
    for (uint32_t offset = 0; offset < N; offset += 64U) {
        vsub(Ub<float>(L::dx) + offset, Ub<float>(L::x) + offset, Ub<float>(brcQ + 0U), liveRows, 1, 1, 0, N / 8U, 0, 3);
        vsub(Ub<float>(L::dy) + offset, Ub<float>(L::y) + offset, Ub<float>(brcQ + 32U), liveRows, 1, 1, 0, N / 8U, 0, 3);
        vsub(Ub<float>(L::dz) + offset, Ub<float>(L::z) + offset, Ub<float>(brcQ + 64U), liveRows, 1, 1, 0, N / 8U, 0, 3);
    }
    if constexpr (needBar) AscendC::PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t offset = 0; offset < N; offset += 64U) {
        vmul(Ub<float>(L::yl) + offset, Ub<float>(L::dx) + offset, Ub<float>(brcR + 32U), liveRows, 1, 1, 0, N / 8U, N / 8U, 9);
        vmul(Ub<float>(L::zl) + offset, Ub<float>(L::dx) + offset, Ub<float>(brcR + 64U), liveRows, 1, 1, 0, N / 8U, N / 8U, 9);
        vmul(Ub<float>(L::xl) + offset, Ub<float>(L::dx) + offset, Ub<float>(brcR + 0U), liveRows, 1, 1, 0, N / 8U, N / 8U, 9);
    }
    if constexpr (needBar) AscendC::PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t offset = 0; offset < N; offset += 64U) {
        vmla(Ub<float>(L::yl) + offset, Ub<float>(L::dy) + offset, Ub<float>(brcR + 128U), liveRows, 1, 1, 0, N / 8U, N / 8U, 9);
        vmla(Ub<float>(L::zl) + offset, Ub<float>(L::dy) + offset, Ub<float>(brcR + 160U), liveRows, 1, 1, 0, N / 8U, N / 8U, 9);
        vmla(Ub<float>(L::xl) + offset, Ub<float>(L::dy) + offset, Ub<float>(brcR + 96U), liveRows, 1, 1, 0, N / 8U, N / 8U, 9);
    }
    if constexpr (needBar) AscendC::PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t offset = 0; offset < N; offset += 64U) {
        vmla(Ub<float>(L::yl) + offset, Ub<float>(L::dz) + offset, Ub<float>(brcR + 224U), liveRows, 1, 1, 0, N / 8U, N / 8U, 9);
        vmla(Ub<float>(L::zl) + offset, Ub<float>(L::dz) + offset, Ub<float>(brcR + 256U), liveRows, 1, 1, 0, N / 8U, N / 8U, 9);
        vmla(Ub<float>(L::xl) + offset, Ub<float>(L::dz) + offset, Ub<float>(brcR + 192U), liveRows, 1, 1, 0, N / 8U, N / 8U, 9);
    }
    set_vector_mask(~0ULL, ~0ULL);
    if constexpr (needBar) AscendC::PipeBarrier<PIPE_V>();
    const uint8_t reps = static_cast<uint8_t>((N * liveRows) / 64U);
    FinishVaxpyMask<L>(reps, radiusSq, hmin, hmax, Ub<uint16_t>(L::masks));
}

template <class L, typename In, uint32_t Rows>
__aicore__ inline void PackedTinyFallback(__gm__ int32_t *idx, const CylinderQueryLimits &limits) {
    constexpr uint32_t N = 16U, K = 16U;
    constexpr uint32_t brcQ = L::output + 4096U;
    constexpr uint32_t centerLanes = AlignUp(Rows * 3U, 16U);
    constexpr uint32_t brcR = brcQ + centerLanes * 32U;
    constexpr uint32_t rowMasks = brcR + 1536U;
    constexpr bool fp16 = std::is_same_v<In, half>;
    constexpr uint32_t queryInput = 3U * N * sizeof(In);
    constexpr uint32_t qFloat = fp16 ? L::compact : queryInput;
    constexpr uint32_t rFloat = fp16 ? L::compact + 256U : L::rotation;

    auto seed = Ub<uint64_t>(L::sequence);
    #pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) {
        seed[i] = (static_cast<uint64_t>(2U * i + 1U) << 32U) | (2U * i);
    }
    InitTinyAxes<L, N>();
    Fence<AscendC::HardEvent::S_V>();
    vector_dup(Ub<int32_t>(L::sequence) + N, 0, 1, 1, 1, 8, 0);
    auto q = Ub<float>(qFloat);
    auto r = Ub<float>(rFloat);
    if constexpr (fp16) {
        vconv_f162f32(Ub<float>(L::xl), Ub<half>(0), (3U * N + 63U) / 64U, 1, 1, 8, 4);
        vconv_f162f32(q, Ub<half>(queryInput), 1, 1, 1, 8, 4);
        vconv_f162f32(r, Ub<half>(L::rotation), 1, 1, 1, 8, 4);
        AscendC::PipeBarrier<PIPE_V>();
    }
    vbrcb(Ub<uint32_t>(brcQ), reinterpret_cast<__ubuf__ uint32_t *>(q), 1, 8, (Rows * 3U + 7U) / 8U);
    vbrcb(Ub<uint32_t>(brcR), reinterpret_cast<__ubuf__ uint32_t *>(r), 1, 8, (Rows * 9U + 7U) / 8U);
    Deinterleave<L, float>(N, fp16 ? L::xl : 0U);
    PackedVmlaMask<L, N, Rows>(brcQ, brcR, limits.radiusSq, limits.hmin, limits.hmax);

    Fence<AscendC::HardEvent::V_S>();
    const uint64_t bits = *Ub<uint64_t>(L::masks);
    if (bits == ~0ULL) return;
    Fence<AscendC::HardEvent::MTE3_V>();
    auto expanded = Ub<uint32_t>(rowMasks);
    #pragma unroll
    for (uint32_t j = 0; j < Rows; ++j) {
        expanded[j * 8U] = static_cast<uint32_t>((bits >> (16U * j)) & 0xffffU) | 0xffff0000U;
    }
    Fence<AscendC::HardEvent::S_V>();
    AscendC::SetMaskCount();
    set_vector_mask(0ULL, 2U * N);
    #pragma unroll
    for (uint32_t j = 0; j < Rows; ++j) {
        vreducev2(Ub<uint32_t>(L::compact) + j * L::compactStride, Ub<uint32_t>(L::sequence),
                  expanded + j * 8U, 1, 1, 0, 8, 1);
    }
    AscendC::SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    PadRows<L>(Rows, K, Ub<int32_t>(L::output));
    Fence<AscendC::HardEvent::V_MTE3>();
    Store(idx, Ub<int32_t>(L::output), Rows, K);
}

template <class L, typename In, uint32_t N, uint32_t K, uint32_t Rows, bool ClampedDma>
__aicore__ inline void PackedSmallRows(__gm__ int32_t *idx, const CylinderQueryLimits &limits,
                                       uint32_t qPad, uint32_t rPad) {
    static_assert((N == 16 || N == 32 || N == 64 || N == 128) && Rows * N <= L::points && (Rows <= 4 || (N >= 64 && Rows == 8)));
    if constexpr (N == 16) {
        auto out64 = Ub<uint64_t>(L::output);
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0; r < Rows; ++r) {
            #pragma unroll
            for (uint32_t i = 0; i < 8U; ++i) {
                out64[r * 8U + i] = (static_cast<uint64_t>(2U * i + 1U) << 32U) | (2U * i);
            }
        }
        Fence<AscendC::HardEvent::S_MTE3>();
        copy_ubuf_to_gm(idx, Ub<int32_t>(L::output), 0, 1, Rows * K / 8U, 0, 0);
        AscendC::SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        if (__builtin_expect(WithinCylinder<L, In>(limits), 1)) return;
        PackedTinyFallback<L, In, Rows>(idx, limits);
        return;
    }

    constexpr uint32_t brcQ = L::output + 4096U;
    constexpr uint32_t centerLanes = AlignUp(Rows * 3U, 16U);
    constexpr uint32_t brcR = brcQ + centerLanes * 32U;
    constexpr uint32_t rowMasks = brcR + (Rows == 8 ? 2560U : 1536U);
    constexpr uint32_t maskOffsets = rowMasks + (Rows == 8 ? 512U : 256U);
    static_assert(maskOffsets + 256U <= 192U * 1024U);

    if constexpr (K == 4 || (N == 64 && K == 8)) {

        InitTinyAxes<L, N>();
        Fence<AscendC::HardEvent::S_V>();
        AscendC::SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    } else {

        auto mo64 = Ub<uint64_t>(maskOffsets);
        #pragma unroll
        for (uint32_t j = 0; j < Rows; ++j) {
            mo64[j * 4U + 0U] = (static_cast<uint64_t>(j * 16U + 4U) << 32U) | (j * 16U + 0U);
            mo64[j * 4U + 1U] = (static_cast<uint64_t>(j * 16U + 12U) << 32U) | (j * 16U + 8U);
        }
        InitTinyAxes<L, N>();
        auto seed = Ub<uint64_t>(L::sequence);
        #pragma unroll
        for (uint32_t i = 0; i < 8U; ++i) {
            seed[i] = (static_cast<uint64_t>(2U * i + 1U) << 32U) | (2U * i);
        }
        Fence<AscendC::HardEvent::S_V>();
        AscendC::SetMaskNorm();
        set_vector_mask(0ULL, 0xF0F0F0F0F0F0F0F0ULL);
        vector_dup(Ub<int32_t>(maskOffsets), 192, 1, 1, 1, 8, 0);
        auto seq = Ub<int32_t>(L::sequence);
        LaneMask(16);
        vadds(seq + 16U, seq, 16, 1, 1, 1, 8, 8);
        LaneMask(8);
        vector_dup(Ub<int32_t>(L::masks + 192U), -1, 1, 1, 1, 8, 0);
        set_vector_mask(~0ULL, ~0ULL);
        vector_dup(seq + N, 0, 1, 1, 1, 8, 0);
        AscendC::PipeBarrier<PIPE_V>();
        LaneMask(32);
        vadds(seq + 32U, seq, 32, 1, 1, 1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        set_vector_mask(~0ULL, ~0ULL);
        vadds(seq + 64U, seq, 64, 1, 1, 1, 8, 8);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }

    constexpr bool fp16 = std::is_same_v<In, half>;
    constexpr bool joinedInput = fp16;
    constexpr uint32_t elemsPerBlock = 32U / sizeof(In);
    constexpr uint32_t rLoaded = ClampedDma ? AlignUp(Rows * 9U, elemsPerBlock) : Rows * 9U;
    constexpr uint32_t queryLane = 3U * N, rotationLane = queryLane + centerLanes;
    constexpr uint32_t qFloat = fp16 ? L::compact : L::query;
    auto q = Ub<float>(joinedInput ? L::xl + queryLane * sizeof(float) : qFloat);
    if constexpr (joinedInput) {
        constexpr uint32_t extent = AlignUp(rotationLane + rLoaded, 64U);
        static_assert(extent * sizeof(In) <= L::x && L::xl + extent * sizeof(float) <= L::xyzMask);
        vconv_f162f32(Ub<float>(L::xl), Ub<half>(0), extent / 64U, 1, 1, 8, 4);
        AscendC::PipeBarrier<PIPE_V>();
    }
    vbrcb(Ub<uint32_t>(brcQ), reinterpret_cast<__ubuf__ uint32_t *>(q), 1, 8,
          (centerLanes + rLoaded + 7U) / 8U);
    Deinterleave<L, float>(N, fp16 ? L::xl : 0U);
    PackedVmlaMask<L, N, Rows>(brcQ + qPad * 32U, brcR + rPad * 32U, limits.radiusSq, limits.hmin, limits.hmax);

    if constexpr (K == 4U) {
        static_assert((Rows == 2U || Rows == 4U) && N == 32U);
        Fence<AscendC::HardEvent::V_S>();
        auto masks = Ub<uint64_t>(L::masks);
        auto dst = Ub<uint64_t>(L::output);
        const uint64_t lo = masks[0], hi = (Rows == 4U) ? masks[1] : 0ULL;
        #pragma unroll
        for (uint32_t j = 0; j < Rows; ++j) {
            uint32_t word = static_cast<uint32_t>((j < 2U ? lo : hi) >> ((j & 1U) * 32U));
            const uint32_t first = static_cast<uint32_t>(AscendC::GetSFFValue<1>((uint64_t{1} << 32U) | word)) & 31U;
            const uint64_t pad = (uint64_t{1} << 32U) << first;
            word &= word - 1U;
            const uint64_t second = AscendC::GetSFFValue<1>(pad | word) & 31U;
            word &= word - 1U;
            const uint64_t third = AscendC::GetSFFValue<1>(pad | word) & 31U;
            word &= word - 1U;
            const uint64_t fourth = AscendC::GetSFFValue<1>(pad | word) & 31U;
            dst[2U * j] = (second << 32U) | first;
            dst[2U * j + 1U] = (fourth << 32U) | third;
        }
        Fence<AscendC::HardEvent::S_MTE3>();
        copy_ubuf_to_gm(idx, Ub<int32_t>(L::output), 0, 1, Rows / 2U, 0, 0);
        return;
    }
    if constexpr (N == 64U && K == 8U) {
        Fence<AscendC::HardEvent::V_S>();
        auto masks = Ub<uint64_t>(L::masks);
        auto dst64 = Ub<uint64_t>(L::output);
        for (uint32_t g = 0; g < Rows; ++g) {
            uint64_t w = masks[g];
            if (w == 0ULL) {
                dst64[g * 4U + 0U] = 0ULL;
                dst64[g * 4U + 1U] = 0ULL;
                dst64[g * 4U + 2U] = 0ULL;
                dst64[g * 4U + 3U] = 0ULL;
                continue;
            }
            const uint32_t h0 = static_cast<uint32_t>(AscendC::GetSFFValue<1>(w));
            w &= w - 1ULL;
            if (w == 0ULL) {
                const uint64_t pair = (static_cast<uint64_t>(h0) << 32U) | h0;
                dst64[g * 4U + 0U] = pair;
                dst64[g * 4U + 1U] = pair;
                dst64[g * 4U + 2U] = pair;
                dst64[g * 4U + 3U] = pair;
                continue;
            }
            const uint32_t h1 = static_cast<uint32_t>(AscendC::GetSFFValue<1>(w)); w &= w - 1ULL;
            const uint32_t h2 = w ? static_cast<uint32_t>(AscendC::GetSFFValue<1>(w)) : h0; w &= w - 1ULL;
            const uint32_t h3 = w ? static_cast<uint32_t>(AscendC::GetSFFValue<1>(w)) : h0; w &= w - 1ULL;
            const uint32_t h4 = w ? static_cast<uint32_t>(AscendC::GetSFFValue<1>(w)) : h0; w &= w - 1ULL;
            const uint32_t h5 = w ? static_cast<uint32_t>(AscendC::GetSFFValue<1>(w)) : h0; w &= w - 1ULL;
            const uint32_t h6 = w ? static_cast<uint32_t>(AscendC::GetSFFValue<1>(w)) : h0; w &= w - 1ULL;
            const uint32_t h7 = w ? static_cast<uint32_t>(AscendC::GetSFFValue<1>(w)) : h0;
            dst64[g * 4U + 0U] = (static_cast<uint64_t>(h1) << 32U) | h0;
            dst64[g * 4U + 1U] = (static_cast<uint64_t>(h3) << 32U) | h2;
            dst64[g * 4U + 2U] = (static_cast<uint64_t>(h5) << 32U) | h4;
            dst64[g * 4U + 3U] = (static_cast<uint64_t>(h7) << 32U) | h6;
        }
        Fence<AscendC::HardEvent::S_MTE3>();
        copy_ubuf_to_gm(idx, Ub<int32_t>(L::output), 0, 1, Rows, 0, 0);
        return;
    }

    auto expanded = Ub<uint32_t>(rowMasks);
    LaneMask(Rows * 8U);
    vgather(expanded, Ub<uint32_t>(maskOffsets), L::masks, 8, 1);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetMaskCount();
    set_vector_mask(0ULL, N + 64U);
    #pragma unroll
    for (uint32_t j = 0; j < Rows; ++j) {
        vreducev2(Ub<uint32_t>(L::compact) + j * L::compactStride, Ub<uint32_t>(L::sequence),
                  expanded + j * 8U, 1, 1, 0, 8, 1);
    }
    AscendC::SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    PadRows<L>(Rows, K, Ub<int32_t>(L::output));
    Fence<AscendC::HardEvent::V_MTE3>();
    Store(idx, Ub<int32_t>(L::output), Rows, K);
}

template <uint32_t Pts, typename In>
__aicore__ inline void DeinterleaveWide(uint32_t rawOff) {
    constexpr uint8_t reps = static_cast<uint8_t>(Pts / 64U);
    AscendC::SetMaskCount();
    set_vector_mask(0ULL, Pts * 3U);
    if constexpr (std::is_same_v<In, half>) {
        auto src = Ub<uint16_t>(rawOff);
        vreducev2(Ub<uint16_t>(Wide512Ub::dy), src, Ub<uint16_t>(Wide512Ub::xyzMask), 1, 1, 0, 8, 1);
        vreducev2(Ub<uint16_t>(Wide512Ub::dz), src, Ub<uint16_t>(Wide512Ub::xyzMask + 64U), 1, 1, 0, 8, 1);
        vreducev2(Ub<uint16_t>(Wide512Ub::xl), src, Ub<uint16_t>(Wide512Ub::xyzMask + 32U), 1, 1, 0, 8, 1);
        AscendC::SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
        AscendC::PipeBarrier<PIPE_V>();
        vconv_f162f32(Ub<float>(Wide512Ub::x), Ub<half>(Wide512Ub::dy), reps, 1, 1, 8, 4);
        vconv_f162f32(Ub<float>(Wide512Ub::y), Ub<half>(Wide512Ub::dz), reps, 1, 1, 8, 4);
        vconv_f162f32(Ub<float>(Wide512Ub::z), Ub<half>(Wide512Ub::xl), reps, 1, 1, 8, 4);
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        auto src = Ub<uint32_t>(rawOff);
        vreducev2(Ub<uint32_t>(Wide512Ub::x), src, Ub<uint32_t>(Wide512Ub::xyzMask), 1, 1, 0, 8, 1);
        vreducev2(Ub<uint32_t>(Wide512Ub::y), src, Ub<uint32_t>(Wide512Ub::xyzMask + 64U), 1, 1, 0, 8, 1);
        vreducev2(Ub<uint32_t>(Wide512Ub::z), src, Ub<uint32_t>(Wide512Ub::xyzMask + 32U), 1, 1, 0, 8, 1);
        AscendC::SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
        AscendC::PipeBarrier<PIPE_V>();
    }
}

template <uint32_t Pts, uint8_t RotReps>
__aicore__ inline void DeinterleaveWideF16Overlap(uint32_t rawOff) {
    constexpr uint8_t reps = static_cast<uint8_t>(Pts / 64U);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::SetMaskCount();
    set_vector_mask(0ULL, Pts * 3U);
    auto src = Ub<uint16_t>(rawOff);
    vreducev2(Ub<uint16_t>(Wide512Ub::dy), src, Ub<uint16_t>(Wide512Ub::xyzMask), 1, 1, 0, 8, 1);
    vreducev2(Ub<uint16_t>(Wide512Ub::dz), src, Ub<uint16_t>(Wide512Ub::xyzMask + 64U), 1, 1, 0, 8, 1);
    vreducev2(Ub<uint16_t>(Wide512Ub::xl), src, Ub<uint16_t>(Wide512Ub::xyzMask + 32U), 1, 1, 0, 8, 1);
    AscendC::SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    vconv_f162f32(Ub<float>(Wide512Ub::queryF), Ub<half>(Wide512Ub::queryRaw), 1, 1, 1, 8, 4);
    vconv_f162f32(Ub<float>(Wide512Ub::rotF), Ub<half>(Wide512Ub::rotRaw), RotReps, 1, 1, 8, 4);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
    AscendC::PipeBarrier<PIPE_V>();
    vconv_f162f32(Ub<float>(Wide512Ub::x), Ub<half>(Wide512Ub::dy), reps, 1, 1, 8, 4);
    vconv_f162f32(Ub<float>(Wide512Ub::y), Ub<half>(Wide512Ub::dz), reps, 1, 1, 8, 4);
    vconv_f162f32(Ub<float>(Wide512Ub::z), Ub<half>(Wide512Ub::xl), reps, 1, 1, 8, 4);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
}

template <bool SafeSmall>
__aicore__ inline void FinishMaskWide512(uint32_t cnt, float hmax, float radiusSq) {
    const uint8_t totReps = static_cast<uint8_t>(cnt * 8U);
    auto dx = Ub<float>(Wide512Ub::dx), dy = Ub<float>(Wide512Ub::dy);
    auto xl = Ub<float>(Wide512Ub::xl), yl = Ub<float>(Wide512Ub::yl), zl = Ub<float>(Wide512Ub::zl);
    vabs(dy, xl, totReps, 1, 1, 8, 8);
    vmul(dx, yl, yl, totReps, 1, 1, 1, 8, 8, 8);
    vmul(xl, zl, zl, totReps, 1, 1, 1, 8, 8, 8);
    vcmpvs_lt(Ub<uint8_t>(Wide512Ub::hMask), dy, hmax, totReps, 1, 1, 8, 8);
    if constexpr (SafeSmall) {
        if (cnt == 1U) AscendC::PipeBarrier<PIPE_V>();
    }
    vadd(zl, xl, dx, totReps, 1, 1, 1, 8, 8, 8);
    if constexpr (SafeSmall) {
        if (cnt <= 2U) AscendC::PipeBarrier<PIPE_V>();
    }
    vcmpvs_lt(Ub<uint8_t>(Wide512Ub::rMask), zl, radiusSq, totReps, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void ProjectWave512Opt(uint32_t row0, uint32_t cnt, float hmax, float radiusSq,
                                         __ubuf__ float *qF, __ubuf__ float *rF) {
    constexpr uint8_t reps = 8U;
    auto ux = Ub<float>(Wide512Ub::x), uy = Ub<float>(Wide512Ub::y), uz = Ub<float>(Wide512Ub::z);
    auto dx = Ub<float>(Wide512Ub::dx), dy = Ub<float>(Wide512Ub::dy), dz = Ub<float>(Wide512Ub::dz);
    auto xl = Ub<float>(Wide512Ub::xl), yl = Ub<float>(Wide512Ub::yl), zl = Ub<float>(Wide512Ub::zl);

    {
        auto qp = qF + row0 * 3U;
        float q0 = -qp[0], q1 = -qp[1], q2 = -qp[2];
        #pragma clang loop unroll(disable)
        for (uint32_t g = 0; g < cnt; ++g) {
            qp += 3U;
            float n0 = -qp[0], n1 = -qp[1], n2 = -qp[2];
            const uint32_t w = g * 512U;
            vadds(dx + w, ux, q0, reps, 1, 1, 8, 8);
            vadds(dy + w, uy, q1, reps, 1, 1, 8, 8);
            vadds(dz + w, uz, q2, reps, 1, 1, 8, 8);
            q0 = n0; q1 = n1; q2 = n2;
        }
    }
    {
        auto rp = rF + row0 * 9U;
        float r0 = rp[0], r1 = rp[1], r2 = rp[2];
        #pragma clang loop unroll(disable)
        for (uint32_t g = 0; g < cnt; ++g) {
            rp += 9U;
            float n0 = rp[0], n1 = rp[1], n2 = rp[2];
            const uint32_t w = g * 512U;
            vmuls(xl + w, dx + w, r0, reps, 1, 1, 8, 8);
            vmuls(yl + w, dx + w, r1, reps, 1, 1, 8, 8);
            vmuls(zl + w, dx + w, r2, reps, 1, 1, 8, 8);
            r0 = n0; r1 = n1; r2 = n2;
        }
    }
    {
        auto rp = rF + row0 * 9U + 3U;
        float r3 = rp[0], r4 = rp[1], r5 = rp[2];
        #pragma clang loop unroll(disable)
        for (uint32_t g = 0; g < cnt; ++g) {
            rp += 9U;
            float n3 = rp[0], n4 = rp[1], n5 = rp[2];
            const uint32_t w = g * 512U;
            vaxpy(xl + w, dy + w, r3, reps, 1, 1, 8, 8);
            vaxpy(yl + w, dy + w, r4, reps, 1, 1, 8, 8);
            vaxpy(zl + w, dy + w, r5, reps, 1, 1, 8, 8);
            r3 = n3; r4 = n4; r5 = n5;
        }
    }
    {
        auto rp = rF + row0 * 9U + 6U;
        float r6 = rp[0], r7 = rp[1], r8 = rp[2];
        #pragma clang loop unroll(disable)
        for (uint32_t g = 0; g < cnt; ++g) {
            rp += 9U;
            float n6 = rp[0], n7 = rp[1], n8 = rp[2];
            const uint32_t w = g * 512U;
            vaxpy(xl + w, dz + w, r6, reps, 1, 1, 8, 8);
            vaxpy(yl + w, dz + w, r7, reps, 1, 1, 8, 8);
            vaxpy(zl + w, dz + w, r8, reps, 1, 1, 8, 8);
            r6 = n6; r7 = n7; r8 = n8;
        }
    }
    FinishMaskWide512<false>(cnt, hmax, radiusSq);
    set_vector_mask(0ULL, LowBits(32U));
    vand(Ub<uint16_t>(Wide512Ub::savedMasks + row0 * Wide512Ub::kMaskStride),
         Ub<uint16_t>(Wide512Ub::hMask), Ub<uint16_t>(Wide512Ub::rMask),
         static_cast<uint8_t>(cnt), 1, 1, 1, Wide512Ub::kMaskStride / 32U, 2, 2);
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void SuffixWave512Opt(uint32_t packed, uint32_t cnt, float hmax, float radiusSq,
                                        __ubuf__ float *qF, __ubuf__ float *rF) {
    constexpr uint8_t reps = 8U;
    auto ux = Ub<float>(Wide512Ub::x), uy = Ub<float>(Wide512Ub::y), uz = Ub<float>(Wide512Ub::z);
    auto dx = Ub<float>(Wide512Ub::dx), dy = Ub<float>(Wide512Ub::dy), dz = Ub<float>(Wide512Ub::dz);
    auto xl = Ub<float>(Wide512Ub::xl), yl = Ub<float>(Wide512Ub::yl), zl = Ub<float>(Wide512Ub::zl);

    {
        uint32_t p = packed;
        auto qp = qF + (p & 0xFU) * 3U;
        float q0 = -qp[0], q1 = -qp[1], q2 = -qp[2];
        #pragma clang loop unroll(disable)
        for (uint32_t g = 0; g < cnt; ++g) {
            p >>= 4U;
            auto nqp = qF + (p & 0xFU) * 3U;
            float n0 = -nqp[0], n1 = -nqp[1], n2 = -nqp[2];
            const uint32_t w = g * 512U;
            vadds(dx + w, ux, q0, reps, 1, 1, 8, 8);
            vadds(dy + w, uy, q1, reps, 1, 1, 8, 8);
            vadds(dz + w, uz, q2, reps, 1, 1, 8, 8);
            q0 = n0; q1 = n1; q2 = n2;
        }
    }
    {
        uint32_t p = packed;
        auto rp = rF + (p & 0xFU) * 9U;
        float r0 = rp[0], r1 = rp[1], r2 = rp[2];
        #pragma clang loop unroll(disable)
        for (uint32_t g = 0; g < cnt; ++g) {
            p >>= 4U;
            auto nrp = rF + (p & 0xFU) * 9U;
            float n0 = nrp[0], n1 = nrp[1], n2 = nrp[2];
            const uint32_t w = g * 512U;
            vmuls(xl + w, dx + w, r0, reps, 1, 1, 8, 8);
            vmuls(yl + w, dx + w, r1, reps, 1, 1, 8, 8);
            vmuls(zl + w, dx + w, r2, reps, 1, 1, 8, 8);
            r0 = n0; r1 = n1; r2 = n2;
        }
    }
    {
        uint32_t p = packed;
        auto rp = rF + (p & 0xFU) * 9U + 3U;
        float r3 = rp[0], r4 = rp[1], r5 = rp[2];
        #pragma clang loop unroll(disable)
        for (uint32_t g = 0; g < cnt; ++g) {
            p >>= 4U;
            auto nrp = rF + (p & 0xFU) * 9U + 3U;
            float n3 = nrp[0], n4 = nrp[1], n5 = nrp[2];
            const uint32_t w = g * 512U;
            vaxpy(xl + w, dy + w, r3, reps, 1, 1, 8, 8);
            vaxpy(yl + w, dy + w, r4, reps, 1, 1, 8, 8);
            vaxpy(zl + w, dy + w, r5, reps, 1, 1, 8, 8);
            r3 = n3; r4 = n4; r5 = n5;
        }
    }
    {
        uint32_t p = packed;
        auto rp = rF + (p & 0xFU) * 9U + 6U;
        float r6 = rp[0], r7 = rp[1], r8 = rp[2];
        #pragma clang loop unroll(disable)
        for (uint32_t g = 0; g < cnt; ++g) {
            p >>= 4U;
            auto nrp = rF + (p & 0xFU) * 9U + 6U;
            float n6 = nrp[0], n7 = nrp[1], n8 = nrp[2];
            const uint32_t w = g * 512U;
            vaxpy(xl + w, dz + w, r6, reps, 1, 1, 8, 8);
            vaxpy(yl + w, dz + w, r7, reps, 1, 1, 8, 8);
            vaxpy(zl + w, dz + w, r8, reps, 1, 1, 8, 8);
            r6 = n6; r7 = n7; r8 = n8;
        }
    }
    FinishMaskWide512<true>(cnt, hmax, radiusSq);
    set_vector_mask(0ULL, LowBits(32U));
    #pragma clang loop unroll(disable)
    for (uint32_t g = 0, p = packed; g < cnt; ++g, p >>= 4U) {
        const uint32_t j = p & 0xFU;
        vand(Ub<uint16_t>(Wide512Ub::savedMasks + j * Wide512Ub::kMaskStride + 64U),
             Ub<uint16_t>(Wide512Ub::hMask + g * 64U),
             Ub<uint16_t>(Wide512Ub::rMask + g * 64U), 1, 1, 1, 1, 8, 8, 8);
    }
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::PipeBarrier<PIPE_V>();
}

template <uint32_t Rows, typename In>
__aicore__ inline void RunWideRows(__gm__ In *xyz, __gm__ In *q, __gm__ In *rot, __gm__ int32_t *idx,
                                   const CylinderQueryLimits &limits, uint32_t batch, uint32_t firstRow, uint32_t myRows) {
    constexpr uint32_t n = 1024U, k = 64U, prefix = 512U;
    static_assert(Rows == 13U);
    constexpr uint16_t p0Blocks = static_cast<uint16_t>((prefix * 3U * sizeof(In)) / 32U);
    copy_gm_to_ubuf(Ub<In>(Wide512Ub::raw0), xyz + batch * n * 3U, 0, 1, p0Blocks, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    constexpr uint32_t elemsPerBlock = 32U / sizeof(In);
    const uint32_t qOff = firstRow * 3U, qPad = qOff & (elemsPerBlock - 1U);
    const uint32_t rOff = firstRow * 9U, rPad = rOff & (elemsPerBlock - 1U);
    const uint32_t qBlocks = (myRows * 3U + qPad + elemsPerBlock - 1U) / elemsPerBlock;
    const uint32_t rBlocks = (myRows * 9U + rPad + elemsPerBlock - 1U) / elemsPerBlock;

    copy_gm_to_ubuf(Ub<In>(Wide512Ub::queryRaw), q + (qOff - qPad), 0, 1, static_cast<uint16_t>(qBlocks), 0, 0);
    copy_gm_to_ubuf(Ub<In>(Wide512Ub::rotRaw), rot + (rOff - rPad), 0, 1, static_cast<uint16_t>(rBlocks), 0, 0);
    if constexpr (std::is_same_v<In, half>) AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    else AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
    copy_gm_to_ubuf(Ub<In>(Wide512Ub::raw1), xyz + (batch * n + prefix) * 3U, 0, 1, p0Blocks, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

    constexpr uint64_t m3[] = {0x9249249249249249ULL, 0x4924924924924924ULL, 0x2492492492492492ULL};
    auto xm = Ub<uint64_t>(Wide512Ub::xyzMask);
    #pragma unroll
    for (uint32_t i = 0; i < 12U; ++i) xm[i] = m3[i % 3U];
    auto sq = Ub<uint64_t>(Wide512Ub::sequence);
    #pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) sq[i] = (static_cast<uint64_t>(2U * i + 1U) << 32U) | (2U * i);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

    AscendC::SetMaskNorm();
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    set_vector_mask(0ULL, LowBits(24U));
    vadds(Ub<int32_t>(Wide512Ub::xyzMask) + 24U, Ub<int32_t>(Wide512Ub::xyzMask), 0, 2, 1, 1, 3, 0);
    set_vector_mask(0ULL, LowBits(16U));
    auto seq = Ub<int32_t>(Wide512Ub::sequence);
    vadds(seq + 16U, seq, 16, 1, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, LowBits(32U));
    vadds(seq + 32U, seq, 32, 1, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    set_vector_mask(~0ULL, ~0ULL);
    vadds(seq + 64U, seq, 64, 1, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vadds(seq + 128U, seq, 128, 2, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vadds(seq + 256U, seq, 256, 4, 1, 1, 8, 8);
    vector_dup(seq + prefix, static_cast<int32_t>(prefix), 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, LowBits(24U));
    vector_dup(Ub<int32_t>(Wide512Ub::savedMasks + 64U), -1, static_cast<uint8_t>(myRows), 1, 1,
               Wide512Ub::kMaskStride / 32U, 0);
    set_vector_mask(~0ULL, ~0ULL);

    auto go = Ub<uint64_t>(Wide512Ub::gatherOff);
    #pragma clang loop unroll(disable)
    for (uint32_t j = 0; j < 7U; ++j) {
        const uint32_t lo = (2U * j * Wide512Ub::kCompactStride + k - 1U) * sizeof(int32_t);
        go[j] = (static_cast<uint64_t>(lo + Wide512Ub::kCompactStride * sizeof(int32_t)) << 32U) | lo;
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);

    __ubuf__ float *qF;
    __ubuf__ float *rF;
    if constexpr (std::is_same_v<In, half>) {
        DeinterleaveWideF16Overlap<512U, 3U>(Wide512Ub::raw0);
        qF = Ub<float>(Wide512Ub::queryF) + qPad;
        rF = Ub<float>(Wide512Ub::rotF) + rPad;
    } else {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        DeinterleaveWide<512U, float>(Wide512Ub::raw0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        qF = Ub<float>(Wide512Ub::queryRaw) + qPad;
        rF = Ub<float>(Wide512Ub::rotRaw) + rPad;
    }
    const float radiusSq = limits.radiusSq;
    const float hmax = limits.hmax;

    uint32_t wRow0 = 0U, wCnt = 7U;
    #pragma clang loop unroll(disable)
    for (uint32_t wave = 0U; wave < 2U; ++wave) {
        ProjectWave512Opt(wRow0, wCnt, hmax, radiusSq, qF, rF);
        wRow0 = 7U;
        wCnt = myRows - 7U;
    }

    auto hits = Ub<int32_t>(Wide512Ub::compact);
    AscendC::SetMaskCount();
    set_vector_mask(0ULL, prefix + 64U);
    {
        auto dstH = reinterpret_cast<__ubuf__ uint32_t *>(hits);
        auto msk = Ub<uint32_t>(Wide512Ub::savedMasks);
        #pragma clang loop unroll(disable)
        for (uint32_t j = 0; j < myRows; ++j) {
            vreducev2(dstH, Ub<uint32_t>(Wide512Ub::sequence), msk, 1, 1, 0, 8, 1);
            dstH += Wide512Ub::kCompactStride;
            msk += Wide512Ub::kMaskStride / 4U;
        }
    }
    AscendC::SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    AscendC::PipeBarrier<PIPE_V>();
    LaneMask(myRows);
    vgather(Ub<uint32_t>(Wide512Ub::kthVals), Ub<uint32_t>(Wide512Ub::gatherOff), Wide512Ub::compact, 8, 1);
    AscendC::PipeBarrier<PIPE_V>();
    vcmpvs_eq(Ub<uint8_t>(Wide512Ub::pendingBits), Ub<int32_t>(Wide512Ub::kthVals),
              static_cast<int32_t>(prefix), 1, 1, 1, 8, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    set_vector_mask(~0ULL, ~0ULL);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    vadds(seq + prefix, seq, static_cast<int32_t>(prefix), 8, 1, 1, 8, 8);
    vector_dup(seq + n, 0, 1, 1, 1, 8, 0);
    DeinterleaveWide<512U, In>(Wide512Ub::raw1);

    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    const uint32_t pending = (*Ub<uint32_t>(Wide512Ub::pendingBits)) & ((1U << myRows) - 1U);
    if (pending == 0U) {
        vadds(Ub<int32_t>(Wide512Ub::output), hits, 0, static_cast<uint8_t>(myRows), 1, 1, k / 8U,
              Wide512Ub::kCompactStride / 8U);
        Fence<AscendC::HardEvent::V_MTE3>();
        copy_ubuf_to_gm(idx + firstRow * k, Ub<int32_t>(Wide512Ub::output), 0, 1,
                        static_cast<uint16_t>(myRows * k / 8U), 0, 0);
        return;
    }

    uint32_t todo = pending;
    while (todo) {
        uint32_t bc = 0U, packed = 0U, sh = 0U;
        while (todo && bc < 7U) {
            const uint32_t b = todo & (~todo + 1U);
            const uint32_t r = static_cast<uint32_t>(AscendC::GetSFFValue<1>(static_cast<uint64_t>(b)));
            todo ^= b;
            packed |= (r << sh);
            sh += 4U;
            ++bc;
        }
        SuffixWave512Opt(packed, bc, hmax, radiusSq, qF, rF);
    }

    AscendC::SetMaskCount();
    set_vector_mask(0ULL, n + 64U);
    for (uint32_t m = pending; m; m &= m - 1U) {
        const uint32_t j = static_cast<uint32_t>(AscendC::GetSFFValue<1>(static_cast<uint64_t>(m)));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(hits + j * Wide512Ub::kCompactStride),
                  Ub<uint32_t>(Wide512Ub::sequence),
                  Ub<uint32_t>(Wide512Ub::savedMasks + j * Wide512Ub::kMaskStride), 1, 1, 0, 8, 1);
    }
    AscendC::SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::PipeBarrier<PIPE_V>();
    {
        auto srcC = Ub<uint32_t>(Wide512Ub::compact);
        auto dstB = Ub<uint32_t>(Wide512Ub::broadcast);
        #pragma clang loop unroll(disable)
        for (uint32_t j = 0; j < myRows; ++j) {
            vbrcb(dstB, srcC, 1, 8, 1);
            srcC += Wide512Ub::kCompactStride;
            dstB += 64U;
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
    vmax(Ub<int32_t>(Wide512Ub::output), hits, Ub<int32_t>(Wide512Ub::broadcast),
         static_cast<uint8_t>(myRows), 1, 1, 0, k / 8U, Wide512Ub::kCompactStride / 8U, 8);
    Fence<AscendC::HardEvent::V_MTE3>();
    copy_ubuf_to_gm(idx + firstRow * k, Ub<int32_t>(Wide512Ub::output), 0, 1,
                    static_cast<uint16_t>(myRows * k / 8U), 0, 0);
}

template <uint32_t Rows, typename In>
__aicore__ inline void Run512Rows(__gm__ In *xyz, __gm__ In *q, __gm__ In *rot, __gm__ int32_t *idx,
                                  const CylinderQueryLimits &limits, uint32_t batch, uint32_t firstRow, uint32_t myRows) {
    constexpr uint32_t n = 512U, k = 32U;
    static_assert(Rows == 7U);
    constexpr uint16_t xyzBlocks = static_cast<uint16_t>((n * 3U * sizeof(In)) / 32U);
    copy_gm_to_ubuf(Ub<In>(Wide512Ub::raw0), xyz + batch * n * 3U, 0, 1, xyzBlocks, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    constexpr uint32_t elemsPerBlock = 32U / sizeof(In);
    const uint32_t qElemStart = (firstRow * 3U) & ~(elemsPerBlock - 1U);
    const uint32_t qPad = firstRow * 3U - qElemStart;
    const uint32_t qBlocks = AlignUp(myRows * 3U + qPad, elemsPerBlock) / elemsPerBlock;
    const uint32_t rElemStart = (firstRow * 9U) & ~(elemsPerBlock - 1U);
    const uint32_t rPad = firstRow * 9U - rElemStart;
    const uint32_t rBlocks = AlignUp(myRows * 9U + rPad, elemsPerBlock) / elemsPerBlock;

    copy_gm_to_ubuf(Ub<In>(Wide512Ub::queryRaw), q + qElemStart, 0, 1, static_cast<uint16_t>(qBlocks), 0, 0);
    copy_gm_to_ubuf(Ub<In>(Wide512Ub::rotRaw), rot + rElemStart, 0, 1, static_cast<uint16_t>(rBlocks), 0, 0);
    if constexpr (std::is_same_v<In, half>) AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    else AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

    constexpr uint64_t m3[] = {0x9249249249249249ULL, 0x4924924924924924ULL, 0x2492492492492492ULL};
    auto xm = Ub<uint64_t>(Wide512Ub::xyzMask);
    #pragma unroll
    for (uint32_t i = 0; i < 12U; ++i) xm[i] = m3[i % 3U];
    auto sq = Ub<uint64_t>(Wide512Ub::sequence);
    #pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) sq[i] = (static_cast<uint64_t>(2U * i + 1U) << 32U) | (2U * i);
    Fence<AscendC::HardEvent::S_V>();

    AscendC::SetMaskNorm();
    set_vector_mask(0ULL, LowBits(24U));
    vadds(Ub<int32_t>(Wide512Ub::xyzMask) + 24U, Ub<int32_t>(Wide512Ub::xyzMask), 0, 2, 1, 1, 3, 0);
    set_vector_mask(0ULL, LowBits(16U));
    auto seq = Ub<int32_t>(Wide512Ub::sequence);
    vadds(seq + 16U, seq, 16, 1, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, LowBits(32U));
    vadds(seq + 32U, seq, 32, 1, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    set_vector_mask(~0ULL, ~0ULL);
    vadds(seq + 64U, seq, 64, 1, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vadds(seq + 128U, seq, 128, 2, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vadds(seq + 256U, seq, 256, 4, 1, 1, 8, 8);
    vector_dup(seq + n, 0, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, LowBits(1U));
    vector_dup(Ub<int32_t>(Wide512Ub::savedMasks + 64U), -1, static_cast<uint8_t>(myRows), 1, 1,
               Wide512Ub::kMaskStride / 32U, 0);
    set_vector_mask(~0ULL, ~0ULL);

    __ubuf__ float *qF;
    __ubuf__ float *rF;
    if constexpr (std::is_same_v<In, half>) {
        DeinterleaveWideF16Overlap<512U, 2U>(Wide512Ub::raw0);
        qF = Ub<float>(Wide512Ub::queryF) + qPad;
        rF = Ub<float>(Wide512Ub::rotF) + rPad;
    } else {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        DeinterleaveWide<512U, float>(Wide512Ub::raw0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        qF = Ub<float>(Wide512Ub::queryRaw) + qPad;
        rF = Ub<float>(Wide512Ub::rotRaw) + rPad;
    }

    ProjectWave512Opt(0U, myRows, limits.hmax, limits.radiusSq, qF, rF);

    auto hits = Ub<int32_t>(Wide512Ub::compact);
    AscendC::SetMaskCount();
    set_vector_mask(0ULL, n + 32U);
    {
        auto dstH = reinterpret_cast<__ubuf__ uint32_t *>(hits);
        auto msk = Ub<uint32_t>(Wide512Ub::savedMasks);
        for (uint32_t j = 0; j < myRows; ++j) {
            vreducev2(dstH, Ub<uint32_t>(Wide512Ub::sequence), msk, 1, 1, 0, 8, 1);
            dstH += Wide512Ub::kCompactStride;
            msk += Wide512Ub::kMaskStride / 4U;
        }
    }
    AscendC::SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::PipeBarrier<PIPE_V>();
    {
        auto srcC = Ub<uint32_t>(Wide512Ub::compact);
        auto dstB = Ub<uint32_t>(Wide512Ub::broadcast);
        for (uint32_t j = 0; j < myRows; ++j) {
            vbrcb(dstB, srcC, 1, 8, 1);
            srcC += Wide512Ub::kCompactStride;
            dstB += 64U;
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, LowBits(k));
    vmax(Ub<int32_t>(Wide512Ub::output), hits, Ub<int32_t>(Wide512Ub::broadcast),
         static_cast<uint8_t>(myRows), 1, 1, 0, k / 8U, Wide512Ub::kCompactStride / 8U, 8);
    set_vector_mask(~0ULL, ~0ULL);
    Fence<AscendC::HardEvent::V_MTE3>();
    copy_ubuf_to_gm(idx + firstRow * k, Ub<int32_t>(Wide512Ub::output), 0, 1,
                    static_cast<uint16_t>(myRows * k / 8U), 0, 0);
}

template <class L, typename In>
__aicore__ inline void RunSingleQueryFallback(__gm__ In *xyz, __gm__ int32_t *idx,
                                              const CylinderQueryLimits &limits, uint32_t qPad, uint32_t rPad) {
    const float radiusSq = limits.radiusSq, hmin = limits.hmin, hmax = limits.hmax;
    auto hits = Ub<int32_t>(L::compact);
    Fence<AscendC::HardEvent::V_MTE2>();
    LoadFixed<320U * 3U>(0, xyz + 704U * 3U);
    InitVectors<L, true>(1024U);
    Fence<AscendC::HardEvent::MTE2_V>();
    Deinterleave<L, In>(320U);
    CylinderMaskAt<L, In>(Ub<In>(L::query) + qPad, Ub<In>(L::rotation) + rPad, 5, radiusSq, hmin, hmax,
                          Ub<uint16_t>(L::savedMasks));
    Fence<AscendC::HardEvent::V_S>();
    #pragma unroll
    for (uint32_t i = 0; i < 5U; ++i) {
        Ub<uint64_t>(L::masks)[11U + i] = Ub<uint64_t>(L::savedMasks)[i];
    }
    Fence<AscendC::HardEvent::S_V>();
    Fence<AscendC::HardEvent::MTE3_V>();
    Compact<L>(hits, 1024U + 64U);
    PadRows<L>(1, 16, Ub<int32_t>(L::output));
    Fence<AscendC::HardEvent::V_MTE3>();
    copy_ubuf_to_gm(idx, Ub<int32_t>(L::output), 0, 1, 2, 0, 0);
}

template <typename In>
__aicore__ inline void RunSingleQuery(__gm__ In *xyz, __gm__ In *q, __gm__ In *rot, __gm__ int32_t *idx,
                                      const CylinderQueryLimits &limits, uint32_t m, uint32_t row) {
    using L = Buffers<1024, 1024, 1>;
    constexpr bool fp16 = std::is_same_v<In, half>;
    constexpr uint32_t prefix = fp16 ? 1024U : 704U;
    constexpr uint32_t elemsPerBlock = 32U / sizeof(In);
    constexpr uint16_t qBlocks = 1U;
    constexpr uint16_t rBlocks = fp16 ? 1U : 2U;
    const uint32_t qStart = Min(row * 3U, m * 3U - qBlocks * elemsPerBlock);
    const uint32_t rStart = Min(row * 9U, m * 9U - rBlocks * elemsPerBlock);
    const uint32_t qPad = row * 3U - qStart;
    const uint32_t rPad = row * 9U - rStart;

    LoadFixed<prefix * 3U>(0, xyz);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    copy_gm_to_ubuf(Ub<In>(L::query), q + qStart, 0, 1, qBlocks, 0, 0);
    copy_gm_to_ubuf(Ub<In>(L::rotation), rot + rStart, 0, 1, rBlocks, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

    AscendC::SetMaskNorm();
    if constexpr (!fp16) {
        LaneMask(16);
        vector_dup(Ub<int32_t>(L::compact), 0, 1, 1, 1, 8, 0);
        set_vector_mask(~0ULL, ~0ULL);
    }
    InitVectors<L, fp16, prefix>(prefix);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    Deinterleave<L, In>(prefix);

    auto hits = Ub<int32_t>(L::compact);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
    const float radiusSq = limits.radiusSq, hmin = limits.hmin, hmax = limits.hmax;
    CylinderMaskAt<L, In>(Ub<In>(L::query) + qPad, Ub<In>(L::rotation) + rPad, prefix / 64U, radiusSq, hmin, hmax);
    if constexpr (fp16) {
        Compact<L>(hits, prefix + 64U);
        PadRows<L>(1, 16, Ub<int32_t>(L::output));
        Fence<AscendC::HardEvent::V_MTE3>();
        copy_ubuf_to_gm(idx, Ub<int32_t>(L::output), 0, 1, 2, 0, 0);
    } else {
        Compact<L>(hits, prefix);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        Fence<AscendC::HardEvent::V_MTE3>();
        copy_ubuf_to_gm(idx, hits, 0, 1, 2, 0, 0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        if (__builtin_expect(get_rsvd_cnt() >= 16, 1)) return;
        RunSingleQueryFallback<L, In>(xyz, idx, limits, qPad, rPad);
    }
}

template <typename In>
static __aicore__ __attribute__((noinline)) void RunTail1024To2048(
    __gm__ In *xyz, __gm__ int32_t *idxOut, float radiusSq, float hmax,
    uint64_t qrByteOff, uint32_t rowsAndTodo, uint64_t cntPack) {
    constexpr uint32_t n = 2048U, k = 16U, tile = 512U;
    constexpr uint16_t tileBlocks = static_cast<uint16_t>((tile * 3U * sizeof(In)) / 32U);
    const uint32_t myRows = rowsAndTodo & 0xFFU;
    uint32_t todo = rowsAndTodo >> 8U;
    auto qF = Ub<float>(static_cast<uint32_t>(qrByteOff));
    auto rF = Ub<float>(static_cast<uint32_t>(qrByteOff >> 32U));
    auto out = Ub<int32_t>(Wide512Ub::output);

    copy_gm_to_ubuf(Ub<In>(Wide512Ub::raw0), xyz + 1024U * 3U, 0, 1, tileBlocks, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    copy_gm_to_ubuf(Ub<In>(Wide512Ub::raw1), xyz + 1536U * 3U, 0, 1, tileBlocks, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

    bool waited1536 = false;
    #pragma clang loop unroll(disable)
    for (uint32_t off = 1024U; off < n && todo != 0U; off += tile) {
        uint32_t rawOff;
        if (off == 1024U) {
            Fence<AscendC::HardEvent::S_V>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            rawOff = Wide512Ub::raw0;
        } else {
            Fence<AscendC::HardEvent::S_V>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            waited1536 = true;
            rawOff = Wide512Ub::raw1;
        }
        DeinterleaveWide<512U, In>(rawOff);

        uint32_t cnt = 0U, packed = 0U, sh = 0U;
        for (uint32_t m = todo; m; m &= m - 1U) {
            const uint32_t j = static_cast<uint32_t>(AscendC::GetSFFValue<1>(static_cast<uint64_t>(m)));
            packed |= (j << sh);
            sh += 4U;
            ++cnt;
        }
        SuffixWave512Opt(packed, cnt, hmax, radiusSq, qF, rF);
        Fence<AscendC::HardEvent::V_S>();

        uint32_t nextTodo = todo;
        #pragma clang loop unroll(disable)
        for (uint32_t g = 0U, p = packed; g < cnt; ++g, p >>= 4U) {
            const uint32_t j = p & 0xFU;
            const uint32_t shift = 5U * j;
            uint32_t have = static_cast<uint32_t>((cntPack >> shift) & 31ULL);
            auto mask64 = Ub<uint64_t>(Wide512Ub::savedMasks + j * Wide512Ub::kMaskStride + 64U);
            auto dstRow = out + j * k;
            #pragma clang loop unroll(disable)
            for (uint32_t wi = 0U; wi < 8U && have < k; ++wi) {
                uint64_t w = mask64[wi];
                while (w != 0ULL && have < k) {
                    const uint32_t bit = static_cast<uint32_t>(AscendC::GetSFFValue<1>(w));
                    w &= w - 1ULL;
                    dstRow[have] = static_cast<int32_t>(off + wi * 64U + bit);
                    ++have;
                }
            }
            cntPack = (cntPack & ~(31ULL << shift)) | (static_cast<uint64_t>(have) << shift);
            if (have == k) nextTodo &= ~(1U << j);
        }
        todo = nextTodo;
    }
    if (!waited1536) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

    for (uint32_t m = todo; m; m &= m - 1U) {
        const uint32_t j = static_cast<uint32_t>(AscendC::GetSFFValue<1>(static_cast<uint64_t>(m)));
        const uint32_t have = static_cast<uint32_t>((cntPack >> (5U * j)) & 31ULL);
        auto dstRow = out + j * k;
        const int32_t fill = (have > 0U) ? dstRow[0] : 0;
        for (uint32_t c = have; c < k; ++c) dstRow[c] = fill;
    }
    Fence<AscendC::HardEvent::S_MTE3>();
    copy_ubuf_to_gm(idxOut, out, 0, 1, static_cast<uint16_t>(myRows * (k / 8U)), 0, 0);
}

template <uint32_t Rows, typename In>
__aicore__ inline void RunQueryTiles(__gm__ In *xyz, __gm__ In *q, __gm__ In *rot, __gm__ int32_t *idx,
                                     const CylinderQueryLimits &limits, uint32_t firstRow, uint32_t myRows) {
    constexpr uint32_t prefix = 512U, k = 16U;
    static_assert(Rows == 7U);
    constexpr uint16_t p0Blocks = static_cast<uint16_t>((prefix * 3U * sizeof(In)) / 32U);
    copy_gm_to_ubuf(Ub<In>(Wide512Ub::raw0), xyz, 0, 1, p0Blocks, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    constexpr uint32_t elemsPerBlock = 32U / sizeof(In);
    const uint32_t qElemStart = (firstRow * 3U) & ~(elemsPerBlock - 1U);
    const uint32_t qPad = firstRow * 3U - qElemStart;
    const uint32_t qBlocks = AlignUp(myRows * 3U + qPad, elemsPerBlock) / elemsPerBlock;
    const uint32_t rElemStart = (firstRow * 9U) & ~(elemsPerBlock - 1U);
    const uint32_t rPad = firstRow * 9U - rElemStart;
    const uint32_t rBlocks = AlignUp(myRows * 9U + rPad, elemsPerBlock) / elemsPerBlock;

    copy_gm_to_ubuf(Ub<In>(Wide512Ub::queryRaw), q + qElemStart, 0, 1, static_cast<uint16_t>(qBlocks), 0, 0);
    copy_gm_to_ubuf(Ub<In>(Wide512Ub::rotRaw), rot + rElemStart, 0, 1, static_cast<uint16_t>(rBlocks), 0, 0);
    if constexpr (std::is_same_v<In, half>) AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    else AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
    copy_gm_to_ubuf(Ub<In>(Wide512Ub::raw1), xyz + prefix * 3U, 0, 1, p0Blocks, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

    constexpr uint64_t m3[] = {0x9249249249249249ULL, 0x4924924924924924ULL, 0x2492492492492492ULL};
    auto xm = Ub<uint64_t>(Wide512Ub::xyzMask);
    #pragma unroll
    for (uint32_t i = 0; i < 12U; ++i) xm[i] = m3[i % 3U];
    auto sq = Ub<uint64_t>(Wide512Ub::sequence);
    #pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) sq[i] = (static_cast<uint64_t>(2U * i + 1U) << 32U) | (2U * i);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

    AscendC::SetMaskNorm();
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    set_vector_mask(0ULL, LowBits(24U));
    vadds(Ub<int32_t>(Wide512Ub::xyzMask) + 24U, Ub<int32_t>(Wide512Ub::xyzMask), 0, 2, 1, 1, 3, 0);
    set_vector_mask(0ULL, LowBits(16U));
    auto seq = Ub<int32_t>(Wide512Ub::sequence);
    vadds(seq + 16U, seq, 16, 1, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, LowBits(32U));
    vadds(seq + 32U, seq, 32, 1, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    set_vector_mask(~0ULL, ~0ULL);
    vadds(seq + 64U, seq, 64, 1, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vadds(seq + 128U, seq, 128, 2, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vadds(seq + 256U, seq, 256, 4, 1, 1, 8, 8);
    vector_dup(seq + prefix, static_cast<int32_t>(prefix), 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, LowBits(1U));
    vector_dup(Ub<int32_t>(Wide512Ub::savedMasks + 64U), -1, static_cast<uint8_t>(myRows), 1, 1,
               Wide512Ub::kMaskStride / 32U, 0);
    set_vector_mask(~0ULL, ~0ULL);

    auto go = Ub<uint64_t>(Wide512Ub::gatherOff);
    #pragma unroll
    for (uint32_t j = 0; j < 4U; ++j) {
        const uint32_t lo = (2U * j * Wide512Ub::kCompactStride + k - 1U) * sizeof(int32_t);
        go[j] = (static_cast<uint64_t>(lo + Wide512Ub::kCompactStride * sizeof(int32_t)) << 32U) | lo;
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);

    uint32_t qByteOff, rByteOff;
    if constexpr (std::is_same_v<In, half>) {
        DeinterleaveWideF16Overlap<512U, 2U>(Wide512Ub::raw0);
        qByteOff = Wide512Ub::queryF + qPad * sizeof(float);
        rByteOff = Wide512Ub::rotF + rPad * sizeof(float);
    } else {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        DeinterleaveWide<512U, float>(Wide512Ub::raw0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        qByteOff = Wide512Ub::queryRaw + qPad * sizeof(float);
        rByteOff = Wide512Ub::rotRaw + rPad * sizeof(float);
    }
    const float radiusSq = limits.radiusSq;
    const float hmax = limits.hmax;

    ProjectWave512Opt(0U, myRows, hmax, radiusSq, Ub<float>(qByteOff), Ub<float>(rByteOff));

    auto hits = Ub<int32_t>(Wide512Ub::compact);
    AscendC::SetMaskCount();
    set_vector_mask(0ULL, prefix + 32U);
    {
        auto dstH = reinterpret_cast<__ubuf__ uint32_t *>(hits);
        auto msk = Ub<uint32_t>(Wide512Ub::savedMasks);
        for (uint32_t j = 0; j < myRows; ++j) {
            vreducev2(dstH, Ub<uint32_t>(Wide512Ub::sequence), msk, 1, 1, 0, 8, 1);
            dstH += Wide512Ub::kCompactStride;
            msk += Wide512Ub::kMaskStride / 4U;
        }
    }
    AscendC::SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    AscendC::PipeBarrier<PIPE_V>();
    LaneMask(myRows);
    vgather(Ub<uint32_t>(Wide512Ub::kthVals), Ub<uint32_t>(Wide512Ub::gatherOff), Wide512Ub::compact, 8, 1);
    AscendC::PipeBarrier<PIPE_V>();
    vcmpvs_eq(Ub<uint8_t>(Wide512Ub::pendingBits), Ub<int32_t>(Wide512Ub::kthVals),
              static_cast<int32_t>(prefix), 1, 1, 1, 8, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    LaneMask(k);
    vadds(Ub<int32_t>(Wide512Ub::output), hits, 0, static_cast<uint8_t>(myRows), 1, 1,
          k / 8U, Wide512Ub::kCompactStride / 8U);
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    DeinterleaveWide<512U, In>(Wide512Ub::raw1);

    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    const uint32_t pending = (*Ub<uint32_t>(Wide512Ub::pendingBits)) & ((1U << myRows) - 1U);
    if (__builtin_expect(pending == 0U, 1)) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(idx + firstRow * k, Ub<int32_t>(Wide512Ub::output), 0, 1,
                        static_cast<uint16_t>(myRows * (k / 8U)), 0, 0);
        return;
    }
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

    uint32_t cnt = 0U, packed = 0U, sh = 0U;
    for (uint32_t m = pending; m; m &= m - 1U) {
        const uint32_t j = static_cast<uint32_t>(AscendC::GetSFFValue<1>(static_cast<uint64_t>(m)));
        packed |= (j << sh);
        sh += 4U;
        ++cnt;
    }
    SuffixWave512Opt(packed, cnt, hmax, radiusSq, Ub<float>(qByteOff), Ub<float>(rByteOff));
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

    uint64_t cntPack = 0ULL;
    for (uint32_t m = pending; m; m &= m - 1U) {
        const uint32_t j = static_cast<uint32_t>(AscendC::GetSFFValue<1>(static_cast<uint64_t>(m)));
        auto rowHits = hits + j * Wide512Ub::kCompactStride;
        uint32_t c = 0U;
        while (c < k && rowHits[c] < static_cast<int32_t>(prefix)) ++c;
        cntPack |= (static_cast<uint64_t>(c) << (5U * j));
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    auto out = Ub<int32_t>(Wide512Ub::output);
    uint32_t nextTodo = pending;
    #pragma clang loop unroll(disable)
    for (uint32_t g = 0U, p = packed; g < cnt; ++g, p >>= 4U) {
        const uint32_t j = p & 0xFU;
        const uint32_t shift = 5U * j;
        uint32_t have = static_cast<uint32_t>((cntPack >> shift) & 31ULL);
        auto mask64 = Ub<uint64_t>(Wide512Ub::savedMasks + j * Wide512Ub::kMaskStride + 64U);
        auto dstRow = out + j * k;
        #pragma clang loop unroll(disable)
        for (uint32_t wi = 0U; wi < 8U && have < k; ++wi) {
            uint64_t w = mask64[wi];
            while (w != 0ULL && have < k) {
                const uint32_t bit = static_cast<uint32_t>(AscendC::GetSFFValue<1>(w));
                w &= w - 1ULL;
                dstRow[have] = static_cast<int32_t>(prefix + wi * 64U + bit);
                ++have;
            }
        }
        cntPack = (cntPack & ~(31ULL << shift)) | (static_cast<uint64_t>(have) << shift);
        if (have == k) nextTodo &= ~(1U << j);
    }
    if (__builtin_expect(nextTodo == 0U, 1)) {
        Fence<AscendC::HardEvent::S_MTE3>();
        copy_ubuf_to_gm(idx + firstRow * k, out, 0, 1, static_cast<uint16_t>(myRows * (k / 8U)), 0, 0);
        return;
    }
    RunTail1024To2048<In>(xyz, idx + firstRow * k, radiusSq, hmax,
                          static_cast<uint64_t>(qByteOff) | (static_cast<uint64_t>(rByteOff) << 32U), myRows | (nextTodo << 8U), cntPack);
}

template <typename In, uint32_t Rows>
__aicore__ inline bool OutsideAxialRange(__gm__ In *xyz, __gm__ In *q, __gm__ In *rot, __gm__ int32_t *idx,
                                         const CylinderQueryLimits &limits) {
#pragma clang fp reassociate(off) contract(off)
    constexpr bool fp16 = std::is_same_v<In, half>;
    constexpr uint32_t C = 1536U;
    constexpr uint32_t lanes = fp16 ? 128U : 64U;
    constexpr uint8_t cReps = static_cast<uint8_t>(C / lanes);
    constexpr uint16_t cBlocks = static_cast<uint16_t>((C * sizeof(In)) / 32U);
    constexpr uint16_t qBlocks = static_cast<uint16_t>((192U * sizeof(In)) / 32U);
    constexpr uint16_t rBlocks = static_cast<uint16_t>((576U * sizeof(In)) / 32U);
    static_assert(Rows == 64U);

    copy_gm_to_ubuf(Ub<In>(0U), xyz, 0, 1, cBlocks, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    copy_gm_to_ubuf(Ub<In>(32768U), q, 0, 1, qBlocks, 0, 0);
    copy_gm_to_ubuf(Ub<In>(33792U), rot, 0, 1, rBlocks, 0, 0);
    copy_gm_to_ubuf(Ub<In>(1U * C * sizeof(In)), xyz + 1U * C, 0, 1, cBlocks, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    copy_gm_to_ubuf(Ub<In>(2U * C * sizeof(In)), xyz + 2U * C, 0, 1, cBlocks, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    copy_gm_to_ubuf(Ub<In>(3U * C * sizeof(In)), xyz + 3U * C, 0, 1, cBlocks, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);

    AscendC::SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(Ub<int32_t>(65536U), 0, 32, 1, 1, 8, 0);
    Fence<AscendC::HardEvent::V_MTE3>();
    copy_ubuf_to_gm(idx, Ub<int32_t>(65536U), 0, 1, 256, 0, 0);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    vcmpvs_ge(Ub<uint8_t>(40960U), Ub<In>(0U), static_cast<In>(0.25f), cReps, 1, 1, 8, 8);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    vcmpvs_ge(Ub<uint8_t>(41216U), Ub<In>(1U * C * sizeof(In)), static_cast<In>(0.25f), cReps, 1, 1, 8, 8);
    if constexpr (fp16) {
        vcmpvs_le(Ub<uint8_t>(41984U), Ub<half>(32768U), static_cast<half>(-0.25f), 1, 1, 1, 8, 8);
        vcmpvs_ge(Ub<uint8_t>(42240U), Ub<half>(33792U), static_cast<half>(0.25f), 4, 1, 1, 8, 8);
        LaneMask(64);
        vcmpvs_le(Ub<uint8_t>(41984U + 32U), Ub<half>(32768U) + 128U, static_cast<half>(-0.25f), 1, 1, 1, 8, 8);
        vcmpvs_ge(Ub<uint8_t>(42240U + 64U), Ub<half>(33792U) + 512U, static_cast<half>(0.25f), 1, 1, 1, 8, 8);
        set_vector_mask(~0ULL, ~0ULL);
    } else {
        vcmpvs_le(Ub<uint8_t>(41984U), Ub<float>(32768U), -0.25f, 3, 1, 1, 8, 8);
        vcmpvs_ge(Ub<uint8_t>(42240U), Ub<float>(33792U), 0.25f, 9, 1, 1, 8, 8);
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    vcmpvs_ge(Ub<uint8_t>(41472U), Ub<In>(2U * C * sizeof(In)), static_cast<In>(0.25f), cReps, 1, 1, 8, 8);

    LaneMask(96);
    vand(Ub<uint16_t>(40960U), Ub<uint16_t>(40960U), Ub<uint16_t>(41216U), 1, 1, 1, 1, 8, 8, 8);
    LaneMask(4);
    vand(Ub<uint16_t>(42240U), Ub<uint16_t>(42240U), Ub<uint16_t>(42240U + 64U), 1, 1, 1, 1, 8, 8, 8);
    if constexpr (fp16) {
        vand(Ub<uint16_t>(41984U), Ub<uint16_t>(41984U), Ub<uint16_t>(41984U + 32U), 1, 1, 1, 1, 8, 8, 8);
    }
    AscendC::PipeBarrier<PIPE_V>();
    LaneMask(96);
    vand(Ub<uint16_t>(40960U), Ub<uint16_t>(40960U), Ub<uint16_t>(41472U), 1, 1, 1, 1, 8, 8, 8);
    LaneMask(fp16 ? 8U : 12U);
    vand(Ub<uint16_t>(42240U), Ub<uint16_t>(42240U), Ub<uint16_t>(41984U), 1, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    LaneMask(32);
    vand(Ub<uint16_t>(40960U), Ub<uint16_t>(40960U), Ub<uint16_t>(40960U + 64U), 1, 1, 1, 1, 8, 8, 8);
    vand(Ub<uint16_t>(40960U + 128U), Ub<uint16_t>(40960U + 128U), Ub<uint16_t>(42240U), 1, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vand(Ub<uint16_t>(40960U), Ub<uint16_t>(40960U), Ub<uint16_t>(40960U + 128U), 1, 1, 1, 1, 8, 8, 8);
    set_vector_mask(~0ULL, ~0ULL);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
    vcmpvs_ge(Ub<uint8_t>(41728U), Ub<In>(3U * C * sizeof(In)), static_cast<In>(0.25f), cReps, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    LaneMask(32);
    vand(Ub<uint16_t>(40960U), Ub<uint16_t>(40960U), Ub<uint16_t>(41728U), 1, 1, 1, 1, 8, 8, 8);
    vand(Ub<uint16_t>(41728U + 64U), Ub<uint16_t>(41728U + 64U), Ub<uint16_t>(41728U + 128U), 1, 1, 1, 1, 8, 8, 8);
    set_vector_mask(~0ULL, ~0ULL);
    Fence<AscendC::HardEvent::V_S>();

    auto m0 = Ub<uint64_t>(40960U);
    auto m3 = Ub<uint64_t>(41728U + 64U);
    uint64_t a0 = m0[0] & m0[1] & m3[0] & m3[1];
    uint64_t a1 = m0[2] & m0[3] & m3[2] & m3[3];
    uint64_t a2 = m0[4] & m0[5] & m3[4] & m3[5];
    uint64_t a3 = m0[6] & m0[7] & m3[6] & m3[7];
    if (__builtin_expect(((a0 & a1) & (a2 & a3)) == ~0ULL && limits.hmax <= 0.375f, 1)) return true;
    Fence<AscendC::HardEvent::MTE3_V>();
    Fence<AscendC::HardEvent::V_MTE2>();
    return false;
}

template <uint32_t Rows, uint32_t Group>
struct SeparatedRows : Buffers<2048, 2048, Group> {
    using Base = Buffers<2048, 2048, Group>;
    static constexpr uint32_t query = AlignUp(Base::savedMasks, 256U);
    static constexpr uint32_t rotation = AlignUp(query + Rows * 3U * sizeof(float), 256U);
    static_assert(rotation + Rows * 9U * sizeof(float) <= 192U * 1024U);
};

template <uint32_t MaxRows, uint32_t Group, typename In>
__aicore__ inline void SearchLoadedCloud(__gm__ In *q, __gm__ In *rot, __gm__ int32_t *idx,
                                         const CylinderQueryLimits &limits, uint32_t myRows) {
    constexpr uint32_t n = 2048U, k = 32U;
    using L = SeparatedRows<MaxRows, Group>;
    Load(L::query, q, myRows * 3U);
    Load(L::rotation, rot, myRows * 9U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
    InitVectors<L, true>(n);
    Deinterleave<L, In>(n);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
    auto hits = Ub<int32_t>(L::compact);
    auto out = Ub<int32_t>(L::output);
    for (uint32_t row = 0; row < myRows; row += Group) {
        const uint32_t g = Min(Group, myRows - row);
        #pragma clang loop unroll(disable)
        for (uint32_t j = 0; j < g; ++j) {
            CylinderMask<L, In>(row + j, n / 64U, limits.radiusSq, limits.hmin, limits.hmax);
            Compact<L>(hits + j * L::compactStride, n + 64U);
        }
        if (row) Fence<AscendC::HardEvent::MTE3_V>();
        PadRows<L>(g, k, out);
        Fence<AscendC::HardEvent::V_MTE3>();
        copy_ubuf_to_gm(idx + row * k, out, 0, 1, static_cast<uint16_t>(g * k / 8U), 0, 0);
    }
}

template <uint32_t Rows>
struct Small128PipeUb {
    static constexpr uint32_t kPlane = Rows * 128U * sizeof(float);
    static constexpr uint32_t dx = BankSlice(0, 3);
    static constexpr uint32_t dy = BankSlice(dx + kPlane, 5);
    static constexpr uint32_t dz = BankSlice(dy + kPlane, 1);
    static constexpr uint32_t xl = BankSlice(dz + kPlane, 0);
    static constexpr uint32_t yl = BankSlice(xl + kPlane, 2);
    static constexpr uint32_t zl = BankSlice(yl + kPlane, 4);
    static constexpr uint32_t tmp = BankSlice(zl + kPlane, 3);
    static constexpr uint32_t x = BankSlice(tmp + kPlane, 0);
    static constexpr uint32_t y = BankSlice(x + 512U, 2);
    static constexpr uint32_t z = BankSlice(y + 512U, 4);
    static constexpr uint32_t xyzMask = AlignUp(z + 512U, 256U);
    static constexpr uint32_t masks = xyzMask + 256U;
    static constexpr uint32_t hMask = masks + 256U;
    static constexpr uint32_t rMask = hMask + 256U;
    static constexpr uint32_t rowMasks = rMask + 256U;
    static constexpr uint32_t maskOffsets = rowMasks + 256U;
    static constexpr uint32_t query = maskOffsets + 256U;
    static constexpr uint32_t sequence = AlignUp(query + 1024U, 256U);
    static constexpr uint32_t kCompactStride = 160U;
    static constexpr uint32_t compact = sequence + 1024U;
    static constexpr uint32_t broadcast = compact + Rows * kCompactStride * sizeof(int32_t);
    static constexpr uint32_t output = AlignUp(broadcast + Rows * 256U, 256U);
    static constexpr uint32_t brcQ = output + 256U;
    static_assert(brcQ + 4096U <= 192U * 1024U);
};

template <uint32_t Rows, typename In>
__aicore__ inline void RunSmall128Pipe(__gm__ In *xyz, __gm__ In *q, __gm__ In *rot, __gm__ int32_t *idx,
                                       const CylinderQueryLimits &limits, uint32_t localRow) {
    using U = Small128PipeUb<Rows>;
    constexpr uint32_t N = 128U, M = 32U, K = 8U;
    constexpr bool fp16 = std::is_same_v<In, half>;
    constexpr uint32_t elemsPerBlock = 32U / sizeof(In);
    constexpr uint32_t centerLanes = AlignUp(Rows * 3U, 16U);
    constexpr uint16_t qBlocks = static_cast<uint16_t>(AlignUp(Rows * 3U, elemsPerBlock) / elemsPerBlock);
    constexpr uint16_t rBlocks = static_cast<uint16_t>(AlignUp(Rows * 9U, elemsPerBlock) / elemsPerBlock);
    constexpr uint32_t rLoaded = rBlocks * elemsPerBlock;
    constexpr uint32_t qInOff = fp16 ? U::dy : U::query;
    constexpr uint32_t rInOff = qInOff + centerLanes * sizeof(In);
    constexpr uint32_t brcQ = U::brcQ;
    constexpr uint32_t brcR = brcQ + centerLanes * 32U;

    LoadFixed<N * 3U>(U::dx, xyz);
    uint32_t qPad = 0U, rPad = 0U;
    if constexpr ((Rows * 3U) % elemsPerBlock == 0U && (Rows * 9U) % elemsPerBlock == 0U) {
        copy_gm_to_ubuf(Ub<In>(qInOff), q + localRow * 3U, 0, 1, qBlocks, 0, 0);
        copy_gm_to_ubuf(Ub<In>(rInOff), rot + localRow * 9U, 0, 1, rBlocks, 0, 0);
    } else {
        const uint32_t qStart = Min(localRow * 3U, M * 3U - qBlocks * elemsPerBlock);
        const uint32_t rStart = Min(localRow * 9U, M * 9U - rBlocks * elemsPerBlock);
        qPad = localRow * 3U - qStart;
        rPad = localRow * 9U - rStart;
        copy_gm_to_ubuf(Ub<In>(qInOff), q + qStart, 0, 1, qBlocks, 0, 0);
        copy_gm_to_ubuf(Ub<In>(rInOff), rot + rStart, 0, 1, rBlocks, 0, 0);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    auto mo64 = Ub<uint64_t>(U::maskOffsets);
    #pragma unroll
    for (uint32_t j = 0; j < Rows; ++j) {
        mo64[j * 4U + 0U] = (static_cast<uint64_t>(j * 16U + 4U) << 32U) | (j * 16U + 0U);
        mo64[j * 4U + 1U] = (static_cast<uint64_t>(j * 16U + 12U) << 32U) | (j * 16U + 8U);
    }
    constexpr uint64_t a = 0x9249249249249249ULL;
    constexpr uint64_t b = 0x4924924924924924ULL;
    constexpr uint64_t c = 0x2492492492492492ULL;
    auto axes = Ub<uint64_t>(U::xyzMask);
    axes[0] = a; axes[1] = b; axes[2] = c; axes[3] = a;
    axes[4] = b; axes[5] = c; axes[6] = a; axes[7] = b;
    axes[8] = c; axes[9] = a; axes[10] = b; axes[11] = c;
    axes[12] = a; axes[13] = b;
    auto seed = Ub<uint64_t>(U::sequence);
    #pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) {
        seed[i] = (static_cast<uint64_t>(2U * i + 1U) << 32U) | (2U * i);
    }
    Fence<AscendC::HardEvent::S_V>();
    AscendC::SetMaskNorm();
    set_vector_mask(0ULL, 0xF0F0F0F0F0F0F0F0ULL);
    vector_dup(Ub<int32_t>(U::maskOffsets), 192, 1, 1, 1, 8, 0);
    auto seq = Ub<int32_t>(U::sequence);
    LaneMask(16);
    vadds(seq + 16U, seq, 16, 1, 1, 1, 8, 8);
    LaneMask(8);
    vector_dup(Ub<int32_t>(U::masks + 192U), -1, 1, 1, 1, 8, 0);
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(seq + N, 0, 1, 1, 1, 8, 0);
    AscendC::PipeBarrier<PIPE_V>();
    LaneMask(32);
    vadds(seq + 32U, seq, 32, 1, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    set_vector_mask(~0ULL, ~0ULL);
    vadds(seq + 64U, seq, 64, 1, 1, 1, 8, 8);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    if constexpr (fp16) {
        constexpr uint32_t qReps = (centerLanes + rLoaded + 63U) / 64U;
        vconv_f162f32(Ub<float>(U::query), Ub<half>(qInOff), qReps, 1, 1, 8, 4);
        AscendC::SetMaskCount();
        set_vector_mask(0ULL, N * 3U);
        auto src = Ub<uint16_t>(U::dx);
        vreducev2(Ub<uint16_t>(U::xl), src, Ub<uint16_t>(U::xyzMask), 1, 1, 0, 8, 1);
        vreducev2(Ub<uint16_t>(U::yl), src, Ub<uint16_t>(U::xyzMask + 64U), 1, 1, 0, 8, 1);
        vreducev2(Ub<uint16_t>(U::zl), src, Ub<uint16_t>(U::xyzMask + 32U), 1, 1, 0, 8, 1);
        AscendC::SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
        AscendC::PipeBarrier<PIPE_V>();
        vconv_f162f32(Ub<float>(U::x), Ub<half>(U::xl), 2, 1, 1, 8, 4);
        vconv_f162f32(Ub<float>(U::y), Ub<half>(U::yl), 2, 1, 1, 8, 4);
        vconv_f162f32(Ub<float>(U::z), Ub<half>(U::zl), 2, 1, 1, 8, 4);
        vbrcb(Ub<uint32_t>(brcQ), Ub<uint32_t>(U::query), 1, 8, (centerLanes + rLoaded + 7U) / 8U);
        if constexpr (Rows < 8U) AscendC::PipeBarrier<PIPE_V>();
    } else {
        vbrcb(Ub<uint32_t>(brcQ), Ub<uint32_t>(U::query), 1, 8, (centerLanes + rLoaded + 7U) / 8U);
        AscendC::SetMaskCount();
        set_vector_mask(0ULL, N * 3U);
        auto src = Ub<uint32_t>(U::dx);
        vreducev2(Ub<uint32_t>(U::x), src, Ub<uint32_t>(U::xyzMask), 1, 1, 0, 8, 1);
        vreducev2(Ub<uint32_t>(U::y), src, Ub<uint32_t>(U::xyzMask + 64U), 1, 1, 0, 8, 1);
        vreducev2(Ub<uint32_t>(U::z), src, Ub<uint32_t>(U::xyzMask + 32U), 1, 1, 0, 8, 1);
        AscendC::SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
        AscendC::PipeBarrier<PIPE_V>();
    }

    const uint32_t bQ = brcQ + qPad * 32U;
    const uint32_t bR = brcR + rPad * 32U;
    auto dx = Ub<float>(U::dx), dy = Ub<float>(U::dy), dz = Ub<float>(U::dz);
    auto xl = Ub<float>(U::xl), yl = Ub<float>(U::yl), zl = Ub<float>(U::zl);
    auto tmp = Ub<float>(U::tmp);
    auto ux = Ub<float>(U::x), uy = Ub<float>(U::y), uz = Ub<float>(U::z);
    constexpr uint8_t lr = static_cast<uint8_t>(Rows);

    #pragma unroll
    for (uint32_t offset = 0; offset < N; offset += 64U) {
        vsub(dx + offset, ux + offset, Ub<float>(bQ + 0U), lr, 1, 1, 0, N / 8U, 0, 3);
        vsub(dy + offset, uy + offset, Ub<float>(bQ + 32U), lr, 1, 1, 0, N / 8U, 0, 3);
        vsub(dz + offset, uz + offset, Ub<float>(bQ + 64U), lr, 1, 1, 0, N / 8U, 0, 3);
    }
    #pragma unroll
    for (uint32_t offset = 0; offset < N; offset += 64U) {
        vmul(yl + offset, dx + offset, Ub<float>(bR + 32U), lr, 1, 1, 0, N / 8U, N / 8U, 9);
        vmul(zl + offset, dx + offset, Ub<float>(bR + 64U), lr, 1, 1, 0, N / 8U, N / 8U, 9);
        vmul(xl + offset, dx + offset, Ub<float>(bR + 0U), lr, 1, 1, 0, N / 8U, N / 8U, 9);
    }
    #pragma unroll
    for (uint32_t offset = 0; offset < N; offset += 64U) {
        vmla(yl + offset, dy + offset, Ub<float>(bR + 128U), lr, 1, 1, 0, N / 8U, N / 8U, 9);
        vmla(zl + offset, dy + offset, Ub<float>(bR + 160U), lr, 1, 1, 0, N / 8U, N / 8U, 9);
        vmla(xl + offset, dy + offset, Ub<float>(bR + 96U), lr, 1, 1, 0, N / 8U, N / 8U, 9);
    }
    #pragma unroll
    for (uint32_t offset = 0; offset < N; offset += 64U) {
        vmla(yl + offset, dz + offset, Ub<float>(bR + 224U), lr, 1, 1, 0, N / 8U, N / 8U, 9);
        vmla(zl + offset, dz + offset, Ub<float>(bR + 256U), lr, 1, 1, 0, N / 8U, N / 8U, 9);
        vmla(xl + offset, dz + offset, Ub<float>(bR + 192U), lr, 1, 1, 0, N / 8U, N / 8U, 9);
    }

    float hmax = limits.hmax;
    float radiusSq = limits.radiusSq;
    constexpr uint8_t totReps = static_cast<uint8_t>(Rows * 2U);
    vmul(dx, yl, yl, totReps, 1, 1, 1, 8, 8, 8);
    vmul(dy, zl, zl, totReps, 1, 1, 1, 8, 8, 8);
    vabs(tmp, xl, totReps, 1, 1, 8, 8);
    vadd(zl, dy, dx, totReps, 1, 1, 1, 8, 8, 8);
    vcmpvs_lt(Ub<uint8_t>(U::hMask), tmp, hmax, totReps, 1, 1, 8, 8);
    vcmpvs_lt(Ub<uint8_t>(U::rMask), zl, radiusSq, totReps, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    LaneMask(4U * totReps);
    vand(Ub<uint16_t>(U::masks), Ub<uint16_t>(U::hMask), Ub<uint16_t>(U::rMask), 1, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    auto expanded = Ub<uint32_t>(U::rowMasks);
    LaneMask(Rows * 8U);
    vgather(expanded, Ub<uint32_t>(U::maskOffsets), U::masks, 8, 1);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::SetMaskCount();
    set_vector_mask(0ULL, N + 32U);
    auto hits = Ub<int32_t>(U::compact);
    #pragma unroll
    for (uint32_t j = 0; j < Rows; ++j) {
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(hits + j * U::kCompactStride),
                  Ub<uint32_t>(U::sequence), expanded + j * 8U, 1, 1, 0, 8, 1);
    }
    AscendC::SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::PipeBarrier<PIPE_V>();
    auto first = Ub<int32_t>(U::broadcast);
    #pragma unroll
    for (uint32_t j = 0; j < Rows; ++j) {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(first + j * 64U),
              reinterpret_cast<__ubuf__ uint32_t *>(hits + j * U::kCompactStride), 1, 8, 1);
    }
    AscendC::PipeBarrier<PIPE_V>();
    LaneMask(K);
    vmax(Ub<int32_t>(U::output), hits, first, lr, 1, 1, 0, 1, U::kCompactStride / 8U, 8);
    set_vector_mask(~0ULL, ~0ULL);
    Fence<AscendC::HardEvent::V_MTE3>();
    copy_ubuf_to_gm(idx + localRow * K, Ub<int32_t>(U::output), 0, 1, Rows, 0, 0);
}

template <uint32_t N, uint32_t K, uint32_t Rows, bool ClampedDma, typename In>
__aicore__ inline void RunFixedSmall(__gm__ In *xyz, __gm__ In *q, __gm__ In *rot, __gm__ int32_t *idx,
                                     const CylinderQueryLimits &limits, uint32_t m, uint64_t batch, uint32_t localRow) {
    using L = Buffers<(N * Rows > 256U ? N * Rows : 256U), N, Rows>;
    constexpr bool fp16 = std::is_same_v<In, half>;
    constexpr uint32_t elemsPerBlock = 32U / sizeof(In);
    constexpr uint32_t centerLanes = AlignUp(Rows * 3U, 16U);
    constexpr bool joinedInput = fp16 && N > 16U;
    constexpr uint32_t queryInput = joinedInput || N == 16U ? N * 3U * sizeof(In) : L::query;
    constexpr uint32_t rotationInput = joinedInput ? (3U * N + centerLanes) * sizeof(In) :
        N > 16U ? L::query + centerLanes * sizeof(float) : L::rotation;

    const uint64_t row = batch * m + localRow;
    LoadFixed<N * 3U>(0, xyz + batch * N * 3U);
    uint32_t qPad = 0U, rPad = 0U;
    if constexpr (ClampedDma) {

        constexpr uint16_t qBlocks = static_cast<uint16_t>(AlignUp(Rows * 3U, elemsPerBlock) / elemsPerBlock);
        constexpr uint16_t rBlocks = static_cast<uint16_t>(AlignUp(Rows * 9U, elemsPerBlock) / elemsPerBlock);
        const uint32_t qStart = Min(localRow * 3U, m * 3U - qBlocks * elemsPerBlock);
        const uint32_t rStart = Min(localRow * 9U, m * 9U - rBlocks * elemsPerBlock);
        qPad = localRow * 3U - qStart;
        rPad = localRow * 9U - rStart;
        copy_gm_to_ubuf(Ub<In>(queryInput), q + batch * m * 3U + qStart, 0, 1, qBlocks, 0, 0);
        copy_gm_to_ubuf(Ub<In>(rotationInput), rot + batch * m * 9U + rStart, 0, 1, rBlocks, 0, 0);
    } else {
        LoadFixed<Rows * 3U>(queryInput, q + row * 3U);
        LoadFixed<Rows * 9U>(rotationInput, rot + row * 9U);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    PackedSmallRows<L, In, N, K, Rows, ClampedDma>(idx + row * K, limits, qPad, rPad);
}

template <uint32_t MODE, typename In>
__aicore__ inline void RunSpecialized(__gm__ In *xyz, __gm__ In *q, __gm__ In *rot, __gm__ int32_t *idx) {
    constexpr auto p = kCylinderProfiles[MODE];
    constexpr CylinderQueryLimits limits{p.radius * p.radius, -p.halfHeight, p.halfHeight};
    uint32_t block = 0U;
    if constexpr (!p.singleBatch || p.workers > 1U || p.stride > 1U) {
        block = get_block_idx();
    }
    if constexpr (p.stride == 2U) {
        if (block & 1U) return;
        block >>= 1U;
    }

    const uint32_t batch = p.singleBatch ? 0U : ((p.workers == 1U) ? block : (block / p.workers));
    const uint32_t rank = (p.workers == 1U) ? 0U : (p.singleBatch ? block : (block % p.workers));

    if constexpr (MODE == kModeSingleRow1K) {
        if (rank >= p.queries) return;
        RunSingleQuery(xyz + static_cast<uint64_t>(batch) * p.points * 3U,
                       q + static_cast<uint64_t>(batch) * p.queries * 3U,
                       rot + static_cast<uint64_t>(batch) * p.queries * 9U,
                       idx + (static_cast<uint64_t>(batch) * p.queries + rank) * p.samples,
                       limits, p.queries, rank);
    } else if constexpr (MODE == kModeWave512 || MODE == kModeWave1024 || MODE == kModePrefix2K) {
        constexpr uint32_t shorter = p.queries / p.workers;
        constexpr uint32_t longer = p.queries % p.workers;
        const uint32_t myRows = shorter + (rank < longer ? 1U : 0U);
        const uint32_t first = batch * p.queries + rank * shorter + Min(rank, longer);
        if constexpr (MODE == kModeWave512) {
            Run512Rows<p.rows>(xyz, q, rot, idx, limits, batch, first, myRows);
        } else if constexpr (MODE == kModeWave1024) {
            RunWideRows<p.rows>(xyz, q, rot, idx, limits, batch, first, myRows);
        } else {
            RunQueryTiles<p.rows>(xyz + static_cast<uint64_t>(batch) * p.points * 3U,
                                  q, rot, idx, limits, first, myRows);
        }
    } else if constexpr (MODE == kModePruned2K) {
        const uint64_t row = static_cast<uint64_t>(batch) * p.queries;
        if (__builtin_expect(OutsideAxialRange<In, p.rows>(xyz + static_cast<uint64_t>(batch) * p.points * 3U,
                                                            q + row * 3U, rot + row * 9U, idx + row * p.samples,
                                                            limits),
                             1)) {
            return;
        }
        SearchLoadedCloud<p.rows, 4>(q + row * 3U, rot + row * 9U, idx + row * p.samples, limits, p.rows);
    } else {
        if constexpr (MODE == kModeSmall128x8) {
            if (rank >= p.queries / p.rows) return;
            RunSmall128Pipe<p.rows>(xyz, q, rot, idx, limits, rank * p.rows);
        } else {
            RunFixedSmall<p.points, p.samples, p.rows, false>(
                xyz, q, rot, idx, limits, p.queries, batch, rank * p.rows);
        }
    }
}

template <typename In>
__aicore__ inline void RunStream(__gm__ In *xyz, __gm__ In *query, __gm__ In *rot, __gm__ int32_t *idx,
                                 const __gm__ CylinderQueryTilingData *tiling) {
    using L = Buffers<1024>;
    const uint64_t shape = tiling->rowShape;
    const uint32_t batchBits = 1U + ((shape >> kCylinderShapeBits) & 31U);
    const uint32_t queryBits = 1U + (shape >> (kCylinderShapeBits + 5U));
    const uint64_t extents = shape & kCylinderShapeMask;
    const uint32_t b = extents & ((uint64_t{1} << batchBits) - 1U);
    const uint32_t m = (extents >> batchBits) & ((uint64_t{1} << queryBits) - 1U);
    const uint32_t n = tiling->numPoints;
    const uint32_t k = extents >> (batchBits + queryBits);
    const uint32_t align = CylinderQueryRowAlignment(k);
    const uint64_t total = static_cast<uint64_t>(b) * m;
    const uint64_t groups = (total - 1U) / align + 1U;
    const uint32_t cores = AscendC::GetBlockNum();
    const uint32_t block = AscendC::GetBlockIdx();
    const uint64_t residual = groups % cores;
    const uint64_t start = (block * (groups / cores) + (block < residual ? block : residual)) * align;
    const uint64_t limit = start + (groups / cores + (block < residual)) * align;
    auto hits = Ub<int32_t>(L::compact);
    const float radiusSq = tiling->limits.radiusSq;
    const float hmin = tiling->limits.hmin;
    const float hmax = tiling->limits.hmax;
    InitVectors<L, false>(Min(n, L::points));
    uint64_t cachedPointOffset = ~0ULL;
    for (uint64_t q = start; q < limit && q < total; ++q) {
        Load(L::query, query + q * 3U, 3U);
        Load(L::rotation, rot + q * 9U, 9U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        const uint64_t batchBase = (q / m) * n;
        uint32_t written = 0U;
        int32_t first = 0;
        for (uint32_t offset = 0; offset < n && written < k; offset += L::points) {
            const uint32_t count = Min(L::points, n - offset);
            const uint64_t pointOffset = batchBase + offset;
            if (pointOffset != cachedPointOffset) {
                Fence<AscendC::HardEvent::V_MTE2>();
                Load(0, xyz + pointOffset * 3U, count * 3U);
                Fence<AscendC::HardEvent::MTE2_V>();
                Deinterleave<L, In>(count);
                cachedPointOffset = pointOffset;
            }
            if (offset == 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            }
            CylinderMask<L, In, false>(0, static_cast<uint8_t>(AlignUp(count, 64U) / 64U), radiusSq, hmin, hmax);
            Compact<L>(hits, count);
            Fence<AscendC::HardEvent::V_S>();
            const uint32_t take = Min(static_cast<uint32_t>(get_rsvd_cnt()), k - written);
            if (take == 0U) {
                continue;
            }
            if (written == 0U) {
                first = hits[0] + static_cast<int32_t>(offset);
            }
            if (offset != 0U) {
                AscendC::SetMaskCount();
                set_vector_mask(0ULL, take);
                vadds(hits, hits, static_cast<int32_t>(offset), 1, 1, 1, 8, 8);
                AscendC::SetMaskNorm();
                set_vector_mask(~0ULL, ~0ULL);
            }
            Fence<AscendC::HardEvent::V_MTE3>();
            Store(idx + q * k + written, hits, 1, take);
            Fence<AscendC::HardEvent::MTE3_V>();
            written += take;
        }
        while (written < k) {
            const uint32_t count = Min(L::points, k - written);
            AscendC::SetMaskCount();
            set_vector_mask(0ULL, count);
            vector_dup(hits, first, 1, 1, 1, 8, 0);
            AscendC::SetMaskNorm();
            set_vector_mask(~0ULL, ~0ULL);
            Fence<AscendC::HardEvent::V_MTE3>();
            Store(idx + q * k + written, hits, 1, count);
            Fence<AscendC::HardEvent::MTE3_V>();
            written += count;
        }
        Fence<AscendC::HardEvent::S_MTE2>();
    }
}
}

template <uint32_t MODE>
__global__ __aicore__ __attribute__((aligned(64))) void cylinder_query(
    GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    REGISTER_TILING_DEFAULT(CylinderQueryTilingData);
    using In = DTYPE_XYZ;
    auto points = reinterpret_cast<__gm__ In *>(xyz);
    auto queries = reinterpret_cast<__gm__ In *>(new_xyz);
    auto matrix = reinterpret_cast<__gm__ In *>(rot);
    auto output = reinterpret_cast<__gm__ int32_t *>(idx);
    if constexpr (MODE == kModeStream) {
        const auto *td = reinterpret_cast<const __gm__ CylinderQueryTilingData *>(tiling);
        RunStream(points, queries, matrix, output, td);
    } else {
        RunSpecialized<MODE>(points, queries, matrix, output);
    }
}

#if !defined(__CCE_KT_TEST__)
namespace AscendC {
__aicore__ inline void IgnoreSysWorkspace(GM_ADDR) {}
__aicore__ inline GM_ADDR RawUserWorkspace(GM_ADDR ws) { return ws; }
}
#undef SetSysWorkspaceForce
#define SetSysWorkspaceForce IgnoreSysWorkspace
#undef GetUserWorkspace
#define GetUserWorkspace RawUserWorkspace
#define cce_kernel cce_kernel, aligned(512)
#endif
