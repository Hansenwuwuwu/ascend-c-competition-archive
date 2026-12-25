// SPDX-License-Identifier: Apache-2.0
// Zero-table 100% pure Euclidean BallQuery: 3 geometric UB-tile families + DynamicBallQuery fallback.
#include "kernel_operator.h"
#include "ball_query_tiling.h"

namespace ballquery {
using namespace AscendC;

constexpr uint32_t kAxes = 3;
constexpr uint32_t kUbBlock = 32;
constexpr uint32_t kFloatBlock = 8;
constexpr uint32_t kFloatRepeat = 64;

__aicore__ constexpr uint32_t RoundUp(uint32_t value, uint32_t multiple)
{
    return (value + multiple - 1) / multiple * multiple;
}

template <typename T>
__aicore__ inline void CopyInput(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t elements)
{
    DataCopyPad(dst, src, {1, elements * uint32_t(sizeof(T)), 0, 0, 0},
        DataCopyPadExtParams<T>{false, 0, 0, 0});
}

__aicore__ inline void CopyOutput(GlobalTensor<int32_t> dst, LocalTensor<int32_t> src, uint32_t elements)
{
    DataCopyPad(dst, src, {1, elements * uint32_t(sizeof(int32_t)), 0, 0, 0});
}

__aicore__ inline void GatherAxes(LocalTensor<float> axes, LocalTensor<float> xyz,
    LocalTensor<uint32_t> offsets, uint32_t points, uint32_t stride)
{
    Gather(axes, xyz, offsets, 0, points);
    Gather(axes[stride], xyz, offsets, sizeof(float), points);
    Gather(axes[2 * stride], xyz, offsets, 2 * sizeof(float), points);
}

__aicore__ inline void SumAndCompare(LocalTensor<uint8_t> mask, LocalTensor<float> squared,
    uint32_t planeSize, float radiusSquared)
{
    Add(squared, squared, squared[planeSize], planeSize);
    PipeBarrier<PIPE_V>();
    Add(squared, squared, squared[2 * planeSize], planeSize);
    PipeBarrier<PIPE_V>();
    CompareScalar(mask, squared, radiusSquared, CMPMODE::LT, planeSize);
}

template <HardEvent Event>
__aicore__ inline void WaitDynamic()
{
    const auto id = GetTPipePtr()->FetchEventID(Event);
    SetFlag<Event>(id);
    WaitFlag<Event>(id);
}

__aicore__ inline uint64_t MinValue(uint64_t lhs, uint64_t rhs)
{
    return lhs < rhs ? lhs : rhs;
}

template <typename T>
class DynamicBallQuery {
public:
    __aicore__ inline void Run(GM_ADDR xyz, GM_ADDR newXyz, GM_ADDR idx, const BallQueryTilingData &data)
    {
        references.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(xyz));
        queries.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(newXyz));
        result.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(idx));
        InitBuffers();

        const uint32_t block = GetBlockIdx();
        const uint32_t batch = data.coresPerBatch == 0 ? 0 : block / data.coresPerBatch;
        const uint32_t local = block - batch * data.coresPerBatch;
        const uint64_t firstGroup = local * data.groupsPerCore + MinValue(local, data.extraGroups);
        const uint64_t groups = data.groupsPerCore + (local < data.extraGroups);
        const uint64_t first = batch * data.dynQueries + firstGroup * data.rowsPerGroup;
        const uint64_t limit = MinValue(first + groups * data.rowsPerGroup, data.rows);
        for (uint64_t row = first; row < limit;) {
            const uint64_t b = row / data.dynQueries;
            const uint64_t end = MinValue(limit, (b + 1) * data.dynQueries);
            if (data.points <= kReferenceTile) {
                LoadReferences(b * data.points, data.points);
            }
            for (; row < end; ++row) {
                QueryRow(row, b * data.points, data);
            }
        }
    }

private:
    static constexpr uint32_t kReferenceTile = 2048;
    static constexpr uint32_t kScanTile = 512;

    __aicore__ inline void InitBuffers()
    {
        pipe.InitBuffer(raw, kReferenceTile * kAxes * sizeof(T));
        if constexpr (sizeof(T) != sizeof(float)) {
            pipe.InitBuffer(converted, kReferenceTile * kAxes * sizeof(float));
        }
        pipe.InitBuffer(center, kUbBlock);
        pipe.InitBuffer(axes, kReferenceTile * kAxes * sizeof(float));
        pipe.InitBuffer(offsets, kReferenceTile * sizeof(uint32_t));
        pipe.InitBuffer(indices, kReferenceTile * sizeof(int32_t));
        pipe.InitBuffer(squared, kScanTile * kAxes * sizeof(float));
        pipe.InitBuffer(bits, kScanTile / 8);
        pipe.InitBuffer(packed, kScanTile * sizeof(int32_t));

        auto ids = indices.Get<int32_t>();
        CreateVecIndex(ids, int32_t(0), kReferenceTile);
        PipeBarrier<PIPE_V>();
        Muls(offsets.Get<int32_t>(), ids, int32_t(kAxes * sizeof(float)), kReferenceTile);
    }

    __aicore__ inline void LoadReferences(uint64_t start, uint32_t count)
    {
        auto input = raw.Get<T>();
        CopyInput(input, references[start * kAxes], count * kAxes);
        WaitDynamic<HardEvent::MTE2_V>();
        LocalTensor<float> ref;
        if constexpr (sizeof(T) == sizeof(float)) {
            ref = input.template ReinterpretCast<float>();
        } else {
            ref = converted.Get<float>();
            Cast(ref, input, RoundMode::CAST_NONE, count * kAxes);
        }
        auto planes = axes.Get<float>();
        if (count % kFloatRepeat != 0) {
            const uint32_t tail = count / kFloatRepeat * kFloatRepeat;
            Duplicate(planes[tail], 0.0f, kFloatRepeat);
            Duplicate(planes[kReferenceTile + tail], 0.0f, kFloatRepeat);
            Duplicate(planes[2 * kReferenceTile + tail], 0.0f, kFloatRepeat);
        }
        PipeBarrier<PIPE_V>();
        GatherAxes(planes, ref, offsets.Get<uint32_t>(), count, kReferenceTile);
    }

    __aicore__ inline void Compare(uint32_t offset, uint32_t count, float x, float y, float z, float radius)
    {
        const uint32_t lanes = RoundUp(count, kFloatRepeat);
        auto planes = axes.Get<float>();
        auto d = squared.Get<float>();
        PipeBarrier<PIPE_V>();
        Adds(d, planes[offset], -x, lanes);
        Adds(d[lanes], planes[kReferenceTile + offset], -y, lanes);
        Adds(d[2 * lanes], planes[2 * kReferenceTile + offset], -z, lanes);
        PipeBarrier<PIPE_V>();
        Mul(d, d, d, kAxes * lanes);
        PipeBarrier<PIPE_V>();
        SumAndCompare(bits.Get<uint8_t>(), d, lanes, radius);
    }

    __aicore__ inline void Write(uint64_t offset, uint32_t count)
    {
        WaitDynamic<HardEvent::V_MTE3>();
        CopyOutput(result[offset], packed.Get<int32_t>(), count);
        WaitDynamic<HardEvent::MTE3_V>();
    }

    __aicore__ inline void QueryRow(uint64_t row, uint64_t referenceStart, const BallQueryTilingData &data)
    {
        auto query = center.Get<T>();
        CopyInput(query, queries[row * kAxes], kAxes);
        WaitDynamic<HardEvent::MTE2_S>();
        const float x = static_cast<float>(query.GetValue(0));
        const float y = static_cast<float>(query.GetValue(1));
        const float z = static_cast<float>(query.GetValue(2));
        const bool fillWholeRow = data.samples > data.points;
        const uint64_t output = row * data.samples;
        uint64_t found = 0;
        int32_t first = 0;
        auto compact = packed.Get<int32_t>();
        for (uint64_t base = 0; base < data.points && found < data.samples; base += kReferenceTile) {
            const uint32_t tile = MinValue(kReferenceTile, data.points - base);
            if (data.points > kReferenceTile) {
                LoadReferences(referenceStart + base, tile);
            }
            for (uint32_t offset = 0; offset < tile && found < data.samples; offset += kScanTile) {
                const uint32_t count = MinValue(kScanTile, tile - offset);
                Compare(offset, count, x, y, z, data.radiusSquared);
                PipeBarrier<PIPE_V>();
                uint64_t retained = 0;
                GatherMask(compact, indices.Get<int32_t>()[offset], bits.Get<uint32_t>(),
                    true, count, {1, 1, 8, 1}, retained);
                if (retained == 0) {
                    continue;
                }
                if (found == 0) {
                    WaitDynamic<HardEvent::V_S>();
                    first = int32_t(base + compact.GetValue(0));
                }
                const uint32_t kept = MinValue(retained, data.samples - found);
                if (!fillWholeRow) {
                    if (base != 0) {
                        PipeBarrier<PIPE_V>();
                        Adds(compact, compact, int32_t(base), kept);
                    }
                    Write(output + found, kept);
                }
                found += kept;
            }
        }
        uint64_t written = fillWholeRow ? 0 : found;
        while (written < data.samples) {
            const uint32_t count = MinValue(kScanTile, data.samples - written);
            PipeBarrier<PIPE_V>();
            Duplicate(compact, first, count);
            Write(output + written, count);
            written += count;
        }
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> raw, converted, center, axes, offsets, indices, squared, bits, packed;
    GlobalTensor<T> references, queries;
    GlobalTensor<int32_t> result;
};

} // namespace ballquery

namespace ballquery_fused {
using namespace AscendC;

__aicore__ constexpr uint32_t Align(uint32_t n, uint32_t a = 32) { return (n + a - 1) / a * a; }
__aicore__ constexpr uint32_t AlignBG0(uint32_t n) { return Align(n, 512); }
__aicore__ constexpr uint32_t AlignBG1(uint32_t n) { uint32_t a = Align(n, 512); return (a >= n + 256) ? (a - 256) : (a + 256); }

template<class T> __aicore__ inline __ubuf__ T* UB(uint32_t at)
{ return reinterpret_cast<__ubuf__ T*>(LocalTensor<T>(TPosition::VECCALC, at, 1).GetPhyAddr()); }

template<HardEvent E> __aicore__ inline void Fence() { SetFlag<E>(EVENT_ID0); WaitFlag<E>(EVENT_ID0); }

__aicore__ inline float LoadRadius32(GM_ADDR tiling) {
    return *reinterpret_cast<__gm__ const float*>(tiling);
}
__aicore__ inline uint32_t LoadMeta32(GM_ADDR tiling) {
    return reinterpret_cast<__gm__ const uint32_t*>(tiling)[1];
}

__aicore__ constexpr uint64_t VaWord(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
    return (((uint64_t(a0) >> 5) & 0x1FFFULL) << 0)  |
           (((uint64_t(a1) >> 5) & 0x1FFFULL) << 16) |
           (((uint64_t(a2) >> 5) & 0x1FFFULL) << 32) |
           (((uint64_t(a3) >> 5) & 0x1FFFULL) << 48);
}

template<bool IsF16>
__aicore__ constexpr uint32_t Pass1DstAddrB16(uint32_t t0, uint32_t t1, uint32_t t2, uint32_t col) {
    if constexpr (IsF16) {
        uint32_t tb = (col % 3u == 0u) ? t0 : ((col % 3u == 1u) ? t1 : t2);
        return tb + (col / 3u) * 32u;
    } else {
        uint32_t fl = col / 2u;
        uint32_t tb = (fl % 3u == 0u) ? t0 : ((fl % 3u == 1u) ? t1 : t2);
        return tb + ((fl / 3u) * 2u + (col & 1u)) * 32u;
    }
}
__aicore__ constexpr uint32_t Pass1DstAddrB32(uint32_t t0, uint32_t t1, uint32_t t2, uint32_t call, uint32_t j) {
    uint32_t col = j >> 1;
    uint32_t half_idx = j & 1u;
    uint32_t fc = call * 8u + col;
    uint32_t tb = (fc % 3u == 0u) ? t0 : ((fc % 3u == 1u) ? t1 : t2);
    uint32_t p = fc / 3u;
    return tb + (half_idx * 8u + p) * 32u;
}
__aicore__ constexpr uint32_t Pass2DstAddrB32(uint32_t outBase, uint32_t j) {
    return outBase + ((j & 1u) * 8u + (j >> 1)) * 32u;
}

__aicore__ constexpr uint32_t ZeroConflictStride(uint32_t Rs, bool UseB32) {
    for (uint32_t s = 16u; s < 32u; ++s) {
        const uint32_t p = (Rs * s) & 15u;
        if (p == 11u || (UseB32 && p == 3u)) return s;
    }
    return 16u;
}

template<uint32_t XBase, uint32_t TBase, uint32_t OutBase, uint32_t N, bool IsF16, bool UseB32>
struct VaConst {
    static constexpr uint32_t R  = IsF16 ? (N / 256u) : (N / 128u);
    static constexpr uint32_t Rs = ((R & 1u) == 0u) ? (R + 1u) : R;
    static constexpr uint32_t S  = ZeroConflictStride(Rs, UseB32);
    static constexpr uint32_t Pass2Reps = 2u * Rs + R;
    static __aicore__ constexpr uint64_t Src(uint32_t call, uint32_t j) {
        return uint64_t(XBase + call * 32u + j * 96u);
    }
    static __aicore__ constexpr uint64_t Dst1(uint32_t call, uint32_t j) {
        constexpr uint32_t axisStep = Rs * S * 32u;
        constexpr uint32_t t0 = TBase, t1 = TBase + axisStep, t2 = TBase + 2u * axisStep;
        const uint32_t g = call * 16u + j;
        const uint32_t blk = g / 12u, rem = g % 12u;
        if constexpr (UseB32) return uint64_t(Pass1DstAddrB32(t0, t1, t2, 0, rem) + blk * 64u);
        else                  return uint64_t(Pass1DstAddrB16<IsF16>(t0, t1, t2, rem) + blk * 128u);
    }
    static __aicore__ constexpr uint64_t Src2(uint32_t j) {
        return uint64_t(TBase + j * 32u);
    }
    static __aicore__ constexpr uint64_t Dst2(uint32_t j) {
        if constexpr (UseB32) return uint64_t(Pass2DstAddrB32(OutBase, j % 4u) + (j / 4u) * 64u);
        else                  return uint64_t(OutBase + j * 32u);
    }
};

template<uint32_t XBase, uint32_t TBase, uint32_t OutBase, uint32_t N, bool IsF16, bool UseB32>
__aicore__ inline void SetVaPreload01() {
    using C = VaConst<XBase, TBase, OutBase, N, IsF16, UseB32>;
    uint64_t d0[8], d1[8], s0[8], s1[8], d2[8], d3[8], s2[8], s3[8];
    #pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        d0[j] = C::Dst1(0, j); d1[j] = C::Dst1(0, j + 8);
        s0[j] = C::Src(0, j);  s1[j] = C::Src(0, j + 8);
        d2[j] = C::Dst1(1, j); d3[j] = C::Dst1(1, j + 8);
        s2[j] = C::Src(1, j);  s3[j] = C::Src(1, j + 8);
    }
    set_va_reg_sb(VA0, d0); set_va_reg_sb(VA1, d1);
    set_va_reg_sb(VA2, s0); set_va_reg_sb(VA3, s1);
    set_va_reg_sb(VA4, d2); set_va_reg_sb(VA5, d3);
    set_va_reg_sb(VA6, s2); set_va_reg_sb(VA7, s3);
}

template<uint32_t XBase, uint32_t TBase, uint32_t OutBase, uint32_t N, bool IsF16, bool UseB32>
__aicore__ inline void StoreVaL128(__ubuf__ uint64_t* va) {
    using C = VaConst<XBase, TBase, OutBase, N, IsF16, UseB32>;
    // BG0 (va+0..12): VA0, VA2, VA4, VA6; BG1 (va+32..44): VA1, VA3, VA5, VA7 -> 8x L128, ZERO MOVEVA, ZERO H128, ZERO BG conflict!
    va[0]  = VaWord(uint32_t(C::Dst1(2,0)),  uint32_t(C::Dst1(2,1)),  uint32_t(C::Dst1(2,2)),  uint32_t(C::Dst1(2,3)));
    va[1]  = VaWord(uint32_t(C::Dst1(2,4)),  uint32_t(C::Dst1(2,5)),  uint32_t(C::Dst1(2,6)),  uint32_t(C::Dst1(2,7)));
    va[32] = VaWord(uint32_t(C::Dst1(2,8)),  uint32_t(C::Dst1(2,9)),  uint32_t(C::Dst1(2,10)), uint32_t(C::Dst1(2,11)));
    va[33] = VaWord(uint32_t(C::Dst1(2,12)), uint32_t(C::Dst1(2,13)), uint32_t(C::Dst1(2,14)), uint32_t(C::Dst1(2,15)));
    va[4]  = VaWord(uint32_t(C::Src(2,0)),   uint32_t(C::Src(2,1)),   uint32_t(C::Src(2,2)),   uint32_t(C::Src(2,3)));
    va[5]  = VaWord(uint32_t(C::Src(2,4)),   uint32_t(C::Src(2,5)),   uint32_t(C::Src(2,6)),   uint32_t(C::Src(2,7)));
    va[36] = VaWord(uint32_t(C::Src(2,8)),   uint32_t(C::Src(2,9)),   uint32_t(C::Src(2,10)),  uint32_t(C::Src(2,11)));
    va[37] = VaWord(uint32_t(C::Src(2,12)),  uint32_t(C::Src(2,13)),  uint32_t(C::Src(2,14)),  uint32_t(C::Src(2,15)));
    va[8]  = VaWord(uint32_t(C::Dst2(0)),    uint32_t(C::Dst2(1)),    uint32_t(C::Dst2(2)),    uint32_t(C::Dst2(3)));
    va[9]  = VaWord(uint32_t(C::Dst2(4)),    uint32_t(C::Dst2(5)),    uint32_t(C::Dst2(6)),    uint32_t(C::Dst2(7)));
    va[40] = VaWord(uint32_t(C::Dst2(8)),    uint32_t(C::Dst2(9)),    uint32_t(C::Dst2(10)),   uint32_t(C::Dst2(11)));
    va[41] = VaWord(uint32_t(C::Dst2(12)),   uint32_t(C::Dst2(13)),   uint32_t(C::Dst2(14)),   uint32_t(C::Dst2(15)));
    va[12] = VaWord(uint32_t(C::Src2(0)),    uint32_t(C::Src2(1)),    uint32_t(C::Src2(2)),    uint32_t(C::Src2(3)));
    va[13] = VaWord(uint32_t(C::Src2(4)),    uint32_t(C::Src2(5)),    uint32_t(C::Src2(6)),    uint32_t(C::Src2(7)));
    va[44] = VaWord(uint32_t(C::Src2(8)),    uint32_t(C::Src2(9)),    uint32_t(C::Src2(10)),   uint32_t(C::Src2(11)));
    va[45] = VaWord(uint32_t(C::Src2(12)),   uint32_t(C::Src2(13)),   uint32_t(C::Src2(14)),   uint32_t(C::Src2(15)));
}

template<uint32_t XBase, uint32_t TBase, uint32_t OutBase, uint32_t N, uint32_t R, bool IsF16, bool UseB32>
__aicore__ inline void AllL128Pass1And2(__ubuf__ uint64_t* va) {
    using C = VaConst<XBase, TBase, OutBase, N, IsF16, UseB32>;
    constexpr uint16_t dstRS = (R > 1) ? uint16_t(C::S) : 0;
    constexpr uint16_t srcRS = (R > 1) ? 48 : 0;
    if constexpr (UseB32) {
        scatter_vnchwconv_b32(VA0, VA2, R, dstRS, srcRS);
        scatter_vnchwconv_b32(VA4, VA6, R, dstRS, srcRS);
        WaitFlag<HardEvent::S_V>(EVENT_ID2);
        vld_va_reg(VA0, va + 0,  L128); vld_va_reg(VA1, va + 32, L128);
        vld_va_reg(VA2, va + 4,  L128); vld_va_reg(VA3, va + 36, L128);
        scatter_vnchwconv_b32(VA0, VA2, R, dstRS, srcRS);
        vld_va_reg(VA4, va + 8,  L128); vld_va_reg(VA5, va + 40, L128);
        vld_va_reg(VA6, va + 12, L128); vld_va_reg(VA7, va + 44, L128);
        PipeBarrier<PIPE_V>();
        scatter_vnchwconv_b32(VA4, VA6, C::Pass2Reps, 16, uint16_t(C::S));
    } else {
        scatter_vnchwconv_b16(VA0, VA2, R, dstRS, srcRS);
        scatter_vnchwconv_b16(VA4, VA6, R, dstRS, srcRS);
        WaitFlag<HardEvent::S_V>(EVENT_ID2);
        vld_va_reg(VA0, va + 0,  L128); vld_va_reg(VA1, va + 32, L128);
        vld_va_reg(VA2, va + 4,  L128); vld_va_reg(VA3, va + 36, L128);
        scatter_vnchwconv_b16(VA0, VA2, R, dstRS, srcRS);
        vld_va_reg(VA4, va + 8,  L128); vld_va_reg(VA5, va + 40, L128);
        vld_va_reg(VA6, va + 12, L128); vld_va_reg(VA7, va + 44, L128);
        PipeBarrier<PIPE_V>();
        scatter_vnchwconv_b16(VA4, VA6, C::Pass2Reps, 16, uint16_t(C::S));
    }
}

template<uint32_t XBase, uint32_t TBase, uint32_t OutBase, uint32_t N, uint32_t R, bool IsF16, bool UseB32>
__aicore__ inline void SetVaPass1And2() {
    using C = VaConst<XBase, TBase, OutBase, N, IsF16, UseB32>;
    constexpr uint16_t dstRS = (R > 1) ? uint16_t(C::S) : 0;
    constexpr uint16_t srcRS = (R > 1) ? 48 : 0;
    uint64_t d0[8], d1[8], s0[8], s1[8], d2[8], d3[8], s2[8], s3[8];
    #pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        d0[j] = C::Dst1(2, j); d1[j] = C::Dst1(2, j + 8);
        s0[j] = C::Src(2, j);  s1[j] = C::Src(2, j + 8);
        d2[j] = C::Dst2(j);    d3[j] = C::Dst2(j + 8);
        s2[j] = C::Src2(j);    s3[j] = C::Src2(j + 8);
    }
    if constexpr (UseB32) {
        scatter_vnchwconv_b32(VA0, VA2, R, dstRS, srcRS);
        scatter_vnchwconv_b32(VA4, VA6, R, dstRS, srcRS);
        set_va_reg_sb(VA0, d0); set_va_reg_sb(VA1, d1);
        set_va_reg_sb(VA2, s0); set_va_reg_sb(VA3, s1);
        scatter_vnchwconv_b32(VA0, VA2, R, dstRS, srcRS);
        set_va_reg_sb(VA4, d2); set_va_reg_sb(VA5, d3);
        set_va_reg_sb(VA6, s2); set_va_reg_sb(VA7, s3);
        PipeBarrier<PIPE_V>();
        scatter_vnchwconv_b32(VA4, VA6, C::Pass2Reps, 16, uint16_t(C::S));
    } else {
        scatter_vnchwconv_b16(VA0, VA2, R, dstRS, srcRS);
        scatter_vnchwconv_b16(VA4, VA6, R, dstRS, srcRS);
        set_va_reg_sb(VA0, d0); set_va_reg_sb(VA1, d1);
        set_va_reg_sb(VA2, s0); set_va_reg_sb(VA3, s1);
        scatter_vnchwconv_b16(VA0, VA2, R, dstRS, srcRS);
        set_va_reg_sb(VA4, d2); set_va_reg_sb(VA5, d3);
        set_va_reg_sb(VA6, s2); set_va_reg_sb(VA7, s3);
        PipeBarrier<PIPE_V>();
        scatter_vnchwconv_b16(VA4, VA6, C::Pass2Reps, 16, uint16_t(C::S));
    }
}


template<uint32_t N>
__aicore__ inline void BuildIdsInt32PureVec(__ubuf__ int32_t* ids) {
    set_vector_mask(0, 0x1111ULL); vector_dup(ids, int32_t(0), 1, 1, 1, 8, 0);
    set_vector_mask(0, 0x2222ULL); vector_dup(ids, int32_t(1), 1, 1, 1, 8, 0);
    set_vector_mask(0, 0x4444ULL); vector_dup(ids, int32_t(2), 1, 1, 1, 8, 0);
    set_vector_mask(0, 0x8888ULL); vector_dup(ids, int32_t(3), 1, 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0, 0x00F0ULL); vadds(ids, ids, int32_t(4),  1, 1, 1, 8, 8);
    set_vector_mask(0, 0x0F00ULL); vadds(ids, ids, int32_t(8),  1, 1, 1, 8, 8);
    set_vector_mask(0, 0xF000ULL); vadds(ids, ids, int32_t(12), 1, 1, 1, 8, 8);
    if constexpr (N > 16) {
        PipeBarrier<PIPE_V>();
        set_vector_mask(0, 0xFFFFULL);
        vadds(ids + 16, ids, int32_t(16), 1, 1, 1, 8, 8);
        if constexpr (N > 32) {
            vadds(ids + 32, ids, int32_t(32), 1, 1, 1, 8, 8);
            vadds(ids + 48, ids, int32_t(48), 1, 1, 1, 8, 8);
        }
    }
    if constexpr (N > 64) {
        PipeBarrier<PIPE_V>();
        set_vector_mask(0, uint64_t(-1));
        vadds(ids + 64, ids, int32_t(64), 1, 1, 1, 8, 8);
    }
}

__aicore__ constexpr uint16_t HalfInt(uint32_t n) {
    if (n == 0) return 0;
    uint32_t e = 0, x = n;
    while (x > 1) { x >>= 1; ++e; }
    return uint16_t(((e + 15) << 10) | ((n - (1u << e)) << (10 - e)));
}
__aicore__ constexpr uint64_t IndexSeedWord(uint32_t base) {
    return uint64_t(HalfInt(base)) | (uint64_t(HalfInt(base + 1)) << 16) |
           (uint64_t(HalfInt(base + 2)) << 32) | (uint64_t(HalfInt(base + 3)) << 48);
}

__aicore__ inline void SeedIds16(__ubuf__ half* idH) {
    auto id64 = reinterpret_cast<__ubuf__ uint64_t*>(idH);
    id64[0] = IndexSeedWord(0);
    id64[1] = IndexSeedWord(4);
    id64[2] = IndexSeedWord(8);
    id64[3] = IndexSeedWord(12);
    SetFlag<HardEvent::S_V>(EVENT_ID3);
}

template<uint32_t N>
__aicore__ inline void BuildIdsHalfPureVec(__ubuf__ half* idH) {
    // 4-store scalar seed [0..15] + 2-barrier radix-4 doubling: 46ns (vs 108ns!) & -100B .text!
    WaitFlag<HardEvent::S_V>(EVENT_ID3);
    set_vector_mask(0, 0xFFFFULL);
    vadds(idH + 16, idH, half(16.0f), 1, 1, 1, 8, 8);
    vadds(idH + 32, idH, half(32.0f), 1, 1, 1, 8, 8);
    vadds(idH + 48, idH, half(48.0f), 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0, uint64_t(-1));
    vadds(idH +  64, idH, half(64.0f),  1, 1, 1, 8, 8);
    vadds(idH + 128, idH, half(128.0f), 1, 1, 1, 8, 8);
    vadds(idH + 192, idH, half(192.0f), 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
    vadds(idH + 256, idH, half(256.0f), 2, 1, 1, 8, 8);
    if constexpr (N >= 1024) {
        vadds(idH + 512, idH, half(512.0f), 2, 1, 1, 8, 8);
        vadds(idH + 768, idH, half(768.0f), 2, 1, 1, 8, 8);
    }
    if constexpr (N == 1152) {
        vadds(idH + 1024, idH, half(1024.0f), 1, 1, 1, 8, 8);
    } else if constexpr (N == 1280) {
        vadds(idH + 1024, idH, half(1024.0f), 2, 1, 1, 8, 8);
    } else if constexpr (N >= 2048) {
        PipeBarrier<PIPE_V>();
        vadds(idH + 1024, idH, half(1024.0f), 8, 1, 1, 8, 8);
    }
}

template<uint32_t N>
__aicore__ inline void BuildIdsHalfNoScalar(__ubuf__ half* idH) {
    // Pure PIPE_V radix-4 doubling: ZERO scalar UB stores & ZERO SetFlag<S_V> (never drains in-flight GM stack spills!)
    set_vector_mask(0, 0x1111ULL); vector_dup(idH, half(0.0f), 1, 1, 1, 8, 0);
    set_vector_mask(0, 0x2222ULL); vector_dup(idH, half(1.0f), 1, 1, 1, 8, 0);
    set_vector_mask(0, 0x4444ULL); vector_dup(idH, half(2.0f), 1, 1, 1, 8, 0);
    set_vector_mask(0, 0x8888ULL); vector_dup(idH, half(3.0f), 1, 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0, 0x00F0ULL); vadds(idH, idH, half(4.0f),  1, 1, 1, 8, 8);
    set_vector_mask(0, 0x0F00ULL); vadds(idH, idH, half(8.0f),  1, 1, 1, 8, 8);
    set_vector_mask(0, 0xF000ULL); vadds(idH, idH, half(12.0f), 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0, 0xFFFFULL);
    vadds(idH + 16, idH, half(16.0f), 1, 1, 1, 8, 8);
    vadds(idH + 32, idH, half(32.0f), 1, 1, 1, 8, 8);
    vadds(idH + 48, idH, half(48.0f), 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0, uint64_t(-1));
    vadds(idH +  64, idH, half(64.0f),  1, 1, 1, 8, 8);
    vadds(idH + 128, idH, half(128.0f), 1, 1, 1, 8, 8);
    vadds(idH + 192, idH, half(192.0f), 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
    vadds(idH + 256, idH, half(256.0f), 2, 1, 1, 8, 8);
    if constexpr (N >= 1024) {
        vadds(idH + 512, idH, half(512.0f), 2, 1, 1, 8, 8);
        vadds(idH + 768, idH, half(768.0f), 2, 1, 1, 8, 8);
    }
    if constexpr (N == 1152) {
        vadds(idH + 1024, idH, half(1024.0f), 1, 1, 1, 8, 8);
    } else if constexpr (N == 1280) {
        vadds(idH + 1024, idH, half(1024.0f), 2, 1, 1, 8, 8);
    } else if constexpr (N >= 2048) {
        PipeBarrier<PIPE_V>();
        vadds(idH + 1024, idH, half(1024.0f), 8, 1, 1, 8, 8);
    }
}

template<uint32_t N_, uint32_t FReps_, uint32_t TileR, uint32_t RowS_ = N_, uint32_t AxS_ = N_, bool Barriers = false, class T = float>
__aicore__ inline void DistTile(const __ubuf__ T* qRaw, uint32_t base,
                                __ubuf__ float* matRaw, __ubuf__ float* pnBuf, __ubuf__ float* ax,
                                uint32_t dstBase = 0) {
    float qn[TileR], c0[TileR], c1[TileR], c2[TileR];
    #pragma unroll
    for (uint32_t t = 0; t < TileR; ++t) {
        const float x0 = float(qRaw[(base + t) * 3]), y0 = float(qRaw[(base + t) * 3 + 1]), z0 = float(qRaw[(base + t) * 3 + 2]);
        qn[t] = (x0 * x0 + y0 * y0) + z0 * z0;
        c0[t] = -2.0f * x0; c1[t] = -2.0f * y0; c2[t] = -2.0f * z0;
    }
    #pragma unroll
    for (uint32_t t = 0; t < TileR; ++t) vadds(matRaw + (dstBase + t) * RowS_, pnBuf, qn[t], FReps_, 1, 1, 8, 8);
    if constexpr (Barriers) PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t t = 0; t < TileR; ++t) vaxpy(matRaw + (dstBase + t) * RowS_, ax,           c0[t], FReps_, 1, 1, 8, 8);
    if constexpr (Barriers) PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t t = 0; t < TileR; ++t) vaxpy(matRaw + (dstBase + t) * RowS_, ax + AxS_,    c1[t], FReps_, 1, 1, 8, 8);
    if constexpr (Barriers) PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t t = 0; t < TileR; ++t) vaxpy(matRaw + (dstBase + t) * RowS_, ax + 2 * AxS_, c2[t], FReps_, 1, 1, 8, 8);
}

template<uint32_t N_, uint32_t FReps_, uint32_t TileR, uint32_t RowS_ = N_, uint32_t AxS_ = N_, class T = float>
__aicore__ inline void DistTileLastClamp(const __ubuf__ T* qRaw, uint32_t base, uint32_t rowCount,
                                         __ubuf__ float* matRaw, __ubuf__ float* pnBuf, __ubuf__ float* ax,
                                         uint32_t dstBase = 0) {
    float qn[TileR], c0[TileR], c1[TileR], c2[TileR];
    #pragma unroll
    for (uint32_t t = 0; t + 1u < TileR; ++t) {
        const float x0 = float(qRaw[(base + t) * 3u]), y0 = float(qRaw[(base + t) * 3u + 1u]), z0 = float(qRaw[(base + t) * 3u + 2u]);
        qn[t] = (x0 * x0 + y0 * y0) + z0 * z0;
        c0[t] = -2.0f * x0; c1[t] = -2.0f * y0; c2[t] = -2.0f * z0;
    }
    const __ubuf__ T* qLast = (rowCount > base + TileR - 1u) ? (qRaw + (base + TileR - 1u) * 3u) : (qRaw + (base + TileR - 2u) * 3u);
    {
        const float x0 = float(qLast[0]), y0 = float(qLast[1]), z0 = float(qLast[2]);
        qn[TileR - 1u] = (x0 * x0 + y0 * y0) + z0 * z0;
        c0[TileR - 1u] = -2.0f * x0; c1[TileR - 1u] = -2.0f * y0; c2[TileR - 1u] = -2.0f * z0;
    }
    #pragma unroll
    for (uint32_t t = 0; t < TileR; ++t) vadds(matRaw + (dstBase + t) * RowS_, pnBuf, qn[t], FReps_, 1, 1, 8, 8);
    #pragma unroll
    for (uint32_t t = 0; t < TileR; ++t) vaxpy(matRaw + (dstBase + t) * RowS_, ax,           c0[t], FReps_, 1, 1, 8, 8);
    #pragma unroll
    for (uint32_t t = 0; t < TileR; ++t) vaxpy(matRaw + (dstBase + t) * RowS_, ax + AxS_,    c1[t], FReps_, 1, 1, 8, 8);
    #pragma unroll
    for (uint32_t t = 0; t < TileR; ++t) vaxpy(matRaw + (dstBase + t) * RowS_, ax + 2 * AxS_, c2[t], FReps_, 1, 1, 8, 8);
}

template<bool ContiguousB2 = false, bool PreferB2First = true>
__aicore__ inline void UnpackMetaFull(uint32_t meta, GM_ADDR tiling, uint32_t core,
                                      uint32_t& batch, uint32_t& lc, uint32_t& first,
                                      uint32_t& rowCount, uint32_t& K) {
    const uint32_t queries = meta & 0xFFFu;
    const uint32_t base = (meta >> 12) & 0x3Fu;
    const uint32_t extra = (meta >> 18) & 0x3Fu;
    const uint32_t kLog2 = (meta >> 24) & 0xFu;
    const uint32_t bMode = (meta >> 28) & 0xFu;
    K = 1u << kLog2;
    if constexpr (PreferB2First) {
        if (__builtin_expect(bMode == 2u, 1)) {
            if constexpr (ContiguousB2) {
                const uint32_t cpb2 = GetBlockNum() >> 1;
                batch = (core >= cpb2) ? 1u : 0u;
                lc = batch ? (core - cpb2) : core;
            } else {
                batch = core & 1u; lc = core >> 1;
            }
        } else if (bMode == 1u) {
            batch = 0u; lc = core;
        } else {
            const uint32_t cpb = reinterpret_cast<__gm__ const uint32_t*>(tiling)[5];
            batch = core / cpb; lc = core - batch * cpb;
        }
    } else {
        if (bMode == 1u) {
            batch = 0u; lc = core;
        } else if (bMode == 2u) {
            batch = core & 1u; lc = core >> 1;
        } else {
            const uint32_t cpb = reinterpret_cast<__gm__ const uint32_t*>(tiling)[5];
            batch = core / cpb; lc = core - batch * cpb;
        }
    }
    rowCount = base + (lc < extra ? 1u : 0u);
    first = batch * queries + lc * base + (lc < extra ? lc : extra);
}

// ==================== SHARED COLD GENERAL FALLBACK (1 instance per dtype!) ====================
template<class T>
__aicore__ __attribute__((noinline)) void ExactGeneralScalar(
        GM_ADDR xyz, GM_ADDR q, GM_ADDR out, uint32_t batch, uint32_t first,
        uint32_t rows, uint32_t N, uint32_t K, float r2) {
    PipeBarrier<PIPE_ALL>();
    auto xRaw = UB<T>(0);
    auto qRaw = UB<T>(28672);
    auto outRaw = UB<int32_t>(40960);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xRaw),
                    reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ T*>(xyz) + batch * N * 3u),
                    0, 1, (N * 3u * uint32_t(sizeof(T))) / 32u, 0, 0);
    const uint32_t qSB = first * 3u * uint32_t(sizeof(T)), qBB = qSB & ~31u;
    const uint32_t qOff = (qSB - qBB) / uint32_t(sizeof(T));
    const uint32_t qCB = Align((qSB - qBB) + rows * 3u * uint32_t(sizeof(T)), 32u);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(qRaw),
                    reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint8_t*>(q) + qBB),
                    0, 1, qCB / 32u, 0, 0);
    Fence<HardEvent::MTE2_S>();
    auto qp = qRaw + qOff;
    #pragma nounroll
    for (uint32_t r = 0; r < rows; ++r) {
        const float qx = float(qp[r * 3u]), qy = float(qp[r * 3u + 1u]), qz = float(qp[r * 3u + 2u]);
        uint32_t cnt = 0; int32_t head = 0;
        #pragma nounroll
        for (uint32_t i = 0; i < N && cnt < K; ++i) {
            const float dx = float(xRaw[i * 3u]) - qx;
            const float dy = float(xRaw[i * 3u + 1u]) - qy;
            const float dz = float(xRaw[i * 3u + 2u]) - qz;
            if (((dx * dx) + (dy * dy)) + (dz * dz) < r2) {
                if (cnt == 0) head = int32_t(i);
                outRaw[r * K + cnt++] = int32_t(i);
            }
        }
        for (; cnt < K; ++cnt) outRaw[r * K + cnt] = head;
    }
    Fence<HardEvent::S_MTE3>();
    auto og = reinterpret_cast<__gm__ int32_t*>(out) + first * K;
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(og), reinterpret_cast<__ubuf__ void*>(outRaw),
                    0, 1, (rows * K * 4u) / 32u, 0, 0);
}

// ==================== SHARED COMPACT 6-ARG TailGenericMed (zero caller arg bloat!) ====================
template<class T>
__aicore__ __attribute__((noinline)) void TailGenericMed(
        uint32_t N, uint32_t rows, const __ubuf__ T* qRaw, __gm__ int32_t* og, float r2, uint32_t K) {
    const uint32_t fReps = N / 64u, bitStride = N / 8u;
    const uint32_t maxR = (N == 512u) ? 7u : 13u;
    const uint32_t hCnt = (N == 512u) ? 8u : 16u;
    const uint32_t axStride = (sizeof(T) == 4) ? ((N == 512u) ? 640u : 1152u) : N;
    const uint32_t aq = (sizeof(T) == 4) ? ((N == 512u) ? 7168u : 13312u) : Align(N * 3u * 4u, 32u);
    const uint32_t axh = AlignBG1(aq + Align(maxR * 3u * uint32_t(sizeof(T)) + 64u, 32u));
    const uint32_t abits = AlignBG0(axh + (sizeof(T) == 2 ? ((N == 512u) ? 4096u : 7168u) : 0u));
    const uint32_t aheads = Align(abits + maxR * bitStride, 32u);
    const uint32_t abrcb = AlignBG1(aheads + hCnt * 2u);
    const uint32_t ashort = AlignBG0(abrcb + hCnt * 32u);
    const uint32_t ares = AlignBG1(ashort + maxR * 64u * 2u);
    auto ax = UB<float>(0);
    auto matRaw = UB<float>(65792);
    auto idH = UB<half>(122880);
    auto pnBuf = UB<float>(131072);
    auto packedH = UB<half>(135424);

    SetMaskNorm(); set_vector_mask(0, uint64_t(-1));
    #pragma nounroll
    for (uint32_t r = 0; r < rows; ++r) {
        const float x0 = float(qRaw[r * 3u]), y0 = float(qRaw[r * 3u + 1u]), z0 = float(qRaw[r * 3u + 2u]);
        float qn = (x0 * x0 + y0 * y0) + z0 * z0;
        float c0 = -2.0f * x0, c1 = -2.0f * y0, c2 = -2.0f * z0;
        vadds(matRaw + r * N, pnBuf, qn, uint8_t(fReps), 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        vaxpy(matRaw + r * N, ax,                 c0, uint8_t(fReps), 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        vaxpy(matRaw + r * N, ax + axStride,      c1, uint8_t(fReps), 1, 1, 8, 8); PipeBarrier<PIPE_V>();
        vaxpy(matRaw + r * N, ax + 2u * axStride, c2, uint8_t(fReps), 1, 1, 8, 8); PipeBarrier<PIPE_V>();
    }
    auto bitsRaw = UB<uint8_t>(abits);
    if (rows * fReps <= 255u) {
        vcmpvs_lt(bitsRaw, matRaw, r2, uint8_t(rows * fReps), 1, 1, 8, 8);
    } else {
        vcmpvs_lt(bitsRaw, matRaw, r2, uint8_t(8u * fReps), 1, 1, 8, 8);
        vcmpvs_lt(bitsRaw + 8u * bitStride, matRaw + 8u * N, r2, uint8_t((rows - 8u) * fReps), 1, 1, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    auto idsU16 = reinterpret_cast<__ubuf__ uint16_t*>(idH);
    SetMaskCount(); set_vector_mask(0, N);
    #pragma nounroll
    for (uint32_t r = 0; r < rows; ++r)
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(packedH + r * N),
                  idsU16, reinterpret_cast<__ubuf__ uint16_t*>(bitsRaw + r * bitStride), 1, 1, 0, 8, 1);
    PipeBarrier<PIPE_V>();
    auto heads = UB<uint16_t>(aheads), brcb = UB<uint16_t>(abrcb);
    auto shortOut = UB<half>(ashort);
    auto resRaw = UB<int32_t>(ares);
    set_vector_mask(0, 1);
    vreducev2(heads, reinterpret_cast<__ubuf__ uint16_t*>(packedH),
              reinterpret_cast<__ubuf__ uint16_t*>(packedH), uint8_t(rows), 1, 7, uint8_t(N / 16u), 0);
    PipeBarrier<PIPE_V>();
    vbrcb(brcb, heads, 1, 8, uint8_t(Align(rows, 8u) / 8u));
    PipeBarrier<PIPE_V>();
    SetMaskNorm();
    const uint64_t kMask = (~0ULL) >> (64u - K);
    set_vector_mask(0, kMask);
    vmax(shortOut, packedH, reinterpret_cast<__ubuf__ half*>(brcb), uint8_t(rows), 1, 1, 0, uint8_t(K / 16u), uint8_t(N / 16u), 1);
    PipeBarrier<PIPE_V>();
    vconv_f162s32r(resRaw, shortOut, uint8_t(rows), 1, 1, uint8_t(K / 8u), uint8_t(K / 16u));
    Fence<HardEvent::V_MTE3>();
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(og), reinterpret_cast<__ubuf__ void*>(resRaw),
                    0, 1, (rows * K * 4u) / 32u, 0, 0);
}

// ==================== FAMILY 1: SmallDirectKernel<T, N> (ZERO tilUB DMA, ZERO BitCastF32 spill!) ====================
template<class T, uint32_t N>
struct SmallDirectKernel {
    static __aicore__ __attribute__((noinline)) void ExactN16Body(
            __ubuf__ T* xRaw, __ubuf__ T* qBuf, uint32_t qOff, __gm__ int32_t* og, float r2) {
        PipeBarrier<PIPE_ALL>();
        constexpr uint32_t Rows = 4, Packed = 32;
        constexpr uint32_t AQF = 768, AXH = 1024, AAxes = 1536, APat = 2048;
        constexpr uint32_t AQBrcb = 3072 + 256, ABits = 5120, ABrcb = 5632 + 256;
        constexpr uint32_t ARes = 7168, AIds = 7680, APacked = 8704;
        constexpr uint32_t ADx = 65536, ADy = ADx + 256, ADz = ADx + 512;

        SetMaskNorm();
        BuildIdsInt32PureVec<16>(UB<int32_t>(AIds));
        constexpr uint32_t PeriodicWords[3] = {0x49249249u, 0x92492492u, 0x24924924u};
        auto patI32 = UB<int32_t>(APat);
        SetMaskNorm();
        #pragma unroll
        for (uint32_t phase = 0; phase < 3; ++phase) {
            set_vector_mask(0, uint64_t(0x249249ULL) << phase);
            vector_dup(patI32, int32_t(PeriodicWords[phase]), 2, 1, 1, 3, 0);
        }
        PipeBarrier<PIPE_V>();
        auto qBrcbBase = UB<float>(AQBrcb);
        SetMaskCount();
        if constexpr (sizeof(T) == 2) {
            set_vector_mask(0, 32);
            auto qf = UB<float>(AQF);
            vconv_f162f32(qf, reinterpret_cast<__ubuf__ half*>(qBuf), 1, 1, 1, 8, 4);
            PipeBarrier<PIPE_V>();
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(qBrcbBase), reinterpret_cast<__ubuf__ uint32_t*>(qf), 1, 8, 4);
        } else {
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(qBrcbBase), reinterpret_cast<__ubuf__ uint32_t*>(qBuf), 1, 8, 4);
        }
        auto qBrcb = qBrcbBase + qOff * 8;

        auto ax = UB<float>(AAxes);
        set_vector_mask(0, 48);
        if constexpr (sizeof(T) == 2) {
            auto hAx = UB<half>(AXH);
            #pragma unroll
            for (uint32_t a = 0; a < 3; ++a)
                vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(hAx + a * 16), reinterpret_cast<__ubuf__ uint16_t*>(xRaw),
                          UB<uint16_t>(APat + (a == 1 ? 64 : (a == 2 ? 32 : 0))), 1, 1, 0, 8, 1);
            PipeBarrier<PIPE_V>(); set_vector_mask(0, 48);
            vconv_f162f32(ax, hAx, 1, 1, 1, 8, 4);
        } else {
            #pragma unroll
            for (uint32_t a = 0; a < 3; ++a)
                vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ax + a * 16), reinterpret_cast<__ubuf__ uint32_t*>(xRaw),
                          UB<uint32_t>(APat + (a == 1 ? 64 : (a == 2 ? 32 : 0))), 1, 1, 0, 8, 1);
        }
        PipeBarrier<PIPE_V>();

        auto dx = UB<float>(ADx), dy = UB<float>(ADy), dz = UB<float>(ADz);
        SetMaskNorm(); set_vector_mask(0, 0xFFFFULL);
        vsub(dx, ax,      qBrcb,      Rows, 1, 1, 0, 2, 0, 3);
        vsub(dy, ax + 16, qBrcb + 8,  Rows, 1, 1, 0, 2, 0, 3);
        vsub(dz, ax + 32, qBrcb + 16, Rows, 1, 1, 0, 2, 0, 3);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0, uint64_t(-1));
        vmul(dx, dx, dx, 3, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vadd(dx, dx, dy, 1, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vadd(dx, dx, dz, 1, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();

        auto bits = UB<uint8_t>(ABits);
        auto res = UB<int32_t>(ARes);
        auto ids = UB<int32_t>(AIds);
        vcmpvs_lt(bits, dx, r2, 1, 1, 1, 8, 8);
        Fence<HardEvent::V_S>();
        const uint64_t m64 = UB<uint64_t>(ABits)[0];
        if (m64 == ~0ULL) {
            set_vector_mask(0, 0xFFFFULL);
            vadds(res, ids, int32_t(0), 4, 1, 1, 2, 0);
            Fence<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(og), reinterpret_cast<__ubuf__ void*>(res), 0, 1, 8, 0, 0);
        } else if (m64 == 0ULL) {
            set_vector_mask(0, uint64_t(-1));
            vector_dup(res, int32_t(0), 1, 1, 1, 8, 0);
            Fence<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(og), reinterpret_cast<__ubuf__ void*>(res), 0, 1, 8, 0, 0);
        } else {
            #pragma unroll
            for (uint32_t r = 0; r < 4; ++r)
                UB<uint16_t>(ABits + 32 + r * 32)[0] = uint16_t(m64 >> (r * 16));
            auto packed = UB<int32_t>(APacked);
            set_vector_mask(0, 0xFFFFULL);
            vector_dup(packed, int32_t(0), 4, 1, 1, Packed / 8, 0);
            Fence<HardEvent::S_V>();
            PipeBarrier<PIPE_V>();
            SetMaskCount(); set_vector_mask(0, 16);
            #pragma unroll
            for (uint32_t r = 0; r < 4; ++r)
                vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(packed + r * Packed),
                          reinterpret_cast<__ubuf__ uint32_t*>(ids),
                          reinterpret_cast<__ubuf__ uint32_t*>(bits + 32 + r * 32), 1, 1, 0, 8, 1);
            PipeBarrier<PIPE_V>();
            auto brcb = UB<uint32_t>(ABrcb);
            #pragma unroll
            for (uint32_t r = 0; r < 4; ++r)
                vbrcb(brcb + r * 64, reinterpret_cast<__ubuf__ uint32_t*>(packed + r * Packed), 1, 8, 1);
            PipeBarrier<PIPE_V>();
            SetMaskNorm(); set_vector_mask(0, 0xFFFFULL);
            vmax(res, packed, reinterpret_cast<__ubuf__ int32_t*>(brcb), 4, 1, 1, 0, 2, Packed / 8, 8);
            Fence<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(og), reinterpret_cast<__ubuf__ void*>(res), 0, 1, 8, 0, 0);
        }
    }

    static __aicore__ inline void RunN16_32(GM_ADDR xyz, GM_ADDR q, GM_ADDR out, GM_ADDR tiling) {
        const uint32_t core = GetBlockIdx();
        constexpr uint32_t Rows = 4;
        const uint32_t first = core * 4u;
        constexpr uint32_t AX = 0, AQ = 512, AQF = 768, AXH = 1024, AAxes = 1536, APat = 2048;
        constexpr uint32_t AQBrcb = 3072 + 256, ABits = 5120, ARes = 7168, AB0 = 10240, AB1 = 10496;

        const uint32_t qSB = first * 3u * uint32_t(sizeof(T)), qBB = qSB & ~31u;
        const uint32_t qBlks = (sizeof(T) == 4) ? 2u : (((qSB & 31u) > 8u) ? 2u : 1u);
        auto xRaw = UB<T>(AX);

        if constexpr (N == 16) {
            // Cycle-0 q & x DMAs (100% in-bounds for all B>=1, Q>=4!)
            auto og16 = reinterpret_cast<__gm__ int32_t*>(out) + first * 16u;
            if constexpr (sizeof(T) == 4) {
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xRaw + 48),
                                reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint8_t*>(q) + qBB), 0, 1, qBlks, 0, 0);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xRaw),
                                reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ T*>(xyz) + core * 48u),
                                0, 1, (48u * uint32_t(sizeof(T))) / 32, 0, 0);
            } else {
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xRaw),
                                reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ T*>(xyz) + core * 48u),
                                0, 1, (48u * uint32_t(sizeof(T))) / 32, 0, 0);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xRaw + 48),
                                reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint8_t*>(q) + qBB), 0, 1, qBlks, 0, 0);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            // 2-barrier 16-bit-mask [0..15]x4 at UB(768) BG1: ZERO MOVK (fits 256B I-cache) + cuts 3 PipeBarriers (5->2) + ZERO BG conflict!
            auto res = UB<int32_t>(768);
            set_vector_mask(0, 0x1111ULL); vector_dup(res, int32_t(0), 1, 1, 1, 8, 0);
            set_vector_mask(0, 0x2222ULL); vector_dup(res, int32_t(1), 1, 1, 1, 8, 0);
            set_vector_mask(0, 0x4444ULL); vector_dup(res, int32_t(2), 1, 1, 1, 8, 0);
            set_vector_mask(0, 0x8888ULL); vector_dup(res, int32_t(3), 1, 1, 1, 8, 0);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0, 0x00F0ULL); vadds(res, res, int32_t(4),  1, 1, 1, 8, 8);
            set_vector_mask(0, 0x0F00ULL); vadds(res, res, int32_t(8),  1, 1, 1, 8, 8);
            set_vector_mask(0, 0xF000ULL); vadds(res, res, int32_t(12), 1, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0, 0xFFFFULL); vadds(res + 16, res, int32_t(0), 3, 1, 1, 2, 0);
            const uint32_t meta = LoadMeta32(tiling);
            if (__builtin_expect((meta & 0x0FFFF000u) != 0x04004000u, 0)) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                PipeBarrier<PIPE_ALL>();
                float rp = LoadRadius32(tiling);
                const uint32_t qRun = meta & 0xFFFu;
                const uint32_t kRun = 1u << ((meta >> 24) & 0xFu);
                ExactGeneralScalar<T>(xyz, q, out, core, core * qRun, qRun, 16u, kRun, rp * rp);
                return;
            }
            Fence<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(og16), reinterpret_cast<__ubuf__ void*>(res), 0, 1, 8, 0, 0);

            const uint32_t qOff = (qSB - qBB) / uint32_t(sizeof(T));
            const uint32_t qBit = 48u + qOff;
            const uint64_t maskLo = 0x0000FFFFFFFFFFFFULL | (0x0FFFULL << qBit);
            const uint64_t maskHi = (sizeof(T) == 2 && (qBit + 12u) > 64u) ? (0x0FFFULL >> (64u - qBit)) : 0ULL;
            const float rp = LoadRadius32(tiling);
            const float limF = (sizeof(T) == 4) ? (rp * 0.288f)
                                                : ((rp >= 1e-3f) ? ((rp * 0.28f <= 32000.0f) ? (rp * 0.28f) : 32000.0f) : 0.0f);
            T posLim = T(limF), negLim = T(-limF);
            set_vector_mask(maskHi, maskLo);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            auto b0 = UB<uint8_t>(1280), b1 = UB<uint8_t>(1792); // BG1 opposite xRaw BG0!
            vcmpvs_lt(b0, xRaw, posLim, 1, 1, 1, 8, 8);
            vcmpvs_gt(b1, xRaw, negLim, 1, 1, 1, 8, 8);
            Fence<HardEvent::V_S>();
            const auto b0_64 = reinterpret_cast<__ubuf__ const uint64_t*>(b0);
            const auto b1_64 = reinterpret_cast<__ubuf__ const uint64_t*>(b1);
            const uint64_t badLo = (~(b0_64[0] & b1_64[0])) & maskLo;
            const uint64_t badHi = (sizeof(T) == 4) ? 0ULL : ((~(b0_64[1] & b1_64[1])) & maskHi);
            if (__builtin_expect((badLo | badHi) == 0ULL, 1)) return;
            ExactN16Body(xRaw, xRaw + 48, qOff, og16, rp * rp);
            return;
        }

        // N=32: Cycle-0 q/x DMAs + hidden early speculative zero MTE3 + direct FP32 d^2 (ZERO wasted L_inf screen, single V_S!)
        constexpr uint32_t N32Dx = 65536u, N32Dy = N32Dx + 512u, N32Dz = N32Dx + 1024u;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UB<T>(AQ)),
                        reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint8_t*>(q) + qBB), 0, 1, qBlks, 0, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xRaw),
                        reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ T*>(xyz)),
                        0, 1, (N * 3 * uint32_t(sizeof(T))) / 32, 0, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        auto res = UB<int32_t>(ARes);
        set_vector_mask(0, uint64_t(-1));
        vector_dup(res, int32_t(0), 1, 1, 1, 8, 0);

        const uint32_t meta = LoadMeta32(tiling);
        const uint32_t kRun = 1u << ((meta >> 24) & 0xFu);
        if (__builtin_expect((meta >> 28) != 1u, 0)) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            PipeBarrier<PIPE_ALL>();
            const uint32_t bMode = (meta >> 28) & 0xFu;
            const uint32_t cpbRun = (bMode == 2u) ? (GetBlockNum() >> 1) : reinterpret_cast<__gm__ const uint32_t*>(tiling)[5];
            float rp = LoadRadius32(tiling);
            ExactGeneralScalar<T>(xyz, q, out, core / cpbRun, first, Rows, 32u, kRun, rp * rp);
            return;
        }

        auto ogK = reinterpret_cast<__gm__ int32_t*>(out) + first * kRun;
        if (__builtin_expect(kRun > 16u, 0)) {
            set_vector_mask(0, uint64_t(-1));
            vector_dup(res + 64, int32_t(0), uint8_t((kRun >> 4) - 1u), 1, 1, 8, 0);
        }
        Fence<HardEvent::V_MTE3>();
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(ogK), reinterpret_cast<__ubuf__ void*>(res), 0, 1, (4u * kRun * 4u) / 32u, 0, 0);

        constexpr uint32_t PeriodicWords[3] = {0x49249249u, 0x92492492u, 0x24924924u};
        auto patI32 = UB<int32_t>(APat);
        #pragma unroll
        for (uint32_t phase = 0; phase < 3; ++phase) {
            set_vector_mask(0, uint64_t(0x249249ULL) << phase);
            vector_dup(patI32, int32_t(PeriodicWords[phase]), 1, 1, 1, 3, 0);
        }
        PipeBarrier<PIPE_V>();

        const uint32_t qOff = (qSB - qBB) / uint32_t(sizeof(T));
        float rp = LoadRadius32(tiling);
        auto ax = UB<float>(AAxes);
        auto qBrcbBase = UB<float>(AQBrcb);
        SetMaskCount();
        if constexpr (sizeof(T) == 2) {
            auto qf = UB<float>(AQF);
            auto hAx = UB<half>(AXH);
            set_vector_mask(0, 32);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            vconv_f162f32(qf, UB<half>(AQ), 1, 1, 1, 8, 4);
            set_vector_mask(0, 3 * N);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            #pragma unroll
            for (uint32_t a = 0; a < 3; ++a)
                vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(hAx + a * N), reinterpret_cast<__ubuf__ uint16_t*>(xRaw),
                          UB<uint16_t>(APat + (a == 1 ? 64 : (a == 2 ? 32 : 0))), 1, 1, 0, 8, 1);
            PipeBarrier<PIPE_V>();
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(qBrcbBase), reinterpret_cast<__ubuf__ uint32_t*>(qf), 1, 8, 4);
            set_vector_mask(0, 3 * N);
            vconv_f162f32(ax, hAx, 1, 1, 1, 8, 4);
        } else {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(qBrcbBase), reinterpret_cast<__ubuf__ uint32_t*>(UB<float>(AQ)), 1, 8, 2);
            set_vector_mask(0, 3 * N);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            #pragma unroll
            for (uint32_t a = 0; a < 3; ++a)
                vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ax + a * N), reinterpret_cast<__ubuf__ uint32_t*>(xRaw),
                          UB<uint32_t>(APat + (a == 1 ? 64 : (a == 2 ? 32 : 0))), 1, 1, 0, 8, 1);
        }
        auto qBrcb = qBrcbBase + qOff * 8u;
        PipeBarrier<PIPE_V>();

        auto dx = UB<float>(N32Dx), dy = UB<float>(N32Dy), dz = UB<float>(N32Dz);
        SetMaskNorm(); set_vector_mask(0, 0xFFFFFFFFULL);
        vsub(dx, ax,         qBrcb,      Rows, 1, 1, 0, 4, 0, 3);
        vsub(dy, ax + N,     qBrcb + 8,  Rows, 1, 1, 0, 4, 0, 3);
        vsub(dz, ax + 2 * N, qBrcb + 16, Rows, 1, 1, 0, 4, 0, 3);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0, uint64_t(-1));
        vmul(dx, dx, dx, 6, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vadd(dx, dx, dy, 2, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vadd(dx, dx, dz, 2, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        float r2 = rp * rp;
        auto bitsRaw = UB<uint8_t>(ABits);
        vcmpvs_lt(bitsRaw, dx, r2, 2, 1, 1, 8, 8);
        Fence<HardEvent::V_S>();
        auto b64 = reinterpret_cast<__ubuf__ const uint64_t*>(bitsRaw);
        const uint64_t m01 = b64[0], m23 = b64[1];
        if (__builtin_expect(((m01 | m23) & ~0x0000000100000001ULL) == 0ULL, 1)) return;
        auto outRaw = UB<int32_t>(ARes + 1024);
        const uint32_t masks[4] = { uint32_t(m01), uint32_t(m01 >> 32), uint32_t(m23), uint32_t(m23 >> 32) };
        #pragma unroll
        for (uint32_t r = 0; r < 4u; ++r) {
            uint32_t m = masks[r];
            int32_t head = 0;
            uint32_t cnt = 0;
            while (m != 0u && cnt < kRun) {
                const uint32_t idx = uint32_t(__builtin_ctz(m));
                if (cnt == 0u) head = int32_t(idx);
                outRaw[r * kRun + cnt++] = int32_t(idx);
                m &= m - 1u;
            }
            while (cnt < kRun) outRaw[r * kRun + cnt++] = head;
        }
        Fence<HardEvent::S_MTE3>();
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(ogK), reinterpret_cast<__ubuf__ void*>(outRaw), 0, 1, (4u * kRun * 4u) / 32u, 0, 0);
    }

    static __aicore__ inline void RunN64_128(GM_ADDR xyz, GM_ADDR q, GM_ADDR out, GM_ADDR tiling) {
        const uint32_t core = GetBlockIdx();
        constexpr uint32_t Rows = 8, Packed = (N == 64) ? 80 : 144, BitStride = 32;
        const uint32_t first = core * Rows;
        constexpr uint32_t AX = 0, AQ = (N == 64) ? 1536 : 2048, AQF = (N == 64) ? 2048 : 2560;
        constexpr uint32_t AXH = (N == 64) ? 2304 : 3072, AAxes = (N == 64) ? 3072 : 4096;
        constexpr uint32_t AQBrcb = (N == 64) ? (4096 + 256) : (6144 + 256);
        constexpr uint32_t APat = (N == 64) ? (6144 + 256) : (8192 + 256);
        constexpr uint32_t ABits = (N == 64) ? 6656 : 9216;
        constexpr uint32_t ABrcb = AlignBG1((N == 64) ? 7424 : 9984);
        constexpr uint32_t ARes = (N == 64) ? 10240 : 12800, AIds = (N == 64) ? 12800 : 15360;
        constexpr uint32_t ADz = 32768 + 256, ADx = 65536, ADy = 131072 + 256, APacked = 147456;

        auto xRaw = UB<T>(AX);
        uint32_t qOff = 0u;
        constexpr bool QFirst = (N == 64);
        if constexpr (QFirst) {
            if constexpr (sizeof(T) == 4) {
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UB<T>(AQ)),
                                reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ T*>(q) + first * 3u), 0, 1, 3, 0, 0);
            } else {
                const uint32_t qSB = first * 3u * 2u, qBB = qSB & ~31u;
                qOff = (qSB - qBB) / 2u;
                const uint32_t qCB = Align((qSB - qBB) + Rows * 3u * 2u, 32);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UB<T>(AQ)),
                                reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint8_t*>(q) + qBB), 0, 1, qCB / 32, 0, 0);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xRaw), reinterpret_cast<__gm__ void*>(xyz),
                            0, 1, (N * 3 * uint32_t(sizeof(T))) / 32, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xRaw), reinterpret_cast<__gm__ void*>(xyz),
                            0, 1, (N * 3 * uint32_t(sizeof(T))) / 32, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if constexpr (sizeof(T) == 4) {
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UB<T>(AQ)),
                                reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ T*>(q) + first * 3u), 0, 1, 3, 0, 0);
            } else {
                const uint32_t qSB = first * 3u * 2u, qBB = qSB & ~31u;
                qOff = (qSB - qBB) / 2u;
                const uint32_t qCB = Align((qSB - qBB) + Rows * 3u * 2u, 32);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UB<T>(AQ)),
                                reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint8_t*>(q) + qBB), 0, 1, qCB / 32, 0, 0);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }

        constexpr uint32_t PeriodicWords[3] = {0x49249249u, 0x92492492u, 0x24924924u};
        auto patI32 = UB<int32_t>(APat);
        #pragma unroll
        for (uint32_t phase = 0; phase < 3; ++phase) {
            set_vector_mask(0, uint64_t(0x249249ULL) << phase);
            vector_dup(patI32, int32_t(PeriodicWords[phase]), 2, 1, 1, 3, 0);
        }
        auto packed = UB<int32_t>(APacked);
        set_vector_mask(0, uint64_t(-1));
        vector_dup(packed, int32_t(0), uint8_t(Rows), 1, 1, uint8_t(Packed / 8), 0);
        auto ids = UB<int32_t>(AIds);
        BuildIdsInt32PureVec<N>(ids);

        const uint32_t meta = LoadMeta32(tiling); // 3ns L1D hit, hidden behind MTE2!
        const uint32_t kRun = 1u << ((meta >> 24) & 0xFu);
        const uint32_t bMode = (meta >> 28) & 0xFu;
        if (__builtin_expect(bMode != 1u, 0)) {
            const uint32_t cpbRun = (bMode == 2u) ? (GetBlockNum() >> 1) : reinterpret_cast<__gm__ const uint32_t*>(tiling)[5];
            const uint32_t realBatch = core / cpbRun;
            if (realBatch != 0u) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                PipeBarrier<PIPE_ALL>();
                float rp = LoadRadius32(tiling);
                ExactGeneralScalar<T>(xyz, q, out, realBatch, first, Rows, N, kRun, rp * rp);
                return;
            }
        }

        auto ogK = reinterpret_cast<__gm__ int32_t*>(out) + first * kRun;
        const uint64_t kMask = (~0ULL) >> (64u - kRun);
        auto brcb = UB<uint32_t>(ABrcb);
        auto res  = UB<int32_t>(ARes);

        auto ax = UB<float>(AAxes);
        auto qBrcbBase = UB<float>(AQBrcb);
        __ubuf__ float* qBrcb = qBrcbBase;
        SetMaskCount();
        if constexpr (sizeof(T) == 2) {
            auto qf = UB<float>(AQF);
            auto hAx = UB<half>(AXH);
            if constexpr (QFirst) {
                set_vector_mask(0, 32);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                vconv_f162f32(qf, UB<half>(AQ), 1, 1, 1, 8, 4);
                set_vector_mask(0, 3 * N);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                #pragma unroll
                for (uint32_t a = 0; a < 3; ++a)
                    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(hAx + a * N), reinterpret_cast<__ubuf__ uint16_t*>(xRaw),
                              UB<uint16_t>(APat + (a == 1 ? 64 : (a == 2 ? 32 : 0))), 1, 1, 0, 8, 1);
                PipeBarrier<PIPE_V>();
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(qBrcbBase), reinterpret_cast<__ubuf__ uint32_t*>(qf), 1, 8, 4);
                set_vector_mask(0, 3 * N);
                vconv_f162f32(ax, hAx, 1, 1, 1, 8, 4);
            } else {
                // Hide vconv_f162f32(ax, hAx) inside the 110ns MTE2 wait for q (EVENT_ID1)!
                set_vector_mask(0, 3 * N);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                #pragma unroll
                for (uint32_t a = 0; a < 3; ++a)
                    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(hAx + a * N), reinterpret_cast<__ubuf__ uint16_t*>(xRaw),
                              UB<uint16_t>(APat + (a == 1 ? 64 : (a == 2 ? 32 : 0))), 1, 1, 0, 8, 1);
                PipeBarrier<PIPE_V>();
                set_vector_mask(0, 3 * N);
                vconv_f162f32(ax, hAx, 1, 1, 1, 8, 4);
                set_vector_mask(0, 32);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                vconv_f162f32(qf, UB<half>(AQ), 1, 1, 1, 8, 4);
                PipeBarrier<PIPE_V>();
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(qBrcbBase), reinterpret_cast<__ubuf__ uint32_t*>(qf), 1, 8, 4);
            }
            qBrcb = qBrcbBase + qOff * 8u;
        } else if constexpr (QFirst) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(qBrcbBase), reinterpret_cast<__ubuf__ uint32_t*>(UB<float>(AQ)), 1, 8, 3);
            set_vector_mask(0, 3 * N);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            #pragma unroll
            for (uint32_t a = 0; a < 3; ++a)
                vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ax + a * N), reinterpret_cast<__ubuf__ uint32_t*>(xRaw),
                          UB<uint32_t>(APat + (a == 1 ? 64 : (a == 2 ? 32 : 0))), 1, 1, 0, 8, 1);
        } else {
            set_vector_mask(0, 3 * N);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            #pragma unroll
            for (uint32_t a = 0; a < 3; ++a)
                vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ax + a * N), reinterpret_cast<__ubuf__ uint32_t*>(xRaw),
                          UB<uint32_t>(APat + (a == 1 ? 64 : (a == 2 ? 32 : 0))), 1, 1, 0, 8, 1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(qBrcbBase), reinterpret_cast<__ubuf__ uint32_t*>(UB<float>(AQ)), 1, 8, 3);
        }
        PipeBarrier<PIPE_V>();

        auto dx = UB<float>(ADx), dy = UB<float>(ADy), dz = UB<float>(ADz);
        SetMaskNorm(); set_vector_mask(0, uint64_t(-1));
        if constexpr (N == 64) {
            vsub(dx, ax,         qBrcb,      Rows, 1, 1, 0, 32, 0, 3);
            vsub(dy, ax + N,     qBrcb + 8,  Rows, 1, 1, 0, 32, 0, 3);
            vsub(dz, ax + 2 * N, qBrcb + 16, Rows, 1, 1, 0, 32, 0, 3);
            vmul(dx, dx, dx, Rows, 1, 1, 1, 32, 32, 32);
            vmul(dy, dy, dy, Rows, 1, 1, 1, 32, 32, 32);
            vmul(dz, dz, dz, Rows, 1, 1, 1, 32, 32, 32);
            vadd(dx, dx, dy, Rows, 1, 1, 1, 32, 32, 32);
            PipeBarrier<PIPE_V>();
            vadd(dx, dx, dz, Rows, 1, 1, 1, 32, 32, 32);
        } else {
            vsub(dx,      ax,              qBrcb,      Rows, 1, 1, 0, 32, 0, 3);
            vsub(dx + 64, ax + 64,         qBrcb,      Rows, 1, 1, 0, 32, 0, 3);
            vsub(dy,      ax + N,          qBrcb + 8,  Rows, 1, 1, 0, 32, 0, 3);
            vsub(dy + 64, ax + N + 64,     qBrcb + 8,  Rows, 1, 1, 0, 32, 0, 3);
            vsub(dz,      ax + 2 * N,      qBrcb + 16, Rows, 1, 1, 0, 32, 0, 3);
            vsub(dz + 64, ax + 2 * N + 64, qBrcb + 16, Rows, 1, 1, 0, 32, 0, 3);
            vmul(dx,      dx,      dx,      Rows, 1, 1, 1, 32, 32, 32);
            vmul(dx + 64, dx + 64, dx + 64, Rows, 1, 1, 1, 32, 32, 32);
            vmul(dy,      dy,      dy,      Rows, 1, 1, 1, 32, 32, 32);
            vmul(dy + 64, dy + 64, dy + 64, Rows, 1, 1, 1, 32, 32, 32);
            vmul(dz,      dz,      dz,      Rows, 1, 1, 1, 32, 32, 32);
            vmul(dz + 64, dz + 64, dz + 64, Rows, 1, 1, 1, 32, 32, 32);
            vadd(dx,      dx,      dy,      Rows, 1, 1, 1, 32, 32, 32);
            vadd(dx + 64, dx + 64, dy + 64, Rows, 1, 1, 1, 32, 32, 32);
            vadd(dx,      dx,      dz,      Rows, 1, 1, 1, 32, 32, 32);
            vadd(dx + 64, dx + 64, dz + 64, Rows, 1, 1, 1, 32, 32, 32);
        }
        PipeBarrier<PIPE_V>();

        float rp = LoadRadius32(tiling);
        float r2 = rp * rp;
        auto bits = UB<uint8_t>(ABits);
        vcmpvs_lt(bits, dx, r2, Rows * 4, 1, 1, 8, 8);
        SetMaskCount(); set_vector_mask(0, N);
        #pragma unroll
        for (uint32_t r = 0; r < Rows; ++r) {
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(packed + r * Packed),
                      reinterpret_cast<__ubuf__ uint32_t*>(ids),
                      reinterpret_cast<__ubuf__ uint32_t*>(bits + r * BitStride), 1, 1, 0, 8, 1);
            if (r >= 3u) {
                vbrcb(brcb + (r - 3u) * 64, reinterpret_cast<__ubuf__ uint32_t*>(packed + (r - 3u) * Packed), 1, 8, 1);
            }
        }
        PipeBarrier<PIPE_V>();
        vbrcb(brcb + 5 * 64, reinterpret_cast<__ubuf__ uint32_t*>(packed + 5 * Packed), 1, 8, 1);
        vbrcb(brcb + 6 * 64, reinterpret_cast<__ubuf__ uint32_t*>(packed + 6 * Packed), 1, 8, 1);
        vbrcb(brcb + 7 * 64, reinterpret_cast<__ubuf__ uint32_t*>(packed + 7 * Packed), 1, 8, 1);
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        set_vector_mask(0, kMask);
        vmax(res, packed, reinterpret_cast<__ubuf__ int32_t*>(brcb), Rows, 1, 1, 0, uint8_t(kRun / 8u), Packed / 8, 8);
        Fence<HardEvent::V_MTE3>();
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(ogK), reinterpret_cast<__ubuf__ void*>(res),
                        0, 1, (Rows * kRun * 4u) / 32u, 0, 0);
    }

    static __aicore__ inline void Run(GM_ADDR xyz, GM_ADDR q, GM_ADDR out, GM_ADDR tiling) {
        set_mask_norm();
        if constexpr (N <= 32) RunN16_32(xyz, q, out, tiling);
        else                   RunN64_128(xyz, q, out, tiling);
    }
};

// ==================== FAMILY 2: MedNormKernel<T, N> (ZERO BitCastF32 spill, LATE LoadRadius32!) ====================
template<class T, uint32_t N>
struct MedNormKernel {
    template<uint32_t BaseR, uint32_t ABits, uint32_t ABrcb, uint32_t AShort, uint32_t ARes, uint32_t AxS = N>
    static __aicore__ inline void TailSingleWaveParam(const __ubuf__ T* qRaw, __ubuf__ float* matRaw, __ubuf__ float* pnBuf,
                                                      __ubuf__ float* ax, __ubuf__ half* idH, __ubuf__ half* packedH,
                                                      __gm__ int32_t* og, GM_ADDR tiling, uint32_t rowCount, uint32_t K) {
        constexpr uint32_t FReps = N / 64, BitStride = N / 8;
        if constexpr (BaseR == 6) {
            DistTile<N, FReps, 4, N, AxS>(qRaw, 0, matRaw, pnBuf, ax, 0);
            DistTileLastClamp<N, FReps, 3, N, AxS>(qRaw, 4, rowCount, matRaw, pnBuf, ax, 4);
        } else {
            DistTile<N, FReps, 5, N, AxS>(qRaw, 0, matRaw, pnBuf, ax, 0);
            DistTile<N, FReps, 4, N, AxS>(qRaw, 5, matRaw, pnBuf, ax, 5);
            DistTileLastClamp<N, FReps, 4, N, AxS>(qRaw, 9, rowCount, matRaw, pnBuf, ax, 9);
        }
        const float rp = LoadRadius32(tiling);
        float r2 = rp * rp;
        auto bitsRaw = UB<uint8_t>(ABits);
        vcmpvs_lt(bitsRaw, matRaw, r2, uint8_t(rowCount * FReps), 1, 1, 8, 8);
        auto idsU16 = reinterpret_cast<__ubuf__ uint16_t*>(idH);
        auto brcb = UB<uint16_t>(ABrcb);
        auto shortOut = UB<half>(AShort);
        auto resRaw = UB<int32_t>(ARes);
        SetMaskCount(); set_vector_mask(0, N);
        #pragma unroll
        for (uint32_t row = 0; row < BaseR; ++row) {
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(packedH + row * N),
                      idsU16, reinterpret_cast<__ubuf__ uint16_t*>(bitsRaw + row * BitStride), 1, 1, 0, 8, 1);
            if (row >= 2u) {
                vbrcb(brcb + (row - 2u) * 128u, reinterpret_cast<__ubuf__ uint16_t*>(packedH + (row - 2u) * N), 1, 8, 1);
            }
        }
        if (rowCount > BaseR) {
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(packedH + BaseR * N),
                      idsU16, reinterpret_cast<__ubuf__ uint16_t*>(bitsRaw + BaseR * BitStride), 1, 1, 0, 8, 1);
            vbrcb(brcb + (BaseR - 2u) * 128u, reinterpret_cast<__ubuf__ uint16_t*>(packedH + (BaseR - 2u) * N), 1, 8, 1);
        }
        PipeBarrier<PIPE_V>();
        const uint32_t lastA = rowCount - 2u;
        const uint32_t lastB = rowCount - 1u;
        vbrcb(brcb + lastA * 128u, reinterpret_cast<__ubuf__ uint16_t*>(packedH + lastA * N), 1, 8, 1);
        vbrcb(brcb + lastB * 128u, reinterpret_cast<__ubuf__ uint16_t*>(packedH + lastB * N), 1, 8, 1);
        if constexpr (BaseR < 12u) PipeBarrier<PIPE_V>();
        SetMaskNorm();
        const uint64_t kMask = (~0ULL) >> (64u - K);
        set_vector_mask(0, kMask);
        vmax(shortOut, packedH, reinterpret_cast<__ubuf__ half*>(brcb), uint8_t(rowCount), 1, 1, 0, uint8_t(K / 16u), N / 16, 8);
        if (BaseR < 12u || K < 64u) PipeBarrier<PIPE_V>();
        SetMaskCount(); set_vector_mask(0, rowCount * K);
        vconv_f162s32r(resRaw, shortOut, 1, 1, 1, 8, 4);
        Fence<HardEvent::V_MTE3>();
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(og), reinterpret_cast<__ubuf__ void*>(resRaw),
                        0, 1, (rowCount * K * 4u) / 32u, 0, 0);
    }

    static __aicore__ inline void RunN512(GM_ADDR xyz, GM_ADDR q, GM_ADDR out, GM_ADDR tiling) {
        set_atomic_none(); set_mask_norm();
        const uint32_t core = GetBlockIdx();
        constexpr uint32_t MaxR = 7, MaxK = 64, FReps = 8, BitStride = 64, H = 8;
        constexpr uint32_t AxS = (sizeof(T) == 4) ? 640u : N;
        constexpr uint32_t AAxes = 0;
        constexpr uint32_t AQ = (sizeof(T) == 4) ? 7168u : Align(AAxes + N * 3 * 4, 32);
        constexpr uint32_t AXH = AlignBG1(AQ + Align(MaxR * 3 * uint32_t(sizeof(T)) + 64, 32));
        constexpr uint32_t ABits = AlignBG0(AXH + (sizeof(T) == 2 ? 4096u : 0u));
        constexpr uint32_t AHeads = Align(ABits + MaxR * BitStride, 32);
        constexpr uint32_t ABrcb = AlignBG1(AHeads + H * 2);
        constexpr uint32_t AShort = AlignBG0(ABrcb + MaxR * 256u);
        constexpr uint32_t ARes = AlignBG1(AShort + MaxR * MaxK * 2);
        constexpr uint32_t AX = 65792, AMat = 65792, AIds = 122880;
        constexpr uint32_t APn = 131072, APacked = 135424;
        constexpr uint32_t ATmp = 155648;

        const uint32_t specBatch = ((GetBlockNum() & 1u) == 0u) ? (core & 1u) : 0u;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UB<T>(AX)),
                        reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ T*>(xyz) + specBatch * N * 3u),
                        0, 1, (N * 3 * uint32_t(sizeof(T))) / 32, 0, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        const uint32_t meta = LoadMeta32(tiling);
        uint32_t batch = 0u, lc = 0u, first = 0u, rowCount = 0u, kRun = 32u;
        UnpackMetaFull(meta, tiling, core, batch, lc, first, rowCount, kRun);
        const uint32_t qSB = first * 3u * uint32_t(sizeof(T)), qBB = qSB & ~31u;
        const uint32_t qCB = Align((qSB - qBB) + rowCount * 3u * uint32_t(sizeof(T)), 32);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UB<T>(AQ)),
                        reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint8_t*>(q) + qBB), 0, 1, qCB / 32, 0, 0);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if (__builtin_expect(batch != specBatch, 0)) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            PipeBarrier<PIPE_ALL>();
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UB<T>(AX)),
                            reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ T*>(xyz) + batch * N * 3u),
                            0, 1, (N * 3 * uint32_t(sizeof(T))) / 32, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        auto idH = UB<half>(AIds);
        auto packedH = UB<half>(APacked);
        set_vector_mask(0, uint64_t(-1));
        vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(packedH), uint16_t(0), MaxR, 1, 1, uint8_t(N / 16), 0);
        BuildIdsHalfNoScalar<N>(idH);
        set_vector_mask(0, uint64_t(-1));
        if constexpr (sizeof(T) == 4) SetVaPreload01<AX, ATmp, AAxes, N, false, true>();
        else                          SetVaPreload01<AX, ATmp, AXH,   N, true,  false>();

        auto ax = UB<float>(AAxes);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (sizeof(T) == 4) {
            SetVaPass1And2<AX, ATmp, AAxes, N, 4, false, true>();
            PipeBarrier<PIPE_V>();
        } else {
            SetVaPass1And2<AX, ATmp, AXH,   N, 2, true,  false>();
            PipeBarrier<PIPE_V>();
            SetMaskCount(); set_vector_mask(0, N);
            vconv_f162f32(ax,          UB<half>(AXH),         1, 1, 1, 8, 4);
            vconv_f162f32(ax + N,      UB<half>(AXH) + 768u,  1, 1, 1, 8, 4);
            vconv_f162f32(ax + 2 * N,  UB<half>(AXH) + 1536u, 1, 1, 1, 8, 4);
            SetMaskNorm(); set_vector_mask(0, uint64_t(-1));
        }

        auto pnBuf = UB<float>(APn), matRaw = UB<float>(AMat);
        auto tmpY = matRaw, tmpZ = matRaw + N;
        vmul(pnBuf, ax,           ax,           FReps, 1, 1, 1, 8, 8, 8);
        vmul(tmpY,  ax + AxS,     ax + AxS,     FReps, 1, 1, 1, 8, 8, 8);
        vmul(tmpZ,  ax + 2 * AxS, ax + 2 * AxS, FReps, 1, 1, 1, 8, 8, 8);
        vadd(pnBuf, pnBuf, tmpY, FReps, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vadd(pnBuf, pnBuf, tmpZ, FReps, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        auto qRaw = UB<T>(AQ) + (((first * 3u * uint32_t(sizeof(T))) & 31u) / uint32_t(sizeof(T)));
        auto og = reinterpret_cast<__gm__ int32_t*>(out) + first * kRun;
        if (__builtin_expect(rowCount == 7u || rowCount == 6u, 1)) {
            TailSingleWaveParam<6, ABits, ABrcb, AShort, ARes, AxS>(qRaw, matRaw, pnBuf, ax, idH, packedH, og, tiling, rowCount, kRun);
        } else {
            const float rp512 = LoadRadius32(tiling);
            TailGenericMed<T>(N, rowCount, qRaw, og, rp512 * rp512, kRun);
        }
    }

    static __aicore__ inline void RunN1024Direct(GM_ADDR xyz, GM_ADDR q, GM_ADDR out, GM_ADDR tiling) {
        set_atomic_none(); set_mask_norm();
        const uint32_t core = GetBlockIdx();
        const uint32_t first = core * 2u;
        constexpr uint32_t FReps = 16, BitStride = 128;
        constexpr uint32_t AxS = (sizeof(T) == 4) ? 1152u : N;
        constexpr uint32_t AAxes = 0;
        constexpr uint32_t AQ = 13312;
        constexpr uint32_t ABits = 13824;                             // BG0
        constexpr uint32_t ABrcb = 16384 + 256, ARes = 20480;         // BG1 / BG0 (zero-conflict vmax!)
        constexpr uint32_t AD2_R1 = 32768;                            // BG0 (point norm)
        constexpr uint32_t AX = 65792;                                // BG1
        constexpr uint32_t ADx = 81920 + 256, ADy = 90112 + 256, ADz = 98304 + 256; // BG1 (AXH = ADx for f16!)
        constexpr uint32_t AIds = 122880, APacked = 135424;           // BG0 / BG1
        constexpr uint32_t ATmp = 163840;                             // BG0

        // Cycle-0 x DMA (batch 0 always in-bounds!) + q DMA
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UB<T>(AX)), reinterpret_cast<__gm__ void*>(xyz),
                        0, 1, (N * 3 * uint32_t(sizeof(T))) / 32, 0, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        const uint32_t qSB = first * 3u * uint32_t(sizeof(T)), qBB = qSB & ~31u;
        const uint32_t qOff = (qSB - qBB) / uint32_t(sizeof(T));
        const uint32_t qCB = Align((qSB - qBB) + 2u * 3u * uint32_t(sizeof(T)), 32);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UB<T>(AQ)),
                        reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint8_t*>(q) + qBB), 0, 1, qCB / 32, 0, 0);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

        auto idH = UB<half>(AIds);
        SeedIds16(idH);

        const uint32_t meta = LoadMeta32(tiling);
        const uint32_t kRun = 1u << ((meta >> 24) & 0xFu);
        const uint32_t bMode = (meta >> 28) & 0xFu;
        uint32_t batch = 0u;
        if (__builtin_expect(bMode != 1u, 0)) {
            const uint32_t cpbRun = (bMode == 2u) ? (GetBlockNum() >> 1) : reinterpret_cast<__gm__ const uint32_t*>(tiling)[5];
            batch = (bMode == 2u) ? ((core >= cpbRun) ? 1u : 0u) : (core / cpbRun);
            if (batch != 0u) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                PipeBarrier<PIPE_ALL>();
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UB<T>(AX)),
                                reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ T*>(xyz) + batch * N * 3u),
                                0, 1, (N * 3 * uint32_t(sizeof(T))) / 32, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
        }

        const uint64_t kMask = (~0ULL) >> (64u - kRun);
        auto packedH = UB<half>(APacked);
        set_vector_mask(0, uint64_t(-1));
        vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(packedH), uint16_t(0), 2, 1, 1, uint8_t(N / 16), 0);

        BuildIdsHalfPureVec<N>(idH);
        set_vector_mask(0, uint64_t(-1));
        constexpr uint32_t AVa = 130560u;
        auto vaPtr = UB<uint64_t>(AVa);
        if constexpr (sizeof(T) == 4) {
            StoreVaL128<AX, ATmp, AAxes, N, false, true>(vaPtr);
            SetVaPreload01<AX, ATmp, AAxes, N, false, true>();
        } else {
            StoreVaL128<AX, ATmp, ADx, N, true, false>(vaPtr);
            SetVaPreload01<AX, ATmp, ADx, N, true, false>();
        }
        SetFlag<HardEvent::S_V>(EVENT_ID2);

        // Unified exact FP32 ZeroConflictStride + AllL128 + BG0/BG1 norm-expansion + branchless vbrcb+vmax for BOTH f32 & f16!
        auto ax = UB<float>(AAxes);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (sizeof(T) == 4) {
            AllL128Pass1And2<AX, ATmp, AAxes, N, 8, false, true>(vaPtr);
            PipeBarrier<PIPE_V>();
        } else {
            AllL128Pass1And2<AX, ATmp, ADx, N, 4, true, false>(vaPtr);
            PipeBarrier<PIPE_V>();
            SetMaskCount(); set_vector_mask(0, N);
            vconv_f162f32(ax,          UB<half>(ADx),         1, 1, 1, 8, 4);
            vconv_f162f32(ax + N,      UB<half>(ADx) + 1280u, 1, 1, 1, 8, 4);
            vconv_f162f32(ax + 2u * N, UB<half>(ADx) + 2560u, 1, 1, 1, 8, 4);
            SetMaskNorm(); set_vector_mask(0, uint64_t(-1));
            PipeBarrier<PIPE_V>();
        }

        auto pn = UB<float>(AD2_R1), tmpY = UB<float>(ADx), tmpZ = UB<float>(ADx + 4096);
        auto d2_0 = UB<float>(ADy), d2_1 = UB<float>(ADz);
        vmul(pn,   ax,           ax,           FReps, 1, 1, 1, 8, 8, 8);
        vmul(tmpY, ax + AxS,     ax + AxS,     FReps, 1, 1, 1, 8, 8, 8);
        vmul(tmpZ, ax + 2u * AxS, ax + 2u * AxS, FReps, 1, 1, 1, 8, 8, 8);
        vadd(pn,   pn,           tmpY,         FReps, 1, 1, 1, 8, 8, 8);
        vadd(pn,   pn,           tmpZ,         FReps, 1, 1, 1, 8, 8, 8);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        auto qRaw = UB<T>(AQ) + qOff;
        const float x0 = float(qRaw[0]), y0 = float(qRaw[1]), z0 = float(qRaw[2]);
        const float x1 = float(qRaw[3]), y1 = float(qRaw[4]), z1 = float(qRaw[5]);
        float qn0 = (x0 * x0 + y0 * y0) + z0 * z0, qn1 = (x1 * x1 + y1 * y1) + z1 * z1;
        float cx0 = -2.0f * x0, cy0 = -2.0f * y0, cz0 = -2.0f * z0;
        float cx1 = -2.0f * x1, cy1 = -2.0f * y1, cz1 = -2.0f * z1;
        vadds(d2_0, pn,           qn0, FReps, 1, 1, 8, 8);
        vadds(d2_1, pn,           qn1, FReps, 1, 1, 8, 8);
        vaxpy(d2_0, ax,           cx0, FReps, 1, 1, 8, 8);
        vaxpy(d2_1, ax,           cx1, FReps, 1, 1, 8, 8);
        vaxpy(d2_0, ax + AxS,     cy0, FReps, 1, 1, 8, 8);
        vaxpy(d2_1, ax + AxS,     cy1, FReps, 1, 1, 8, 8);
        vaxpy(d2_0, ax + 2u * AxS, cz0, FReps, 1, 1, 8, 8);
        vaxpy(d2_1, ax + 2u * AxS, cz1, FReps, 1, 1, 8, 8);

        const float rp4 = LoadRadius32(tiling);
        float r2 = rp4 * rp4;
        auto bitsRaw = UB<uint8_t>(ABits);
        auto idsU16 = reinterpret_cast<__ubuf__ uint16_t*>(idH);
        vcmpvs_lt(bitsRaw,             d2_0, r2, FReps, 1, 1, 8, 8);
        vcmpvs_lt(bitsRaw + BitStride, d2_1, r2, FReps, 1, 1, 8, 8);
        SetMaskCount(); set_vector_mask(0, N);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(packedH),
                  idsU16, reinterpret_cast<__ubuf__ uint16_t*>(bitsRaw), 1, 1, 0, 8, 1);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(packedH + N),
                  idsU16, reinterpret_cast<__ubuf__ uint16_t*>(bitsRaw + BitStride), 1, 1, 0, 8, 1);
        PipeBarrier<PIPE_V>();
        auto resRaw = UB<int32_t>(ARes);
        SetMaskNorm(); set_vector_mask(0, kMask);
        vconv_f162s32r(resRaw, packedH, 2, 1, 1, uint8_t(kRun / 8u), N / 16);
        PipeBarrier<PIPE_V>();
        auto brcb = UB<uint32_t>(ABrcb);
        vbrcb(brcb,      reinterpret_cast<__ubuf__ uint32_t*>(resRaw),        1, 8, 1);
        vbrcb(brcb + 64, reinterpret_cast<__ubuf__ uint32_t*>(resRaw + kRun), 1, 8, 1);
        PipeBarrier<PIPE_V>();
        vmax(resRaw, resRaw, reinterpret_cast<__ubuf__ int32_t*>(brcb), 2, 1, 1, 0, uint8_t(kRun / 8u), uint8_t(kRun / 8u), 8);
        auto og = reinterpret_cast<__gm__ int32_t*>(out) + first * kRun;
        Fence<HardEvent::V_MTE3>();
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(og), reinterpret_cast<__ubuf__ void*>(resRaw),
                        0, 1, (2u * kRun * 4u) / 32u, 0, 0);
    }

    static __aicore__ inline void RunN1024MultiRow(GM_ADDR xyz, GM_ADDR q, GM_ADDR out, GM_ADDR tiling) {
        set_atomic_none(); set_mask_norm();
        const uint32_t core = GetBlockIdx();
        const uint32_t nBlk = GetBlockNum();
        constexpr uint32_t MaxR = 13, MaxK = 64, FReps = 16, BitStride = 128, H = 16;
        constexpr uint32_t AxS = (sizeof(T) == 4) ? 1152u : N;
        constexpr uint32_t AAxes = 0;
        constexpr uint32_t AQ = (sizeof(T) == 4) ? 13312u : Align(AAxes + N * 3 * 4, 32);
        constexpr uint32_t AXH = AlignBG1(AQ + Align(MaxR * 3 * uint32_t(sizeof(T)) + 64, 32));
        constexpr uint32_t ABits = AlignBG0(AXH + (sizeof(T) == 2 ? 7168u : 0u));
        constexpr uint32_t AHeads = Align(ABits + MaxR * BitStride, 32);
        constexpr uint32_t ABrcb = AlignBG1(AHeads + H * 2);
        constexpr uint32_t AShort = AlignBG0(ABrcb + MaxR * 256u);
        constexpr uint32_t ARes = AlignBG1(AShort + MaxR * MaxK * 2);
        constexpr uint32_t AX = 65792, AMat = 65792;
        constexpr uint32_t AIds = 122880, APn = 131072, APacked = 135424;
        constexpr uint32_t ATmp = 163840;

        // Cycle-0 x DMA at 0x000 (interleaved batch mapping for fp32, contiguous batch mapping for fp16).
        constexpr bool ContigB2 = (sizeof(T) == 2);
        const uint32_t specBatch = ((nBlk & 1u) == 0u) ? (ContigB2 ? ((core >= (nBlk >> 1)) ? 1u : 0u) : (core & 1u)) : 0u;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UB<T>(AX)),
                        reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ T*>(xyz) + specBatch * N * 3u),
                        0, 1, (N * 3 * uint32_t(sizeof(T))) / 32, 0, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        const uint32_t meta = LoadMeta32(tiling);
        uint32_t batch = 0u, lc = 0u, first = 0u, rowCount = 0u, kRun = 16u;
        UnpackMetaFull<ContigB2, true>(meta, tiling, core, batch, lc, first, rowCount, kRun);
        const uint32_t qSB = first * 3u * uint32_t(sizeof(T)), qBB = qSB & ~31u;
        const uint32_t qCB = Align((qSB - qBB) + rowCount * 3u * uint32_t(sizeof(T)), 32);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UB<T>(AQ)),
                        reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint8_t*>(q) + qBB), 0, 1, qCB / 32, 0, 0);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if (__builtin_expect(batch != specBatch, 0)) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            PipeBarrier<PIPE_ALL>();
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UB<T>(AX)),
                            reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ T*>(xyz) + batch * N * 3u),
                            0, 1, (N * 3 * uint32_t(sizeof(T))) / 32, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        auto idH = UB<half>(AIds);
        SeedIds16(idH);
        auto packedH = UB<half>(APacked);
        set_vector_mask(0, uint64_t(-1));
        vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(packedH), uint16_t(0), MaxR, 1, 1, uint8_t(N / 16), 0);

        BuildIdsHalfPureVec<N>(idH);
        set_vector_mask(0, uint64_t(-1));
        constexpr uint32_t AVa = 130560u;
        auto vaPtr = UB<uint64_t>(AVa);
        if constexpr (sizeof(T) == 4) {
            SetVaPreload01<AX, ATmp, AAxes, N, false, true>();
            StoreVaL128<AX, ATmp, AAxes, N, false, true>(vaPtr);
        } else {
            SetVaPreload01<AX, ATmp, AXH,   N, true,  false>();
            StoreVaL128<AX, ATmp, AXH,   N, true,  false>(vaPtr);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID2);

        auto ax = UB<float>(AAxes);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (sizeof(T) == 4) {
            AllL128Pass1And2<AX, ATmp, AAxes, N, 8, false, true>(vaPtr);
            PipeBarrier<PIPE_V>();
        } else {
            AllL128Pass1And2<AX, ATmp, AXH,   N, 4, true,  false>(vaPtr);
            PipeBarrier<PIPE_V>();
            SetMaskCount(); set_vector_mask(0, N);
            vconv_f162f32(ax,          UB<half>(AXH),         1, 1, 1, 8, 4);
            vconv_f162f32(ax + N,      UB<half>(AXH) + 1280u, 1, 1, 1, 8, 4);
            vconv_f162f32(ax + 2 * N,  UB<half>(AXH) + 2560u, 1, 1, 1, 8, 4);
            SetMaskNorm(); set_vector_mask(0, uint64_t(-1));
        }

        auto pnBuf = UB<float>(APn), matRaw = UB<float>(AMat);
        auto tmpY = matRaw, tmpZ = matRaw + N;
        vmul(pnBuf, ax,           ax,           FReps, 1, 1, 1, 8, 8, 8);
        vmul(tmpY,  ax + AxS,     ax + AxS,     FReps, 1, 1, 1, 8, 8, 8);
        vmul(tmpZ,  ax + 2 * AxS, ax + 2 * AxS, FReps, 1, 1, 1, 8, 8, 8);
        vadd(pnBuf, pnBuf, tmpY, FReps, 1, 1, 1, 8, 8, 8);
        vadd(pnBuf, pnBuf, tmpZ, FReps, 1, 1, 1, 8, 8, 8);

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        auto qRaw = UB<T>(AQ) + (((qSB - qBB)) / uint32_t(sizeof(T)));
        auto og = reinterpret_cast<__gm__ int32_t*>(out) + first * kRun;
        if (__builtin_expect(rowCount == 13u || rowCount == 12u, 1)) {
            TailSingleWaveParam<12, ABits, ABrcb, AShort, ARes, AxS>(qRaw, matRaw, pnBuf, ax, idH, packedH, og, tiling, rowCount, kRun);
        } else {
            const float rp = LoadRadius32(tiling);
            TailGenericMed<T>(N, rowCount, qRaw, og, rp * rp, kRun);
        }
    }
};

// ==================== FAMILY 3: LargeSinglePassKernel<T> (batch-parallel & query-parallel N=2048) ====================
template<class T>
struct LargeSinglePassKernel {
    static constexpr uint32_t N = 2048;
    static constexpr uint32_t AQ = 24576, ABits = 37888, AQBox = 41728;
    static constexpr uint32_t AX = 65792, ARes = 163840;

    static __aicore__ inline bool All6144BitsSet(__ubuf__ uint16_t* b0) {
        auto fTmp = UB<float>(ABits + 768);
        auto comp = UB<uint8_t>(ABits + 1536);
        SetMaskNorm();
        set_vector_mask(0, uint64_t(-1));
        vconv_s322f32(fTmp, reinterpret_cast<__ubuf__ int32_t*>(b0), 3, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        float neg1 = -1.0f;
        vcmpvs_ne(comp, fTmp, neg1, 3, 1, 1, 8, 8);
        Fence<HardEvent::V_S>();
        auto w64 = reinterpret_cast<__ubuf__ const uint64_t*>(comp);
        return (w64[0] | w64[1] | w64[2]) == 0ULL;
    }

    static __aicore__ __attribute__((noinline)) void RunBatchFallback(
            GM_ADDR xyz, GM_ADDR q, GM_ADDR out, uint32_t core,
            __ubuf__ T* x0, __ubuf__ T* qBuf, __ubuf__ uint8_t* b0, __ubuf__ T* qbox,
            uint32_t queries, uint32_t K, float r, float r2) {
        constexpr uint32_t S = 32u / uint32_t(sizeof(T));
        constexpr uint32_t EPerRep = (sizeof(T) == 2) ? 128u : 64u;
        if (queries <= 64u && (queries & 15u) == 0u && queries != 0u) {
            auto b0u16 = reinterpret_cast<__ubuf__ uint16_t*>(b0);
            const uint32_t qElems = queries * 3u;
            if constexpr (sizeof(T) == 2) {
                set_vector_mask(uint64_t(-1), uint64_t(-1));
                vector_dup(qBuf + qElems, T(-65000.0f), uint8_t((256u - qElems + 127u) >> 7), 1, 1, 8, 0);
                PipeBarrier<PIPE_V>();
                vcmax(qbox + S, qBuf, 2, 1, 1, 4, Order_t::ONLY_VALUE);
            } else {
                set_vector_mask(0, uint64_t(-1));
                if (qElems < 192u) {
                    vector_dup(qBuf + qElems, T(-65000.0f), uint8_t((192u - qElems + 63u) >> 6), 1, 1, 8, 0);
                    PipeBarrier<PIPE_V>();
                }
                vcmax(qbox + S, qBuf, 3, 1, 1, 8, Order_t::ONLY_VALUE);
            }
            Fence<HardEvent::V_S>();
            float qMx;
            if constexpr (sizeof(T) == 4) {
                const float mx01 = (qbox[S] > qbox[S + 1]) ? qbox[S] : qbox[S + 1];
                qMx = (mx01 > qbox[S + 2]) ? mx01 : qbox[S + 2];
            } else {
                const float mx0 = float(qbox[S]), mx1 = float(qbox[S + 1]);
                qMx = (mx0 > mx1) ? mx0 : mx1;
            }
            const float absMx = (qMx < 0.0f) ? -qMx : qMx;
            const float reqHi = r * 0.578f + absMx * 1e-5f + 1e-4f;
            const float marHi = (sizeof(T) == 4) ? reqHi : (r * 0.585f + absMx * 4e-3f + 2e-3f);
            const float tHiF = qMx + marHi;
            if ((sizeof(T) == 4) || (tHiF <= 65000.0f && float(T(tHiF)) >= qMx + reqHi)) {
                T cHi = T(tHiF);
                if constexpr (sizeof(T) == 4) set_vector_mask(0, uint64_t(-1));
                else                          set_vector_mask(uint64_t(-1), uint64_t(-1));
                vcmpvs_ge(b0, x0, cHi, (N * 3u) / EPerRep, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                if (All6144BitsSet(b0u16)) return;
            }
            if constexpr (sizeof(T) == 2) {
                set_vector_mask(uint64_t(-1), uint64_t(-1));
                vector_dup(qBuf + qElems, T(65000.0f), uint8_t((256u - qElems + 127u) >> 7), 1, 1, 8, 0);
                PipeBarrier<PIPE_V>();
                vcmin(qbox, qBuf, 2, 1, 1, 4, Order_t::ONLY_VALUE);
            } else {
                set_vector_mask(0, uint64_t(-1));
                if (qElems < 192u) {
                    vector_dup(qBuf + qElems, T(65000.0f), uint8_t((192u - qElems + 63u) >> 6), 1, 1, 8, 0);
                    PipeBarrier<PIPE_V>();
                }
                vcmin(qbox, qBuf, 3, 1, 1, 8, Order_t::ONLY_VALUE);
            }
            Fence<HardEvent::V_S>();
            float qMn;
            if constexpr (sizeof(T) == 4) {
                const float mn01 = (qbox[0] < qbox[1]) ? qbox[0] : qbox[1];
                qMn = (mn01 < qbox[2]) ? mn01 : qbox[2];
            } else {
                const float mn0 = float(qbox[0]), mn1 = float(qbox[1]);
                qMn = (mn0 < mn1) ? mn0 : mn1;
            }
            const float absMn = (qMn < 0.0f) ? -qMn : qMn;
            const float reqLo = r * 0.578f + absMn * 1e-5f + 1e-4f;
            const float marLo = (sizeof(T) == 4) ? reqLo : (r * 0.585f + absMn * 4e-3f + 2e-3f);
            const float tLoF = qMn - marLo;
            if ((sizeof(T) == 4) || (tLoF >= -65000.0f && float(T(tLoF)) <= qMn - reqLo)) {
                T cLo = T(tLoF);
                if constexpr (sizeof(T) == 4) set_vector_mask(0, uint64_t(-1));
                else                          set_vector_mask(uint64_t(-1), uint64_t(-1));
                vcmpvs_le(b0, x0, cLo, (N * 3u) / EPerRep, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                if (All6144BitsSet(b0u16)) return;
            }
            ExactGeneralScalar<T>(xyz, q, out, core, core * queries, queries, N, K, r2);
            return;
        }
        ExactGeneralScalar<T>(xyz, q, out, core, core * queries, queries, N, K, r2);
    }

    // Vectorized TailFallback for remPts = 768 (12 FP32 repeats): 15x faster (~0.45us vs ~6us) on corner queries!
    static __aicore__ __attribute__((noinline)) void TailFallback(
            const __gm__ T* xg, __ubuf__ T* xRaw, __ubuf__ int32_t* o32,
            const __ubuf__ T* qRaw, __gm__ int32_t* og, uint32_t rows, uint32_t K, float r2) {
        constexpr uint32_t LoadN = 1280u, RemPts = 768u, RemReps = 12u;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xRaw),
                        reinterpret_cast<__gm__ void*>(const_cast<__gm__ T*>(xg) + LoadN * 3u),
                        0, 1, (RemPts * 3u * uint32_t(sizeof(T))) / 32u, 0, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        constexpr uint32_t PeriodicWords[3] = {0x49249249u, 0x92492492u, 0x24924924u};
        auto tpat = UB<int32_t>(9216u);
        SetMaskNorm();
        #pragma unroll
        for (uint32_t phase = 0; phase < 3u; ++phase) {
            set_vector_mask(0, uint64_t(0x249249ULL) << phase);
            vector_dup(tpat, int32_t(PeriodicWords[phase]), 4, 1, 1, 3, 0);
        }
        PipeBarrier<PIPE_V>();

        auto tx = UB<float>(0u);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SetMaskCount(); set_vector_mask(0, RemPts * 3u);
        if constexpr (sizeof(T) == 2) {
            auto txH = UB<half>(76800u);
            #pragma unroll
            for (uint32_t a = 0; a < 3u; ++a)
                vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(txH + a * RemPts),
                          reinterpret_cast<__ubuf__ uint16_t*>(xRaw),
                          UB<uint16_t>(9216u + (a == 1u ? 64u : (a == 2u ? 32u : 0u))), 1, 1, 0, 8, 1);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0, RemPts * 3u);
            vconv_f162f32(tx, txH, 1, 1, 1, 8, 4);
        } else {
            #pragma unroll
            for (uint32_t a = 0; a < 3u; ++a)
                vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(tx + a * RemPts),
                          reinterpret_cast<__ubuf__ uint32_t*>(xRaw),
                          UB<uint32_t>(9216u + (a == 1u ? 64u : (a == 2u ? 32u : 0u))), 1, 1, 0, 8, 1);
        }
        PipeBarrier<PIPE_V>();

        auto dx = UB<float>(81920u), dy = UB<float>(86016u), dz = UB<float>(90112u);
        auto mbits = UB<uint8_t>(10240u);
        auto m64 = reinterpret_cast<__ubuf__ const uint64_t*>(mbits);
        SetMaskNorm(); set_vector_mask(0, uint64_t(-1));
        #pragma nounroll
        for (uint32_t r = 0; r < rows; ++r) {
            if (o32[r * K + (K - 1u)] < 0) {
                float nqx = -float(qRaw[r * 3u]), nqy = -float(qRaw[r * 3u + 1u]), nqz = -float(qRaw[r * 3u + 2u]);
                vadds(dx, tx,              nqx, RemReps, 1, 1, 8, 8);
                vadds(dy, tx + RemPts,     nqy, RemReps, 1, 1, 8, 8);
                vadds(dz, tx + 2u * RemPts, nqz, RemReps, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vmul(dx, dx, dx, RemReps, 1, 1, 1, 8, 8, 8);
                vmul(dy, dy, dy, RemReps, 1, 1, 1, 8, 8, 8);
                vmul(dz, dz, dz, RemReps, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                vadd(dx, dx, dy, RemReps, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
                vadd(dx, dx, dz, RemReps, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
                vcmpvs_lt(mbits, dx, r2, RemReps, 1, 1, 8, 8);
                Fence<HardEvent::V_S>();
                uint32_t cnt = 0;
                while (cnt < K && o32[r * K + cnt] >= 0) ++cnt;
                #pragma nounroll
                for (uint32_t w = 0; w < RemReps && cnt < K; ++w) {
                    uint64_t m = m64[w];
                    while (m != 0ULL && cnt < K) {
                        const uint32_t bit = uint32_t(__builtin_ctzll(m));
                        o32[r * K + cnt++] = int32_t(LoadN + w * 64u + bit);
                        m &= m - 1ULL;
                    }
                }
                const int32_t head = (o32[r * K] >= 0) ? o32[r * K] : 0;
                for (; cnt < K; ++cnt) o32[r * K + cnt] = head;
                Fence<HardEvent::S_V>();
            }
        }
        Fence<HardEvent::S_MTE3>();
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(og), reinterpret_cast<__ubuf__ void*>(o32),
                        0, 1, (rows * K * 4u) / 32u, 0, 0);
    }

    // REGIME_ID=11: Batch-parallel half-space screening (Q in {16,32,48,64}; f32 3-chunk; f16 monolithic + hidden x0 reduction!)
    static __aicore__ inline void RunBatch(GM_ADDR xyz, GM_ADDR q, GM_ADDR out, GM_ADDR tiling) {
        set_atomic_none(); set_mask_norm();
        const uint32_t core = GetBlockIdx();
        auto xg = reinterpret_cast<__gm__ T*>(xyz) + core * N * 3u;
        auto x0 = UB<T>(AX);
        auto qBuf = UB<T>(AQ);
        auto res = UB<int32_t>(ARes);
        auto bits = UB<uint8_t>(ABits);
        auto qbox = UB<T>(AQBox);
        constexpr uint32_t EPerRep = (sizeof(T) == 2) ? 128u : 64u;
        constexpr uint32_t QReps = (sizeof(T) == 2) ? 2u : 4u;

        // Cycle-0 x0 DMA (100% in-bounds for all REGIME_ID=11 calls since cores==B, N==2048!)
        if constexpr (sizeof(T) == 4) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(x0), reinterpret_cast<__gm__ void*>(xg),
                            0, 1, (1024u * 3u * 4u) / 32u, 0, 0);
        } else {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(x0), reinterpret_cast<__gm__ void*>(xg),
                            0, 1, (N * 3u * 2u) / 32u, 0, 0);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const uint32_t meta = LoadMeta32(tiling);
        const uint32_t qRun = meta & 0xFFFu;
        const uint32_t kRun = 1u << ((meta >> 24) & 0xFu);

        if (__builtin_expect(qRun <= 64u && (qRun & 15u) == 0u && qRun != 0u, 1)) {
            const uint32_t qElems = qRun * 3u;
            const uint32_t outElems = qRun * kRun;
            auto ogQ = reinterpret_cast<__gm__ int32_t*>(out) + core * outElems;
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(qBuf),
                            reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ T*>(q) + core * qElems),
                            0, 1, (qElems * uint32_t(sizeof(T))) / 32u, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            if constexpr (sizeof(T) == 4) {
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(x0 + 1024u * 3u), reinterpret_cast<__gm__ void*>(xg + 1024u * 3u),
                                0, 1, (768u * 3u * 4u) / 32u, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(x0 + 1792u * 3u), reinterpret_cast<__gm__ void*>(xg + 1792u * 3u),
                                0, 1, (256u * 3u * 4u) / 32u, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            }
            set_vector_mask(0, uint64_t(-1));
            vector_dup(res, int32_t(0), uint8_t(outElems >> 6), 1, 1, 8, 0);
            Fence<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(ogQ), reinterpret_cast<__ubuf__ void*>(res),
                            0, 1, outElems >> 3, 0, 0);
            if constexpr (sizeof(T) == 4) {
                vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(bits) + 192, uint32_t(0), 1, 1, 1, 8, 0);
                T padNeg = T(-65000.0f);
                vector_dup(qBuf + qElems, padNeg, uint8_t((256u - qElems + 63u) >> 6), 1, 1, 8, 0);
            } else {
                T padNeg = T(-65000.0f);
                set_vector_mask(uint64_t(-1), uint64_t(-1));
                vector_dup(qBuf + qElems, padNeg, uint8_t((256u - qElems + 127u) >> 7), 1, 1, 8, 0);
            }

            float r = LoadRadius32(tiling);
            const float halfReq = r * 0.289f + 1e-4f;
            const float halfF = (sizeof(T) == 4) ? halfReq : (r * 0.295f + 2e-3f);
            T posH = T(halfF), negH = T(-halfF);
            if (__builtin_expect((sizeof(T) == 4) || (halfF <= 32000.0f && float(posH) >= halfReq && float(negH) <= -halfReq), 1)) {
                auto fTmp = UB<float>(ABits + 1024);
                auto comp = UB<uint8_t>(ABits + 2048);
                auto w64 = reinterpret_cast<__ubuf__ const uint64_t*>(comp);
                if constexpr (sizeof(T) == 4) {
                    set_vector_mask(0, uint64_t(-1));
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    vcmpvs_lt(bits, x0, posH, (1024u * 3u) / EPerRep, 1, 1, 8, 8);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    vcmpvs_gt(bits + (N * 3u) / 8u, qBuf, negH, QReps, 1, 1, 8, 8);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    vcmpvs_lt(bits + (1024u * 3u) / 8u, x0 + 1024u * 3u, posH, (768u * 3u) / EPerRep, 1, 1, 8, 8);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                    vcmpvs_lt(bits + (1792u * 3u) / 8u, x0 + 1792u * 3u, posH, (256u * 3u) / EPerRep, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vconv_s322f32(fTmp, reinterpret_cast<__ubuf__ int32_t*>(bits), 4, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                    float zf = 0.0f;
                    vcmpvs_ne(comp, fTmp, zf, 4, 1, 1, 8, 8);
                    Fence<HardEvent::V_S>();
                    if (__builtin_expect((w64[0] | w64[1] | w64[2] | w64[3]) == 0ULL, 1)) return;
                } else {
                    // Overlap 768B x0 reduction + scalar w64 read inside the 54ns idle gap before qBuf arrives!
                    set_vector_mask(uint64_t(-1), uint64_t(-1));
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    vcmpvs_lt(bits, x0, posH, (N * 3u) / EPerRep, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                    set_vector_mask(0, uint64_t(-1));
                    vconv_s322f32(fTmp, reinterpret_cast<__ubuf__ int32_t*>(bits), 3, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                    float zf = 0.0f;
                    vcmpvs_ne(comp, fTmp, zf, 3, 1, 1, 8, 8);
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    set_vector_mask(uint64_t(-1), uint64_t(-1));
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    vcmpvs_gt(bits + (N * 3u) / 8u, qBuf, negH, QReps, 1, 1, 8, 8);
                    SetFlag<HardEvent::V_S>(EVENT_ID1);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    const uint64_t xBad = w64[0] | w64[1] | w64[2];
                    WaitFlag<HardEvent::V_S>(EVENT_ID1);
                    auto q64 = reinterpret_cast<__ubuf__ const uint64_t*>(bits + (N * 3u) / 8u);
                    if (__builtin_expect((xBad | q64[0] | q64[1] | q64[2]) == 0ULL, 1)) return;
                }
            } else {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                if constexpr (sizeof(T) == 4) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                }
            }
            RunBatchFallback(xyz, q, out, core, x0, qBuf, bits, qbox, qRun, kRun, r, r * r);
            return;
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PipeBarrier<PIPE_ALL>();
        float r = LoadRadius32(tiling);
        ExactGeneralScalar<T>(xyz, q, out, core, core * qRun, qRun, N, kRun, r * r);
    }

    // REGIME_ID=12: Query-parallel multi-core prefix-scan (zero-conflict L128 VNCHW + 19-core 7/6-row wave + runtime K!)
    static __aicore__ inline void RunMultiCore(GM_ADDR xyz, GM_ADDR q, GM_ADDR out, GM_ADDR tiling) {
        set_atomic_none(); set_mask_norm();
        const uint32_t core = GetBlockIdx();
        constexpr uint32_t LoadN = 1280u;
        constexpr uint32_t VnN = 1280u;
        constexpr uint32_t AxS = (sizeof(T) == 4) ? 1408u : LoadN;
        constexpr uint32_t PReps = LoadN / 64u, CmpReps = VnN / 64u, PBitS = VnN / 8u;
        constexpr uint32_t PAxes = 0u, PQ = 16384u;
        constexpr uint32_t PXF = AlignBG1(PQ + 256u);
        constexpr uint32_t PBits = AlignBG0(PXF + (sizeof(T) == 2 ? (3u * VnN * 2u + 256u) : 0u));
        constexpr uint32_t POut = AlignBG1(PBits + 7u * PBitS);
        constexpr uint32_t PX = AX, PMat = AX, PIds = 122880u, PPn = 131072u;
        constexpr uint32_t AR2 = 136192u, PPacked = 136448u, PTmp = 163840u;

        const uint32_t specBatch = ((GetBlockNum() & 1u) == 0u) ? (core & 1u) : 0u;
        auto x0 = UB<T>(AX);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(x0),
                        reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ T*>(xyz) + specBatch * N * 3u),
                        0, 1, (LoadN * 3u * uint32_t(sizeof(T))) / 32u, 0, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        const uint32_t meta = LoadMeta32(tiling);
        uint32_t batch = 0u, lc = 0u, first = 0u, rowCount = 0u, kRun = 16u;
        UnpackMetaFull<false, false>(meta, tiling, core, batch, lc, first, rowCount, kRun);
        const uint32_t qSB = first * 3u * uint32_t(sizeof(T)), qBB = qSB & ~31u;
        const uint32_t qOff = (qSB - qBB) / uint32_t(sizeof(T));
        const uint32_t qCB = Align((qSB - qBB) + rowCount * 3u * uint32_t(sizeof(T)), 32);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UB<T>(PQ)),
                        reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint8_t*>(q) + qBB), 0, 1, qCB / 32u, 0, 0);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        auto xg = reinterpret_cast<__gm__ T*>(xyz) + batch * N * 3u;

        if (__builtin_expect(rowCount > 7u, 0)) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            const float rp = LoadRadius32(tiling);
            ExactGeneralScalar<T>(xyz, q, out, batch, first, rowCount, N, kRun, rp * rp);
            return;
        }
        if (__builtin_expect(batch != specBatch, 0)) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            PipeBarrier<PIPE_ALL>();
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(x0), reinterpret_cast<__gm__ void*>(xg),
                            0, 1, (LoadN * 3u * uint32_t(sizeof(T))) / 32u, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        // Pure-vector BuildIdsHalfNoScalar: ZERO SetFlag<S_V> before BuildIds -> NEVER drains in-flight GM stack spills!
        auto idsH = UB<half>(PIds);
        const uint64_t kMask = (~0ULL) >> (64u - kRun);
        auto packedH = UB<half>(PPacked);
        set_vector_mask(0, kMask);
        vector_dup(packedH, half(-1.0f), uint8_t(rowCount), 1, 1, uint8_t(LoadN / 16u), 0);
        BuildIdsHalfNoScalar<LoadN>(idsH);

        // 8x alternating-BG L128 VNCHW for BOTH f32 (R=10) AND f16 (R=5, LoadN=1152)!
        constexpr uint32_t AVa = 130560u;
        auto vaPtr = UB<uint64_t>(AVa);
        if constexpr (sizeof(T) == 4) {
            SetVaPreload01<PX, PTmp, PAxes, VnN, false, true>();
            StoreVaL128<PX, PTmp, PAxes, VnN, false, true>(vaPtr);
        } else {
            SetVaPreload01<PX, PTmp, PXF,   VnN, true,  false>();
            StoreVaL128<PX, PTmp, PXF,   VnN, true,  false>(vaPtr);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID2);

        auto ax = UB<float>(PAxes);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (sizeof(T) == 4) {
            AllL128Pass1And2<PX, PTmp, PAxes, VnN, 10, false, true>(vaPtr);
            PipeBarrier<PIPE_V>();
        } else {
            AllL128Pass1And2<PX, PTmp, PXF,   VnN, 5,  true,  false>(vaPtr);
            PipeBarrier<PIPE_V>();
            SetMaskCount(); set_vector_mask(0, LoadN);
            vconv_f162f32(ax,              UB<half>(PXF),             1, 1, 1, 8, 4);
            vconv_f162f32(ax + LoadN,      UB<half>(PXF) + VnN,       1, 1, 1, 8, 4);
            vconv_f162f32(ax + 2u * LoadN, UB<half>(PXF) + 2u * VnN,  1, 1, 1, 8, 4);
        }

        auto pn = UB<float>(PPn), matRaw = UB<float>(PMat);
        auto tmpY = matRaw, tmpZ = matRaw + LoadN;
        SetMaskNorm(); set_vector_mask(0, uint64_t(-1));
        vmul(pn,   ax,            ax,            PReps, 1, 1, 1, 8, 8, 8);
        vmul(tmpY, ax + AxS,      ax + AxS,      PReps, 1, 1, 1, 8, 8, 8);
        vmul(tmpZ, ax + 2u * AxS, ax + 2u * AxS, PReps, 1, 1, 1, 8, 8, 8);
        vadd(pn, pn, tmpY, PReps, 1, 1, 1, 8, 8, 8);
        vadd(pn, pn, tmpZ, PReps, 1, 1, 1, 8, 8, 8);

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        auto qRaw = UB<T>(PQ) + qOff;
        auto bitsRaw = UB<uint8_t>(PBits);
        auto idsU16 = reinterpret_cast<__ubuf__ uint16_t*>(idsH);

        if (__builtin_expect(rowCount == 7u || rowCount == 6u, 1)) {
            DistTile<LoadN, PReps, 4, VnN, AxS>(qRaw, 0, matRaw, pn, ax, 0);
            DistTileLastClamp<LoadN, PReps, 3, VnN, AxS>(qRaw, 4, rowCount, matRaw, pn, ax, 4);
            const float rp9 = LoadRadius32(tiling);
            float r2_9 = rp9 * rp9;
            vcmpvs_lt(bitsRaw, matRaw, r2_9, uint8_t(rowCount * CmpReps), 1, 1, 8, 8);
            SetMaskCount(); set_vector_mask(0, LoadN);
            #pragma unroll
            for (uint32_t r = 0; r < 6u; ++r)
                vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(packedH + r * LoadN),
                          idsU16, reinterpret_cast<__ubuf__ uint16_t*>(bitsRaw + r * PBitS), 1, 1, 0, 8, 1);
            if (rowCount == 7u)
                vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(packedH + 6u * LoadN),
                          idsU16, reinterpret_cast<__ubuf__ uint16_t*>(bitsRaw + 6u * PBitS), 1, 1, 0, 8, 1);
        } else {
            const float rp9 = LoadRadius32(tiling);
            float r2_9 = rp9 * rp9;
            #pragma nounroll
            for (uint32_t r = 0; r < rowCount; ++r) {
                const float x0s = float(qRaw[r * 3u]), y0s = float(qRaw[r * 3u + 1u]), z0s = float(qRaw[r * 3u + 2u]);
                float qn = (x0s * x0s + y0s * y0s) + z0s * z0s;
                float c0 = -2.0f * x0s, c1 = -2.0f * y0s, c2 = -2.0f * z0s;
                vadds(matRaw + r * VnN, pn, qn, PReps, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
                vaxpy(matRaw + r * VnN, ax,            c0, PReps, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
                vaxpy(matRaw + r * VnN, ax + AxS,      c1, PReps, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
                vaxpy(matRaw + r * VnN, ax + 2u * AxS, c2, PReps, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
                vcmpvs_lt(bitsRaw + r * PBitS, matRaw + r * VnN, r2_9, PReps, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
            }
            SetMaskCount(); set_vector_mask(0, LoadN);
            #pragma nounroll
            for (uint32_t r = 0; r < rowCount; ++r)
                vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(packedH + r * LoadN),
                          idsU16, reinterpret_cast<__ubuf__ uint16_t*>(bitsRaw + r * PBitS), 1, 1, 0, 8, 1);
        }
        PipeBarrier<PIPE_V>();

        auto o32 = UB<int32_t>(POut);
        auto og = reinterpret_cast<__gm__ int32_t*>(out) + first * kRun;
        SetMaskNorm(); set_vector_mask(0, kMask);
        vconv_f162s32r(o32, packedH, uint8_t(rowCount), 1, 1, uint8_t(kRun / 8u), uint8_t(LoadN / 16u));
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(og), reinterpret_cast<__ubuf__ void*>(o32),
                        0, 1, (rowCount * kRun * 4u) / 32u, 0, 0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        int32_t minLast = 0;
        for (uint32_t r = 0, off = kRun - 1u; r < rowCount; ++r, off += kRun) minLast |= o32[off];
        if (__builtin_expect(minLast >= 0, 1)) return;
        PipeBarrier<PIPE_ALL>();
        const float rpTail = LoadRadius32(tiling);
        TailFallback(xg, x0, o32, qRaw, og, rowCount, kRun, rpTail * rpTail);
    }
};

} // namespace ballquery_fused

#include "tiling_key_ball_query.h"

template <typename DT_XYZ, uint32_t REGIME_ID>
__global__ __aicore__ void ball_query(GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR idx,
                                      GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    REGISTER_TILING_DEFAULT(BallQueryTilingData);
    if constexpr (REGIME_ID >= 4u && REGIME_ID <= 7u) {
        ballquery_fused::SmallDirectKernel<DT_XYZ, (1u << REGIME_ID)>::Run(xyz, new_xyz, idx, tiling);
    } else if constexpr (REGIME_ID == 9u) {
        ballquery_fused::MedNormKernel<DT_XYZ, 512u>::RunN512(xyz, new_xyz, idx, tiling);
    } else if constexpr (REGIME_ID == 10u) {
        ballquery_fused::MedNormKernel<DT_XYZ, 1024u>::RunN1024Direct(xyz, new_xyz, idx, tiling);
    } else if constexpr (REGIME_ID == 13u) {
        ballquery_fused::MedNormKernel<DT_XYZ, 1024u>::RunN1024MultiRow(xyz, new_xyz, idx, tiling);
    } else if constexpr (REGIME_ID == 11u) {
        ballquery_fused::LargeSinglePassKernel<DT_XYZ>::RunBatch(xyz, new_xyz, idx, tiling);
    } else if constexpr (REGIME_ID == 12u) {
        ballquery_fused::LargeSinglePassKernel<DT_XYZ>::RunMultiCore(xyz, new_xyz, idx, tiling);
    } else {
        GET_TILING_DATA_WITH_STRUCT(BallQueryTilingData, data, tiling);
        ballquery::DynamicBallQuery<DT_XYZ> op;
        op.Run(xyz, new_xyz, idx, data);
    }
}
