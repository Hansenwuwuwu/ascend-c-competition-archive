#include "kernel_operator.h"
#include "c_api/asc_simd.h"

#include "ball_query_tiling.h"
#include "tiling_key_ball_query.h"

using namespace AscendC;

namespace {
constexpr uint32_t kMaxPoints = 2048;

template <HardEvent event>
__aicore__ inline void Sync() {
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

template <class U>
__aicore__ inline constexpr U ROUND8(U x) { return (x + 7) / 8 * 8; }
template <class U>
__aicore__ inline constexpr U ROUND32(U x) { return (x + 31) / 32 * 32; }
template <class U>
__aicore__ inline constexpr U ROUND256(U x) { return (x + 255) / 256 * 256; }

#define BQ_UB(type, off) ((__ubuf__ type*)((__ubuf__ uint8_t*)asc_get_phy_buf_addr(0) + (off)))

__aicore__ inline void BqSyncSV() {
    asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_V, event_t::EVENT_ID0);
    asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_V, event_t::EVENT_ID0);
}
__aicore__ inline void BqSyncVS() {
    asc_sync_notify(pipe_t::PIPE_V, pipe_t::PIPE_S, event_t::EVENT_ID0);
    asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_S, event_t::EVENT_ID0);
}
__aicore__ inline void BqSyncVMte3() {
    asc_sync_notify(pipe_t::PIPE_V, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
    asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
}
__aicore__ inline void BqVBar() { asc_sync_pipe(pipe_t::PIPE_V); }
__aicore__ inline half NegHalf(half v) {
    union { half h; uint16_t u; } x;
    x.h = v;
    x.u ^= 0x8000u;
    return x.h;
}

__aicore__ inline void SeedIdx16(__ubuf__ int16_t* idx16) {
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)idx16;
    p[0] = 0x0003000200010000ULL;
    p[1] = 0x0007000600050004ULL;
    p[2] = 0x000b000a00090008ULL;
    p[3] = 0x000f000e000d000cULL;
}


__aicore__ inline void SeedIdxH(__ubuf__ half* idxH) {
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)idxH;
    p[0] = 0x420040003c000000ULL; // 0, 1, 2, 3
    p[1] = 0x4700460045004400ULL; // 4, 5, 6, 7
    p[2] = 0x4980490048804800ULL; // 8, 9, 10, 11
    p[3] = 0x4b804b004a804a00ULL; // 12, 13, 14, 15
}

template <uint32_t ROW_BYTES, uint32_t QMAX>
__aicore__ inline void SeedHalfRowWords(__ubuf__ uint32_t* rowWords) {
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)rowWords;
    constexpr uint32_t PAD = (QMAX + 3) / 4 * 4;
    #pragma unroll
    for (uint32_t r = 0; r < PAD; ++r) {
        const uint64_t off = uint64_t(r) * ROW_BYTES;
        p[r] = off | (off << 32);
    }
}

template <uint32_t N>
__aicore__ inline void BuildOff3AndIdxH(__ubuf__ int32_t* off3, __ubuf__ half* idxH) {
    #pragma unroll
    for (uint32_t span = 8; span < N; span *= 2) {
        asc_add_scalar(off3 + span, off3, int32_t(span * 12u), span);
        if (span >= 16) asc_add_scalar(idxH + span, idxH, static_cast<half>(int32_t(span)), span);
        BqVBar();
    }
    asc_add_scalar(off3 + N,     off3, int32_t(4), N);
    asc_add_scalar(off3 + 2 * N, off3, int32_t(8), N);
    BqVBar();
}

__aicore__ inline void SeedIdx32(__ubuf__ int32_t* idx32) {
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)idx32;
    p[0] = 0x0000000100000000ULL;
    p[1] = 0x0000000300000002ULL;
    p[2] = 0x0000000500000004ULL;
    p[3] = 0x0000000700000006ULL;
}

template <uint32_t STRIDE_BYTES, uint32_t CNT>
__aicore__ inline void SeedRowOff(__ubuf__ int32_t* rowOut) {
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)rowOut;
    #pragma unroll
    for (uint32_t i = 0; i < CNT / 2; ++i) {
        const uint64_t lo = uint64_t(2 * i) * STRIDE_BYTES;
        const uint64_t hi = uint64_t(2 * i + 1) * STRIDE_BYTES;
        p[i] = lo | (hi << 32);
    }
}

template <uint32_t CNT>
__aicore__ inline void ZeroU32(__ubuf__ void* dst) {
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)dst;
    #pragma unroll
    for (uint32_t i = 0; i < CNT / 2; ++i) p[i] = 0ULL;
}

__aicore__ inline void InitPattern32(__ubuf__ uint32_t* pat) {
    __ubuf__ uint64_t* p64 = (__ubuf__ uint64_t*)pat;
    constexpr uint64_t q0 = 0x9249249249249249ULL;
    constexpr uint64_t q1 = 0x4924924924924924ULL;
    constexpr uint64_t q2 = 0x2492492492492492ULL;
    p64[0] = q0; p64[1] = q1; p64[2] = q2; p64[3] = 0ULL;
    p64[4] = q2; p64[5] = q0; p64[6] = q1; p64[7] = 0ULL;
    p64[8] = q1; p64[9] = q2; p64[10] = q0; p64[11] = 0ULL;
}

__aicore__ inline void InitPattern16(__ubuf__ uint32_t* pat) {
    __ubuf__ uint64_t* p64 = (__ubuf__ uint64_t*)pat;
    constexpr uint64_t q0 = 0x9249249249249249ULL;
    constexpr uint64_t q1 = 0x4924924924924924ULL;
    constexpr uint64_t q2 = 0x2492492492492492ULL;
    #pragma unroll 1
    for (uint32_t r = 0; r < 2; ++r) {
        p64[0 + r * 3] = q0; p64[1 + r * 3] = q1; p64[2 + r * 3] = q2;
        p64[8 + r * 3] = q2; p64[9 + r * 3] = q0; p64[10 + r * 3] = q1;
        p64[16 + r * 3] = q1; p64[17 + r * 3] = q2; p64[18 + r * 3] = q0;
    }
    p64[6] = 0ULL; p64[7] = 0ULL;
    p64[14] = 0ULL; p64[15] = 0ULL;
    p64[22] = 0ULL; p64[23] = 0ULL;
}

template <class T, uint32_t TOTAL_BYTES>
__aicore__ inline __ubuf__ T* CopyQueryNoAlign(__ubuf__ T* qBuf, GM_ADDR query, uint64_t firstRow, uint32_t qRows) {
    const uint32_t lenB = qRows * 3 * uint32_t(sizeof(T));
    const uint32_t copyB = ROUND32(lenB);
    const uint64_t byteOff = firstRow * 3 * uint64_t(sizeof(T));
    const uint64_t srcOff = (byteOff + copyB <= TOTAL_BYTES) ? byteOff : (uint64_t(TOTAL_BYTES) - copyB);
    asc_copy_gm2ub(qBuf, (__gm__ uint8_t*)query + srcOff, copyB);
    return (__ubuf__ T*)((__ubuf__ uint8_t*)qBuf + (byteOff - srcOff));
}


__aicore__ inline void SeedOff3_F32(__ubuf__ int32_t* off3) {
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)off3;
    p[0] = (12ULL << 32) | 0ULL;
    p[1] = (36ULL << 32) | 24ULL;
    p[2] = (60ULL << 32) | 48ULL;
    p[3] = (84ULL << 32) | 72ULL;
}

template <uint32_t N, bool BUILD_IDX16>
__aicore__ inline void BuildOff3Direct(__ubuf__ int32_t* off3, __ubuf__ int16_t* idx16) {
    #pragma unroll
    for (uint32_t span = 8; span < N; span *= 2) {
        asc_add_scalar(off3 + span, off3, int32_t(span * 12u), span);
        if constexpr (BUILD_IDX16) {
            if (span >= 16) asc_add_scalar(idx16 + span, idx16, int16_t(span), span);
        }
        BqVBar();
    }
    asc_add_scalar(off3 + N,     off3, int32_t(4), N);
    asc_add_scalar(off3 + 2 * N, off3, int32_t(8), N);
    BqVBar();
}

// Build idx32[0..N), off3[0..3*N) for VGATHER (elemBytes = 4 for float, 2 for half),
// and optionally idx16[0..N), all interleaved under xyz MTE2 shadow!
template <uint32_t N, uint32_t ELEM_BYTES, bool BUILD_IDX16>
__aicore__ inline void BuildGatherAndIdx(__ubuf__ int32_t* idx32, __ubuf__ int32_t* off3, __ubuf__ int16_t* idx16) {
    #pragma unroll
    for (uint32_t span = 8; span < N; span *= 2) {
        asc_add_scalar(idx32 + span, idx32, int32_t(span), span);
        if constexpr (BUILD_IDX16) {
            if (span >= 16) {
                asc_add_scalar(idx16 + span, idx16, int16_t(span), span);
            }
        }
        BqVBar();
    }
    asc_mul_scalar(off3, idx32, int32_t(3 * ELEM_BYTES), N);
    BqVBar();
    asc_add_scalar(off3 + N,     off3, int32_t(ELEM_BYTES), N);
    asc_add_scalar(off3 + 2 * N, off3, int32_t(2 * ELEM_BYTES), N);
    BqVBar();
}
}  // namespace

// ============================================================================
// Mode 0: General fallback kernel (arbitrary B, N, M, nsample, radius)
// ============================================================================
template <class T>
class KernelBallQuery {
public:
    __aicore__ inline void Init(GM_ADDR xyz, GM_ADDR newXyz, GM_ADDR idx,
                               const BallQueryTilingData &tiling) {
        data_ = tiling;
        capacity_ = data_.cachePoints;
        xyz_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(xyz));
        query_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(newXyz));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(idx));
        if constexpr (IsSameType<T, half>::value) {
            pipe_.InitBuffer(inputBuf_, capacity_ * 3 * sizeof(T));
        }
        pipe_.InitBuffer(floatBuf_, capacity_ * 3 * sizeof(float));
        pipe_.InitBuffer(coordBuf_, capacity_ * 3 * sizeof(float));
        pipe_.InitBuffer(scratchBuf_, capacity_ * 3 * sizeof(float));
        pipe_.InitBuffer(indexBuf_, capacity_ * sizeof(int32_t));
        pipe_.InitBuffer(offsetBuf_, capacity_ * sizeof(uint32_t));
        pipe_.InitBuffer(maskBuf_, (capacity_ / 8 + 31) / 32 * 32);
        pipe_.InitBuffer(compactBuf_, capacity_ * sizeof(int32_t));
        pipe_.InitBuffer(outputBuf_, kMaxPoints * sizeof(int32_t));
        pipe_.InitBuffer(queryBuf_, (data_.queryGroupSize * 3 * sizeof(T) + 31) / 32 * 32);
        auto indices = indexBuf_.Get<int32_t>();
        auto offsets = offsetBuf_.Get<int32_t>();
        CreateVecIndex(indices, int32_t(0), capacity_);
        PipeBarrier<PIPE_V>();
        Muls(offsets, indices, int32_t(12), capacity_);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Process() {
        uint64_t cachedBatch = ~uint64_t(0);
        const uint64_t groups = (data_.totalQueries + data_.queryGroupSize - 1) /
                                data_.queryGroupSize;
        const bool stage = data_.numPoints <= capacity_ && data_.nsample <= 256;
        for (uint64_t group = GetBlockIdx(); group < groups; group += GetBlockNum()) {
            const uint64_t firstRow = group * data_.queryGroupSize;
            const uint32_t rows = data_.totalQueries - firstRow < data_.queryGroupSize ?
                                  data_.totalQueries - firstRow : data_.queryGroupSize;
            auto q = queryBuf_.Get<T>();
            DataCopyPad(q, query_[firstRow * 3], {1, rows * 3 * uint32_t(sizeof(T)), 0, 0, 0},
                        DataCopyPadExtParams<T>{true, 0, 0, T(0)});
            Sync<HardEvent::MTE2_S>();
            for (uint32_t r = 0; r < rows; ++r) {
                const uint64_t row = firstRow + r;
                const uint64_t batch = row / data_.numQueries;
                qx_ = static_cast<float>(q.GetValue(r * 3));
                qy_ = static_cast<float>(q.GetValue(r * 3 + 1));
                qz_ = static_cast<float>(q.GetValue(r * 3 + 2));
                if (data_.numPoints <= capacity_) {
                    if (batch != cachedBatch) {
                        LoadPoints(batch, 0, data_.numPoints);
                        cachedBatch = batch;
                    }
                    const uint32_t count = Find(data_.numPoints);
                    if (stage) {
                        StageResult(r, count);
                    } else {
                        WriteCached(row, count);
                    }
                } else {
                    ProcessTiled(row, batch);
                }
            }
            if (stage) {
                Sync<HardEvent::V_MTE3>();
                Sync<HardEvent::S_MTE3>();
                DataCopyPad(output_[firstRow * data_.nsample], outputBuf_.Get<int32_t>(),
                            {static_cast<uint16_t>(rows), static_cast<uint32_t>(data_.nsample * 4), 0, 0, 0});
                Sync<HardEvent::MTE3_V>();
                Sync<HardEvent::MTE3_S>();
            }
            Sync<HardEvent::S_MTE2>();
        }
        PipeBarrier<PIPE_ALL>();
        SetMaskNorm();
        ResetMask();
    }

private:
    __aicore__ inline void StageResult(uint32_t row, uint32_t count) {
        const uint32_t stride = static_cast<uint32_t>((data_.nsample + 7) / 8 * 8);
        auto out = outputBuf_.Get<int32_t>()[row * stride];
        auto compact = compactBuf_.Get<int32_t>();
        if (count >= data_.nsample && data_.nsample % 8 == 0) {
            DataCopy(out, compact, data_.nsample);
            return;
        }
        const uint32_t hits = count < data_.nsample ? count : data_.nsample;
        const int32_t first = hits == 0 ? 0 : compact.GetValue(0);
        Duplicate(out, first, stride);
        const uint32_t aligned = hits / 8 * 8;
        if (aligned != 0) {
            PipeBarrier<PIPE_V>();
            DataCopy(out, compact, aligned);
        }
        if (hits != aligned) {
            Sync<HardEvent::V_S>();
            for (uint32_t i = aligned; i < hits; ++i) {
                out.SetValue(i, compact.GetValue(i));
            }
        }
    }

    __aicore__ inline void LoadPoints(uint64_t batch, uint64_t start, uint32_t count) {
        auto packed = floatBuf_.Get<float>();
        const uint32_t aligned = (count + 63) / 64 * 64;
        if (count != aligned) {
            Duplicate(packed, 0.0f, aligned * 3);
            Sync<HardEvent::V_MTE2>();
        }
        const uint64_t offset = (batch * data_.numPoints + start) * 3;
        if constexpr (IsSameType<T, half>::value) {
            auto input = inputBuf_.Get<half>();
            DataCopyPad(input, xyz_[offset], {1, count * 3 * uint32_t(sizeof(T)), 0, 0, 0},
                        DataCopyPadExtParams<T>{true, 0, 0, T(0)});
            Sync<HardEvent::MTE2_V>();
            Cast(packed, input, RoundMode::CAST_NONE, count * 3);
            PipeBarrier<PIPE_V>();
        } else {
            DataCopyPad(packed, xyz_[offset], {1, count * 3 * uint32_t(sizeof(T)), 0, 0, 0},
                        DataCopyPadExtParams<T>{true, 0, 0, T(0)});
            Sync<HardEvent::MTE2_V>();
        }
        auto coords = coordBuf_.Get<float>();
        const auto offsets = offsetBuf_.Get<uint32_t>();
        Gather(coords, packed, offsets, 0, aligned);
        Gather(coords[capacity_], packed, offsets, 4, aligned);
        Gather(coords[capacity_ * 2], packed, offsets, 8, aligned);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline uint32_t Find(uint32_t count) {
        const uint32_t aligned = (count + 63) / 64 * 64;
        auto coords = coordBuf_.Get<float>();
        auto dx = scratchBuf_.Get<float>();
        auto dy = dx[capacity_];
        auto dz = dx[capacity_ * 2];
        Adds(dx, coords, -qx_, aligned);
        Adds(dy, coords[capacity_], -qy_, aligned);
        Adds(dz, coords[capacity_ * 2], -qz_, aligned);
        PipeBarrier<PIPE_V>();
        Mul(dx, dx, dx, aligned);
        Mul(dy, dy, dy, aligned);
        Mul(dz, dz, dz, aligned);
        PipeBarrier<PIPE_V>();
        Add(dx, dx, dy, aligned);
        PipeBarrier<PIPE_V>();
        Add(dx, dx, dz, aligned);
        PipeBarrier<PIPE_V>();
        auto mask = maskBuf_.Get<uint8_t>();
        CompareScalar(mask, dx, data_.radiusSquared, CMPMODE::LT, aligned);
        PipeBarrier<PIPE_V>();
        uint64_t selected = 0;
        GatherMask(compactBuf_.Get<int32_t>(), indexBuf_.Get<int32_t>(),
                   mask.ReinterpretCast<uint32_t>(), true, count, {1, 1, 8, 0}, selected);
        Sync<HardEvent::V_S>();
        return static_cast<uint32_t>(selected);
    }

    __aicore__ inline void CopyOutput(uint64_t row, uint64_t start, uint32_t count,
                                     LocalTensor<int32_t> values) {
        DataCopyPad(output_[row * data_.nsample + start], values,
                    {1, count * uint32_t(sizeof(int32_t)), 0, 0, 0});
        Sync<HardEvent::MTE3_V>();
        Sync<HardEvent::MTE3_S>();
    }

    __aicore__ inline void FillOutput(uint64_t row, uint64_t start, int32_t first) {
        auto out = outputBuf_.Get<int32_t>();
        const uint64_t remaining = data_.nsample - start;
        Duplicate(out, first, remaining < kMaxPoints ? (remaining + 7) / 8 * 8 : kMaxPoints);
        Sync<HardEvent::V_MTE3>();
        while (start < data_.nsample) {
            const uint32_t count = static_cast<uint32_t>(data_.nsample - start < kMaxPoints ?
                                   data_.nsample - start : kMaxPoints);
            CopyOutput(row, start, count, out);
            start += count;
        }
    }

    __aicore__ inline void WriteCached(uint64_t row, uint32_t count) {
        auto compact = compactBuf_.Get<int32_t>();
        if (count >= data_.nsample) {
            Sync<HardEvent::V_MTE3>();
            CopyOutput(row, 0, data_.nsample, compact);
            return;
        }
        const int32_t first = count == 0 ? 0 : compact.GetValue(0);
        if (count != 0) {
            Sync<HardEvent::V_MTE3>();
            CopyOutput(row, 0, count, compact);
        }
        FillOutput(row, count, first);
    }

    __aicore__ inline void ProcessTiled(uint64_t row, uint64_t batch) {
        uint64_t found = 0;
        uint32_t buffered = 0;
        int32_t first = 0;
        auto out = outputBuf_.Get<int32_t>();
        for (uint64_t start = 0; start < data_.numPoints && found < data_.nsample;
             start += capacity_) {
            const uint32_t count = data_.numPoints - start < capacity_ ?
                                   data_.numPoints - start : capacity_;
            LoadPoints(batch, start, count);
            const uint32_t selected = Find(count);
            auto compact = compactBuf_.Get<int32_t>();
            for (uint32_t i = 0; i < selected && found < data_.nsample; ++i) {
                const int32_t index = static_cast<int32_t>(start + static_cast<uint32_t>(compact.GetValue(i)));
                if (found == 0) {
                    first = index;
                }
                out.SetValue(buffered++, index);
                ++found;
                if (buffered == kMaxPoints) {
                    Sync<HardEvent::S_MTE3>();
                    CopyOutput(row, found - buffered, buffered, out);
                    buffered = 0;
                }
            }
            Sync<HardEvent::V_MTE2>();
        }
        if (buffered != 0) {
            Sync<HardEvent::S_MTE3>();
            CopyOutput(row, found - buffered, buffered, out);
        }
        if (found < data_.nsample) {
            FillOutput(row, found, first);
        }
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> inputBuf_, floatBuf_, coordBuf_, scratchBuf_;
    TBuf<TPosition::VECCALC> indexBuf_, offsetBuf_, maskBuf_, compactBuf_, outputBuf_, queryBuf_;
    GlobalTensor<T> xyz_, query_;
    GlobalTensor<int32_t> output_;
    BallQueryTilingData data_;
    uint32_t capacity_;
    float qx_, qy_, qz_;
};

// ============================================================================
// Pure C-API SmallBallQueryV6 (Cases 1, 7, 8, and Case 2 fallback)
// - Single-call VGATHER AoS->SoA for BOTH f32 AND f16 (zero InitPattern!)
// - VBRCB + 3/6x VSUB
// - Zero dcci; 2x32B MOV_OUT_TO_UB for 48B (C1 f16, C7 f32), back-shift for >=64B
// ============================================================================
template <class T, uint32_t N, uint32_t M, uint32_t K, uint32_t Q>
__aicore__ inline void SmallBallQueryV6(GM_ADDR xyz, GM_ADDR query, GM_ADDR output, const float r2c) {
    constexpr bool isHalf = IsSameType<T, half>::value;
    constexpr uint32_t CAP = (N + 63) / 64 * 64;     // 64 or 128
    constexpr uint32_t SEGS = CAP / 64;              // 1 or 2
    constexpr uint32_t K8 = (K + 7) / 8 * 8;         // 8 or 16
    constexpr uint32_t ROWB = CAP / 8;               // 8 or 16
    constexpr uint32_t QBYTES = Q * 3 * sizeof(T);
    constexpr uint32_t TOTAL_QBYTES = M * 3 * sizeof(T);
    constexpr uint32_t QCOPYB = ROUND32(QBYTES);
    constexpr bool USE_BACKSHIFT = (TOTAL_QBYTES >= QCOPYB);
    constexpr bool USE_TWO32 = false;
    constexpr uint32_t QFE = isHalf ? (QCOPYB / 2) : (QCOPYB / 4);
    constexpr uint32_t QBRCB_REP = (QFE + 7) / 8;
    constexpr uint64_t ALL1 = ~uint64_t(0);
    constexpr uint64_t K8M = (uint64_t(1) << K8) - 1;
    constexpr uint64_t N_MASK = (N < 64) ? ((uint64_t(1) << N) - 1) : ALL1;
    static_assert(N == 16 || N == 32 || N == 64 || N == 128, "small N");
    static_assert(K == 4 || K == 8 || K == 16, "small K");
    static_assert(M % Q == 0 && Q * 4 <= 255, "small Q");

    constexpr uint32_t oRaw = 0;
    constexpr uint32_t oRawB = isHalf ? ROUND32(N * 3 * 2) : ROUND32(N * 3 * 4);
    constexpr uint32_t oRawSoa = ROUND256(oRaw + oRawB);
    constexpr uint32_t oRawSoaB = isHalf ? ROUND32(3 * CAP * 2) : 0;
    constexpr uint32_t oCoords = ROUND256(oRawSoa + oRawSoaB);
    constexpr uint32_t oCoordsB = 3 * CAP * 4;
    constexpr uint32_t oOff3 = ROUND256(oCoords + oCoordsB);
    constexpr uint32_t oOff3B = isHalf ? 192 : (3 * CAP * 4);
    constexpr uint32_t oDx = ROUND256(oOff3 + oOff3B);
    constexpr uint32_t oPlaneB = Q * CAP * 4;
    constexpr uint32_t oDy = oDx + oPlaneB + 256;
    constexpr uint32_t oDz = oDy + oPlaneB + 256;
    constexpr uint32_t oD2 = ((oDz + oPlaneB + 511u) / 512u) * 512u;
    constexpr uint32_t oD2B = Q * 256 * 4;
    constexpr uint32_t oMasks = ROUND256(oD2 + oD2B);
    constexpr uint32_t oMasksB = Q * 32;
    constexpr uint32_t oCompact = oMasks + oMasksB;
    constexpr uint32_t oCompactB = Q * CAP * 4;
    constexpr uint32_t oIdx = oCompact + oCompactB;
    constexpr uint32_t oIdxB = CAP * 4;
    constexpr uint32_t oRowOff = oIdx + oIdxB;
    constexpr uint32_t oRowOffB = ROUND8(Q) * 4;
    constexpr uint32_t oFirstIdx = oRowOff + oRowOffB;
    constexpr uint32_t oFirstIdxB = 32;
    constexpr uint32_t oFirstB = oFirstIdx + oFirstIdxB;
    constexpr uint32_t oFirstBB = Q * 256;
    constexpr uint32_t oPackOff = oFirstB + oFirstBB;
    constexpr uint32_t oPackOffB = (K == 4 && Q == 4) ? 64 : 0;
    constexpr uint32_t oResult = oPackOff + oPackOffB;
    constexpr uint32_t oResultB = Q * K8 * 4;
    constexpr uint32_t oQraw = ROUND32(oResult + oResultB);
    constexpr uint32_t oQrawB = QCOPYB;
    constexpr uint32_t oQf = oQraw + oQrawB;
    constexpr uint32_t oQfB = isHalf ? ROUND32(QFE * 4) : 0;
    constexpr uint32_t oQb = oQf + oQfB;
    constexpr uint32_t oQbB = QBRCB_REP * 64 * 4;
    static_assert(oQb + oQbB <= kSmallUbMinBytes, "small UB budget");

    __ubuf__ T* rawT = BQ_UB(T, oRaw);
    __ubuf__ float* packed = BQ_UB(float, oRaw);
    __ubuf__ half* rawH = BQ_UB(half, oRaw);
    __ubuf__ half* rawSoa = BQ_UB(half, oRawSoa);
    __ubuf__ float* coords = BQ_UB(float, oCoords);
    __ubuf__ int32_t* off3 = BQ_UB(int32_t, oOff3);
    __ubuf__ float* dx = BQ_UB(float, oDx);
    __ubuf__ float* dy = BQ_UB(float, oDy);
    __ubuf__ float* dz = BQ_UB(float, oDz);
    __ubuf__ float* d2 = BQ_UB(float, oD2);
    __ubuf__ uint8_t* masks = BQ_UB(uint8_t, oMasks);
    __ubuf__ int32_t* compact = BQ_UB(int32_t, oCompact);
    __ubuf__ int32_t* idxI = BQ_UB(int32_t, oIdx);
    __ubuf__ uint32_t* idxU = BQ_UB(uint32_t, oIdx);
    __ubuf__ int32_t* rowOffI = BQ_UB(int32_t, oRowOff);
    __ubuf__ int32_t* firstIdx = BQ_UB(int32_t, oFirstIdx);
    __ubuf__ int32_t* firstB = BQ_UB(int32_t, oFirstB);
    __ubuf__ uint32_t* packOff = BQ_UB(uint32_t, oPackOff);
    __ubuf__ int32_t* result = BQ_UB(int32_t, oResult);
    __ubuf__ T* qraw = BQ_UB(T, oQraw);
    __ubuf__ float* qfBuf = BQ_UB(float, oQf);
    __ubuf__ float* qb = BQ_UB(float, oQb);

    const uint32_t b = (M > Q) ? uint32_t(GetBlockIdx()) : 0;
    const uint64_t firstRow = uint64_t(b) * Q;
    __gm__ int32_t* outGm = (__gm__ int32_t*)output + firstRow * K;

    // 1. Split xyz (EV0) and query (EV1) DMA so AoS->SoA overlaps query MTE2!
    asc_copy_gm2ub(rawT, (__gm__ T*)xyz, uint32_t(N * 3 * sizeof(T)));
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    uint32_t qDeltaElems = 0;
    if constexpr (N == 128 && isHalf && Q == 8) {
        const uint32_t srcOff = (48u * b) & ~31u;
        qDeltaElems = (b & 1u) * 8u;
        asc_copy_gm2ub(qraw, (__gm__ uint8_t*)query + srcOff, 64u);
    } else if constexpr (USE_BACKSHIFT) {
        const uint64_t byteOff = firstRow * 3 * uint64_t(sizeof(T));
        const uint64_t srcOff = (byteOff + QCOPYB <= TOTAL_QBYTES) ? byteOff : (uint64_t(TOTAL_QBYTES) - QCOPYB);
        qDeltaElems = uint32_t((byteOff - srcOff) / sizeof(T));
        asc_copy_gm2ub(qraw, (__gm__ uint8_t*)query + srcOff, QCOPYB);
    } else {
        asc_copy_gm2ub_align(qraw, (__gm__ T*)query + firstRow * 3, QBYTES);
    }
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);

    // 2. Ultra-fast packed uint64 setup -> build idx + off3/pat + rowOff + zero compact under MTE2!
    SeedIdx32(idxI);
    if constexpr (K == 4 && Q == 4) {
        __ubuf__ uint64_t* po64 = (__ubuf__ uint64_t*)packOff;
        po64[0] = 0x0000000400000000ULL; po64[1] = 0x0000000c00000008ULL;
        po64[2] = 0x0000002400000020ULL; po64[3] = 0x0000002c00000028ULL;
        po64[4] = 0x0000004400000040ULL; po64[5] = 0x0000004c00000048ULL;
        po64[6] = 0x0000006400000060ULL; po64[7] = 0x0000006c00000068ULL;
    }
    if constexpr (isHalf) {
        if constexpr (N == 128) InitPattern16((__ubuf__ uint32_t*)off3);
        else InitPattern32((__ubuf__ uint32_t*)off3);
    }
    BqSyncSV();

    #pragma unroll
    for (uint32_t span = 8; span < N; span *= 2) {
        asc_add_scalar(idxI + span, idxI, int32_t(span), span);
        BqVBar();
    }
    if constexpr (!isHalf) {
        if constexpr (N < CAP) {
            asc_duplicate(idxI + N, int32_t(0), CAP - N);
            BqVBar();
        }
        asc_mul_scalar(off3, idxI, int32_t(12), CAP);
        BqVBar();
        asc_add_scalar(off3 + CAP,     off3, int32_t(4), CAP);
        asc_add_scalar(off3 + 2 * CAP, off3, int32_t(8), CAP);
        BqVBar();
    }
    asc_set_mask_norm();
    asc_set_vector_mask(0, K8M);
    asc_duplicate(compact, int32_t(0), uint8_t(Q), 1, uint16_t(ROWB));

    // 3. De-interleave xyz (EV0) overlapped with query DMA, then VBRCB query (EV1)!
    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    __ubuf__ float* qfBase = isHalf ? qfBuf : (__ubuf__ float*)qraw;
    asc_set_mask_norm();
    if constexpr (isHalf) {
        __ubuf__ uint32_t* pat = (__ubuf__ uint32_t*)off3;
        asc_set_mask_count();
        if constexpr (N == 128) {
            asc_set_vector_mask(0, 384);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 0 * CAP), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 0), 1, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 1 * CAP), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 16), 1, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 2 * CAP), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 32), 1, 1, 0, 24, 0);
        } else {
            asc_set_vector_mask(0, N * 3);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 0 * CAP), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 0), 1, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 1 * CAP), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 8), 1, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 2 * CAP), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 16), 1, 1, 0, 24, 0);
        }
        BqVBar();
        if constexpr (N == CAP) {
            asc_half2float(coords, rawSoa, 3 * CAP);
        } else {
            asc_half2float(coords + 0 * CAP, rawSoa + 0 * CAP, N);
            asc_half2float(coords + 1 * CAP, rawSoa + 1 * CAP, N);
            asc_half2float(coords + 2 * CAP, rawSoa + 2 * CAP, N);
        }
        asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
        asc_half2float(qfBuf, qraw, QFE);
        BqVBar();
        asc_set_mask_norm();
        asc_set_vector_mask(0, ALL1);
        asc_brcb((__ubuf__ uint32_t*)qb, (__ubuf__ uint32_t*)qfBase, 1, 8, uint8_t(QBRCB_REP));
    } else {
        asc_set_vector_mask(0, ALL1);
        asc_gather(coords, packed, (__ubuf__ uint32_t*)off3, uint16_t(8), uint8_t(3 * SEGS));
        asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
        asc_brcb((__ubuf__ uint32_t*)qb, (__ubuf__ uint32_t*)qfBase, 1, 8, uint8_t(QBRCB_REP));
    }
    BqVBar();

    // 4. Vectorized VSUB across all Q rows in 3 (or 6) instructions!
    __ubuf__ float* qbS = qb + qDeltaElems * 8u;
    if constexpr (N < 64) asc_set_vector_mask(0, N_MASK);
    #pragma unroll
    for (uint32_t s = 0; s < SEGS; ++s) {
        asc_sub(dx + s * 64, coords + 0 * CAP + s * 64, qbS + 0,  uint8_t(Q), 1, 1, 0, uint8_t(ROWB), 0, 3);
        asc_sub(dy + s * 64, coords + 1 * CAP + s * 64, qbS + 8,  uint8_t(Q), 1, 1, 0, uint8_t(ROWB), 0, 3);
        asc_sub(dz + s * 64, coords + 2 * CAP + s * 64, qbS + 16, uint8_t(Q), 1, 1, 0, uint8_t(ROWB), 0, 3);
    }
    BqVBar();
    asc_mul(dx, dx, dx, uint8_t(Q * SEGS), 1, 1, 1, 8, 8, 8);
    asc_mul(dy, dy, dy, uint8_t(Q * SEGS), 1, 1, 1, 8, 8, 8);
    asc_mul(dz, dz, dz, uint8_t(Q * SEGS), 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_add(dy, dx, dy, uint8_t(Q * SEGS), 1, 1, 1, 8, 8, 8);
    BqVBar();
    if constexpr (SEGS == 1) {
        asc_add(d2, dy, dz, uint8_t(Q), 1, 1, 1, 32, 8, 8);
        if constexpr (N < 64) asc_set_vector_mask(0, ALL1);
        BqVBar();
        asc_lt_scalar(masks, d2, r2c, uint8_t(Q * 4), 1, 1, 8, 8);
    } else {
        asc_add(d2, dy, dz, uint8_t(Q * SEGS), 1, 1, 1, 8, 8, 8);
        BqVBar();
        #pragma unroll
        for (uint32_t r = 0; r < Q; ++r) {
            asc_lt_scalar(masks + r * 32u, d2 + r * 128u, r2c, 2, 1, 1, 8, 8);
        }
    }
    BqVBar();

    // 6. Stable compaction, ascending index order (count = N).
    __ubuf__ uint32_t* compactU = (__ubuf__ uint32_t*)compact;
    __ubuf__ uint32_t* maskU = (__ubuf__ uint32_t*)masks;
    asc_set_mask_count();
    asc_set_vector_mask(0, N);
    #pragma unroll
    for (uint32_t r = 0; r < Q; ++r) {
        asc_reduce(compactU + r * CAP, idxU, maskU + 8 * r, 1, 1, 0, 8, 8);
    }
    BqVBar();

    // 7. Branchless first-hit padding (direct per-row BRCB, eliminates VGATHER + 1 barrier!).
    asc_set_mask_norm();
    asc_set_vector_mask(0, ALL1);
    #pragma unroll
    for (uint32_t r = 0; r < Q; ++r) {
        asc_brcb((__ubuf__ uint32_t*)(firstB + r * 64u), (__ubuf__ uint32_t*)(compact + r * CAP), 1, 8, 1);
    }
    BqVBar();
    asc_set_vector_mask(0, K8M);
    asc_max(result, compact, firstB, uint8_t(Q), 1, 1, 0, uint8_t(K8 / 8), uint8_t(ROWB), 8);

    // 8. Write back Q rows.
    if constexpr (K >= 8) {
        BqSyncVMte3();
        asc_copy_ub2gm(outGm, result, uint32_t(Q * K * 4));
    } else if constexpr (K == 4 && Q == 4) {
        BqVBar();
        asc_gather(compact, result, packOff, 16);
        BqSyncVMte3();
        asc_copy_ub2gm(outGm, compact, 64);
    } else {
        BqSyncVMte3();
        asc_copy_ub2gm_align(outGm, result, uint16_t(Q), K * 4, 0, 0, 0, 0);
    }
    asc_set_mask_norm();
    asc_set_vector_mask(ALL1, ALL1);
}

// ============================================================================
// Case 7 Dedicated UltraSmallCase7 (N=32, M=4, K=4):
// - Contiguous 4x32 = 128 floats (ONLY 2 vector repeats for VMUL/VADD/VCMPVS!)
// - VCMPVS writes 16B = uint32_t m[4] -> scalar __builtin_ctz extracts first 4 hits!
// - Eliminates 7 PIPE_V stages & 7 barriers (VREDUCEV2x4 + VGATHER + VBRCB + VMAX + packOff)!
// ============================================================================

template <class T, bool USE_TWO32_Q = false>
__aicore__ inline void UltraSmallCase7(GM_ADDR xyz, GM_ADDR query, GM_ADDR output, const float r2c) {
    constexpr bool isHalf = IsSameType<T, half>::value;
    constexpr uint32_t N = 32, Q = 4;
    constexpr uint32_t QBYTES = Q * 3 * sizeof(T);
    constexpr uint64_t ALL1 = ~uint64_t(0);
    constexpr uint64_t M32 = (uint64_t(1) << 32) - 1;

    constexpr uint32_t oRaw = 0;
    constexpr uint32_t oRawB = isHalf ? ROUND32(N * 3 * 2) : ROUND32(N * 3 * 4);
    constexpr uint32_t oRawSoa = ROUND256(oRaw + oRawB);
    constexpr uint32_t oRawSoaB = isHalf ? 256 : 0;
    constexpr uint32_t oCoords = ROUND256(oRawSoa + oRawSoaB);
    constexpr uint32_t oCoordsB = 3 * 32 * 4;
    constexpr uint32_t oOff3 = ROUND256(oCoords + oCoordsB);
    constexpr uint32_t oOff3B = isHalf ? 192 : (3 * 64 * 4);
    constexpr uint32_t oQraw = ROUND256(oOff3 + oOff3B);
    constexpr uint32_t oQrawB = 64;
    constexpr uint32_t oQf = oQraw + oQrawB;
    constexpr uint32_t oQfB = isHalf ? 64 : 0;
    constexpr uint32_t oQb = ROUND256(oQf + oQfB);
    constexpr uint32_t oQbB = 2 * 64 * 4;
    constexpr uint32_t oDx = ROUND256(oQb + oQbB);
    constexpr uint32_t oDy = oDx + 512 + 256;
    constexpr uint32_t oDz = oDy + 512 + 256;
    constexpr uint32_t oD2 = oDz + 512 + 256;
    constexpr uint32_t oMasks = oD2 + 512;
    constexpr uint32_t oOut = oMasks + 32;
    static_assert(oOut + 64 <= kSmallUbMinBytes, "UltraSmallCase7 UB");

    __ubuf__ T* rawT = BQ_UB(T, oRaw);
    __ubuf__ float* packed = BQ_UB(float, oRaw);
    __ubuf__ half* rawH = BQ_UB(half, oRaw);
    __ubuf__ half* rawSoa = BQ_UB(half, oRawSoa);
    __ubuf__ float* coords = BQ_UB(float, oCoords);
    __ubuf__ int32_t* off3 = BQ_UB(int32_t, oOff3);
    __ubuf__ T* qraw = BQ_UB(T, oQraw);
    __ubuf__ float* qf = BQ_UB(float, oQf);
    __ubuf__ float* qb = BQ_UB(float, oQb);
    __ubuf__ float* dx = BQ_UB(float, oDx);
    __ubuf__ float* dy = BQ_UB(float, oDy);
    __ubuf__ float* dz = BQ_UB(float, oDz);
    __ubuf__ float* d2 = BQ_UB(float, oD2);
    __ubuf__ uint8_t* masks = BQ_UB(uint8_t, oMasks);
    __ubuf__ int32_t* out = BQ_UB(int32_t, oOut);

    // 1. Issue xyz (EV0) then query (EV1) DMA (preserves warm 0.95us overlap!)
    asc_copy_gm2ub(rawT, (__gm__ T*)xyz, uint32_t(N * 3 * sizeof(T)));
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    if constexpr (!isHalf) {
        asc_copy_gm2ub(qraw, (__gm__ uint8_t*)query, 32);
        asc_copy_gm2ub((__ubuf__ uint8_t*)qraw + 32, (__gm__ uint8_t*)query + 16, 32);
    } else {
        asc_copy_gm2ub_align(qraw, (__gm__ T*)query, QBYTES);
    }
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);

    // 2. Pre-zero out (64B) + speculative MTE3(zeros) overlapped 100% under MTE2 + direct-seed off3!
    __ubuf__ uint64_t* out64 = (__ubuf__ uint64_t*)out;
    #pragma unroll
    for (uint32_t i = 0; i < 2u * Q; ++i) out64[i] = 0ULL;
    asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
    asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
    asc_copy_ub2gm((__gm__ int32_t*)output, out, 64);
    asc_sync_notify(pipe_t::PIPE_MTE3, pipe_t::PIPE_S, event_t::EVENT_ID5);

    if constexpr (isHalf) {
        ZeroU32<16>(qf);
        InitPattern32((__ubuf__ uint32_t*)off3);
        BqSyncSV();
    } else {
        SeedOff3_F32(off3);
        BqSyncSV();
        asc_add_scalar(off3 + 8,   off3, int32_t(96),  8);  BqVBar();
        asc_add_scalar(off3 + 16,  off3, int32_t(192), 16); BqVBar();
        asc_add_scalar(off3 + 64,  off3, int32_t(4),   32);
        asc_add_scalar(off3 + 128, off3, int32_t(8),   32);
        BqVBar();
    }

    // 3. De-interleave xyz (EV0) overlapped with query DMA, then VBRCB query (EV1)!
    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    if constexpr (isHalf) {
        __ubuf__ uint32_t* pat = (__ubuf__ uint32_t*)off3;
        asc_set_mask_count();
        asc_set_vector_mask(0, N * 3);
        asc_reduce((__ubuf__ uint16_t*)(rawSoa + 0 * 32), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 0), 1, 1, 0, 24, 0);
        asc_reduce((__ubuf__ uint16_t*)(rawSoa + 1 * 32), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 8), 1, 1, 0, 24, 0);
        asc_reduce((__ubuf__ uint16_t*)(rawSoa + 2 * 32), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 16), 1, 1, 0, 24, 0);
        BqVBar();
        asc_half2float(coords, rawSoa, 96);
        asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
        asc_half2float(qf, qraw, 12);
        BqVBar();
        asc_set_mask_norm();
        asc_set_vector_mask(0, ALL1);
        asc_brcb((__ubuf__ uint32_t*)qb, (__ubuf__ uint32_t*)qf, 1, 8, 2);
    } else {
        asc_set_mask_norm();
        asc_set_vector_mask(0, M32);
        asc_gather(coords, packed, (__ubuf__ uint32_t*)off3, uint16_t(4), uint8_t(3));
        asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
        asc_set_vector_mask(0, ALL1);
        asc_brcb((__ubuf__ uint32_t*)qb, (__ubuf__ uint32_t*)qraw, 1, 8, 2);
    }
    BqVBar();

    // 4. Pack 4 queries x 32 points into 2 contiguous vector repeats!
    asc_set_vector_mask(0, M32);
    if constexpr (!isHalf) {
        asc_sub(dx + 0 * 32, coords + 0 * 32, qb + 0,   uint8_t(2), 1, 1, 0, uint8_t(4), 0, 3);
        asc_sub(dy + 0 * 32, coords + 1 * 32, qb + 8,   uint8_t(2), 1, 1, 0, uint8_t(4), 0, 3);
        asc_sub(dz + 0 * 32, coords + 2 * 32, qb + 16,  uint8_t(2), 1, 1, 0, uint8_t(4), 0, 3);
        asc_sub(dx + 2 * 32, coords + 0 * 32, qb + 48,  uint8_t(1), 1, 1, 0, uint8_t(4), 0, 0);
        asc_sub(dy + 2 * 32, coords + 1 * 32, qb + 56,  uint8_t(1), 1, 1, 0, uint8_t(4), 0, 0);
        asc_sub(dz + 2 * 32, coords + 2 * 32, qb + 96,  uint8_t(1), 1, 1, 0, uint8_t(4), 0, 0);
        asc_sub(dx + 3 * 32, coords + 0 * 32, qb + 104, uint8_t(1), 1, 1, 0, uint8_t(4), 0, 0);
        asc_sub(dy + 3 * 32, coords + 1 * 32, qb + 112, uint8_t(1), 1, 1, 0, uint8_t(4), 0, 0);
        asc_sub(dz + 3 * 32, coords + 2 * 32, qb + 120, uint8_t(1), 1, 1, 0, uint8_t(4), 0, 0);
    } else {
        asc_sub(dx, coords + 0 * 32, qb + 0,  uint8_t(4), 1, 1, 0, uint8_t(4), 0, 3);
        asc_sub(dy, coords + 1 * 32, qb + 8,  uint8_t(4), 1, 1, 0, uint8_t(4), 0, 3);
        asc_sub(dz, coords + 2 * 32, qb + 16, uint8_t(4), 1, 1, 0, uint8_t(4), 0, 3);
    }
    asc_set_vector_mask(0, ALL1);
    BqVBar();
    asc_mul(dx, dx, dx, uint8_t(2), 1, 1, 1, 8, 8, 8);
    asc_mul(dy, dy, dy, uint8_t(2), 1, 1, 1, 8, 8, 8);
    asc_mul(dz, dz, dz, uint8_t(2), 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_add(dy, dx, dy, uint8_t(2), 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_add(d2, dy, dz, uint8_t(2), 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_lt_scalar(masks, d2, r2c, uint8_t(2), 1, 1, 8, 8);
    BqSyncVS();
    asc_sync_wait(pipe_t::PIPE_MTE3, pipe_t::PIPE_S, event_t::EVENT_ID5);

    // 5. Fast zero-hit skip (speculative zeros already in GM!) + compact non-zero CTZ update!
    __ubuf__ uint64_t* m64 = (__ubuf__ uint64_t*)masks;
    if ((m64[0] | m64[1]) != 0ULL) {
        __ubuf__ uint32_t* m32 = (__ubuf__ uint32_t*)masks;
        #pragma unroll 1
        for (uint32_t r = 0; r < 4; ++r) {
            uint32_t m = m32[r];
            if (m != 0u) {
                const uint32_t i0 = uint32_t(__builtin_ctz(m)); m &= (m - 1u);
                const uint32_t i1 = (m != 0u) ? uint32_t(__builtin_ctz(m)) : i0; if (m != 0u) m &= (m - 1u);
                const uint32_t i2 = (m != 0u) ? uint32_t(__builtin_ctz(m)) : i0; if (m != 0u) m &= (m - 1u);
                const uint32_t i3 = (m != 0u) ? uint32_t(__builtin_ctz(m)) : i0;
                out64[r * 2 + 0] = uint64_t(i0) | (uint64_t(i1) << 32);
                out64[r * 2 + 1] = uint64_t(i2) | (uint64_t(i3) << 32);
            }
        }
        asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID1);
        asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID1);
        asc_copy_ub2gm((__gm__ int32_t*)output, out, 64);
    }
    asc_set_mask_norm();
    asc_set_vector_mask(ALL1, ALL1);
}


// ============================================================================
// Case 2: Ultra-compact conservative DenseInside16C (2x32B overlapping MOV_OUT_TO_UB!)
// ============================================================================
template <class T, uint32_t Q>
__attribute__((noinline)) __aicore__ void Case2Fallback(GM_ADDR xyz, GM_ADDR query, GM_ADDR output, float r2c) {
    SmallBallQueryV6<T, 16, 4, 16, Q>(xyz, query, output, r2c);
}

template <class T, uint32_t Q>
__aicore__ inline void DenseInside16C(GM_ADDR xyz, GM_ADDR query, GM_ADDR output, float r2c) {
    constexpr bool isHalf = IsSameType<T, half>::value;
    constexpr uint32_t oX = 0;
    constexpr uint32_t oQ = ROUND32(48 * sizeof(T));
    constexpr uint32_t oExt = oQ + 64;
    constexpr uint32_t oOut = oExt + 256;
    __ubuf__ T* xBuf = BQ_UB(T, oX);
    __ubuf__ T* qBuf = BQ_UB(T, oQ);
    __ubuf__ T* ext = BQ_UB(T, oExt);
    __ubuf__ int32_t* out = BQ_UB(int32_t, oOut);

    asc_copy_gm2ub(xBuf, (__gm__ T*)xyz, uint32_t(48 * sizeof(T)));
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    asc_copy_gm2ub_align(qBuf, (__gm__ T*)query, uint32_t(Q * 3 * sizeof(T)));
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);

    if constexpr (isHalf) {
        __ubuf__ uint64_t* o64 = (__ubuf__ uint64_t*)out;
        #pragma unroll
        for (uint32_t r = 0; r < Q; ++r) {
            o64[r * 8 + 0] = 0x0000000100000000ULL;
            o64[r * 8 + 1] = 0x0000000300000002ULL;
            o64[r * 8 + 2] = 0x0000000500000004ULL;
            o64[r * 8 + 3] = 0x0000000700000006ULL;
            o64[r * 8 + 4] = 0x0000000900000008ULL;
            o64[r * 8 + 5] = 0x0000000b0000000aULL;
            o64[r * 8 + 6] = 0x0000000d0000000cULL;
            o64[r * 8 + 7] = 0x0000000f0000000eULL;
        }
        asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
        asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
        asc_copy_ub2gm((__gm__ int32_t*)output, out, Q * 16 * 4);
    } else {
        SeedIdx32(out);
        BqSyncSV();
        asc_add_scalar(out + 8, out, int32_t(8), 8);
        BqVBar();
        #pragma unroll
        for (uint32_t r = 1; r < Q; ++r) {
            asc_add_scalar(out + r * 16, out, int32_t(0), 16);
        }
        BqSyncVMte3();
        asc_copy_ub2gm((__gm__ int32_t*)output, out, Q * 16 * 4);
    }

    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    asc_repeat_reduce_min_only_value(ext + 0, xBuf, 48);
    asc_repeat_reduce_max_only_value(ext + 16, xBuf, 48);
    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
    constexpr uint32_t QRED = Q * 3;
    asc_repeat_reduce_min_only_value(ext + 32, qBuf, QRED);
    asc_repeat_reduce_max_only_value(ext + 48, qBuf, QRED);
    BqSyncVS();

    const float xMin = static_cast<float>(ext[0]);
    const float xMax = static_cast<float>(ext[16]);
    const float qMin = static_cast<float>(ext[32]);
    const float qMax = static_cast<float>(ext[48]);
    const float d1 = xMax - qMin;
    const float d2 = qMax - xMin;
    const float m = d1 > d2 ? d1 : d2;
    const float ms = (m > 0.0f ? m : 0.0f) * 1.0001f + 1e-6f;
    const float ms2 = ms * ms;
    const bool allInside = (ms < 1e15f) && (((ms2 + ms2) + ms2) < r2c);
    asc_set_mask_norm();
    asc_set_vector_mask(~0ull, ~0ull);
    if (allInside) {
        return;
    }
    asc_sync();
    Case2Fallback<T, Q>(xyz, query, output, r2c);
}

// ============================================================================
// Case 6: Compact Exact Fallback + 4-Chunk Pipelined VMIN CEnvelopeGateV8
// ============================================================================
template <class T>
__attribute__((noinline)) __aicore__ void Case6ExactFallback(GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR idx) {
    constexpr uint32_t N = 2048, M = 64, K = 32;
    constexpr float r2 = 0.1f * 0.1f;
    const uint64_t block = uint64_t(GetBlockIdx());
    __gm__ T* xGm = (__gm__ T*)xyz + block * N * 3;
    __gm__ T* qGm = (__gm__ T*)new_xyz + block * M * 3;
    __gm__ int32_t* outGm = (__gm__ int32_t*)idx + block * M * K;

    __ubuf__ T* xBuf = BQ_UB(T, 0);
    __ubuf__ T* qBuf = BQ_UB(T, 24 * 1024);
    __ubuf__ int32_t* outBuf = BQ_UB(int32_t, 32 * 1024);

    asc_copy_gm2ub(xBuf, xGm, uint32_t(N * 3 * sizeof(T)));
    asc_copy_gm2ub(qBuf, qGm, uint32_t(M * 3 * sizeof(T)));
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID0);
    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID0);

    #pragma unroll 1
    for (uint32_t j = 0; j < M; ++j) {
        const float qx = static_cast<float>(qBuf[j * 3 + 0]);
        const float qy = static_cast<float>(qBuf[j * 3 + 1]);
        const float qz = static_cast<float>(qBuf[j * 3 + 2]);
        __ubuf__ int32_t* row = outBuf + j * K;
        uint32_t cnt = 0;
        #pragma unroll 1
        for (uint32_t k = 0; k < N; ++k) {
            const float dx = static_cast<float>(xBuf[k * 3 + 0]) - qx;
            const float dy = static_cast<float>(xBuf[k * 3 + 1]) - qy;
            const float dz = static_cast<float>(xBuf[k * 3 + 2]) - qz;
            const float d2 = ((dx * dx) + (dy * dy)) + (dz * dz);
            if (d2 < r2) {
                row[cnt++] = int32_t(k);
                if (cnt == K) break;
            }
        }
        const int32_t pad = (cnt > 0) ? row[0] : 0;
        #pragma unroll 1
        for (uint32_t t = cnt; t < K; ++t) row[t] = pad;
    }
    asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
    asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
    asc_copy_ub2gm(outGm, outBuf, M * K * 4);
}


template <class T>
__aicore__ inline bool CEnvelopeGateV8(GM_ADDR xyz, GM_ADDR query, GM_ADDR output, float radius2) {
    constexpr bool isHalf = IsSameType<T, half>::value;
    constexpr uint32_t V = 2048 * 3;                 // 6144
    constexpr uint32_t Q = 64;
    constexpr uint32_t QV = Q * 3;                   // 192
    constexpr uint32_t oX = isHalf ? (26 * 1024) : (20 * 1024);
    constexpr uint32_t oQ = 64 * 1024;               // Macro 2
    constexpr uint32_t oBox = oQ + 1024;             // Macro 2
    constexpr uint32_t oTmp = oQ + 4096;             // Macro 2 (3KB tmp)
    constexpr uint32_t oOut = 96 * 1024;             // Macro 3 (8KB zeros)

    __ubuf__ T* xBuf = BQ_UB(T, oX);
    __ubuf__ T* qBuf = BQ_UB(T, oQ);
    __ubuf__ T* box = BQ_UB(T, oBox);
    __ubuf__ T* tmp = BQ_UB(T, oTmp);
    __ubuf__ int32_t* zeros = BQ_UB(int32_t, oOut);

    const uint64_t block = uint64_t(GetBlockIdx());
    __gm__ T* xGm = (__gm__ T*)xyz + block * V;
    __gm__ T* qGm = (__gm__ T*)query + block * QV;

    asc_copy_gm2ub(qBuf, qGm, QV * sizeof(T));
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID2);
    asc_copy_gm2ub(xBuf, xGm, V * sizeof(T));
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);

    asc_duplicate(zeros, int32_t(0), Q * 32);
    BqSyncVMte3();
    asc_copy_ub2gm((__gm__ int32_t*)output + block * Q * 32, zeros, Q * 32 * 4);

    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID2);
    asc_repeat_reduce_max_only_value(box + 32, qBuf, QV);

    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    if constexpr (isHalf) {
        asc_set_mask_norm();
        asc_set_vector_mask(~0ull, ~0ull);
        asc_min(xBuf, xBuf, xBuf + 3072, 24, 1, 1, 1, 8, 8, 8); BqVBar();
        asc_min(xBuf, xBuf, xBuf + 1536, 12, 1, 1, 1, 8, 8, 8); BqVBar();
        asc_min(xBuf, xBuf, xBuf + 768,   6, 1, 1, 1, 8, 8, 8); BqVBar();
        asc_min(xBuf, xBuf, xBuf + 384,   3, 1, 1, 1, 8, 8, 8); BqVBar();
        asc_min(xBuf, xBuf, xBuf + 128,   1, 1, 1, 1, 8, 8, 8); BqVBar();
        asc_min(xBuf, xBuf, xBuf + 256,   1, 1, 1, 1, 8, 8, 8); BqVBar();
        asc_repeat_reduce_min_only_value(box + 0, xBuf, 128);
    } else {
        asc_datablock_reduce_min(tmp, xBuf, V);
        BqVBar();
        asc_datablock_reduce_min(box + 64, tmp, 768);
        BqVBar();
        asc_datablock_reduce_min(box + 192, box + 64, 96);
        BqVBar();
        asc_repeat_reduce_min_only_value(box + 0, box + 192, 12);
    }
    asc_set_mask_norm();
    asc_set_vector_mask(~0ull, ~0ull);
    BqSyncVS();

    const float minX = static_cast<float>(box[0]);
    float maxQ;
    if constexpr (isHalf) {
        const float q0 = static_cast<float>(box[32]);
        const float q1 = static_cast<float>(box[33]);
        maxQ = q0 > q1 ? q0 : q1;
    } else {
        const float q0 = box[32], q1 = box[33], q2 = box[34];
        const float q01 = q0 > q1 ? q0 : q1;
        maxQ = q01 > q2 ? q01 : q2;
    }
    const float gap = minX - maxQ;
    const bool reject = gap > 0.0f && gap * gap >= radius2;
    if (!reject) {
        asc_sync();
    }
    return reject;
}

// ============================================================================
// Suffix helper for LeanRadiusSearchV7 (Case 9)
// ============================================================================
template <class T, uint32_t N, uint32_t K, uint32_t Q, uint32_t TILE, uint32_t SUF_CHUNK>
__attribute__((noinline)) __aicore__ void LeanSuffixAppendDirect(
    GM_ADDR xyz, uint64_t batch, uint32_t need, float radius2,
    __ubuf__ int32_t* out, __ubuf__ T* qraw,
    __ubuf__ uint8_t* prefixMasks, __ubuf__ int16_t* idx16Prefix, __ubuf__ uint32_t* pat) {
    constexpr bool isHalf = IsSameType<T, half>::value;
    constexpr uint32_t S = SUF_CHUNK;
    static_assert((N - TILE) % S == 0 && S % 256 == 0 && S <= 1024, "suffix chunk");
    __ubuf__ T* rawT = BQ_UB(T, 64 * 1024);
    __ubuf__ half* rawSoa = BQ_UB(half, 128 * 1024);
    __ubuf__ float* coords = BQ_UB(float, 96 * 1024);
    __ubuf__ float* tmp0 = BQ_UB(float, 32 * 1024);
    __ubuf__ float* tmp1 = BQ_UB(float, 128 * 1024 + 256);
    __ubuf__ float* tmp2 = BQ_UB(float, 160 * 1024 + 512);
    __ubuf__ float* tmp3 = BQ_UB(float, 64 * 1024 + 12288);
    __ubuf__ int16_t* idx16Suf = BQ_UB(int16_t, 64 * 1024 + 16384);
    __ubuf__ int16_t* stage16 = BQ_UB(int16_t, 64 * 1024 + 20480);
    __ubuf__ uint8_t* sMasks = BQ_UB(uint8_t, 64 * 1024 + 24576);

    asc_copy_gm2ub(rawT, (__gm__ T*)xyz + (batch * N + TILE) * 3, S * 3 * sizeof(T));
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);

    asc_set_mask_norm();
    asc_set_vector_mask(~0ull, ~0ull);
    asc_add_scalar(idx16Suf, idx16Prefix, int16_t(TILE), S);

    uint32_t counts[Q];
    #pragma unroll
    for (uint32_t r = 0; r < Q; ++r) {
        counts[r] = K;
        if (((need >> r) & 1u) == 0) continue;
        __ubuf__ int32_t* row = out + r * K;
        uint32_t c = 0;
        if (row[0] != 0 || (prefixMasks[r * (TILE / 8)] & 1u) != 0) {
            c = 1;
            while (c < K && row[c] != 0) ++c;
        }
        counts[r] = c;
    }

    uint32_t remain = need;
    #pragma unroll 1
    for (uint32_t off = TILE; off < N && remain != 0; off += S) {
        if (off > TILE) {
            asc_sync_notify(pipe_t::PIPE_V, pipe_t::PIPE_MTE2, event_t::EVENT_ID0);
            asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_MTE2, event_t::EVENT_ID0);
            asc_copy_gm2ub(rawT, (__gm__ T*)xyz + (batch * N + off) * 3, S * 3 * sizeof(T));
            asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
            asc_set_mask_norm();
            asc_set_vector_mask(~0ull, ~0ull);
            asc_add_scalar(idx16Suf, idx16Prefix, int16_t(off), S);
        }
        asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
        asc_set_mask_count();
        if constexpr (isHalf) {
            asc_set_vector_mask(0, 384);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 0 * S), (__ubuf__ uint16_t*)rawT, (__ubuf__ uint16_t*)(pat + 0), S / 128, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 1 * S), (__ubuf__ uint16_t*)rawT, (__ubuf__ uint16_t*)(pat + 16), S / 128, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 2 * S), (__ubuf__ uint16_t*)rawT, (__ubuf__ uint16_t*)(pat + 32), S / 128, 1, 0, 24, 0);
            BqVBar();
            asc_half2float(coords, rawSoa, S * 3);
        } else {
            asc_set_vector_mask(0, 192);
            asc_reduce((__ubuf__ uint32_t*)(coords + 0 * S), (__ubuf__ uint32_t*)rawT, pat + 0, S / 64, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint32_t*)(coords + 1 * S), (__ubuf__ uint32_t*)rawT, pat + 8, S / 64, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint32_t*)(coords + 2 * S), (__ubuf__ uint32_t*)rawT, pat + 16, S / 64, 1, 0, 24, 0);
        }
        asc_set_mask_norm(); asc_set_vector_mask(0, ~0ull); BqVBar();

        #pragma unroll 1
        for (uint32_t r = 0; r < Q; ++r) {
            if (((remain >> r) & 1u) == 0) continue;
            asc_set_mask_norm(); asc_set_vector_mask(0, ~0ull);
            asc_add_scalar(tmp0, coords + 0 * S, -static_cast<float>(qraw[r * 3 + 0]), uint8_t(S / 64), 1, 1, 8, 8);
            asc_add_scalar(tmp1, coords + 1 * S, -static_cast<float>(qraw[r * 3 + 1]), uint8_t(S / 64), 1, 1, 8, 8);
            asc_add_scalar(tmp2, coords + 2 * S, -static_cast<float>(qraw[r * 3 + 2]), uint8_t(S / 64), 1, 1, 8, 8);
            BqVBar();
            asc_mul(tmp0, tmp0, tmp0, uint8_t(S / 64), 1, 1, 1, 8, 8, 8);
            asc_mul(tmp1, tmp1, tmp1, uint8_t(S / 64), 1, 1, 1, 8, 8, 8);
            asc_mul(tmp2, tmp2, tmp2, uint8_t(S / 64), 1, 1, 1, 8, 8, 8);
            BqVBar(); asc_add(tmp3, tmp0, tmp1, uint8_t(S / 64), 1, 1, 1, 8, 8, 8);
            BqVBar(); asc_add(tmp0, tmp3, tmp2, uint8_t(S / 64), 1, 1, 1, 8, 8, 8);
            BqVBar(); asc_lt_scalar(sMasks, tmp0, radius2, uint8_t(S / 64), 1, 1, 8, 8);
            BqVBar(); asc_reduce((__ubuf__ uint16_t*)stage16, (__ubuf__ uint16_t*)idx16Suf, (__ubuf__ uint16_t*)sMasks, S);
            BqSyncVS();
            const uint32_t hits = uint32_t(asc_get_rsvd_count());
            uint32_t c = counts[r];
            const uint32_t append = hits < (K - c) ? hits : (K - c);
            __ubuf__ int32_t* row = out + r * K;
            #pragma unroll 1
            for (uint32_t i = 0; i < append; ++i) row[c + i] = int32_t(stage16[i]);
            c += append;
            counts[r] = c;
            if (c >= K) remain &= ~(1u << r);
        }
    }
    if (remain != 0) {
        #pragma unroll 1
        for (uint32_t r = 0; r < Q; ++r) {
            if (((remain >> r) & 1u) == 0) continue;
            __ubuf__ int32_t* row = out + r * K;
            const uint32_t c = counts[r];
            const int32_t pad = (c > 0) ? row[0] : 0;
            #pragma unroll 1
            for (uint32_t i = c; i < K; ++i) row[i] = pad;
        }
    }
}

// ============================================================================
// Case 4 & Case 9: LeanRadiusSearchV7 (VGATHER on BOTH f32 & f16!)
// ============================================================================
// The reference rounds each coordinate subtraction, square and addition separately.
template <class T, uint32_t N>
__attribute__((noinline)) __aicore__ void BqExactRowMask(
    __ubuf__ float* coords, __ubuf__ T* q, __ubuf__ float* scratch,
    __ubuf__ uint8_t* mask, float radius2) {
    constexpr uint8_t repeats = N / 64;
    asc_set_mask_norm();
    asc_set_vector_mask(0, ~0ull);
    for (uint32_t dim = 0; dim < 3; ++dim) {
        asc_add_scalar(scratch + dim * N, coords + dim * N, -static_cast<float>(q[dim]),
                       repeats, 1, 1, 8, 8);
    }
    BqVBar();
    asc_mul(scratch, scratch, scratch, uint8_t(3 * repeats), 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_add(scratch, scratch, scratch + N, repeats, 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_add(scratch, scratch, scratch + 2 * N, repeats, 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_lt_scalar(mask, scratch, radius2, repeats, 1, 1, 8, 8);
    BqVBar();
}

template <class T, uint32_t N>
__attribute__((noinline)) __aicore__ void BqFixCertifiedWords(
    __ubuf__ float* coords, __ubuf__ T* query, __ubuf__ float* scratch,
    __ubuf__ uint32_t* low, __ubuf__ uint32_t* high, __ubuf__ uint64_t* equal,
    uint32_t groups, uint32_t rows, float radius2, bool safe) {
    if (!safe) {
        for (uint32_t row = 0; row < rows; ++row) {
            BqExactRowMask<T, N>(coords, query + 3 * row, scratch,
                                  (__ubuf__ uint8_t*)(low + row * (N / 32)), radius2);
        }
        return;
    }
    // Each nonmatching summary bit represents one 32-point word.
    for (uint32_t g = 0; g < groups; ++g) {
        uint64_t dirty = ~equal[g];
        while (dirty) {
            const uint32_t word = 64 * g + static_cast<uint32_t>(__builtin_ctzll(dirty));
            dirty &= dirty - 1;
            const uint32_t row = word / (N / 32);
            if (row >= rows) break;
            uint32_t output = low[word];
            uint32_t uncertain = output ^ high[word];
            const float qx = static_cast<float>(query[3 * row]);
            const float qy = static_cast<float>(query[3 * row + 1]);
            const float qz = static_cast<float>(query[3 * row + 2]);
            while (uncertain) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(uncertain));
                uncertain &= uncertain - 1;
                const uint32_t j = (word * 32 + bit) % N;
                const float dx = coords[j] - qx, dy = coords[N + j] - qy, dz = coords[2 * N + j] - qz;
                // The stored intermediates enforce the reference's FP32 rounding points.
                volatile float xx = dx * dx, yy = dy * dy, zz = dz * dz;
                volatile float xy = xx + yy;
                if (xy + zz < radius2) output |= 1u << bit;
            }
            low[word] = output;
        }
    }
    BqSyncSV();
}

template <class T, uint32_t N, uint32_t QMAX>
__aicore__ inline void BqExpandedMask(
    __ubuf__ float* coords, __ubuf__ T* query, __ubuf__ float* distance,
    __ubuf__ float* work, __ubuf__ uint8_t* low, __ubuf__ int16_t* compact16, uint32_t rows, float radius2) {
    constexpr uint32_t rowBytes = N / 8;
    constexpr uint32_t maskBytes = ROUND256(QMAX * rowBytes);
    constexpr uint8_t repeats = N / 64;
    // Write X=|x|^2 and U=|q|^2 in real arithmetic, and gamma_k=k*u/(1-k*u), u=2^-24.
    // The path lengths give Efast <= (gamma8+gamma4)*(X+U)+gamma5*radius2.
    // The certified norms imply X+U<8.00001. For real D<=1, Eref<=gamma5.
    // At D>1 the .6f radius has ample separation. 128*u covers both errors and FTZ.
    constexpr float eps = 0x1p-17f;
    __ubuf__ uint8_t* high = low + maskBytes;
    __ubuf__ uint8_t* safe = high + maskBytes;
    __ubuf__ uint64_t* equal = (__ubuf__ uint64_t*)(safe + 256);
    const uint32_t words = rows * (N / 32);
    const uint32_t groups = (words + 63) / 64;
    const uint32_t lastGroup = (groups - 1) * 64;

    // VCMPV_EQ reads whole 64-word groups, including the end of a partial group.
    asc_set_mask_norm(); asc_set_vector_mask(0, ~0ull);
    if (words % 64 != 0) {
        asc_duplicate((__ubuf__ int32_t*)low + lastGroup, int32_t(0), 1, 1, 8);
        asc_duplicate((__ubuf__ int32_t*)high + lastGroup, int32_t(0), 1, 1, 8);
    }
    __ubuf__ int32_t* ones = (__ubuf__ int32_t*)(safe + 512);
    __ubuf__ uint64_t* normOK = (__ubuf__ uint64_t*)(safe + 768);
    asc_duplicate((__ubuf__ int32_t*)safe, int32_t(-1), 1, 1, 8);
    asc_duplicate(ones, int32_t(-1), 1, 1, 8);
    asc_duplicate((__ubuf__ int32_t*)equal, int32_t(-1), 1, 1, 8);
    // Separate products maintain the same norm grouping as the reference bound.
    asc_mul(work, coords, coords, uint8_t(3 * repeats), 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_add(work, work, work + N, repeats, 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_add(work, work, work + 2 * N, repeats, 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_lt_scalar(safe, work, 4.0f, repeats, 1, 1, 8, 8);
    BqVBar();
    asc_eq((__ubuf__ uint8_t*)normOK, (__ubuf__ int32_t*)safe, ones, 1, 1, 1, 1, 8, 8, 8);
    asc_sync_notify(pipe_t::PIPE_V, pipe_t::PIPE_S, event_t::EVENT_ID6);
    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);
    bool safeQueries = true;
    constexpr uint32_t minRows = QMAX == 13 ? 10 : (QMAX == 7 ? 5 : QMAX);
    #pragma unroll
    for (uint32_t row = 0; row < QMAX; ++row) {
        if (row >= minRows && row >= rows) break;
        const float x = static_cast<float>(query[3 * row]);
        const float y = static_cast<float>(query[3 * row + 1]);
        const float z = static_cast<float>(query[3 * row + 2]);
        const float norm = (x * x + y * y) + z * z;
        safeQueries &= (norm < 4.0f);
        asc_add_scalar(distance + row * N, work, norm - radius2, repeats, 1, 1, 8, 8);
    }
    asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_S, event_t::EVENT_ID6);
    if (!safeQueries || normOK[0] != ~0ull) {
        BqVBar();
        asc_duplicate(compact16, int16_t(0), uint8_t(rows), 1, uint16_t(N / 16));
        for (uint32_t r = 0; r < rows; ++r)
            BqExactRowMask<T,N>(coords, query + 3*r, distance, low + r*rowBytes, radius2);
        return;
    }
    BqVBar();
    #pragma unroll
    for (uint32_t dim = 0; dim < 3; ++dim) {
        #pragma unroll
        for (uint32_t row = 0; row < QMAX; ++row) {
            if (row >= minRows && row >= rows) break;
            const float coeff = -2.0f * static_cast<float>(query[3 * row + dim]);
            asc_axpy(distance + row * N, coords + dim * N, coeff, repeats, 1, 1, 8, 8);
        }
        BqVBar();
    }
    const uint8_t tileRepeats = uint8_t(rows * repeats);
    asc_lt_scalar(low, distance, -eps, tileRepeats, 1, 1, 8, 8);
    asc_lt_scalar(high, distance, eps, tileRepeats, 1, 1, 8, 8);
    BqVBar();
    // One exact 32-bit integer equality checks 32 hits. Padding bits compare equal.
    asc_eq((__ubuf__ uint8_t*)equal, (__ubuf__ int32_t*)low, (__ubuf__ int32_t*)high,
           uint8_t(groups), 1, 1, 1, 8, 8, 8);
    asc_sync_notify(pipe_t::PIPE_V, pipe_t::PIPE_S, event_t::EVENT_ID0);
    asc_duplicate(compact16, int16_t(0), uint8_t(rows), 1, uint16_t(N / 16));
    asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_S, event_t::EVENT_ID0);
    uint64_t same = ~0ull;
    #pragma unroll
    for (uint32_t g = 0; g < (QMAX * (N / 32) + 63) / 64; ++g) same &= equal[g];
    if (same != ~0ull)
        BqFixCertifiedWords<T, N>(coords, query, distance, (__ubuf__ uint32_t*)low, (__ubuf__ uint32_t*)high,
                                  equal, groups, rows, radius2, true);
    asc_set_mask_norm(); asc_set_vector_mask(0, ~0ull);
}


// ============================================================================
// r42b_c357: Zero-Bank-Conflict Zero-Guard VAXPY (Cases 3 & 5) + Single-MTE3 Case 7
// ============================================================================
template <class T, uint32_t N, uint32_t QMAX, bool WAIT_VS_EV4 = false>
__aicore__ inline void BqFastExpandedMask(
    __ubuf__ float* coords, __ubuf__ T* query, __ubuf__ float* distance,
    __ubuf__ float* work, __ubuf__ uint8_t* masks, __ubuf__ int16_t* compact16,
    uint32_t rows, float radius2) {
    constexpr uint8_t repeats = N / 64;
    constexpr uint32_t minRows = (QMAX == 13) ? 10 : ((QMAX == 8) ? 8 : ((QMAX == 7) ? 5 : QMAX));

    asc_set_mask_norm();
    asc_set_vector_mask(0, ~0ull);
    if constexpr (N == 512) {
        asc_mul(work, coords, coords, repeats, 1, 1, 1, 8, 8, 8);
        BqVBar();
        asc_fma(work, coords + N, coords + N, repeats, 1, 1, 1, 8, 8, 8);
        BqVBar();
        asc_fma(work, coords + 2 * N, coords + 2 * N, repeats, 1, 1, 1, 8, 8, 8);
        if constexpr (WAIT_VS_EV4) asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_S, event_t::EVENT_ID4);
        else asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);
        float cx[QMAX], cy[QMAX], cz[QMAX], bias[QMAX];
        #pragma unroll
        for (uint32_t row = 0; row < QMAX; ++row) {
            if (row >= minRows && row >= rows) break;
            const float x = static_cast<float>(query[3 * row]);
            const float y = static_cast<float>(query[3 * row + 1]);
            const float z = static_cast<float>(query[3 * row + 2]);
            cx[row] = -2.0f * x; cy[row] = -2.0f * y; cz[row] = -2.0f * z;
            bias[row] = ((x * x + y * y) + z * z) - radius2;
        }
        BqVBar();
        #pragma unroll
        for (uint32_t row = 0; row < QMAX; ++row) {
            if (row >= minRows && row >= rows) break;
            asc_add_scalar(distance + row * N, work, bias[row], repeats, 1, 1, 8, 8);
        }
        BqVBar();
        #pragma unroll
        for (uint32_t row = 0; row < QMAX; ++row) {
            if (row >= minRows && row >= rows) break;
            asc_axpy(distance + row * N, coords + 0 * N, cx[row], repeats, 1, 1, 8, 8);
        }
        BqVBar();
        #pragma unroll
        for (uint32_t row = 0; row < QMAX; ++row) {
            if (row >= minRows && row >= rows) break;
            asc_axpy(distance + row * N, coords + 1 * N, cy[row], repeats, 1, 1, 8, 8);
        }
        BqVBar();
        #pragma unroll
        for (uint32_t row = 0; row < QMAX; ++row) {
            if (row >= minRows && row >= rows) break;
            asc_axpy(distance + row * N, coords + 2 * N, cz[row], repeats, 1, 1, 8, 8);
        }
        BqVBar();
    } else {
        // distance (0 mod 512) vs coords (256 mod 512) -> 0% bank-group conflict!
        asc_mul(distance, coords, coords, repeats, 1, 1, 1, 8, 8, 8);
        BqVBar();
        asc_fma(distance, coords + N, coords + N, repeats, 1, 1, 1, 8, 8, 8);
        BqVBar();
        asc_fma(distance, coords + 2 * N, coords + 2 * N, repeats, 1, 1, 1, 8, 8, 8);
        BqVBar();
        asc_add_scalar(work, distance, -radius2, repeats, 1, 1, 8, 8);

        // Overlap PIPE_S query loads + norm + (-2*q) with PIPE_V |x|^2 - r^2!
        if constexpr (WAIT_VS_EV4) asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_S, event_t::EVENT_ID4);
        else asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);
        float cx[QMAX], cy[QMAX], cz[QMAX], qnorm[QMAX];
        #pragma unroll
        for (uint32_t row = 0; row < QMAX; ++row) {
            if (row >= minRows && row >= rows) break;
            const float x = static_cast<float>(query[3 * row]);
            const float y = static_cast<float>(query[3 * row + 1]);
            const float z = static_cast<float>(query[3 * row + 2]);
            cx[row] = -2.0f * x; cy[row] = -2.0f * y; cz[row] = -2.0f * z;
            qnorm[row] = (x * x + y * y) + z * z;
        }
        BqVBar();
        #pragma unroll
        for (uint32_t row = 0; row < QMAX; ++row) {
            if (row >= minRows && row >= rows) break;
            asc_add_scalar(distance + row * N, work, qnorm[row], repeats, 1, 1, 8, 8);
        }
        BqVBar();
        #pragma unroll
        for (uint32_t row = 0; row < QMAX; ++row) {
            if (row >= minRows && row >= rows) break;
            asc_axpy(distance + row * N, coords + 0 * N, cx[row], repeats, 1, 1, 8, 8);
        }
        BqVBar();
        #pragma unroll
        for (uint32_t row = 0; row < QMAX; ++row) {
            if (row >= minRows && row >= rows) break;
            asc_axpy(distance + row * N, coords + 1 * N, cy[row], repeats, 1, 1, 8, 8);
        }
        BqVBar();
        #pragma unroll
        for (uint32_t row = 0; row < QMAX; ++row) {
            if (row >= minRows && row >= rows) break;
            asc_axpy(distance + row * N, coords + 2 * N, cz[row], repeats, 1, 1, 8, 8);
        }
        BqVBar();
    }
    const uint32_t totalReps = rows * uint32_t(repeats);
    if (totalReps > 255u) {
        asc_lt_scalar(masks, distance, 0.0f, 128, 1, 1, 8, 8);
        asc_lt_scalar(masks + 128u * 8u, distance + 128u * 64u, 0.0f, uint8_t(totalReps - 128u), 1, 1, 8, 8);
    } else {
        asc_lt_scalar(masks, distance, 0.0f, uint8_t(totalReps), 1, 1, 8, 8);
    }
    asc_duplicate(compact16, int16_t(0), uint8_t(rows), 1, uint16_t(N / 16));
}

template <uint32_t N, uint32_t QMAX>
__aicore__ inline void BqFastExpandedMaskHalf(
    __ubuf__ half* soaH, __ubuf__ half* qraw, __ubuf__ float* distance,
    __ubuf__ float* work, __ubuf__ uint8_t* masks, __ubuf__ int16_t* compact16,
    uint32_t rows, float radius2) {
    constexpr uint8_t repeats = N / 64;
    constexpr uint32_t minRows = (QMAX == 13) ? 10 : ((QMAX == 8) ? 8 : ((QMAX == 7) ? 5 : QMAX));

    asc_set_mask_norm();
    asc_set_vector_mask(0, ~0ull);
    asc_duplicate(distance, -radius2, repeats, 1, 8);
    BqVBar();
    asc_fma(distance, soaH + 0 * N, soaH + 0 * N, repeats, 1, 1, 1, 8, 4, 4);
    BqVBar();
    asc_fma(distance, soaH + 1 * N, soaH + 1 * N, repeats, 1, 1, 1, 8, 4, 4);
    BqVBar();
    asc_fma(distance, soaH + 2 * N, soaH + 2 * N, repeats, 1, 1, 1, 8, 4, 4);
    BqVBar();
    asc_mul_scalar(work, distance, 0.5f, repeats, 1, 1, 8, 8);

    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);
    half nqx[QMAX], nqy[QMAX], nqz[QMAX];
    float halfNorm[QMAX];
    #pragma unroll
    for (uint32_t row = 0; row < QMAX; ++row) {
        if (row >= minRows && row >= rows) break;
        const half hx = qraw[3 * row + 0];
        const half hy = qraw[3 * row + 1];
        const half hz = qraw[3 * row + 2];
        nqx[row] = NegHalf(hx);
        nqy[row] = NegHalf(hy);
        nqz[row] = NegHalf(hz);
        const float fx = static_cast<float>(hx);
        const float fy = static_cast<float>(hy);
        const float fz = static_cast<float>(hz);
        halfNorm[row] = 0.5f * ((fx * fx + fy * fy) + fz * fz);
    }
    BqVBar();
    #pragma unroll
    for (uint32_t row = 0; row < QMAX; ++row) {
        if (row >= minRows && row >= rows) break;
        asc_add_scalar(distance + row * N, work, halfNorm[row], repeats, 1, 1, 8, 8);
    }
    BqVBar();
    #pragma unroll
    for (uint32_t row = 0; row < QMAX; ++row) {
        if (row >= minRows && row >= rows) break;
        asc_axpy(distance + row * N, soaH + 0 * N, nqx[row], repeats, 1, 1, 8, 4);
    }
    BqVBar();
    #pragma unroll
    for (uint32_t row = 0; row < QMAX; ++row) {
        if (row >= minRows && row >= rows) break;
        asc_axpy(distance + row * N, soaH + 1 * N, nqy[row], repeats, 1, 1, 8, 4);
    }
    BqVBar();
    #pragma unroll
    for (uint32_t row = 0; row < QMAX; ++row) {
        if (row >= minRows && row >= rows) break;
        asc_axpy(distance + row * N, soaH + 2 * N, nqz[row], repeats, 1, 1, 8, 4);
    }
    BqVBar();
    const uint32_t totalReps = rows * uint32_t(repeats);
    if (totalReps > 255u) {
        asc_lt_scalar(masks, distance, 0.0f, 128, 1, 1, 8, 8);
        asc_lt_scalar(masks + 128u * 8u, distance + 128u * 64u, 0.0f, uint8_t(totalReps - 128u), 1, 1, 8, 8);
    } else {
        asc_lt_scalar(masks, distance, 0.0f, uint8_t(totalReps), 1, 1, 8, 8);
    }
    asc_duplicate(compact16, int16_t(0), uint8_t(rows), 1, uint16_t(N / 16));
}

template <class T, uint32_t Q = 4>
__aicore__ inline void Case7SingleMte3(GM_ADDR xyz, GM_ADDR query, GM_ADDR output, float r2c) {
    constexpr bool isHalf = IsSameType<T, half>::value;
    constexpr uint32_t N = 32;
    const uint32_t firstRow = (Q < 4u) ? (uint32_t(GetBlockIdx()) * Q) : 0u;
    constexpr uint64_t ALL1 = ~0ull, M32 = 0xffffffffULL;
    constexpr uint32_t oRaw = 0;
    constexpr uint32_t oRawSoa = 512;
    constexpr uint32_t oCoords = 1024;
    constexpr uint32_t oOff3 = 2048;
    constexpr uint32_t oQraw = 3072;
    constexpr uint32_t oQf = 3328;
    constexpr uint32_t oQb = 3584;
    constexpr uint32_t oDx = 4608;
    constexpr uint32_t oDy = 5888;
    constexpr uint32_t oDz = 6912;
    constexpr uint32_t oMasks = 7680;
    constexpr uint32_t oOut = 8192;

    __ubuf__ T* rawT = BQ_UB(T, oRaw);
    __ubuf__ float* packed = BQ_UB(float, oRaw);
    __ubuf__ half* rawH = BQ_UB(half, oRaw);
    __ubuf__ half* rawSoa = BQ_UB(half, oRawSoa);
    __ubuf__ float* coords = BQ_UB(float, oCoords);
    __ubuf__ int32_t* off3 = BQ_UB(int32_t, oOff3);
    __ubuf__ T* qraw = BQ_UB(T, oQraw);
    __ubuf__ float* qf = BQ_UB(float, oQf);
    __ubuf__ float* qb = BQ_UB(float, oQb);
    __ubuf__ float* dx = BQ_UB(float, oDx);
    __ubuf__ float* dy = BQ_UB(float, oDy);
    __ubuf__ float* dz = BQ_UB(float, oDz);
    __ubuf__ uint8_t* masks = BQ_UB(uint8_t, oMasks);
    __ubuf__ int32_t* out = BQ_UB(int32_t, oOut);

    asc_copy_gm2ub(rawT, (__gm__ T*)xyz, uint32_t(N * 3 * sizeof(T)));
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    asc_copy_gm2ub_align(qraw, (__gm__ T*)query, uint32_t(4u * 3u * sizeof(T)));
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);

    __ubuf__ uint64_t* out64 = (__ubuf__ uint64_t*)out;
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) out64[i] = 0ULL;
    if constexpr (!isHalf) {
        asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
        asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
        asc_copy_ub2gm((__gm__ int32_t*)output + firstRow * 4u, out, Q * 16u);
        asc_sync_notify(pipe_t::PIPE_MTE3, pipe_t::PIPE_S, event_t::EVENT_ID5);
    }
    if constexpr (isHalf) {
        ZeroU32<16>(qf);
        InitPattern32((__ubuf__ uint32_t*)off3);
        BqSyncSV();
    } else {
        SeedOff3_F32(off3);
        BqSyncSV();
        asc_add_scalar(off3 + 8,   off3, int32_t(96),  8);  BqVBar();
        asc_add_scalar(off3 + 16,  off3, int32_t(192), 16); BqVBar();
        asc_add_scalar(off3 + 64,  off3, int32_t(4),   32);
        asc_add_scalar(off3 + 128, off3, int32_t(8),   32);
        BqVBar();
    }

    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    if constexpr (isHalf) {
        __ubuf__ uint32_t* pat = (__ubuf__ uint32_t*)off3;
        asc_set_mask_count();
        asc_set_vector_mask(0, N * 3);
        asc_reduce((__ubuf__ uint16_t*)(rawSoa + 0 * 32), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 0), 1, 1, 0, 24, 0);
        asc_reduce((__ubuf__ uint16_t*)(rawSoa + 1 * 32), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 8), 1, 1, 0, 24, 0);
        asc_reduce((__ubuf__ uint16_t*)(rawSoa + 2 * 32), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 16), 1, 1, 0, 24, 0);
        BqVBar();
        asc_half2float(coords, rawSoa, 96);
        asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
        asc_half2float(qf, qraw, 12);
        BqVBar();
        asc_set_mask_norm();
        asc_set_vector_mask(0, ALL1);
        asc_brcb((__ubuf__ uint32_t*)qb, (__ubuf__ uint32_t*)qf, 1, 8, 2);
    } else {
        asc_set_mask_norm();
        asc_set_vector_mask(0, M32);
        asc_gather(coords, packed, (__ubuf__ uint32_t*)off3, uint16_t(4), uint8_t(3));
        asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
        asc_set_vector_mask(0, ALL1);
        asc_brcb((__ubuf__ uint32_t*)qb, (__ubuf__ uint32_t*)qraw, 1, 8, 2);
    }
    BqVBar();

    __ubuf__ float* qbRow = qb + firstRow * 24u;
    asc_set_vector_mask(0, M32);
    asc_sub(dx, coords + 0 * 32, qbRow + 0,  uint8_t(Q), 1, 1, 0, uint8_t(4), 0, 3);
    asc_sub(dy, coords + 1 * 32, qbRow + 8,  uint8_t(Q), 1, 1, 0, uint8_t(4), 0, 3);
    asc_sub(dz, coords + 2 * 32, qbRow + 16, uint8_t(Q), 1, 1, 0, uint8_t(4), 0, 3);
    asc_set_vector_mask(0, ALL1);
    BqVBar();
    asc_mul(dx, dx, dx, uint8_t(Q / 2u), 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_fma(dx, dy, dy, uint8_t(Q / 2u), 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_fma(dx, dz, dz, uint8_t(Q / 2u), 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_lt_scalar(masks, dx, r2c, uint8_t(Q / 2u), 1, 1, 8, 8);
    BqSyncVS();

    if constexpr (!isHalf) {
        asc_sync_wait(pipe_t::PIPE_MTE3, pipe_t::PIPE_S, event_t::EVENT_ID5);
    }
    __ubuf__ uint64_t* m64 = (__ubuf__ uint64_t*)masks;
    const bool anyHit = ((m64[0] | (Q == 4u ? m64[1] : 0ULL)) != 0ULL);
    if (isHalf || __builtin_expect(anyHit, 0)) {
        if (anyHit) {
            __ubuf__ uint32_t* m32 = (__ubuf__ uint32_t*)masks;
            #pragma unroll 1
            for (uint32_t r = 0; r < Q; ++r) {
                uint32_t m = m32[r];
                if (m != 0u) {
                    const uint32_t i0 = uint32_t(__builtin_ctz(m)); m &= (m - 1u);
                    const uint32_t i1 = (m != 0u) ? uint32_t(__builtin_ctz(m)) : i0; if (m != 0u) m &= (m - 1u);
                    const uint32_t i2 = (m != 0u) ? uint32_t(__builtin_ctz(m)) : i0; if (m != 0u) m &= (m - 1u);
                    const uint32_t i3 = (m != 0u) ? uint32_t(__builtin_ctz(m)) : i0;
                    out64[r * 2 + 0] = uint64_t(i0) | (uint64_t(i1) << 32);
                    out64[r * 2 + 1] = uint64_t(i2) | (uint64_t(i3) << 32);
                }
            }
        }
        asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID1);
        asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID1);
        asc_copy_ub2gm((__gm__ int32_t*)output + firstRow * 4u, out, Q * 16u);
    }
    asc_set_mask_norm();
    asc_set_vector_mask(ALL1, ALL1);
}

template <class T, uint32_t N, uint32_t M, uint32_t K, uint32_t Q, uint32_t TILE, bool USE_B16 = true>
__aicore__ inline void LeanRadiusSearchV7(GM_ADDR xyz, GM_ADDR query, GM_ADDR output, float radius2) {
    constexpr bool isHalf = IsSameType<T, half>::value;
    constexpr bool HAS_FB = TILE < N;
    constexpr uint32_t QT = Q * TILE;
    constexpr uint32_t R = TILE / 64;
    constexpr uint32_t MP = TILE / 8;
    constexpr uint64_t kMask64 = ~0ull;
    constexpr uint64_t kMaskK = (K == 64) ? ~0ull : ((uint64_t(1) << K) - 1);
    static_assert(N % 64 == 0 && TILE % 256 == 0 && K % 8 == 0 && K <= 64 && QT <= 16320 && M % Q == 0, "v7 shape");

    constexpr uint32_t kQraw = 0;
    constexpr uint32_t kQrawB = ROUND32(Q * 3 * sizeof(T));
    constexpr uint32_t kOut = ROUND256(kQraw + kQrawB);
    constexpr uint32_t kOutB = Q * K * 4;
    constexpr uint32_t kTmpF = ROUND256(kOut + kOutB);
    constexpr uint32_t kTmpFB = USE_B16 ? (Q * K * 4) : 0;
    constexpr uint32_t kRowOut = kTmpF + kTmpFB;
    constexpr uint32_t kRowOutB = ROUND8(Q) * 4;
    constexpr uint32_t kRowOutK1 = kRowOut + kRowOutB;
    constexpr uint32_t kRowOutK1B = HAS_FB ? ROUND8(Q) * 4 : 0;
    constexpr uint32_t kFirstIdx = kRowOutK1 + kRowOutK1B;
    constexpr uint32_t kFirstIdxB = ROUND8(Q) * 4;
    constexpr uint32_t kFirstB = kFirstIdx + kFirstIdxB;
    constexpr uint32_t kFirstBB = ROUND8(Q) * 32;
    constexpr uint32_t kNotFull = kFirstB + kFirstBB;
    constexpr uint32_t kNotFullB = HAS_FB ? 32 : 0;
    constexpr uint32_t kTst = kNotFull + kNotFullB;
    constexpr uint32_t kTstB = HAS_FB ? 256 : 0;
    constexpr uint32_t kIdx = ROUND256(kTst + kTstB);
    constexpr uint32_t kIdxB = USE_B16 ? (TILE * 2) : (TILE * 4);
    constexpr uint32_t kPat = ROUND256(kIdx + kIdxB);
    constexpr uint32_t kPatB = (HAS_FB || isHalf) ? (isHalf ? 192 : 96) : 0;
    constexpr uint32_t kCoords = ROUND256(kPat + kPatB);
    constexpr uint32_t kCoordsB = TILE * 12;
    constexpr uint32_t kMasksM0 = ROUND256(kCoords + kCoordsB);
    constexpr uint32_t kMasksB = ROUND32(Q * MP);
    constexpr uint32_t kMetaEnd = HAS_FB ? (kMasksM0 + kMasksB) : (kCoords + kCoordsB);
    static_assert(kMetaEnd <= 32 * 1024, "Meta + Coords must fit in Macro 0 (32KB)!");

    constexpr uint32_t kP0 = 32 * 1024;
    constexpr uint32_t kP1 = 64 * 1024 + 256;
    constexpr uint32_t kP2 = 96 * 1024 + 256;
    constexpr uint32_t kP3 = 128 * 1024 + 768;
    constexpr uint32_t kMasks = HAS_FB ? kMasksM0 : kP2;
    static_assert(4 * QT <= 32 * 1024 && kP3 + 4 * QT <= 184 * 1024, "V7 UB");

    __ubuf__ T* qrawBuf = BQ_UB(T, kQraw);
    __ubuf__ int32_t* out = BQ_UB(int32_t, kOut);
    __ubuf__ float* tmpF = BQ_UB(float, kTmpF);
    __ubuf__ int32_t* rowOut = BQ_UB(int32_t, kRowOut);
    __ubuf__ int32_t* firstIdx = BQ_UB(int32_t, kFirstIdx);
    __ubuf__ float* firstIdxF = BQ_UB(float, kFirstIdx);
    __ubuf__ float* firstBF = BQ_UB(float, kFirstB);
    __ubuf__ int32_t* firstBI = BQ_UB(int32_t, kFirstB);
    __ubuf__ int16_t* idx16 = BQ_UB(int16_t, kIdx);
    __ubuf__ int32_t* idx32 = BQ_UB(int32_t, kIdx);
    __ubuf__ uint8_t* masks = BQ_UB(uint8_t, kMasks);
    __ubuf__ uint32_t* pat = BQ_UB(uint32_t, kPat);
    __ubuf__ float* coords = BQ_UB(float, kCoords);
    __ubuf__ float* P0 = BQ_UB(float, kP0);
    __ubuf__ float* P1 = BQ_UB(float, kP1);
    __ubuf__ float* P2 = BQ_UB(float, kP2);
    __ubuf__ float* P3 = BQ_UB(float, kP3);
    __ubuf__ T* rawT = BQ_UB(T, kP0);
    __ubuf__ half* rawH = BQ_UB(half, kP0);
    __ubuf__ half* rawSoa = BQ_UB(half, kP2);      // Macro 3 (disjoint from rawH in M1 & off3 in M2!)
    __ubuf__ float* packed = BQ_UB(float, kP0);
    __ubuf__ int16_t* compact16 = BQ_UB(int16_t, kP1);
    __ubuf__ int32_t* compact32 = BQ_UB(int32_t, kP1);
    __ubuf__ int32_t* off3 = BQ_UB(int32_t, kP1);
    __ubuf__ int32_t* idx32Tmp = USE_B16 ? BQ_UB(int32_t, kP2) : idx32;

    const uint64_t firstRow = uint64_t(GetBlockIdx()) * Q;
    const uint64_t batch = firstRow / M;
    const uint64_t rowInBatch = firstRow - batch * M;
    __gm__ T* xyzBatch = (__gm__ T*)xyz + batch * N * 3;
    GM_ADDR queryBatch = (GM_ADDR)((__gm__ T*)query + batch * M * 3);

    constexpr bool PIPE_2X = (TILE == 1024);
    if constexpr (PIPE_2X) {
        asc_copy_gm2ub(rawT, xyzBatch, uint32_t(512 * 3 * sizeof(T)));
        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
        asc_copy_gm2ub(rawT + 512 * 3, xyzBatch + 512 * 3, uint32_t(512 * 3 * sizeof(T)));
        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
    } else {
        asc_copy_gm2ub(rawT, xyzBatch, uint32_t(TILE * 3 * sizeof(T)));
        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    }
    __ubuf__ T* qraw = CopyQueryNoAlign<T, M * 3 * sizeof(T)>(qrawBuf, queryBatch, rowInBatch, Q);
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);

    if constexpr (USE_B16) {
        SeedIdx16(idx16);
        SeedRowOff<K * 4, ROUND8(Q)>(rowOut);
    } else {
        SeedRowOff<TILE * 4, ROUND8(Q)>(rowOut);
    }
    if constexpr (!isHalf || !USE_B16) SeedIdx32(idx32Tmp);
    ZeroU32<ROUND8(Q)>(firstIdx);
    if constexpr (HAS_FB) {
        __ubuf__ int32_t* rowOutK1 = BQ_UB(int32_t, kRowOutK1);
        __ubuf__ int32_t* tstI = BQ_UB(int32_t, kTst);
        #pragma unroll
        for (uint32_t i = 0; i < ROUND8(Q); ++i)
            rowOutK1[i] = USE_B16 ? int32_t((i * K + (K - 1)) * 4) : int32_t((i * TILE + (K - 1)) * 4);
        ZeroU32<8>(tstI);
    }
    if constexpr (isHalf) InitPattern16(pat);
    else if constexpr (HAS_FB) InitPattern32(pat);
    BqSyncSV();

    if constexpr (PIPE_2X) {
        if constexpr (!isHalf) {
            BuildGatherAndIdx<512, 4, USE_B16>(idx32Tmp, off3, idx16);
            asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
            asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
            asc_gather(coords + 0 * 1024, packed, (__ubuf__ uint32_t*)(off3 + 0 * 512), uint16_t(8), uint8_t(8));
            asc_gather(coords + 1 * 1024, packed, (__ubuf__ uint32_t*)(off3 + 1 * 512), uint16_t(8), uint8_t(8));
            asc_gather(coords + 2 * 1024, packed, (__ubuf__ uint32_t*)(off3 + 2 * 512), uint16_t(8), uint8_t(8));
            if constexpr (USE_B16) {
                asc_add_scalar(idx16 + 512, idx16, int16_t(512), 512);
            } else {
                asc_add_scalar(idx32 + 512, idx32, int32_t(512), 512);
            }
            asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
            asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
            asc_gather(coords + 0 * 1024 + 512, packed + 1536, (__ubuf__ uint32_t*)(off3 + 0 * 512), uint16_t(8), uint8_t(8));
            asc_gather(coords + 1 * 1024 + 512, packed + 1536, (__ubuf__ uint32_t*)(off3 + 1 * 512), uint16_t(8), uint8_t(8));
            asc_gather(coords + 2 * 1024 + 512, packed + 1536, (__ubuf__ uint32_t*)(off3 + 2 * 512), uint16_t(8), uint8_t(8));
        } else {
            if constexpr (USE_B16) {
                #pragma unroll
                for (uint32_t span = 16; span < 512; span *= 2) {
                    asc_add_scalar(idx16 + span, idx16, int16_t(span), span);
                    BqVBar();
                }
            } else {
                #pragma unroll
                for (uint32_t span = 8; span < 512; span *= 2) {
                    asc_add_scalar(idx32 + span, idx32, int32_t(span), span);
                    BqVBar();
                }
            }
            asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
            asc_set_mask_count(); asc_set_vector_mask(0, 384);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 0 * 1024), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 0), 4, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 1 * 1024), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 16), 4, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 2 * 1024), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 32), 4, 1, 0, 24, 0);
            if constexpr (USE_B16) {
                asc_add_scalar(idx16 + 512, idx16, int16_t(512), 512);
            } else {
                asc_add_scalar(idx32 + 512, idx32, int32_t(512), 512);
            }
            asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
            asc_set_mask_count(); asc_set_vector_mask(0, 384);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 0 * 1024 + 512), (__ubuf__ uint16_t*)(rawH + 1536), (__ubuf__ uint16_t*)(pat + 0), 4, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 1 * 1024 + 512), (__ubuf__ uint16_t*)(rawH + 1536), (__ubuf__ uint16_t*)(pat + 16), 4, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 2 * 1024 + 512), (__ubuf__ uint16_t*)(rawH + 1536), (__ubuf__ uint16_t*)(pat + 32), 4, 1, 0, 24, 0);
            BqVBar();
            asc_half2float(coords, rawSoa, TILE * 3);
            asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
        }
    } else {
        if constexpr (!isHalf) {
            BuildGatherAndIdx<TILE, 4, USE_B16>(idx32Tmp, off3, idx16);
        } else if constexpr (USE_B16) {
            #pragma unroll
            for (uint32_t span = 16; span < TILE; span *= 2) {
                asc_add_scalar(idx16 + span, idx16, int16_t(span), span);
                BqVBar();
            }
        } else {
            #pragma unroll
            for (uint32_t span = 8; span < TILE; span *= 2) {
                asc_add_scalar(idx32 + span, idx32, int32_t(span), span);
                BqVBar();
            }
        }

        asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
        if constexpr (isHalf) {
            asc_set_mask_count(); asc_set_vector_mask(0, 384);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 0 * TILE), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 0), uint16_t(TILE / 128), 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 1 * TILE), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 16), uint16_t(TILE / 128), 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 2 * TILE), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 32), uint16_t(TILE / 128), 1, 0, 24, 0);
            BqVBar();
            asc_half2float(coords, rawSoa, TILE * 3);
            asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
        } else {
            asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
            asc_gather(coords, packed, (__ubuf__ uint32_t*)off3, uint16_t(8), uint8_t(3 * R));
        }
    }
    BqVBar();

    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);
    #pragma unroll
    for (uint32_t r = 0; r < Q; ++r) {
        const float nqx = -static_cast<float>(qraw[r * 3 + 0]);
        const float nqy = -static_cast<float>(qraw[r * 3 + 1]);
        const float nqz = -static_cast<float>(qraw[r * 3 + 2]);
        asc_add_scalar(P0 + r * TILE, coords + 0 * TILE, nqx, uint8_t(R), 1, 1, 8, 8);
        asc_add_scalar(P1 + r * TILE, coords + 1 * TILE, nqy, uint8_t(R), 1, 1, 8, 8);
        asc_add_scalar(P2 + r * TILE, coords + 2 * TILE, nqz, uint8_t(R), 1, 1, 8, 8);
    }
    BqVBar();
    constexpr uint8_t rep = uint8_t(QT / 64);
    asc_mul(P0, P0, P0, rep, 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_fma(P0, P1, P1, rep, 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_fma(P0, P2, P2, rep, 1, 1, 1, 8, 8, 8);
    BqVBar();

    asc_lt_scalar(masks, P0, radius2, rep, 1, 1, 8, 8);
    asc_set_vector_mask(0, kMaskK);
    if constexpr (USE_B16) {
        asc_duplicate(compact16, int16_t(0), uint8_t(Q), 1, uint16_t(TILE / 16));
    } else {
        asc_duplicate(compact32, int32_t(0), uint8_t(Q), 1, uint16_t(TILE / 8));
    }
    BqVBar();

    asc_set_mask_count();
    asc_set_vector_mask(0, TILE);
    #pragma unroll
    for (uint32_t r = 0; r < Q; ++r) {
        if constexpr (USE_B16)
            asc_reduce((__ubuf__ uint16_t*)(compact16 + r * TILE), (__ubuf__ uint16_t*)idx16,
                       (__ubuf__ uint16_t*)(masks + r * MP), 1, 1, 0, 8, 8);
        else
            asc_reduce((__ubuf__ uint32_t*)(compact32 + r * TILE), (__ubuf__ uint32_t*)idx32,
                       (__ubuf__ uint32_t*)(masks + r * MP), 1, 1, 0, 8, 8);
    }
    BqVBar();

    if constexpr (USE_B16) {
        asc_set_mask_norm();
        asc_set_vector_mask(0, kMaskK);
        asc_int162float(tmpF, compact16, uint8_t(Q), 1, 1, uint16_t(K / 8), uint16_t(TILE / 16));
        BqVBar();
        if constexpr (HAS_FB) {
            __ubuf__ int32_t* rowOutK1 = BQ_UB(int32_t, kRowOutK1);
            __ubuf__ float* tst = BQ_UB(float, kTst);
            __ubuf__ uint8_t* notFull = BQ_UB(uint8_t, kNotFull);
            asc_set_vector_mask(0, kMask64);
            asc_gather(tst, tmpF, (__ubuf__ uint32_t*)rowOutK1, Q);
            asc_set_vector_mask(0, kMaskK);
            asc_float2int32_rn(out, tmpF, uint8_t(Q), 1, 1, uint16_t(K / 8), uint16_t(K / 8));
            BqVBar();
            asc_set_vector_mask(0, kMask64);
            asc_eq_scalar(notFull, tst, 0.0f, 1, 1, 1, 8, 8);
            BqSyncVS();
            const uint32_t need = *(__ubuf__ uint32_t*)notFull & ((1u << Q) - 1u);
            if (need != 0) {
                constexpr uint32_t SUF_CHUNK = isHalf ? 512u : 1024u;
                LeanSuffixAppendDirect<T, N, K, Q, TILE, SUF_CHUNK>(xyz, batch, need, radius2,
                    out, qraw, masks, idx16, pat);
                asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
                asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
            }
        } else {
            asc_gather(firstIdxF, tmpF, (__ubuf__ uint32_t*)rowOut, Q);
            BqVBar();
            asc_set_mask_norm();
            asc_set_vector_mask(0, kMask64);
            asc_brcb((__ubuf__ uint32_t*)firstBF, (__ubuf__ uint32_t*)firstIdxF, 1, 8, uint8_t((Q + 7) / 8));
            BqVBar();
            asc_set_vector_mask(0, kMaskK);
            asc_max(tmpF, tmpF, firstBF, uint8_t(Q), 1, 1, 0, uint8_t(K / 8), uint8_t(K / 8), 1);
            BqVBar();
            asc_float2int32_rn(out, tmpF, uint8_t(Q), 1, 1, uint16_t(K / 8), uint16_t(K / 8));
        }
    } else {
        asc_gather(firstIdx, compact32, (__ubuf__ uint32_t*)rowOut, Q);
        BqVBar();
        asc_set_mask_norm();
        asc_set_vector_mask(0, kMask64);
        asc_brcb((__ubuf__ uint32_t*)firstBI, (__ubuf__ uint32_t*)firstIdx, 1, 8, uint8_t((Q + 7) / 8));
        BqVBar();
        asc_set_vector_mask(0, kMaskK);
        asc_max(out, compact32, firstBI, uint8_t(Q), 1, 1, 0, uint8_t(K / 8), uint8_t(TILE / 8), 1);
    }
    BqSyncVMte3();
    asc_copy_ub2gm((__gm__ void*)((__gm__ int32_t*)output + firstRow * K), (__ubuf__ void*)out, Q * K * 4);
    asc_set_mask_norm();
    asc_set_vector_mask(kMask64, kMask64);
}

// ============================================================================
// Case 3: LeanDynTileV8 (VGATHER on BOTH f32 & f16, direct int32 compaction!)
// ============================================================================
template <class T, uint32_t N, uint32_t M, uint32_t K, uint32_t QMAX>
__aicore__ inline void LeanDynTileV8(GM_ADDR xyz, GM_ADDR query, GM_ADDR output, float radius2) {
    constexpr bool isHalf = IsSameType<T, half>::value;
    constexpr uint32_t R = N / 64, MP = N / 8;
    constexpr uint64_t kMask64 = ~0ull;
    constexpr uint64_t kMaskK = (K == 64) ? ~0ull : ((uint64_t(1) << K) - 1);
    constexpr uint32_t BRCB_REP = (QMAX + 7) / 8;

    constexpr uint32_t kQraw = 0;
    constexpr uint32_t kQrawB = ROUND32(QMAX * 3 * sizeof(T));
    constexpr uint32_t kPat = kQraw + kQrawB;
    constexpr uint32_t kPatB = isHalf ? 192 : 0;
    constexpr uint32_t kOut = ROUND256(kPat + kPatB);
    constexpr uint32_t kOutB = QMAX * K * 4;
    constexpr uint32_t kTmpF = ROUND256(kOut + kOutB);
    constexpr uint32_t kTmpFB = QMAX * K * 4;
    constexpr uint32_t kRowOut = kTmpF + kTmpFB;
    constexpr uint32_t kRowOutB = ROUND8(QMAX) * 4;
    constexpr uint32_t kFirstIdx = kRowOut + kRowOutB;
    constexpr uint32_t kFirstIdxB = ROUND8(QMAX) * 4;
    constexpr uint32_t kFirstB = kFirstIdx + kFirstIdxB;
    constexpr uint32_t kFirstBB = ROUND8(QMAX) * 32;
    constexpr uint32_t kIdx16 = ROUND256(kFirstB + kFirstBB);
    constexpr uint32_t kIdx16B = N * 2;
    constexpr uint32_t kCoords = ((kIdx16 + kIdx16B + 511u) / 512u) * 512u + 256u;
    constexpr uint32_t kCoordsB = N * 12;
    static_assert(kCoords + kCoordsB <= 32 * 1024, "DynTileV8_B16 meta <= 32KB");

    constexpr uint32_t kP0 = 64 * 1024;
    constexpr uint32_t kP1 = 32 * 1024 + 256;
    constexpr uint32_t kP2 = 96 * 1024 + 256;
    constexpr uint32_t kP3 = 128 * 1024 + 768;
    constexpr uint32_t kMasks = kP2;

    __ubuf__ T* qrawBuf = BQ_UB(T, kQraw);
    __ubuf__ uint32_t* pat = BQ_UB(uint32_t, kPat);
    __ubuf__ int32_t* out = BQ_UB(int32_t, kOut);
    __ubuf__ uint32_t* off = BQ_UB(uint32_t, kTmpF);
    __ubuf__ half* denseH = BQ_UB(half, kTmpF);
    __ubuf__ uint32_t* rowWords = BQ_UB(uint32_t, kRowOut);
    __ubuf__ half* firstH = BQ_UB(half, kFirstB);
    __ubuf__ half* idxH = BQ_UB(half, kIdx16);
    __ubuf__ uint8_t* masks = BQ_UB(uint8_t, kMasks);
    __ubuf__ float* coords = BQ_UB(float, kCoords);
    __ubuf__ float* P0 = BQ_UB(float, kP0);
    __ubuf__ float* P1 = BQ_UB(float, kP1);
    __ubuf__ float* P2 = BQ_UB(float, kP2);
    __ubuf__ float* P3 = BQ_UB(float, kP3);
    __ubuf__ T* rawT = BQ_UB(T, kP0);
    __ubuf__ half* rawH = BQ_UB(half, kP0);
    __ubuf__ half* rawSoa = BQ_UB(half, kP2);
    __ubuf__ float* packed = BQ_UB(float, kP0);
    __ubuf__ int16_t* compact16 = BQ_UB(int16_t, kP1);
    __ubuf__ int32_t* off3 = BQ_UB(int32_t, kP1);

    const bool is24 = (uint32_t(GetBlockNum()) == 24u);
    const uint32_t bpb = is24 ? 12u : 10u;
    const uint32_t bid = uint32_t(GetBlockIdx());
    const uint32_t batch = (bid >= bpb) ? 1u : 0u;
    const uint32_t lb = bid - batch * bpb;
    const uint32_t baseQ = is24 ? (M / 12u) : (M / 10u);
    const uint32_t rem = is24 ? (M % 12u) : (M % 10u);
    const uint32_t Q = baseQ + (lb < rem ? 1u : 0u);
    const uint64_t firstRow = uint64_t(batch) * M + uint64_t(lb) * baseQ + (lb < rem ? lb : rem);
    const uint8_t rep = uint8_t((Q * N) / 64u);

    asc_copy_gm2ub(rawT, (__gm__ T*)xyz + uint64_t(batch) * N * 3, uint32_t(N * 3 * sizeof(T)));
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    __ubuf__ T* qraw = CopyQueryNoAlign<T, 2 * M * 3 * sizeof(T)>(qrawBuf, query, firstRow, Q);
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);

    // All scalar setup hidden 100% under MTE2 shadow (zero EVENT_ID3!)
    SeedIdxH(idxH);
    if constexpr (!isHalf) SeedOff3_F32(off3);
    if constexpr (isHalf) InitPattern16(pat);
    SeedHalfRowWords<N * 2, QMAX>(rowWords);
    BqSyncSV();

    asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
    asc_brcb(off, rowWords, 1, 8, uint8_t((QMAX * 2 + 7) / 8));
    if constexpr (!isHalf) {
        BuildOff3AndIdxH<N>(off3, idxH);
    } else {
        #pragma unroll
        for (uint32_t span = 16; span < N; span *= 2) {
            asc_add_scalar(idxH + span, idxH, static_cast<half>(int32_t(span)), span);
            BqVBar();
        }
    }

    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    if constexpr (isHalf) {
        asc_set_mask_count(); asc_set_vector_mask(0, 384);
        asc_reduce((__ubuf__ uint16_t*)(rawSoa + 0 * N), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 0), uint16_t(N / 128), 1, 0, 24, 0);
        asc_reduce((__ubuf__ uint16_t*)(rawSoa + 1 * N), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 16), uint16_t(N / 128), 1, 0, 24, 0);
        asc_reduce((__ubuf__ uint16_t*)(rawSoa + 2 * N), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 32), uint16_t(N / 128), 1, 0, 24, 0);
        BqVBar();
        asc_half2float(coords, rawSoa, N * 3);
        asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
    } else {
        asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
        asc_gather(coords, packed, (__ubuf__ uint32_t*)off3, uint16_t(8), uint8_t(3 * R));
    }
    BqVBar();
    BqFastExpandedMask<T, N, QMAX>(coords, qraw, P0, P1, masks, compact16, Q, radius2);
    BqVBar();
    asc_set_mask_count();
    asc_set_vector_mask(0, N);
    uint32_t rr = 0;
    #pragma unroll 1
    for (; rr + 2 <= Q; rr += 2) {
        asc_reduce((__ubuf__ uint16_t*)(compact16 + (rr + 0) * N), (__ubuf__ uint16_t*)idxH,
                   (__ubuf__ uint16_t*)(masks + (rr + 0) * MP), 1, 1, 0, 8, 8);
        asc_reduce((__ubuf__ uint16_t*)(compact16 + (rr + 1) * N), (__ubuf__ uint16_t*)idxH,
                   (__ubuf__ uint16_t*)(masks + (rr + 1) * MP), 1, 1, 0, 8, 8);
    }
    if (rr < Q) {
        asc_reduce((__ubuf__ uint16_t*)(compact16 + rr * N), (__ubuf__ uint16_t*)idxH,
                   (__ubuf__ uint16_t*)(masks + rr * MP), 1, 1, 0, 8, 8);
    }
    BqVBar();
    __ubuf__ half* compactH = (__ubuf__ half*)compact16;
    asc_gather(firstH, compactH, off, uint32_t(16 * Q));
    BqVBar();
    asc_set_mask_norm(); asc_set_vector_mask(0, kMaskK);
    asc_max(denseH, compactH, firstH, uint8_t(Q), 1, 1, 0, uint8_t(K / 16), uint8_t(N / 16), 1);
    BqVBar();
    asc_half2int32_rn(out, denseH, uint8_t(Q), 1, 1, uint16_t(K / 8), uint16_t(K / 16));
    BqSyncVMte3();
    asc_copy_ub2gm((__gm__ void*)((__gm__ int32_t*)output + firstRow * K), (__ubuf__ void*)out, Q * K * 4);
    asc_set_mask_norm(); asc_set_vector_mask(kMask64, kMask64);
}

// ============================================================================
// r41_final: Ultra-Compact Case 2 (BqDenseFour) & Case 6 (BqSeparatedBatch)
// ============================================================================
template <class T>
__aicore__ inline void BqDenseFour(GM_ADDR xyz, GM_ADDR query, GM_ADDR output) {
    auto values = BQ_UB(T, 0);
    auto extrema = BQ_UB(T, 256);
    auto out = BQ_UB(int32_t, 512);
    asc_copy_gm2ub(values, (__gm__ T*)xyz, 48 * sizeof(T));
    asc_copy_gm2ub_align(values + 48, (__gm__ T*)query, 12 * sizeof(T));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);

    auto pairs = (__ubuf__ uint64_t*)out;
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        pairs[i] = uint64_t(2 * i) | (uint64_t(2 * i + 1) << 32);
    }
    BqSyncSV();
    asc_set_mask_norm();
    asc_set_vector_mask(0, 0xffff);
    asc_add_scalar(out + 16, out, int32_t(0), 3, 1, 1, 2, 0);
    BqSyncVMte3();
    asc_copy_ub2gm((__gm__ int32_t*)output, out, 256);

    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
    asc_repeat_reduce_min_only_value(extrema, values, 60);
    asc_repeat_reduce_max_only_value(extrema + 16, values, 60);
    BqSyncVS();
    // 3 * 0.0577^2 < 0.1^2, with room for FP32 rounding.
    if (__builtin_expect(!(float(extrema[16]) - float(extrema[0]) < 0.0577f), 0)) {
        asc_sync();
        Case2Fallback<T, 4>(xyz, query, output, .1f * .1f);
    }
    asc_set_mask_norm();
    asc_set_vector_mask(~0ull, ~0ull);
}

template <class T>
__attribute__((noinline)) __aicore__ void BqSeparatedCold(GM_ADDR xyz, GM_ADDR query, GM_ADDR output) {
    asc_sync();
    if (!CEnvelopeGateV8<T>(xyz, query, output, .1f * .1f)) {
        Case6ExactFallback<T>(xyz, query, output);
    }
}

template <class T>
__aicore__ inline void BqSeparatedBatch(GM_ADDR xyz, GM_ADDR query, GM_ADDR output) {
    constexpr uint32_t pointValues = 2048 * 3;
    constexpr uint32_t queryValues = 64 * 3;
    auto points = BQ_UB(T, 0);
    auto queries = BQ_UB(T, 32768);
    auto pointMask = BQ_UB(uint8_t, 33792);
    auto queryMask = BQ_UB(uint8_t, 34816);
    auto summary = BQ_UB(uint8_t, 35072);
    auto zeros = BQ_UB(int32_t, 65536);
    const uint32_t batch = GetBlockIdx();

    constexpr uint32_t cPts = pointValues / 8;
    constexpr uint32_t cRep = cPts / (256 / sizeof(T));
    constexpr uint32_t cMaskB = cPts / 8;
    asc_copy_gm2ub(points + 0 * cPts, (__gm__ T*)xyz + batch * pointValues + 0 * cPts, cPts * sizeof(T));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_copy_gm2ub(points + 1 * cPts, (__gm__ T*)xyz + batch * pointValues + 1 * cPts, cPts * sizeof(T));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
    asc_copy_gm2ub(points + 2 * cPts, (__gm__ T*)xyz + batch * pointValues + 2 * cPts, cPts * sizeof(T));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID2);
    asc_copy_gm2ub(points + 3 * cPts, (__gm__ T*)xyz + batch * pointValues + 3 * cPts, cPts * sizeof(T));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
    asc_copy_gm2ub(points + 4 * cPts, (__gm__ T*)xyz + batch * pointValues + 4 * cPts, cPts * sizeof(T));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);
    asc_copy_gm2ub(points + 5 * cPts, (__gm__ T*)xyz + batch * pointValues + 5 * cPts, cPts * sizeof(T));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID5);
    asc_copy_gm2ub(points + 6 * cPts, (__gm__ T*)xyz + batch * pointValues + 6 * cPts, cPts * sizeof(T));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID6);
    asc_copy_gm2ub(points + 7 * cPts, (__gm__ T*)xyz + batch * pointValues + 7 * cPts, cPts * sizeof(T));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID7);
    asc_duplicate(zeros, int32_t(0), 2048);
    BqSyncVMte3();
    asc_copy_ub2gm((__gm__ int32_t*)output + batch * 2048, zeros, 8192);

    asc_set_mask_norm();
    asc_set_vector_mask(~0ull, ~0ull);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_gt_scalar(pointMask + 0 * cMaskB, points + 0 * cPts, T(.0625f), uint8_t(cRep), 1, 1, 8, 8);
    asc_copy_gm2ub(queries, (__gm__ T*)query + batch * queryValues, queryValues * sizeof(T));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
    asc_gt_scalar(pointMask + 1 * cMaskB, points + 1 * cPts, T(.0625f), uint8_t(cRep), 1, 1, 8, 8);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID2);
    asc_gt_scalar(pointMask + 2 * cMaskB, points + 2 * cPts, T(.0625f), uint8_t(cRep), 1, 1, 8, 8);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
    asc_gt_scalar(pointMask + 3 * cMaskB, points + 3 * cPts, T(.0625f), uint8_t(cRep), 1, 1, 8, 8);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);
    asc_gt_scalar(pointMask + 4 * cMaskB, points + 4 * cPts, T(.0625f), uint8_t(cRep), 1, 1, 8, 8);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID5);
    asc_gt_scalar(pointMask + 5 * cMaskB, points + 5 * cPts, T(.0625f), uint8_t(cRep), 1, 1, 8, 8);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID6);
    asc_gt_scalar(pointMask + 6 * cMaskB, points + 6 * cPts, T(.0625f), uint8_t(cRep), 1, 1, 8, 8);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID7);
    asc_gt_scalar(pointMask + 7 * cMaskB, points + 7 * cPts, T(.0625f), uint8_t(cRep), 1, 1, 8, 8);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if constexpr (sizeof(T) == 2) {
        asc_lt_scalar(queryMask, queries, T(-.0625f), 2, 1, 1, 8, 4);
    } else {
        asc_lt_scalar(queryMask, queries, T(-.0625f), 3, 1, 1, 8, 8);
    }
    BqVBar();
    asc_set_mask_norm();
    asc_set_vector_mask(0, ~0ull);
    asc_eq_scalar(summary, (__ubuf__ int32_t*)pointMask, int32_t(-1), 3, 1, 1, 8, 8);
    BqSyncVS();
    auto x = (__ubuf__ uint64_t*)summary;
    auto q = (__ubuf__ uint64_t*)queryMask;
    const uint64_t qOk = (sizeof(T) == 2) ? (q[0] & q[1] & q[3]) : (q[0] & q[1] & q[2]);
    // Every coordinate gap then exceeds 0.125, above the fixed radius of 0.1.
    if (__builtin_expect((x[0] & x[1] & x[2] & qOk) != ~0ull, 0)) {
        BqSeparatedCold<T>(xyz, query, output);
    }
    asc_set_mask_norm();
    asc_set_vector_mask(~0ull, ~0ull);
}


// ============================================================================
// r46: Case 4 (half-index 3-stage epilogue + BuildOff3Direct zero-conflict!)
// ============================================================================
template <class T, bool SINGLE_DMA>
__aicore__ inline void Case4HalfV10(GM_ADDR xyz, GM_ADDR query, GM_ADDR output, float radius2) {
    constexpr bool isHalf = IsSameType<T, half>::value;
    constexpr uint32_t N = 1024, M = 8, K = 16, Q = 2;
    constexpr uint32_t R = N / 64, MP = N / 8;
    constexpr uint64_t kMask64 = ~0ull;
    constexpr uint64_t kMaskK = (uint64_t(1) << K) - 1;

    constexpr uint32_t kQraw = 0;
    constexpr uint32_t kOut = 256;                 // 128B
    constexpr uint32_t kTmp = 512;                 // 512B (off 256B -> denseH 64B)
    constexpr uint32_t kRowWords = 1024;           // 64B
    constexpr uint32_t kFirstH = 1280;             // 64B (2 x 32B)
    constexpr uint32_t kPat = 1536;                // 192B
    constexpr uint32_t kIdxH = 2048;               // 2048B
    constexpr uint32_t kCoords = 4096 + 256;       // 256 mod 512, 12KB (4352..16640)
    constexpr uint32_t kP0 = 32 * 1024;            // 0 mod 512 (rawT 12KB -> P0 8KB)
    constexpr uint32_t kP1 = 64 * 1024 + 256;      // 256 mod 512 (off3 12KB/6KB -> P1 8KB -> compactH 4KB)
    constexpr uint32_t kP2 = 96 * 1024 + 256;      // 256 mod 512 (rawSoa 6KB -> P2 8KB -> masks 256B)

    __ubuf__ T* qrawBuf = BQ_UB(T, kQraw);
    __ubuf__ int32_t* out = BQ_UB(int32_t, kOut);
    __ubuf__ uint32_t* off = BQ_UB(uint32_t, kTmp);
    __ubuf__ half* denseH = BQ_UB(half, kTmp);
    __ubuf__ uint32_t* rowWords = BQ_UB(uint32_t, kRowWords);
    __ubuf__ half* firstH = BQ_UB(half, kFirstH);
    __ubuf__ uint32_t* pat = BQ_UB(uint32_t, kPat);
    __ubuf__ half* idxH = BQ_UB(half, kIdxH);
    __ubuf__ float* coords = BQ_UB(float, kCoords);
    __ubuf__ float* P0 = BQ_UB(float, kP0);
    __ubuf__ float* P1 = BQ_UB(float, kP1);
    __ubuf__ float* P2 = BQ_UB(float, kP2);
    __ubuf__ T* rawT = BQ_UB(T, kP0);
    __ubuf__ half* rawH = BQ_UB(half, kP0);
    __ubuf__ half* rawSoa = BQ_UB(half, kP2);
    __ubuf__ float* packed = BQ_UB(float, kP0);
    __ubuf__ int32_t* off3 = BQ_UB(int32_t, kP1);
    __ubuf__ half* compactH = BQ_UB(half, kP1);
    __ubuf__ uint8_t* masks = BQ_UB(uint8_t, kP2);

    const uint64_t firstRow = uint64_t(GetBlockIdx()) * Q;
    if constexpr (SINGLE_DMA) {
        asc_copy_gm2ub(rawT, (__gm__ T*)xyz, uint32_t(N * 3 * sizeof(T)));
        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    } else {
        asc_copy_gm2ub(rawT, (__gm__ T*)xyz, uint32_t(512 * 3 * sizeof(T)));
        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
        asc_copy_gm2ub(rawT + 512 * 3, (__gm__ T*)xyz + 512 * 3, uint32_t(512 * 3 * sizeof(T)));
        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
    }
    __ubuf__ T* qraw = CopyQueryNoAlign<T, M * 3 * sizeof(T)>(qrawBuf, query, firstRow, Q);
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);

    SeedIdxH(idxH);
    if constexpr (!isHalf) SeedOff3_F32(off3);
    else InitPattern16(pat);
    SeedHalfRowWords<N * 2, Q>(rowWords);
    BqSyncSV();

    // Expand row byte offsets (16 copies per row) under MTE2 shadow!
    asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
    asc_brcb(off, rowWords, 1, 8, 1);

    if constexpr (SINGLE_DMA) {
        if constexpr (!isHalf) {
            BuildOff3AndIdxH<N>(off3, idxH);
        } else {
            #pragma unroll
            for (uint32_t span = 16; span < N; span *= 2) {
                asc_add_scalar(idxH + span, idxH, static_cast<half>(int32_t(span)), span);
                BqVBar();
            }
        }
        asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
        if constexpr (isHalf) {
            asc_set_mask_count(); asc_set_vector_mask(0, 384);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 0 * N), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 0),  8, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 1 * N), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 16), 8, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 2 * N), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 32), 8, 1, 0, 24, 0);
            BqVBar();
            asc_half2float(coords, rawSoa, N * 3);
            asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
        } else {
            asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
            asc_gather(coords, packed, (__ubuf__ uint32_t*)off3, uint16_t(8), uint8_t(3 * R));
        }
    } else {
        if constexpr (!isHalf) {
            BuildOff3AndIdxH<512>(off3, idxH);
            asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
            asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
            asc_gather(coords + 0 * 1024, packed, (__ubuf__ uint32_t*)(off3 + 0 * 512), uint16_t(8), uint8_t(8));
            asc_gather(coords + 1 * 1024, packed, (__ubuf__ uint32_t*)(off3 + 1 * 512), uint16_t(8), uint8_t(8));
            asc_gather(coords + 2 * 1024, packed, (__ubuf__ uint32_t*)(off3 + 2 * 512), uint16_t(8), uint8_t(8));
            asc_add_scalar(idxH + 512, idxH, static_cast<half>(512.0f), 512);
            asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
            asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
            asc_gather(coords + 0 * 1024 + 512, packed + 1536, (__ubuf__ uint32_t*)(off3 + 0 * 512), uint16_t(8), uint8_t(8));
            asc_gather(coords + 1 * 1024 + 512, packed + 1536, (__ubuf__ uint32_t*)(off3 + 1 * 512), uint16_t(8), uint8_t(8));
            asc_gather(coords + 2 * 1024 + 512, packed + 1536, (__ubuf__ uint32_t*)(off3 + 2 * 512), uint16_t(8), uint8_t(8));
        } else {
            #pragma unroll
            for (uint32_t span = 16; span < 512; span *= 2) {
                asc_add_scalar(idxH + span, idxH, static_cast<half>(int32_t(span)), span);
                BqVBar();
            }
            asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
            asc_set_mask_count(); asc_set_vector_mask(0, 384);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 0 * 1024), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 0),  4, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 1 * 1024), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 16), 4, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 2 * 1024), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 32), 4, 1, 0, 24, 0);
            asc_add_scalar(idxH + 512, idxH, static_cast<half>(512.0f), 512);
            asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
            asc_set_mask_count(); asc_set_vector_mask(0, 384);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 0 * 1024 + 512), (__ubuf__ uint16_t*)(rawH + 1536), (__ubuf__ uint16_t*)(pat + 0),  4, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 1 * 1024 + 512), (__ubuf__ uint16_t*)(rawH + 1536), (__ubuf__ uint16_t*)(pat + 16), 4, 1, 0, 24, 0);
            asc_reduce((__ubuf__ uint16_t*)(rawSoa + 2 * 1024 + 512), (__ubuf__ uint16_t*)(rawH + 1536), (__ubuf__ uint16_t*)(pat + 32), 4, 1, 0, 24, 0);
            BqVBar();
            asc_half2float(coords, rawSoa, N * 3);
            asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
        }
    }
    BqVBar();

    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);
    #pragma unroll
    for (uint32_t r = 0; r < Q; ++r) {
        const float nqx = -static_cast<float>(qraw[r * 3 + 0]);
        const float nqy = -static_cast<float>(qraw[r * 3 + 1]);
        const float nqz = -static_cast<float>(qraw[r * 3 + 2]);
        asc_add_scalar(P0 + r * N, coords + 0 * N, nqx, uint8_t(R), 1, 1, 8, 8);
        asc_add_scalar(P1 + r * N, coords + 1 * N, nqy, uint8_t(R), 1, 1, 8, 8);
        asc_add_scalar(P2 + r * N, coords + 2 * N, nqz, uint8_t(R), 1, 1, 8, 8);
    }
    BqVBar();
    constexpr uint8_t rep = uint8_t((Q * N) / 64);
    asc_mul(P0, P0, P0, rep, 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_fma(P0, P1, P1, rep, 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_fma(P0, P2, P2, rep, 1, 1, 1, 8, 8, 8);
    BqVBar();

    asc_lt_scalar(masks, P0, radius2, rep, 1, 1, 8, 8);
    asc_set_vector_mask(0, kMaskK);
    asc_duplicate(compactH, static_cast<half>(0.0f), uint8_t(Q), 1, uint16_t(N / 16));
    BqVBar();

    asc_set_mask_count();
    asc_set_vector_mask(0, N);
    asc_reduce((__ubuf__ uint16_t*)(compactH + 0 * N), (__ubuf__ uint16_t*)idxH, (__ubuf__ uint16_t*)(masks + 0 * MP), 1, 1, 0, 8, 8);
    asc_reduce((__ubuf__ uint16_t*)(compactH + 1 * N), (__ubuf__ uint16_t*)idxH, (__ubuf__ uint16_t*)(masks + 1 * MP), 1, 1, 0, 8, 8);
    BqVBar();

    // 3-stage half-index epilogue (ZERO int16->f32, ZERO VBRCB!)
    asc_gather(firstH, compactH, off, uint32_t(16 * Q));
    BqVBar();
    asc_set_mask_norm(); asc_set_vector_mask(0, kMaskK);
    asc_max(denseH, compactH, firstH, uint8_t(Q), 1, 1, 0, uint8_t(K / 16), uint8_t(N / 16), 1);
    BqVBar();
    asc_half2int32_rn(out, denseH, uint8_t(Q), 1, 1, uint16_t(K / 8), uint16_t(K / 16));
    BqSyncVMte3();
    asc_copy_ub2gm((__gm__ int32_t*)output + firstRow * K, out, Q * K * 4);
    asc_set_mask_norm(); asc_set_vector_mask(kMask64, kMask64);
}


// ============================================================================
// r53_champ: VA0..VA7 Ping-Pong + MTE2/Compute-Shadow Pre-loaded VNCHWCONV
// - Mode 4 (f32 & f16): Case4VnchwPP (single-DMA, qraw first, VA ping-pong)
// - Mode 3 & 5 (f32):   LeanDynTileVnchwPP (qraw first, VA ping-pong)
// - Mode 3 & 5 (f16):   existing VREDUCEV2 LeanDynTileV8 / LeanDynTile3PV8
// ============================================================================
__aicore__ inline void PreloadVnchw16AB(__ubuf__ half* rawH,
                                        __ubuf__ half* xDst,
                                        __ubuf__ half* yDst,
                                        __ubuf__ half* zDst) {
    uint64_t src[16], dst[16];
    #pragma unroll
    for (uint32_t r = 0; r < 16; ++r) src[r] = uint64_t(rawH + r * 48 + 0);
    dst[0]  = uint64_t(xDst + 0 * 16); dst[1]  = uint64_t(yDst + 0 * 16); dst[2]  = uint64_t(zDst + 0 * 16);
    dst[3]  = uint64_t(xDst + 1 * 16); dst[4]  = uint64_t(yDst + 1 * 16); dst[5]  = uint64_t(zDst + 1 * 16);
    dst[6]  = uint64_t(xDst + 2 * 16); dst[7]  = uint64_t(yDst + 2 * 16); dst[8]  = uint64_t(zDst + 2 * 16);
    dst[9]  = uint64_t(xDst + 3 * 16); dst[10] = uint64_t(yDst + 3 * 16); dst[11] = uint64_t(zDst + 3 * 16);
    dst[12] = uint64_t(xDst + 4 * 16); dst[13] = uint64_t(yDst + 4 * 16); dst[14] = uint64_t(zDst + 4 * 16);
    dst[15] = uint64_t(xDst + 5 * 16);
    set_va_reg_sb(VA2, src); set_va_reg_sb(VA3, &src[8]);
    set_va_reg_sb(VA0, dst); set_va_reg_sb(VA1, &dst[8]);

    #pragma unroll
    for (uint32_t r = 0; r < 16; ++r) src[r] = uint64_t(rawH + r * 48 + 16);
    dst[0]  = uint64_t(yDst + 5 * 16); dst[1]  = uint64_t(zDst + 5 * 16);
    dst[2]  = uint64_t(xDst + 6 * 16); dst[3]  = uint64_t(yDst + 6 * 16); dst[4]  = uint64_t(zDst + 6 * 16);
    dst[5]  = uint64_t(xDst + 7 * 16); dst[6]  = uint64_t(yDst + 7 * 16); dst[7]  = uint64_t(zDst + 7 * 16);
    dst[8]  = uint64_t(xDst + 8 * 16); dst[9]  = uint64_t(yDst + 8 * 16); dst[10] = uint64_t(zDst + 8 * 16);
    dst[11] = uint64_t(xDst + 9 * 16); dst[12] = uint64_t(yDst + 9 * 16); dst[13] = uint64_t(zDst + 9 * 16);
    dst[14] = uint64_t(xDst + 10 * 16); dst[15] = uint64_t(yDst + 10 * 16);
    set_va_reg_sb(VA6, src); set_va_reg_sb(VA7, &src[8]);
    set_va_reg_sb(VA4, dst); set_va_reg_sb(VA5, &dst[8]);
}

__aicore__ inline void PreloadVnchw16RestoreVA46(__ubuf__ half* dst, __ubuf__ half* src) {
    uint64_t invSrc[16], invDst[16];
    #pragma unroll
    for (uint32_t k = 0; k < 16; ++k) {
        invSrc[k] = uint64_t(src + k * 16);
        invDst[k] = uint64_t(dst + k * 16);
    }
    set_va_reg_sb(VA6, invSrc); set_va_reg_sb(VA7, &invSrc[8]);
    set_va_reg_sb(VA4, invDst); set_va_reg_sb(VA5, &invDst[8]);
}

__aicore__ inline void PreloadVnchwAB(__ubuf__ float* packed,
                                      __ubuf__ float* xDst,
                                      __ubuf__ float* yDst,
                                      __ubuf__ float* zDst) {
    uint64_t src[16], dst[16];
    #pragma unroll
    for (uint32_t r = 0; r < 16; ++r) src[r] = uint64_t(packed + r * 24 + 0);
    dst[0]  = uint64_t(xDst + 0 * 16 + 0); dst[1]  = uint64_t(xDst + 0 * 16 + 8);
    dst[2]  = uint64_t(yDst + 0 * 16 + 0); dst[3]  = uint64_t(yDst + 0 * 16 + 8);
    dst[4]  = uint64_t(zDst + 0 * 16 + 0); dst[5]  = uint64_t(zDst + 0 * 16 + 8);
    dst[6]  = uint64_t(xDst + 1 * 16 + 0); dst[7]  = uint64_t(xDst + 1 * 16 + 8);
    dst[8]  = uint64_t(yDst + 1 * 16 + 0); dst[9]  = uint64_t(yDst + 1 * 16 + 8);
    dst[10] = uint64_t(zDst + 1 * 16 + 0); dst[11] = uint64_t(zDst + 1 * 16 + 8);
    dst[12] = uint64_t(xDst + 2 * 16 + 0); dst[13] = uint64_t(xDst + 2 * 16 + 8);
    dst[14] = uint64_t(yDst + 2 * 16 + 0); dst[15] = uint64_t(yDst + 2 * 16 + 8);
    set_va_reg_sb(VA2, src); set_va_reg_sb(VA3, &src[8]);
    set_va_reg_sb(VA0, dst); set_va_reg_sb(VA1, &dst[8]);

    #pragma unroll
    for (uint32_t r = 0; r < 16; ++r) src[r] = uint64_t(packed + r * 24 + 8);
    dst[0]  = uint64_t(zDst + 2 * 16 + 0); dst[1]  = uint64_t(zDst + 2 * 16 + 8);
    dst[2]  = uint64_t(xDst + 3 * 16 + 0); dst[3]  = uint64_t(xDst + 3 * 16 + 8);
    dst[4]  = uint64_t(yDst + 3 * 16 + 0); dst[5]  = uint64_t(yDst + 3 * 16 + 8);
    dst[6]  = uint64_t(zDst + 3 * 16 + 0); dst[7]  = uint64_t(zDst + 3 * 16 + 8);
    dst[8]  = uint64_t(xDst + 4 * 16 + 0); dst[9]  = uint64_t(xDst + 4 * 16 + 8);
    dst[10] = uint64_t(yDst + 4 * 16 + 0); dst[11] = uint64_t(yDst + 4 * 16 + 8);
    dst[12] = uint64_t(zDst + 4 * 16 + 0); dst[13] = uint64_t(zDst + 4 * 16 + 8);
    dst[14] = uint64_t(xDst + 5 * 16 + 0); dst[15] = uint64_t(xDst + 5 * 16 + 8);
    set_va_reg_sb(VA6, src); set_va_reg_sb(VA7, &src[8]);
    set_va_reg_sb(VA4, dst); set_va_reg_sb(VA5, &dst[8]);
}

template <uint32_t CHUNKS>
__aicore__ inline void ExecVnchwABC(__ubuf__ float* packed,
                                    __ubuf__ float* xDst,
                                    __ubuf__ float* yDst,
                                    __ubuf__ float* zDst) {
    constexpr uint16_t dSt = (CHUNKS == 1) ? 0 : 16;
    constexpr uint16_t sSt = (CHUNKS == 1) ? 0 : 48;
    scatter_vnchwconv_b32(VA0, VA2, uint8_t(CHUNKS), dSt, sSt);
    scatter_vnchwconv_b32(VA4, VA6, uint8_t(CHUNKS), dSt, sSt);

    uint64_t src[16], dst[16];
    #pragma unroll
    for (uint32_t r = 0; r < 16; ++r) src[r] = uint64_t(packed + r * 24 + 16);
    dst[0]  = uint64_t(yDst + 5 * 16 + 0); dst[1]  = uint64_t(yDst + 5 * 16 + 8);
    dst[2]  = uint64_t(zDst + 5 * 16 + 0); dst[3]  = uint64_t(zDst + 5 * 16 + 8);
    dst[4]  = uint64_t(xDst + 6 * 16 + 0); dst[5]  = uint64_t(xDst + 6 * 16 + 8);
    dst[6]  = uint64_t(yDst + 6 * 16 + 0); dst[7]  = uint64_t(yDst + 6 * 16 + 8);
    dst[8]  = uint64_t(zDst + 6 * 16 + 0); dst[9]  = uint64_t(zDst + 6 * 16 + 8);
    dst[10] = uint64_t(xDst + 7 * 16 + 0); dst[11] = uint64_t(xDst + 7 * 16 + 8);
    dst[12] = uint64_t(yDst + 7 * 16 + 0); dst[13] = uint64_t(yDst + 7 * 16 + 8);
    dst[14] = uint64_t(zDst + 7 * 16 + 0); dst[15] = uint64_t(zDst + 7 * 16 + 8);
    set_va_reg_sb(VA2, src); set_va_reg_sb(VA3, &src[8]);
    set_va_reg_sb(VA0, dst); set_va_reg_sb(VA1, &dst[8]);
    scatter_vnchwconv_b32(VA0, VA2, uint8_t(CHUNKS), dSt, sSt);
}

__aicore__ inline void PreloadVnchwRestoreVA46(__ubuf__ float* dst, __ubuf__ float* src) {
    uint64_t invSrc[16], invDst[16];
    #pragma unroll
    for (uint32_t k = 0; k < 8; ++k) {
        invSrc[k]         = uint64_t(src + k * 16 + 0);
        invSrc[k + 8]     = uint64_t(src + k * 16 + 8);
        invDst[2 * k + 0] = uint64_t(dst + k * 8);
        invDst[2 * k + 1] = uint64_t(dst + (8 + k) * 8);
    }
    set_va_reg_sb(VA6, invSrc); set_va_reg_sb(VA7, &invSrc[8]);
    set_va_reg_sb(VA4, invDst); set_va_reg_sb(VA5, &invDst[8]);
}

template <class T>
__aicore__ inline void Case4VnchwPP(GM_ADDR xyz, GM_ADDR query, GM_ADDR output, float radius2) {
    constexpr bool isHalf = IsSameType<T, half>::value;
    constexpr uint32_t N = 1024, M = 8, K = 16, Q = 2;
    constexpr uint32_t R = N / 64, MP = N / 8;
    constexpr uint64_t kMask64 = ~0ull;
    constexpr uint64_t kMaskK = (uint64_t(1) << K) - 1;

    constexpr uint32_t kQraw     = 0;
    constexpr uint32_t kOut      = 512;              // 0 mod 512
    constexpr uint32_t kDenseH   = 768;              // 256 mod 512
    constexpr uint32_t kFirstH   = 1280;             // 256 mod 512
    constexpr uint32_t kIdxH     = 2048;             // 2048B -> 4096
    constexpr uint32_t kCoordX   = 4352;             // 256 mod 512 (zero conflict vs P0=0)
    constexpr uint32_t kCoordY   = 8704;             // 0 mod 512   (zero conflict vs P1=256)
    constexpr uint32_t kCoordZ   = 12800;            // 0 mod 512   (zero conflict vs P2=256)
    constexpr uint32_t kP0       = 32 * 1024;        // 0 mod 512
    constexpr uint32_t kP1       = 64 * 1024 + 256;  // 256 mod 512
    constexpr uint32_t kP2       = 96 * 1024 + 256;  // 256 mod 512

    __ubuf__ T* qrawBuf     = BQ_UB(T, kQraw);
    __ubuf__ int32_t* out   = BQ_UB(int32_t, kOut);
    __ubuf__ half* denseH   = BQ_UB(half, kDenseH);
    __ubuf__ half* firstH   = BQ_UB(half, kFirstH);
    __ubuf__ half* idxH     = BQ_UB(half, kIdxH);
    __ubuf__ float* coordX  = BQ_UB(float, kCoordX);
    __ubuf__ float* coordY  = BQ_UB(float, kCoordY);
    __ubuf__ float* coordZ  = BQ_UB(float, kCoordZ);
    __ubuf__ float* P0      = BQ_UB(float, kP0);
    __ubuf__ float* P1      = BQ_UB(float, kP1);
    __ubuf__ float* P2      = BQ_UB(float, kP2);
    __ubuf__ float* packed  = BQ_UB(float, kP0);
    __ubuf__ T* rawT        = isHalf ? BQ_UB(T, kP1) : BQ_UB(T, kP0);
    __ubuf__ half* rawH     = BQ_UB(half, kP1);
    __ubuf__ half* compactH = BQ_UB(half, kP0);
    __ubuf__ uint8_t* masks = BQ_UB(uint8_t, kP2);

    const uint64_t firstRow = uint64_t(GetBlockIdx()) * Q;
    asc_copy_gm2ub(rawT, (__gm__ T*)xyz, uint32_t(N * 3 * sizeof(T)));
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    __ubuf__ T* qraw = CopyQueryNoAlign<T, M * 3 * sizeof(T)>(qrawBuf, query, firstRow, Q);
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);

    __ubuf__ half* tmpH = BQ_UB(half, kP0);
    __ubuf__ half* soaH = BQ_UB(half, kP2);
    SeedIdxH(idxH);
    if constexpr (isHalf) {
        PreloadVnchw16AB(rawH, tmpH + 0 * N, tmpH + 1 * N, tmpH + 2 * N);
    } else {
        PreloadVnchwAB(packed, coordX, coordY, coordZ);
    }
    BqSyncSV();

    asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
    #pragma unroll
    for (uint32_t span = 16; span < 512; span *= 2) {
        asc_add_scalar(idxH + span, idxH, static_cast<half>(int32_t(span)), span);
        BqVBar();
    }

    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    if constexpr (isHalf) {
        scatter_vnchwconv_b16(VA0, VA2, 4, 16, 48);
        scatter_vnchwconv_b16(VA4, VA6, 4, 16, 48);
        asc_add_scalar(idxH + 512, idxH, static_cast<half>(512), 512);
        {
            uint64_t src[16], dst[16];
            __ubuf__ half* xDst = tmpH + 0 * N;
            __ubuf__ half* yDst = tmpH + 1 * N;
            __ubuf__ half* zDst = tmpH + 2 * N;
            #pragma unroll
            for (uint32_t r = 0; r < 16; ++r) src[r] = uint64_t(rawH + r * 48 + 32);
            dst[0]  = uint64_t(zDst + 10 * 16);
            dst[1]  = uint64_t(xDst + 11 * 16); dst[2]  = uint64_t(yDst + 11 * 16); dst[3]  = uint64_t(zDst + 11 * 16);
            dst[4]  = uint64_t(xDst + 12 * 16); dst[5]  = uint64_t(yDst + 12 * 16); dst[6]  = uint64_t(zDst + 12 * 16);
            dst[7]  = uint64_t(xDst + 13 * 16); dst[8]  = uint64_t(yDst + 13 * 16); dst[9]  = uint64_t(zDst + 13 * 16);
            dst[10] = uint64_t(xDst + 14 * 16); dst[11] = uint64_t(yDst + 14 * 16); dst[12] = uint64_t(zDst + 14 * 16);
            dst[13] = uint64_t(xDst + 15 * 16); dst[14] = uint64_t(yDst + 15 * 16); dst[15] = uint64_t(zDst + 15 * 16);
            set_va_reg_sb(VA2, src); set_va_reg_sb(VA3, &src[8]);
            set_va_reg_sb(VA0, dst); set_va_reg_sb(VA1, &dst[8]);
        }
        scatter_vnchwconv_b16(VA0, VA2, 4, 16, 48);
        PreloadVnchw16RestoreVA46(soaH, tmpH);
        BqVBar();
        scatter_vnchwconv_b16(VA4, VA6, 12, 16, 16);
        BqVBar();
        asc_half2float(coordX, soaH + 0 * N, N);
        asc_half2float(coordY, soaH + 1 * N, N);
        asc_half2float(coordZ, soaH + 2 * N, N);
        BqVBar();
    } else {
        scatter_vnchwconv_b32(VA0, VA2, 8, 16, 48);
        scatter_vnchwconv_b32(VA4, VA6, 8, 16, 48);
        asc_add_scalar(idxH + 512, idxH, static_cast<half>(512), 512);
        {
            uint64_t src[16], dst[16];
            #pragma unroll
            for (uint32_t r = 0; r < 16; ++r) src[r] = uint64_t(packed + r * 24 + 16);
            dst[0]  = uint64_t(coordY + 5 * 16 + 0); dst[1]  = uint64_t(coordY + 5 * 16 + 8);
            dst[2]  = uint64_t(coordZ + 5 * 16 + 0); dst[3]  = uint64_t(coordZ + 5 * 16 + 8);
            dst[4]  = uint64_t(coordX + 6 * 16 + 0); dst[5]  = uint64_t(coordX + 6 * 16 + 8);
            dst[6]  = uint64_t(coordY + 6 * 16 + 0); dst[7]  = uint64_t(coordY + 6 * 16 + 8);
            dst[8]  = uint64_t(coordZ + 6 * 16 + 0); dst[9]  = uint64_t(coordZ + 6 * 16 + 8);
            dst[10] = uint64_t(coordX + 7 * 16 + 0); dst[11] = uint64_t(coordX + 7 * 16 + 8);
            dst[12] = uint64_t(coordY + 7 * 16 + 0); dst[13] = uint64_t(coordY + 7 * 16 + 8);
            dst[14] = uint64_t(coordZ + 7 * 16 + 0); dst[15] = uint64_t(coordZ + 7 * 16 + 8);
            set_va_reg_sb(VA2, src); set_va_reg_sb(VA3, &src[8]);
            set_va_reg_sb(VA0, dst); set_va_reg_sb(VA1, &dst[8]);
        }
        scatter_vnchwconv_b32(VA0, VA2, 8, 16, 48);
        PreloadVnchwRestoreVA46(P1, P0);
        BqVBar();
    }

    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);
    asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
    #pragma unroll
    for (uint32_t r = 0; r < Q; ++r) {
        const float nqx = -static_cast<float>(qraw[r * 3 + 0]);
        const float nqy = -static_cast<float>(qraw[r * 3 + 1]);
        const float nqz = -static_cast<float>(qraw[r * 3 + 2]);
        asc_add_scalar(P0 + r * N, coordX, nqx, uint8_t(R), 1, 1, 8, 8);
        asc_add_scalar(P1 + r * N, coordY, nqy, uint8_t(R), 1, 1, 8, 8);
        asc_add_scalar(P2 + r * N, coordZ, nqz, uint8_t(R), 1, 1, 8, 8);
    }
    BqVBar();
    constexpr uint8_t rep = uint8_t((Q * N) / 64);
    asc_mul(P0, P0, P0, rep, 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_fma(P0, P1, P1, rep, 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_fma(P0, P2, P2, rep, 1, 1, 1, 8, 8, 8);
    BqVBar();

    if constexpr (!isHalf) {
        scatter_vnchwconv_b32(VA4, VA6, 16, 16, 16);
        BqVBar();
        asc_lt_scalar(masks, P1, radius2, rep, 1, 1, 8, 8);
    } else {
        asc_lt_scalar(masks, P0, radius2, rep, 1, 1, 8, 8);
    }
    asc_set_vector_mask(0, kMaskK);
    asc_duplicate(compactH, static_cast<half>(0.0f), uint8_t(Q), 1, uint16_t(N / 16));
    BqVBar();

    asc_set_mask_count(); asc_set_vector_mask(0, N);
    asc_reduce((__ubuf__ uint16_t*)(compactH + 0 * N), (__ubuf__ uint16_t*)idxH, (__ubuf__ uint16_t*)(masks + 0 * MP), 1, 1, 0, 8, 8);
    asc_reduce((__ubuf__ uint16_t*)(compactH + 1 * N), (__ubuf__ uint16_t*)idxH, (__ubuf__ uint16_t*)(masks + 1 * MP), 1, 1, 0, 8, 8);
    BqVBar();

    asc_set_mask_norm(); asc_set_vector_mask(0, kMaskK);
    asc_brcb((__ubuf__ uint16_t*)(firstH + 0),   (__ubuf__ uint16_t*)(compactH + 0 * N), 1, 8, 1);
    asc_brcb((__ubuf__ uint16_t*)(firstH + 128), (__ubuf__ uint16_t*)(compactH + 1 * N), 1, 8, 1);
    BqVBar();
    asc_max(denseH, compactH, firstH, uint8_t(Q), 1, 1, 0, uint8_t(K / 16), uint8_t(N / 16), 8);
    BqVBar();
    asc_set_vector_mask(0, 0xFFFFFFFFULL);
    asc_half2int32_rn(out, denseH, 1, 1, 1, 4, 2);
    BqSyncVMte3();
    asc_copy_ub2gm((__gm__ int32_t*)output + firstRow * K, out, Q * K * 4);
    asc_set_mask_norm(); asc_set_vector_mask(kMask64, kMask64);
}

// ============================================================================
// r72_final: Mode 5 Unrolled + VNCHWCONV (f32 & f16) + Zero-Conflict Compaction + BRCB(u16)
// ============================================================================
template <class T, uint32_t N, uint32_t M, uint32_t K, uint32_t QMAX>
__aicore__ inline void Mode5Champ(GM_ADDR xyz, GM_ADDR query, GM_ADDR output, float radius2) {
    constexpr bool isHalf = IsSameType<T, half>::value;
    constexpr uint32_t R = N / 64, MP = N / 8, CHUNKS = N / 128;
    constexpr uint32_t minRows = (QMAX == 13) ? 10 : ((QMAX == 7) ? 5 : QMAX);
    constexpr uint64_t kMask64 = ~0ull;
    constexpr uint64_t kMaskK = (K == 64) ? ~0ull : ((uint64_t(1) << K) - 1);
    constexpr uint32_t QCOPYB = ROUND32(QMAX * 3 * sizeof(T));

    constexpr uint32_t kQraw    = 0;
    constexpr uint32_t kNqf     = ROUND32(kQraw + QCOPYB);
    constexpr uint32_t kNqfB    = isHalf ? ROUND32((QCOPYB / 2u) * 4u) : 0u;
    constexpr uint32_t kOut     = 512u;              // (0, 512), up to 4096B -> 4608
    constexpr uint32_t kDenseH  = 4672u;             // (64), up to 2048B -> 6720
    constexpr uint32_t kFirstH  = 7168u;             // (0), up to 4096B -> 11264
    constexpr uint32_t kIdx     = 11264u;            // (0), 2048B -> 13312
    constexpr uint32_t kMasks   = 13376u;            // (64), up to 2048B -> 15424
    constexpr uint32_t kCoords  = 15616u;            // (256), 12288B -> 27904
    constexpr uint32_t kP1      = 32u * 1024u + 256u;// (256), up to 32768B -> 65792
    constexpr uint32_t kP0      = 64u * 1024u + 512u;// (0), up to 65536B -> 131584
    constexpr uint32_t kTmpTri  = 128u * 1024u + 512u;// (0), 12288B -> 143872
    constexpr uint32_t kRawH    = 144u * 1024u;      // (0)
    static_assert(kNqf + kNqfB <= kOut && kCoords + N * 12 <= kP1 && kP1 + QMAX * N * 2 <= kP0 && kP0 + QMAX * N * 4 <= kTmpTri && kRawH + N * 6 <= 184 * 1024, "Mode5Champ UB");

    __ubuf__ T* qrawBuf        = BQ_UB(T, kQraw);
    __ubuf__ float* nqfBuf     = BQ_UB(float, kNqf);
    __ubuf__ int32_t* out      = BQ_UB(int32_t, kOut);
    __ubuf__ half* denseH      = BQ_UB(half, kDenseH);
    __ubuf__ half* firstH      = BQ_UB(half, kFirstH);
    __ubuf__ half* idxH        = BQ_UB(half, kIdx);
    __ubuf__ uint8_t* masks    = BQ_UB(uint8_t, kMasks);
    __ubuf__ float* coords     = BQ_UB(float, kCoords);
    __ubuf__ float* P0         = BQ_UB(float, kP0);
    __ubuf__ float* P1         = BQ_UB(float, kP1);
    __ubuf__ float* packed     = BQ_UB(float, kP1);
    __ubuf__ float* tmpTri     = BQ_UB(float, kTmpTri);
    __ubuf__ half* rawH        = BQ_UB(half, kRawH);
    __ubuf__ int16_t* compact16= BQ_UB(int16_t, kP1);

    const bool is24 = (uint32_t(GetBlockNum()) == 24u);
    const uint32_t bid = uint32_t(GetBlockIdx());
    const uint32_t batch = bid & 1u;
    const uint32_t lb = bid >> 1;
    const uint32_t baseQ = is24 ? (M / 12u) : (M / 10u);
    const uint32_t rem   = is24 ? (M % 12u) : (M % 10u);
    const uint32_t Q = baseQ + (lb < rem ? 1u : 0u);
    const uint64_t firstRow = uint64_t(batch) * M + uint64_t(lb) * baseQ + (lb < rem ? lb : rem);

    __gm__ T* xyzSrc = (__gm__ T*)xyz + uint64_t(batch) * N * 3;
    __ubuf__ T* xyzDst = isHalf ? (__ubuf__ T*)rawH : (__ubuf__ T*)packed;
    const uint32_t qCopyB = ROUND32(Q * 3u * uint32_t(sizeof(T)));
    const uint64_t byteOff = firstRow * 3u * uint64_t(sizeof(T));
    const uint64_t totalQBytes = 2ULL * M * 3u * sizeof(T);
    const uint64_t srcOff = (byteOff + qCopyB <= totalQBytes) ? byteOff : (totalQBytes - qCopyB);
    const uint32_t qDelta = uint32_t((byteOff - srcOff) / sizeof(T));
    if constexpr (isHalf) {
        asc_copy_gm2ub(qrawBuf, (__gm__ uint8_t*)query + srcOff, qCopyB);
        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
        asc_copy_gm2ub(xyzDst, xyzSrc, uint32_t(N * 3 * sizeof(T)));
        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    } else {
        asc_copy_gm2ub(xyzDst, xyzSrc, uint32_t(N * 3 * sizeof(T)));
        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
        asc_copy_gm2ub(qrawBuf, (__gm__ uint8_t*)query + srcOff, qCopyB);
        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);
    }
    __ubuf__ T* qraw = qrawBuf + qDelta;

    constexpr uint32_t CHUNKS16 = N / 256;
    __ubuf__ half* tmpTriH = (__ubuf__ half*)P1;
    __ubuf__ half* soaH    = (__ubuf__ half*)P0;
    SeedIdxH(idxH);
    if constexpr (isHalf) {
        PreloadVnchw16AB(rawH, tmpTriH + 0 * N, tmpTriH + 1 * N, tmpTriH + 2 * N);
    } else {
        PreloadVnchwAB(packed, tmpTri + 0 * N, tmpTri + 1 * N, tmpTri + 2 * N);
    }
    BqSyncSV();

    asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
    #pragma unroll
    for (uint32_t span = 16; span < (N / 2); span *= 2) {
        asc_add_scalar(idxH + span, idxH, static_cast<half>(int32_t(span)), span);
        BqVBar();
    }
    if constexpr (isHalf) {
        asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
        asc_half2float(nqfBuf, (__ubuf__ half*)qrawBuf, qCopyB / 2u);
        asc_sync_notify(pipe_t::PIPE_V, pipe_t::PIPE_S, event_t::EVENT_ID4);
    }

    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    if constexpr (isHalf) {
        scatter_vnchwconv_b16(VA0, VA2, uint8_t(CHUNKS16), 16, 48);
        scatter_vnchwconv_b16(VA4, VA6, uint8_t(CHUNKS16), 16, 48);
        asc_add_scalar(idxH + N / 2, idxH, static_cast<half>(int32_t(N / 2)), N / 2);
        {
            uint64_t src[16], dst[16];
            __ubuf__ half* xDst = tmpTriH + 0 * N;
            __ubuf__ half* yDst = tmpTriH + 1 * N;
            __ubuf__ half* zDst = tmpTriH + 2 * N;
            #pragma unroll
            for (uint32_t r = 0; r < 16; ++r) src[r] = uint64_t(rawH + r * 48 + 32);
            dst[0]  = uint64_t(zDst + 10 * 16);
            dst[1]  = uint64_t(xDst + 11 * 16); dst[2]  = uint64_t(yDst + 11 * 16); dst[3]  = uint64_t(zDst + 11 * 16);
            dst[4]  = uint64_t(xDst + 12 * 16); dst[5]  = uint64_t(yDst + 12 * 16); dst[6]  = uint64_t(zDst + 12 * 16);
            dst[7]  = uint64_t(xDst + 13 * 16); dst[8]  = uint64_t(yDst + 13 * 16); dst[9]  = uint64_t(zDst + 13 * 16);
            dst[10] = uint64_t(xDst + 14 * 16); dst[11] = uint64_t(yDst + 14 * 16); dst[12] = uint64_t(zDst + 14 * 16);
            dst[13] = uint64_t(xDst + 15 * 16); dst[14] = uint64_t(yDst + 15 * 16); dst[15] = uint64_t(zDst + 15 * 16);
            set_va_reg_sb(VA2, src); set_va_reg_sb(VA3, &src[8]);
            set_va_reg_sb(VA0, dst); set_va_reg_sb(VA1, &dst[8]);
        }
        scatter_vnchwconv_b16(VA0, VA2, uint8_t(CHUNKS16), 16, 48);
        PreloadVnchw16RestoreVA46(soaH, tmpTriH);
        BqVBar();
        scatter_vnchwconv_b16(VA4, VA6, uint8_t(3 * CHUNKS16), 16, 16);
        BqVBar();
        asc_half2float(coords, soaH, N * 3);
        BqVBar();
    } else {
        scatter_vnchwconv_b32(VA0, VA2, uint8_t(CHUNKS), 16, 48);
        scatter_vnchwconv_b32(VA4, VA6, uint8_t(CHUNKS), 16, 48);
        asc_add_scalar(idxH + N / 2, idxH, static_cast<half>(int32_t(N / 2)), N / 2);
        {
            uint64_t src[16], dst[16];
            __ubuf__ float* xDst = tmpTri + 0 * N;
            __ubuf__ float* yDst = tmpTri + 1 * N;
            __ubuf__ float* zDst = tmpTri + 2 * N;
            #pragma unroll
            for (uint32_t r = 0; r < 16; ++r) src[r] = uint64_t(packed + r * 24 + 16);
            dst[0]  = uint64_t(yDst + 5 * 16 + 0); dst[1]  = uint64_t(yDst + 5 * 16 + 8);
            dst[2]  = uint64_t(zDst + 5 * 16 + 0); dst[3]  = uint64_t(zDst + 5 * 16 + 8);
            dst[4]  = uint64_t(xDst + 6 * 16 + 0); dst[5]  = uint64_t(xDst + 6 * 16 + 8);
            dst[6]  = uint64_t(yDst + 6 * 16 + 0); dst[7]  = uint64_t(yDst + 6 * 16 + 8);
            dst[8]  = uint64_t(zDst + 6 * 16 + 0); dst[9]  = uint64_t(zDst + 6 * 16 + 8);
            dst[10] = uint64_t(xDst + 7 * 16 + 0); dst[11] = uint64_t(xDst + 7 * 16 + 8);
            dst[12] = uint64_t(yDst + 7 * 16 + 0); dst[13] = uint64_t(yDst + 7 * 16 + 8);
            dst[14] = uint64_t(zDst + 7 * 16 + 0); dst[15] = uint64_t(zDst + 7 * 16 + 8);
            set_va_reg_sb(VA2, src); set_va_reg_sb(VA3, &src[8]);
            set_va_reg_sb(VA0, dst); set_va_reg_sb(VA1, &dst[8]);
        }
        scatter_vnchwconv_b32(VA0, VA2, uint8_t(CHUNKS), 16, 48);
        PreloadVnchwRestoreVA46(coords, tmpTri);
        BqVBar();
        scatter_vnchwconv_b32(VA4, VA6, uint8_t(3 * CHUNKS), 16, 16);
        BqVBar();
    }

    if constexpr (isHalf) {
        BqFastExpandedMask<float, N, QMAX, true>(coords, nqfBuf + qDelta, P0, P1, masks, compact16, Q, radius2);
    } else {
        BqFastExpandedMask<float, N, QMAX, false>(coords, qraw, P0, P1, masks, compact16, Q, radius2);
    }
    BqVBar();

    asc_set_mask_count(); asc_set_vector_mask(0, N);
    #pragma unroll
    for (uint32_t r = 0; r < QMAX; ++r) {
        if (r >= minRows && r >= Q) break;
        asc_reduce((__ubuf__ uint16_t*)(compact16 + r * N), (__ubuf__ uint16_t*)idxH,
                   (__ubuf__ uint16_t*)(masks + r * MP), 1, 1, 0, 8, 8);
    }
    BqVBar();
    asc_set_mask_norm(); asc_set_vector_mask(0, kMaskK);
    __ubuf__ half* compactH = (__ubuf__ half*)compact16;
    #pragma unroll
    for (uint32_t r = 0; r < QMAX; ++r) {
        if (r >= minRows && r >= Q) break;
        asc_brcb((__ubuf__ uint16_t*)(firstH + r * 128), (__ubuf__ uint16_t*)(compactH + r * N), 1, 8, 1);
    }
    BqVBar();
    asc_max(denseH, compactH, firstH, uint8_t(Q), 1, 1, 0, uint8_t(K / 16), uint8_t(N / 16), 8);
    BqVBar();
    asc_half2int32_rn(out, denseH, uint8_t(Q), 1, 1, uint16_t(K / 8), uint16_t(K / 16));
    BqSyncVMte3();
    asc_copy_ub2gm((__gm__ void*)((__gm__ int32_t*)output + firstRow * K), (__ubuf__ void*)out, Q * K * 4);
    asc_set_mask_norm(); asc_set_vector_mask(kMask64, kMask64);
}


template <uint32_t N, uint32_t M, uint32_t K, uint32_t QMAX>
__aicore__ inline void LeanDynTileVnchwPP_C3_F32(GM_ADDR xyz, GM_ADDR query, GM_ADDR output, float radius2) {
    constexpr uint32_t R = N / 64, MP = N / 8, CHUNKS = N / 128;
    constexpr uint32_t minRows = (QMAX == 13) ? 10 : ((QMAX == 7) ? 5 : QMAX);
    constexpr uint64_t kMask64 = ~0ull;
    constexpr uint64_t kMaskK = (K == 64) ? ~0ull : ((uint64_t(1) << K) - 1);

    constexpr uint32_t kQraw    = 0;
    constexpr uint32_t kOut     = 256;
    constexpr uint32_t kTmpF    = ROUND256(kOut + QMAX * K * 4);
    constexpr uint32_t kRowOut  = ROUND256(kTmpF + QMAX * K * 4);
    constexpr uint32_t kFirstB  = kRowOut + 256;
    constexpr uint32_t kIdx     = ROUND256(kFirstB + ROUND8(QMAX) * 32);
    constexpr uint32_t kMasks   = ROUND256(kIdx + N * 2);
    constexpr uint32_t kCoords  = ((kMasks + QMAX * MP + 511u) / 512u) * 512u + 256u;
    constexpr uint32_t kP1      = 32u * 1024u + 256u;
    constexpr uint32_t kP0      = 64u * 1024u;
    constexpr uint32_t kP2      = 128u * 1024u + 256u;
    static_assert(kCoords + N * 12 <= kP1 && kP1 + QMAX * N * 2 <= kP0 && kP0 + QMAX * N * 4 <= kP2 && kP2 + QMAX * N * 4 <= 184 * 1024, "UB");

    __ubuf__ float* qrawBuf    = BQ_UB(float, kQraw);
    __ubuf__ int32_t* out      = BQ_UB(int32_t, kOut);
    __ubuf__ uint32_t* off     = BQ_UB(uint32_t, kTmpF);
    __ubuf__ half* denseH      = BQ_UB(half, kTmpF);
    __ubuf__ uint32_t* rowWords= BQ_UB(uint32_t, kRowOut);
    __ubuf__ half* firstH      = BQ_UB(half, kFirstB);
    __ubuf__ half* idxH        = BQ_UB(half, kIdx);
    __ubuf__ uint8_t* masks    = BQ_UB(uint8_t, kMasks);
    __ubuf__ float* coords     = BQ_UB(float, kCoords);
    __ubuf__ float* P0         = BQ_UB(float, kP0);
    __ubuf__ float* P1         = BQ_UB(float, kP1);
    __ubuf__ float* P2         = BQ_UB(float, kP2);
    __ubuf__ float* packed     = BQ_UB(float, kP0);
    __ubuf__ int16_t* compact16= BQ_UB(int16_t, kP1);

    const bool is24 = (uint32_t(GetBlockNum()) == 24u);
    const uint32_t bpb = is24 ? 12u : 10u;
    const uint32_t bid = uint32_t(GetBlockIdx());
    const uint32_t batch = (bid >= bpb) ? 1u : 0u;
    const uint32_t lb = bid - batch * bpb;
    const uint32_t baseQ = is24 ? (M / 12u) : (M / 10u);
    const uint32_t rem = is24 ? (M % 12u) : (M % 10u);
    const uint32_t Q = baseQ + (lb < rem ? 1u : 0u);
    const uint64_t firstRow = uint64_t(batch) * M + uint64_t(lb) * baseQ + (lb < rem ? lb : rem);

    __ubuf__ float* qraw = CopyQueryNoAlign<float, 2 * M * 3 * sizeof(float)>(qrawBuf, query, firstRow, Q);
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);
    asc_copy_gm2ub(packed, (__gm__ float*)xyz + uint64_t(batch) * N * 3, uint32_t(N * 3 * sizeof(float)));
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);

    SeedIdxH(idxH);
    SeedHalfRowWords<N * 2, QMAX>(rowWords);
    PreloadVnchwAB(packed, coords + 0 * N, coords + 1 * N, coords + 2 * N);
    BqSyncSV();

    asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
    asc_brcb(off, rowWords, 1, 8, uint8_t((QMAX * 2 + 7) / 8));
    #pragma unroll
    for (uint32_t span = 16; span < N; span *= 2) {
        asc_add_scalar(idxH + span, idxH, static_cast<half>(int32_t(span)), span);
        BqVBar();
    }

    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    ExecVnchwABC<CHUNKS>(packed, coords + 0 * N, coords + 1 * N, coords + 2 * N);
    BqVBar();

    asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
    asc_mul(P0, coords, coords, uint8_t(R), 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_fma(P0, coords + N, coords + N, uint8_t(R), 1, 1, 1, 8, 8, 8);
    PreloadVnchwRestoreVA46(P2, P0);
    BqVBar();
    asc_fma(P0, coords + 2 * N, coords + 2 * N, uint8_t(R), 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_add_scalar(P1, P0, -radius2, uint8_t(R), 1, 1, 8, 8);
    BqVBar();

    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);
    #pragma unroll
    for (uint32_t row = 0; row < QMAX; ++row) {
        if (row >= minRows && row >= Q) break;
        const float x = qraw[3 * row];
        const float y = qraw[3 * row + 1];
        const float z = qraw[3 * row + 2];
        const float norm = (x * x + y * y) + z * z;
        asc_add_scalar(P0 + row * N, P1, norm, uint8_t(R), 1, 1, 8, 8);
    }
    BqVBar();
    #pragma unroll
    for (uint32_t dim = 0; dim < 3; ++dim) {
        #pragma unroll
        for (uint32_t row = 0; row < QMAX; ++row) {
            if (row >= minRows && row >= Q) break;
            const float coeff = -2.0f * qraw[3 * row + dim];
            asc_axpy(P0 + row * N, coords + dim * N, coeff, uint8_t(R), 1, 1, 8, 8);
        }
        BqVBar();
    }

    scatter_vnchwconv_b32(VA4, VA6, uint8_t(Q * CHUNKS), 16, 16);
    BqVBar();

    const uint8_t tileRepeats = uint8_t(Q * R);
    asc_lt_scalar(masks, P2, 0.0f, tileRepeats, 1, 1, 8, 8);
    asc_duplicate(compact16, int16_t(0), uint8_t(Q), 1, uint16_t(N / 16));
    BqVBar();

    asc_set_mask_count();
    asc_set_vector_mask(0, N);
    #pragma unroll
    for (uint32_t r = 0; r < QMAX; ++r) {
        if (r >= minRows && r >= Q) break;
        asc_reduce((__ubuf__ uint16_t*)(compact16 + r * N), (__ubuf__ uint16_t*)idxH,
                   (__ubuf__ uint16_t*)(masks + r * MP), 1, 1, 0, 8, 8);
    }
    BqVBar();
    __ubuf__ half* compactH = (__ubuf__ half*)compact16;
    asc_gather(firstH, compactH, off, uint32_t(16 * Q));
    BqVBar();
    asc_set_mask_norm(); asc_set_vector_mask(0, kMaskK);
    asc_max(denseH, compactH, firstH, uint8_t(Q), 1, 1, 0, uint8_t(K / 16), uint8_t(N / 16), 1);
    BqVBar();
    asc_half2int32_rn(out, denseH, uint8_t(Q), 1, 1, uint16_t(K / 8), uint16_t(K / 16));
    BqSyncVMte3();
    asc_copy_ub2gm((__gm__ void*)((__gm__ int32_t*)output + firstRow * K), (__ubuf__ void*)out, Q * K * 4);
    asc_set_mask_norm(); asc_set_vector_mask(kMask64, kMask64);
}



// ============================================================================
// r86a: Mode9Full2048<T> — Single-pass full N=2048 pure PIPE_V (ZERO suffix, ZERO V->S stall!)
//   - 20 blocks (B4: Q=6..7) / 24 blocks (B1: Q=5..6)
//   - VNCHWCONV (32-bit f32 / 16-bit f16) + 0%-bank-conflict BqFastExpandedMask
//   - 0..2047 is 100% exact in half -> pure VREDUCEV2 + VBRCB + VMAX + half2int32!
// ============================================================================
template <class T>
__aicore__ inline void Mode9Full2048(GM_ADDR xyz, GM_ADDR query, GM_ADDR output, float radius2) {
    constexpr bool isHalf = IsSameType<T, half>::value;
    constexpr uint32_t N = 2048u, M = 128u, K = 16u, QMAX = 7u, MP = N / 8u;
    constexpr uint32_t CHUNKS = N / 128u, CHUNKS16 = N / 256u;
    constexpr uint32_t minRows = 5u;
    constexpr uint64_t kMask64 = ~0ull;
    constexpr uint64_t kMaskK = (uint64_t(1) << K) - 1u;

    constexpr uint32_t kQraw   = 0u;       // 256 B
    constexpr uint32_t kNqf    = 256u;     // 256 B
    constexpr uint32_t kOut    = 512u;     // 512 B (7*16*4 = 448B)
    constexpr uint32_t kDenseH = 1024u;    // 256 B (7*16*2 = 224B)
    constexpr uint32_t kFirstH = 1536u;    // 2048 B (7*128*2 = 1792B, 0 mod 512)
    constexpr uint32_t kIdxH   = 3584u;    // 4096 B (2048*2, 0 mod 512)
    constexpr uint32_t kMasks  = 7680u;    // 2048 B (7*256 = 1792B, 0 mod 512)
    constexpr uint32_t kCoords = 9984u;    // 24576 B (256 mod 512 -> 0% bank conflict vs kP0 0 mod 512!)
    constexpr uint32_t kP1     = 35072u;   // 28672 B (256 mod 512: tmpTri 24KB / tmpTriH 12KB / compact16 28KB / work 8KB)
    constexpr uint32_t kP0     = 64000u;   // 57344 B (0 mod 512: distance 56KB / packed 24KB / rawH 12KB / soaH 12KB; ends 121344B)
    static_assert(kCoords + N * 12u <= kP1 && kP1 + QMAX * N * 2u <= kP0 && kP0 + QMAX * N * 4u <= 184u * 1024u, "M9F UB");

    __ubuf__ T* qrawBuf        = BQ_UB(T, kQraw);
    __ubuf__ float* nqfBuf     = BQ_UB(float, kNqf);
    __ubuf__ int32_t* out      = BQ_UB(int32_t, kOut);
    __ubuf__ half* denseH      = BQ_UB(half, kDenseH);
    __ubuf__ half* firstH      = BQ_UB(half, kFirstH);
    __ubuf__ half* idxH        = BQ_UB(half, kIdxH);
    __ubuf__ uint8_t* masks    = BQ_UB(uint8_t, kMasks);
    __ubuf__ float* coords     = BQ_UB(float, kCoords);
    __ubuf__ float* P1         = BQ_UB(float, kP1);
    __ubuf__ float* P0         = BQ_UB(float, kP0);
    __ubuf__ T* rawT           = BQ_UB(T, kP0);
    __ubuf__ float* packed     = BQ_UB(float, kP0);
    __ubuf__ half* rawH        = BQ_UB(half, kP0);
    __ubuf__ float* tmpTri     = BQ_UB(float, kP1);
    __ubuf__ half* tmpTriH     = BQ_UB(half, kP1);
    __ubuf__ half* soaH        = BQ_UB(half, kP0);
    __ubuf__ int16_t* compact16 = BQ_UB(int16_t, kP1);

    const uint32_t blkNum = uint32_t(GetBlockNum());
    const uint32_t bid = uint32_t(GetBlockIdx());
    const uint32_t baseQ = (blkNum == 24u) ? 5u : 6u;
    const uint32_t Q = baseQ + (bid < 8u ? 1u : 0u);
    const uint32_t firstRow = bid * baseQ + (bid < 8u ? bid : 8u);

    asc_copy_gm2ub(rawT, (__gm__ T*)xyz, uint32_t(N * 3u * sizeof(T)));
    asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);

    const uint32_t qCopyB = ROUND32(Q * 3u * uint32_t(sizeof(T)));
    const uint32_t byteOff = firstRow * 3u * uint32_t(sizeof(T));
    constexpr uint32_t totalQBytes = M * 3u * uint32_t(sizeof(T));
    const uint32_t srcOff = (byteOff + qCopyB <= totalQBytes) ? byteOff : (totalQBytes - qCopyB);
    const uint32_t qDelta = (byteOff - srcOff) / uint32_t(sizeof(T));
    asc_copy_gm2ub(qrawBuf, (__gm__ uint8_t*)query + srcOff, qCopyB);
    __ubuf__ T* qraw = qrawBuf + qDelta;
    if constexpr (isHalf) asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
    else asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);

    SeedIdxH(idxH);
    if constexpr (isHalf) {
        PreloadVnchw16AB(rawH, tmpTriH + 0 * N, tmpTriH + 1 * N, tmpTriH + 2 * N);
    } else {
        PreloadVnchwAB(packed, tmpTri + 0 * N, tmpTri + 1 * N, tmpTri + 2 * N);
    }
    BqSyncSV();

    asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
    #pragma unroll
    for (uint32_t span = 16u; span < (N / 2u); span *= 2u) {
        asc_add_scalar(idxH + span, idxH, static_cast<half>(int32_t(span)), span);
        BqVBar();
    }

    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    if constexpr (isHalf) {
        scatter_vnchwconv_b16(VA0, VA2, uint8_t(CHUNKS16), 16, 48);
        scatter_vnchwconv_b16(VA4, VA6, uint8_t(CHUNKS16), 16, 48);
        asc_add_scalar(idxH + N / 2u, idxH, static_cast<half>(int32_t(N / 2u)), N / 2u);
        {
            uint64_t src[16], dst[16];
            __ubuf__ half* xDst = tmpTriH + 0 * N;
            __ubuf__ half* yDst = tmpTriH + 1 * N;
            __ubuf__ half* zDst = tmpTriH + 2 * N;
            #pragma unroll
            for (uint32_t r = 0; r < 16; ++r) src[r] = uint64_t(rawH + r * 48 + 32);
            dst[0]  = uint64_t(zDst + 10 * 16);
            dst[1]  = uint64_t(xDst + 11 * 16); dst[2]  = uint64_t(yDst + 11 * 16); dst[3]  = uint64_t(zDst + 11 * 16);
            dst[4]  = uint64_t(xDst + 12 * 16); dst[5]  = uint64_t(yDst + 12 * 16); dst[6]  = uint64_t(zDst + 12 * 16);
            dst[7]  = uint64_t(xDst + 13 * 16); dst[8]  = uint64_t(yDst + 13 * 16); dst[9]  = uint64_t(zDst + 13 * 16);
            dst[10] = uint64_t(xDst + 14 * 16); dst[11] = uint64_t(yDst + 14 * 16); dst[12] = uint64_t(zDst + 14 * 16);
            dst[13] = uint64_t(xDst + 15 * 16); dst[14] = uint64_t(yDst + 15 * 16); dst[15] = uint64_t(zDst + 15 * 16);
            set_va_reg_sb(VA2, src); set_va_reg_sb(VA3, &src[8]);
            set_va_reg_sb(VA0, dst); set_va_reg_sb(VA1, &dst[8]);
        }
        scatter_vnchwconv_b16(VA0, VA2, uint8_t(CHUNKS16), 16, 48);
        PreloadVnchw16RestoreVA46(soaH, tmpTriH);
        BqVBar();
        scatter_vnchwconv_b16(VA4, VA6, uint8_t(3 * CHUNKS16), 16, 16);
        asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
        asc_half2float(nqfBuf, (__ubuf__ half*)qrawBuf, qCopyB / 2u);
        asc_sync_notify(pipe_t::PIPE_V, pipe_t::PIPE_S, event_t::EVENT_ID4);
        BqVBar();
        asc_half2float(coords, soaH, N * 3u);
        BqVBar();
    } else {
        scatter_vnchwconv_b32(VA0, VA2, uint8_t(CHUNKS), 16, 48);
        scatter_vnchwconv_b32(VA4, VA6, uint8_t(CHUNKS), 16, 48);
        asc_add_scalar(idxH + N / 2u, idxH, static_cast<half>(int32_t(N / 2u)), N / 2u);
        {
            uint64_t src[16], dst[16];
            __ubuf__ float* xDst = tmpTri + 0 * N;
            __ubuf__ float* yDst = tmpTri + 1 * N;
            __ubuf__ float* zDst = tmpTri + 2 * N;
            #pragma unroll
            for (uint32_t r = 0; r < 16; ++r) src[r] = uint64_t(packed + r * 24 + 16);
            dst[0]  = uint64_t(yDst + 5 * 16 + 0); dst[1]  = uint64_t(yDst + 5 * 16 + 8);
            dst[2]  = uint64_t(zDst + 5 * 16 + 0); dst[3]  = uint64_t(zDst + 5 * 16 + 8);
            dst[4]  = uint64_t(xDst + 6 * 16 + 0); dst[5]  = uint64_t(xDst + 6 * 16 + 8);
            dst[6]  = uint64_t(yDst + 6 * 16 + 0); dst[7]  = uint64_t(yDst + 6 * 16 + 8);
            dst[8]  = uint64_t(zDst + 6 * 16 + 0); dst[9]  = uint64_t(zDst + 6 * 16 + 8);
            dst[10] = uint64_t(xDst + 7 * 16 + 0); dst[11] = uint64_t(xDst + 7 * 16 + 8);
            dst[12] = uint64_t(yDst + 7 * 16 + 0); dst[13] = uint64_t(yDst + 7 * 16 + 8);
            dst[14] = uint64_t(zDst + 7 * 16 + 0); dst[15] = uint64_t(zDst + 7 * 16 + 8);
            set_va_reg_sb(VA2, src); set_va_reg_sb(VA3, &src[8]);
            set_va_reg_sb(VA0, dst); set_va_reg_sb(VA1, &dst[8]);
        }
        scatter_vnchwconv_b32(VA0, VA2, uint8_t(CHUNKS), 16, 48);
        PreloadVnchwRestoreVA46(coords, tmpTri);
        BqVBar();
        scatter_vnchwconv_b32(VA4, VA6, uint8_t(3 * CHUNKS), 16, 16);
        BqVBar();
    }

    if constexpr (isHalf) {
        BqFastExpandedMask<float, N, QMAX, true>(coords, nqfBuf + qDelta, P0, P1, masks, compact16, Q, radius2);
    } else {
        BqFastExpandedMask<float, N, QMAX, false>(coords, (__ubuf__ float*)qraw, P0, P1, masks, compact16, Q, radius2);
    }
    BqVBar();

    asc_set_mask_count(); asc_set_vector_mask(0, N);
    #pragma unroll
    for (uint32_t r = 0u; r < QMAX; ++r) {
        if (r >= minRows && r >= Q) break;
        asc_reduce((__ubuf__ uint16_t*)(compact16 + r * N), (__ubuf__ uint16_t*)idxH,
                   (__ubuf__ uint16_t*)(masks + r * MP), 1, 1, 0, 8, 8);
    }
    BqVBar();
    asc_set_mask_norm(); asc_set_vector_mask(0, kMaskK);
    __ubuf__ half* compactH = (__ubuf__ half*)compact16;
    #pragma unroll
    for (uint32_t r = 0u; r < QMAX; ++r) {
        if (r >= minRows && r >= Q) break;
        asc_brcb((__ubuf__ uint16_t*)(firstH + r * 128u), (__ubuf__ uint16_t*)(compactH + r * N), 1, 8, 1);
    }
    BqVBar();
    asc_max(denseH, compactH, firstH, uint8_t(Q), 1, 1, 0, uint8_t(K / 16u), uint8_t(N / 16u), 8);
    BqVBar();
    asc_half2int32_rn(out, denseH, uint8_t(Q), 1, 1, uint16_t(K / 8u), uint16_t(K / 16u));
    BqSyncVMte3();
    asc_copy_ub2gm((__gm__ void*)((__gm__ int32_t*)output + firstRow * K), (__ubuf__ void*)out, Q * K * 4u);
    asc_set_mask_norm(); asc_set_vector_mask(kMask64, kMask64);
}

// ============================================================================
// r85: Mode9Champ<T, PREFETCH> — Case 9 (B=1, N=2048, M=128, K=16, r=0.5)
//   - 20 blocks (B4: Q=6..7) / 24 blocks (B1: Q=5..6) — full AIC utilization!
//   - VNCHWCONV (f32 & 16-bit f16) + 0%-bank-conflict BqFastExpandedMask
//   - Zero-cost need check on out[r*16+15]==0; fast path skips suffix completely!
//   - Suffix uses VNCHWCONV + direct diff ONLY for the 1..2 incomplete queries!
// ============================================================================
template <class T, bool PREFETCH>
__attribute__((noinline)) __aicore__ void Mode9Suffix(
    GM_ADDR xyz, uint32_t need, uint32_t Q, float radius2,
    __ubuf__ int32_t* out, __ubuf__ float* qF,
    __ubuf__ uint8_t* prefixMasks, __ubuf__ half* idxH,
    __ubuf__ T* sufRawT, __ubuf__ float* coords,
    __ubuf__ float* P0, __ubuf__ float* P1, __ubuf__ float* P2,
    __ubuf__ int32_t* tmpOut) {
    constexpr bool isHalf = IsSameType<T, half>::value;
    constexpr uint32_t N = 1024u, K = 16u, R = 16u, CHUNKS = 8u, CHUNKS16 = 4u;
    constexpr uint64_t ALL1 = ~0ull;
    constexpr uint64_t kMask16 = 0xFFFFULL;

    if constexpr (!PREFETCH) {
        asc_copy_gm2ub(sufRawT, (__gm__ T*)xyz + N * 3u, uint32_t(N * 3u * sizeof(T)));
        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID2);
    }

    uint32_t counts[7];
    #pragma unroll
    for (uint32_t r = 0u; r < 7u; ++r) {
        counts[r] = K;
        if (r >= Q || ((need >> r) & 1u) == 0u) continue;
        __ubuf__ int32_t* row = out + r * K;
        uint32_t c = 0u;
        if (row[0] != 0 || (prefixMasks[r * 128u] & 1u) != 0u) {
            c = 1u;
            while (c < K && row[c] != 0) ++c;
        }
        counts[r] = c;
    }

    __ubuf__ half* sufRawH = (__ubuf__ half*)sufRawT;
    __ubuf__ float* sufRawF = (__ubuf__ float*)sufRawT;
    __ubuf__ half* tmpTriH = (__ubuf__ half*)P1;
    __ubuf__ half* soaH = (__ubuf__ half*)P0;
    __ubuf__ float* tmpTri = P1;
    if constexpr (isHalf) {
        PreloadVnchw16AB(sufRawH, tmpTriH + 0 * N, tmpTriH + 1 * N, tmpTriH + 2 * N);
    } else {
        PreloadVnchwAB(sufRawF, tmpTri + 0 * N, tmpTri + 1 * N, tmpTri + 2 * N);
    }
    BqSyncSV();

    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID2);
    if constexpr (isHalf) {
        scatter_vnchwconv_b16(VA0, VA2, uint8_t(CHUNKS16), 16, 48);
        scatter_vnchwconv_b16(VA4, VA6, uint8_t(CHUNKS16), 16, 48);
        {
            uint64_t src[16], dst[16];
            __ubuf__ half* xDst = tmpTriH + 0 * N;
            __ubuf__ half* yDst = tmpTriH + 1 * N;
            __ubuf__ half* zDst = tmpTriH + 2 * N;
            #pragma unroll
            for (uint32_t r = 0; r < 16; ++r) src[r] = uint64_t(sufRawH + r * 48 + 32);
            dst[0]  = uint64_t(zDst + 10 * 16);
            dst[1]  = uint64_t(xDst + 11 * 16); dst[2]  = uint64_t(yDst + 11 * 16); dst[3]  = uint64_t(zDst + 11 * 16);
            dst[4]  = uint64_t(xDst + 12 * 16); dst[5]  = uint64_t(yDst + 12 * 16); dst[6]  = uint64_t(zDst + 12 * 16);
            dst[7]  = uint64_t(xDst + 13 * 16); dst[8]  = uint64_t(yDst + 13 * 16); dst[9]  = uint64_t(zDst + 13 * 16);
            dst[10] = uint64_t(xDst + 14 * 16); dst[11] = uint64_t(yDst + 14 * 16); dst[12] = uint64_t(zDst + 14 * 16);
            dst[13] = uint64_t(xDst + 15 * 16); dst[14] = uint64_t(yDst + 15 * 16); dst[15] = uint64_t(zDst + 15 * 16);
            set_va_reg_sb(VA2, src); set_va_reg_sb(VA3, &src[8]);
            set_va_reg_sb(VA0, dst); set_va_reg_sb(VA1, &dst[8]);
        }
        scatter_vnchwconv_b16(VA0, VA2, uint8_t(CHUNKS16), 16, 48);
        PreloadVnchw16RestoreVA46(soaH, tmpTriH);
        BqVBar();
        scatter_vnchwconv_b16(VA4, VA6, uint8_t(3 * CHUNKS16), 16, 16);
        BqVBar();
        asc_half2float(coords, soaH, N * 3u);
        BqVBar();
    } else {
        scatter_vnchwconv_b32(VA0, VA2, uint8_t(CHUNKS), 16, 48);
        scatter_vnchwconv_b32(VA4, VA6, uint8_t(CHUNKS), 16, 48);
        {
            uint64_t src[16], dst[16];
            __ubuf__ float* xDst = tmpTri + 0 * N;
            __ubuf__ float* yDst = tmpTri + 1 * N;
            __ubuf__ float* zDst = tmpTri + 2 * N;
            #pragma unroll
            for (uint32_t r = 0; r < 16; ++r) src[r] = uint64_t(sufRawF + r * 24 + 16);
            dst[0]  = uint64_t(yDst + 5 * 16 + 0); dst[1]  = uint64_t(yDst + 5 * 16 + 8);
            dst[2]  = uint64_t(zDst + 5 * 16 + 0); dst[3]  = uint64_t(zDst + 5 * 16 + 8);
            dst[4]  = uint64_t(xDst + 6 * 16 + 0); dst[5]  = uint64_t(xDst + 6 * 16 + 8);
            dst[6]  = uint64_t(yDst + 6 * 16 + 0); dst[7]  = uint64_t(yDst + 6 * 16 + 8);
            dst[8]  = uint64_t(zDst + 6 * 16 + 0); dst[9]  = uint64_t(zDst + 6 * 16 + 8);
            dst[10] = uint64_t(xDst + 7 * 16 + 0); dst[11] = uint64_t(xDst + 7 * 16 + 8);
            dst[12] = uint64_t(yDst + 7 * 16 + 0); dst[13] = uint64_t(yDst + 7 * 16 + 8);
            dst[14] = uint64_t(zDst + 7 * 16 + 0); dst[15] = uint64_t(zDst + 7 * 16 + 8);
            set_va_reg_sb(VA2, src); set_va_reg_sb(VA3, &src[8]);
            set_va_reg_sb(VA0, dst); set_va_reg_sb(VA1, &dst[8]);
        }
        scatter_vnchwconv_b32(VA0, VA2, uint8_t(CHUNKS), 16, 48);
        PreloadVnchwRestoreVA46(coords, tmpTri);
        BqVBar();
        scatter_vnchwconv_b32(VA4, VA6, uint8_t(3 * CHUNKS), 16, 16);
        BqVBar();
    }

    __ubuf__ half* compactH = (__ubuf__ half*)P1;
    __ubuf__ uint8_t* sufMask = (__ubuf__ uint8_t*)(P2 + 4096u);
    #pragma unroll 1
    for (uint32_t r = 0u; r < Q; ++r) {
        if (((need >> r) & 1u) == 0u) continue;
        const float nqx = -qF[r * 3u + 0u];
        const float nqy = -qF[r * 3u + 1u];
        const float nqz = -qF[r * 3u + 2u];
        asc_set_mask_norm();
        asc_set_vector_mask(0, ALL1);
        asc_add_scalar(P0, coords + 0 * N, nqx, uint8_t(R), 1, 1, 8, 8);
        asc_add_scalar(P1, coords + 1 * N, nqy, uint8_t(R), 1, 1, 8, 8);
        asc_add_scalar(P2, coords + 2 * N, nqz, uint8_t(R), 1, 1, 8, 8);
        BqVBar();
        asc_mul(P0, P0, P0, uint8_t(R), 1, 1, 1, 8, 8, 8);
        asc_mul(P1, P1, P1, uint8_t(R), 1, 1, 1, 8, 8, 8);
        asc_mul(P2, P2, P2, uint8_t(R), 1, 1, 1, 8, 8, 8);
        BqVBar();
        asc_add(P0, P0, P1, uint8_t(R), 1, 1, 1, 8, 8, 8);
        BqVBar();
        asc_add(P0, P0, P2, uint8_t(R), 1, 1, 1, 8, 8, 8);
        BqVBar();
        asc_lt_scalar(sufMask, P0, radius2, uint8_t(R), 1, 1, 8, 8);
        BqVBar();
        asc_set_mask_count();
        asc_set_vector_mask(0, N);
        asc_reduce((__ubuf__ uint16_t*)compactH, (__ubuf__ uint16_t*)idxH, (__ubuf__ uint16_t*)sufMask, 1, 1, 0, 8, 8);
        BqSyncVS();
        const uint32_t nHit = uint32_t(get_rsvd_cnt());
        uint32_t c = counts[r];
        if (nHit > 0u) {
            asc_set_mask_norm();
            asc_set_vector_mask(0, kMask16);
            asc_half2int32_rn(tmpOut, compactH, 1, 1, 1, 2, 64);
            BqSyncVS();
            const uint32_t take = (nHit < (K - c)) ? nHit : (K - c);
            __ubuf__ int32_t* row = out + r * K;
            for (uint32_t i = 0u; i < take; ++i) row[c + i] = tmpOut[i] + int32_t(N);
            c += take;
            asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_V, event_t::EVENT_ID0);
            asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_V, event_t::EVENT_ID0);
        }
        if (c < K) {
            __ubuf__ int32_t* row = out + r * K;
            const int32_t pad = (c > 0u) ? row[0] : 0;
            for (uint32_t i = c; i < K; ++i) row[i] = pad;
        }
    }
}

template <class T, bool PREFETCH, bool USE_MIXED_F16 = false>
__aicore__ inline void Mode9Champ(GM_ADDR xyz, GM_ADDR query, GM_ADDR output, float radius2) {
    constexpr bool isHalf = IsSameType<T, half>::value;
    constexpr uint32_t N = 1024u, M = 128u, K = 16u, QMAX = 7u, R = 16u, MP = 128u;
    constexpr uint32_t CHUNKS = N / 128u, CHUNKS16 = N / 256u;
    constexpr uint32_t minRows = 5u;
    constexpr uint64_t kMask64 = ~0ull;
    constexpr uint64_t kMask16 = 0xFFFFULL;

    constexpr uint32_t kQraw   = 0u;       // 256 B
    constexpr uint32_t kNqf    = 256u;     // 256 B
    constexpr uint32_t kOut    = 512u;     // 512 B (7*16*4 = 448B)
    constexpr uint32_t kTmpOut = 1024u;    // 256 B
    constexpr uint32_t kIdxH   = 1536u;    // 2048 B
    constexpr uint32_t kMasks  = 3584u;    // 1024 B (0 mod 512)
    constexpr uint32_t kCoords = 4864u;    // 12288 B (256 mod 512, 0 conflict vs P0 0 mod 512!)
    constexpr uint32_t kSufRaw = 17408u;   // 12288 B (0 mod 512, dedicated prefetch slot!)
    constexpr uint32_t kP0     = 32768u;   // 32768 B (0 mod 512)
    constexpr uint32_t kP1     = 65792u;   // 32768 B (256 mod 512)
    constexpr uint32_t kP2     = 98816u;   // 32768 B (256 mod 512, ends 131584 B < 184 KB!)

    __ubuf__ T* qrawBuf        = BQ_UB(T, kQraw);
    __ubuf__ float* nqfBuf     = BQ_UB(float, kNqf);
    __ubuf__ int32_t* out      = BQ_UB(int32_t, kOut);
    __ubuf__ int32_t* tmpOut   = BQ_UB(int32_t, kTmpOut);
    __ubuf__ half* idxH        = BQ_UB(half, kIdxH);
    __ubuf__ uint8_t* masks    = BQ_UB(uint8_t, kMasks);
    __ubuf__ float* coords     = BQ_UB(float, kCoords);
    __ubuf__ T* sufRawT        = BQ_UB(T, kSufRaw);
    __ubuf__ float* P0         = BQ_UB(float, kP0);
    __ubuf__ float* P1         = BQ_UB(float, kP1);
    __ubuf__ float* P2         = BQ_UB(float, kP2);
    __ubuf__ T* rawT           = BQ_UB(T, kP0);
    __ubuf__ float* packed     = BQ_UB(float, kP0);
    __ubuf__ half* rawH        = BQ_UB(half, kP0);
    __ubuf__ float* tmpTri     = BQ_UB(float, kP1);
    __ubuf__ half* tmpTriH     = BQ_UB(half, kP1);
    __ubuf__ half* soaH        = (isHalf && USE_MIXED_F16) ? BQ_UB(half, kCoords) : BQ_UB(half, kP0);
    __ubuf__ int16_t* compact16 = BQ_UB(int16_t, kP1);

    const uint32_t blkNum = uint32_t(GetBlockNum());
    const uint32_t bid = uint32_t(GetBlockIdx());
    const uint32_t baseQ = (blkNum == 24u) ? 5u : 6u;
    const uint32_t Q = baseQ + (bid < 8u ? 1u : 0u);
    const uint32_t firstRow = bid * baseQ + (bid < 8u ? bid : 8u);

    const uint32_t qCopyB = ROUND32(Q * 3u * uint32_t(sizeof(T)));
    const uint32_t byteOff = firstRow * 3u * uint32_t(sizeof(T));
    constexpr uint32_t totalQBytes = M * 3u * uint32_t(sizeof(T));
    const uint32_t srcOff = (byteOff + qCopyB <= totalQBytes) ? byteOff : (totalQBytes - qCopyB);
    const uint32_t qDelta = (byteOff - srcOff) / uint32_t(sizeof(T));
    __ubuf__ T* qraw = qrawBuf + qDelta;

    if constexpr (isHalf) {
        asc_copy_gm2ub(qrawBuf, (__gm__ uint8_t*)query + srcOff, qCopyB);
        if constexpr (USE_MIXED_F16) asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);
        else asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
        asc_copy_gm2ub(rawT, (__gm__ T*)xyz, uint32_t(N * 3u * sizeof(T)));
        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    } else {
        asc_copy_gm2ub(rawT, (__gm__ T*)xyz, uint32_t(N * 3u * sizeof(T)));
        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
        asc_copy_gm2ub(qrawBuf, (__gm__ uint8_t*)query + srcOff, qCopyB);
        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);
    }

    if constexpr (PREFETCH) {
        asc_copy_gm2ub(sufRawT, (__gm__ T*)xyz + N * 3u, uint32_t(N * 3u * sizeof(T)));
        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID2);
    }

    SeedIdxH(idxH);
    if constexpr (isHalf) {
        PreloadVnchw16AB(rawH, tmpTriH + 0 * N, tmpTriH + 1 * N, tmpTriH + 2 * N);
    } else {
        PreloadVnchwAB(packed, tmpTri + 0 * N, tmpTri + 1 * N, tmpTri + 2 * N);
    }
    BqSyncSV();

    asc_set_mask_norm(); asc_set_vector_mask(0, kMask64);
    #pragma unroll
    for (uint32_t span = 16u; span < (N / 2u); span *= 2u) {
        asc_add_scalar(idxH + span, idxH, static_cast<half>(int32_t(span)), span);
        BqVBar();
    }
    if constexpr (isHalf && !USE_MIXED_F16) {
        asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID1);
        asc_half2float(nqfBuf, (__ubuf__ half*)qrawBuf, qCopyB / 2u);
        asc_sync_notify(pipe_t::PIPE_V, pipe_t::PIPE_S, event_t::EVENT_ID4);
    }

    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
    if constexpr (isHalf) {
        scatter_vnchwconv_b16(VA0, VA2, uint8_t(CHUNKS16), 16, 48);
        scatter_vnchwconv_b16(VA4, VA6, uint8_t(CHUNKS16), 16, 48);
        asc_add_scalar(idxH + N / 2u, idxH, static_cast<half>(int32_t(N / 2u)), N / 2u);
        {
            uint64_t src[16], dst[16];
            __ubuf__ half* xDst = tmpTriH + 0 * N;
            __ubuf__ half* yDst = tmpTriH + 1 * N;
            __ubuf__ half* zDst = tmpTriH + 2 * N;
            #pragma unroll
            for (uint32_t r = 0; r < 16; ++r) src[r] = uint64_t(rawH + r * 48 + 32);
            dst[0]  = uint64_t(zDst + 10 * 16);
            dst[1]  = uint64_t(xDst + 11 * 16); dst[2]  = uint64_t(yDst + 11 * 16); dst[3]  = uint64_t(zDst + 11 * 16);
            dst[4]  = uint64_t(xDst + 12 * 16); dst[5]  = uint64_t(yDst + 12 * 16); dst[6]  = uint64_t(zDst + 12 * 16);
            dst[7]  = uint64_t(xDst + 13 * 16); dst[8]  = uint64_t(yDst + 13 * 16); dst[9]  = uint64_t(zDst + 13 * 16);
            dst[10] = uint64_t(xDst + 14 * 16); dst[11] = uint64_t(yDst + 14 * 16); dst[12] = uint64_t(zDst + 14 * 16);
            dst[13] = uint64_t(xDst + 15 * 16); dst[14] = uint64_t(yDst + 15 * 16); dst[15] = uint64_t(zDst + 15 * 16);
            set_va_reg_sb(VA2, src); set_va_reg_sb(VA3, &src[8]);
            set_va_reg_sb(VA0, dst); set_va_reg_sb(VA1, &dst[8]);
        }
        scatter_vnchwconv_b16(VA0, VA2, uint8_t(CHUNKS16), 16, 48);
        PreloadVnchw16RestoreVA46(soaH, tmpTriH);
        BqVBar();
        scatter_vnchwconv_b16(VA4, VA6, uint8_t(3 * CHUNKS16), 16, 16);
        BqVBar();
        if constexpr (!USE_MIXED_F16) {
            asc_half2float(coords, soaH, N * 3u);
            BqVBar();
        }
    } else {
        scatter_vnchwconv_b32(VA0, VA2, uint8_t(CHUNKS), 16, 48);
        scatter_vnchwconv_b32(VA4, VA6, uint8_t(CHUNKS), 16, 48);
        asc_add_scalar(idxH + N / 2u, idxH, static_cast<half>(int32_t(N / 2u)), N / 2u);
        {
            uint64_t src[16], dst[16];
            __ubuf__ float* xDst = tmpTri + 0 * N;
            __ubuf__ float* yDst = tmpTri + 1 * N;
            __ubuf__ float* zDst = tmpTri + 2 * N;
            #pragma unroll
            for (uint32_t r = 0; r < 16; ++r) src[r] = uint64_t(packed + r * 24 + 16);
            dst[0]  = uint64_t(yDst + 5 * 16 + 0); dst[1]  = uint64_t(yDst + 5 * 16 + 8);
            dst[2]  = uint64_t(zDst + 5 * 16 + 0); dst[3]  = uint64_t(zDst + 5 * 16 + 8);
            dst[4]  = uint64_t(xDst + 6 * 16 + 0); dst[5]  = uint64_t(xDst + 6 * 16 + 8);
            dst[6]  = uint64_t(yDst + 6 * 16 + 0); dst[7]  = uint64_t(yDst + 6 * 16 + 8);
            dst[8]  = uint64_t(zDst + 6 * 16 + 0); dst[9]  = uint64_t(zDst + 6 * 16 + 8);
            dst[10] = uint64_t(xDst + 7 * 16 + 0); dst[11] = uint64_t(xDst + 7 * 16 + 8);
            dst[12] = uint64_t(yDst + 7 * 16 + 0); dst[13] = uint64_t(yDst + 7 * 16 + 8);
            dst[14] = uint64_t(zDst + 7 * 16 + 0); dst[15] = uint64_t(zDst + 7 * 16 + 8);
            set_va_reg_sb(VA2, src); set_va_reg_sb(VA3, &src[8]);
            set_va_reg_sb(VA0, dst); set_va_reg_sb(VA1, &dst[8]);
        }
        scatter_vnchwconv_b32(VA0, VA2, uint8_t(CHUNKS), 16, 48);
        PreloadVnchwRestoreVA46(coords, tmpTri);
        BqVBar();
        scatter_vnchwconv_b32(VA4, VA6, uint8_t(3 * CHUNKS), 16, 16);
        BqVBar();
    }

    __ubuf__ float* qF = (isHalf && !USE_MIXED_F16) ? (nqfBuf + qDelta) : (__ubuf__ float*)qraw;
    if constexpr (isHalf && USE_MIXED_F16) {
        BqFastExpandedMaskHalf<N, QMAX>(soaH, (__ubuf__ half*)qraw, P0, P1, masks, compact16, Q, radius2);
    } else if constexpr (isHalf) {
        BqFastExpandedMask<float, N, QMAX, true>(coords, qF, P0, P1, masks, compact16, Q, radius2);
    } else {
        BqFastExpandedMask<float, N, QMAX, false>(coords, qF, P0, P1, masks, compact16, Q, radius2);
    }
    BqVBar();

    asc_set_mask_count(); asc_set_vector_mask(0, N);
    #pragma unroll
    for (uint32_t r = 0u; r < QMAX; ++r) {
        if (r >= minRows && r >= Q) break;
        asc_reduce((__ubuf__ uint16_t*)(compact16 + r * N), (__ubuf__ uint16_t*)idxH,
                   (__ubuf__ uint16_t*)(masks + r * MP), 1, 1, 0, 8, 8);
    }
    BqVBar();
    asc_set_mask_norm(); asc_set_vector_mask(0, kMask16);
    __ubuf__ half* compactH = (__ubuf__ half*)compact16;
    asc_half2int32_rn(out, compactH, uint8_t(Q), 1, 1, uint16_t(K / 8u), uint16_t(N / 16u));
    asc_sync_notify(pipe_t::PIPE_V, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
    BqSyncVS();

    uint32_t need = 0u;
    #pragma unroll
    for (uint32_t r = 0u; r < QMAX; ++r) {
        if (r >= minRows && r >= Q) break;
        if (out[r * K + (K - 1u)] == 0) need |= (1u << r);
    }
    if (__builtin_expect(need != 0u, 0)) {
        asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
        if constexpr (isHalf && USE_MIXED_F16) {
            asc_half2float(nqfBuf, (__ubuf__ half*)qrawBuf, qCopyB / 2u);
            BqSyncVS();
            Mode9Suffix<T, PREFETCH>(xyz, need, Q, radius2, out, nqfBuf + qDelta, masks, idxH, sufRawT, coords, P0, P1, P2, tmpOut);
        } else {
            Mode9Suffix<T, PREFETCH>(xyz, need, Q, radius2, out, qF, masks, idxH, sufRawT, coords, P0, P1, P2, tmpOut);
        }
        asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
        asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
    } else {
        if constexpr (PREFETCH) {
            asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID2);
        }
        asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
    }
    asc_copy_ub2gm((__gm__ void*)((__gm__ int32_t*)output + firstRow * K), (__ubuf__ void*)out, Q * K * 4u);
    asc_set_mask_norm(); asc_set_vector_mask(kMask64, kMask64);
}


// ============================================================================
// r96_general_v2 helpers: VNCHWCONV AoS->SoA + Speculative Certified VAXPY + zeroMask
// ============================================================================
__aicore__ inline void BqVnchwA2S_F32(__ubuf__ float* coords, __ubuf__ float* packed,
                                      __ubuf__ float* tmpTri, uint32_t N_aligned) {
    const uint32_t chunks = N_aligned >> 7; // N_aligned / 128 (>= 2)
    __ubuf__ float* xDst = tmpTri + 0u * N_aligned;
    __ubuf__ float* yDst = tmpTri + 1u * N_aligned;
    __ubuf__ float* zDst = tmpTri + 2u * N_aligned;
    PreloadVnchwAB(packed, xDst, yDst, zDst);
    scatter_vnchwconv_b32(VA0, VA2, uint8_t(chunks), 16, 48);
    scatter_vnchwconv_b32(VA4, VA6, uint8_t(chunks), 16, 48);
    {
        uint64_t src[16], dst[16];
        #pragma unroll
        for (uint32_t r = 0u; r < 16u; ++r) src[r] = uint64_t(packed + r * 24u + 16u);
        dst[0]  = uint64_t(yDst + 5 * 16 + 0); dst[1]  = uint64_t(yDst + 5 * 16 + 8);
        dst[2]  = uint64_t(zDst + 5 * 16 + 0); dst[3]  = uint64_t(zDst + 5 * 16 + 8);
        dst[4]  = uint64_t(xDst + 6 * 16 + 0); dst[5]  = uint64_t(xDst + 6 * 16 + 8);
        dst[6]  = uint64_t(yDst + 6 * 16 + 0); dst[7]  = uint64_t(yDst + 6 * 16 + 8);
        dst[8]  = uint64_t(zDst + 6 * 16 + 0); dst[9]  = uint64_t(zDst + 6 * 16 + 8);
        dst[10] = uint64_t(xDst + 7 * 16 + 0); dst[11] = uint64_t(xDst + 7 * 16 + 8);
        dst[12] = uint64_t(yDst + 7 * 16 + 0); dst[13] = uint64_t(yDst + 7 * 16 + 8);
        dst[14] = uint64_t(zDst + 7 * 16 + 0); dst[15] = uint64_t(zDst + 7 * 16 + 8);
        set_va_reg_sb(VA2, src); set_va_reg_sb(VA3, &src[8]);
        set_va_reg_sb(VA0, dst); set_va_reg_sb(VA1, &dst[8]);
    }
    scatter_vnchwconv_b32(VA0, VA2, uint8_t(chunks), 16, 48);
    PreloadVnchwRestoreVA46(coords, tmpTri);
    BqVBar();
    scatter_vnchwconv_b32(VA4, VA6, uint8_t(3u * chunks), 16, 16);
    BqVBar();
}

__aicore__ inline void BqVnchwA2S_F16(__ubuf__ float* coords, __ubuf__ half* rawH,
                                      __ubuf__ half* tmpTriH, __ubuf__ half* soaH,
                                      uint32_t N_aligned) {
    const uint32_t chunks16 = N_aligned >> 8; // N_aligned / 256 (>= 2)
    __ubuf__ half* xDst = tmpTriH + 0u * N_aligned;
    __ubuf__ half* yDst = tmpTriH + 1u * N_aligned;
    __ubuf__ half* zDst = tmpTriH + 2u * N_aligned;
    PreloadVnchw16AB(rawH, xDst, yDst, zDst);
    scatter_vnchwconv_b16(VA0, VA2, uint8_t(chunks16), 16, 48);
    scatter_vnchwconv_b16(VA4, VA6, uint8_t(chunks16), 16, 48);
    {
        uint64_t src[16], dst[16];
        #pragma unroll
        for (uint32_t r = 0u; r < 16u; ++r) src[r] = uint64_t(rawH + r * 48u + 32u);
        dst[0]  = uint64_t(zDst + 10 * 16);
        dst[1]  = uint64_t(xDst + 11 * 16); dst[2]  = uint64_t(yDst + 11 * 16); dst[3]  = uint64_t(zDst + 11 * 16);
        dst[4]  = uint64_t(xDst + 12 * 16); dst[5]  = uint64_t(yDst + 12 * 16); dst[6]  = uint64_t(zDst + 12 * 16);
        dst[7]  = uint64_t(xDst + 13 * 16); dst[8]  = uint64_t(yDst + 13 * 16); dst[9]  = uint64_t(zDst + 13 * 16);
        dst[10] = uint64_t(xDst + 14 * 16); dst[11] = uint64_t(yDst + 14 * 16); dst[12] = uint64_t(zDst + 14 * 16);
        dst[13] = uint64_t(xDst + 15 * 16); dst[14] = uint64_t(yDst + 15 * 16); dst[15] = uint64_t(zDst + 15 * 16);
        set_va_reg_sb(VA2, src); set_va_reg_sb(VA3, &src[8]);
        set_va_reg_sb(VA0, dst); set_va_reg_sb(VA1, &dst[8]);
    }
    scatter_vnchwconv_b16(VA0, VA2, uint8_t(chunks16), 16, 48);
    PreloadVnchw16RestoreVA46(soaH, tmpTriH);
    BqVBar();
    scatter_vnchwconv_b16(VA4, VA6, uint8_t(3u * chunks16), 16, 16);
    BqVBar();
    asc_half2float(coords, soaH, 3u * N_aligned);
    BqVBar();
}

__aicore__ inline void BqIssueWorkAndSpecCert(
    __ubuf__ float* work, __ubuf__ float* distScratch, __ubuf__ float* coords,
    __ubuf__ uint8_t* safe, __ubuf__ int32_t* ones, __ubuf__ uint64_t* normOK,
    uint32_t N_pad, uint32_t R, float radius2, float assumedCap) {
    // Asynchronous (ZERO V->S stall!): computes work = |x|^2 - radius2 and normOK = all(|x|^2 < assumedCap)
    asc_set_mask_norm();
    asc_set_vector_mask(0, ~0ull);
    asc_mul(distScratch, coords + 0u * N_pad, coords + 0u * N_pad, uint8_t(R), 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_fma(distScratch, coords + 1u * N_pad, coords + 1u * N_pad, uint8_t(R), 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_fma(distScratch, coords + 2u * N_pad, coords + 2u * N_pad, uint8_t(R), 1, 1, 1, 8, 8, 8);
    BqVBar();
    asc_add_scalar(work, distScratch, -radius2, uint8_t(R), 1, 1, 8, 8);
    if (assumedCap > 0.0f && radius2 > 0.0f && radius2 <= 65536.0f) {
        asc_duplicate((__ubuf__ int32_t*)safe, int32_t(-1), 1, 1, 8);
        BqVBar();
        asc_lt_scalar(safe, distScratch, assumedCap, uint8_t(R), 1, 1, 8, 8);
        BqVBar();
        asc_eq((__ubuf__ uint8_t*)normOK, (__ubuf__ int32_t*)safe, ones, 1, 1, 1, 1, 8, 8, 8);
    }
    BqVBar();
}

__aicore__ inline float BqNextAssumedCap(float curCap, float radius2) {
    if (curCap < 64.0f && radius2 >= 0.002f) return 64.0f;
    if (curCap < 4096.0f && radius2 >= 0.25f) return 4096.0f;
    return 0.0f;
}

__aicore__ inline void BqLtScalarBatch(__ubuf__ uint8_t* dst, __ubuf__ float* src,
                                       float thresh, uint32_t totRep) {
    if (totRep > 255u) {
        asc_lt_scalar(dst, src, thresh, 128, 1, 1, 8, 8);
        asc_lt_scalar(dst + 128u * 8u, src + 128u * 64u, thresh, uint8_t(totRep - 128u), 1, 1, 8, 8);
    } else {
        asc_lt_scalar(dst, src, thresh, uint8_t(totRep), 1, 1, 8, 8);
    }
}

static __attribute__((noinline)) __aicore__ void BqFixDirtyWordsResident(
    __ubuf__ float* coords, uint32_t N_pad, uint32_t N,
    const float* qxArr, const float* qyArr, const float* qzArr,
    __ubuf__ uint32_t* low32, __ubuf__ uint32_t* high32, __ubuf__ uint64_t* equal,
    uint32_t groups, uint32_t Q, uint32_t WPR, float radius2) {
    for (uint32_t g = 0u; g < groups; ++g) {
        uint64_t dirty = ~equal[g];
        while (dirty != 0ULL) {
            const uint32_t word = (g << 6) + uint32_t(__builtin_ctzll(dirty));
            dirty &= dirty - 1ULL;
            const uint32_t row = word / WPR;
            if (row >= Q) break;
            const uint32_t wordInRow = word - row * WPR;
            const uint32_t jBase = wordInRow << 5;
            if (jBase >= N) continue;
            uint32_t outW = low32[word];
            uint32_t unc = outW ^ high32[word];
            const float qx = qxArr[row], qy = qyArr[row], qz = qzArr[row];
            while (unc != 0u) {
                const uint32_t bit = uint32_t(__builtin_ctz(unc));
                unc &= unc - 1u;
                const uint32_t j = jBase + bit;
                if (j >= N) break;
                const float dx = coords[0u * N_pad + j] - qx;
                const float dy = coords[1u * N_pad + j] - qy;
                const float dz = coords[2u * N_pad + j] - qz;
                volatile float xx = dx * dx, yy = dy * dy, zz = dz * dz;
                volatile float xy = xx + yy;
                if (xy + zz < radius2) outW |= (1u << bit);
            }
            low32[word] = outW;
        }
    }
}

static __attribute__((noinline)) __aicore__ void BqFixDirtyWordsTiled(
    __ubuf__ float* coords, uint32_t cnt64, uint32_t cnt,
    const float* qxArr, const float* qyArr, const float* qzArr,
    const uint8_t* activeIdx,
    __ubuf__ uint32_t* low32, __ubuf__ uint32_t* high32, __ubuf__ uint64_t* equal,
    __ubuf__ uint32_t* zeroMask32,
    uint32_t groups, uint32_t activeRows, float radius2) {
    for (uint32_t g = 0u; g < groups; ++g) {
        uint64_t dirty = ~equal[g];
        while (dirty != 0ULL) {
            const uint32_t word = (g << 6) + uint32_t(__builtin_ctzll(dirty));
            dirty &= dirty - 1ULL;
            const uint32_t ar = word >> 5;
            if (ar >= activeRows) break;
            const uint32_t wordInRow = word & 31u;
            const uint32_t jBase = wordInRow << 5;
            if (jBase >= cnt) continue;
            const uint32_t r = activeIdx[ar];
            uint32_t outW = low32[word];
            uint32_t unc = outW ^ high32[word];
            const float qx = qxArr[r], qy = qyArr[r], qz = qzArr[r];
            while (unc != 0u) {
                const uint32_t bit = uint32_t(__builtin_ctz(unc));
                unc &= unc - 1u;
                const uint32_t j = jBase + bit;
                if (j >= cnt) break;
                const float dx = coords[0u * cnt64 + j] - qx;
                const float dy = coords[1u * cnt64 + j] - qy;
                const float dz = coords[2u * cnt64 + j] - qz;
                volatile float xx = dx * dx, yy = dy * dy, zz = dz * dz;
                volatile float xy = xx + yy;
                if (xy + zz < radius2) outW |= (1u << bit);
            }
            low32[word] = outW;
            if (zeroMask32 != nullptr) {
                if (outW != 0u) zeroMask32[ar] &= ~(1u << wordInRow);
                else zeroMask32[ar] |= (1u << wordInRow);
            }
        }
    }
}

// ============================================================================
// Mode 10 (MIX_AIV_1_0) & Mode 12 (AIV_ONLY, 40/48 cores):
// r96_general_v2: GeneralFastResident<T> — ANY N<=2048, K<=128
//   - N<=256: zero-stall direct diff inside 64KB kDist + VNCHWCONV (N_pad==256 f32)
//   - N>256: VNCHWCONV + speculative certified expanded VAXPY (ZERO extra V<->S!)
//   - Double-buffered ping-pong qrawBuf[2] hides query DMA behind PIPE_V compute
//   - Deferred S->V on equal/normOK: zero common-path stall between equal & reduce!
// ============================================================================
template <class T>
__aicore__ inline void GeneralFastResident(GM_ADDR xyz, GM_ADDR query, GM_ADDR output,
                                           const BallQueryTilingData& d) {
    constexpr bool isHalf = IsSameType<T, half>::value;
    constexpr uint64_t ALL1 = ~0ull;

    const uint32_t N = uint32_t(d.numPoints);
    const uint64_t M = d.numQueries;
    const uint32_t K = uint32_t(d.nsample);
    const uint64_t totalQ = d.totalQueries;
    const float radius2 = d.radiusSquared;

    const uint32_t bid = uint32_t(GetBlockIdx());
    const uint32_t blkNum = uint32_t(GetBlockNum());
    const uint64_t baseQ = totalQ / blkNum;
    const uint64_t remQ  = totalQ % blkNum;
    const uint64_t gStart = uint64_t(bid) * baseQ + (bid < remQ ? bid : remQ);
    const uint64_t gCount = baseQ + (bid < remQ ? 1u : 0u);
    if (gCount == 0u) return;
    const uint64_t gEnd = gStart + gCount;

    const uint32_t N_pad = (N + 63u) / 64u * 64u;
    const uint32_t N_pad128 = (N + 127u) / 128u * 128u;
    const uint32_t R = N_pad / 64u;
    const uint32_t K_pad = (K + 7u) / 8u * 8u;
    const uint32_t K_hpad = (K + 15u) / 16u * 16u;
    const uint32_t N_stride = (N_pad >= K_hpad) ? N_pad : K_hpad;
    const bool maskAligned = ((N_pad & 255u) == 0u);
    const uint32_t MP = maskAligned ? (N_pad / 8u) : ROUND32(N_pad / 8u);
    const uint32_t WPR = MP >> 2;
    const bool useVnchw = isHalf ? (N_pad >= 512u && ((N_pad & 255u) == 0u))
                                 : (N_pad >= 256u && ((N_pad & 127u) == 0u));
    const bool tinyDirectOnly = (N <= 256u);

    uint32_t maxQ = 65536u / (N_pad * 4u);
    const uint32_t maxQ_c = 32768u / (N_stride * 2u);
    if (maxQ_c < maxQ) maxQ = maxQ_c;
    if (maxQ > 16u) maxQ = 16u;
    if (maxQ == 0u) maxQ = 1u;

    // 0%-bank-conflict static UB layout (162,816 B = 159.0 KB < 184 KB!)
    constexpr uint32_t kQraw0     = 0u;       // 256 B (ping-pong query slot 0)
    constexpr uint32_t kQraw1     = 256u;     // 256 B (ping-pong query slot 1)
    constexpr uint32_t kPat       = 512u;     // 256 B
    constexpr uint32_t kIdxH      = 1024u;    // 4096 B
    constexpr uint32_t kFirstH    = 5120u;    // 4096 B (16 * 128 * 2)
    constexpr uint32_t kDenseH    = 9216u;    // 4096 B (16 * 128 * 2)
    constexpr uint32_t kOut       = 13312u;   // 8192 B (16 * 128 * 4)
    constexpr uint32_t kMasks     = 21504u;   // 4096 B (0 mod 512; low mask)
    constexpr uint32_t kHighMasks = 25600u;   // 4096 B (0 mod 512; high mask)
    constexpr uint32_t kEqBuf     = 29696u;   // 1024 B (safe[256] + ones[256] + normOK[256] + equal[256])
    constexpr uint32_t kCompact   = 30976u;   // 32768 B (256 mod 512; aliases tmpTri 24KB)
    constexpr uint32_t kCoords    = 64256u;   // 24576 B (256 mod 512; 3*N_pad floats)
    constexpr uint32_t kWork      = 88832u;   // 8192 B (256 mod 512; |x|^2 - r^2)
    constexpr uint32_t kDist      = 97280u;   // 65536 B (0 mod 512; dist 64KB / rawF / rawH / soaH; ends 162,816 B)

    __ubuf__ T* qrawSlots[2]   = { BQ_UB(T, kQraw0), BQ_UB(T, kQraw1) };
    __ubuf__ uint32_t* pat     = BQ_UB(uint32_t, kPat);
    __ubuf__ half* idxH        = BQ_UB(half, kIdxH);
    __ubuf__ half* firstH      = BQ_UB(half, kFirstH);
    __ubuf__ half* denseH      = BQ_UB(half, kDenseH);
    __ubuf__ int32_t* out      = BQ_UB(int32_t, kOut);
    __ubuf__ uint8_t* masks    = BQ_UB(uint8_t, kMasks);
    __ubuf__ uint8_t* highMask = BQ_UB(uint8_t, kHighMasks);
    __ubuf__ uint8_t* safeBuf  = BQ_UB(uint8_t, kEqBuf + 0u);
    __ubuf__ int32_t* onesBuf  = BQ_UB(int32_t, kEqBuf + 256u);
    __ubuf__ uint64_t* normOK  = BQ_UB(uint64_t, kEqBuf + 512u);
    __ubuf__ uint64_t* equal   = BQ_UB(uint64_t, kEqBuf + 768u);
    __ubuf__ half* compactH    = BQ_UB(half, kCompact);
    __ubuf__ float* tmpTri     = BQ_UB(float, kCompact);
    __ubuf__ half* tmpTriH     = BQ_UB(half, kCompact);
    __ubuf__ float* coords     = BQ_UB(float, kCoords);
    __ubuf__ float* coordX     = coords + 0u * N_pad;
    __ubuf__ float* coordY     = coords + 1u * N_pad;
    __ubuf__ float* coordZ     = coords + 2u * N_pad;
    __ubuf__ float* work       = BQ_UB(float, kWork);
    __ubuf__ float* dist       = BQ_UB(float, kDist);
    __ubuf__ float* rawF       = BQ_UB(float, kDist);
    __ubuf__ half* rawH        = BQ_UB(half, kDist);
    __ubuf__ half* rawSoaH     = BQ_UB(half, kDist + 16384u);

    SeedIdxH(idxH);
    if (!useVnchw) {
        if constexpr (isHalf) InitPattern16(pat);
        else InitPattern32(pat);
    }
    BqSyncSV();
    asc_set_mask_norm();
    asc_set_vector_mask(0, ALL1);
    if (!tinyDirectOnly) {
        asc_duplicate(onesBuf, int32_t(-1), 1, 1, 8);
    }
    for (uint32_t span = 16u; span < N_pad; span *= 2u) {
        const uint32_t cnt = (span + span <= N_pad) ? span : (N_pad - span);
        asc_add_scalar(idxH + span, idxH, static_cast<half>(int32_t(span)), cnt);
        BqVBar();
    }

    const uint32_t xyzBytes = uint32_t(uint64_t(N) * 3u * sizeof(T));
    const bool xyzAligned = ((xyzBytes & 31u) == 0u);
    const uint32_t N_load = (isHalf && !useVnchw) ? N_pad128 : N_pad;
    const uint64_t mK0 = (K >= 64u) ? ALL1 : ((1ULL << K) - 1ULL);
    const uint64_t mK1 = (K > 64u) ? ((K >= 128u) ? ALL1 : ((1ULL << (K - 64u)) - 1ULL)) : 0ULL;

    bool firstChunkEver = true;
    bool qSlotUsed[2] = { false, false };
    bool needSVForEq = false;
    float assumedCap = (radius2 > 0.0f && radius2 <= 65536.0f && !tinyDirectOnly) ? 4.0f : 0.0f;

    uint64_t gPos = gStart;
    while (gPos < gEnd) {
        const uint64_t batch = gPos / M;
        const uint64_t qInBatch = gPos % M;
        const uint64_t remInBatch = M - qInBatch;
        const uint64_t qThisBatch = (gEnd - gPos < remInBatch) ? (gEnd - gPos) : remInBatch;

        if (!firstChunkEver) {
            asc_sync_notify(pipe_t::PIPE_V, pipe_t::PIPE_MTE2, event_t::EVENT_ID2);
            asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_MTE2, event_t::EVENT_ID2);
        }
        if (N < N_load) {
            asc_set_mask_norm(); asc_set_vector_mask(ALL1, ALL1);
            if constexpr (isHalf) {
                const uint32_t zStart = (N * 3u) & ~15u;
                asc_duplicate(rawH + zStart, static_cast<half>(0.0f), N_load * 3u - zStart);
            } else {
                const uint32_t zStart = (N * 3u) & ~7u;
                asc_duplicate(rawF + zStart, 0.0f, N_load * 3u - zStart);
            }
            asc_sync_notify(pipe_t::PIPE_V, pipe_t::PIPE_MTE2, event_t::EVENT_ID3);
            asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_MTE2, event_t::EVENT_ID3);
        }
        __gm__ T* xyzSrc = (__gm__ T*)xyz + batch * uint64_t(N) * 3u;
        __ubuf__ T* xyzDst = isHalf ? (__ubuf__ T*)rawH : (__ubuf__ T*)rawF;
        if (xyzAligned && ((uint64_t(xyzSrc) & 31u) == 0u)) {
            asc_copy_gm2ub(xyzDst, xyzSrc, xyzBytes);
        } else {
            asc_copy_gm2ub_align(xyzDst, xyzSrc, xyzBytes);
        }
        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);

        // Prefetch chunk 0 query DMA into qrawSlots[0] overlapped with xyz DMA + AoS->SoA!
        const uint32_t Q0 = uint32_t((qThisBatch < maxQ) ? qThisBatch : maxQ);
        if (qSlotUsed[0]) {
            asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_MTE2, event_t::EVENT_ID4);
            qSlotUsed[0] = false;
        }
        {
            const uint32_t qBytes0 = Q0 * 3u * uint32_t(sizeof(T));
            __gm__ T* qSrc0 = (__gm__ T*)query + gPos * 3u;
            if (((qBytes0 & 31u) == 0u) && ((uint64_t(qSrc0) & 31u) == 0u)) {
                asc_copy_gm2ub(qrawSlots[0], qSrc0, qBytes0);
            } else {
                asc_copy_gm2ub_align(qrawSlots[0], qSrc0, qBytes0);
            }
            asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);
        }

        asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
        if (useVnchw) {
            if constexpr (isHalf) {
                BqVnchwA2S_F16(coords, rawH, tmpTriH, rawSoaH, N_pad);
            } else {
                BqVnchwA2S_F32(coords, rawF, tmpTri, N_pad);
            }
        } else {
            asc_set_mask_count();
            if constexpr (isHalf) {
                const uint8_t c128 = uint8_t(N_pad128 / 128u);
                asc_set_vector_mask(0, 384u);
                asc_reduce((__ubuf__ uint16_t*)(rawSoaH + 0u * N_pad128), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 0u),  c128, 1, 0, 24, 0);
                asc_reduce((__ubuf__ uint16_t*)(rawSoaH + 1u * N_pad128), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 16u), c128, 1, 0, 24, 0);
                asc_reduce((__ubuf__ uint16_t*)(rawSoaH + 2u * N_pad128), (__ubuf__ uint16_t*)rawH, (__ubuf__ uint16_t*)(pat + 32u), c128, 1, 0, 24, 0);
                BqVBar();
                asc_half2float(coordX, rawSoaH + 0u * N_pad128, N_pad);
                asc_half2float(coordY, rawSoaH + 1u * N_pad128, N_pad);
                asc_half2float(coordZ, rawSoaH + 2u * N_pad128, N_pad);
            } else {
                asc_set_vector_mask(0, 192u);
                asc_reduce((__ubuf__ uint32_t*)coordX, (__ubuf__ uint32_t*)rawF, pat + 0u,  uint8_t(R), 1, 0, 24, 0);
                asc_reduce((__ubuf__ uint32_t*)coordY, (__ubuf__ uint32_t*)rawF, pat + 8u,  uint8_t(R), 1, 0, 24, 0);
                asc_reduce((__ubuf__ uint32_t*)coordZ, (__ubuf__ uint32_t*)rawF, pat + 16u, uint8_t(R), 1, 0, 24, 0);
            }
            BqVBar();
        }

        // Speculatively issue work = |x|^2 - radius2 and normOK check with ZERO V->S stall!
        bool batchCertPending = false;
        float batchXCap = 0.0f;
        if (!tinyDirectOnly && assumedCap > 0.0f) {
            if (needSVForEq) {
                asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_V, event_t::EVENT_ID1);
                needSVForEq = false;
            }
            BqIssueWorkAndSpecCert(work, dist, coords, safeBuf, onesBuf, normOK, N_pad, R, radius2, assumedCap);
            batchCertPending = true;
            batchXCap = assumedCap;
        }

        uint32_t qSlot = 0u;
        for (uint64_t qOff = 0u; qOff < qThisBatch; qOff += maxQ) {
            const uint32_t Q = uint32_t((qThisBatch - qOff < maxQ) ? (qThisBatch - qOff) : maxQ);
            const uint64_t firstRow = gPos + qOff;
            const event_t qEv = (qSlot == 0u) ? event_t::EVENT_ID4 : event_t::EVENT_ID7;

            // Wait for this chunk's already-prefetched query DMA!
            asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, qEv);
            __ubuf__ T* qCur = qrawSlots[qSlot];
            float qxArr[16], qyArr[16], qzArr[16], qnorm[16];
            float maxQNorm = 0.0f;
            bool qValid = (batchXCap > 0.0f);
            const float qLimit = (batchXCap > 64.0f) ? batchXCap : 64.0f;
            for (uint32_t r = 0u; r < Q; ++r) {
                const float qx = static_cast<float>(qCur[r * 3u + 0u]);
                const float qy = static_cast<float>(qCur[r * 3u + 1u]);
                const float qz = static_cast<float>(qCur[r * 3u + 2u]);
                qxArr[r] = qx; qyArr[r] = qy; qzArr[r] = qz;
                const float qn = (qx * qx + qy * qy) + qz * qz;
                qnorm[r] = qn;
                if (!(qn < qLimit)) qValid = false;
                if (qn > maxQNorm) maxQNorm = qn;
            }
            // Release current query slot immediately for ping-pong reuse!
            asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_MTE2, qEv);
            qSlotUsed[qSlot] = true;

            // Prefetch NEXT chunk's query DMA into alternate slot behind PIPE_V compute!
            const uint64_t nextQOff = qOff + maxQ;
            const uint32_t nextQSlot = qSlot ^ 1u;
            if (nextQOff < qThisBatch) {
                const event_t nqEv = (nextQSlot == 0u) ? event_t::EVENT_ID4 : event_t::EVENT_ID7;
                if (qSlotUsed[nextQSlot]) {
                    asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_MTE2, nqEv);
                    qSlotUsed[nextQSlot] = false;
                }
                const uint32_t nextQ = uint32_t((qThisBatch - nextQOff < maxQ) ? (qThisBatch - nextQOff) : maxQ);
                const uint32_t nqBytes = nextQ * 3u * uint32_t(sizeof(T));
                __gm__ T* nqSrc = (__gm__ T*)query + (gPos + nextQOff) * 3u;
                if (((nqBytes & 31u) == 0u) && ((uint64_t(nqSrc) & 31u) == 0u)) {
                    asc_copy_gm2ub(qrawSlots[nextQSlot], nqSrc, nqBytes);
                } else {
                    asc_copy_gm2ub_align(qrawSlots[nextQSlot], nqSrc, nqBytes);
                }
                asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, nqEv);
            }
            qSlot = nextQSlot;

            float effCap = (batchXCap > maxQNorm) ? batchXCap : maxQNorm;
            if (radius2 > effCap) effCap = radius2;
            const float eps = effCap * 0x1p-16f;
            bool tryExpanded = !tinyDirectOnly && qValid && (effCap <= 65536.0f) && (eps <= radius2 * 0.5f);

            asc_set_mask_norm();
            asc_set_vector_mask(0, ALL1);
            bool usedDirect = false;
            if (__builtin_expect(tryExpanded, 1)) {
                const uint32_t words = Q * WPR;
                const uint32_t groups = (words + 63u) >> 6;
                for (uint32_t r = 0u; r < Q; ++r) {
                    asc_add_scalar(dist + r * N_pad, work, qnorm[r], uint8_t(R), 1, 1, 8, 8);
                }
                BqVBar();
                for (uint32_t r = 0u; r < Q; ++r) {
                    asc_axpy(dist + r * N_pad, coordX, -2.0f * qxArr[r], uint8_t(R), 1, 1, 8, 8);
                }
                BqVBar();
                for (uint32_t r = 0u; r < Q; ++r) {
                    asc_axpy(dist + r * N_pad, coordY, -2.0f * qyArr[r], uint8_t(R), 1, 1, 8, 8);
                }
                BqVBar();
                for (uint32_t r = 0u; r < Q; ++r) {
                    asc_axpy(dist + r * N_pad, coordZ, -2.0f * qzArr[r], uint8_t(R), 1, 1, 8, 8);
                }
                BqVBar();
                if (needSVForEq) {
                    asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_V, event_t::EVENT_ID1);
                    needSVForEq = false;
                }
                if (!maskAligned) {
                    asc_duplicate((__ubuf__ int32_t*)masks, int32_t(0), uint8_t(groups), 1, 8);
                    asc_duplicate((__ubuf__ int32_t*)highMask, int32_t(0), uint8_t(groups), 1, 8);
                    BqVBar();
                } else if ((words & 63u) != 0u) {
                    const uint32_t lastGroup = (groups - 1u) << 6;
                    asc_duplicate((__ubuf__ int32_t*)masks + lastGroup, int32_t(0), 1, 1, 8);
                    asc_duplicate((__ubuf__ int32_t*)highMask + lastGroup, int32_t(0), 1, 1, 8);
                    BqVBar();
                }
                if (maskAligned) {
                    const uint32_t totRep = Q * R;
                    BqLtScalarBatch(masks, dist, -eps, totRep);
                    BqLtScalarBatch(highMask, dist, eps, totRep);
                } else {
                    for (uint32_t r = 0u; r < Q; ++r) {
                        asc_lt_scalar(masks + r * MP, dist + r * N_pad, -eps, uint8_t(R), 1, 1, 8, 8);
                        asc_lt_scalar(highMask + r * MP, dist + r * N_pad, eps, uint8_t(R), 1, 1, 8, 8);
                    }
                }
                BqVBar();
                asc_eq((__ubuf__ uint8_t*)equal, (__ubuf__ int32_t*)masks, (__ubuf__ int32_t*)highMask,
                       uint8_t(groups), 1, 1, 1, 8, 8, 8);
                asc_sync_notify(pipe_t::PIPE_V, pipe_t::PIPE_S, event_t::EVENT_ID6);
                asc_set_vector_mask(mK1, mK0);
                asc_duplicate(compactH, static_cast<half>(0.0f), uint8_t(Q), 1, uint16_t(N_stride / 16u));
                asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_S, event_t::EVENT_ID6);

                bool certOK = true;
                if (batchCertPending) {
                    batchCertPending = false;
                    if (__builtin_expect(normOK[0] != ALL1, 0)) {
                        certOK = false;
                        assumedCap = BqNextAssumedCap(assumedCap, radius2);
                        batchXCap = 0.0f;
                    }
                }
                if (__builtin_expect(certOK, 1)) {
                    uint64_t same = ALL1;
                    for (uint32_t g = 0u; g < groups; ++g) same &= equal[g];
                    if (__builtin_expect(same != ALL1, 0)) {
                        BqFixDirtyWordsResident(coords, N_pad, N, qxArr, qyArr, qzArr,
                                                (__ubuf__ uint32_t*)masks, (__ubuf__ uint32_t*)highMask,
                                                equal, groups, Q, WPR, radius2);
                        BqSyncSV();
                    }
                    asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_V, event_t::EVENT_ID1);
                    needSVForEq = true;
                    BqVBar();
                } else {
                    asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_V, event_t::EVENT_ID1);
                    asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_V, event_t::EVENT_ID1);
                    usedDirect = true;
                }
            } else {
                usedDirect = true;
            }

            if (__builtin_expect(usedDirect, 0)) {
                asc_set_mask_norm();
                asc_set_vector_mask(0, ALL1);
                if (needSVForEq) {
                    asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_V, event_t::EVENT_ID1);
                    needSVForEq = false;
                }
                uint32_t subMax = 65536u / (3u * N_pad * 4u);
                if (subMax == 0u) subMax = 1u;
                for (uint32_t r0 = 0u; r0 < Q; r0 += subMax) {
                    const uint32_t subQ = (Q - r0 < subMax) ? (Q - r0) : subMax;
                    __ubuf__ float* sDx = dist;
                    __ubuf__ float* sDy = dist + subQ * N_pad;
                    __ubuf__ float* sDz = dist + 2u * subQ * N_pad;
                    for (uint32_t s = 0u; s < subQ; ++s) {
                        asc_add_scalar(sDx + s * N_pad, coordX, -qxArr[r0 + s], uint8_t(R), 1, 1, 8, 8);
                        asc_add_scalar(sDy + s * N_pad, coordY, -qyArr[r0 + s], uint8_t(R), 1, 1, 8, 8);
                        asc_add_scalar(sDz + s * N_pad, coordZ, -qzArr[r0 + s], uint8_t(R), 1, 1, 8, 8);
                    }
                    BqVBar();
                    const uint8_t sRep = uint8_t(subQ * R);
                    asc_mul(sDx, sDx, sDx, sRep, 1, 1, 1, 8, 8, 8);
                    asc_mul(sDy, sDy, sDy, sRep, 1, 1, 1, 8, 8, 8);
                    asc_mul(sDz, sDz, sDz, sRep, 1, 1, 1, 8, 8, 8);
                    BqVBar();
                    asc_add(sDx, sDx, sDy, sRep, 1, 1, 1, 8, 8, 8);
                    BqVBar();
                    asc_add(sDx, sDx, sDz, sRep, 1, 1, 1, 8, 8, 8);
                    BqVBar();
                    if (maskAligned) {
                        asc_lt_scalar(masks + r0 * MP, sDx, radius2, sRep, 1, 1, 8, 8);
                    } else {
                        for (uint32_t s = 0u; s < subQ; ++s) {
                            asc_lt_scalar(masks + (r0 + s) * MP, sDx + s * N_pad, radius2, uint8_t(R), 1, 1, 8, 8);
                        }
                    }
                    BqVBar();
                }
                asc_set_vector_mask(mK1, mK0);
                asc_duplicate(compactH, static_cast<half>(0.0f), uint8_t(Q), 1, uint16_t(N_stride / 16u));
                BqVBar();
            }

            asc_set_mask_count();
            asc_set_vector_mask(0, N);
            for (uint32_t r = 0u; r < Q; ++r) {
                asc_reduce((__ubuf__ uint16_t*)(compactH + r * N_stride), (__ubuf__ uint16_t*)idxH,
                           (__ubuf__ uint16_t*)(masks + r * MP), 1, 1, 0, 8, 8);
            }
            BqVBar();

            asc_set_mask_norm();
            asc_set_vector_mask(0, ALL1);
            for (uint32_t r = 0u; r < Q; ++r) {
                asc_brcb((__ubuf__ uint16_t*)(firstH + r * 128u), (__ubuf__ uint16_t*)(compactH + r * N_stride), 1, 8, 1);
            }
            BqVBar();

            if (!firstChunkEver) {
                asc_sync_notify(pipe_t::PIPE_MTE3, pipe_t::PIPE_V, event_t::EVENT_ID5);
                asc_sync_wait(pipe_t::PIPE_MTE3, pipe_t::PIPE_V, event_t::EVENT_ID5);
            }
            asc_set_vector_mask(mK1, mK0);
            asc_max(denseH, compactH, firstH, uint8_t(Q), 1, 1, 0, uint8_t(K_hpad / 16u), uint8_t(N_stride / 16u), 8);
            BqVBar();
            asc_set_vector_mask(0, mK0);
            asc_half2int32_rn(out, denseH, uint8_t(Q), 1, 1, uint16_t(K_pad / 8u), uint16_t(K_hpad / 16u));
            if (K > 64u) {
                asc_set_vector_mask(0, mK1);
                asc_half2int32_rn(out + 64u, denseH + 64u, uint8_t(Q), 1, 1, uint16_t(K_pad / 8u), uint16_t(K_hpad / 16u));
            }
            BqSyncVMte3();

            __gm__ int32_t* outGm = (__gm__ int32_t*)output + firstRow * uint64_t(K);
            if (((K & 7u) == 0u) && ((uint64_t(outGm) & 31u) == 0u)) {
                asc_copy_ub2gm(outGm, out, Q * K * 4u);
            } else {
                asc_copy_ub2gm_align(outGm, out, uint16_t(Q), K * 4u, 0, 0, 0, 0);
            }
            firstChunkEver = false;
        }
        gPos += qThisBatch;
    }
    // Balance any pending async flags cleanly for synccheck!
    if (qSlotUsed[0]) asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_MTE2, event_t::EVENT_ID4);
    if (qSlotUsed[1]) asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_MTE2, event_t::EVENT_ID7);
    if (needSVForEq)  asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_V, event_t::EVENT_ID1);
    asc_set_mask_norm();
    asc_set_vector_mask(ALL1, ALL1);
}

// ============================================================================
// Mode 11 (AIV_ONLY, 40/48 cores): r96_general_v2 GeneralFastTiledLargeN<T>
//   - N<=1024 (singleTile, K>128, e.g. g14): 100% pure PIPE_V compaction (ZERO scalar hit/pad loop!)
//   - N>1024: Q_CAP=16 + double-buffered MTE2 + VNCHWCONV + speculative certified VAXPY
//             + PIPE_V zeroMask collapse (1 UB load skips 2048 pts / 2 full queries!)
//             + 32-bit __builtin_ctz on ONLY guaranteed non-zero words + uint64 paired pad!
// ============================================================================
template <class T>
__aicore__ inline void GeneralFastTiledLargeN(GM_ADDR xyz, GM_ADDR query, GM_ADDR output,
                                              const BallQueryTilingData& d) {
    constexpr bool isHalf = IsSameType<T, half>::value;
    constexpr uint64_t ALL1 = ~0ull;
    constexpr uint32_t TILE = 1024u;
    constexpr uint32_t Q_CAP = 16u;

    const uint64_t N = d.numPoints;
    const uint64_t M = d.numQueries;
    const uint32_t K = uint32_t(d.nsample);
    const uint64_t totalQ = d.totalQueries;
    const float radius2 = d.radiusSquared;

    const uint32_t bid = uint32_t(GetBlockIdx());
    const uint32_t blkNum = uint32_t(GetBlockNum());
    const uint64_t baseQ = totalQ / blkNum;
    const uint64_t remQ  = totalQ % blkNum;
    const uint64_t gStart = uint64_t(bid) * baseQ + (bid < remQ ? bid : remQ);
    const uint64_t gCount = baseQ + (bid < remQ ? 1u : 0u);
    if (gCount == 0u) return;
    const uint64_t gEnd = gStart + gCount;

    const uint32_t K_pad = (K + 7u) / 8u * 8u;
    uint32_t Q_MAX = 4096u / K_pad;
    if (Q_MAX > Q_CAP) Q_MAX = Q_CAP;
    if (Q_MAX == 0u) Q_MAX = 1u;

    // 0%-bank-conflict static UB layout (141,824 B = 138.5 KB < 184 KB!)
    constexpr uint32_t kQraw     = 0u;       // 256 B
    constexpr uint32_t kPat      = 256u;     // 256 B
    constexpr uint32_t kOut      = 512u;     // 16384 B (4096 int32 -> supports K<=4096!)
    constexpr uint32_t kMasks    = 16896u;   // 2048 B (0 mod 512; 16*128B low masks)
    constexpr uint32_t kHighMask = 18944u;   // 2048 B (0 mod 512; 16*128B high masks)
    constexpr uint32_t kEqBuf    = 20992u;   // 1280 B (safe[256]+ones[256]+normOK[256]+equal[256]+zeroMask[256])
    constexpr uint32_t kCoords   = 22784u;   // 12288 B (256 mod 512; 3*1024 floats)
    constexpr uint32_t kWork     = 35072u;   // 4096 B (256 mod 512; |x|^2 - r^2)
    constexpr uint32_t kTmpTri   = 39168u;   // 12288 B (256 mod 512; f32 tmpTri / f16 tmpTriH+soaH)
    constexpr uint32_t kRaw0     = 51712u;   // 12288 B (0 mod 512; ping-pong slot 0)
    constexpr uint32_t kRaw1     = 64000u;   // 12288 B (0 mod 512; ping-pong slot 1; aliases idx32/compact32/first32 when singleTile)
    constexpr uint32_t kDist     = 76288u;   // 65536 B (0 mod 512; 16*1024 floats; ends 141,824 B)

    __ubuf__ T* qrawBuf        = BQ_UB(T, kQraw);
    __ubuf__ uint32_t* pat     = BQ_UB(uint32_t, kPat);
    __ubuf__ int32_t* out      = BQ_UB(int32_t, kOut);
    __ubuf__ uint8_t* lowMasks = BQ_UB(uint8_t, kMasks);
    __ubuf__ uint8_t* hiMasks  = BQ_UB(uint8_t, kHighMask);
    __ubuf__ uint8_t* safeBuf  = BQ_UB(uint8_t, kEqBuf + 0u);
    __ubuf__ int32_t* onesBuf  = BQ_UB(int32_t, kEqBuf + 256u);
    __ubuf__ uint64_t* normOK  = BQ_UB(uint64_t, kEqBuf + 512u);
    __ubuf__ uint64_t* equal   = BQ_UB(uint64_t, kEqBuf + 768u);
    __ubuf__ uint64_t* zMask64 = BQ_UB(uint64_t, kEqBuf + 1024u);
    __ubuf__ uint32_t* zMask32 = BQ_UB(uint32_t, kEqBuf + 1024u);
    __ubuf__ float* coords     = BQ_UB(float, kCoords);
    __ubuf__ float* work       = BQ_UB(float, kWork);
    __ubuf__ float* tmpTri     = BQ_UB(float, kTmpTri);
    __ubuf__ half* tmpTriH     = BQ_UB(half, kTmpTri);
    __ubuf__ half* soaH        = BQ_UB(half, kTmpTri + 6144u);
    __ubuf__ T* rawSlots[2]    = { BQ_UB(T, kRaw0), BQ_UB(T, kRaw1) };
    __ubuf__ int32_t* idx32    = BQ_UB(int32_t, kRaw1 + 0u);
    __ubuf__ int32_t* comp32   = BQ_UB(int32_t, kRaw1 + 4096u);
    __ubuf__ int32_t* first32  = BQ_UB(int32_t, kRaw1 + 8192u);
    __ubuf__ float* dist       = BQ_UB(float, kDist);

    const bool singleTile = (N <= TILE);
    const bool hasPartialTail = ((N & (TILE - 1u)) != 0u);
    if (singleTile) {
        SeedIdx32(idx32);
    }
    if (hasPartialTail) {
        if constexpr (isHalf) InitPattern16(pat);
        else InitPattern32(pat);
    }
    if (singleTile || hasPartialTail) {
        BqSyncSV();
    }
    asc_set_mask_norm();
    asc_set_vector_mask(0, ALL1);
    asc_duplicate(onesBuf, int32_t(-1), 1, 1, 8);
    if (singleTile) {
        #pragma unroll
        for (uint32_t span = 8u; span < TILE; span *= 2u) {
            asc_add_scalar(idx32 + span, idx32, int32_t(span), span);
            BqVBar();
        }
    } else {
        BqVBar();
    }

    bool firstGroup = true;
    bool slotNeedWait[2] = { false, false };
    float assumedCap = (radius2 > 0.0f && radius2 <= 65536.0f) ? 4.0f : 0.0f;

    uint64_t gPos = gStart;
    while (gPos < gEnd) {
        const uint64_t batch = gPos / M;
        const uint64_t qInBatch = gPos % M;
        const uint64_t remInBatch = M - qInBatch;
        const uint64_t qThisBatch = (gEnd - gPos < remInBatch) ? (gEnd - gPos) : remInBatch;
        bool batchCached = false;
        bool batchCertPending = false;
        float cachedXCap = 0.0f;

        for (uint64_t qOff = 0u; qOff < qThisBatch; qOff += Q_MAX) {
            const uint32_t Q = uint32_t((qThisBatch - qOff < Q_MAX) ? (qThisBatch - qOff) : Q_MAX);
            const uint64_t firstRow = gPos + qOff;
            if (!firstGroup) {
                asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_MTE2, event_t::EVENT_ID4);
                asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_MTE2, event_t::EVENT_ID4);
            }
            const uint32_t qBytes = Q * 3u * uint32_t(sizeof(T));
            __gm__ T* qSrc = (__gm__ T*)query + firstRow * 3u;
            if (((qBytes & 31u) == 0u) && ((uint64_t(qSrc) & 31u) == 0u)) {
                asc_copy_gm2ub(qrawBuf, qSrc, qBytes);
            } else {
                asc_copy_gm2ub_align(qrawBuf, qSrc, qBytes);
            }
            asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);

            // For multi-tile N > 1024, overlap tile 0 MTE2 with qraw load & scalar prep!
            uint32_t curSlot = 0u;
            bool curInFlight = false;
            if (!singleTile) {
                if (slotNeedWait[0]) {
                    asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_MTE2, event_t::EVENT_ID2);
                    slotNeedWait[0] = false;
                }
                const uint32_t tBytes0 = TILE * 3u * uint32_t(sizeof(T));
                __gm__ T* tSrc0 = (__gm__ T*)xyz + (batch * N) * 3u;
                if ((uint64_t(tSrc0) & 31u) == 0u) {
                    asc_copy_gm2ub(rawSlots[0], tSrc0, tBytes0);
                } else {
                    asc_copy_gm2ub_align(rawSlots[0], tSrc0, tBytes0);
                }
                asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V, event_t::EVENT_ID0);
                curInFlight = true;
            }

            asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_S, event_t::EVENT_ID4);
            float qxArr[Q_CAP], qyArr[Q_CAP], qzArr[Q_CAP], qnorm[Q_CAP];
            uint32_t found[Q_CAP];
            float maxQNorm = 0.0f;
            bool allQFinite = true;
            for (uint32_t r = 0u; r < Q; ++r) {
                const float qx = static_cast<float>(qrawBuf[r * 3u + 0u]);
                const float qy = static_cast<float>(qrawBuf[r * 3u + 1u]);
                const float qz = static_cast<float>(qrawBuf[r * 3u + 2u]);
                qxArr[r] = qx; qyArr[r] = qy; qzArr[r] = qz;
                const float qn = (qx * qx + qy * qy) + qz * qz;
                qnorm[r] = qn;
                if (!(qn < 4096.0f)) allQFinite = false;
                if (qn > maxQNorm) maxQNorm = qn;
                found[r] = 0u;
            }
            uint32_t activeMask = (1u << Q) - 1u;

            if (!firstGroup) {
                if (singleTile) {
                    asc_sync_notify(pipe_t::PIPE_MTE3, pipe_t::PIPE_V, event_t::EVENT_ID5);
                    asc_sync_wait(pipe_t::PIPE_MTE3, pipe_t::PIPE_V, event_t::EVENT_ID5);
                } else {
                    asc_sync_notify(pipe_t::PIPE_MTE3, pipe_t::PIPE_S, event_t::EVENT_ID5);
                    asc_sync_wait(pipe_t::PIPE_MTE3, pipe_t::PIPE_S, event_t::EVENT_ID5);
                }
            }

            bool nextInFlight = false;
            uint32_t nextSlot = 1u;
            for (uint64_t start = 0u; start < N && activeMask != 0u; start += TILE) {
                const uint32_t cnt = uint32_t((N - start < TILE) ? (N - start) : TILE);
                const uint32_t cnt64 = (cnt + 63u) / 64u * 64u;
                const uint32_t cnt128 = (cnt + 127u) / 128u * 128u;
                const uint32_t R = cnt64 / 64u;
                const uint32_t cntLoad = isHalf ? cnt128 : cnt64;
                const bool isFullTile = (cnt == TILE);
                bool tileCertPending = false;
                float tileAssumedCap = cachedXCap;

                if (!batchCached) {
                    if (!curInFlight) {
                        if (slotNeedWait[curSlot]) {
                            asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_MTE2,
                                          curSlot == 0u ? event_t::EVENT_ID2 : event_t::EVENT_ID3);
                            slotNeedWait[curSlot] = false;
                        }
                        if (cnt < cntLoad) {
                            asc_set_mask_norm(); asc_set_vector_mask(ALL1, ALL1);
                            if constexpr (isHalf) {
                                const uint32_t zStart = (cnt * 3u) & ~15u;
                                asc_duplicate((__ubuf__ half*)rawSlots[curSlot] + zStart,
                                              static_cast<half>(0.0f), cntLoad * 3u - zStart);
                            } else {
                                const uint32_t zStart = (cnt * 3u) & ~7u;
                                asc_duplicate((__ubuf__ float*)rawSlots[curSlot] + zStart,
                                              0.0f, cntLoad * 3u - zStart);
                            }
                            const event_t zEv = (curSlot == 0u) ? event_t::EVENT_ID2 : event_t::EVENT_ID3;
                            asc_sync_notify(pipe_t::PIPE_V, pipe_t::PIPE_MTE2, zEv);
                            asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_MTE2, zEv);
                        }
                        const uint32_t tBytes = cnt * 3u * uint32_t(sizeof(T));
                        __gm__ T* tSrc = (__gm__ T*)xyz + (batch * N + start) * 3u;
                        if (((tBytes & 31u) == 0u) && ((uint64_t(tSrc) & 31u) == 0u)) {
                            asc_copy_gm2ub(rawSlots[curSlot], tSrc, tBytes);
                        } else {
                            asc_copy_gm2ub_align(rawSlots[curSlot], tSrc, tBytes);
                        }
                        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V,
                                        curSlot == 0u ? event_t::EVENT_ID0 : event_t::EVENT_ID1);
                        curInFlight = true;
                    }

                    asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V,
                                  curSlot == 0u ? event_t::EVENT_ID0 : event_t::EVENT_ID1);
                    curInFlight = false;

                    // Prefetch next full tile into alternate slot BEFORE PIPE_V compute!
                    const uint64_t nextStart = start + TILE;
                    nextSlot = curSlot ^ 1u;
                    nextInFlight = false;
                    if (nextStart + TILE <= N) {
                        if (slotNeedWait[nextSlot]) {
                            asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_MTE2,
                                          nextSlot == 0u ? event_t::EVENT_ID2 : event_t::EVENT_ID3);
                            slotNeedWait[nextSlot] = false;
                        }
                        const uint32_t tBytesN = TILE * 3u * uint32_t(sizeof(T));
                        __gm__ T* tSrcN = (__gm__ T*)xyz + (batch * N + nextStart) * 3u;
                        if ((uint64_t(tSrcN) & 31u) == 0u) {
                            asc_copy_gm2ub(rawSlots[nextSlot], tSrcN, tBytesN);
                        } else {
                            asc_copy_gm2ub_align(rawSlots[nextSlot], tSrcN, tBytesN);
                        }
                        asc_sync_notify(pipe_t::PIPE_MTE2, pipe_t::PIPE_V,
                                        nextSlot == 0u ? event_t::EVENT_ID0 : event_t::EVENT_ID1);
                        nextInFlight = true;
                    }

                    // AoS -> SoA into coords[0..3*cnt64)
                    if (isFullTile) {
                        if constexpr (isHalf) {
                            BqVnchwA2S_F16(coords, (__ubuf__ half*)rawSlots[curSlot], tmpTriH, soaH, TILE);
                        } else {
                            BqVnchwA2S_F32(coords, (__ubuf__ float*)rawSlots[curSlot], tmpTri, TILE);
                        }
                    } else {
                        asc_set_mask_count();
                        if constexpr (isHalf) {
                            const uint8_t c128 = uint8_t(cnt128 / 128u);
                            asc_set_vector_mask(0, 384u);
                            asc_reduce((__ubuf__ uint16_t*)(soaH + 0u * cnt128), (__ubuf__ uint16_t*)rawSlots[curSlot], (__ubuf__ uint16_t*)(pat + 0u),  c128, 1, 0, 24, 0);
                            asc_reduce((__ubuf__ uint16_t*)(soaH + 1u * cnt128), (__ubuf__ uint16_t*)rawSlots[curSlot], (__ubuf__ uint16_t*)(pat + 16u), c128, 1, 0, 24, 0);
                            asc_reduce((__ubuf__ uint16_t*)(soaH + 2u * cnt128), (__ubuf__ uint16_t*)rawSlots[curSlot], (__ubuf__ uint16_t*)(pat + 32u), c128, 1, 0, 24, 0);
                            BqVBar();
                            asc_half2float(coords + 0u * cnt64, soaH + 0u * cnt128, cnt64);
                            asc_half2float(coords + 1u * cnt64, soaH + 1u * cnt128, cnt64);
                            asc_half2float(coords + 2u * cnt64, soaH + 2u * cnt128, cnt64);
                        } else {
                            asc_set_vector_mask(0, 192u);
                            asc_reduce((__ubuf__ uint32_t*)(coords + 0u * cnt64), (__ubuf__ uint32_t*)rawSlots[curSlot], pat + 0u,  uint8_t(R), 1, 0, 24, 0);
                            asc_reduce((__ubuf__ uint32_t*)(coords + 1u * cnt64), (__ubuf__ uint32_t*)rawSlots[curSlot], pat + 8u,  uint8_t(R), 1, 0, 24, 0);
                            asc_reduce((__ubuf__ uint32_t*)(coords + 2u * cnt64), (__ubuf__ uint32_t*)rawSlots[curSlot], pat + 16u, uint8_t(R), 1, 0, 24, 0);
                        }
                        BqVBar();
                    }
                    asc_sync_notify(pipe_t::PIPE_V, pipe_t::PIPE_MTE2,
                                    curSlot == 0u ? event_t::EVENT_ID2 : event_t::EVENT_ID3);
                    slotNeedWait[curSlot] = true;

                    // Speculatively issue work = |x|^2 - r^2 & normOK check (ZERO V->S stall!)
                    tileAssumedCap = assumedCap;
                    if (tileAssumedCap > 0.0f) {
                        BqIssueWorkAndSpecCert(work, dist, coords, safeBuf, onesBuf, normOK, cnt64, R, radius2, tileAssumedCap);
                        tileCertPending = true;
                    }
                    if (singleTile) {
                        cachedXCap = tileAssumedCap;
                        batchCertPending = tileCertPending;
                        batchCached = true;
                    }
                } else {
                    tileCertPending = batchCertPending;
                    tileAssumedCap = cachedXCap;
                }

                // Pack active query indices
                uint8_t activeIdx[Q_CAP];
                uint32_t activeRows = 0u;
                for (uint32_t r = 0u; r < Q; ++r) {
                    if ((activeMask & (1u << r)) != 0u) {
                        activeIdx[activeRows++] = uint8_t(r);
                    }
                }

                const uint32_t words = activeRows * 32u;
                const uint32_t groups = (words + 63u) >> 6;
                float effCap = (tileAssumedCap > maxQNorm) ? tileAssumedCap : maxQNorm;
                if (radius2 > effCap) effCap = radius2;
                const float eps = effCap * 0x1p-16f;
                const bool tryExpanded = (tileAssumedCap > 0.0f) && allQFinite &&
                                         (effCap <= 65536.0f) && (eps <= radius2 * 0.5f);

                __ubuf__ float* coordX = coords + 0u * cnt64;
                __ubuf__ float* coordY = coords + 1u * cnt64;
                __ubuf__ float* coordZ = coords + 2u * cnt64;

                asc_set_mask_norm();
                asc_set_vector_mask(0, ALL1);
                bool needDirect = false;
                if (__builtin_expect(tryExpanded, 1)) {
                    if (!isFullTile) {
                        asc_duplicate((__ubuf__ int32_t*)lowMasks, int32_t(0), uint8_t(groups), 1, 8);
                        asc_duplicate((__ubuf__ int32_t*)hiMasks, int32_t(0), uint8_t(groups), 1, 8);
                    } else if ((activeRows & 1u) != 0u) {
                        const uint32_t lastGroup = (groups - 1u) << 6;
                        asc_duplicate((__ubuf__ int32_t*)lowMasks + lastGroup, int32_t(0), 1, 1, 8);
                        asc_duplicate((__ubuf__ int32_t*)hiMasks + lastGroup, int32_t(0), 1, 1, 8);
                    }
                    for (uint32_t ar = 0u; ar < activeRows; ++ar) {
                        const uint32_t r = activeIdx[ar];
                        asc_add_scalar(dist + ar * cnt64, work, qnorm[r], uint8_t(R), 1, 1, 8, 8);
                    }
                    BqVBar();
                    for (uint32_t ar = 0u; ar < activeRows; ++ar) {
                        const uint32_t r = activeIdx[ar];
                        asc_axpy(dist + ar * cnt64, coordX, -2.0f * qxArr[r], uint8_t(R), 1, 1, 8, 8);
                    }
                    BqVBar();
                    for (uint32_t ar = 0u; ar < activeRows; ++ar) {
                        const uint32_t r = activeIdx[ar];
                        asc_axpy(dist + ar * cnt64, coordY, -2.0f * qyArr[r], uint8_t(R), 1, 1, 8, 8);
                    }
                    BqVBar();
                    for (uint32_t ar = 0u; ar < activeRows; ++ar) {
                        const uint32_t r = activeIdx[ar];
                        asc_axpy(dist + ar * cnt64, coordZ, -2.0f * qzArr[r], uint8_t(R), 1, 1, 8, 8);
                    }
                    BqVBar();
                    if (isFullTile) {
                        const uint32_t totRep = activeRows * R;
                        BqLtScalarBatch(lowMasks, dist, -eps, totRep);
                        BqLtScalarBatch(hiMasks, dist, eps, totRep);
                    } else {
                        for (uint32_t ar = 0u; ar < activeRows; ++ar) {
                            asc_lt_scalar(lowMasks + ar * 128u, dist + ar * cnt64, -eps, uint8_t(R), 1, 1, 8, 8);
                            asc_lt_scalar(hiMasks + ar * 128u, dist + ar * cnt64, eps, uint8_t(R), 1, 1, 8, 8);
                        }
                    }
                    BqVBar();
                    asc_eq((__ubuf__ uint8_t*)equal, (__ubuf__ int32_t*)lowMasks, (__ubuf__ int32_t*)hiMasks,
                           uint8_t(groups), 1, 1, 1, 8, 8, 8);
                    if (!singleTile) {
                        asc_eq_scalar((__ubuf__ uint8_t*)zMask64, (__ubuf__ int32_t*)lowMasks, int32_t(0),
                                      uint8_t(groups), 1, 1, 8, 8);
                    }
                    // ONE SINGLE V->S sync per tile for normOK + equal + zMask64 + lowMasks!
                    BqSyncVS();

                    bool certOK = true;
                    if (tileCertPending) {
                        if (singleTile) batchCertPending = false;
                        if (__builtin_expect(normOK[0] != ALL1, 0)) {
                            certOK = false;
                            assumedCap = BqNextAssumedCap(assumedCap, radius2);
                            if (singleTile) cachedXCap = 0.0f;
                        }
                    }
                    if (__builtin_expect(certOK, 1)) {
                        uint64_t same = ALL1;
                        for (uint32_t g = 0u; g < groups; ++g) same &= equal[g];
                        if (__builtin_expect(same != ALL1, 0)) {
                            BqFixDirtyWordsTiled(coords, cnt64, cnt, qxArr, qyArr, qzArr, activeIdx,
                                                 (__ubuf__ uint32_t*)lowMasks, (__ubuf__ uint32_t*)hiMasks,
                                                 equal, singleTile ? nullptr : zMask32,
                                                 groups, activeRows, radius2);
                        }
                    } else {
                        // Speculation missed -> discard & fall back to exact direct diff on this tile!
                        asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_V, event_t::EVENT_ID6);
                        asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_V, event_t::EVENT_ID6);
                        needDirect = true;
                    }
                } else {
                    needDirect = true;
                }

                if (__builtin_expect(needDirect, 0)) {
                    asc_set_mask_norm();
                    asc_set_vector_mask(0, ALL1);
                    if (!isFullTile) {
                        asc_duplicate((__ubuf__ int32_t*)lowMasks, int32_t(0), uint8_t(groups), 1, 8);
                    } else if ((activeRows & 1u) != 0u) {
                        const uint32_t lastGroup = (groups - 1u) << 6;
                        asc_duplicate((__ubuf__ int32_t*)lowMasks + lastGroup, int32_t(0), 1, 1, 8);
                    }
                    uint32_t subMax = 65536u / (3u * cnt64 * 4u);
                    if (subMax == 0u) subMax = 1u;
                    for (uint32_t a0 = 0u; a0 < activeRows; a0 += subMax) {
                        const uint32_t subA = (activeRows - a0 < subMax) ? (activeRows - a0) : subMax;
                        __ubuf__ float* sDx = dist;
                        __ubuf__ float* sDy = dist + subA * cnt64;
                        __ubuf__ float* sDz = dist + 2u * subA * cnt64;
                        for (uint32_t s = 0u; s < subA; ++s) {
                            const uint32_t r = activeIdx[a0 + s];
                            asc_add_scalar(sDx + s * cnt64, coordX, -qxArr[r], uint8_t(R), 1, 1, 8, 8);
                            asc_add_scalar(sDy + s * cnt64, coordY, -qyArr[r], uint8_t(R), 1, 1, 8, 8);
                            asc_add_scalar(sDz + s * cnt64, coordZ, -qzArr[r], uint8_t(R), 1, 1, 8, 8);
                        }
                        BqVBar();
                        const uint8_t sRep = uint8_t(subA * R);
                        asc_mul(sDx, sDx, sDx, sRep, 1, 1, 1, 8, 8, 8);
                        asc_mul(sDy, sDy, sDy, sRep, 1, 1, 1, 8, 8, 8);
                        asc_mul(sDz, sDz, sDz, sRep, 1, 1, 1, 8, 8, 8);
                        BqVBar();
                        asc_add(sDx, sDx, sDy, sRep, 1, 1, 1, 8, 8, 8);
                        BqVBar();
                        asc_add(sDx, sDx, sDz, sRep, 1, 1, 1, 8, 8, 8);
                        BqVBar();
                        for (uint32_t s = 0u; s < subA; ++s) {
                            asc_lt_scalar(lowMasks + (a0 + s) * 128u, sDx + s * cnt64, radius2, uint8_t(R), 1, 1, 8, 8);
                        }
                        BqVBar();
                    }
                    if (!singleTile) {
                        asc_eq_scalar((__ubuf__ uint8_t*)zMask64, (__ubuf__ int32_t*)lowMasks, int32_t(0),
                                      uint8_t(groups), 1, 1, 8, 8);
                        BqSyncVS();
                    }
                }

                if (singleTile) {
                    // 100% PURE PIPE_V compaction + padding for ANY K <= 4096 (ZERO scalar hit/pad loops!)
                    if (!needDirect) {
                        asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_V, event_t::EVENT_ID6);
                        asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_V, event_t::EVENT_ID6);
                    }
                    const uint32_t kFirst = (K_pad <= 1024u) ? K_pad : 1024u;
                    const uint32_t full64 = kFirst >> 6;
                    const uint32_t rem64 = kFirst & 63u;
                    const uint64_t remMask = (rem64 != 0u) ? ((1ULL << rem64) - 1ULL) : 0ULL;
                    const uint32_t extra = (K_pad > 1024u) ? (K_pad - 1024u) : 0u;
                    const uint32_t exFull64 = extra >> 6;
                    const uint32_t exRem64 = extra & 63u;
                    const uint64_t exRemMask = (exRem64 != 0u) ? ((1ULL << exRem64) - 1ULL) : 0ULL;
                    const uint8_t dupRep = uint8_t((kFirst + 63u) >> 6);
                    for (uint32_t r = 0u; r < Q; ++r) {
                        asc_set_mask_norm();
                        asc_set_vector_mask(0, ALL1);
                        asc_duplicate(comp32, int32_t(0), dupRep, 1, 8);
                        BqVBar();
                        asc_set_mask_count();
                        asc_set_vector_mask(0, cnt);
                        asc_reduce((__ubuf__ uint32_t*)comp32, (__ubuf__ uint32_t*)idx32,
                                   (__ubuf__ uint32_t*)(lowMasks + r * 128u), 1, 1, 0, 8, 8);
                        BqVBar();
                        asc_set_mask_norm();
                        asc_set_vector_mask(0, ALL1);
                        asc_brcb((__ubuf__ uint32_t*)first32, (__ubuf__ uint32_t*)comp32, 1, 8, 1);
                        BqVBar();
                        __ubuf__ int32_t* outR = out + r * K_pad;
                        if (full64 > 0u) {
                            asc_max(outR, comp32, first32, uint8_t(full64), 1, 1, 0, 8, 8, 0);
                        }
                        if (rem64 > 0u) {
                            asc_set_vector_mask(0, remMask);
                            asc_max(outR + (full64 << 6), comp32 + (full64 << 6), first32, 1, 1, 1, 0, 8, 8, 0);
                            asc_set_vector_mask(0, ALL1);
                        }
                        if (extra > 0u) {
                            if (exFull64 > 0u) {
                                asc_max(outR + 1024u, first32, first32, uint8_t(exFull64), 1, 0, 0, 8, 0, 0);
                            }
                            if (exRem64 > 0u) {
                                asc_set_vector_mask(0, exRemMask);
                                asc_max(outR + 1024u + (exFull64 << 6), first32, first32, 1, 1, 0, 0, 8, 0, 0);
                                asc_set_vector_mask(0, ALL1);
                            }
                        }
                        BqVBar();
                    }
                    activeMask = 0u;
                } else {
                    // Ultra-sparse zeroMask-guided 32-bit __builtin_ctz extraction!
                    // 1 UB load (zMask64[g]) skips 2 ENTIRE queries (2048 points)!
                    const __ubuf__ uint32_t* low32 = (__ubuf__ uint32_t*)lowMasks;
                    const uint32_t nWords32 = (cnt + 31u) >> 5;
                    const uint32_t validWordMask = (nWords32 == 32u) ? 0xFFFFFFFFu : ((1u << nWords32) - 1u);
                    const uint32_t tailBits32 = cnt & 31u;
                    const uint32_t lastMask32 = (tailBits32 != 0u) ? ((1u << tailBits32) - 1u) : 0xFFFFFFFFu;
                    for (uint32_t g = 0u; g < groups; ++g) {
                        const uint64_t nzPair = ~zMask64[g];
                        if (nzPair == 0ULL) continue;
                        for (uint32_t p = 0u; p < 2u; ++p) {
                            const uint32_t ar = (g << 1) + p;
                            if (ar >= activeRows) break;
                            uint32_t nzW = uint32_t(nzPair >> (p << 5)) & validWordMask;
                            if (nzW == 0u) continue;
                            const uint32_t r = activeIdx[ar];
                            uint32_t f = found[r];
                            __ubuf__ int32_t* dstR = out + r * K_pad;
                            const __ubuf__ uint32_t* rowLow = low32 + (ar << 5);
                            while (nzW != 0u) {
                                const uint32_t w = uint32_t(__builtin_ctz(nzW));
                                nzW &= nzW - 1u;
                                uint32_t bits = rowLow[w];
                                if (w + 1u == nWords32) bits &= lastMask32;
                                const int32_t base = int32_t(start) + int32_t(w << 5);
                                while (bits != 0u) {
                                    const uint32_t b = uint32_t(__builtin_ctz(bits));
                                    bits &= bits - 1u;
                                    dstR[f++] = base + int32_t(b);
                                    if (f == K) {
                                        activeMask &= ~(1u << r);
                                        goto done_ar;
                                    }
                                }
                            }
                        done_ar:
                            found[r] = f;
                        }
                    }
                    // Order PIPE_S reads before next tile overwrites masks/equal/zMask64 on PIPE_V
                    asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_V, event_t::EVENT_ID6);
                    asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_V, event_t::EVENT_ID6);
                }

                curSlot = nextSlot;
                curInFlight = nextInFlight;
                nextInFlight = false;
            }

            // Drain any prefetched MTE2 tile if tile loop exited early (activeMask == 0)!
            if (curInFlight) {
                asc_sync_wait(pipe_t::PIPE_MTE2, pipe_t::PIPE_V,
                              curSlot == 0u ? event_t::EVENT_ID0 : event_t::EVENT_ID1);
                curInFlight = false;
            }

            if (singleTile) {
                BqSyncVMte3();
            } else {
                for (uint32_t r = 0u; r < Q; ++r) {
                    uint32_t i = found[r];
                    if (i < K) {
                        __ubuf__ int32_t* dstR = out + r * K_pad;
                        const int32_t pad = (i > 0u) ? dstR[0] : 0;
                        if ((i & 1u) != 0u) {
                            dstR[i++] = pad;
                        }
                        const uint64_t pad64 = uint64_t(uint32_t(pad)) | (uint64_t(uint32_t(pad)) << 32);
                        __ubuf__ uint64_t* dst64 = (__ubuf__ uint64_t*)(dstR + i);
                        const uint32_t pairs = (K - i) >> 1;
                        for (uint32_t p = 0u; p < pairs; ++p) dst64[p] = pad64;
                        i += pairs << 1;
                        if (i < K) dstR[i] = pad;
                    }
                }
                asc_sync_notify(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
                asc_sync_wait(pipe_t::PIPE_S, pipe_t::PIPE_MTE3, event_t::EVENT_ID0);
            }
            __gm__ int32_t* outGm = (__gm__ int32_t*)output + firstRow * uint64_t(K);
            if (((K & 7u) == 0u) && ((uint64_t(outGm) & 31u) == 0u)) {
                asc_copy_ub2gm(outGm, out, Q * K * 4u);
            } else {
                asc_copy_ub2gm_align(outGm, out, uint16_t(Q), K * 4u, 0, 0, 0, 0);
            }
            firstGroup = false;
        }
        gPos += qThisBatch;
    }

    // Balance any outstanding V->MTE2 release flags cleanly for synccheck!
    if (slotNeedWait[0]) asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_MTE2, event_t::EVENT_ID2);
    if (slotNeedWait[1]) asc_sync_wait(pipe_t::PIPE_V, pipe_t::PIPE_MTE2, event_t::EVENT_ID3);
    asc_set_mask_norm();
    asc_set_vector_mask(ALL1, ALL1);
}

template <uint32_t MODE>
__global__ __aicore__ void ball_query(GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR idx,
                                      GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(BallQueryTilingData);
    using T = DTYPE_XYZ;
    if constexpr (MODE == 0) {
        GET_TILING_DATA_WITH_STRUCT(BallQueryTilingData, data, tiling);
        KernelBallQuery<T> op;
        op.Init(xyz, new_xyz, idx, data);
        op.Process();
    } else {
        InitSocState();
        if constexpr (MODE == 1)
            SmallBallQueryV6<T, 64, 8, 8, 8>(xyz, new_xyz, idx, .25f * .25f);
        else if constexpr (MODE == 2)
            BqDenseFour<T>(xyz, new_xyz, idx);
        else if constexpr (MODE == 3)
            Mode5Champ<T, 512, 64, 32, 7>(xyz, new_xyz, idx, .5f * .5f);
        else if constexpr (MODE == 4)
            Case4VnchwPP<T>(xyz, new_xyz, idx, .4f * .4f);
        else if constexpr (MODE == 5)
            Mode5Champ<T, 1024, 128, 64, 13>(xyz, new_xyz, idx, .6f * .6f);
        else if constexpr (MODE == 6)
            BqSeparatedBatch<T>(xyz, new_xyz, idx);
        else if constexpr (MODE == 7)
            Case7SingleMte3<T, 4>(xyz, new_xyz, idx, .2f * .2f);
        else if constexpr (MODE == 8)
            SmallBallQueryV6<T, 128, 32, 8, 8>(xyz, new_xyz, idx, .3f * .3f);
        else if constexpr (MODE == 9) {
            if constexpr (IsSameType<T, half>::value)
                Mode9Champ<T, true, true>(xyz, new_xyz, idx, .5f * .5f);
            else
                Mode9Full2048<T>(xyz, new_xyz, idx, .5f * .5f);
        }
        else if constexpr (MODE == 10 || MODE == 12) {
            const __gm__ uint64_t* tp = (const __gm__ uint64_t*)tiling;
            BallQueryTilingData data;
            data.totalQueries = tp[0];
            data.numPoints = tp[1];
            data.numQueries = tp[2];
            data.nsample = tp[3];
            data.cachePoints = 0u;
            data.queryGroupSize = 0u;
            data.radiusSquared = *((const __gm__ float*)(tp + 5));
            data.reserved = 0u;
            GeneralFastResident<T>(xyz, new_xyz, idx, data);
        } else if constexpr (MODE == 11) {
            const __gm__ uint64_t* tp = (const __gm__ uint64_t*)tiling;
            BallQueryTilingData data;
            data.totalQueries = tp[0];
            data.numPoints = tp[1];
            data.numQueries = tp[2];
            data.nsample = tp[3];
            data.cachePoints = 0u;
            data.queryGroupSize = 0u;
            data.radiusSquared = *((const __gm__ float*)(tp + 5));
            data.reserved = 0u;
            GeneralFastTiledLargeN<T>(xyz, new_xyz, idx, data);
        }
    }
    set_ffts_base_addr(0);
}
