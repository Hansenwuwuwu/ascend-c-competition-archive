#pragma once

#include "kernel_operator.h"
#include "radius_tiling.h"

using namespace AscendC;

template <typename T, uint32_t D> class ResidentRadius {
protected:
    static constexpr uint32_t NX = RadiusResidentLimit(D);
    static constexpr uint32_t TILE = 256, WAVE = 4, MAP = 1024;
    static constexpr uint32_t Q = D == 2 ? 512 : 256;
    static constexpr uint32_t SLOTS = D == 2 ? 2048 : 1024;
    static constexpr uint32_t GRID_CAP = D == 2 ? 4096 : 2048, PREFIX = D == 2 ? 2048 : 1536;
    struct Buffers {
        static constexpr uint32_t STRIDE = (NX + TILE - 1) / TILE * TILE + 8;
        static constexpr uint32_t POINT_WORDS = D * STRIDE + (D + 1) * GRID_CAP;
        float points[POINT_WORDS];
        float raw[D * TILE];
        uint32_t componentMask[D == 3 ? 3 * Q / 32 + 16 : 8];
        float diff[D * TILE * WAVE];
        uint64_t masks[256];
        T yRaw[Q * D];
        float yCast[sizeof(T) == 2 ? Q * D : 8];
        // During scoring this plane holds two packets of 2048 int32 indices.
        int64_t out[2048];
        int32_t packed[SLOTS];
        int32_t queryPattern[MAP];
        int32_t cellBytes[Q], blockRow[256], blockInRow[256], lane[MAP];
        union {
            struct {
                float ax[PREFIX], dist[PREFIX];
            } build;
            int32_t temp[6144];
        };
    };
    static_assert(sizeof(Buffers) <= 191 * 1024, "resident UB exceeds 910B");
    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
    GlobalTensor<T> xGM, yGM;
    GlobalTensor<int32_t> outGM;
    LocalTensor<float> yF;
    uint32_t k, loaded, xBegin, xEnd, listWidth;
    float origin[D], scale[D];
    uint32_t side, sideShift, stride, gridPlane, gridPrefix;
    bool gridReady;
    static constexpr uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }

    template <typename U> __aicore__ inline LocalTensor<U> Buf(uint32_t byteOffset) {
        return arena.Get<U>()[byteOffset / sizeof(U)];
    }

    template <typename U> __aicore__ inline void Load(LocalTensor<U> dst, GlobalTensor<U> src, uint32_t n) {
        DataCopyPad(dst, src, DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(U)), 0, 0, 0},
                    DataCopyPadExtParams<U>{false, 0, 0, 0});
    }

    // Actual interior boundaries live on device. First and last are shape-defined.
    __aicore__ inline uint32_t Boundary(GlobalTensor<int64_t> ptr, uint32_t i, uint32_t len, uint32_t limit) {
        if (!i) return 0;
        if (i >= len - 1) return limit;
        const int64_t v = ptr.GetValue(i);
        return v < 0 ? 0 : v > limit ? limit : static_cast<uint32_t>(v);
    }

    // Counter mode keeps the exact element count for non-block-aligned tails.
    // The caller needs the packed data but never the scalar reduction count.
    __aicore__ inline void Deinterleave(LocalTensor<float> dst, uint32_t pitch, LocalTensor<float> input,
                                        uint32_t count) {
        auto *src = reinterpret_cast<__ubuf__ uint32_t *>(input.GetPhyAddr());
        auto *out = reinterpret_cast<__ubuf__ uint32_t *>(dst.GetPhyAddr());
        SetMaskCount();
        set_vector_mask(0, count);
        if constexpr (D == 2) {
            vreducev2(out, src, src, 1, 1, 1, 8, 0);
            vreducev2(out + pitch, src, src, 1, 1, 2, 8, 0);
        } else {
            auto *bits =
                reinterpret_cast<__ubuf__ uint32_t *>(Buf<uint32_t>(offsetof(Buffers, componentMask)).GetPhyAddr());
            vreducev2(out, src, bits, 1, 1, 0, 8, 0);
            vreducev2(out + pitch, src, bits + 16, 1, 1, 0, 8, 0);
            vreducev2(out + 2 * pitch, src, bits + 8, 1, 1, 0, 8, 0);
        }
        SetMaskNorm();
    }

    __aicore__ inline void Compact(LocalTensor<int32_t> dst, LocalTensor<int32_t> input, LocalTensor<uint8_t> mask,
                                   uint32_t count) {
        auto *out = reinterpret_cast<__ubuf__ uint32_t *>(dst.GetPhyAddr());
        auto *src = reinterpret_cast<__ubuf__ uint32_t *>(input.GetPhyAddr());
        auto *bits = reinterpret_cast<__ubuf__ uint32_t *>(mask.GetPhyAddr());
        SetMaskCount();
        set_vector_mask(0, count);
        vreducev2(out, src, bits, 1, 1, 0, 8, 0);
        SetMaskNorm();
    }

    __aicore__ inline void InitComponentMask() {
        if constexpr (D == 3) {
            auto bits = Buf<uint32_t>(offsetof(Buffers, componentMask));
            // Every third source lane has the same coordinate. Offsets of 16
            // and 8 words select the other phases at 32-byte-aligned addresses.
            constexpr uint32_t words = 3 * Q / 32 + 16;
            uint32_t i = 0;
            for (; i + 2 < words; i += 3) {
                bits.SetValue(i, 0x49249249u);
                bits.SetValue(i + 1, 0x92492492u);
                bits.SetValue(i + 2, 0x24924924u);
            }
            if (i < words) bits.SetValue(i, 0x49249249u);
            if (i + 1 < words) bits.SetValue(i + 1, 0x92492492u);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
    }

    __aicore__ inline void LoadX(uint32_t pos, uint32_t len, uint32_t slot) {
        auto src = Buf<float>(offsetof(Buffers, raw));
        auto soa = Buf<float>(offsetof(Buffers, points));
        if constexpr (sizeof(T) == 2) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            auto h = Buf<half>(offsetof(Buffers, diff));
            Load(h, xGM[(xBegin + pos) * D], len * D);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(src, h, RoundMode::CAST_NONE, len * D);
            PipeBarrier<PIPE_V>();
        } else {
            Load(src, xGM[(xBegin + pos) * D], len * D);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        Deinterleave(soa[slot], stride, src, len * D);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Scan2DWave(uint32_t first, uint32_t num, const uint16_t *active, uint32_t slot, float r2) {
        auto dx = Buf<float>(offsetof(Buffers, diff));
        auto x = Buf<float>(offsetof(Buffers, points));
        auto bits = Buf<uint8_t>(offsetof(Buffers, out));
        const uint32_t plane = num * TILE;
        for (uint32_t i = 0; i < num; ++i) {
            const uint32_t q = active[first + i];
            for (uint32_t d = 0; d < D; ++d)
                Adds<float, false>(dx[d * plane + i * TILE], x[d * stride + slot], -yF.GetValue(q * D + d), 64,
                                   TILE / 64, {1, 1, 8, 8});
        }
        PipeBarrier<PIPE_V>();
        Mul<float, false>(dx, dx, dx, 64, D * plane / 64, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        Add<float, false>(dx, dx, dx[plane], 64, plane / 64, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        CompareScalar<float, uint8_t, false>(bits[first * (TILE / 8)], dx, r2, CMPMODE::LE, 64, plane / 64, {});
        PipeBarrier<PIPE_V>();
    }

    // Compute a 3D scan tile across eight queries per wave. The x blocks
    // repeat across queries; each broadcast block contains one y coordinate.
    __aicore__ inline void Scan3D(uint32_t live, uint32_t count, const uint16_t *active, uint32_t tile, float r2) {
        constexpr uint32_t ROWS = 8;
        auto x = Buf<float>(offsetof(Buffers, points));
        auto ys = Buf<float>(offsetof(Buffers, diff));
        auto offsets = ys[3 * Q].template ReinterpretCast<uint32_t>();
        auto broadcast = ys[4 * Q];
        if (live == count) {
            Deinterleave(ys, Q, yF, count * 3);
        } else {
            for (uint32_t i = 0; i < live; ++i) offsets.SetValue(i, active[i] * 12);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            for (uint32_t d = 0; d < 3; ++d) Gather(ys[d * Q], yF, offsets, d * 4, live);
        }
        PipeBarrier<PIPE_V>();
        auto work = Buf<float>(offsetof(Buffers, temp));
        auto masks = Buf<uint8_t>(offsetof(Buffers, out));
        for (uint32_t first = 0; first < live; first += ROWS) {
            const uint32_t n = Min(ROWS, live - first), plane = n * TILE;
            for (uint32_t d = 0; d < 3; ++d) Brcb(broadcast[d * ROWS * 8], ys[d * Q + first], 1, {1, 8});
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            SetVectorMask<float>(64);
            for (uint32_t d = 0; d < 3; ++d) {
                for (uint32_t h = 0; h < TILE; h += 64) {
                    Sub<float, false>(work[d * plane + h], x[d * stride + tile + h], broadcast[d * ROWS * 8], 64, n,
                                      {1, 1, 0, TILE / 8, 0, 1});
                }
            }
            PipeBarrier<PIPE_V>();
            Mul<float, false>(work, work, work, 64, 3 * plane / 64, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            Add<float, false>(work, work, work[plane], 64, plane / 64, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            Add<float, false>(work, work, work[2 * plane], 64, plane / 64, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            CompareScalar<float, uint8_t, false>(masks[first * TILE / 8], work, r2, CMPMODE::LE, 64, plane / 64, {});
            PipeBarrier<PIPE_V>();
        }
    }

    // Map a coordinate monotonically to a clipped integer bin. Clamp again after
    // conversion to keep addresses in UB for nonfinite query coordinates.
    __aicore__ inline void AxisKeys(LocalTensor<float> src, LocalTensor<float> tmp, LocalTensor<int32_t> keys,
                                    uint32_t d, uint32_t n) {
        Adds(tmp, src, -origin[d], n);
        PipeBarrier<PIPE_V>();
        Muls(tmp, tmp, scale[d], n);
        PipeBarrier<PIPE_V>();
        Maxs(tmp, tmp, 0.f, n);
        PipeBarrier<PIPE_V>();
        Mins(tmp, tmp, static_cast<float>(static_cast<int32_t>(side - 1)), n);
        PipeBarrier<PIPE_V>();
        Cast(keys, tmp, RoundMode::CAST_FLOOR, n);
        PipeBarrier<PIPE_V>();
        Maxs(keys, keys, 0, n);
        PipeBarrier<PIPE_V>();
        Mins(keys, keys, static_cast<int32_t>(side - 1), n);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void GridShape() {
        auto seq = Buf<int32_t>(offsetof(Buffers, temp));
        const uint32_t available = Buffers::POINT_WORDS - D * stride;
        const bool fine = D == 2 && (k <= 8 || available >= (D + 1) * 8192);
        sideShift = D == 2 ? (fine ? 3 : 2) : 1;
        side = 1u << sideShift;
        listWidth = k <= 8 ? (D == 2 ? 64 : 128) : (fine ? 128 : 256);
        gridPlane = (D == 2 ? side * side : side * side * side) * listWidth;
        const int32_t logBlocks = __builtin_ctz(listWidth / 8);
        auto blockRow = Buf<int32_t>(offsetof(Buffers, blockRow));
        auto blockInRow = Buf<int32_t>(offsetof(Buffers, blockInRow));
        CreateVecIndex(seq, 0, 256);
        PipeBarrier<PIPE_V>();
        ShiftRight(blockRow, seq, logBlocks, 256);
        PipeBarrier<PIPE_V>();
        ShiftLeft(blockInRow, blockRow, logBlocks, 256);
        PipeBarrier<PIPE_V>();
        Sub(blockInRow, seq, blockInRow, 256);
        PipeBarrier<PIPE_V>();
        ShiftLeft(blockRow, blockRow, 2, 256);
        ShiftLeft(blockInRow, blockInRow, 5, 256);
        PipeBarrier<PIPE_V>();
    }

    // Invert the grid: each query cell stores the first candidate x indices,
    // already merged in ascending input order. Axis masks include every cell
    // touched by the closed radius box. The final hit test uses squared distance.
    template <bool Classify = false, bool ReusePrefix = false>
    __aicore__ inline void BuildGrid(const RadiusTilingData &t, bool *sparse = nullptr, const float *prefixBox = nullptr) {
        const uint32_t n = Min(k <= 8 ? 1024u : 1536u, xEnd - xBegin);
        gridPrefix = n;
        if constexpr (D == 2 && !ReusePrefix) {
            // GridShape uses this same region for vector index generation.
            // Finish those reads before MTE2 replaces it with interleaved x.
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            auto src = Buf<float>(offsetof(Buffers, temp));
            const uint32_t elems = n * D;
            if constexpr (sizeof(T) == 2) {
                auto h = src[2 * PREFIX].template ReinterpretCast<half>();
                Load(h, xGM[xBegin * D], elems);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(src, h, RoundMode::CAST_NONE, elems);
                PipeBarrier<PIPE_V>();
            } else {
                Load(src, xGM[xBegin * D], elems);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            Deinterleave(Buf<float>(offsetof(Buffers, points)), stride, src, elems);
            PipeBarrier<PIPE_V>();
        } else if constexpr (D != 2) {
            for (uint32_t j = 0; j < n; j += TILE) LoadX(j, Min(TILE, xEnd - xBegin - j), j);
        }
        loaded = Min((n + TILE - 1) / TILE * TILE, xEnd - xBegin);
        auto soa = Buf<float>(offsetof(Buffers, points));
        auto low = Buf<float>(offsetof(Buffers, build.ax));
        auto high = Buf<float>(offsetof(Buffers, build.dist));
        auto seq = Buf<int32_t>(offsetof(Buffers, out));
        auto flags = Buf<uint16_t>(offsetof(Buffers, masks));
        auto bins = Buf<uint16_t>(offsetof(Buffers, diff));
        constexpr uint32_t U16 = (PREFIX + 255) / 256 * 16;
        const uint32_t words = ((n + 255) / 256) * 16;
        // For normal finite r^2, this expands the rounded-difference/square
        // decision by more than its FP32 rounding error. A hit's y lies
        // between these representable endpoints; monotone binning preserves it.
        const float radius = t.r * 1.000002f;
        // Low and high grid edges are open-ended. The extrema only set bin resolution.
        auto extrema = Buf<float>(offsetof(Buffers, out));
        // Reduce full vector repeats on V and fold the unaligned tail separately.
        const uint32_t reps = n / 64, tail = n % 64;
        if constexpr (!ReusePrefix) {
            for (uint32_t d = 0; d < D; ++d) {
                auto x = soa[d * stride];
                if (D == 2 && (k > 8 || Classify)) {
                    auto partial = low[d * 64];
                    WholeReduceMin(partial, x, 64, reps, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                    WholeReduceMax(partial[32], x, 64, reps, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                    if (tail) {
                        WholeReduceMin(extrema[64 + d * 16], x[reps * 64], tail, 1, 1, 1, 8);
                        WholeReduceMax(extrema[72 + d * 16], x[reps * 64], tail, 1, 1, 1, 8);
                    }
                } else {
                    WholeReduceMin(extrema[16 * d], x, D == 2 ? 64 : 32, 1, 1, 1, 8);
                    WholeReduceMax(extrema[16 * d + 8], x, D == 2 ? 64 : 32, 1, 1, 1, 8);
                }
            }
            if (D == 2 && (k > 8 || Classify)) {
                PipeBarrier<PIPE_V>();
                for (uint32_t d = 0; d < D; ++d) {
                    auto partial = low[d * 64];
                    WholeReduceMin(extrema[16 * d], partial, reps, 1, 1, 1, 8);
                    WholeReduceMax(extrema[16 * d + 8], partial[32], reps, 1, 1, 1, 8);
                }
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        }
        for (uint32_t d = 0; d < D; ++d) {
            auto x = soa[d * stride];
            float lo = ReusePrefix ? prefixBox[2*d] : extrema.GetValue(16*d);
            float hi = ReusePrefix ? prefixBox[2*d+1] : extrema.GetValue(16*d+8);
            if (D == 2 && (k > 8 || Classify) && tail) {
                const float tlo = extrema.GetValue(64 + 16 * d), thi = extrema.GetValue(72 + 16 * d);
                lo = tlo < lo ? tlo : lo;
                hi = thi > hi ? thi : hi;
            }
            if (!(lo >= -3.4e38f && hi <= 3.4e38f)) {
                gridReady = false;
                return;
            }
            origin[d] = lo;
            const float span = hi - lo;
            if (!(span <= 3.4e38f)) {
                gridReady = false;
                return;
            }
            scale[d] = span > 1e-20f ? static_cast<float>(static_cast<int32_t>(side)) / span : 1.f;
            if (!(scale[d] >= 1.17549435e-38f)) {
                gridReady = false;
                return;
            }
        }
        if constexpr (Classify) {
            const float w = static_cast<float>(static_cast<int32_t>(side)) / scale[0];
            const float h = static_cast<float>(static_cast<int32_t>(side)) / scale[1];
            // A narrow first slab can be caused by spatial ordering. In either
            // sparse or anisotropic data, continue with a later indexed stage.
            *sparse = !(t.r2 * 3216.9909f >= 4.f * static_cast<float>(static_cast<int32_t>(k)) * w * h &&
                        w >= .35f * h && h >= .35f * w);
            if (*sparse) return;
        }
        for (uint32_t d = 0; d < D; ++d) {
            auto x = soa[d * stride];
            x.SetValue(stride - 1, __builtin_nanf(""));
            Adds(low, x, -radius, n);
            Adds(high, x, radius, n);
            PipeBarrier<PIPE_V>();
            Adds(low, low, -origin[d], n);
            Adds(high, high, -origin[d], n);
            PipeBarrier<PIPE_V>();
            Muls(low, low, scale[d], n);
            Muls(high, high, scale[d], n);
            PipeBarrier<PIPE_V>();
            for (uint32_t b = 0; b < side; ++b) {
                const float key = static_cast<float>(static_cast<int32_t>(b));
                auto target = bins[(d * side + b) * U16];
                auto loMask = flags.template ReinterpretCast<uint8_t>();
                auto hiMask = loMask[U16 * 2];
                if (b == 0) {
                    CompareScalar(target.template ReinterpretCast<uint8_t>(), low, 1.f, CMPMODE::LT, (n + 63) & ~63u);
                } else if (b + 1 == side) {
                    CompareScalar(target.template ReinterpretCast<uint8_t>(), high, key, CMPMODE::GE, (n + 63) & ~63u);
                } else {
                    CompareScalar(loMask, low, key + 1.f, CMPMODE::LT, (n + 63) & ~63u);
                    CompareScalar(hiMask, high, key, CMPMODE::GE, (n + 63) & ~63u);
                    PipeBarrier<PIPE_V>();
                    And(target, flags, flags[U16], words);
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        // Append a full row of dummy candidates. Every reduction now overwrites
        // the entire usable row, including tails left by the preceding cell.
        const uint32_t padded = words * 16;
        const uint32_t pitch = ((padded + listWidth + 255) / 256) * 16;
        const uint32_t cells = gridPlane / listWidth;
        auto cellMasks = Buf<uint16_t>(offsetof(Buffers, temp));
        Duplicate(seq, static_cast<int32_t>((stride - 1) * 4), padded + listWidth);
        Duplicate(cellMasks, static_cast<uint16_t>(0xffff), cells * pitch);
        PipeBarrier<PIPE_V>();
        CreateVecIndex(seq, 0, n);
        PipeBarrier<PIPE_V>();
        ShiftLeft(seq, seq, 2, n);
        PipeBarrier<PIPE_V>();
        const uint8_t maskStep = static_cast<uint8_t>(pitch / 16);
        for (uint32_t line = 0; line < cells / side; ++line) {
            auto row = cellMasks[line * side * pitch];
            And(row, bins, bins[(side + (line & (side - 1))) * U16], static_cast<uint64_t>(words), side,
                {1, 1, 1, maskStep, U16 / 16, 0});
            if constexpr (D == 3) {
                PipeBarrier<PIPE_V>();
                And(row, row, bins[(2 * side + (line >> sideShift)) * U16], static_cast<uint64_t>(words), side,
                    {1, 1, 1, maskStep, maskStep, 0});
            }
        }
        PipeBarrier<PIPE_V>();
        auto table = Buf<int32_t>(offsetof(Buffers, points))[D * stride];
        auto *dst = reinterpret_cast<__ubuf__ uint32_t *>(table.GetPhyAddr());
        auto *src = reinterpret_cast<__ubuf__ uint32_t *>(seq.GetPhyAddr());
        auto *bits = reinterpret_cast<__ubuf__ uint32_t *>(cellMasks.GetPhyAddr());
        SetMaskCount();
        set_vector_mask(0, padded + listWidth);
        for (uint32_t c = 0; c < cells; ++c) {
            vreducev2(dst + c * listWidth, src, bits + c * (pitch / 2), 1, 1, 0, 8, 0);
            PipeBarrier<PIPE_V>();
        }
        SetMaskNorm();
        uint32_t entries = cells * listWidth;
        for (uint32_t d = 0; d < D; ++d)
            Gather(table[(1 + d) * gridPlane].template ReinterpretCast<float>(), soa[d * stride],
                   table.template ReinterpretCast<uint32_t>(), 0, entries);
        PipeBarrier<PIPE_V>();
        ShiftRight(table, table, 2, entries);
        PipeBarrier<PIPE_V>();
        Adds(table, table, static_cast<int32_t>(xBegin), entries);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CellOffsets(uint32_t count) {
        auto ys = Buf<float>(offsetof(Buffers, diff));
        auto normalized = Buf<float>(offsetof(Buffers, temp)), step = normalized[Q];
        const uint32_t rounded = (count + 63) & ~63u;
        Deinterleave(ys, Q, yF, count * D);
        PipeBarrier<PIPE_V>();
        auto indices = Buf<int32_t>(offsetof(Buffers, cellBytes));
        auto keys = step.template ReinterpretCast<int32_t>();
        Duplicate(indices, 0, rounded);
        for (uint32_t d = 0; d < D; ++d) {
            AxisKeys(ys[d * Q], normalized, keys, d, count);
            ShiftLeft(keys, keys, static_cast<int32_t>(d * sideShift), count);
            PipeBarrier<PIPE_V>();
            Add(indices, indices, keys, count);
            PipeBarrier<PIPE_V>();
        }
        Muls(indices, indices, static_cast<int32_t>(4 * listWidth), count);
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t L>
    __aicore__ inline void ScoreWave(uint32_t begin, uint32_t first, uint32_t num, uint32_t slot,
                                     const RadiusTilingData &t) {
        constexpr uint32_t PAIRS = 2048, ROWS = PAIRS / L, BLOCKS = PAIRS / 8;
        auto table = Buf<uint32_t>(offsetof(Buffers, points))[D * stride];
        auto temp = Buf<float>(offsetof(Buffers, temp));
        auto sum = temp;
        auto dx = temp[PAIRS];
        auto j = temp[2 * PAIRS].template ReinterpretCast<int32_t>();
        auto scratch = Buf<int32_t>(offsetof(Buffers, diff))[D * Q];
        auto blk = scratch;
        auto yBroadcast = scratch[BLOCKS].template ReinterpretCast<float>();
        auto rowStarts = scratch[BLOCKS + D * ROWS * 8];
        auto y = Buf<float>(offsetof(Buffers, diff));
        auto qForBlock = Buf<uint32_t>(offsetof(Buffers, blockRow));
        auto blockInRow = Buf<int32_t>(offsetof(Buffers, blockInRow));
        auto cells = Buf<int32_t>(offsetof(Buffers, cellBytes));
        const uint32_t pairs = num * L;
        auto mask = Buf<uint8_t>(offsetof(Buffers, masks))[slot * 1024];
        if constexpr (L == 64)
            Brcb(blk, cells[first], (num + 7) / 8, {1, 8});
        else
            Gather(blk, cells[first], qForBlock, 0, num * L / 8);
        PipeBarrier<PIPE_V>();
        Add(blk, blk, blockInRow, num * L / 8);
        PipeBarrier<PIPE_V>();
        auto addresses = blk.template ReinterpretCast<uint32_t>();
        for (uint32_t d = 0; d < D; ++d) {
            auto v = temp[d * pairs].template ReinterpretCast<uint32_t>();
            Gatherb(v, table[(1 + d) * gridPlane], addresses, pairs / 64, {1, 8});
            Brcb(yBroadcast[d * ROWS * 8], y[d * Q + first], (num + 7) / 8, {1, 8});
        }
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        SetVectorMask<float>(64);
        for (uint32_t d = 0; d < D; ++d) {
            for (uint32_t h = 0; h < L; h += 64) {
                auto v = temp[d * pairs + h];
                Sub<float, false>(v, v, yBroadcast[d * ROWS * 8], 64, num, {1, 1, 0, L / 8, L / 8, 1});
            }
        }
        PipeBarrier<PIPE_V>();
        Mul<float, false>(temp, temp, temp, 64, D * pairs / 64, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        Add<float, false>(sum, sum, temp[pairs], 64, pairs / 64, {1, 1, 1, 8, 8, 8});
        if constexpr (D == 3) {
            PipeBarrier<PIPE_V>();
            Add<float, false>(sum, sum, temp[2 * pairs], 64, pairs / 64, {1, 1, 1, 8, 8, 8});
        }
        PipeBarrier<PIPE_V>();
        CompareScalar<float, uint8_t, false>(mask, sum, t.r2, CMPMODE::LE, 64, pairs / 64, {});
        Gatherb(j.template ReinterpretCast<uint32_t>(), table, addresses, pairs / 64, {1, 8});
        PipeBarrier<PIPE_V>();
        if (t.ignore_same_index && begin + first + num > xBegin && begin + first < xEnd) {
            auto qSeq = yBroadcast.template ReinterpretCast<int32_t>();
            CreateVecIndex(rowStarts[2 * ROWS], static_cast<int32_t>(begin + first), (num + 7) & ~7u);
            PipeBarrier<PIPE_V>();
            Brcb(qSeq, rowStarts[2 * ROWS], (num + 7) / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            // Global indices fit in FP32 exactly throughout the contract.
            Cast(sum, j, RoundMode::CAST_RINT, pairs);
            Cast(yBroadcast, qSeq, RoundMode::CAST_RINT, ((num + 7) & ~7u) * 8);
            PipeBarrier<PIPE_V>();
            for (uint32_t h = 0; h < L; h += 64) Sub(dx[h], sum[h], yBroadcast, 64, num, {1, 1, 0, L / 8, L / 8, 1});
            PipeBarrier<PIPE_V>();
            CompareScalar(mask[512], dx, 0.f, CMPMODE::NE, pairs);
            PipeBarrier<PIPE_V>();
            auto m16 = mask.template ReinterpretCast<uint16_t>();
            And(m16, m16, m16[256], (pairs + 15) / 16);
            PipeBarrier<PIPE_V>();
        }
        auto hits = Buf<int32_t>(offsetof(Buffers, out))[slot * PAIRS];
        Compact(hits, j, mask, pairs);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(slot));
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t L> __aicore__ inline uint32_t HitCount(LocalTensor<uint64_t> bits, uint32_t row) {
        uint32_t n = 0;
#pragma unroll
        for (uint32_t w = 0; w < L / 64; ++w) n += ScalarGetCountOfValue<1>(bits.GetValue(row * (L / 64) + w));
        return n;
    }

    template <uint32_t L>
    __aicore__ inline void CollectWave(uint32_t first, uint32_t num, uint32_t slot, uint16_t *active, uint16_t *found,
                                       uint32_t *resume, uint32_t &firstRef, uint32_t &live) {
        constexpr uint32_t PAIRS = 2048, ROWS = PAIRS / L, BLOCKS = PAIRS / 8;
        auto table = Buf<uint32_t>(offsetof(Buffers, points))[D * stride];
        auto temp = Buf<float>(offsetof(Buffers, temp));
        auto dx = temp[PAIRS];
        auto scratch = Buf<int32_t>(offsetof(Buffers, diff))[D * Q];
        auto rowStarts = scratch[BLOCKS + D * ROWS * 8];
        auto outIx = dx.template ReinterpretCast<int32_t>();
        auto packed = Buf<int32_t>(offsetof(Buffers, packed));
        auto pattern = Buf<uint32_t>(offsetof(Buffers, queryPattern));
        auto lane = Buf<int32_t>(offsetof(Buffers, lane));
        auto cells = Buf<int32_t>(offsetof(Buffers, cellBytes));
        auto mask = Buf<uint8_t>(offsetof(Buffers, masks))[slot * 1024];
        auto hits = Buf<int32_t>(offsetof(Buffers, out))[slot * PAIRS];
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(slot));
        uint32_t prefix = 0;
        auto bits = mask.template ReinterpretCast<uint64_t>();
        auto starts = rowStarts[slot * ROWS];
        // Keep the four independent population counts on the fast path. One
        // 64-bit UB store supplies two consecutive 32-bit byte offsets.
        auto offsetPairs = starts.template ReinterpretCast<uint64_t>();
        uint32_t minCount = L, i = 0;
        for (; i + 4 <= num; i += 4) {
            const uint32_t a = HitCount<L>(bits, i), b = HitCount<L>(bits, i + 1);
            const uint32_t c = HitCount<L>(bits, i + 2), d = HitCount<L>(bits, i + 3);
            const uint32_t mid = prefix + a + b;
            offsetPairs.SetValue(i / 2, (static_cast<uint64_t>((prefix + a) * 4) << 32) | (prefix * 4));
            offsetPairs.SetValue(i / 2 + 1, (static_cast<uint64_t>((mid + c) * 4) << 32) | (mid * 4));
            prefix = mid + c + d;
            minCount = Min(minCount, Min(Min(a, b), Min(c, d)));
        }
        for (; i < num; ++i) {
            const uint32_t n = HitCount<L>(bits, i);
            starts.SetValue(i, prefix * 4);
            prefix += n;
            minCount = Min(minCount, n);
        }
        // A short row resumes the original ordered scan. Consecutive offsets
        // also give its hit count, so rescanning its bitmap is unnecessary.
        if (minCount < k) {
            uint32_t start = 0;
            for (uint32_t i = 0; i < num; ++i) {
                const uint32_t end = i + 1 < num ? starts.GetValue(i + 1) >> 2 : prefix;
                const uint32_t n = end - start;
                if (n < k) {
                    const uint32_t qi = first + i;
                    const uint32_t last = (cells.GetValue(qi) >> 2) + L - 1;
                    const uint32_t next = Min(gridPrefix, table.GetValue(last) - xBegin + 1);
                    found[qi] = n;
                    resume[qi] = next;
                    firstRef = Min(firstRef, next);
                    active[live++] = qi;
                }
                start = end;
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Gather(outIx, rowStarts[slot * ROWS], pattern, 0, num * k);
        PipeBarrier<PIPE_V>();
        Add(outIx, outIx, lane, num * k);
        PipeBarrier<PIPE_V>();
        Gather(packed[first * k], hits, outIx.template ReinterpretCast<uint32_t>(), 0, num * k);
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t L>
    __aicore__ inline uint32_t GridQueries(uint32_t begin, uint32_t count, uint16_t *active, uint16_t *found,
                                           uint32_t *resume, uint32_t &firstRef, const RadiusTilingData &t) {
        constexpr uint32_t ROWS = 2048 / L;
        CellOffsets(count);
        uint32_t live = 0;
        const uint32_t waves = (count + ROWS - 1) / ROWS;
        // The query output plane temporarily holds both packets of compacted j values. Score wave i
        // on V while S reads the previous wave's masks and finds its row offsets.
        for (uint32_t wave = 0; wave <= waves; ++wave) {
            if (wave < waves) {
                const uint32_t first = wave * ROWS;
                ScoreWave<L>(begin, first, Min(ROWS, count - first), wave & 1, t);
            }
            if (wave) {
                const uint32_t first = (wave - 1) * ROWS;
                CollectWave<L>(first, Min(ROWS, count - first), (wave - 1) & 1, active, found, resume, firstRef, live);
            }
        }
        return live;
    }

    __aicore__ inline void Group(uint32_t begin, uint32_t count, const RadiusTilingData &t) {
        auto raw = Buf<T>(offsetof(Buffers, yRaw));
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        Load(raw, yGM[begin * D], count * D);
        auto out = Buf<int32_t>(offsetof(Buffers, out));
        auto oq = out.template ReinterpretCast<int64_t>();
        auto oj = Buf<int64_t>(offsetof(Buffers, temp));
        if (!gridReady) Duplicate(Buf<int32_t>(offsetof(Buffers, packed)), -1, count * k);
        if constexpr (sizeof(T) == 2) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            yF = Buf<float>(offsetof(Buffers, yCast));
            Cast(yF, raw, RoundMode::CAST_NONE, count * D);
            // Deinterleave reads the widened values on the vector pipe.
            PipeBarrier<PIPE_V>();
        } else {
            yF = raw.template ReinterpretCast<float>();
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        // The previous group's DMA can drain while this group's y is loaded.
        // ScoreWave reuses the query output plane for its two result packets.
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        if (!gridReady) {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        }
        uint16_t active[Q], found[Q];
        uint32_t resume[Q];
        const uint32_t size = xEnd - xBegin;
        uint32_t live = count, firstRef = 0;
        if (gridReady) {
            firstRef = size;
            if (listWidth == 64)
                live = GridQueries<64>(begin, count, active, found, resume, firstRef, t);
            else if (listWidth == 128)
                live = GridQueries<128>(begin, count, active, found, resume, firstRef, t);
            else
                live = GridQueries<256>(begin, count, active, found, resume, firstRef, t);
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                active[i] = i;
                found[i] = 0;
                resume[i] = 0;
            }
        }
        for (uint32_t pos = firstRef & ~(TILE - 1); pos < size && firstRef < size && live && t.r > 0; pos += TILE) {
            // A skewed batch can exceed the host's average size bound. Keep its
            // prefix resident and stream successive overflow tiles in the final slot.
            const uint32_t lastSlot = (NX - 1) / TILE * TILE;
            const uint32_t slot = Min(pos, lastSlot);
            const uint32_t len = Min(TILE, size - pos);
            if (pos >= loaded || (pos >= lastSlot && size > NX)) {
                LoadX(pos, len, slot);
                loaded = pos + len;
            }
            SetMaskNorm();
            SetVectorMask<float>(64);
            if constexpr (D == 3) {
                Scan3D(live, count, active, slot, t.r2);
            } else {
                for (uint32_t first = 0; first < live; first += WAVE)
                    Scan2DWave(first, Min(WAVE, live - first), active, slot, t.r2);
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const auto bits = Buf<uint64_t>(offsetof(Buffers, out));
            uint32_t remaining = 0;
            for (uint32_t i = 0; i < live; ++i) {
                const uint32_t qi = active[i], q = begin + qi, base = xBegin + pos, row = qi * k;
                if constexpr (D == 3) {
                    // One tile produces exactly four mask words. Sparse 3D
                    // queries often skip a whole tile without changing their row.
                    const uint32_t maskBase = i * (TILE / 64);
                    const uint64_t any = bits.GetValue(maskBase) | bits.GetValue(maskBase + 1) |
                                         bits.GetValue(maskBase + 2) | bits.GetValue(maskBase + 3);
                    if (!any) {
                        active[remaining++] = qi;
                        continue;
                    }
                }
                uint32_t hits = found[qi];
                for (uint32_t w = 0; w * 64 < len && hits < k; ++w) {
                    uint64_t mask = bits.GetValue(i * (TILE / 64) + w);
                    const uint32_t wordStart = pos + 64 * w;
                    if (wordStart + 64 <= resume[qi]) continue;
                    if (wordStart < resume[qi]) mask &= ~0ull << (resume[qi] - wordStart);
                    const uint32_t left = len - w * 64;
                    if (left < 64) mask &= (1ull << left) - 1;
                    if (t.ignore_same_index && q - base - 64 * w < 64) mask &= ~(1ull << ((q - base) & 63));
                    while (mask && hits < k) {
                        Buf<int32_t>(offsetof(Buffers, packed))
                            .SetValue(row + hits, base + 64 * w + __builtin_ctzll(mask));
                        ++hits;
                        mask &= mask - 1;
                    }
                }
                found[qi] = hits;
                if (hits < k) active[remaining++] = qi;
            }
            live = remaining;
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        if (gridReady && live) {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t i = 0; i < live; ++i) {
                const uint32_t q = active[i];
                for (uint32_t h = found[q]; h < k; ++h) Buf<int32_t>(offsetof(Buffers, packed)).SetValue(q * k + h, -1);
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        auto packed = Buf<int32_t>(offsetof(Buffers, packed));
        auto tmp = Buf<int32_t>(offsetof(Buffers, temp));
        const uint32_t slots = count * k;
        // Expand in bounded spans using the same row map as CollectWave.  The
        // distance tile is now dead and provides the second int64 output plane.
        auto q32 = tmp[2 * SLOTS];
        const uint32_t span = (MAP / k) & ~7u;
        for (uint32_t i = 0; i < count; i += span) {
            const uint32_t n = Min(span, count - i) * k;
            ShiftRight(q32[i * k], Buf<int32_t>(offsetof(Buffers, queryPattern)), 2, n);
            PipeBarrier<PIPE_V>();
            Adds(q32[i * k], q32[i * k], static_cast<int32_t>(begin + i), n);
        }
        if (live) {
            ShiftRight(tmp, packed, 31, slots);
            PipeBarrier<PIPE_V>();
            auto q16 = q32.template ReinterpretCast<uint16_t>();
            Or(q16, q16, tmp.template ReinterpretCast<uint16_t>(), slots * 2);
        }
        PipeBarrier<PIPE_V>();
        Cast(oq, q32, RoundMode::CAST_NONE, slots);
        Cast(oj, packed, RoundMode::CAST_NONE, slots);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const DataCopyExtParams cp{1, count * k * 8, 0, 0, 0};
        DataCopyPad(outGM[2 * begin * k], out, cp);
        DataCopyPad(outGM[2 * (static_cast<uint32_t>(t.m) + begin) * k], tmp, cp);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    }

public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR y, GM_ADDR px, GM_ADDR py, GM_ADDR dst, const RadiusTilingData &t) {
        const uint32_t m = t.m, core = GetBlockIdx(), cores = t.used_cores;
        const uint32_t begin = m * core / cores, end = m * (core + 1) / cores;
        k = t.max_num_neighbors;
        xGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(x));
        yGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(y));
        outGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(dst));
        GlobalTensor<int64_t> ptrX, ptrY;
        ptrX.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(px));
        ptrY.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(py));
        pipe.InitBuffer(arena, sizeof(Buffers));
        InitComponentMask();
        auto row = Buf<int32_t>(offsetof(Buffers, queryPattern));
        auto lane = Buf<int32_t>(offsetof(Buffers, lane));
        auto seq = Buf<int32_t>(offsetof(Buffers, temp));
        if ((k & (k - 1)) == 0) {
            const int32_t shift = __builtin_ctz(k);
            CreateVecIndex(seq, 0, MAP);
            PipeBarrier<PIPE_V>();
            ShiftRight(row, seq, shift, MAP);
            PipeBarrier<PIPE_V>();
            ShiftLeft(lane, row, shift, MAP);
            PipeBarrier<PIPE_V>();
            Sub(lane, seq, lane, MAP);
            PipeBarrier<PIPE_V>();
            ShiftLeft(row, row, 2, MAP);
            ShiftLeft(lane, lane, 2, MAP);
        } else {
            uint32_t col = 0, q = 0;
            for (uint32_t i = 0; i < MAP; ++i) {
                row.SetValue(i, q * 4);
                lane.SetValue(i, col * 4);
                if (++col == k) {
                    col = 0;
                    ++q;
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        uint32_t batchStart = 0;
        for (uint32_t b = 0; b + 1 < t.ry && batchStart < end; ++b) {
            const uint32_t batchEnd = Boundary(ptrY, b + 1, t.ry, m);
            const uint32_t start = begin > batchStart ? begin : batchStart;
            const uint32_t stop = Min(batchEnd, end);
            if (start < stop) {
                xBegin = Boundary(ptrX, b, t.rx, t.n);
                xEnd = Boundary(ptrX, b + 1, t.rx, t.n);
                loaded = 0;
                stride = ((Min(xEnd - xBegin, NX) + TILE - 1) / TILE) * TILE + 8;
                gridReady = t.r2 >= 1.17549435e-38f && t.r2 <= 3.40282346e38f && t.r > 0 && xEnd - xBegin >= TILE &&
                            stop - start >= 32;
                if (gridReady) {
                    GridShape();
                    BuildGrid(t);
                }
                const uint32_t step = Min(Q, SLOTS / k);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
                for (uint32_t q = start; q < stop; q += step) Group(q, Min(step, stop - q), t);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            }
            batchStart = batchEnd;
        }
    }
};
