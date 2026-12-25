#pragma once

#include "kernel_operator.h"
#include "radius_tiling.h"
#include "radius_batch_ptr.h"

using namespace AscendC;

// Each spatial owner pulls queries and streams references independently. A fine cell
// owns queries exclusively, but its radius-expanded reference list overlaps adjacent
// cells. Stable compaction at both levels preserves j order without a top-K merge.
template <typename DT_X, int D, bool Wide = false, bool FixedSelf8 = false, bool Group2D = false> class BrickRadius {

    static constexpr int TILE = 2048, X_CAP = Wide ? 3584 : 2048, X_STRIDE = X_CAP + 8;
    static constexpr int Y_CAP = Wide ? 128 : 608, HIT_CAP = Wide ? 2048 : 4896, SAMPLE = 512, BRICKS = 40;
    // Larger batches of short rows amortize the shared wave table. The
    // full-cell gather path keeps query coordinates after the reference index vector.
    static constexpr int GROUP_CAP = Wide ? 128 : 384;
    static constexpr int WIDTH = Wide ? 256 : 128, CELLS = Wide ? 16 : 32, PAIRS = 2048, ROWS = PAIRS / WIDTH;
    static constexpr int PLANE = CELLS * WIDTH, PACK_STRIDE = PAIRS + 64;
    static_assert(X_CAP + D * GROUP_CAP <= 2 * PACK_STRIDE);
    static_assert(CELLS <= 64 && WIDTH % 64 == 0 && PAIRS % WIDTH == 0);
    static_assert((Wide || 2 * X_CAP <= 3 * PAIRS) && X_CAP <= 2 * PACK_STRIDE && 8 * CELLS <= PAIRS / 8,
                  "candidate positions, their sequence, and the cell tails fit the three scratch regions");
    static constexpr float BIG = 3.40282346e38f;
    struct Box {
        float lo[D], hi[D];
    };
    struct Buffers {
        float x[D + 1][X_STRIDE];
        union {
            float stream[(3 * D + 2) * TILE];
            struct {
                int32_t table[D + 1][PLANE];
                float wave[3 * PAIRS];
            } grid;
        };
        // Query coordinates, global IDs, cell keys, ordering, hits and counts
        // share a fixed budget. The runtime pitch sets the row capacity.
        uint8_t queryRows[Y_CAP * ((D + 3) * sizeof(int32_t) + 1) + HIT_CAP * sizeof(int32_t)];
        int32_t packets[2][PACK_STRIDE];
        uint32_t rgb[D == 3 ? 3 * TILE / 32 + 16 : 8];
        // Given power-of-two sides <= 8, this bounds their sum at the
        // largest grid. Axis masks occupy one bit per candidate.
        uint16_t bins[8 + CELLS / 8 + D - 2][X_CAP / 16];
        uint8_t mask[2048];
        int32_t blockInRow[PAIRS / 8], blocks[PAIRS / 8];
        float broadcast[D][ROWS * 8], selected[D + 2][ROWS];
        int32_t rowBase[2][ROWS], laneBytes[ROWS * (Wide ? 16 : 32)];
        uint8_t insert[2][ROWS * 4];
        int32_t maskMap[WIDTH == 256 ? 8 : ROWS * 8], lastMap[ROWS];
        int64_t ptr[40];
    };
    static_assert(sizeof(Buffers) <= 184 * 1024, "reserve UB for the 910B vector API");
    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
    template <typename U> __aicore__ inline LocalTensor<U> Buf(int byte) {
        return arena.Get<U>()[byte / sizeof(U)];
    }
    GlobalTensor<DT_X> x, y;
    GlobalTensor<int32_t> px, py, out;
    RadiusGeometry t;
    int core, cores, runtimeK, runtimePitch, runtimeCap, qCount, xStart, xEnd, active;
    int dims[D], axisBase[D], cellCount, nextPos[CELLS], cachedBegin = -1;
    float scale[D], edge[D][8];
    Box chunkBox;
    bool pendingGrid, waveTablesReady;
    bool sampledEven;
    uint64_t occupiedCells;
    LocalTensor<float> raw, soa, candidates, tmp, qPoints;
    LocalTensor<int32_t> patterns, lane, hits, qIndices, order, cells;
    LocalTensor<uint8_t> found;
    __ubuf__ int32_t *qGlobal;
    LocalTensor<uint8_t> masks;
    __aicore__ inline int K() const { return FixedSelf8 ? 8 : runtimeK; }
    __aicore__ inline int Pitch() const { return FixedSelf8 ? 8 : runtimePitch; }
    __aicore__ inline int QueryCapacity() const { return FixedSelf8 ? Y_CAP : runtimeCap; }
    __aicore__ inline int Min(int a, int b) { return a < b ? a : b; }
    __aicore__ inline int Round8(int a) { return (a + 7) & ~7; }
    __aicore__ inline int Round64(int a) { return (a + 63) & ~63; }
    __aicore__ inline int Dims(int d) { return d == 0 ? (D == 2 ? 8 : 4) : (d == 1 ? 5 : 2); }
    template <HardEvent E> __aicore__ inline void Fence() {
        SetFlag<E>(EVENT_ID0);
        WaitFlag<E>(EVENT_ID0);
    }

    __aicore__ inline void Expand(Box &b) {
        for (int d = 0; d < D; ++d) {
            if (!(b.lo[d] <= b.hi[d])) {
                b.lo[d] = -BIG;
                b.hi[d] = BIG;
                continue;
            }
            const float span = b.hi[d] - b.lo[d];
            float margin = 0.0001f * (span > 1.0f ? span : 1.0f) + 0.00001f;
            // Round outward even when the coordinates dwarf the local span.
            margin += (AbsScalar(b.hi[d]) + AbsScalar(b.lo[d])) * 0.000001f;
            b.lo[d] = (b.lo[d] - t.r) - margin;
            b.hi[d] = (b.hi[d] + t.r) + margin;
        }
    }
    __aicore__ inline float AbsScalar(float a) { return a < 0 ? -a : a; }

    __aicore__ inline int End(bool isX, int idx) {
        int n = isX ? t.n : t.m;
        if (idx == 0)
            return 0;
        if (idx >= (isX ? t.rx : t.ry) - 1)
            return n;
        int64_t v = Buf<int64_t>(offsetof(Buffers, ptr)).GetValue((isX ? 0 : 20) + idx);
        return v < 0 ? 0 : (v > n ? n : static_cast<int>(v));
    }

    // Decode one AoS tile. Padded vector lanes are never included in compaction.
    __aicore__ inline void Load(GlobalTensor<DT_X> &gm, int base, int n) {
        Fence<HardEvent::V_MTE2>();
        if constexpr (sizeof(DT_X) == 2) {
            auto h = soa.template ReinterpretCast<half>();
            DataCopyPad(h, gm[base * D], {1, static_cast<uint32_t>(n * D * 2), 0, 0, 0},
                        DataCopyPadExtParams<half>{false, 0, 0, 0});
            Fence<HardEvent::MTE2_V>();
            Cast(raw, h, RoundMode::CAST_NONE, n * D);
            PipeBarrier<PIPE_V>();
        } else {
            DataCopyPad(raw, gm[base * D], {1, static_cast<uint32_t>(n * D * 4), 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
            Fence<HardEvent::MTE2_V>();
        }
        Decode(raw, n);
    }
    __aicore__ inline void Decode(LocalTensor<float> raw, int n) {
        auto *src = reinterpret_cast<__ubuf__ uint32_t *>(raw.GetPhyAddr());
        auto *dst = reinterpret_cast<__ubuf__ uint32_t *>(soa.GetPhyAddr());
        SetMaskCount();
        set_vector_mask(0, n * D);
        if constexpr (D == 2) {
            vreducev2(dst, src, src, 1, 1, 1, 8, 0);
            vreducev2(dst + TILE, src, src, 1, 1, 2, 8, 0);
        } else {
            auto *p = reinterpret_cast<__ubuf__ uint32_t *>(patterns.GetPhyAddr());
            for (int d = 0; d < D; ++d)
                vreducev2(dst + d * TILE, src, p + (d == 1 ? 16 : d == 2 ? 8 : 0), 1, 1, 0, 8, 0);
        }
        SetMaskNorm();
        PipeBarrier<PIPE_V>();
    }

    // Each input slot is released to MTE2 after vector deinterleaving. Selection
    // indices live in a separate region. Flush drains both slots before the
    // table reuses the streaming arena.
    __aicore__ inline void FetchX(int slot, int base, int n) {
        auto input = soa[D * TILE].template ReinterpretCast<DT_X>()[slot * D * TILE];
        DataCopyPad(input, x[base * D], {1, static_cast<uint32_t>(n * D * sizeof(DT_X)), 0, 0, 0},
                    DataCopyPadExtParams<DT_X>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(slot ? EVENT_ID4 : EVENT_ID3);
    }
    // On skewed samples, cut each parent region at its own sample quantiles.
    // All cores sharing a parent compute identical cuts, including at ties.
    __attribute__((noinline)) __aicore__ void QuantileBrick(int n) {
        auto bytes = candidates.template ReinterpretCast<uint32_t>();
        auto seq = bytes[SAMPLE];
        auto value = candidates[2 * SAMPLE];
        auto left = candidates[3 * SAMPLE], right = candidates[5 * SAMPLE];
        CreateVecIndex(bytes.template ReinterpretCast<int32_t>(), 0, n);
        PipeBarrier<PIPE_V>();
        ShiftLeft(seq.template ReinterpretCast<int32_t>(), bytes.template ReinterpretCast<int32_t>(), 3, n);
        ShiftLeft(bytes.template ReinterpretCast<int32_t>(), bytes.template ReinterpretCast<int32_t>(), 2, n);
        int owner = core, bin[D];
        #pragma clang loop unroll(disable)
        for (int d = 0; d < D; ++d) {
            bin[d] = owner % Dims(d);
            owner /= Dims(d);
        }
        #pragma clang loop unroll(disable)
        for (int d = D - 1; d >= 0 && n; --d) {
            const int padded = (n + 31) & ~31;
            Duplicate(value, -BIG, padded);
            PipeBarrier<PIPE_V>();
            Gather(value, soa[d * TILE], bytes, 0u, n);
            PipeBarrier<PIPE_V>();
            auto pairs = left, dest = right;
            Sort32(pairs, value, bytes, padded / 32);
            PipeBarrier<PIPE_V>();
            for (int width = 32; width < padded; width *= 4) {
                for (int at = 0; at < padded; at += 4 * width) {
                    const int ways = Min(4, (padded - at + width - 1) / width);
                    if (ways == 1) {
                        DataCopy(dest[2 * at], pairs[2 * at], 2 * (padded - at));
                    } else {
                        uint16_t lens[4] = {};
                        int starts[4] = {};
                        for (int j = 0; j < ways; ++j) {
                            starts[j] = 2 * (at + j * width);
                            lens[j] = Min(width, padded - at - j * width);
                        }
                        MrgSortSrcList<float> list(pairs[starts[0]], pairs[starts[1]],
                                                   pairs[starts[2]], pairs[starts[3]]);
                        MrgSort4Info info(lens, false, (1 << ways) - 1, 1);
                        MrgSort(dest[2 * at], list, info);
                    }
                }
                PipeBarrier<PIPE_V>();
                auto swap = pairs;
                pairs = dest;
                dest = swap;
            }
            const int lo = n - n * (bin[d] + 1) / Dims(d), hi = n - n * bin[d] / Dims(d);
            Fence<HardEvent::V_S>();
            if (bin[d])
                edge[d][bin[d]] = pairs.GetValue(2 * (hi - 1));
            if (bin[d] + 1 < Dims(d))
                edge[d][bin[d] + 1] = pairs.GetValue(2 * (lo - 1));
            n = hi - lo;
            if (d && n)
                Gather(bytes, pairs.template ReinterpretCast<uint32_t>(), seq,
                       static_cast<uint32_t>((2 * lo + 1) * 4), n);
            PipeBarrier<PIPE_V>();
        }
    }
    __attribute__((noinline)) __aicore__ void ReduceBounds(LocalTensor<float> points, int stride, int n) {
        if constexpr (Wide || FixedSelf8) ICachePreLoad(2);
        // Full 64-lane vectors and a masked tail have separate destinations.
        // Each axis has room for all its partial results in the wave scratch.
        constexpr int partialStride = TILE / 64;
        const int groups = n / 64, tail = n % 64;
        auto partial = tmp[128];
        #pragma clang loop unroll(disable)
        for (int d = 0; d < D; ++d) {
            auto src = points[d * stride];
            if (groups) {
                WholeReduceMin(partial[(2 * d) * partialStride], src, 64, groups, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                WholeReduceMax(partial[(2 * d + 1) * partialStride], src, 64, groups, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            }
            if (tail) {
                auto last = src[groups * 64];
                WholeReduceMin(tmp[16 * d], last, tail, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                WholeReduceMax(tmp[16 * d + 8], last, tail, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            }
        }
        if (groups) {
            PipeBarrier<PIPE_V>();
            const int off = tail ? 64 : 0;
            #pragma clang loop unroll(disable)
            for (int d = 0; d < D; ++d) {
                WholeReduceMin(tmp[off + 16 * d], partial[2 * d * partialStride], groups, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                WholeReduceMax(tmp[off + 16 * d + 8], partial[(2 * d + 1) * partialStride], groups, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            }
            if (tail) {
                PipeBarrier<PIPE_V>();
                SetMaskNorm();
                SetVectorMask<float>(1);
                AscendC::Min<float, false>(tmp, tmp, tmp[64], 1, D, {1, 1, 1, 2, 2, 2});
                AscendC::Max<float, false>(tmp[8], tmp[8], tmp[72], 1, D, {1, 1, 1, 2, 2, 2});
            }
        }
    }
    __attribute__((noinline)) __aicore__ bool RegularBrickSample(int n, int extentCount) {
        if constexpr (Wide || FixedSelf8) ICachePreLoad(1);
        if (cores != BRICKS || n < 256)
            return false;
        float lo[D], width[D], span = 0;
        ReduceBounds(soa, TILE, extentCount);
        Fence<HardEvent::V_S>();
        for (int d = 0; d < D; ++d) {
            lo[d] = tmp.GetValue(16 * d);
            width[d] = tmp.GetValue(16 * d + 8) - lo[d];
            if (!(width[d] > 0 && width[d] < BIG))
                return false;
            if (span < width[d])
                span = width[d];
            CompareScalar(masks[d * 32], soa[d * TILE], lo[d] + 0.5f * width[d], CMPMODE::LT, 256);
        }
        if (span < 2.2f * t.r)
            return false;
        Fence<HardEvent::V_S>();
        auto words = masks.template ReinterpretCast<uint64_t>();
        unsigned collisions = 0;
        for (int w = 0; w < 3; ++w) {
            uint64_t changed = 0;
            for (int d = 0; d < D; ++d)
                changed |= words.GetValue(4 * d + w) ^ words.GetValue(4 * d + w + 1);
            collisions += ScalarGetCountOfValue<1>(~changed);
        }
        // More than 1.4 times the independent octant collision rate merits
        // the full sample and its adaptive ownership calculation.
        if (collisions * 5 * (1 << D) > 7 * 192)
            return false;
        for (int d = 0; d < D; ++d)
            for (int cut = 1; cut < Dims(d); ++cut)
                edge[d][cut] = lo[d] + width[d] * (static_cast<float>(cut) / Dims(d));
        return true;
    }
    __aicore__ inline bool Sample(int n, int *hist) {
        Box box;
        ReduceBounds(soa, TILE, n);
        Fence<HardEvent::V_S>();
        float span = 0;
        #pragma clang loop unroll(disable)
        for (int d = 0; d < D; ++d) {
            box.lo[d] = tmp.GetValue(d * 16);
            box.hi[d] = tmp.GetValue(d * 16 + 8);
            float width = box.hi[d] - box.lo[d];
            if (!(width >= 0 && width < BIG))
                return false;
            if (width > span)
                span = width;
            for (int i = 1; i < Dims(d); ++i)
                edge[d][i] = box.lo[d] + width * (static_cast<float>(i) / Dims(d));
        }
        if (span < 2.2f * t.r)
            return false;
        Fence<HardEvent::S_V>();
        auto ids = candidates.template ReinterpretCast<int32_t>();
        auto axis = ids[SAMPLE];
        #pragma clang loop unroll(disable)
        for (int d = D - 1; d >= 0; --d) {
            const float width = box.hi[d] - box.lo[d];
            if (width > 0 && Dims(d) / width < BIG) {
                Adds(tmp, soa[d * TILE], -box.lo[d], n);
                PipeBarrier<PIPE_V>();
                Muls(tmp, tmp, Dims(d) / width, n);
                PipeBarrier<PIPE_V>();
                Maxs(tmp, tmp, 0.0f, n);
                PipeBarrier<PIPE_V>();
                Mins(tmp, tmp, static_cast<float>(Dims(d) - 1), n);
                PipeBarrier<PIPE_V>();
                Cast(axis, tmp, RoundMode::CAST_FLOOR, n);
                PipeBarrier<PIPE_V>();
                Maxs(axis, axis, 0, n);
                PipeBarrier<PIPE_V>();
                Mins(axis, axis, Dims(d) - 1, n);
            } else {
                Duplicate(axis, Dims(d) - 1, n);
            }
            if (d == D - 1) {
                PipeBarrier<PIPE_V>();
                DataCopy(ids, axis, Round8(n));
            } else {
                Muls(ids, ids, Dims(d), n);
                PipeBarrier<PIPE_V>();
                Add(ids, ids, axis, n);
            }
            PipeBarrier<PIPE_V>();
        }
        // For independent points, a matching pair of brick IDs occurs about
        // once per 40 pairs. Concentrated samples take the full histogram
        // path. This shortcut only chooses the number of owners per brick.
        sampledEven = false;
        if (n >= 256 && cores == BRICKS) {
            const int aligned = n & ~63;
            Compare(masks, ids, ids[64], CMPMODE::EQ, aligned - 64);
            Compare(masks[128], ids, ids[128], CMPMODE::EQ, aligned - 128);
            Fence<HardEvent::V_S>();
            auto words = masks.template ReinterpretCast<uint64_t>();
            unsigned collisions = 0;
            for (int w = 0; w < (aligned - 64) / 64; ++w)
                collisions += ScalarGetCountOfValue<1>(words.GetValue(w));
            for (int w = 0; w < (aligned - 128) / 64; ++w)
                collisions += ScalarGetCountOfValue<1>(words.GetValue(16 + w));
            sampledEven = collisions * (4 * BRICKS) <= 7 * (2 * aligned - 192);
            Fence<HardEvent::S_V>();
            if (sampledEven)
                return true;
        }
        if constexpr (D == 3) {
            if (n >= 256 && cores == BRICKS) {
                // Sorting needs ordered sample keys. The fixed brick cuts also
                // cover NaN queries through the complement of the lower comparison.
                #pragma clang loop unroll(disable)
                for (int d = 0; d < D; ++d)
                    Compare(masks[d * 64], soa[d * TILE], soa[d * TILE], CMPMODE::EQ, n);
                Fence<HardEvent::V_S>();
                bool ordered = true;
                auto valid = masks.template ReinterpretCast<uint64_t>();
                #pragma clang loop unroll(disable)
                for (int d = 0; d < D; ++d)
                    for (int w = 0; w < n / 64; ++w)
                        ordered &= valid.GetValue(d * 8 + w) == ~0ull;
                if (ordered)
                    QuantileBrick(n);
                sampledEven = true;
                return true;
            }
        }
        Fence<HardEvent::V_S>();
        for (int i = 0; i < n; ++i)
            ++hist[ids.GetValue(i)];
        Fence<HardEvent::S_V>();
        return true;
    }

    __attribute__((noinline)) __aicore__ bool SampleShortRows(int n, int *hist) {
        return Sample(n, hist);
    }

    // Combine ordered comparisons. The lower coarse edge is the complement of LT,
    // so even a NaN query belongs to exactly one bin and gets its empty output.
    __aicore__ inline void Combine(int len, bool &first, bool invert) {
        auto u = masks.template ReinterpretCast<uint16_t>();
        const int words = (len + 15) / 16;
        auto m = u[first ? 0 : 128];
        PipeBarrier<PIPE_V>();
        if (invert) {
            Not(m, m, words);
            PipeBarrier<PIPE_V>();
        }
        if (!first) {
            And(u, u, m, words);
            PipeBarrier<PIPE_V>();
        }
        first = false;
    }
    __aicore__ inline void BrickMask(int brick, int len) {
        bool first = true;
        #pragma clang loop unroll(disable)
        for (int d = 0; d < D; ++d) {
            const int b = brick % Dims(d);
            brick /= Dims(d);
            if (b) {
                CompareScalar(masks[first ? 0 : 256], soa[d * TILE], edge[d][b], CMPMODE::LT, len);
                Combine(len, first, true);
            }
            if (b + 1 < Dims(d)) {
                CompareScalar(masks[first ? 0 : 256], soa[d * TILE], edge[d][b + 1], CMPMODE::LT, len);
                Combine(len, first, false);
            }
        }
    }
    __aicore__ inline void BoxMask(LocalTensor<float> src, int stride, const Box &b, int len) {
        auto words = masks.template ReinterpretCast<uint16_t>();
        SetMaskNorm();
        SetVectorMask<float>(64);
        for (int d = 0; d < D; ++d) {
            CompareScalar<float, uint8_t, false>(masks[d * 256], src[d * stride], b.lo[d], CMPMODE::GE,
                                                  64, len / 64, {});
            CompareScalar<float, uint8_t, false>(masks[(D + d) * 256], src[d * stride], b.hi[d], CMPMODE::LE,
                                                  64, len / 64, {});
        }
        PipeBarrier<PIPE_V>();
        SetVectorMask<uint16_t>(128);
        And<uint16_t, false>(words, words, words[D * 128], 128, D, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        And<uint16_t, false>(words, words, words[128], 128, 1, {1, 1, 1, 8, 8, 8});
        if constexpr (D == 3) {
            PipeBarrier<PIPE_V>();
            And<uint16_t, false>(words, words, words[256], 128, 1, {1, 1, 1, 8, 8, 8});
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void PackPlanes(LocalTensor<float> dst, int stride, int pos, int n) {
        auto *pred = reinterpret_cast<__ubuf__ uint32_t *>(masks.GetPhyAddr());
        SetMaskCount();
        set_vector_mask(0, n);
        for (int d = 0; d < D; ++d) {
            auto *out = reinterpret_cast<__ubuf__ uint32_t *>(dst[d * stride + pos].GetPhyAddr());
            auto *src = reinterpret_cast<__ubuf__ uint32_t *>(soa[d * TILE].GetPhyAddr());
            vreducev2(out, src, pred, 1, 1, 0, 8, 0);
        }
        SetMaskNorm();
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void InitWave() {
        // Both index patterns repeat at row boundaries. Initialize the first
        // row in V, then replicate it before either pattern can be consumed.
        constexpr int blocksPerRow = WIDTH / 8;
        auto within = Buf<int32_t>(offsetof(Buffers, blockInRow));
        auto laneBytes = Buf<int32_t>(offsetof(Buffers, laneBytes));
        auto last = Buf<int32_t>(offsetof(Buffers, lastMap));
        auto maskMap = Buf<int32_t>(offsetof(Buffers, maskMap));
        auto row = tmp.template ReinterpretCast<int32_t>();
        if constexpr (FixedSelf8) {
            // The fixed pitch uses only the first ROWS * 8 lane offsets.
            // Each following block selects eight of nine hits, skipping one column.
            auto repair = laneBytes[ROWS * 8];
            for (int col = 0; col < 8; ++col)
                for (int k = 0; k < 8; ++k)
                    repair.SetValue(col * 8 + k, (k + (k >= col)) * 4);
            Fence<HardEvent::S_V>();
        }
        CreateVecIndex(within, 0, blocksPerRow);
        CreateVecIndex(laneBytes, 0, Pitch());
        if constexpr (!FixedSelf8) CreateVecIndex(last, 0, ROWS);
        if constexpr (WIDTH != 256)
            CreateVecIndex(maskMap, 0, ROWS * 8);
        PipeBarrier<PIPE_V>();
        ShiftLeft(within, within, 5, blocksPerRow);
        ShiftLeft(laneBytes, laneBytes, 2, Pitch());
        if constexpr (!FixedSelf8) Muls(last, last, WIDTH * 4, ROWS);
        if constexpr (WIDTH != 256)
            ShiftRight(row, maskMap, 3, ROWS * 8);
        PipeBarrier<PIPE_V>();
        if constexpr (!FixedSelf8) Adds(last, last, (K() - 1) * 4, ROWS);
        if constexpr (WIDTH != 256) {
            ShiftLeft(maskMap, maskMap, 2, ROWS * 8);
            Muls(row, row, WIDTH / 8 - 32, ROWS * 8);
            PipeBarrier<PIPE_V>();
            Add(maskMap, maskMap, row, ROWS * 8);
        }
        for (int rows = 1; rows < ROWS; rows *= 2) {
            DataCopy(within[rows * blocksPerRow], within, rows * blocksPerRow);
            DataCopy(laneBytes[rows * Pitch()], laneBytes, rows * Pitch());
            PipeBarrier<PIPE_V>();
        }
    }

    // Choose powers of two along the longest sides of the actual query box.
    // Use the same FP32 affine map for query coordinates and both reference endpoints.
    __aicore__ inline void GridShape(int limit = CELLS) {
        float widths[D];
        cellCount = 1;
        #pragma clang loop unroll(disable)
        for (int d = 0; d < D; ++d) {
            widths[d] = chunkBox.hi[d] - chunkBox.lo[d];
            dims[d] = 1;
        }
        // Use a 4 x 4 x 2 factorization when an eight-slot self-excluding grid reaches 32 cells.
        while (cellCount < limit) {
            int axis = -1;
            #pragma clang loop unroll(disable)
            for (int d = 0; d < D; ++d)
                if (dims[d] < (FixedSelf8 ? 4 : 8) && widths[d] >= t.r && widths[d] < 8.0e37f &&
                    (axis < 0 || widths[d] > widths[axis]))
                    axis = d;
            if (axis < 0)
                break;
            dims[axis] *= 2;
            widths[axis] *= 0.5f;
            cellCount *= 2;
        }
        axisBase[0] = 0;
        for (int d = 1; d < D; ++d)
            axisBase[d] = axisBase[d - 1] + dims[d - 1];
        // Padding uses cell zero so the last dense wave can issue full-width
        // gathers. CollectWave commits only its live query rows.
        static_assert(!FixedSelf8 || Y_CAP % ROWS == 0);
        Duplicate(cells, 0, FixedSelf8 ? (qCount + ROWS - 1) / ROWS * ROWS : Round8(qCount));
        PipeBarrier<PIPE_V>();
        if (cellCount == 1)
            return;
        auto key = tmp[Y_CAP].template ReinterpretCast<int32_t>();
        #pragma clang loop unroll(disable)
        for (int d = D - 1; d >= 0; --d) {
            if (dims[d] == 1)
                continue;
            scale[d] = 1.0f / widths[d];
            Adds(tmp, qPoints[d * QueryCapacity()], -chunkBox.lo[d], qCount);
            PipeBarrier<PIPE_V>();
            Muls(tmp, tmp, scale[d], qCount);
            PipeBarrier<PIPE_V>();
            Maxs(tmp, tmp, 0.f, qCount);
            PipeBarrier<PIPE_V>();
            Mins(tmp, tmp, static_cast<float>(dims[d] - 1), qCount);
            PipeBarrier<PIPE_V>();
            Cast(key, tmp, RoundMode::CAST_FLOOR, qCount);
            Muls(cells, cells, dims[d], qCount);
            PipeBarrier<PIPE_V>();
            Maxs(key, key, 0, qCount);
            PipeBarrier<PIPE_V>();
            Mins(key, key, dims[d] - 1, qCount);
            PipeBarrier<PIPE_V>();
            Add(cells, cells, key, qCount);
            PipeBarrier<PIPE_V>();
        }
        Muls(cells, cells, WIDTH * 4, qCount);
        PipeBarrier<PIPE_V>();
    }
    __attribute__((noinline)) __aicore__ void AxisMasks(int n) {
        if constexpr (Wide || FixedSelf8) ICachePreLoad(1);
        auto bins = Buf<uint16_t>(offsetof(Buffers, bins));
        auto lo = Wide ? Buf<float>(offsetof(Buffers, grid.table)) : tmp;
        auto hi = lo[X_CAP];
        auto m = masks.template ReinterpretCast<uint16_t>();
        int len = Round64(n), words = (n + 15) / 16;
        for (int d = 0; d < D; ++d) {
            auto dst = bins[axisBase[d] * (X_CAP / 16)];
            if (dims[d] == 1) {
                Duplicate(dst, static_cast<uint16_t>(65535), words);
                continue;
            }
            // The query box sets an absolute coordinate ULP allowance as well
            // as the radius-relative allowance for rounded subtraction/squaring.
            float e =
                t.r * 1.000002f + AbsScalar(chunkBox.lo[d]) * 0.000001f + AbsScalar(chunkBox.hi[d]) * 0.000001f;
            Adds(lo, candidates[d * X_STRIDE], -e, len);
            Adds(hi, candidates[d * X_STRIDE], e, len);
            PipeBarrier<PIPE_V>();
            Adds(lo, lo, -chunkBox.lo[d], len);
            Adds(hi, hi, -chunkBox.lo[d], len);
            PipeBarrier<PIPE_V>();
            Muls(lo, lo, scale[d], len);
            Muls(hi, hi, scale[d], len);
            PipeBarrier<PIPE_V>();
            for (int b = 0; b < dims[d]; ++b) {
                auto target = dst[b * (X_CAP / 16)].template ReinterpretCast<uint8_t>();
                if (b == 0)
                    CompareScalar(target, lo, 1.f, CMPMODE::LT, len);
                else if (b == dims[d] - 1)
                    CompareScalar(target, hi, static_cast<float>(b), CMPMODE::GE, len);
                else {
                    CompareScalar(masks, lo, static_cast<float>(b + 1), CMPMODE::LT, len);
                    CompareScalar(masks[X_CAP / 8], hi, static_cast<float>(b), CMPMODE::GE, len);
                    PipeBarrier<PIPE_V>();
                    And(target.template ReinterpretCast<uint16_t>(), m, m[X_CAP / 16], words);
                }
                PipeBarrier<PIPE_V>();
            }
        }
    }
    // The first non-wide page can assemble every cell mask before it overwrites
    // the dead coordinate planes with the gathered candidates.
    __aicore__ inline void FirstCellOffsets(int n, LocalTensor<int32_t> table, LocalTensor<int32_t> seq,
                                            LocalTensor<int32_t> tails) {
        constexpr int words = X_CAP / 16;
        constexpr int blocks = words / 16, maskWords = words + 16;
        auto bins = Buf<uint16_t>(offsetof(Buffers, bins));
        auto xy = table[2 * PLANE].template ReinterpretCast<uint16_t>();
        auto keep = table[3 * PLANE].template ReinterpretCast<uint16_t>();
        const int sides = dims[0] * dims[1];
        SetMaskNorm();
        SetVectorMask<uint16_t>(128);
        for (int yBin = 0; yBin < dims[1]; ++yBin)
            And<uint16_t, false>(xy[yBin * dims[0] * words], bins, bins[(axisBase[1] + yBin) * words],
                                 128, dims[0], {1, 1, 1, blocks, blocks, 0});
        PipeBarrier<PIPE_V>();
        for (int z = 0; z < dims[2]; ++z)
            And<uint16_t, false>(keep[z * sides * maskWords], xy, bins[(axisBase[2] + z) * words],
                                 128, sides, {1, 1, 1, blocks + 1, blocks, 0});
        PipeBarrier<PIPE_V>();
        // Append WIDTH selected sentinels after the input. Every reduction now
        // overwrites at least a full row, including cells with zero references.
        const int bound = (n + 255) & ~255;
        const int aligned = Round8(n);
        if (n < aligned) {
            uint64_t tail[2] = {static_cast<uint64_t>((0xffu << (n & 7)) & 0xffu), 0};
            Duplicate(seq[aligned - 8], X_CAP * 4, tail, 1, 1, 8);
        }
        Duplicate(seq[aligned], X_CAP * 4, bound + WIDTH - aligned);
        Duplicate(keep[bound / 16], static_cast<uint16_t>(65535), static_cast<uint64_t>(WIDTH / 16),
                  cellCount, 1, blocks + 1);
        PipeBarrier<PIPE_V>();
        auto *src = reinterpret_cast<__ubuf__ uint32_t *>(seq.GetPhyAddr());
        SetMaskCount();
        set_vector_mask(0, bound + WIDTH);
        for (int c = 0; c < cellCount; ++c) {
            auto *dst = reinterpret_cast<__ubuf__ uint32_t *>(table[c * WIDTH].GetPhyAddr());
            auto *mask = reinterpret_cast<__ubuf__ uint32_t *>(keep[c * maskWords].GetPhyAddr());
            vreducev2(dst, src, mask, 1, 1, 0, 8, 0);
            PipeBarrier<PIPE_V>();
        }
        SetMaskNorm();
        DataCopy(tails, table[WIDTH - 8],
                 DataCopyParams{static_cast<uint16_t>(cellCount), 1, WIDTH / 8 - 1, 0});
        PipeBarrier<PIPE_V>();
    }
    __attribute__((noinline)) __aicore__ void BuildPage(int n, bool first, uint64_t wanted) {
        if constexpr (Wide || FixedSelf8) ICachePreLoad(2);
        auto table = Buf<int32_t>(offsetof(Buffers, grid.table));
        auto seq = Buf<int32_t>(offsetof(Buffers, packets));
        auto offsets = tmp.template ReinterpretCast<int32_t>();
        auto tails = Buf<int32_t>(offsetof(Buffers, blocks));
        auto bins = Buf<uint16_t>(offsetof(Buffers, bins));
        auto flags = masks.template ReinterpretCast<uint16_t>();
        auto positions = Wide ? table[PLANE].template ReinterpretCast<float>() : tmp[X_CAP];
        const int words = (n + 15) / 16;
        CreateVecIndex(seq, 0, Round64(n));
        PipeBarrier<PIPE_V>();
        if (!first) {
            Cast(positions, seq, RoundMode::CAST_RINT, Round64(n));
            PipeBarrier<PIPE_V>();
        }
        ShiftLeft(seq, seq, 2, Round64(n));
        PipeBarrier<PIPE_V>();
        // Unused cells must also contain valid offsets for the bulk gathers.
        if ((first || Wide) && wanted != ~0ull) {
            Duplicate(table, X_CAP * 4, cellCount * WIDTH);
            PipeBarrier<PIPE_V>();
        }
        if (FixedSelf8 && first && wanted == ~0ull) {
            FirstCellOffsets(n, table, seq, tails);
        } else {
            const int xShift = __builtin_ctz(static_cast<unsigned>(dims[0]));
            const int xyShift = xShift + __builtin_ctz(static_cast<unsigned>(dims[1]));
            for (int c = 0; c < cellCount; ++c) {
                auto row = table[c * WIDTH];
                if (!(wanted & (1ull << c)))
                    continue;
                // Compact into full-length scratch. The coordinate gathers below read
                // exactly the first WIDTH offsets, including sentinel padding.
                Duplicate(offsets, X_CAP * 4, WIDTH);
                const int col = c & (dims[0] - 1), line = (c >> xShift) & (dims[1] - 1);
                And(flags, bins[col * (X_CAP / 16)], bins[(axisBase[1] + line) * (X_CAP / 16)], words);
                if constexpr (D == 3) {
                    PipeBarrier<PIPE_V>();
                    And(flags, flags, bins[(axisBase[2] + (c >> xyShift)) * (X_CAP / 16)], words);
                }
                if (!first) {
                    CompareScalar(masks[X_CAP / 8], positions, static_cast<float>(nextPos[c]), CMPMODE::GE, Round64(n));
                    PipeBarrier<PIPE_V>();
                    And(flags, flags, flags[X_CAP / 16], words);
                }
                PipeBarrier<PIPE_V>();
                auto *dst = reinterpret_cast<__ubuf__ uint32_t *>(offsets.GetPhyAddr());
                auto *src = reinterpret_cast<__ubuf__ uint32_t *>(seq.GetPhyAddr());
                auto *mask = reinterpret_cast<__ubuf__ uint32_t *>(flags.GetPhyAddr());
                SetMaskCount();
                set_vector_mask(0, n);
                vreducev2(dst, src, mask, 1, 1, 0, 8, 0);
                SetMaskNorm();
                PipeBarrier<PIPE_V>();
                // Save the last indexed position before materializing a cell or
                // copying its offsets into the page for the bulk gathers below.
                DataCopy(tails[c * 8], offsets[WIDTH - 8], 8);
                if (first || Wide) {
                    DataCopy(row, offsets, WIDTH);
                } else {
                    #pragma clang loop unroll(disable)
                    for (int d = 0; d < D; ++d)
                        Gather(row[(1 + d) * PLANE].template ReinterpretCast<float>(), candidates[d * X_STRIDE],
                               offsets.template ReinterpretCast<uint32_t>(), 0u, WIDTH);
                    Gather(row, candidates[D * X_STRIDE].template ReinterpretCast<int32_t>(),
                           offsets.template ReinterpretCast<uint32_t>(), 0u, WIDTH);
                }
                PipeBarrier<PIPE_V>();
            }
        }
        if (first || Wide) {
            const int entries = cellCount * WIDTH;
            auto byteOffsets = table.template ReinterpretCast<uint32_t>();
            #pragma clang loop unroll(disable)
            for (int d = 0; d < D; ++d)
                Gather(table[(1 + d) * PLANE].template ReinterpretCast<float>(), candidates[d * X_STRIDE],
                       byteOffsets, 0u, entries);
            Gather(offsets, candidates[D * X_STRIDE].template ReinterpretCast<int32_t>(), byteOffsets, 0u, entries);
            PipeBarrier<PIPE_V>();
            DataCopy(table, offsets, entries);
            PipeBarrier<PIPE_V>();
        }
        Fence<HardEvent::V_S>();
        for (int c = 0; c < cellCount; ++c)
            if (wanted & (1ull << c))
                nextPos[c] = tails.GetValue(c * 8 + 7) / 4 + 1;
        Fence<HardEvent::S_V>();
    }
    // One page shared by all queries when the entire flush fits into a row.
    __aicore__ inline void DirectPage(int n) {
        auto table = Buf<float>(offsetof(Buffers, grid.table));
        for (int d = 0; d < D; ++d) {
            Duplicate(table[(1 + d) * PLANE], __builtin_nanf(""), WIDTH);
            PipeBarrier<PIPE_V>();
            // Copy only real lanes, including the unaligned end of the row.
            Adds(table[(1 + d) * PLANE], candidates[d * X_STRIDE], 0.f, n);
        }
        DataCopy(table, candidates[D * X_STRIDE], Round8(n));
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void ScoreWave(int first, int num, int slot, bool dense, bool direct,
                                                        bool final) {
        auto table = Buf<uint32_t>(offsetof(Buffers, grid.table));
        auto selected = Buf<float>(offsetof(Buffers, selected));
        auto keys = selected[D * ROWS].template ReinterpretCast<int32_t>();
        auto yIndex = selected[(D + 1) * ROWS].template ReinterpretCast<int32_t>();
        auto mapping = order[first].template ReinterpretCast<uint32_t>();
        auto xy = qPoints;
        int stride = QueryCapacity(), base = first;
        if (!dense) {
            for (int d = 0; d < D; ++d)
                Gather(selected[d * ROWS], qPoints[d * QueryCapacity()], mapping, 0u, num);
            Gather(keys, cells, mapping, 0u, num);
            Gather(yIndex, qIndices, mapping, 0u, num);
            xy = selected;
            stride = ROWS;
            base = 0;
        } else {
            keys = cells[first];
            yIndex = qIndices[first];
        }
        auto bi = Buf<int32_t>(offsetof(Buffers, blockInRow));
        auto blk = Buf<int32_t>(offsetof(Buffers, blocks));
        auto addresses = bi.template ReinterpretCast<uint32_t>();
        const int pairs = num * WIDTH;
        if (!direct) {
            PipeBarrier<PIPE_V>();
            for (int h = 0; h < WIDTH / 64; ++h)
                Brcb(blk[h * 8], keys, (num + 7) / 8, {WIDTH / 64, WIDTH / 8});
            PipeBarrier<PIPE_V>();
            Add(blk, blk, bi, pairs / 8);
            PipeBarrier<PIPE_V>();
            addresses = blk.template ReinterpretCast<uint32_t>();
        }
        auto broadcast = Buf<float>(offsetof(Buffers, broadcast));
        auto j = tmp[2 * PAIRS].template ReinterpretCast<int32_t>();
        auto mask = masks[slot * 1024];
        for (int d = 0; d < D; ++d) {
            Gatherb(tmp[d * pairs].template ReinterpretCast<uint32_t>(), table[(1 + d) * PLANE], addresses,
                    pairs / 64, {1, 8});
            Brcb(broadcast[d * ROWS * 8], xy[d * stride + base], (num + 7) / 8, {1, 8});
        }
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        SetVectorMask<float>(64);
        for (int d = 0; d < D; ++d)
            for (int h = 0; h < WIDTH; h += 64) {
                auto v = tmp[d * pairs + h];
                Sub<float, false>(v, v, broadcast[d * ROWS * 8], 64, num, {1, 1, 0, WIDTH / 8, WIDTH / 8, 1});
            }
        PipeBarrier<PIPE_V>();
        Mul<float, false>(tmp, tmp, tmp, 64, D * pairs / 64, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        Add<float, false>(tmp, tmp, tmp[pairs], 64, pairs / 64, {1, 1, 1, 8, 8, 8});
        if constexpr (D == 3) {
            PipeBarrier<PIPE_V>();
            Add<float, false>(tmp, tmp, tmp[2 * pairs], 64, pairs / 64, {1, 1, 1, 8, 8, 8});
        }
        PipeBarrier<PIPE_V>();
        CompareScalar<float, uint8_t, false>(mask, tmp, t.r2, CMPMODE::LE, 64, pairs / 64, {});
        Gatherb(j.template ReinterpretCast<uint32_t>(), table, addresses, pairs / 64, {1, 8});
        PipeBarrier<PIPE_V>();
        if ((FixedSelf8 || t.ignore_same_index) && !(dense && final)) {
            Brcb(broadcast.template ReinterpretCast<int32_t>(), yIndex, (num + 7) / 8, {1, 8});
            Cast(tmp, j, RoundMode::CAST_RINT, pairs);
            PipeBarrier<PIPE_V>();
            Cast(broadcast, broadcast.template ReinterpretCast<int32_t>(), RoundMode::CAST_RINT, Round8(num) * 8);
            PipeBarrier<PIPE_V>();
            for (int h = 0; h < WIDTH; h += 64)
                Sub(tmp[PAIRS + h], tmp[h], broadcast, 64, num, {1, 1, 0, WIDTH / 8, WIDTH / 8, 1});
            PipeBarrier<PIPE_V>();
            CompareScalar(mask[512], tmp[PAIRS], 0.f, CMPMODE::NE, pairs);
            PipeBarrier<PIPE_V>();
            auto m = mask.template ReinterpretCast<uint16_t>();
            And(m, m, m[256], pairs / 16);
            PipeBarrier<PIPE_V>();
        }
        if (dense && final) {
            // Each row compacts independently into a WIDTH-wide strip. Copy
            // its first pitch entries; prefilled -1 covers every short row.
            auto aligned = tmp.template ReinterpretCast<uint32_t>();
            if constexpr (WIDTH == 256)
                aligned = mask.template ReinterpretCast<uint32_t>();
            else
                Gather(aligned, mask.template ReinterpretCast<uint32_t>(),
                       Buf<uint32_t>(offsetof(Buffers, maskMap)), 0u, num * 8);
            auto strip = Buf<int32_t>(offsetof(Buffers, packets))[slot * PACK_STRIDE];
            if constexpr (Wide || FixedSelf8)
                Duplicate(strip, -1, static_cast<uint64_t>(Pitch() + 1), num, 1, WIDTH / 8);
            else
                Duplicate(strip, -1, pairs);
            PipeBarrier<PIPE_V>();
            auto *dst = reinterpret_cast<__ubuf__ uint32_t *>(strip.GetPhyAddr());
            auto *src = reinterpret_cast<__ubuf__ uint32_t *>(j.GetPhyAddr());
            auto *m = reinterpret_cast<__ubuf__ uint32_t *>(aligned.GetPhyAddr());
            SetMaskCount();
            set_vector_mask(0, WIDTH);
            // Keep one row-reduction loop in the fixed-width first-page instruction image.
            #pragma clang loop unroll(disable)
            for (int i = 0; i < num; ++i)
                vreducev2(dst + i * WIDTH, src + i * WIDTH, m + i * 8, 1, 1, 0, 8, 0);
            SetMaskNorm();
            PipeBarrier<PIPE_V>();
            DataCopy(hits[first * Pitch()], strip,
                     DataCopyParams{static_cast<uint16_t>(num), static_cast<uint16_t>(Pitch() / 8),
                                    static_cast<uint16_t>((WIDTH - Pitch()) / 8), 0});
            auto last = tmp.template ReinterpretCast<int32_t>();
            auto broadcastQ = last[PAIRS];
            if constexpr (!FixedSelf8)
                Gather(last, strip, Buf<uint32_t>(offsetof(Buffers, lastMap)), 0u, num);
            if (FixedSelf8 || t.ignore_same_index) {
                const int blocks = Pitch() / 8;
                for (int bl = 0; bl < blocks; ++bl)
                    Brcb(broadcastQ[8 * bl], qIndices[first], (num + 7) / 8,
                         {static_cast<uint16_t>(blocks), static_cast<uint16_t>(blocks * 8)});
            }
            PipeBarrier<PIPE_V>();
            if constexpr (FixedSelf8)
                CompareScalar(mask[768], hits[first * 8], -1, CMPMODE::EQ, Round64(num * 8));
            else
                CompareScalar(mask[768], last, -1, CMPMODE::EQ, 64);
            if (FixedSelf8 || t.ignore_same_index)
                Compare(mask[512], hits[first * Pitch()], broadcastQ, CMPMODE::EQ, Round64(num * Pitch()));
            SetFlag<HardEvent::V_S>(slot ? EVENT_ID2 : EVENT_ID1);
            PipeBarrier<PIPE_V>();
            return;
        }
        auto packet = Buf<int32_t>(offsetof(Buffers, packets))[slot * PACK_STRIDE + 32];
        // CollectWave obtains each row length from its bitmap. Leave the
        // gather count on V so S can consume the preceding packet concurrently.
        auto *packedIds = reinterpret_cast<__ubuf__ uint32_t *>(packet.GetPhyAddr());
        auto *ids = reinterpret_cast<__ubuf__ uint32_t *>(j.GetPhyAddr());
        auto *keep = reinterpret_cast<__ubuf__ uint32_t *>(mask.GetPhyAddr());
        SetMaskCount();
        set_vector_mask(0, pairs);
        vreducev2(packedIds, ids, keep, 1, 1, 0, 8, 0);
        SetMaskNorm();
        if (dense)
            Duplicate(Buf<uint16_t>(offsetof(Buffers, insert))[slot * ROWS * 2], static_cast<uint16_t>(65535),
                      ROWS * 2);
        SetFlag<HardEvent::V_S>(slot ? EVENT_ID2 : EVENT_ID1);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void CollectWave(int first, int num, int slot, bool dense, bool direct,
                                                          bool final, int n, int &spills, uint64_t &wanted) {
        auto bits = masks[slot * 1024].template ReinterpretCast<uint64_t>();
        auto starts = Buf<int32_t>(offsetof(Buffers, rowBase))[slot * ROWS];
        auto insert = Buf<uint8_t>(offsetof(Buffers, insert))[slot * ROWS * 4];
        auto packet = Buf<int32_t>(offsetof(Buffers, packets))[slot * PACK_STRIDE];
        int queries[ROWS];
        int prefix = 0;
        bool allFull = dense;
        WaitFlag<HardEvent::V_S>(slot ? EVENT_ID2 : EVENT_ID1);
        if (dense && final) {
            // A diagonal inside the first K hits displaces exactly one entry.
            // Repair that row from the same ordered strip before deciding
            // whether the cell needs another page.
            if constexpr (FixedSelf8) {
                bool changed = false, repaired = false;
                auto eq = bits[512 / 8], empty = bits[768 / 8];
                auto map = Buf<uint32_t>(offsetof(Buffers, laneBytes))[ROWS * 8];
                for (int base = 0; base < num; base += 8) {
                    uint64_t holes = empty.GetValue(base / 8);
                    uint64_t same = eq.GetValue(base / 8);
                    while (same) {
                        const int bit = GetSFFValue<1>(same);
                        same &= same - 1;
                        const int row = base + bit / 8;
                        if (row >= num) break;
                        const int q = first + row;
                        if (qGlobal[q] < 0) continue;
                        auto strip = packet[row * WIDTH];
                        Gather(hits[q * 8], strip, map[(bit & 7) * 8], 0u, 8);
                        repaired = true;
                        if (strip.GetValue(8) < 0) {
                            const int shift = bit & ~7;
                            const uint64_t byte = (holes >> shift) & 0xff;
                            // Removing a hit moves the first empty slot left by one.
                            holes |= ((byte >> 1) | 0x80) << shift;
                        }
                    }
                    while (!direct && holes) {
                        const int bit = GetSFFValue<1>(holes);
                        holes &= ~(0xffull << (bit & ~7));
                        const int row = base + bit / 8;
                        if (row >= num) break;
                        const int q = first + row;
                        const int cell = cells.GetValue(q) / (WIDTH * 4);
                        if (qGlobal[q] >= 0 && nextPos[cell] < n) {
                            changed = true;
                            found.SetValue(q, bit & 7);
                            order.SetValue(spills++, q * 4);
                            wanted |= 1ull << cell;
                        }
                    }
                }
                if (changed) Fence<HardEvent::S_V>();
                if (repaired) PipeBarrier<PIPE_V>();
                return;
            }
            uint32_t unfinished = masks[slot * 1024 + 768].template ReinterpretCast<uint32_t>().GetValue(0);
            if (num < 32)
                unfinished &= (1u << num) - 1;
            uint32_t selfRows = 0;
            if (FixedSelf8 || t.ignore_same_index) {
                auto eq = masks[slot * 1024 + 512].template ReinterpretCast<uint64_t>();
                auto strip = Buf<int32_t>(offsetof(Buffers, packets))[slot * PACK_STRIDE];
                for (int bit = 0; bit < num * Pitch(); bit += 64) {
                    uint64_t same = eq.GetValue(bit / 64);
                    while (same) {
                        const int entry = bit + GetSFFValue<1>(same);
                        same &= same - 1;
                        if (entry >= num * Pitch())
                            break;
                        const int row = entry / Pitch(), col = entry % Pitch();
                        if (col >= K() || qGlobal[first + row] < 0)
                            continue;
                        const int q = first + row;
                        for (int off = col; off < K(); ++off)
                            hits.SetValue(q * Pitch() + off, strip.GetValue(row * WIDTH + off + 1));
                        selfRows |= 1u << row;
                        if (hits.GetValue(q * Pitch() + K() - 1) < 0)
                            unfinished |= 1u << row;
                    }
                }
            }
            while (!direct && unfinished) {
                const int i = GetSFFValue<1>(static_cast<uint64_t>(unfinished));
                unfinished &= unfinished - 1;
                const int q = first + i, cell = cells.GetValue(q) / (4 * WIDTH);
                if (qGlobal[q] >= 0 && nextPos[cell] < n) {
                    int count = 0;
                    for (int w = 0; w < WIDTH / 64; ++w)
                        count += ScalarGetCountOfValue<1>(bits.GetValue(i * (WIDTH / 64) + w));
                    count -= static_cast<int>((selfRows >> i) & 1);
                    found.SetValue(q, count);
                    order.SetValue(spills++, q * 4);
                    wanted |= 1ull << cell;
                }
            }
            Fence<HardEvent::S_V>();
            return;
        }
        for (int i = 0; i < num; ++i) {
            const int q = dense ? first + i : order.GetValue(first + i) / 4;
            queries[i] = q;
            int count = 0;
            for (int w = 0; w < WIDTH / 64; ++w)
                count += ScalarGetCountOfValue<1>(bits.GetValue(i * (WIDTH / 64) + w));
            if (dense && count >= K()) {
                starts.SetValue(i, (32 + prefix) * 4);
                prefix += count;
                continue;
            }
            allFull = false;
            int old = dense ? 0 : found.GetValue(q);
            int add = Min(K() - old, count);
            if (!final && qGlobal[q] < 0)
                add = 0;
            const uint32_t use = add ? (~0u >> (32 - add)) << old : 0;
            if (Pitch() == 8)
                insert.SetValue(i, static_cast<uint8_t>(use));
            else if (Pitch() == 16)
                insert.template ReinterpretCast<uint16_t>().SetValue(i, static_cast<uint16_t>(use));
            else if (Pitch() == 32)
                insert.template ReinterpretCast<uint32_t>().SetValue(i, use);
            else
                for (int b = 0; b < 3; ++b)
                    insert.SetValue(3 * i + b, static_cast<uint8_t>(use >> (8 * b)));
            starts.SetValue(i, (32 + prefix - old) * 4);
            prefix += count;
            if (!final && dense) {
                if (qGlobal[q] >= 0) {
                    found.SetValue(q, add);
                    ++active;
                }
            } else if (!final && add) {
                found.SetValue(q, old + add);
                if (old + add == K())
                    --active;
            }
            if (!direct && old + add < K() && qGlobal[q] >= 0) {
                const int cell = cells.GetValue(q) / (4 * WIDTH);
                if (nextPos[cell] < n) {
                    if (final)
                        found.SetValue(q, old + add);
                    order.SetValue(spills++, q * 4);
                    wanted |= 1ull << cell;
                }
            }
        }
        Fence<HardEvent::S_V>();
        auto indices = tmp.template ReinterpretCast<int32_t>();
        auto values = indices[PAIRS];
        int slots = num * Pitch(), blocks = Pitch() / 8;
        for (int b = 0; b < blocks; ++b)
            Brcb(indices[8 * b], starts, (num + 7) / 8,
                 {static_cast<uint16_t>(blocks), static_cast<uint16_t>(blocks * 8)});
        PipeBarrier<PIPE_V>();
        Add(indices, indices, Buf<int32_t>(offsetof(Buffers, laneBytes)), slots);
        PipeBarrier<PIPE_V>();
        if (allFull) {
            Gather(hits[first * Pitch()], packet, indices.template ReinterpretCast<uint32_t>(), 0u, slots);
            PipeBarrier<PIPE_V>();
            return;
        }
        Gather(values, packet, indices.template ReinterpretCast<uint32_t>(), 0u, slots);
        auto prev = hits[first * Pitch()];
        if (!dense) {
            PipeBarrier<PIPE_V>();
            prev = indices;
            for (int i = 0; i < num; ++i)
                DataCopy(prev[i * Pitch()], hits[queries[i] * Pitch()], Pitch());
        }
        PipeBarrier<PIPE_V>();
        auto merged = prev.template ReinterpretCast<float>();
        Select(merged, insert, values.template ReinterpretCast<float>(), merged, SELMODE::VSEL_TENSOR_TENSOR_MODE,
               slots);
        PipeBarrier<PIPE_V>();
        if (!dense) {
            for (int i = 0; i < num; ++i)
                DataCopy(hits[queries[i] * Pitch()], prev[i * Pitch()], Pitch());
            PipeBarrier<PIPE_V>();
        }
    }
    // Start the FP16 Brick single-flush sequence at an I-cache block boundary; keep Wide contiguous with RunChunk.
    __attribute__((noinline, aligned(((D == 3 && sizeof(DT_X) == 2 && !Wide && !FixedSelf8) || (FixedSelf8 && sizeof(DT_X) == 4)) ? 16384 : 4))) __aicore__ void PrepareGrid() {
        if constexpr (Wide || FixedSelf8) ICachePreLoad(1);
        if constexpr (sizeof(DT_X) == 2 && D == 3 && !Wide && !FixedSelf8)
            GridShape(K() == 16 ? CELLS / 2 : CELLS);
        else if constexpr (Wide && sizeof(DT_X) == 4)
            GridShape(K() == 16 && !t.ignore_same_index ? 8 : CELLS);
        else
            GridShape();
        occupiedCells = ~0ull;
        if (qCount < 2 * cellCount) {
            Fence<HardEvent::V_S>();
            occupiedCells = 0;
            for (int q = 0; q < qCount; ++q)
                occupiedCells |= 1ull << (cells.GetValue(q) / (4 * WIDTH));
            Fence<HardEvent::S_V>();
        }
    }
    // Compact each query's exact distance bitmap into a full reference strip.
    // Copying its first pitch entries keeps ascending IDs and the -1 padding.
    __attribute__((noinline)) __aicore__ void ScoreDirectRows(int n) {
        auto work = Buf<float>(offsetof(Buffers, grid.table));
        auto ids = candidates[D * X_STRIDE].template ReinterpretCast<int32_t>();
        const int stride = (n + 255) & ~255;
        const int group = Min(4, (D + 1) * PLANE / (D * stride));
        for (int base = 0; base < qCount; base += group) {
            const int rows = Min(group, qCount - base), plane = rows * stride;
            for (int d = 0; d < D; ++d)
                for (int i = 0; i < rows; ++i)
                    Adds(work[d * plane + i * stride], candidates[d * X_STRIDE],
                         -qPoints.GetValue(d * QueryCapacity() + base + i), stride);
            PipeBarrier<PIPE_V>();
            Mul(work, work, work, D * plane);
            PipeBarrier<PIPE_V>();
            Add(work, work, work[plane], plane);
            if constexpr (D == 3) {
                PipeBarrier<PIPE_V>();
                Add(work, work, work[2 * plane], plane);
            }
            PipeBarrier<PIPE_V>();
            CompareScalar(masks, work, t.r2, CMPMODE::LE, plane);
            if (FixedSelf8 || t.ignore_same_index) {
                for (int i = 0; i < rows; ++i)
                    CompareScalar(masks[1024 + i * (stride / 8)], ids, qGlobal[base + i], CMPMODE::EQ, stride);
                PipeBarrier<PIPE_V>();
                auto u = masks.template ReinterpretCast<uint16_t>();
                Not(u[512], u[512], plane / 16);
                PipeBarrier<PIPE_V>();
                And(u, u, u[512], plane / 16);
            }
            auto strips = work[plane].template ReinterpretCast<int32_t>();
            Duplicate(strips, -1, plane);
            PipeBarrier<PIPE_V>();
            auto *dst = reinterpret_cast<__ubuf__ uint32_t *>(strips.GetPhyAddr());
            auto *src = reinterpret_cast<__ubuf__ uint32_t *>(ids.GetPhyAddr());
            auto *bits = reinterpret_cast<__ubuf__ uint32_t *>(masks.GetPhyAddr());
            SetMaskCount();
            set_vector_mask(0, n);
            for (int i = 0; i < rows; ++i)
                vreducev2(dst + i * stride, src, bits + i * (stride / 32), 1, 1, 0, 8, 0);
            SetMaskNorm();
            PipeBarrier<PIPE_V>();
            DataCopy(hits[base * Pitch()], strips,
                     DataCopyParams{static_cast<uint16_t>(rows), static_cast<uint16_t>(Pitch() / 8),
                                    static_cast<uint16_t>((stride - Pitch()) / 8), 0});
            PipeBarrier<PIPE_V>();
        }
    }
    // Both compactions preserve input order. A query is retained in order[]
    // for the next reference page only while it still has free result slots.
    template <bool Fixed16 = false, bool Append = false>
    __attribute__((noinline)) __aicore__ void ScoreCellGroups(int n) {
        if constexpr (Wide || FixedSelf8) ICachePreLoad(4);
        if constexpr (D == 3 && !Wide && !FixedSelf8) ICachePreLoad(4);
        auto sequence = Buf<int32_t>(offsetof(Buffers, packets));
        constexpr bool shortPage = Fixed16 && Wide && sizeof(DT_X) == 4;
        constexpr int groupCap = Append ? Y_CAP : GROUP_CAP;
        static_assert(X_CAP + D * groupCap <= 2 * PACK_STRIDE);
        const int extent = Round64(n > qCount ? n : qCount);
        CreateVecIndex(sequence, 0, extent);
        PipeBarrier<PIPE_V>();
        ShiftLeft(sequence, sequence, 2, extent);
        auto offsets = soa.template ReinterpretCast<int32_t>();
        Duplicate(offsets, 0, Round64(n));
        PipeBarrier<PIPE_V>();
        constexpr int appendLanes = Wide ? 32 : 64;
        auto appendOffsets = Buf<int32_t>(offsetof(Buffers, blocks));
        if constexpr (Append) {
            // Keep the gather base and destination 32-byte aligned even when
            // the prefix ends inside a block. Only the lane offsets are shifted.
            // Group scoring broadcasts into work. Its offsets can borrow this
            // wave scratch while the persistent blockInRow map stays live.
            static_assert(offsetof(Buffers, broadcast) == offsetof(Buffers, blocks) + sizeof(Buffers::blocks));
            static_assert(sizeof(Buffers::blocks) + sizeof(Buffers::broadcast) >= 8 * appendLanes * sizeof(int32_t));
            for (int shift = 0; shift < 8; ++shift)
                Adds(appendOffsets[shift * appendLanes], sequence, -shift * 4, appendLanes);
            PipeBarrier<PIPE_V>();
            Maxs(appendOffsets, appendOffsets, 0, 8 * appendLanes);
            PipeBarrier<PIPE_V>();
        }
        auto bins = Buf<uint16_t>(offsetof(Buffers, bins));
        auto maskWords = masks.template ReinterpretCast<uint16_t>();
        const int xShift = __builtin_ctz(static_cast<unsigned>(dims[0]));
        const int xyShift = xShift + __builtin_ctz(static_cast<unsigned>(dims[1]));
        const int words = (n + 15) / 16;
        for (int c = 0; c < cellCount; ++c) {
            if (!(occupiedCells & (1ull << c)))
                continue;
            uint64_t queries, references;
            CompareScalar(masks, cells, c * WIDTH * 4, CMPMODE::EQ, Round64(qCount));
            PipeBarrier<PIPE_V>();
            GatherMask(order, sequence, masks.template ReinterpretCast<uint32_t>(), true, qCount, {1, 1, 8, 0},
                       queries);
            if (!queries)
                continue;
            const int xBin = c & (dims[0] - 1);
            const int yBin = axisBase[1] + ((c >> xShift) & (dims[1] - 1));
            const int zBin = D == 3 ? axisBase[2] + (c >> xyShift) : 0;
            And(maskWords, bins[xBin * (X_CAP / 16)], bins[yBin * (X_CAP / 16)], words);
            PipeBarrier<PIPE_V>();
            if constexpr (D == 3) {
                And(maskWords, maskWords, bins[zBin * (X_CAP / 16)], words);
                PipeBarrier<PIPE_V>();
            }
            if constexpr (shortPage) {
                // The first coordinate reduction also yields the live length. The other
                // coordinate planes and global IDs reuse its bitmap in ascending order.
                GatherMask(soa[X_CAP], candidates, masks.template ReinterpretCast<uint32_t>(), true, n, {1, 1, 8, 0},
                           references);
            } else {
                GatherMask(offsets, sequence, masks.template ReinterpretCast<uint32_t>(), true, n, {1, 1, 8, 0},
                           references);
            }
            if (!references)
                continue;
            // Order is read by S throughout this cell; its vector producer has finished.
            if constexpr (Fixed16) Fence<HardEvent::V_S>();
            const int count = static_cast<int>(references);
            constexpr int waveRows = 16;
            // A 1024-point page keeps most cells single-pass. For longer
            // lists only the unfinished queries consume the following page.
            constexpr int page = 1024;
            if constexpr (shortPage) {
                if (count > page) {
                    // Restart the exact grouped scorer while all candidate planes
                    // and axis masks remain live. It handles arbitrary page counts.
                    ScoreCellGroups<false>(n);
                    return;
                }
            }
            auto coords = soa[X_CAP];
            int live = static_cast<int>(queries);
            for (int start = 0; start < count && live; start += page) {
                const int len = Min(page, count - start);
                const int maskStride = (len + 255) & ~255;
                const int stride = Fixed16 || Append ? Round64(len) : maskStride;
                auto ids = coords[D * stride].template ReinterpretCast<int32_t>();
                auto work = coords[(D + 1) * stride];
                constexpr int available = sizeof(Buffers::stream) / sizeof(float);
                constexpr int scratch = available - X_CAP - (D * 9 + 1) * waveRows;
                static_assert(scratch >= (2 * D + 1) * page);
                // Each row needs D float planes and a 256-lane-aligned comparison bitmap.
                const int group = Min(8192 / maskStride, Min(waveRows, (scratch - (D + 1) * stride) / (D * stride)));
                auto bytes = offsets[start].template ReinterpretCast<uint32_t>();
                if constexpr (shortPage) {
                    auto *dst = reinterpret_cast<__ubuf__ uint32_t *>(coords.GetPhyAddr());
                    auto *src = reinterpret_cast<__ubuf__ uint32_t *>(candidates.GetPhyAddr());
                    auto *bits = reinterpret_cast<__ubuf__ uint32_t *>(masks.GetPhyAddr());
                    SetMaskCount();
                    set_vector_mask(0, n);
                    for (int d = 1; d <= D; ++d)
                        vreducev2(dst + d * stride, src + d * X_STRIDE, bits, 1, 1, 0, 8, 0);
                    SetMaskNorm();
                } else {
#pragma clang loop unroll(disable)
                for (int d = 0; d < D; ++d)
                    Gather(coords[d * stride], candidates[d * X_STRIDE], bytes, 0u, len);
                Gather(ids, candidates[D * X_STRIDE].template ReinterpretCast<int32_t>(), bytes, 0u, len);
                }
                PipeBarrier<PIPE_V>();
                auto selected = Buf<float>(offsetof(Buffers, packets))[X_CAP];
                if constexpr (!shortPage) {
#pragma clang loop unroll(disable)
                for (int d = 0; d < D; ++d)
                    Gather(selected[d * groupCap], qPoints[d * QueryCapacity()],
                           order.template ReinterpretCast<uint32_t>(), 0u, live);
                PipeBarrier<PIPE_V>();
                }
                int spills = 0;
                for (int first = 0; first < live; first += group) {
                    const int rows = Min(group, live - first), plane = rows * stride;
                    int query[waveRows];
                    auto broadcast = work[D * plane];
                    if constexpr (!Fixed16) Fence<HardEvent::V_S>();
                    for (int i = 0; i < rows; ++i)
                        query[i] = order.GetValue(first + i) / 4;
                    if constexpr (shortPage) {
                        // Read each query scalar once per axis and broadcast across its reference row.
                        for (int i = 0; i < rows; ++i) {
#pragma unroll
                            for (int d = 0; d < D; ++d) {
                                Adds(work[d * plane + i * stride], coords[d * stride],
                                     -qPoints.GetValue(d * QueryCapacity() + query[i]), stride);
                            }
                        }
                    } else if ((first & 7) == 0 && (Fixed16 || rows >= 4)) {
#pragma clang loop unroll(disable)
                        for (int d = 0; d < D; ++d)
                            Brcb(broadcast[d * waveRows * 8], selected[d * groupCap + first],
                                 (rows + 7) / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        #pragma clang loop unroll(disable)
                        for (int d = 0; d < D; ++d)
                            for (int h = 0; h < stride; h += 64)
                                Sub(work[d * plane + h], coords[d * stride + h], broadcast[d * waveRows * 8],
                                    64, rows, {1, 1, 0, static_cast<uint8_t>(stride / 8), 0, 1});
                    } else {
                        if constexpr (Fixed16) Fence<HardEvent::V_S>();
                        #pragma clang loop unroll(disable)
                        for (int d = 0; d < D; ++d)
                            for (int i = 0; i < rows; ++i)
                                Adds(work[d * plane + i * stride], coords[d * stride],
                                     -selected.GetValue(d * groupCap + first + i), len);
                    }
                    PipeBarrier<PIPE_V>();
                    Mul(work, work, work, D * plane);
                    PipeBarrier<PIPE_V>();
                    Add(work, work, work[plane], plane);
                    PipeBarrier<PIPE_V>();
                    if constexpr (D == 3) {
                        Add(work, work, work[2 * plane], plane);
                        PipeBarrier<PIPE_V>();
                    }
                    if ((Fixed16 || Append) && stride != maskStride) {
                        SetMaskNorm();
                        SetVectorMask<float>(64);
                        for (int i = 0; i < rows; ++i) {
                            CompareScalar<float, uint8_t, false>(masks[i * (maskStride / 8)], work[i * stride],
                                                                t.r2, CMPMODE::LE, 64, stride / 64, {});
                        }
                    } else {
                        CompareScalar(masks, work, t.r2, CMPMODE::LE, plane);
                    }
                    if ((!Fixed16 || !Wide) && (FixedSelf8 || t.ignore_same_index)) {
                        for (int i = 0; i < rows; ++i)
                            CompareScalar(masks[1024 + i * (maskStride / 8)], ids, qGlobal[query[i]], CMPMODE::EQ, stride);
                        PipeBarrier<PIPE_V>();
                        Not(maskWords[512], maskWords[512], rows * maskStride / 16);
                        PipeBarrier<PIPE_V>();
                        And(maskWords, maskWords, maskWords[512], rows * maskStride / 16);
                    }
                    auto strips = work[plane].template ReinterpretCast<int32_t>();
                    Duplicate(strips, -1, static_cast<uint64_t>((Fixed16 ? 16 : Pitch())), rows, 1, stride / 8);
                    PipeBarrier<PIPE_V>();
                    auto *dst = reinterpret_cast<__ubuf__ uint32_t *>(strips.GetPhyAddr());
                    auto *src = reinterpret_cast<__ubuf__ uint32_t *>(ids.GetPhyAddr());
                    auto *keep = reinterpret_cast<__ubuf__ uint32_t *>(masks.GetPhyAddr());
                    SetMaskCount();
                    set_vector_mask(0, len);
                    for (int i = 0; i < rows; ++i)
                        vreducev2(dst + i * stride, src, keep + i * (maskStride / 32), 1, 1, 0, 8, 0);
                    SetMaskNorm();
                    PipeBarrier<PIPE_V>();
                    if constexpr (Append) {
                        // The strip has a -1 suffix. Masked lanes before old preserve
                        // earlier global IDs; lane old reads strip[0].
                        const int k = K(), pitch = Pitch();
                        for (int i = 0; i < rows; ++i) {
                            const int q = query[i], old = found.GetValue(q);
                            if (!old) {
                                DataCopy(hits[q * pitch], strips[i * stride], pitch);
                            } else {
                                const int aligned = old & ~7, shift = old - aligned;
                                const int span = k - aligned;
                                const uint64_t high = span == 64 ? ~0ull : (1ull << span) - 1;
                                uint64_t mask[2] = {high & (~0ull << shift), 0};
                                Gather(hits[q * pitch + aligned], strips[i * stride],
                                       appendOffsets[shift * appendLanes].template ReinterpretCast<uint32_t>(),
                                       0u, mask, 1, 8);
                            }
                        }
                        if (start + len < count) {
                            Fence<HardEvent::V_S>();
                            for (int i = 0; i < rows; ++i) {
                                const int q = query[i];
                                if (hits.GetValue(q * pitch + k - 1) >= 0)
                                    continue;
                                int used = found.GetValue(q);
                                while (hits.GetValue(q * pitch + used) >= 0)
                                    ++used;
                                found.SetValue(q, used);
                                order.SetValue(spills++, q * 4);
                            }
                            Fence<HardEvent::S_V>();
                        }
                        PipeBarrier<PIPE_V>();
                        continue;
                    }
                    if (shortPage || start == 0) {
                        for (int i = 0; i < rows; ++i)
                            DataCopy(hits[query[i] * (Fixed16 ? 16 : Pitch())], strips[i * stride], (Fixed16 ? 16 : Pitch()));
                        PipeBarrier<PIPE_V>();
                        if (shortPage || len == count)
                            continue;
                    }
                    Fence<HardEvent::V_S>();
                    for (int i = 0; i < rows; ++i) {
                        const int q = query[i];
                        int used;
                        if (start == 0) {
                            if (strips.GetValue(i * stride + (Fixed16 ? 16 : K()) - 1) >= 0)
                                continue;
                            used = 0;
                            while (strips.GetValue(i * stride + used) >= 0)
                                ++used;
                        } else {
                            used = found.GetValue(q);
                            for (int j = 0; used < (Fixed16 ? 16 : K()); ++j) {
                                int id = strips.GetValue(i * stride + j);
                                if (id < 0)
                                    break;
                                hits.SetValue(q * (Fixed16 ? 16 : Pitch()) + used++, id);
                            }
                        }
                        if (used < (Fixed16 ? 16 : K()) && start + len < count) {
                            found.SetValue(q, used);
                            order.SetValue(spills++, q * 4);
                        }
                    }
                    Fence<HardEvent::S_V>();
                }
                if constexpr (shortPage) break;
                live = spills;
            }
        }
    }
    // Refresh all prefixes from one vector comparison. This includes cells
    // with no references in this flush and rows already retired on older flushes.
    __attribute__((noinline)) __aicore__ void RetireFullRows() {
        const int pitch = Pitch(), k = K();
        CompareScalar(masks, hits, -1, CMPMODE::EQ, Round64(qCount * pitch));
        auto bits = masks.template ReinterpretCast<uint64_t>();
        Fence<HardEvent::V_S>();
        active = 0;
        occupiedCells = 0;
        for (int q = 0; q < qCount; ++q) {
            const int bit = q * pitch, word = bit / 64, shift = bit % 64;
            uint64_t empty = bits.GetValue(word) >> shift;
            if (shift + k > 64)
                empty |= bits.GetValue(word + 1) << (64 - shift);
            const int used = empty ? Min(k, __builtin_ctzll(empty)) : k;
            found.SetValue(q, used);
            if (used == k) {
                cells.SetValue(q, -1);
            } else {
                occupiedCells |= 1ull << (cells.GetValue(q) / (WIDTH * 4));
                ++active;
            }
        }
        Fence<HardEvent::S_V>();
    }
    template <bool FirstFullPage, bool FinalSpill = false>
    __attribute__((noinline)) __aicore__ int ScoreAllWaves(int n, int live, bool dense, bool direct, bool final, uint64_t &wanted) {
        if constexpr (FirstFullPage) {
            ICachePreLoad(4);
            dense = true;
            direct = false;
            final = true;
        }
        if constexpr (FinalSpill) {
            dense = false;
            direct = false;
            final = true;
        }
        int spills = 0;
        for (int i = 0; i < live + ROWS; i += ROWS) {
            int wave = i / ROWS;
            if (i < live)
                ScoreWave(i, FirstFullPage ? ROWS : Min(ROWS, live - i), wave & 1, dense, !FirstFullPage && !FinalSpill && (direct || cellCount == 1), final);
            if (i)
                CollectWave(i - ROWS, Min(ROWS, live - i + ROWS), (wave - 1) & 1, dense, direct, final, n,
                            spills, wanted);
        }
        return spills;
    }
    __attribute__((noinline, aligned(D == 3 && sizeof(DT_X) == 4 && !Wide && !FixedSelf8 ? 16384 : 4))) __aicore__ void FlushGeneral(int n, bool fresh, bool final) {
        if constexpr (Wide || FixedSelf8) ICachePreLoad(3);
        const bool longRows = (D == 3 || Group2D) && !Wide && !FixedSelf8 && Pitch() > 32;
        if (longRows && fresh && final && n <= WIDTH) {
            ScoreDirectRows(n);
            return;
        }
        if (pendingGrid) {
            if (fresh && final && n > WIDTH && n <= 2048) {
                ScoreDirectRows(n);
                return;
            }
            PrepareGrid();
            pendingGrid = false;
        }
        // A one-cell chunk has the same candidate list for every query.
        // Direct row scoring also covers collapsed clouds with full bitmaps.
        if (fresh && cellCount == 1 && (final || !longRows)) {
            ScoreDirectRows(n);
            if (!final) {
                Fence<HardEvent::V_S>();
                active = 0;
                for (int q = 0; q < qCount; ++q) {
                    if (qGlobal[q] < 0)
                        continue;
                    int used = 0;
                    while (used < K() && hits.GetValue(q * Pitch() + used) >= 0)
                        ++used;
                    found.SetValue(q, used);
                    active += used < K();
                }
                Fence<HardEvent::S_V>();
            }
            return;
        }
        if constexpr ((D == 3 || Group2D) && !FixedSelf8) {
            if ((!fresh || !final) && (cellCount > 1 || longRows)) {
                // A split stream pays group setup on every flush. Keep more
                // query rows together to amortize the repeated coordinate gathers.
                if (fresh && cellCount > 8) {
                    GridShape(8);
                    occupiedCells = ~0ull;
                }
                AxisMasks(n);
                if (Wide && fresh && K() == 16 && !t.ignore_same_index)
                    ScoreCellGroups<true>(n);
                else
                    ScoreCellGroups<false, true>(n);
                if (!final)
                    RetireFullRows();
                CreateVecIndex(lane, 0, TILE);
                PipeBarrier<PIPE_V>();
                return;
            }
        }
        if (fresh && !final) {
            // Most first-page rows fill K. Count the unfinished rows as we
            // encounter them, so a full row needs only its packed offset.
            Duplicate(found.template ReinterpretCast<uint16_t>(), static_cast<uint16_t>(K() * 257), (qCount + 1) / 2);
            active = 0;
            PipeBarrier<PIPE_V>();
        }
        int live = qCount;
        uint64_t wanted = occupiedCells;
        if (!fresh) {
            live = 0;
            Fence<HardEvent::V_S>();
            const bool sparse = active < 2 * cellCount;
            if (sparse)
                wanted = 0;
            for (int q = 0; q < qCount; ++q) {
                if (qGlobal[q] >= 0 && found.GetValue(q) < K()) {
                    order.SetValue(live++, q * 4);
                    if (sparse)
                        wanted |= 1ull << (cells.GetValue(q) / (4 * WIDTH));
                }
            }
            Fence<HardEvent::S_V>();
        }
        bool direct = n <= WIDTH, firstPage = true;
        if (direct)
            DirectPage(n);
        else
            AxisMasks(n);
        if constexpr ((D == 3 || Group2D) && !FixedSelf8) {
            if (fresh && final && !direct && cellCount > 1 && (qCount <= 320 || Pitch() >= 16)) {
                if (Wide && K() == 16 && !t.ignore_same_index)
                    ScoreCellGroups<true>(n);
                else
                    ScoreCellGroups(n);
                CreateVecIndex(lane, 0, TILE);
                PipeBarrier<PIPE_V>();
                return;
            }
        }
        // The cell-group and one-cell scorers never consume the wave maps.
        if constexpr (Wide || FixedSelf8) {
            if (!waveTablesReady) {
                InitWave();
                waveTablesReady = true;
            }
        }
        do {
            if (!direct)
                BuildPage(n, firstPage, wanted);
            wanted = 0;
            bool dense = fresh && firstPage;
            if (FixedSelf8 && dense && final && !direct && cellCount > 1)
                live = ScoreAllWaves<true>(n, live, dense, direct, final, wanted);
            else
                live = ScoreAllWaves<false>(n, live, dense, direct, final, wanted);
            firstPage = false;
        } while (live);
        // Restore the stream's lane vector after its storage held hit packets.
        CreateVecIndex(lane, 0, TILE);
        PipeBarrier<PIPE_V>();
    }

    // A complete reference stream can score a prepared grid in one pass.
    // Split reference streams and direct rows use the general path.
    __aicore__ inline void Flush(int n, bool fresh, bool final) {
        if constexpr (FixedSelf8 || Wide) {
            if (fresh && final && !pendingGrid && n > WIDTH && cellCount > 1) {
                if constexpr (FixedSelf8) {
                    AxisMasks(n);
                    if (!waveTablesReady) {
                        InitWave();
                        waveTablesReady = true;
                    }
                    uint64_t wanted = occupiedCells;
                    BuildPage(n, true, wanted);
                    wanted = 0;
                    int live = ScoreAllWaves<true>(n, qCount, true, false, true, wanted);
                    while (live) {
                        BuildPage(n, false, wanted);
                        wanted = 0;
                        live = ScoreAllWaves<false, true>(n, live, false, false, true, wanted);
                    }
                    CreateVecIndex(lane, 0, TILE);
                    PipeBarrier<PIPE_V>();
                    return;
                } else if (K() == 16 && !t.ignore_same_index) {
                    AxisMasks(n);
                    ScoreCellGroups<true>(n);
                    CreateVecIndex(lane, 0, TILE);
                    PipeBarrier<PIPE_V>();
                    return;
                }
            }
        }
        // Keep the FP16 single-flush group scorer beside StreamX in the linked image.
        if constexpr (D == 3 && sizeof(DT_X) == 2 && !Wide && !FixedSelf8) {
            if (fresh && final && !pendingGrid && n > WIDTH && cellCount > 1 &&
                (qCount <= 320 || Pitch() >= 16)) {
                AxisMasks(n);
                if (K() == 16)
                    ScoreCellGroups<true>(n);
                else
                    ScoreCellGroups(n);
                CreateVecIndex(lane, 0, TILE);
                PipeBarrier<PIPE_V>();
                return;
            }
        }
        FlushGeneral(n, fresh, final);
    }

    __attribute__((noinline)) __aicore__ void Write(bool contiguous) {
        if constexpr (Wide || FixedSelf8) ICachePreLoad(2);
        // The stream arena fits both int64 planes for a full eight-slot chunk.
        // The other pitches stage as many rows as fit in the candidate arrays.
        auto storage = FixedSelf8 ? soa : candidates;
        auto qOut = storage.template ReinterpretCast<int64_t>();
        constexpr int ROW_WORDS = FixedSelf8 ? 2 * Y_CAP * 8 : X_CAP * (D + 1) / 2;
        static_assert(!FixedSelf8 || 2 * ROW_WORDS <= sizeof(Buffers::stream) / sizeof(float));
        auto jOut = storage[ROW_WORDS].template ReinterpretCast<int64_t>();
        const int maxRows = (ROW_WORDS / (2 * Pitch())) & ~7;
        for (int base = 0; base < qCount; base += maxRows) {
            const int rows = Min(qCount - base, maxRows);
            auto indices = qIndices[base];
            auto q32 = (FixedSelf8 ? candidates : tmp).template ReinterpretCast<int32_t>();
            auto sign = storage.template ReinterpretCast<int32_t>();
            const int blocks = Pitch() / 8;
            for (int b = 0; b < blocks; ++b)
                Brcb(q32[8 * b], indices, (rows + 7) / 8,
                     {static_cast<uint16_t>(blocks), static_cast<uint16_t>(blocks * 8)});
            Mins(sign, hits[base * Pitch()], 0, rows * Pitch());
            Cast(jOut, hits[base * Pitch()], RoundMode::CAST_NONE, rows * Pitch());
            PipeBarrier<PIPE_V>();
            auto words = q32.template ReinterpretCast<uint16_t>();
            Or(words, words, sign.template ReinterpretCast<uint16_t>(), rows * Pitch() * 2);
            PipeBarrier<PIPE_V>();
            Cast(qOut, q32, RoundMode::CAST_NONE, rows * Pitch());
            Fence<HardEvent::V_MTE3>();
            if (contiguous && Pitch() == K()) {
                int global = qGlobal[base];
                DataCopyExtParams copy{1, static_cast<uint32_t>(rows * K() * 8), 0, 0, 0};
                DataCopyPad(out[global * K() * 2], qOut.template ReinterpretCast<int32_t>(), copy);
                DataCopyPad(out[(t.m + global) * K() * 2], jOut.template ReinterpretCast<int32_t>(), copy);
            } else if ((K() & 3) == 0 && (t.m - 1) * (K() / 4) <= 65535) {
                // Both rows and their separating strides fit a regular block DMA.
                const int rowBlocks = K() / 4;
                auto *src = reinterpret_cast<__ubuf__ int32_t *>(qOut.GetPhyAddr());
                auto *dst = const_cast<__gm__ int32_t *>(out.GetPhyAddr());
                const int gmGap = (t.m - 1) * rowBlocks;
                int q = 0;
                for (; q + 4 <= rows; q += 4) {
                    int global[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        global[i] = qGlobal[base + q + i];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        copy_ubuf_to_gm(dst + global[i] * K() * 2, src + (q + i) * Pitch() * 2, 0, 2,
                                        rowBlocks, ROW_WORDS / 8 - rowBlocks, gmGap);
                }
                for (; q < rows; ++q) {
                    int global = qGlobal[base + q];
                    copy_ubuf_to_gm(dst + global * K() * 2, src + q * Pitch() * 2, 0, 2, rowBlocks,
                                        ROW_WORDS / 8 - rowBlocks, gmGap);
                }
            } else {
                const uint32_t rowBytes = K() * 8;
                DataCopyExtParams copy{2, rowBytes, static_cast<uint32_t>(ROW_WORDS / 8 - (rowBytes + 31) / 32),
                                       static_cast<uint32_t>((t.m - 1) * rowBytes), 0};
                int q = 0;
                for (; q + 4 <= rows; q += 4) {
                    int global[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        global[i] = qGlobal[base + q + i];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        DataCopyPad(out[global[i] * K() * 2],
                                    qOut.template ReinterpretCast<int32_t>()[(q + i) * Pitch() * 2], copy);
                }
                for (; q < rows; ++q) {
                    int global = qGlobal[base + q];
                    DataCopyPad(out[global * K() * 2], qOut.template ReinterpretCast<int32_t>()[q * Pitch() * 2],
                                    copy);
                }
            }
            Fence<HardEvent::MTE3_V>();
        }
    }
    static constexpr bool HALF_FILTER = D == 3 && sizeof(DT_X) == 4 && (Wide || FixedSelf8);
    struct HalfBounds {
        half lo[3], hi[3];
    };
    __attribute__((noinline)) __aicore__ HalfBounds CoarseBounds(const Box &box) {
        HalfBounds result;
#pragma clang loop unroll(disable)
        for (int d = 0; d < 3; ++d) {
            const float lo = box.lo[d], hi = box.hi[d];
            // Widen each finite face by a binary16 ULP and the minimum normal.
            // Open overflow faces to cover both saturating and infinite conversions.
            result.lo[d] = AbsScalar(lo) <= 65000.f ?
                static_cast<half>(lo - (AbsScalar(lo) * 0.001f + 0.000062f)) : static_cast<half>(-__builtin_inff());
            result.hi[d] = AbsScalar(hi) <= 65000.f ?
                static_cast<half>(hi + (AbsScalar(hi) * 0.001f + 0.000062f)) : static_cast<half>(__builtin_inff());
        }
        return result;
    }
    template <int Plane>
    __aicore__ inline LocalTensor<half> DecodeHalf(LocalTensor<float> input, LocalTensor<half> packed,
                                                    LocalTensor<uint32_t> rgb, int n) {
        auto axes = packed[3 * Plane];
        Cast(packed, input, RoundMode::CAST_RINT, 3 * n);
        PipeBarrier<PIPE_V>();
        auto *src = reinterpret_cast<__ubuf__ uint16_t *>(packed.GetPhyAddr());
        auto *dst = reinterpret_cast<__ubuf__ uint16_t *>(axes.GetPhyAddr());
        auto *pattern = reinterpret_cast<__ubuf__ uint16_t *>(rgb.GetPhyAddr());
        SetMaskCount();
        set_vector_mask(0, 3 * n);
        for (int d = 0; d < 3; ++d)
            vreducev2(dst + d * Plane, src, pattern + (d == 0 ? 0 : d == 1 ? 32 : 16), 1, 1, 0, 8, 0);
        SetMaskNorm();
        PipeBarrier<PIPE_V>();
        return axes;
    }
    // The mask selects potential matches. StreamX gathers their original FP32 coordinates.
    __aicore__ inline void HalfBox(LocalTensor<float> input, const HalfBounds &box, int n) {
        auto axes = DecodeHalf<TILE>(input, soa.template ReinterpretCast<half>(),
                                     patterns.template ReinterpretCast<uint32_t>(), n);
        const int repeats = (n + 127) / 128;
        SetMaskNorm();
        SetVectorMask<half>(128);
        for (int d = 0; d < 3; ++d) {
            CompareScalar<half, uint8_t, false>(masks[d * 256], axes[d * TILE], box.lo[d], CMPMODE::GE, 128, repeats, {});
            CompareScalar<half, uint8_t, false>(masks[(3 + d) * 256], axes[d * TILE], box.hi[d], CMPMODE::LE, 128, repeats, {});
        }
        auto bits = masks.template ReinterpretCast<uint16_t>();
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        SetVectorMask<uint16_t>(128);
        And<uint16_t, false>(bits, bits, bits[384], 128, 3, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        And<uint16_t, false>(bits, bits, bits[128], 128, 1, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        And<uint16_t, false>(bits, bits, bits[256], 128, 1, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
    }
    // Consume a single retained-reference page. A capacity miss happens before
    // scoring or publishing any row, so the general stream can replay it.
    __attribute__((noinline)) __aicore__ bool TrySingleStream(const Box &expanded) {
        const HalfBounds coarse = CoarseBounds(expanded);
        auto selected = soa[3 * D * TILE].template ReinterpretCast<int32_t>();
        auto bytes = selected[TILE];
        int retained = 0, live = 0;
        int base = xStart;
        if (base >= xEnd)
            return false;
        Duplicate(candidates.template ReinterpretCast<int32_t>(), static_cast<int32_t>(0x7fc00000), X_CAP);
        Fence<HardEvent::V_MTE2>();
        FetchX(0, base, Min(TILE, xEnd - base));
        unsigned slot = 0;
        unsigned busy = 0;
        for (;;) {
            const int len = Min(TILE, xEnd - base);
            const bool next = base + len < xEnd;
            if (next) {
                if (busy & (1u << (1 - slot))) {
                    WaitFlag<HardEvent::V_MTE2>(slot ? EVENT_ID3 : EVENT_ID4);
                    busy &= ~(1u << (1 - slot));
                }
                FetchX(1 - slot, base + len, Min(TILE, xEnd - base - len));
            }
            WaitFlag<HardEvent::MTE2_V>(slot ? EVENT_ID4 : EVENT_ID3);
            auto current = soa[(D + slot * D) * TILE];
            HalfBox(current, coarse, len);
            uint64_t count;
            GatherMask(selected, lane, masks.template ReinterpretCast<uint32_t>(), true, len, {1, 1, 8, 0}, count);
            const int take = static_cast<int>(count);
            if (take > X_CAP - retained) {
                if (next)
                    WaitFlag<HardEvent::MTE2_V>(slot ? EVENT_ID3 : EVENT_ID4);
                if (busy & 1u)
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                if (busy & 2u)
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
                Fence<HardEvent::V_MTE2>();
                return false;
            }
            if (take) {
                Adds(candidates[D * X_STRIDE + retained].template ReinterpretCast<int32_t>(), selected, base, take);
                Muls(bytes, selected, 12, take);
                PipeBarrier<PIPE_V>();
                for (int d = 0; d < D; ++d)
                    Gather(candidates[d * X_STRIDE + retained], current, bytes.template ReinterpretCast<uint32_t>(),
                           4u * d, take);
                live = retained + take;
                retained = Round8(live);
            }
            if (!next)
                break;
            SetFlag<HardEvent::V_MTE2>(slot ? EVENT_ID4 : EVENT_ID3);
            // Before this raw slot is recycled, finish all three exact gathers.
            busy |= 1u << slot;
            slot = 1 - slot;
            base += len;
        }
        if (busy & 1u)
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        if (busy & 2u)
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
        PipeBarrier<PIPE_V>();
        if (live > WIDTH && cellCount > 1) {
            AxisMasks(live);
            ScoreCellGroups<true>(live);
            CreateVecIndex(lane, 0, TILE);
            PipeBarrier<PIPE_V>();
            return true;
        }
        if (live)
            Flush(live, true, true);
        return true;
    }
    __attribute__((always_inline)) __aicore__ inline void StreamPages(Box &expanded, bool spatial) {
        if constexpr (Wide || FixedSelf8) ICachePreLoad(2);
        int retained = 0;
        bool fresh = true;
        int slot = 0;
        bool prefetched = false;
        unsigned released = 0;
        HalfBounds coarse;
        if constexpr (HALF_FILTER)
            coarse = CoarseBounds(expanded);
        if constexpr (HALF_FILTER) {
            // The exact gathers write only their live lanes. Pre-fill the X
            // plane once so the alignment gaps between tiles remain invalid.
            Duplicate(candidates.template ReinterpretCast<int32_t>(), static_cast<int32_t>(0x7fc00000), X_CAP);
            PipeBarrier<PIPE_V>();
        }
        for (int base = xStart; base < xEnd && active;) {
            const int len = Min(TILE, xEnd - base);
            if (!prefetched) {
                Fence<HardEvent::V_MTE2>();
                FetchX(slot, base, len);
            }
            prefetched = base + len < xEnd;
            if (prefetched) {
                const int next = 1 - slot;
                if (released & (1u << next)) {
                    WaitFlag<HardEvent::V_MTE2>(next ? EVENT_ID4 : EVENT_ID3);
                    released &= ~(1u << next);
                }
                FetchX(next, base + len, Min(TILE, xEnd - base - len));
            }
            WaitFlag<HardEvent::MTE2_V>(slot ? EVENT_ID4 : EVENT_ID3);
            auto current = soa[(D + slot * D) * TILE];
            if constexpr (sizeof(DT_X) == 2) {
                current = soa[2 * D * TILE];
                auto input = soa[D * TILE].template ReinterpretCast<DT_X>()[slot * D * TILE];
                Cast(current, input, RoundMode::CAST_NONE, len * D);
                PipeBarrier<PIPE_V>();
            }
            if constexpr (HALF_FILTER) {
                HalfBox(current, coarse, len);
            } else {
                Decode(current, len);
                SetFlag<HardEvent::V_MTE2>(slot ? EVENT_ID4 : EVENT_ID3);
                released |= 1u << slot;
                slot = 1 - slot;
                BoxMask(soa, TILE, expanded, Round64(len));
            }
            auto selected = soa[3 * D * TILE].template ReinterpretCast<int32_t>();
            uint64_t matched;
            GatherMask(selected, lane, masks.template ReinterpretCast<uint32_t>(), true, len, {1, 1, 8, 0},
                       matched);
            const int take = Min(static_cast<int>(matched), X_CAP - retained);
            int consumed = len;
            if (take < matched) {
                Fence<HardEvent::V_S>();
                consumed = selected.GetValue(take - 1) + 1;
                Fence<HardEvent::S_V>();
            }
            if (take) {
                Adds(candidates[D * X_STRIDE + retained].template ReinterpretCast<int32_t>(), selected, base, take);
                if constexpr (HALF_FILTER) {
                    auto bytes = selected[TILE];
                    Muls(bytes, selected, 12, take);
                    PipeBarrier<PIPE_V>();
                    for (int d = 0; d < D; ++d)
                        Gather(candidates[d * X_STRIDE + retained], current,
                               bytes.template ReinterpretCast<uint32_t>(), d * 4u, take);
                    PipeBarrier<PIPE_V>();
                } else if constexpr (Wide) {
                    auto bytes = selected[TILE];
                    ShiftLeft(bytes, selected, 2, take);
                    PipeBarrier<PIPE_V>();
                    for (int d = 0; d < D; ++d)
                        Gather(candidates[d * X_STRIDE + retained], soa[d * TILE],
                               bytes.template ReinterpretCast<uint32_t>(), 0u, take);
                    PipeBarrier<PIPE_V>();
                } else {
                    PackPlanes(candidates, X_STRIDE, retained, consumed);
                }
            }
            if constexpr (HALF_FILTER) {
                SetFlag<HardEvent::V_MTE2>(slot ? EVENT_ID4 : EVENT_ID3);
                released |= 1u << slot;
                slot = 1 - slot;
            }
            const int valid = retained + take;
            base += consumed;
            retained = Round8(valid);
            if (!HALF_FILTER && valid < retained) {
                uint64_t pad[2] = {static_cast<uint64_t>((0xffu << (valid & 7)) & 0xffu), 0};
                Duplicate(candidates.template ReinterpretCast<int32_t>()[valid & ~7],
                          static_cast<int32_t>(0x7fc00000), pad, 1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            if (valid && (retained == X_CAP || base == xEnd || (!spatial && fresh && valid >= WIDTH))) {
                if (prefetched) {
                    WaitFlag<HardEvent::MTE2_V>(slot ? EVENT_ID4 : EVENT_ID3);
                    prefetched = false;
                }
                if (released & 1u)
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                if (released & 2u)
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
                released = 0;
                Flush(valid, fresh, base == xEnd);
                if constexpr (HALF_FILTER) {
                    if (base < xEnd && active) {
                        Duplicate(candidates.template ReinterpretCast<int32_t>(), static_cast<int32_t>(0x7fc00000), X_CAP);
                        PipeBarrier<PIPE_V>();
                    }
                }
                if (base < xEnd && active > 0 && active <= 16 && active * 4 < qCount) {
                    Fence<HardEvent::V_S>();
                    for (int d = 0; d < D; ++d) {
                        expanded.lo[d] = BIG;
                        expanded.hi[d] = -BIG;
                    }
                    for (int q = 0; q < qCount; ++q)
                        if (qGlobal[q] >= 0 && found.GetValue(q) < K()) {
                            for (int d = 0; d < D; ++d) {
                                float v = qPoints.GetValue(d * QueryCapacity() + q);
                                if (v < expanded.lo[d])
                                    expanded.lo[d] = v;
                                if (v > expanded.hi[d])
                                    expanded.hi[d] = v;
                            }
                        }
                    Expand(expanded);
                    if constexpr (HALF_FILTER)
                        coarse = CoarseBounds(expanded);
                    Fence<HardEvent::S_V>();
                }
                retained = 0;
                fresh = false;
            }
        }
        if (released & 1u)
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        if (released & 2u)
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
    }
    __attribute__((noinline)) __aicore__ void StreamX(Box &expanded, bool spatial) {
        StreamPages(expanded, spatial);
    }

    // Keep the multi-page replay outside the regular Wide scan and scoring block.
    __attribute__((noinline, section(".radius_wide_pages"))) __aicore__ void StreamWidePages(Box &expanded, bool spatial) {
        StreamPages(expanded, spatial);
    }

    __attribute__((noinline, aligned(Wide && sizeof(DT_X) == 4 ? 16384 : 4))) __aicore__ void RunChunk(bool spatial) {
        if constexpr (Wide || FixedSelf8) ICachePreLoad(2);
        if constexpr (D == 3 && !Wide && !FixedSelf8) ICachePreLoad(7);
        if (!qCount)
            return;
        if (qCount != active) {
            // Compact the padded tile boundaries once for this whole chunk.
            // active counts exactly the real rows appended by Pull.
            PipeBarrier<PIPE_V>();
            CompareScalar(masks, qIndices, -1, CMPMODE::EQ, Round64(qCount));
            PipeBarrier<PIPE_V>();
            auto valid = masks.template ReinterpretCast<uint16_t>();
            Not(valid, valid, Round64(qCount) / 16);
            PipeBarrier<PIPE_V>();
            auto *keep = reinterpret_cast<__ubuf__ uint32_t *>(masks.GetPhyAddr());
            SetMaskCount();
            set_vector_mask(0, qCount);
            #pragma clang loop unroll(disable)
            for (int d = 0; d <= D; ++d) {
                auto *src = reinterpret_cast<__ubuf__ uint32_t *>(qPoints[d * QueryCapacity()].GetPhyAddr());
                auto *dst = reinterpret_cast<__ubuf__ uint32_t *>(soa[d * Y_CAP].GetPhyAddr());
                vreducev2(dst, src, keep, 1, 1, 0, 8, 0);
            }
            SetMaskNorm();
            PipeBarrier<PIPE_V>();
            #pragma clang loop unroll(disable)
            for (int d = 0; d <= D; ++d)
                DataCopy(qPoints[d * QueryCapacity()], soa[d * Y_CAP], Round8(active));
            PipeBarrier<PIPE_V>();
            qCount = active;
        }
        ReduceBounds(qPoints, QueryCapacity(), qCount);
        Fence<HardEvent::V_S>();
        for (int d = 0; d < D; ++d) {
            chunkBox.lo[d] = tmp.GetValue(16 * d);
            chunkBox.hi[d] = tmp.GetValue(16 * d + 8);
        }
        Fence<HardEvent::S_V>();
        pendingGrid = qCount <= 48;
        if (!pendingGrid)
            PrepareGrid();
        Box expanded = chunkBox;
        Expand(expanded);
        Duplicate(found.template ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), (qCount + 1) / 2);
        Duplicate(hits, -1, qCount * Pitch());
        for (int d = 0; d < D; ++d)
            candidates.SetValue(d * X_STRIDE + X_CAP, __builtin_nanf(""));
        candidates[D * X_STRIDE].template ReinterpretCast<int32_t>().SetValue(X_CAP, -1);
        Fence<HardEvent::S_V>();
        if constexpr (Wide && HALF_FILTER) {
            if (!spatial || pendingGrid || K() != 16 || t.ignore_same_index || !TrySingleStream(expanded))
                StreamWidePages(expanded, spatial);
        } else
            StreamX(expanded, spatial);
        Fence<HardEvent::V_S>();
        Write(!spatial);
        qCount = 0;
    }

    // A regular brick is a complete partition even when two nearby cuts
    // round to the same binary16 value. Its exact FP32 bounds are recomputed
    // from the gathered query coordinates in RunChunk.
    static constexpr int PULL_TILE = 3072;
    __aicore__ inline void HalfOwner(int brick, int n, LocalTensor<float> input,
                                     LocalTensor<uint8_t> flags, LocalTensor<uint32_t> rgb) {
        auto axes = DecodeHalf<PULL_TILE>(input, candidates.template ReinterpretCast<half>(), rgb, n);
        const int extent = (n + 127) & ~127;
        auto bits = flags.template ReinterpretCast<uint16_t>();
        SetMaskNorm();
        SetVectorMask<half>(128);
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            const int b = brick % Dims(d);
            brick /= Dims(d);
            const half lo = b ? static_cast<half>(edge[d][b]) : static_cast<half>(-__builtin_inff());
            CompareScalar<half, uint8_t, false>(flags[d * 512], axes[d * PULL_TILE], lo, CMPMODE::LT, 128, extent / 128, {});
            if (b + 1 < Dims(d))
                CompareScalar<half, uint8_t, false>(flags[(D + d) * 512], axes[d * PULL_TILE],
                    static_cast<half>(edge[d][b + 1]), CMPMODE::LT, 128, extent / 128, {});
            else
                Duplicate<uint16_t, false>(bits[(D + d) * 256], static_cast<uint16_t>(65535), 128, 2, 1, 8);
        }
        PipeBarrier<PIPE_V>();
        Not<uint16_t, false>(bits, bits, 128, 6, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        And<uint16_t, false>(bits, bits, bits[768], 128, 6, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        And<uint16_t, false>(bits, bits, bits[256], 128, 2, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        And<uint16_t, false>(bits, bits, bits[512], 128, 2, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
    }
    // Adjacent tiles can leave up to seven alignment slots between query groups.
    // Pull marks those slots with negative IDs.
    __attribute__((noinline)) __aicore__ void Pull(int begin, int end, int brick, int sub, int num) {
        if constexpr (Wide || FixedSelf8) ICachePreLoad(3);
        if constexpr (D == 3 && !Wide && !FixedSelf8) ICachePreLoad(3);
        qCount = 0;
        active = 0;
        int phase = 0;
        bool clearIndices = true;
        while (begin < end) {
            if (clearIndices) {
                Duplicate(qIndices, -1, QueryCapacity());
                PipeBarrier<PIPE_V>();
                clearIndices = false;
            }
            const int n = Min(TILE, end - begin);
            if (begin != cachedBegin)
                Load(y, begin, n);
            cachedBegin = -1;
            int consumed = n, take = 0;
            const int dst = Round8(qCount), space = QueryCapacity() - dst;
            if (brick < 0) {
                take = Min(n, space);
                for (int d = 0; d < D; ++d)
                    DataCopy(qPoints[d * QueryCapacity() + dst], soa[d * TILE], Round8(take));
                Adds(qIndices[dst], lane, begin, take);
                consumed = take;
            } else {
                BrickMask(brick, Round64(n));
                auto sel = raw.template ReinterpretCast<int32_t>();
                uint64_t count;
                GatherMask(sel, lane, masks.template ReinterpretCast<uint32_t>(), true, n, {1, 1, 8, 0}, count);
                const int matched = static_cast<int>(count);
                int first = num == 1 ? 0 : (sub - phase + num) % num;
                take = first < matched ? Min(space, 1 + (matched - 1 - first) / num) : 0;
                int visited = matched;
                if (take) {
                    if (num > 1) {
                        auto subset = candidates.template ReinterpretCast<int32_t>();
                        auto offsets = subset[X_STRIDE];
                        Muls(offsets, lane, num * 4, take);
                        PipeBarrier<PIPE_V>();
                        Adds(offsets, offsets, first * 4, take);
                        PipeBarrier<PIPE_V>();
                        Gather(subset, sel, offsets.template ReinterpretCast<uint32_t>(), 0u, take);
                        PipeBarrier<PIPE_V>();
                        sel = subset;
                    }
                    if (take == space) {
                        Fence<HardEvent::V_S>();
                        consumed = sel.GetValue(take - 1) + 1;
                        visited = first + (take - 1) * num + 1;
                        Fence<HardEvent::S_V>();
                    }
                    Adds(qIndices[dst], sel, begin, take);
                    // qIndices and the byte-offset gather consume the same selection.
                    PipeBarrier<PIPE_V>();
                    Muls(sel, sel, 4, take);
                    PipeBarrier<PIPE_V>();
                    for (int d = 0; d < D; ++d)
                        Gather(qPoints[d * QueryCapacity() + dst], soa[d * TILE], sel.template ReinterpretCast<uint32_t>(),
                               0u, take);
                }
                if (num > 1)
                    phase = (phase + visited) % num;
            }
            if (take) {
                qCount = dst + take;
                active += take;
            }
            begin += consumed;
            if (Round8(qCount) == QueryCapacity() || begin == end) {
                RunChunk(brick >= 0);
                active = 0;
                clearIndices = true;
            }
        }
    }
    __attribute__((noinline)) __aicore__ void PullRegular(int begin, int end) {
        qCount = active = 0;
        bool clear = true;
        // Candidates and streaming planes are dead until RunChunk. While a
        // tile is classified, MTE2 fills the other AoS slot for the next tile.
        constexpr int candidateWords = (D + 1) * X_STRIDE;
        constexpr int maskOffset = (3 * PULL_TILE - candidateWords + 255) & ~255;
        constexpr int maskPlaneBytes = 512;  // two full uint16 mask repeats
        constexpr int rgbOffset = maskOffset + 6 * maskPlaneBytes / sizeof(float);
        constexpr int patternWords = 3 * PULL_TILE / 32 + 16;
        constexpr int tileOffset = rgbOffset + ((patternWords + 63) & ~63);
        static_assert(maskOffset >= 0 && candidateWords + maskOffset >= 3 * PULL_TILE);
        static_assert(tileOffset + 2 * D * PULL_TILE <= sizeof(Buffers::stream) / sizeof(float));
        static_assert(2 * PACK_STRIDE >= PULL_TILE);
        auto flags = soa[maskOffset].template ReinterpretCast<uint8_t>();
        auto rgb = soa[rgbOffset].template ReinterpretCast<uint32_t>();
        auto tiles = soa[tileOffset];
        cachedBegin = -1;
        // Each owner visits the same GM tiles in a cyclic order. Only query
        // order changes. StreamX always visits references in increasing ID order.
        const int originalEnd = end, originalBegin = begin;
        const int tilesPerBatch = (end - begin + PULL_TILE - 1) / PULL_TILE;
        const int first = begin + (core % tilesPerBatch) * PULL_TILE;
        begin = first;
        int slot = 0;
        bool ready = false;
        unsigned released = 0;
        while (begin < end) {
            const int n = Min(PULL_TILE, end - begin);
            auto input = tiles[slot * D * PULL_TILE];
            if (!ready) {
                Fence<HardEvent::V_MTE2>();
                DataCopyPad(input, y[begin * D], {1, static_cast<uint32_t>(n * D * 4), 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(slot ? EVENT_ID4 : EVENT_ID3);
            }
            int nextBegin = begin + n;
            int nextEnd = end;
            if (nextBegin == originalEnd && first > originalBegin) {
                nextBegin = originalBegin;
                nextEnd = first;
            }
            ready = nextBegin < nextEnd;
            if (ready) {
                const int next = 1 - slot, count = Min(PULL_TILE, nextEnd - nextBegin);
                if (released & (1u << next)) {
                    WaitFlag<HardEvent::V_MTE2>(next ? EVENT_ID4 : EVENT_ID3);
                    released &= ~(1u << next);
                }
                DataCopyPad(tiles[next * D * PULL_TILE], y[nextBegin * D],
                            {1, static_cast<uint32_t>(count * D * 4), 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(next ? EVENT_ID4 : EVENT_ID3);
            }
            WaitFlag<HardEvent::MTE2_V>(slot ? EVENT_ID4 : EVENT_ID3);
            if (clear) {
                CreateVecIndex(lane, 0, PULL_TILE);
                constexpr int period = 3 * TILE / 32;
                DataCopy(rgb, patterns.template ReinterpretCast<uint32_t>(), period);
                DataCopy(rgb[period], patterns.template ReinterpretCast<uint32_t>(), patternWords - period);
                Duplicate(qIndices, -1, QueryCapacity());
                PipeBarrier<PIPE_V>();
                clear = false;
            }
            HalfOwner(core, n, input, flags, rgb);
            auto sel = candidates.template ReinterpretCast<int32_t>();
            uint64_t matched;
            GatherMask(sel, lane, flags.template ReinterpretCast<uint32_t>(), true, n, {1, 1, 8, 0}, matched);
            const int dst = Round8(qCount), space = QueryCapacity() - dst;
            const int take = Min(space, static_cast<int>(matched));
            int consumed = n;
            if (take) {
                if (take < matched) {
                    Fence<HardEvent::V_S>();
                    consumed = sel.GetValue(take - 1) + 1;
                    Fence<HardEvent::S_V>();
                }
                Adds(qIndices[dst], sel, begin, take);
                auto offsets = sel[PULL_TILE];
                Muls(offsets, sel, 12, take);
                PipeBarrier<PIPE_V>();
                for (int d = 0; d < D; ++d)
                    Gather(qPoints[d * QueryCapacity() + dst], input, offsets.template ReinterpretCast<uint32_t>(),
                           d * 4u, take);
                PipeBarrier<PIPE_V>();
                qCount = dst + take;
                active += take;
            }
            SetFlag<HardEvent::V_MTE2>(slot ? EVENT_ID4 : EVENT_ID3);
            released |= 1u << slot;
            slot = 1 - slot;
            if (consumed == n) {
                begin = nextBegin;
                end = nextEnd;
            } else {
                begin += consumed;
            }
            if (Round8(qCount) == QueryCapacity() || begin == end) {
                if (ready) WaitFlag<HardEvent::MTE2_V>(slot ? EVENT_ID4 : EVENT_ID3);
                if (released & 1u) WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                if (released & 2u) WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
                ready = false;
                released = 0;
                RunChunk(true);
                qCount = active = 0;
                clear = true;
            }
        }
    }
    // Keep a complete regular query tile in UB and gather each owned row once.
    // Oversized ownership reuses Pull with the same FP32 cuts and ascending input order.
    __attribute__((noinline)) __aicore__ bool PullWholeTile(int begin, int n) {
        constexpr int width = 4096, maskWords = 3 * width / 32 + 16;
        static_assert(3 * width <= (D + 1) * X_STRIDE);
        static_assert(3 * width + 1024 + 2 * width + maskWords <= sizeof(Buffers::stream) / sizeof(float));
        // The raw AoS is dead once all three planes have been extracted.
        // Its first three old tile positions hold the sample consumed by RegularBrickSample.

        auto input = soa;
        auto flags = soa[3 * width].template ReinterpretCast<uint8_t>();
        auto words = flags.template ReinterpretCast<uint16_t>();
        auto seq = soa[3 * width + 1024].template ReinterpretCast<int32_t>();
        auto sel = seq[width];
        auto pred = sel[width].template ReinterpretCast<uint32_t>();
        Fence<HardEvent::V_MTE2>();
        DataCopyPad(input, y[begin * D], {1, static_cast<uint32_t>(n * D * 4), 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        DataCopy(pred, patterns.template ReinterpretCast<uint32_t>(), 192);
        PipeBarrier<PIPE_V>();
        DataCopy(pred[192], pred, 192);
        PipeBarrier<PIPE_V>();
        DataCopy(pred[384], pred, 16);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        PipeBarrier<PIPE_V>();
        auto *src = reinterpret_cast<__ubuf__ uint32_t *>(input.GetPhyAddr());
        auto *dst = reinterpret_cast<__ubuf__ uint32_t *>(candidates.GetPhyAddr());
        auto *rgb = reinterpret_cast<__ubuf__ uint32_t *>(pred.GetPhyAddr());
        SetMaskCount();
        set_vector_mask(0, 3 * n);
        for (int d = 0; d < 3; ++d)
            vreducev2(dst + d * width, src, rgb + (d == 1 ? 16 : d == 2 ? 8 : 0), 1, 1, 0, 8, 0);
        SetMaskNorm();
        PipeBarrier<PIPE_V>();
        for (int d = 0; d < 3; ++d)
            DataCopy(soa[d * TILE], candidates[d * width], 256);
        PipeBarrier<PIPE_V>();
        if (!RegularBrickSample(Min(SAMPLE, n), 128))
            return false;
        CreateVecIndex(seq, 0, width);
        PipeBarrier<PIPE_V>();
        int owner = core;
        for (int d = 0; d < 3; ++d) {
            const int part = owner % Dims(d);
            owner /= Dims(d);
            if (part)
                CompareScalar(flags[d * 512], candidates[d * width], edge[d][part], CMPMODE::LT, Round64(n));
            else
                Duplicate(words[d * 256], static_cast<uint16_t>(0), 256);
            if (part + 1 < Dims(d))
                CompareScalar(flags[(d + 3) * 512], candidates[d * width], edge[d][part + 1], CMPMODE::LT, Round64(n));
            else
                Duplicate(words[(d + 3) * 256], static_cast<uint16_t>(65535), 256);
        }
        PipeBarrier<PIPE_V>();
        Not(words, words, 768);
        PipeBarrier<PIPE_V>();
        And(words, words, words[768], 768);
        PipeBarrier<PIPE_V>();
        And(words, words, words[256], 256);
        PipeBarrier<PIPE_V>();
        And(words, words, words[512], 256);
        PipeBarrier<PIPE_V>();
        uint64_t count;
        GatherMask(sel, seq, flags.template ReinterpretCast<uint32_t>(), true, n, {1, 1, 8, 0}, count);
        if (count > QueryCapacity()) {
            cachedBegin = -1;
            Pull(begin, begin + n, core, 0, 1);
            return true;
        }
        qCount = active = static_cast<int>(count);
        if (qCount) {
            Adds(qIndices, sel, begin, qCount);
            Muls(sel, sel, 4, qCount);
            PipeBarrier<PIPE_V>();
            for (int d = 0; d < 3; ++d)
                Gather(qPoints[d * QueryCapacity()], candidates[d * width], sel.template ReinterpretCast<uint32_t>(),
                       0u, qCount);
            PipeBarrier<PIPE_V>();
            RunChunk(true);
        }
        cachedBegin = -1;
        return true;
    }
    __aicore__ inline void Dense(int begin, int n) {
        Pull(begin + n * core / cores, begin + n * (core + 1) / cores, -1, 0, 1);
    }
    __aicore__ inline void Batch(int begin, int n) {
        if (!n)
            return;
        if (xEnd - xStart <= 1024 || n < 64 || !(t.r2 < BIG)) {
            Dense(begin, n);
            return;
        }
        if constexpr (Wide && sizeof(DT_X) == 4 && D == 3)
            if (n >= 256 && n <= 4096 && cores == BRICKS && PullWholeTile(begin, n))
                return;
        const int sample = Min(n <= 2048 ? 256 : SAMPLE, n);
        int hist[BRICKS] = {};
        Load(y, begin, Min(TILE, n));
        cachedBegin = begin;
        // At high occupancy use the full sample to keep the outer bricks
        // from exceeding the short-row capacity and forcing another x scan.
        bool shortSample = true;
        if constexpr (FixedSelf8)
            shortSample = 5 * n < 4 * cores * QueryCapacity();
        if (RegularBrickSample(sample, shortSample ? Min(sample, 128) : Min(n, 1024))) {
            if constexpr (D == 3 && sizeof(DT_X) == 4 && FixedSelf8)
                PullRegular(begin, begin + n);
            else
                Pull(begin, begin + n, core, 0, 1);
            return;
        }
        if (!(Wide || FixedSelf8 ? SampleShortRows(sample, hist) : Sample(sample, hist))) {
            Dense(begin, n);
            return;
        }
        if (sampledEven) {
            Pull(begin, begin + n, core, 0, 1);
            return;
        }
        int peak = 0, occupied = 0;
        for (int b = 0; b < BRICKS; ++b) {
            if (hist[b] > peak)
                peak = hist[b];
            occupied += hist[b] != 0;
        }
        if (cores == BRICKS && occupied == BRICKS && peak * BRICKS < 5 * sample / 2) {
            Pull(begin, begin + n, core, 0, 1);
            return;
        }
        // Every observed brick gets a share proportional to its query count.
        // Reserve one unit for an unseen brick if the sample was incomplete.
        int mass = sample;
        // Quantization at a sample edge may round differently from BrickMask.
        // Give every unseen brick an owner even if the whole batch was sampled.
        for (int b = 0; b < BRICKS; ++b)
            if (!hist[b]) {
                hist[b] = 1;
                ++mass;
            }
        int prefix = 0;
        for (int b = 0; b < BRICKS; ++b) {
            if (!hist[b])
                continue;
            const int first = prefix * cores / mass;
            prefix += hist[b];
            const int last = (prefix * cores - 1) / mass;
            if (core >= first && core <= last)
                Pull(begin, begin + n, b, core - first, last - first + 1);
        }
    }

    // A whole small reference graph fits in UB. Score contiguous query rows
    // against its SoA planes, then compact each bitmap in original index order.
    __attribute__((noinline)) __aicore__ void LocalBatch(int begin, int end) {
        const int count = xEnd - xStart;
        const int stride = (count + 255) & ~255;
        const int pitch = Pitch();
        for (; begin < end; begin += qCount) {
            qCount = Min(QueryCapacity(), end - begin);
            Load(y, begin, qCount);
            for (int d = 0; d < D; ++d)
                DataCopy(qPoints[d * QueryCapacity()], soa[d * TILE], Round8(qCount));
            Adds(qIndices, lane, begin, qCount);
            PipeBarrier<PIPE_V>();
            if (count == 0) {
                Duplicate(hits, -1, qCount * pitch);
            } else {
                Load(x, xStart, count);
                auto ids = candidates[D * X_STRIDE].template ReinterpretCast<int32_t>();
                Adds(ids, lane, xStart, stride);
                auto work = raw;
                const int group = Min(16, 4096 / stride);
                for (int base = 0; base < qCount; base += group) {
                    const int rows = Min(group, qCount - base);
                    const int plane = rows * stride;
                    Fence<HardEvent::V_S>();
                    for (int d = 0; d < D; ++d)
                        for (int i = 0; i < rows; ++i)
                            Adds(work[d * plane + i * stride], soa[d * TILE],
                                 -qPoints.GetValue(d * QueryCapacity() + base + i), stride);
                    PipeBarrier<PIPE_V>();
                    Mul(work, work, work, D * plane);
                    PipeBarrier<PIPE_V>();
                    Add(work, work, work[plane], plane);
                    if constexpr (D == 3) {
                        PipeBarrier<PIPE_V>();
                        Add(work, work, work[2 * plane], plane);
                    }
                    if (t.ignore_same_index) {
                        Fence<HardEvent::V_S>();
                        for (int i = 0; i < rows; ++i) {
                            const int diag = begin + base + i - xStart;
                            if (diag >= 0 && diag < count) work.SetValue(i * stride + diag, BIG);
                        }
                        Fence<HardEvent::S_V>();
                    }
                    PipeBarrier<PIPE_V>();
                    CompareScalar(masks, work, t.r2, CMPMODE::LE, plane);
                    auto strips = work[plane].template ReinterpretCast<int32_t>();
                    Duplicate(strips, -1, plane);
                    PipeBarrier<PIPE_V>();
                    auto *dst = reinterpret_cast<__ubuf__ uint32_t *>(strips.GetPhyAddr());
                    auto *src = reinterpret_cast<__ubuf__ uint32_t *>(ids.GetPhyAddr());
                    auto *bits = reinterpret_cast<__ubuf__ uint32_t *>(masks.GetPhyAddr());
                    SetMaskCount();
                    set_vector_mask(0, count);
                    for (int i = 0; i < rows; ++i)
                        vreducev2(dst + i * stride, src, bits + i * (stride / 32), 1, 1, 0, 8, 0);
                    SetMaskNorm();
                    PipeBarrier<PIPE_V>();
                    DataCopy(hits[base * pitch], strips,
                             DataCopyParams{static_cast<uint16_t>(rows), static_cast<uint16_t>(pitch / 8),
                                            static_cast<uint16_t>((stride - pitch) / 8), 0});
                    PipeBarrier<PIPE_V>();
                }
            }
            Fence<HardEvent::V_S>();
            Write(true);
        }
    }

    __attribute__((noinline, section(".text.radius_batch_budget"))) __aicore__ void ShareShortBatches(
            RadiusOrderedBatchPtr<DT_X> &xs, RadiusOrderedBatchPtr<DT_X> &ys, int step) {
        // Every X span of at least 4096 intersects one of these probes. All
        // cores share its short query batch, even between the coarse Y probes.
        constexpr int largeX = 4096, shortY = 64;
        int64_t bx = 0;
        for (int probe = 0; probe < t.n;) {
            bx = xs.BatchOf(probe, bx);
            xStart = xs.End(bx);
            xEnd = xs.End(bx + 1);
            const int begin = ys.End(bx), ny = ys.End(bx + 1) - begin;
            if (xEnd - xStart >= largeX && ny >= shortY && ny < step) {
                const int sample = Min(ny, 256);
                Load(y, begin, Min(TILE, ny));
                cachedBegin = begin;
                if (cores == BRICKS && RegularBrickSample(sample, Min(128, sample)))
                    Pull(begin, begin + ny, core, 0, 1);
                else
                    Dense(begin, ny);
                cachedBegin = -1;
            }
            probe = ((xEnd + largeX - 1) / largeX) * largeX;
        }
    }

    __aicore__ inline void StreamBatches(GM_ADDR pxAddr, GM_ADDR pyAddr) {
        auto cache = Buf<int64_t>(offsetof(Buffers, ptr));
        RadiusOrderedBatchPtr<DT_X> xs(pxAddr, cache, t.rx, t.n), ys(pyAddr, cache[20], t.ry, t.m);
        // Every batch at least one eighth of M long intersects a probe. Give
        // its spatial bricks to all cores once, even with leading/trailing empties.
        const int step = (t.m + 7) / 8;
        int64_t batch = 0;
        for (int probe = 0; probe < t.m;) {
            batch = ys.BatchOf(probe, batch);
            const int begin = ys.End(batch), end = ys.End(batch + 1);
            if (end - begin >= step) {
                xStart = xs.End(batch);
                xEnd = xs.End(batch + 1);
                if (end - begin == t.m || xEnd - xStart > TILE) {
                    Batch(begin, end - begin);
                    if (end - begin == t.m) return;
                }
            }
            probe = ((end + step - 1) / step) * step;
        }
        constexpr int largeX = 4096, shortY = 64;
        if (step > shortY && t.n >= largeX)
            ShareShortBatches(xs, ys, step);
        // Stripe smaller graphs to distribute both large and tiny X spans.
        constexpr int stripe = 48;
        batch = 0;
        for (int first = stripe * core; first < t.m; first += cores * stripe) {
            const int stop = Min(t.m, first + stripe);
            for (int q = first; q < stop;) {
                batch = ys.BatchOf(q, batch);
                const int end = ys.End(batch + 1), next = Min(stop, end);
                xStart = xs.End(batch);
                xEnd = xs.End(batch + 1);
                if (xEnd - xStart <= TILE)
                    LocalBatch(q, next);
                else {
                    const int ny = end - ys.End(batch);
                    if (ny < step && (ny < shortY || xEnd - xStart < largeX))
                        Pull(q, next, -1, 0, 1);
                }
                q = next;
            }
        }
    }

public:
    template<bool Stream = false>
    __aicore__ inline void Run(GM_ADDR xAddr, GM_ADDR yAddr, GM_ADDR pxAddr, GM_ADDR pyAddr, GM_ADDR outAddr,
                               const RadiusTilingData &data) {
        t = data;
        core = GetBlockIdx();
        cores = t.used_cores;
        runtimeK = t.max_num_neighbors;
        runtimePitch = Round8(K());
        runtimeCap = Min(Y_CAP, sizeof(Buffers::queryRows) / ((D + 3 + Pitch()) * sizeof(int32_t) + 1)) & ~7;
        x.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X *>(xAddr));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X *>(yAddr));
        px.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(pxAddr));
        py.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(pyAddr));
        out.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(outAddr));

        pipe.InitBuffer(arena, sizeof(Buffers));
        soa = Buf<float>(offsetof(Buffers, stream));
        raw = soa[(D + 1) * TILE];
        candidates = Buf<float>(offsetof(Buffers, x));
        bool prefetchedX = false;
        if constexpr (FixedSelf8 || (Wide && sizeof(DT_X) == 4)) {
            // Warm disjoint X slices across SMMU TLB and shared L2 while the vector
            // pipe builds its lane and RGB tables. Skip tiny inputs (< 1 page/core).
            const int points = static_cast<int>(t.n);
            if (points * D * sizeof(DT_X) >= cores * 4096u) {
                const int slice = Min((points + cores - 1) / cores, TILE);
                const int first = core * slice;
                const int count = Min(slice, points - first);
                if (count > 0) {
                    DataCopyPad(candidates.template ReinterpretCast<DT_X>(), x[first * D],
                                {1, static_cast<uint32_t>(count * D * sizeof(DT_X)), 0, 0, 0},
                                DataCopyPadExtParams<DT_X>{false, 0, 0, 0});
                    if constexpr (FixedSelf8 && sizeof(DT_X) == 4) {
                        const int ySlice = Min((static_cast<int>(t.m) + cores - 1) / cores, TILE);
                        const int yFirst = core * ySlice;
                        const int yCount = Min(ySlice, static_cast<int>(t.m) - yFirst);
                        if (yCount > 0)
                            DataCopyPad(soa.template ReinterpretCast<DT_X>(), y[yFirst * D],
                                        {1, static_cast<uint32_t>(yCount * D * sizeof(DT_X)), 0, 0, 0},
                                        DataCopyPadExtParams<DT_X>{false, 0, 0, 0});
                    }
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    prefetchedX = true;
                }
            }
        }
        tmp = Buf<float>(offsetof(Buffers, grid.wave));
        qPoints = Buf<float>(offsetof(Buffers, queryRows));
        qIndices = qPoints[D * QueryCapacity()].template ReinterpretCast<int32_t>();
        qGlobal = reinterpret_cast<__ubuf__ int32_t *>(qIndices.GetPhyAddr());
        order = qIndices[QueryCapacity()];
        cells = order[QueryCapacity()];
        hits = cells[QueryCapacity()];
        found = hits[QueryCapacity() * Pitch()].template ReinterpretCast<uint8_t>();
        masks = Buf<uint8_t>(offsetof(Buffers, mask));
        patterns = Buf<int32_t>(offsetof(Buffers, rgb));
        lane = Buf<int32_t>(offsetof(Buffers, packets));
        if constexpr (Wide || FixedSelf8)
            waveTablesReady = false;
        else if (Pitch() <= 32)
            InitWave();
        CreateVecIndex(lane, static_cast<int32_t>(0), TILE);
        if constexpr (D == 3) {
            // A strided RGB-style lane pattern repeats every three 32-bit words.
            // GatherMask streams the AoS tile and reads one bit per source element.
            uint32_t pattern[3] = {0x49249249u, 0x92492492u, 0x24924924u};
            auto layout = patterns.template ReinterpretCast<uint32_t>();
            constexpr int nWords = 3 * TILE / 32 + 16;
            // Offsets 0, 16 and 8 words give the three RGB phases, each
            // aligned to 32 bytes. All three gathers reuse the same pattern.
            for (int w = 0; w < 24; ++w)
                layout.SetValue(w, pattern[w % 3]);
            Fence<HardEvent::S_V>();
            for (int size = 24; size < nWords; size *= 2) {
                DataCopy(layout[size], layout, Min(size, nWords - size));
                PipeBarrier<PIPE_V>();
            }
        }
        if constexpr (FixedSelf8 || (Wide && sizeof(DT_X) == 4)) {
            if (prefetchedX)
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        if constexpr (Stream) {
            StreamBatches(pxAddr, pyAddr);
            return;
        }
        if (t.rx > 2 || t.ry > 2) {
            auto ptr = Buf<int32_t>(offsetof(Buffers, ptr));
            DataCopyPad(ptr, px, {1, static_cast<uint32_t>(t.rx * 8), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            DataCopyPad(ptr[40], py, {1, static_cast<uint32_t>(t.ry * 8), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            Fence<HardEvent::MTE2_S>();
        }
        for (int b = 0; b < t.ry - 1; ++b) {
            xStart = End(true, b);
            xEnd = End(true, b + 1);
            int start = End(false, b);
            Batch(start, End(false, b + 1) - start);
        }
    }
    // Keep the short-row paths and their helpers together in the instruction image.
    __attribute__((noinline, aligned(Wide && sizeof(DT_X) == 4 ? 4096 : 4))) __aicore__ void RunShortRows(
        GM_ADDR xAddr, GM_ADDR yAddr, GM_ADDR pxAddr, GM_ADDR pyAddr, GM_ADDR outAddr, const RadiusTilingData &data) {
        ICachePreLoad(4);
        Run(xAddr, yAddr, pxAddr, pyAddr, outAddr, data);
    }
};
