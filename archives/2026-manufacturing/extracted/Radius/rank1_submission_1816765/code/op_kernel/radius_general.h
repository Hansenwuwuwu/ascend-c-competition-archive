#pragma once

#include "kernel_operator.h"
#include "radius_tiling.h"
#include "radius_batch_ptr.h"

using namespace AscendC;

template <typename T, bool NSplit, uint32_t D, uint32_t PtrWindow = 2048>
class KernelRadius {
    // Runtime dimension is confined to the shared cold implementations.
    __attribute__((always_inline)) __aicore__ inline uint32_t Dimensions() const {
        if constexpr (D == 0) return static_cast<uint32_t>(t.d);
        return D;
    }
    static constexpr uint32_t TILE = 1024;
    static constexpr uint32_t WAVE = 4;
    static constexpr uint32_t BQ = 64;
    static constexpr uint32_t SLOTS = 2048;
    static constexpr uint32_t CHUNK = 256;
    static constexpr uint32_t PTR_WINDOW = PtrWindow;
    static constexpr uint32_t MASK_BYTES = WAVE * TILE / 8;
    static constexpr event_t E0 = static_cast<event_t>(0);
    static constexpr event_t E1 = static_cast<event_t>(1);
    static constexpr event_t M0 = static_cast<event_t>(2);
    static constexpr event_t M1 = static_cast<event_t>(3);

public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR px, GM_ADDR py, GM_ADDR out,
                               const RadiusTilingData &data) {
        t = data;
        const uint32_t dim = D ? D : static_cast<uint32_t>(t.d);
        core = GetBlockIdx();
        total = t.m * t.max_num_neighbors;
        xGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(x));
        yGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(y));
        pxGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(px));
        pyGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(py));
        outGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(out));
        // 163KiB UB, including four interleaved queries and two mask waves.
        const uint32_t rawTiles = NSplit ? 4 : 1;
        pipe.InitBuffer(rawBuf, rawTiles * 3 * TILE * sizeof(float));
        pipe.InitBuffer(castBuf, rawTiles * 3 * TILE * sizeof(float));
        pipe.InitBuffer(soaBuf, 3 * TILE * sizeof(float));
        pipe.InitBuffer(offBuf, 3 * TILE * sizeof(uint32_t));
        pipe.InitBuffer(yRawBuf, 1024);
        pipe.InitBuffer(yCastBuf, 1024);
        pipe.InitBuffer(diffBuf, 3 * WAVE * TILE * sizeof(float));
        pipe.InitBuffer(maskBuf, 2 * MASK_BYTES);
        if constexpr (!NSplit) {
            pipe.InitBuffer(pxBuf, PTR_WINDOW * sizeof(int64_t));
            pipe.InitBuffer(pyBuf, PTR_WINDOW * sizeof(int64_t));
            pipe.InitBuffer(outQBuf, SLOTS * sizeof(int64_t));
            pipe.InitBuffer(outJBuf, SLOTS * sizeof(int64_t));
        } else {
            pipe.InitBuffer(outQBuf, CHUNK * sizeof(int64_t));
            pipe.InitBuffer(outJBuf, CHUNK * sizeof(int64_t));
        }

        if (dim == 3 && t.n > 0) {
            const uint32_t length = t.n < TILE ? ((t.n + 63) / 64) * 64 : TILE;
            auto off = offBuf.Get<int32_t>();
            CreateVecIndex<int32_t>(off, 0, length);
            PipeBarrier<PIPE_V>();
            Muls(off, off, 12, length);
            PipeBarrier<PIPE_V>();
            Adds(off[TILE], off, 4, length);
            Adds(off[2 * TILE], off, 8, length);
        }
        // Finite padding for rounded Gather/Cast lanes; never used as candidates.
        Duplicate(rawBuf.Get<float>(), 0.0f, rawTiles * 3 * TILE);
        if constexpr (sizeof(T) == 2) Duplicate(castBuf.Get<float>(), 0.0f, rawTiles * 3 * TILE);
        SetFlag<HardEvent::V_MTE2>(E0);
        WaitFlag<HardEvent::V_MTE2>(E0);
    }

    __aicore__ inline void Process() {
        if constexpr (NSplit) {
            ProcessNSplit();
        } else {
            if (core >= t.used_cores || t.m <= 0 || t.max_num_neighbors <= 0) return;
            // Stripe moderate query groups over cores when batch sizes vary.
            // This keeps large batches from concentrating on a few AIVs.
            if (t.rx > 2 && t.m > t.used_cores * 64 && t.n > (t.rx - 1) * 16) {
                for (int64_t begin = core * 32; begin < t.m; begin += t.used_cores * 32) {
                    const int64_t end = begin + 32 < t.m ? begin + 32 : t.m;
                    ProcessGeneral(begin, end);
                }
                return;
            }
            const int64_t base = t.m / t.used_cores;
            const int64_t rem = t.m % t.used_cores;
            const int64_t begin = core * base + (core < rem ? core : rem);
            const int64_t end = begin + base + (core < rem ? 1 : 0);
            ProcessGeneral(begin, end);
        }
    }

    // Coalesce short adjacent graphs. A scalar binary search only reads the
    // interior Y cuts it probes; the following sequential X/Y walks use DMA.
    __aicore__ inline void MicroGraphs() {
        const int begin = t.m * core / t.used_cores, end = t.m * (core + 1) / t.used_cores;
        ProcessGeneral<true>(begin, end);
    }

    // A single large-K batch reuses its query group across ordered X pages.
    // Compact whole bitmaps in V and emit the exact unaligned span per row.
    __attribute__((noinline, section(".text.radius_batch_budget"))) __aicore__ void WideRows(int beginQ, int stop, int xb, int xe) {
        const int k = t.max_num_neighbors;
        auto ids = rawBuf.Get<int32_t>();
        auto compact = castBuf.Get<int32_t>();
        auto q32 = compact[TILE];
        auto j64 = outJBuf.Get<int64_t>();
        auto q64 = outQBuf.Get<int64_t>();
        auto lanes = outQBuf.Get<int32_t>()[2 * TILE];
        CreateVecIndex(lanes, 0, TILE);
        PipeBarrier<PIPE_V>();
        for (int begin = beginQ; begin < stop; begin += BQ) {
            const int rows = stop - begin < BQ ? stop - begin : BQ;
            LoadQueries(begin, rows);
            for (int i = 0; i < rows; ++i) counts[i] = 0;
            for (int base = xb; base < xe; base += TILE) {
                int active = 0;
                for (int i = 0; i < rows; ++i)
                    if (counts[i] < k) indices[active++] = i;
                if (!active) break;
                const int len = xe - base < TILE ? xe - base : TILE;
                LoadX(base, len);
                Adds(ids, lanes, base, len);
                const int width = (len + 255) & ~255;
                for (int first = 0; first < active; first += WAVE) {
                    const int nr = active - first < WAVE ? active - first : WAVE;
                    Distance(first, nr, width, 0);
                    WaitFlag<HardEvent::V_S>(M0);
                    for (int i = 0; i < nr; ++i) {
                        const int row = indices[first + i], q = begin + row;
                        auto mask = maskBuf.Get<uint32_t>()[i * width / 32];
                        const int diag = q - base;
                        if (t.ignore_same_index && diag >= 0 && diag < len) {
                            mask.SetValue(diag / 32, mask.GetValue(diag / 32) & ~(1u << (diag % 32)));
                            SetFlag<HardEvent::S_V>(E0);
                            WaitFlag<HardEvent::S_V>(E0);
                        }
                        uint64_t count;
                        GatherMask(compact, ids, mask, true, len, {1, 1, 8, 0}, count);
                        const int free = k - counts[row];
                        const int take = count < free ? count : free;
                        if (!take) continue;
                        Duplicate(q32, q, take);
                        PipeBarrier<PIPE_V>();
                        Cast(j64, compact, RoundMode::CAST_NONE, take);
                        Cast(q64, q32, RoundMode::CAST_NONE, take);
                        SetFlag<HardEvent::V_MTE3>(E0);
                        WaitFlag<HardEvent::V_MTE3>(E0);
                        const int offset = q * k + counts[row];
                        Store(offset, q64, take);
                        Store(total + offset, j64, take);
                        SetFlag<HardEvent::MTE3_V>(E0);
                        WaitFlag<HardEvent::MTE3_V>(E0);
                        counts[row] += take;
                    }
                    SetMaskNorm();
                    SetVectorMask<float>(64);
                }
                SetFlag<HardEvent::V_MTE2>(E0);
                WaitFlag<HardEvent::V_MTE2>(E0);
            }
            const int pad = k < TILE ? k : TILE;
            Duplicate(outQBuf.Get<int32_t>(), -1, 2 * pad);
            SetFlag<HardEvent::V_MTE3>(E0);
            WaitFlag<HardEvent::V_MTE3>(E0);
            for (int i = 0; i < rows; ++i) {
                for (int pos = counts[i]; pos < k; pos += pad) {
                    const int offset = (begin + i) * k + pos;
                    const int nPad = k - pos < pad ? k - pos : pad;
                    Store(offset, q64, nPad);
                    Store(total + offset, q64, nPad);
                }
            }
            SetFlag<HardEvent::MTE3_V>(E0);
            WaitFlag<HardEvent::MTE3_V>(E0);
        }
    }

    struct WideBox {
        float lo[3], hi[3];
    };

    __aicore__ inline void ScoreWidePage(int length, int rows, int *global);
    __aicore__ inline void WideMask(LocalTensor<float> points, const WideBox &box, int width);
    __attribute__((noinline, section(".text.radius_batch_budget"))) __aicore__ void ScanWideBox(
            int xb, int xe, int rows, int *global, WideBox box);
    __aicore__ inline float AbsWide(float v);
    __attribute__((noinline, section(".text.radius_batch_budget"))) __aicore__ bool SpatialWide(
            int begin, int stop, int xb, int xe);
    __attribute__((noinline, section(".text.radius_batch_budget"))) __aicore__ void WideBatch(GM_ADDR px, GM_ADDR py);

private:
    __aicore__ inline int64_t RawPtr(bool isX, int64_t idx) {
        // The spatial path uses the complete buffers as point planes, while
        // micrographs fetch only a short window of pointer cuts at a time.
        constexpr uint32_t window = D == 0 ? 128 : PTR_WINDOW;
        int64_t &base = isX ? pxBase : pyBase;
        const int64_t size = isX ? t.rx : t.ry;
        auto dst = isX ? pxBuf.Get<int32_t>() : pyBuf.Get<int32_t>();
        if (idx < base || idx >= base + window || base < 0) {
            // Bulk, aligned windows. Sequential batch traversal needs at most one
            // transfer per 2048 boundaries, rather than one transfer per boundary.
            SetFlag<HardEvent::S_MTE2>(E1);
            WaitFlag<HardEvent::S_MTE2>(E1);
            base = (idx / window) * window;
            const uint32_t count = size - base < window ? size - base : window;
            if (isX) {
                DataCopyPad(dst, pxGM[base * 2], {1, count * 8u, 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            } else {
                DataCopyPad(dst, pyGM[base * 2], {1, count * 8u, 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_S>(E1);
            WaitFlag<HardEvent::MTE2_S>(E1);
        }
        return dst.template ReinterpretCast<int64_t>().GetValue(idx - base);
    }

    __aicore__ inline int64_t Ptr(bool isX, int64_t idx) {
        const int64_t size = isX ? t.rx : t.ry;
        const int64_t limit = isX ? t.n : t.m;
        // These are semantic endpoints, including anomalous raw ptr[0]/ptr[-1].
        if (idx <= 0) return 0;
        if (idx >= size - 1) return limit;
        const int64_t value = RawPtr(isX, idx);
        return value < 0 ? 0 : value > limit ? limit : value;
    }

    __aicore__ inline int64_t FindBatch(int64_t q) {
        if (t.ry == 2) return 0;
        int64_t lo = 0, hi = t.ry - 1;
        while (lo + 1 < hi) {
            const int64_t mid = (lo + hi) / 2;
            if (Ptr(false, mid) <= q) lo = mid;
            else hi = mid;
        }
        return lo;
    }

    __aicore__ inline void LoadQueries(int64_t q, uint32_t count) {
        const uint32_t dim = D ? D : static_cast<uint32_t>(t.d);
        // Consume query coordinates directly from UB in Distance; avoid copying
        // the entire group through scalar arrays at every tile/group boundary.
        SetFlag<HardEvent::S_MTE2>(E0);
        WaitFlag<HardEvent::S_MTE2>(E0);
        SetFlag<HardEvent::S_V>(E0);
        WaitFlag<HardEvent::S_V>(E0);
        const uint32_t elems = count * dim;
        auto raw = yRawBuf.Get<T>();
        DataCopyPad(raw, yGM[q * dim], {1, static_cast<uint32_t>(elems * sizeof(T)), 0, 0, 0},
                    DataCopyPadExtParams<T>{false, 0, 0, 0});
        if constexpr (sizeof(T) == 2) {
            queryData = yCastBuf.Get<float>();
            SetFlag<HardEvent::MTE2_V>(E0);
            WaitFlag<HardEvent::MTE2_V>(E0);
            Cast(queryData, raw, RoundMode::CAST_NONE, elems);
            SetFlag<HardEvent::V_S>(E0);
            WaitFlag<HardEvent::V_S>(E0);
        } else {
            queryData = raw.template ReinterpretCast<float>();
            SetFlag<HardEvent::MTE2_S>(E0);
            WaitFlag<HardEvent::MTE2_S>(E0);
        }
    }

    __aicore__ inline uint32_t LoadX(int64_t start, uint32_t length) {
        const uint32_t dim = D ? D : static_cast<uint32_t>(t.d);
        const uint32_t width = (length + 63u) / 64u * 64u;
        const uint32_t elems = length * dim;
        LocalTensor<float> src;
        if constexpr (sizeof(T) == 2) {
            auto raw = rawBuf.Get<half>();
            src = castBuf.Get<float>();
            DataCopyPad(raw, xGM[start * dim], {1, elems * 2u, 0, 0, 0},
                        DataCopyPadExtParams<half>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(E0);
            WaitFlag<HardEvent::MTE2_V>(E0);
            Cast(src, raw, RoundMode::CAST_NONE, width * dim);
            PipeBarrier<PIPE_V>();
        } else {
            src = rawBuf.Get<float>();
            DataCopyPad(src, xGM[start * dim], {1, elems * 4u, 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(E0);
            WaitFlag<HardEvent::MTE2_V>(E0);
        }
        return PrepareX(src, length);
    }

    __aicore__ inline uint32_t PrepareX(LocalTensor<float> src, uint32_t length) {
        const uint32_t dim = D ? D : static_cast<uint32_t>(t.d);
        const uint32_t width = (length + 63u) / 64u * 64u;
        auto soa = soaBuf.Get<float>();
        if (dim == 2) {
            uint64_t kept = 0;
            GatherMask(soa, src, 1, true, width * 2, {1, 1, 8, 0}, kept);
            GatherMask(soa[TILE], src, 2, true, width * 2, {1, 1, 8, 0}, kept);
        } else {
            auto off = offBuf.Get<uint32_t>();
            Gather(soa, src, off, 0u, width);
            Gather(soa[TILE], src, off[TILE], 0u, width);
            Gather(soa[2 * TILE], src, off[2 * TILE], 0u, width);
        }
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        SetVectorMask<float>(64);
        return width;
    }

    // Interleave four independent queries between dependency barriers. Squaring,
    // summation and comparison then run on contiguous planes in single commands.
    __aicore__ inline void Distance(uint32_t first, uint32_t count, uint32_t width, uint32_t slot) {
        const uint32_t dim = D ? D : static_cast<uint32_t>(t.d);
        auto diff = diffBuf.Get<float>();
        auto soa = soaBuf.Get<float>();
        const uint32_t plane = count * width;
        for (uint32_t p = 0; p < count; ++p) {
            const uint32_t qi = indices[first + p];
            Adds<float, false>(diff[p * width], soa, -queryData.GetValue(qi * dim), 64, width / 64, {1, 1, 8, 8});
            Adds<float, false>(diff[plane + p * width], soa[TILE], -queryData.GetValue(qi * dim + 1), 64, width / 64, {1, 1, 8, 8});
            if (dim == 3) Adds<float, false>(diff[2 * plane + p * width], soa[2 * TILE], -queryData.GetValue(qi * dim + 2),
                                           64, width / 64, {1, 1, 8, 8});
        }
        PipeBarrier<PIPE_V>();
        Mul<float, false>(diff, diff, diff, 64, dim * plane / 64, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        Add<float, false>(diff, diff, diff[plane], 64, plane / 64, {1, 1, 1, 8, 8, 8});
        if (dim == 3) {
            PipeBarrier<PIPE_V>();
            Add<float, false>(diff, diff, diff[2 * plane], 64, plane / 64, {1, 1, 1, 8, 8, 8});
        }
        PipeBarrier<PIPE_V>();
        CompareScalar<float, uint8_t, false>(maskBuf.Get<uint8_t>()[slot * MASK_BYTES], diff,
                                            t.r2, CMPMODE::LE, 64, plane / 64, {});
        SetFlag<HardEvent::V_S>(slot == 0 ? M0 : M1);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Store(int64_t offset, LocalTensor<int64_t> src, uint32_t count) {
        if (count) DataCopyPad(outGM[offset * 2], src.template ReinterpretCast<int32_t>(),
                               {1, count * 8u, 0, 0, 0});
    }

    __aicore__ inline void Flush(int64_t q, uint32_t row, uint32_t written, uint32_t count) {
        SetFlag<HardEvent::S_MTE3>(E0);
        WaitFlag<HardEvent::S_MTE3>(E0);
        Store(q * t.max_num_neighbors + written, outQBuf.Get<int64_t>()[row], count);
        Store(total + q * t.max_num_neighbors + written, outJBuf.Get<int64_t>()[row], count);
        SetFlag<HardEvent::MTE3_S>(E0);
        WaitFlag<HardEvent::MTE3_S>(E0);
    }

    template <bool FILTER, bool STREAM, bool PACKED>
    __aicore__ inline void Consume(int64_t q, int64_t xStart, uint32_t length, uint32_t words,
                                   uint32_t maskOffset, uint32_t qi, uint32_t rowSlots) {
        auto masks = maskBuf.Get<uint64_t>();
        auto outQ = outQBuf.Get<int64_t>();
        auto outJ = outJBuf.Get<int64_t>();
        uint32_t found = counts[qi];
        const uint32_t K = t.max_num_neighbors;
        uint32_t lo = 0, hi = length;
        if constexpr (FILTER) {
            lo = qXBegin[qi] > xStart ? qXBegin[qi] - xStart : 0;
            hi = qXEnd[qi] < xStart + length ? qXEnd[qi] - xStart : length;
        }
        const uint32_t firstWord = lo / 64;
        const uint32_t lastWord = FILTER ? (hi + 63) / 64 : words;
        for (uint32_t w = firstWord; w < lastWord && found < K; ++w) {
            uint64_t bits = masks.GetValue(maskOffset + w);
            if constexpr (FILTER) {
                if (w == firstWord) bits &= ~0ULL << (lo % 64);
                if (w + 1 == lastWord && hi % 64) bits &= (1ULL << (hi % 64)) - 1;
            }
            while (bits && found < K) {
                const uint32_t bit = static_cast<uint32_t>(GetSFFValue<1>(bits));
                bits &= bits - 1;
                const uint32_t point = w * 64 + bit;
                if constexpr (!FILTER) { if (point >= length) break; }
                const int64_t j = xStart + point;
                if (t.ignore_same_index && j == q) continue;
                const uint32_t pos = qi * rowSlots + (STREAM ? found % CHUNK : found);
                if constexpr (PACKED) {
                    // All CONTRACT indices fit int32. Only the low word needs a
                    // scalar store; query words and zero high words are vector fills.
                    outJBuf.Get<int32_t>().SetValue(pos * 2, j);
                } else {
                    outQ.SetValue(pos, q);
                    outJ.SetValue(pos, j);
                }
                ++found;
                if (STREAM && found % CHUNK == 0) Flush(q, qi * rowSlots, found - CHUNK, CHUNK);
            }
        }
        counts[qi] = found;
    }

    template <bool FILTER>
    __aicore__ inline void ConsumeRow(int64_t q, int64_t start, uint32_t length, uint32_t words,
                                      uint32_t mask, uint32_t qi, uint32_t slots, bool stream) {
        // Unswitch the output format outside the hit loop. Large-K flushing and
        // int64 expansion are never tested for every small-K candidate.
        if (stream) Consume<FILTER, true, false>(q, start, length, words, mask, qi, slots);
        else if (t.max_num_neighbors % 4 == 0)
            Consume<FILTER, false, true>(q, start, length, words, mask, qi, slots);
        else Consume<FILTER, false, false>(q, start, length, words, mask, qi, slots);
    }

    __aicore__ inline void PackOutput(int64_t q, uint32_t row, uint32_t count) {
        auto outQ = outQBuf.Get<int32_t>();
        auto outJ = outJBuf.Get<int32_t>();
        for (uint32_t pos = 0; pos < count; pos += 32) {
            const uint32_t size = count - pos < 32 ? count - pos : 32;
            const uint64_t prefix = size == 32 ? ~0ULL : (1ULL << (size * 2)) - 1;
            uint64_t even[2] = {prefix & 0x5555555555555555ULL, 0};
            uint64_t odd[2] = {prefix & 0xaaaaaaaaaaaaaaaaULL, 0};
            Duplicate(outQ[(row + pos) * 2], static_cast<int32_t>(q), even, 1, 1, 8);
            Duplicate(outQ[(row + pos) * 2], 0, odd, 1, 1, 8);
            Duplicate(outJ[(row + pos) * 2], 0, odd, 1, 1, 8);
        }
    }

    // Expand compact nonnegative int32 indices to int64 with vector gathers.
    // Empty indices remain all-one bits; arithmetic sign extension is exact.
    __aicore__ inline void PackPowerOfTwo(int64_t q, uint32_t K, uint32_t outCount) {
        auto j = castBuf.Get<int32_t>();
        auto queries = rawBuf.Get<int32_t>();
        auto offsets = diffBuf.Get<int32_t>();
        auto sign = offsets[2 * SLOTS];
        uint64_t kept = 0;
        GatherMask(j, outJBuf.Get<int32_t>(), 1, true, outCount * 2, {1, 1, 8, 0}, kept);
        CreateVecIndex<int32_t>(queries, 0, outCount);
        PipeBarrier<PIPE_V>();
        ShiftRight(queries, queries, static_cast<int32_t>(31 - __builtin_clz(K)), outCount);
        ShiftRight(sign, j, 31, outCount);
        PipeBarrier<PIPE_V>();
        Adds(queries, queries, static_cast<int32_t>(q), outCount);
        PipeBarrier<PIPE_V>();
        Or(queries.template ReinterpretCast<uint16_t>(), queries.template ReinterpretCast<uint16_t>(),
           sign.template ReinterpretCast<uint16_t>(), outCount * 2);
        CreateVecIndex<int32_t>(offsets, 0, outCount * 2);
        PipeBarrier<PIPE_V>();
        ShiftRight(offsets, offsets, 1, outCount * 2);
        PipeBarrier<PIPE_V>();
        ShiftLeft(offsets, offsets, 2, outCount * 2);
        PipeBarrier<PIPE_V>();
        auto bytes = offsets.template ReinterpretCast<uint32_t>();
        Gather(outQBuf.Get<int32_t>(), queries, bytes, 0u, outCount * 2);
        Gather(outJBuf.Get<int32_t>(), j, bytes, 0u, outCount * 2);
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        SetVectorMask<int32_t>(0, 0xaaaaaaaaaaaaaaaaULL);
        const uint32_t repeats = (outCount * 2 + 63) / 64;
        ShiftRight<int32_t, false>(outQBuf.Get<int32_t>(), outQBuf.Get<int32_t>(), 31,
                                  64, repeats, {1, 1, 8, 8});
        ShiftRight<int32_t, false>(outJBuf.Get<int32_t>(), outJBuf.Get<int32_t>(), 31,
                                  64, repeats, {1, 1, 8, 8});
    }

    template<bool Micro = false>
    __aicore__ inline void ProcessGeneral(int64_t begin, int64_t end) {
        const uint32_t K = t.max_num_neighbors;
        const bool stream = !Micro && K > 128;
        const uint32_t rowSlots = stream ? CHUNK : K;
        const uint32_t maxQ = stream ? SLOTS / CHUNK : (SLOTS / K < BQ ? SLOTS / K : BQ);
        const bool coalesce = Micro || (t.rx > 2 && t.ry > 2 && t.n <= (t.rx - 1) * 16);
        int64_t batch;
        if constexpr (Micro) {
            auto *py = reinterpret_cast<const __gm__ int64_t *>(pyGM.GetPhyAddr());
            int64_t lo = 0, hi = t.ry - 1;
            while (lo + 1 < hi) {
                const int64_t mid = lo + (hi - lo) / 2;
                if (py[mid] <= begin) lo = mid;
                else hi = mid;
            }
            batch = lo;
        } else {
            batch = FindBatch(begin);
        }
        int64_t batchEnd = Ptr(false, batch + 1);
        for (int64_t q = begin; q < end;) {
            while (q >= batchEnd && batch + 1 < t.ry - 1) {
                ++batch;
                batchEnd = Ptr(false, batch + 1);
            }
            int64_t qEnd = q + maxQ;
            if (qEnd > end) qEnd = end;
            if (!coalesce && qEnd > batchEnd) qEnd = batchEnd;
            const uint32_t count = qEnd - q;
            const uint32_t outCount = count * rowSlots;
            int64_t xBegin = t.n, xEnd = 0;
            int64_t previousBatch = -1, lo = 0, hi = 0;
            if (!coalesce) {
                xBegin = batch < t.rx - 1 ? Ptr(true, batch) : 0;
                xEnd = batch < t.rx - 1 ? Ptr(true, batch + 1) : 0;
            } else for (uint32_t i = 0; i < count; ++i) {
                while (q + i >= batchEnd && batch + 1 < t.ry - 1) {
                    ++batch;
                    batchEnd = Ptr(false, batch + 1);
                }
                if (batch != previousBatch) {
                    lo = batch < t.rx - 1 ? Ptr(true, batch) : 0;
                    hi = batch < t.rx - 1 ? Ptr(true, batch + 1) : 0;
                    previousBatch = batch;
                }
                qXBegin[i] = lo;
                qXEnd[i] = hi;
                if (lo < hi) {
                    if (lo < xBegin) xBegin = lo;
                    if (hi > xEnd) xEnd = hi;
                }
            }
            Duplicate(outQBuf.Get<int32_t>(), -1, outCount * 2);
            Duplicate(outJBuf.Get<int32_t>(), -1, outCount * 2);
            SetFlag<HardEvent::V_S>(E0);
            WaitFlag<HardEvent::V_S>(E0);
            for (uint32_t i = 0; i < count; ++i) counts[i] = 0;
            // Empty batches never load queries or reference coordinates.
            if (t.r > 0 && xBegin < xEnd) {
                LoadQueries(q, count);
                uint32_t tile = (xEnd - xBegin <= 4096 || K <= 8) ? 512 : TILE;
                for (int64_t start = xBegin; start < xEnd;) {
                    uint32_t active = 0;
                    for (uint32_t i = 0; i < count; ++i) {
                        if (counts[i] < K && (!coalesce || (qXBegin[i] < qXEnd[i] &&
                            qXBegin[i] < start + tile && qXEnd[i] > start))) indices[active++] = i;
                    }
                    if (!active) {
                        if (!coalesce) break;
                        bool unfinished = false;
                        for (uint32_t i = 0; i < count; ++i) {
                            if (counts[i] < K && qXBegin[i] < qXEnd[i] && qXEnd[i] > start) unfinished = true;
                        }
                        if (!unfinished) break;
                        int64_t next = xEnd;
                        for (uint32_t i = 0; i < count; ++i) {
                            if (counts[i] < K && qXBegin[i] < qXEnd[i] && qXBegin[i] > start && qXBegin[i] < next)
                                next = qXBegin[i];
                        }
                        start = next;
                        continue;
                    }
                    const uint32_t length = xEnd - start < tile ? xEnd - start : tile;
                    const uint32_t width = LoadX(start, length);
                    const uint32_t words = width / 64;
                    // Four queries at width=1024; shorter tiles can use the
                    // same 4096-lane scratch for more independent queries.
                    const uint32_t waveQ = WAVE * TILE / width < BQ ? WAVE * TILE / width : BQ;
                    const uint32_t waves = (active + waveQ - 1) / waveQ;
                    for (uint32_t wave = 0; wave <= waves; ++wave) {
                        if (wave < waves) {
                            const uint32_t slot = wave & 1;
                            if (wave >= 2) WaitFlag<HardEvent::S_V>(slot == 0 ? M0 : M1);
                            const uint32_t left = active - wave * waveQ;
                            Distance(wave * waveQ, left < waveQ ? left : waveQ, width, slot);
                        }
                        if (wave > 0) {
                            const uint32_t first = (wave - 1) * waveQ;
                            const uint32_t slot = (wave - 1) & 1;
                            WaitFlag<HardEvent::V_S>(slot == 0 ? M0 : M1);
                            for (uint32_t p = 0; p < waveQ && first + p < active; ++p) {
                                const uint32_t qi = indices[first + p];
                                if (coalesce) ConsumeRow<true>(q + qi, start, length, words,
                                    slot * MASK_BYTES / 8 + p * words, qi, rowSlots, stream);
                                else ConsumeRow<false>(q + qi, start, length, words,
                                    slot * MASK_BYTES / 8 + p * words, qi, rowSlots, stream);
                            }
                            if (wave + 1 < waves) SetFlag<HardEvent::S_V>(slot == 0 ? M0 : M1);
                        }
                    }
                    SetFlag<HardEvent::S_V>(E0);
                    WaitFlag<HardEvent::S_V>(E0);
                    SetFlag<HardEvent::V_MTE2>(E0);
                    WaitFlag<HardEvent::V_MTE2>(E0);
                    start += length;
                    if (tile == 512 && xEnd - xBegin > 4096 && K <= 8) {
                        uint32_t filled = 0;
                        for (uint32_t i = 0; i < count; ++i) if (counts[i] == K) ++filled;
                        // Sparse small-K queries need wide tiles. Keep 512 only
                        // when the observed first tile already fills most rows.
                        if (filled * 2 < count) tile = TILE;
                    }
                }
            }
            if (stream) {
                for (uint32_t i = 0; i < count; ++i) {
                    const uint32_t partial = counts[i] % CHUNK;
                    if (partial) Flush(q + i, i * CHUNK, counts[i] - partial, partial);
                }
                // All live chunks are now flushed. Reuse one chunk for padding.
                SetFlag<HardEvent::S_V>(E0);
                WaitFlag<HardEvent::S_V>(E0);
                Duplicate(outQBuf.Get<int32_t>(), -1, CHUNK * 2);
                Duplicate(outJBuf.Get<int32_t>(), -1, CHUNK * 2);
                SetFlag<HardEvent::V_MTE3>(E0);
                WaitFlag<HardEvent::V_MTE3>(E0);
                for (uint32_t i = 0; i < count; ++i) {
                    for (uint32_t pos = counts[i]; pos < K; pos += CHUNK) {
                        const uint32_t size = K - pos < CHUNK ? K - pos : CHUNK;
                        Store((q + i) * K + pos, outQBuf.Get<int64_t>(), size);
                        Store(total + (q + i) * K + pos, outJBuf.Get<int64_t>(), size);
                    }
                }
            } else {
                if (K % 4 == 0) {
                    SetFlag<HardEvent::S_V>(E0);
                    WaitFlag<HardEvent::S_V>(E0);
                    if ((K & (K - 1)) == 0) PackPowerOfTwo(q, K, outCount);
                    else for (uint32_t i = 0; i < count; ++i) PackOutput(q + i, i * K, counts[i]);
                    SetFlag<HardEvent::V_MTE3>(E0);
                    WaitFlag<HardEvent::V_MTE3>(E0);
                } else {
                    SetFlag<HardEvent::S_MTE3>(E0);
                    WaitFlag<HardEvent::S_MTE3>(E0);
                }
                Store(q * K, outQBuf.Get<int64_t>(), outCount);
                Store(total + q * K, outJBuf.Get<int64_t>(), outCount);
            }
            SetFlag<HardEvent::MTE3_V>(E0);
            WaitFlag<HardEvent::MTE3_V>(E0);
            SetFlag<HardEvent::MTE3_S>(E0);
            WaitFlag<HardEvent::MTE3_S>(E0);
            q = qEnd;
        }
    }

    // Amortize MTE2 setup over four 1024-point distance tiles. The cache is
    // private UB; even N=1e6 keeps both fp16/fp32 variants within 176KiB.
    __aicore__ inline LocalTensor<float> LoadNSplitCache(int64_t start, uint32_t length) {
        const uint32_t elems = length * D;
        LocalTensor<float> src;
        if constexpr (sizeof(T) == 2) {
            auto raw = rawBuf.Get<half>();
            src = castBuf.Get<float>();
            DataCopyPad(raw, xGM[start * D], {1, elems * 2u, 0, 0, 0},
                        DataCopyPadExtParams<half>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(E0);
            WaitFlag<HardEvent::MTE2_V>(E0);
            Cast(src, raw, RoundMode::CAST_NONE, (length + 63) / 64 * 64 * D);
            PipeBarrier<PIPE_V>();
        } else {
            src = rawBuf.Get<float>();
            DataCopyPad(src, xGM[start * D], {1, elems * 4u, 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(E0);
            WaitFlag<HardEvent::MTE2_V>(E0);
        }
        return src;
    }

    __aicore__ inline void ProcessNSplit() {
        const uint32_t K = t.max_num_neighbors;
        const int64_t start = t.n * core / t.used_cores;
        const int64_t end = t.n * (core + 1) / t.used_cores;
        for (int64_t query = 0; query < t.m; ++query) {
            LoadQueries(query, 1);
            auto localIds = outJBuf.Get<int64_t>();
            uint32_t found = 0;
            indices[0] = 0;
            int64_t cacheBase = start, cacheEnd = start;
            LocalTensor<float> cache;
            for (int64_t x = start; x < end && found < K; x += TILE) {
                if (x >= cacheEnd) {
                    cacheBase = x;
                    const uint32_t cacheLength = end - x < 4 * TILE ? end - x : 4 * TILE;
                    cacheEnd = x + cacheLength;
                    cache = LoadNSplitCache(x, cacheLength);
                }
                const uint32_t length = end - x < TILE ? end - x : TILE;
                const uint32_t width = PrepareX(cache[(x - cacheBase) * D], length);
                Distance(0, 1, width, 0);
                WaitFlag<HardEvent::V_S>(M0);
                auto masks = maskBuf.Get<uint64_t>();
                for (uint32_t w = 0; w < width / 64 && found < K; ++w) {
                    uint64_t bits = masks.GetValue(w);
                    while (bits && found < K) {
                        const uint32_t point = w * 64 + static_cast<uint32_t>(GetSFFValue<1>(bits));
                        bits &= bits - 1;
                        if (point >= length) break;
                        const int64_t j = x + point;
                        if (t.ignore_same_index && j == query) continue;
                        localIds.SetValue(found++, j);
                    }
                }
                SetFlag<HardEvent::S_V>(E0);
                WaitFlag<HardEvent::S_V>(E0);
                SetFlag<HardEvent::V_MTE2>(E0);
                WaitFlag<HardEvent::V_MTE2>(E0);
            }
            // All shards retain their ordered hits in UB while exchanging counts.
            // The final stores replace these counts after every shard has read them.
            auto countWord = outQBuf.Get<int32_t>();
            countWord.SetValue(0, found);
            SetFlag<HardEvent::S_MTE3>(E0);
            WaitFlag<HardEvent::S_MTE3>(E0);
            DataCopyPad(outGM[query * K * 2 + core], countWord, {1, 4, 0, 0, 0});
            SetFlag<HardEvent::MTE3_MTE2>(E0);
            WaitFlag<HardEvent::MTE3_MTE2>(E0);
            SyncAll<true>();
            auto lengths = diffBuf.Get<int32_t>();
            DataCopyPad(lengths, outGM[query * K * 2],
                        {1, t.used_cores * 4u, 0, 0, 0}, DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(E0);
            WaitFlag<HardEvent::MTE2_S>(E0);
            uint32_t prefix = 0;
            for (uint32_t c = 0; c < core && prefix < K; ++c)
                prefix += lengths.GetValue(c);
            SyncAll<true>();
            if (prefix < K) {
                const uint32_t room = K - prefix;
                const uint32_t take = found < room ? found : room;
                const uint32_t count = core + 1 == t.used_cores ? room : take;
                auto outQ = outQBuf.Get<int64_t>();
                for (uint32_t i = 0; i < take; ++i)
                    outQ.SetValue(i, query);
                for (uint32_t i = take; i < count; ++i) {
                    localIds.SetValue(i, -1);
                    outQ.SetValue(i, -1);
                }
                if (count) Flush(query, 0, prefix, count);
            }
        }
    }

    RadiusTilingData t;
    uint32_t core = 0;
    int64_t total = 0, pxBase = -1, pyBase = -1;
    LocalTensor<float> queryData;
    uint32_t counts[BQ], indices[BQ];
    int64_t qXBegin[BQ], qXEnd[BQ];
    TPipe pipe;
    TBuf<TPosition::VECCALC> rawBuf, castBuf, soaBuf, offBuf, yRawBuf, yCastBuf;
    TBuf<TPosition::VECCALC> diffBuf, maskBuf, pxBuf, pyBuf, outQBuf, outJBuf;
    GlobalTensor<T> xGM, yGM;
    GlobalTensor<int32_t> pxGM, pyGM, outGM;
};

template <typename T, bool NSplit, uint32_t D>
__aicore__ inline void RunStreaming(GM_ADDR x, GM_ADDR y, GM_ADDR px, GM_ADDR py, GM_ADDR out,
                                    const RadiusTilingData &data) {
    KernelRadius<T, NSplit, D> op;
    op.Init(x, y, px, py, out, data);
    op.Process();
}

// The output is two contiguous rows. Preload tiling while filling UB with -1
// on PIPE_V so the single aligned MTE3 burst starts immediately once slots arrives.
__aicore__ inline void FillEmpty(GM_ADDR out, GM_ADDR tiling) {
    GlobalTensor<uint64_t> params;
    params.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(tiling));
    DataCachePreload(params, int64_t(0));

    constexpr uint32_t CHUNK_REPS = 80;
    constexpr uint32_t CHUNK_SLOTS = CHUNK_REPS * 32; // 2560 int64s = 20,480 B
    LocalTensor<int32_t> fill(TPosition::VECCALC, 0, 2 * CHUNK_SLOTS);
    SetMaskNorm();
    SetVectorMask<int32_t>(64);
    Duplicate<int32_t, false>(fill, -1, 64, CHUNK_REPS, 1, 8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);

    const auto &t = *reinterpret_cast<const __gm__ RadiusEmptyTilingData *>(tiling);
    const uint32_t slots = t.slots;
    if (slots == 0) {
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        return;
    }
    const uint32_t perCore = t.per_core;
    const uint32_t core = GetBlockIdx();
    const uint32_t begin = core * perCore;
    if (begin >= slots) {
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        return;
    }
    uint32_t end = begin + perCore;
    if (end > slots) end = slots;
    GlobalTensor<int32_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(out));
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const uint32_t total = end - begin;
    if (total <= CHUNK_SLOTS && (total & 3u) == 0) {
        DataCopy(dst[2 * begin], fill, 2 * total);
        return;
    }
    for (uint32_t pos = begin; pos < end; pos += CHUNK_SLOTS) {
        const uint32_t len = end - pos < CHUNK_SLOTS ? end - pos : CHUNK_SLOTS;
        if ((len & 3u) == 0) {
            DataCopy(dst[2 * pos], fill, 2 * len);
        } else {
            DataCopyPad(dst[2 * pos], fill, DataCopyExtParams{1, len * 8u, 0, 0, 0});
        }
    }
}

#include "radius_wide_rows.h"
