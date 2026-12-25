#pragma once

#include "smcsr_common.h"

namespace smcsr {

class NarrowRepeatedValueQueries : protected NarrowVectorWorkspace {
protected:
    static constexpr uint32_t sampleRows = 32;

    __aicore__ inline bool SampleRepeatedValues() {
        constexpr uint32_t cols = 8, elements = sampleRows * cols;
        auto values = valuesBuf.Get<float>();
        auto mask = mask0Buf.Get<uint8_t>();
        Compare(mask, values, values[elements], CMPMODE::EQ, elements);
        Sync<HardEvent::V_S>();
        uint64_t hits = 0;
        for (uint32_t word = 0; word < elements / ROW; ++word)
            hits |= mask.ReinterpretCast<uint64_t>().GetValue(word);
        Sync<HardEvent::S_V>();
        hits |= hits >> 32;
        hits |= hits >> 16;
        hits |= hits >> 8;
        return (hits & 0xffU) == 0xffU;
    }

    __aicore__ inline bool ExtendBitmapWitness(GlobalTensor<int32_t> planes, uint32_t begin, uint32_t end,
                                               uint32_t absent, LocalTensor<float> ids) {
        const uint32_t first = (begin & ~31U) + 96;
        if (end <= first) return false;
        const uint32_t available = ((end + 31) & ~31U) - first;
        // At most one KiB of packed masks per exceptional query, bounded by its actual end.
        const uint32_t bytes = available < 1024 ? available : 1024;
        auto cache = indicesBuf.Get<uint32_t>()[CAP + 1024];
        Sync<HardEvent::S_MTE2>();
        DataCopy(cache.ReinterpretCast<int32_t>(), planes[first / 4], bytes / 4);
        Sync<HardEvent::MTE2_S>();
        while (absent) {
            const uint32_t c = static_cast<uint32_t>(GetSFFValue<1>(uint64_t(absent)));
            uint32_t id = end;
            for (uint32_t offset = 0; offset < bytes; offset += 32) {
                const uint32_t word = cache.GetValue(offset / 4 + c);
                if (word) {
                    id = first + offset + static_cast<uint32_t>(GetSFFValue<1>(uint64_t(word)));
                    break;
                }
            }
            if (id >= end) return false;
            ids.SetValue(c, static_cast<float>(static_cast<int32_t>(id)));
            absent &= absent - 1;
        }
        return true;
    }

    __aicore__ inline bool TryColumnBitmap(GM_ADDR argOut, uint32_t edges, uint32_t first, uint32_t last) {
        constexpr uint32_t cols = 8, tile = 256, batch = 32;
        const uint32_t core = GetBlockIdx(), cores = GetBlockNum();
        const uint32_t bytes = (edges + 31) / 32 * 32;
        const uint32_t maxRows = (t.rows + 8 * cores - 1) / (8 * cores) * 8;
        if (bytes + 64ULL + 32ULL * cores > t.rows * cols * 8 || maxRows > CAP / cols || cores > CAP / cols) return false;
        GlobalTensor<uint8_t> bitmap;
        GlobalTensor<int32_t> planes;
        GlobalTensor<float> votes;
        bitmap.SetGlobalBuffer((__gm__ uint8_t*)argOut, bytes + 64);
        planes.SetGlobalBuffer((__gm__ int32_t*)argOut, (bytes + 64) / 4);
        votes.SetGlobalBuffer((__gm__ float*)argOut + (bytes + 64) / 4, cores * cols);
        auto data = valuesBuf.Get<float>(), minima = indicesBuf.Get<float>();
        constexpr uint32_t plane = batch * cols;
        auto domain = packedRowsBuf.Get<float>()[9 * plane];
        auto masks = mask0Buf.Get<uint8_t>();
        // The repeated-value sampler has just read 32 rows from each end.
        Min(minima, data, data[32 * cols], 32 * cols);
        PipeBarrier<PIPE_V>();
        for (uint32_t span = 16 * cols; span >= cols; span /= 2) {
            Min(minima, minima, minima[span], span);
            PipeBarrier<PIPE_V>();
        }
        DataCopy(domain, minima, cols);
        PipeBarrier<PIPE_V>();
        for (uint32_t span = cols; span < ROW; span *= 2) {
            DataCopy(domain[span], domain, span);
            PipeBarrier<PIPE_V>();
        }
        CompareScalar(masks, domain, 0.0f, CMPMODE::EQ, ROW);
        Sync<HardEvent::V_S>();
        if (masks.GetValue(0)) return false; // Mixed zero signs require an original-source gather.
        union { uint32_t bits; float value; } inf;
        inf.bits = 0x7f800000U;
        auto permutation = packedRowsBuf.Get<int32_t>();
        CreateVecIndex(permutation, 0, 32);
        PipeBarrier<PIPE_V>();
        ShiftLeft(permutation, permutation, 5, 32);
        PipeBarrier<PIPE_V>();
        for (uint32_t c = 1; c < cols; c *= 2) {
            Adds(permutation[c * 32], permutation, static_cast<int32_t>(c * 4), c * 32);
            PipeBarrier<PIPE_V>();
        }
        auto repeated = minima[CAP];
        for (uint32_t c = 0; c < cols; ++c) Duplicate(repeated[c * 32], domain.GetValue(c), 32);
        PipeBarrier<PIPE_V>();
        for (uint32_t span = 32 * cols; span < tile * cols; span *= 2) {
            Adds(permutation[span], permutation, static_cast<int32_t>(span * 4), span);
            DataCopy(repeated[span], repeated, span);
            PipeBarrier<PIPE_V>();
        }
        auto transposed = data[CAP];
        const uint32_t totalTouchInts = (bytes + 64U) / 4U + cores * cols;
        if (totalTouchInts * sizeof(int32_t) <= 2ULL * 1024ULL * 1024ULL) {
            const uint32_t tStart = ((totalTouchInts * core) / cores) & ~7U;
            const uint32_t tEnd = (core + 1U == cores)
                ? totalTouchInts
                : (((totalTouchInts * (core + 1U)) / cores) & ~7U);
            if (tStart < tEnd) {
                auto touchBuf = data.ReinterpretCast<int32_t>();
                Sync<HardEvent::V_MTE2>();
                for (uint32_t p = tStart; p < tEnd; p += CAP) {
                    const uint32_t len = (tEnd - p < CAP) ? (tEnd - p) : CAP;
                    DataCopy(touchBuf, planes[p], len);
                }
                Sync<HardEvent::MTE2_V>();
            }
        }
        if (core == 0) {
            Duplicate(masks.ReinterpretCast<uint16_t>(), uint16_t{0}, 32);
            Sync<HardEvent::V_MTE3>();
            DataCopy(bitmap[bytes], masks, 64);
            Sync<HardEvent::MTE3_V>();
        }
        Duplicate(minima, inf.value, tile * cols);
        // A core owns a contiguous, 32-row-aligned piece of the bitmap.
        // Move two transpose tiles per DMA and keep the next input in flight.
        constexpr uint32_t slab = 2 * tile;
        const uint32_t slabs = (edges + slab - 1) / slab;
        const uint32_t firstSlab = slabs * core / cores;
        const uint32_t endSlab = slabs * (core + 1) / cores;
        auto next = stagedValueBuf.Get<float>();
        auto current = data;
        auto masksForSlab = tileValueBuf.Get<uint8_t>();
        if (firstSlab != endSlab) {
            const uint32_t pos = firstSlab * slab;
            const uint32_t len = edges - pos < slab ? edges - pos : slab;
            Sync<HardEvent::V_MTE2>();
            DataCopy(current, x[pos * cols], len * cols);
        }
        for (uint32_t block = firstSlab; block < endSlab; ++block) {
            const uint32_t pos = block * slab;
            const uint32_t len = edges - pos < slab ? edges - pos : slab;
            Sync<HardEvent::MTE2_V>();
            if (block + 1 < endSlab) {
                const uint32_t left = edges - (pos + slab);
                Sync<HardEvent::V_MTE2>();
                DataCopy(next, x[(pos + slab) * cols], (left < slab ? left : slab) * cols);
            }
            const uint32_t bank = (block - firstSlab) & 1;
            auto bits = masksForSlab[bank * slab];
            const auto event = static_cast<event_t>(bank + 1);
            if (block >= firstSlab + 2) WaitFlag<HardEvent::MTE3_V>(event);
            for (uint32_t part = 0; part < len; part += tile) {
                const uint32_t n = len - part < tile ? len - part : tile;
                const uint32_t lanes = (n + 31) / 32 * 32 * cols;
                Min(minima, minima, current[part * cols], n * cols);
                Gather(transposed, current[part * cols], permutation.ReinterpretCast<uint32_t>(), 0, lanes);
                PipeBarrier<PIPE_V>();
                Compare(bits[part], transposed, repeated, CMPMODE::EQ, lanes);
                PipeBarrier<PIPE_V>();
            }
            Sync<HardEvent::V_MTE3>();
            DataCopy(bitmap[pos], bits, (len + 31) / 32 * 32);
            SetFlag<HardEvent::MTE3_V>(event);
            auto previous = current; current = next; next = previous;
        }
        const uint32_t used = endSlab - firstSlab;
        if (used) WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        if (used > 1) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        for (uint32_t span = tile * cols / 2; span >= cols; span /= 2) {
            Min(minima, minima, minima[span], span);
            PipeBarrier<PIPE_V>();
        }
        Compare(masks, minima, domain, CMPMODE::GE, ROW);
        Sync<HardEvent::V_S>();
        bool success = masks.GetValue(0) == 0xffU;
        PipeBarrier<PIPE_ALL>();
        SyncAll();

        const uint32_t start = first * 8, stop = last * 8 < t.rows ? last * 8 : static_cast<uint32_t>(t.rows);
        const uint32_t rows = stop - start, padded = (rows + 7) / 8 * 8;
        auto pointers = tilePtrBuf.Get<int64_t>();
        auto words = packedRowsBuf.Get<int32_t>();
        auto scratch = indicesBuf.Get<int32_t>();
        auto low = scratch[CAP].ReinterpretCast<float>();
        auto high = low[plane];
        auto rowMask = minimaBuf.Get<int32_t>();
        auto baseRow = rowMask[batch].ReinterpretCast<float>();
        auto endRow = baseRow[batch];
        auto suffixMasks = rowMask[3 * batch];
        auto begins = rowMask[6 * batch], ends = rowMask[7 * batch];
        auto alignedRows = rowMask[8 * batch], maskOffsets = rowMask[9 * batch];
        for (uint32_t i = 0; i < 32; ++i)
            suffixMasks.SetValue(i, static_cast<int32_t>(0xffffffffU << i));
        auto exact = argBuf.Get<uint32_t>();
        auto inverse = packedRowsBuf.Get<uint32_t>()[3 * plane];
        auto stops = words[5 * plane];
        auto origin = packedRowsBuf.Get<uint32_t>()[7 * plane];
        auto starts = tileValueBuf.Get<int32_t>();
        uint32_t active = 0;
        uint32_t begin = static_cast<uint32_t>(pointers.GetValue(0));
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t end = static_cast<uint32_t>(pointers.GetValue(row + 1));
            uint32_t offset = 0;
            if (begin < end) {
                starts.SetValue(active, static_cast<int32_t>(begin));
                stops.SetValue(active, static_cast<int32_t>(end));
                origin.SetValue(active, row);
                offset = (++active) * 32;
            }
            inverse.SetValue(row, offset);
            begin = end;
        }
        for (uint32_t row = rows; row < padded; ++row) inverse.SetValue(row, 0U);
        Sync<HardEvent::S_V>();
        auto vals = stagedValueBuf.Get<float>(), ids = stagedArgBuf.Get<float>();
        auto exponents = data.ReinterpretCast<int32_t>();
        auto inRange = masks[64];
        auto near = masks[128];
        uint32_t exceptions = 0;
        const float sentinel = static_cast<float>(static_cast<int32_t>(edges));
        for (uint32_t block = 0; success && block < active; block += batch) {
            const uint32_t n = active - block < batch ? active - block : batch;
            const uint32_t aligned = (n + 7) / 8 * 8;
            DataCopy(begins, starts[block], aligned);
            DataCopy(ends, stops[block], aligned);
            PipeBarrier<PIPE_V>();
            ShiftRight(alignedRows, begins, 5, n);
            Cast(endRow, ends, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            ShiftLeft(alignedRows, alignedRows, 5, n);
            PipeBarrier<PIPE_V>();
            Sub(maskOffsets, begins, alignedRows, n);
            Cast(baseRow, alignedRows, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            ShiftLeft(maskOffsets, maskOffsets, 2, n);
            PipeBarrier<PIPE_V>();
            Gather(rowMask, suffixMasks, maskOffsets.ReinterpretCast<uint32_t>(), 0, n);
            Sync<HardEvent::V_MTE2>();
            Sync<HardEvent::V_S>();
            for (uint32_t lane = 0; lane < n; ++lane) {
                const uint32_t at = static_cast<uint32_t>(starts.GetValue(block + lane)) & ~31U;
                DataCopy(words[lane * cols], planes[at / 4], DataCopyParams{3, 1, 0, batch - 1});
            }
            Sync<HardEvent::S_V>();
            Brcb(low, rowMask.ReinterpretCast<float>(), uint8_t{batch / 8}, BrcbRepeatParams{1, 8});
            PipeBarrier<PIPE_V>();
            Sync<HardEvent::MTE2_V>();
            And(words.ReinterpretCast<uint16_t>(), words.ReinterpretCast<uint16_t>(), low.ReinterpretCast<uint16_t>(), plane * 2);
            PipeBarrier<PIPE_V>();
            Muls(scratch, words, int32_t{-1}, 3 * plane);
            PipeBarrier<PIPE_V>();
            And(scratch.ReinterpretCast<uint16_t>(), words.ReinterpretCast<uint16_t>(), scratch.ReinterpretCast<uint16_t>(), 6 * plane);
            PipeBarrier<PIPE_V>();
            Cast(data, scratch, RoundMode::CAST_NONE, 3 * plane);
            PipeBarrier<PIPE_V>();
            Abs(data, data, 3 * plane);
            PipeBarrier<PIPE_V>();
            CompareScalar(masks, data, 0.0f, CMPMODE::NE, 3 * plane);
            PipeBarrier<PIPE_V>();
            // A power of two contains its bit index in the binary32 exponent. An absent bit maps to offset 96.
            union { uint32_t bits; float value; } absent;
            absent.bits = uint32_t{223} << 23;
            Select(data, masks, data, absent.value, SELMODE::VSEL_TENSOR_SCALAR_MODE, 3 * plane);
            PipeBarrier<PIPE_V>();
            ShiftRight(exponents, exponents, 23, 3 * plane);
            Brcb(low, baseRow, uint8_t{batch / 8}, BrcbRepeatParams{1, 8});
            Brcb(high, endRow, uint8_t{batch / 8}, BrcbRepeatParams{1, 8});
            PipeBarrier<PIPE_V>();
            Adds(exponents, exponents, int32_t{-127}, plane);
            Adds(exponents[plane], exponents[plane], int32_t{-95}, plane);
            Adds(exponents[2 * plane], exponents[2 * plane], int32_t{-63}, plane);
            PipeBarrier<PIPE_V>();
            Min(exponents, exponents, exponents[plane], plane);
            PipeBarrier<PIPE_V>();
            Min(exponents, exponents, exponents[2 * plane], plane);
            PipeBarrier<PIPE_V>();
            auto absolute = scratch.ReinterpretCast<float>();
            Cast(absolute, exponents, RoundMode::CAST_NONE, plane);
            PipeBarrier<PIPE_V>();
            CompareScalar(near, absolute, 96.0f, CMPMODE::LT, plane);
            Add(absolute, absolute, low, plane);
            PipeBarrier<PIPE_V>();
            Compare(inRange, absolute, high, CMPMODE::LT, plane);
            PipeBarrier<PIPE_V>();
            And(inRange.ReinterpretCast<uint16_t>(), inRange.ReinterpretCast<uint16_t>(), near.ReinterpretCast<uint16_t>(), 16);
            PipeBarrier<PIPE_V>();
            Select(low, inRange, absolute, sentinel, SELMODE::VSEL_TENSOR_SCALAR_MODE, plane);
            PipeBarrier<PIPE_V>();
            DataCopy(ids[block * cols], low, n * cols);
            Sync<HardEvent::V_S>();
            for (uint32_t i = 0; i < n; i += 8) {
                uint64_t missing = ~inRange.ReinterpretCast<uint64_t>().GetValue(i / 8);
                if (n - i < 8) missing &= (uint64_t{1} << ((n - i) * 8)) - 1;
                while (missing) {
                    const uint32_t lane = static_cast<uint32_t>(GetSFFValue<1>(missing)) / 8;
                    const uint32_t idx = block + i + lane;
                    const uint32_t lo = static_cast<uint32_t>(starts.GetValue(idx));
                    const uint32_t hi = static_cast<uint32_t>(stops.GetValue(idx));
                    if (hi - lo <= 96) exact.SetValue(exceptions++, origin.GetValue(idx));
                    else if (!ExtendBitmapWitness(planes, lo, hi, static_cast<uint32_t>(missing >> (lane * 8)) & 255U,
                                                  ids[idx * cols])) success = false;
                    missing &= ~(uint64_t{255} << (lane * 8));
                }
            }
            PipeBarrier<PIPE_V>();
        }
        Duplicate(data, success ? 0.0f : 1.0f, cols);
        Sync<HardEvent::V_MTE3>();
        DataCopy(votes[core * cols], data, cols);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        DataCopy(data, votes, cores * cols);
        Sync<HardEvent::MTE2_S>();
        for (uint32_t c = 0; c < cores; ++c) if (data.GetValue(c * cols) != 0.0f) success = false;
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        if (!success) return false;
        if (!rows) return true;
        // Each query returns one complete 32-byte row. A zero offset names the empty row.
        Duplicate(data, sentinel, cols);
        if (active) DataCopy(data[cols], ids, active * cols);
        PipeBarrier<PIPE_V>();
        Gatherb(ids.ReinterpretCast<uint16_t>(), data.ReinterpretCast<uint16_t>(), inverse,
                static_cast<uint8_t>(padded / 8), GatherRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        Copy(data, domain, uint64_t{ROW}, static_cast<uint8_t>(padded / 8), CopyRepeatParams{1, 1, 8, 0});
        CompareScalar(masks, ids, sentinel, CMPMODE::LT, rows * cols);
        PipeBarrier<PIPE_V>();
        Select(vals, masks, data, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, rows * cols);
        Sync<HardEvent::V_S>();
        for (uint32_t i = 0; i < exceptions; ++i) {
            const uint32_t r = exact.GetValue(i);
            const uint32_t begin = static_cast<uint32_t>(pointers.GetValue(r));
            const uint32_t end = static_cast<uint32_t>(pointers.GetValue(r + 1));
            for (uint32_t col = 0; col < cols; ++col) {
                float best = x.GetValue(begin * cols + col);
                uint32_t id = begin;
                for (uint32_t row = begin + 1; row < end; ++row) {
                    const float next = x.GetValue(row * cols + col);
                    if (next < best) { best = next; id = row; }
                }
                vals.ReinterpretCast<uint32_t>().SetValue(r * cols + col, sourceBits.GetValue(id * cols + col));
                ids.SetValue(r * cols + col, static_cast<float>(static_cast<int32_t>(id)));
            }
        }
        Sync<HardEvent::S_V>();
        Sync<HardEvent::S_MTE3>();
        StoreCoreResults(start * cols, rows * cols);
        return true;
    }

    __aicore__ inline bool TryDomainPass(uint32_t cols, uint32_t edges, uint32_t first, uint32_t last) {
        constexpr uint32_t prefix = 64, tileElements = 2048;
        const uint32_t core = GetBlockIdx(), cores = GetBlockNum();
        const uint32_t rows = static_cast<uint32_t>(t.rows);
        const uint32_t group = ROW / cols;
        auto values = valuesBuf.Get<float>();
        auto indices = indicesBuf.Get<float>();
        auto domain = packedRowsBuf.Get<float>();
        auto local = domain[ROW];
        auto mask = mask0Buf.Get<uint8_t>();
        auto pointers = tilePtrBuf.Get<int64_t>();
        auto outputValues = stagedValueBuf.Get<float>();
        auto outputIndices = stagedArgBuf.Get<float>();
        union { uint32_t bits; float value; } infinity;
        infinity.bits = 0x7f800000U;
        const uint32_t coreBegin = edges * core / cores;
        const uint32_t coreEnd = edges * (core + 1) / cores;
        const uint32_t tileRows = tileElements / cols;
        Duplicate(indices, infinity.value, tileElements);
        for (uint32_t row = coreBegin; row < coreEnd; row += tileRows) {
            const uint32_t count = (coreEnd - row < tileRows ? coreEnd - row : tileRows) * cols;
            Sync<HardEvent::V_MTE2>();
            DataCopy(values, x[row * cols], count);
            Sync<HardEvent::MTE2_V>();
            Min(indices, indices, values, count);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t span = tileElements >> 1; span >= cols; span >>= 1) {
            Min(indices, indices, indices[span], span);
            PipeBarrier<PIPE_V>();
        }
        // Prove queries against this core's minimum while other cores work.
        // A single 64-byte vote later certifies both the bound and its witnesses.
        DataCopy(domain, indices, cols);
        PipeBarrier<PIPE_V>();
        for (uint32_t span = cols; span < ROW; span <<= 1) {
            DataCopy(domain[span], domain, span);
            PipeBarrier<PIPE_V>();
        }
        const uint64_t colMask = (uint64_t{1} << cols) - 1;
        bool success = true;
        // CreateVecIndex seeds its first block through the scalar pipe.
        Sync<HardEvent::V_S>();
        auto seq = indicesBuf.Get<int32_t>();
        auto allRows = valuesBuf.Get<float>()[CAP];
        CreateVecIndex(seq, 0, CAP);
        PipeBarrier<PIPE_V>();
        ShiftRight(seq, seq, 6, CAP);
        PipeBarrier<PIPE_V>();
        Cast(allRows, seq, RoundMode::CAST_NONE, CAP);
        PipeBarrier<PIPE_V>();
        const uint32_t startRow = first * group;
        const uint32_t stopRow = last * group < rows ? last * group : rows;
        const uint32_t valid = stopRow - startRow;
        if (valid) {
            Duplicate(outputValues, 0.0f, valid * cols);
            Duplicate(outputIndices, static_cast<float>(static_cast<int32_t>(edges)), valid * cols);
            PipeBarrier<PIPE_V>();
            uint32_t begin = static_cast<uint32_t>(pointers.GetValue(0));
            for (uint32_t offset = 0; success && offset < valid;) {
                QueryRange ranges[8];
                uint32_t active = 0;
                uint32_t required = 0;
                for (; active < group && offset < valid; ++offset) {
                    const uint32_t end = static_cast<uint32_t>(pointers.GetValue(offset + 1));
                    if (begin < end) {
                        if (end - begin > prefix) required |= 1U << active;
                        ranges[active++] = {begin, end, offset * cols};
                    }
                    begin = end;
                }
                if (active == 0) continue;
                DataCopy(indices, allRows, CAP);
                Sync<HardEvent::V_MTE2>();
                for (uint32_t lane = 0; lane < active; ++lane) {
                    const uint32_t length = ranges[lane].end - ranges[lane].begin;
                    const uint32_t read = length < prefix ? length : prefix;
                    const uint32_t at = lane * cols;
                    if (read < prefix) {
                        Duplicate(values[read * ROW + at], infinity.value, static_cast<uint64_t>(cols),
                                  static_cast<uint8_t>(prefix - read), 1, 8);
                    }
                    Duplicate(values[prefix * ROW + at], 0.0f, cols);
                    DataCopyPad(values[at], x[ranges[lane].begin * cols],
                                DataCopyExtParams{static_cast<uint16_t>(read), cols * 4, 0, (ROW - cols) / 8, 0},
                                DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                    Duplicate(local[at], static_cast<float>(static_cast<int32_t>(ranges[lane].begin)), cols);
                }
                Sync<HardEvent::MTE2_V>();
                PipeBarrier<PIPE_V>();
                auto positions = domain[2 * ROW].template ReinterpretCast<int32_t>();
                auto column = domain[3 * ROW].template ReinterpretCast<int32_t>();
                auto winners = domain[4 * ROW];
                const BinaryRepeatParams broadcast{1, 1, 1, 1, 8, 0};
                Compare(mask, values, domain, CMPMODE::EQ, static_cast<uint64_t>(ROW),
                        static_cast<uint8_t>(prefix), broadcast);
                PipeBarrier<PIPE_V>();
                Select(indices, mask, indices, static_cast<float>(static_cast<int32_t>(prefix)),
                       SELMODE::VSEL_TENSOR_SCALAR_MODE, prefix * ROW);
                PipeBarrier<PIPE_V>();
                for (uint32_t span = prefix * ROW / 2; span >= ROW; span >>= 1) {
                    Min(indices, indices, indices[span], span);
                    PipeBarrier<PIPE_V>();
                }
                CompareScalar(mask, indices, static_cast<float>(static_cast<int32_t>(prefix)), CMPMODE::LT, ROW);
                Cast(positions, indices, RoundMode::CAST_TRUNC, ROW);
                Sync<HardEvent::V_S>();
                const uint64_t found = mask.ReinterpretCast<uint64_t>().GetValue(0);
                Sync<HardEvent::S_V>();
                for (uint32_t lane = 0; lane < active; ++lane) {
                    const uint32_t at = lane * cols;
                    if ((required & (1U << lane)) && ((found >> at) & colMask) != colMask) {
                        success = false;
                        break;
                    }
                }
                if (!success) break;
                if (required != (1U << active) - 1) {
                    DataCopy(indices, allRows, CAP);
                    PipeBarrier<PIPE_V>();
                    ReduceCandidates<true>(values, indices, prefix);
                    Cast(positions, indices, RoundMode::CAST_TRUNC, ROW);
                    PipeBarrier<PIPE_V>();
                    Mins(positions, positions, static_cast<int32_t>(prefix), ROW);
                }
                CreateVecIndex(column, 0, ROW);
                ShiftLeft(column, column, 2, ROW);
                PipeBarrier<PIPE_V>();
                ShiftLeft(positions, positions, 8, ROW);
                PipeBarrier<PIPE_V>();
                Add(positions, positions, column, ROW);
                PipeBarrier<PIPE_V>();
                Gather(winners, values, positions.template ReinterpretCast<uint32_t>(), 0, ROW);
                Add(indices, indices, local, ROW);
                PipeBarrier<PIPE_V>();
                for (uint32_t lane = 0; lane < active; ++lane) {
                    const uint32_t at = lane * cols;
                    DataCopy(outputValues[ranges[lane].output], winners[at], cols);
                    DataCopy(outputIndices[ranges[lane].output], indices[at], cols);
                }
                PipeBarrier<PIPE_V>();
            }
        }
        constexpr uint32_t words = 16;
        // Each vote occupies one arg_out row. Failure remains distinct from any FP32 minimum.
        DataCopy(values, domain, cols);
        Duplicate(values[cols], success ? 0.0f : 1.0f, cols);
        Sync<HardEvent::V_MTE3>();
        DataCopy(packedSummary[core * words], values, words);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        DataCopy(values, packedSummary, cores * words);
        auto reference = domain[ROW];
        DataCopy(reference, domain, cols);
        Duplicate(reference[cols], 0.0f, cols);
        PipeBarrier<PIPE_V>();
        for (uint32_t span = words; span < ROW; span *= 2) {
            DataCopy(reference[span], reference, span);
            PipeBarrier<PIPE_V>();
        }
        Sync<HardEvent::MTE2_V>();
        const uint32_t comparisons = cores * words;
        Compare(mask, values, reference, CMPMODE::EQ, static_cast<uint64_t>(ROW),
                static_cast<uint8_t>((comparisons + ROW - 1) / ROW), BinaryRepeatParams{1, 1, 1, 1, 8, 0});
        Sync<HardEvent::V_S>();
        for (uint32_t i = 0; i < comparisons / 16; ++i) {
            if (mask.ReinterpretCast<uint16_t>().GetValue(i) != uint16_t{0xffff}) success = false;
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        if (!success) return false;
        StoreCoreResults(startRow * cols, valid * cols, true);
        return true;
    }
};

template <typename Workspace>
__aicore__ inline bool TryCoveredPrefixes(Workspace& workspace, uint32_t first, uint32_t last, uint32_t edges) {
    constexpr uint32_t ROW = 64, CAP = 64 * ROW;
    const SegmentMinCsrTilingData& t = workspace.t;
    TBuf<QuePosition::VECCALC>& valuesBuf = workspace.valuesBuf,
        &indicesBuf = workspace.indicesBuf,
        &tileValueBuf = workspace.tileValueBuf,
        &mask0Buf = workspace.mask0Buf,
        &minimaBuf = workspace.minimaBuf,
        &localMacroValueBuf = workspace.localMacroValueBuf,
        &localMacroIndexBuf = workspace.localMacroIndexBuf,
        &stagedValueBuf = workspace.stagedValueBuf,
        &stagedArgBuf = workspace.stagedArgBuf,
        &tilePtrBuf = workspace.tilePtrBuf;
    GlobalTensor<float>& x = workspace.x;
    GlobalTensor<float>& y = workspace.y;
    GlobalTensor<int64_t>& arg = workspace.arg;
    constexpr uint32_t cols=16, tile=256, batch=16, plane=batch*cols;
    const uint32_t cores=GetBlockNum(), core=GetBlockIdx(), bytes=(edges+31)/32*32;
    const uint32_t macros=edges/256;
    uint32_t entries=0;
    for (uint32_t w=1;w<=macros;w*=2) entries+=macros-w+1;
    if (edges < tile) return false;
    Sync<HardEvent::MTE2_V>();
    if (cores>64 || t.rows<2*cores || bytes+64>entries*cols*4 ||
        2ULL*(bytes+64)>t.rows*cols*8) return false;
    auto data=valuesBuf.Get<float>(), trans=data[CAP];
    auto work=indicesBuf.Get<int32_t>();
    auto perm=work.ReinterpretCast<uint32_t>();
    auto repeated=work[CAP].ReinterpretCast<float>();
    auto domain=tileValueBuf.Get<float>();
    auto masks=mask0Buf.Get<uint8_t>(), scratch=minimaBuf.Get<uint8_t>();
    auto valid=scratch[512].ReinterpretCast<uint16_t>(), folded=scratch[1024].ReinterpretCast<uint16_t>();

    Compare(masks,data,data[32*cols],CMPMODE::EQ,32*cols);
    Sync<HardEvent::V_S>();
    uint64_t hits=0;
    for (uint32_t j=0;j<32*cols/64;++j) hits|=masks.ReinterpretCast<uint64_t>().GetValue(j);
    hits |= hits >> 32;
    hits |= hits >> 16;
    const uint32_t hitCols = static_cast<uint32_t>(hits & 0xffffU);
    // Require >= 12 of 16 columns to exhibit repeated values in the 64-row sample before paying SyncAll.
    uint32_t pop = hitCols - ((hitCols >> 1) & 0x5555U);
    pop = (pop & 0x3333U) + ((pop >> 2) & 0x3333U);
    pop = (((pop + (pop >> 4)) & 0x0f0fU) * 0x0101U) >> 8;
    if (pop < 12U) {Sync<HardEvent::S_V>();return false;}
    Sync<HardEvent::S_V>();
    Min(trans,data,data[32*cols],32*cols);
    PipeBarrier<PIPE_V>();
    for (uint32_t span=16*cols;span>=cols;span>>=1) {
        Min(trans,trans,trans[span],span);
        PipeBarrier<PIPE_V>();
    }
    Copy(domain,trans,uint64_t{cols},uint8_t{4},CopyRepeatParams{1,1,2,0});
    CreateVecIndex(work,0,32);
    PipeBarrier<PIPE_V>();
    ShiftLeft(work,work,6,32);
    PipeBarrier<PIPE_V>();
    for (uint32_t c=1;c<cols;c*=2) {
        Adds(work[c*32],work,static_cast<int32_t>(c*4),c*32);
        PipeBarrier<PIPE_V>();
    }
    Sync<HardEvent::V_S>();
    for (uint32_t c=0;c<cols;++c) Duplicate(repeated[c*32],domain.GetValue(c),32);
    PipeBarrier<PIPE_V>();
    for (uint32_t n=32*cols;n<tile*cols;n*=2) {
        Adds(work[n],work,static_cast<int32_t>(n*4),n);
        DataCopy(repeated[n],repeated,n);
        PipeBarrier<PIPE_V>();
    }
    GlobalTensor<uint8_t> lowPlane,highPlane;
    auto gm=reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ int64_t*>(arg.GetPhyAddr()));
    lowPlane.SetGlobalBuffer(gm);
    highPlane.SetGlobalBuffer(gm+bytes+64);
    const uint32_t totalTouchBytes = 2U * (bytes + 64U);
    if (totalTouchBytes <= 2U * 1024U * 1024U) {
        const uint32_t tStart = ((totalTouchBytes * core) / cores) & ~31U;
        const uint32_t tEnd = (core + 1U == cores)
            ? totalTouchBytes
            : (((totalTouchBytes * (core + 1U)) / cores) & ~31U);
        if (tStart < tEnd) {
            auto touchU8 = data.template ReinterpretCast<uint8_t>();
            Sync<HardEvent::V_MTE2>();
            for (uint32_t p = tStart; p < tEnd; p += CAP * 4U) {
                const uint32_t len = (tEnd - p < CAP * 4U) ? (tEnd - p) : (CAP * 4U);
                DataCopy(touchU8, lowPlane[p], len);
            }
            Sync<HardEvent::MTE2_V>();
        }
    }
    if (!core) {
        Duplicate(masks.ReinterpretCast<uint16_t>(),uint16_t{0},32);
        Sync<HardEvent::V_MTE3>();
        DataCopy(lowPlane[bytes],masks,64);
        DataCopy(highPlane[bytes],masks,64);
        Sync<HardEvent::MTE3_V>();
    }
    Duplicate(valid,uint16_t{65535},tile*cols/16);
    bool covered=true;
    union {uint32_t bits;float value;} inf;
    inf.bits=0x7f800000U;
    for (uint32_t start=core*tile;start<edges;start+=cores*tile) {
        const uint32_t n=edges-start<tile?edges-start:tile;
        const uint32_t blocks=(n+31)/32,count=blocks*32*cols;
        Sync<HardEvent::V_MTE2>();
        DataCopy(data,x[start*cols],n*cols);
        if (n*cols<count) Duplicate(data[n*cols],inf.value,count-n*cols);
        Sync<HardEvent::MTE2_V>();
        PipeBarrier<PIPE_V>();
        Gather(trans,data,perm,0,count);
        PipeBarrier<PIPE_V>();
        Compare(masks,trans,repeated,CMPMODE::EQ,count);
        Compare(scratch,trans,repeated,CMPMODE::GE,count);
        PipeBarrier<PIPE_V>();
        And(valid,valid,scratch.ReinterpretCast<uint16_t>(),count/16);
        Sync<HardEvent::V_MTE3>();
        const DataCopyParams store{static_cast<uint16_t>(blocks), 1, 1, 0};
        DataCopy(lowPlane[start],masks,store);
        DataCopy(highPlane[start],masks[32],store);
        if (n==tile) {
            auto bits=masks.ReinterpretCast<uint16_t>();
            Or(folded,bits,bits[128],128);
            PipeBarrier<PIPE_V>();
            Or(folded,folded,folded[64],64);
            PipeBarrier<PIPE_V>();
            Or(folded,folded,folded[32],32);
            PipeBarrier<PIPE_V>();
            Cast(data,folded.ReinterpretCast<int32_t>(),RoundMode::CAST_NONE,cols);
            PipeBarrier<PIPE_V>();
            CompareScalar(scratch,data,0.0f,CMPMODE::NE,ROW);
            Sync<HardEvent::V_S>();
            if (scratch.ReinterpretCast<uint16_t>().GetValue(0)!=65535U) covered=false;
        }
        Sync<HardEvent::MTE3_V>();
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t span=128;span>=16;span>>=1) {
        And(valid,valid,valid[span],span);
        PipeBarrier<PIPE_V>();
    }
    Sync<HardEvent::V_S>();
    for (uint32_t j=0;j<4;++j)
        if (valid.ReinterpretCast<uint64_t>().GetValue(j)!=~uint64_t{0}) covered=false;
    Duplicate(data,covered?0.0f:1.0f,8);
    Sync<HardEvent::V_MTE3>();
    DataCopy(y[core*8],data,8);
    PipeBarrier<PIPE_ALL>();
    SyncAll();
    auto loCache=localMacroValueBuf.Get<uint16_t>(), hiCache=localMacroIndexBuf.Get<uint16_t>();
    DataCopy(data,y,cores*8);
    DataCopy(loCache.ReinterpretCast<uint8_t>(),lowPlane,bytes+64);
    DataCopy(hiCache.ReinterpretCast<uint8_t>(),highPlane,bytes+64);
    Sync<HardEvent::MTE2_S>();
    for (uint32_t j=0;j<cores;++j) if (data.GetValue(j*8)!=0.0f) covered=false;
    // All later bitmap queries use private UB. Release the shared outputs
    // once every reader has its copy, ahead of the variable-length queries.
    PipeBarrier<PIPE_ALL>();
    SyncAll();
    if (!covered) return false;
    auto offsets=minimaBuf.Get<uint32_t>(), suffix=offsets[32], startBytes=suffix[32], endBytes=startBytes[32];
    auto firstWord=valuesBuf.Get<int32_t>();
    auto asFloat=valuesBuf.Get<float>()[CAP];
    auto neg=indicesBuf.Get<int32_t>();
    auto low=neg[CAP].ReinterpretCast<float>(), high=low[plane];
    const uint32_t start=first*4,stop=last*4<t.rows?last*4:static_cast<uint32_t>(t.rows),rows=stop-start;
    auto values=stagedValueBuf.Get<float>(), ids=stagedArgBuf.Get<float>();
    auto ptrs=tilePtrBuf.Get<int64_t>();
    if (rows) {
        Duplicate(values,0.0f,rows*cols);
        Duplicate(ids,static_cast<float>(static_cast<int32_t>(edges)),rows*cols);
    }
    Duplicate(offsets,0U,128);
    Sync<HardEvent::V_S>();
    GlobalTensor<uint32_t> raw;
    raw.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(const_cast<__gm__ float*>(x.GetPhyAddr())));
    uint32_t begin=static_cast<uint32_t>(ptrs.GetValue(0)),row=0;
    while (row<rows) {
        QueryRange q[batch];
        uint32_t used=0;
        for (;row<rows && used<batch;++row) {
            const uint32_t end=static_cast<uint32_t>(ptrs.GetValue(row+1));
            if (begin<end) {
                const uint32_t aligned=begin & ~31U, bits=0xffffffffU<<(begin&31);
                offsets.SetValue(used,aligned);
                for (uint32_t j=2*used;j<2*used+2;++j) {
                    suffix.SetValue(j,bits);
                    startBytes.ReinterpretCast<float>().SetValue(j,static_cast<float>(static_cast<int32_t>(aligned)));
                    endBytes.ReinterpretCast<float>().SetValue(j,static_cast<float>(static_cast<int32_t>(end)));
                }
                q[used++]={begin,end,row*cols};
            }
            begin=end;
        }
        if (!used) break;
        Sync<HardEvent::S_V>();
        const auto reps=static_cast<uint8_t>((used+7)/8);
        for (uint32_t b=0;b<3;++b) {
            Gatherb(firstWord[b*plane].ReinterpretCast<uint16_t>(),loCache[b*16],offsets,reps,GatherRepeatParams{2,16});
            Gatherb(firstWord[b*plane+8].ReinterpretCast<uint16_t>(),hiCache[b*16],offsets,reps,GatherRepeatParams{2,16});
        }
        Brcb(low,suffix.ReinterpretCast<float>(),uint8_t{4},BrcbRepeatParams{1,8});
        PipeBarrier<PIPE_V>();
        And(firstWord.ReinterpretCast<uint16_t>(),firstWord.ReinterpretCast<uint16_t>(),low.ReinterpretCast<uint16_t>(),plane*2);
        PipeBarrier<PIPE_V>();
        Muls(neg,firstWord,int32_t{-1},3*plane);
        PipeBarrier<PIPE_V>();
        And(neg.ReinterpretCast<uint16_t>(),neg.ReinterpretCast<uint16_t>(),firstWord.ReinterpretCast<uint16_t>(),6*plane);
        PipeBarrier<PIPE_V>();
        Cast(asFloat,neg,RoundMode::CAST_NONE,3*plane);
        Brcb(low,startBytes.ReinterpretCast<float>(),uint8_t{4},BrcbRepeatParams{1,8});
        Brcb(high,endBytes.ReinterpretCast<float>(),uint8_t{4},BrcbRepeatParams{1,8});
        PipeBarrier<PIPE_V>();
        Abs(asFloat,asFloat,3*plane);
        PipeBarrier<PIPE_V>();
        CompareScalar(masks,asFloat,0.0f,CMPMODE::NE,3*plane);
        PipeBarrier<PIPE_V>();
        union {uint32_t bits; float value;} absent;
        absent.bits=223U<<23;
        Select(asFloat,masks,asFloat,absent.value,SELMODE::VSEL_TENSOR_SCALAR_MODE,3*plane);
        PipeBarrier<PIPE_V>();
        auto exp=asFloat.ReinterpretCast<int32_t>();
        ShiftRight(exp,exp,23,3*plane);
        PipeBarrier<PIPE_V>();
        Adds(exp,exp,int32_t{-127},plane);
        Adds(exp[plane],exp[plane],int32_t{-95},plane);
        Adds(exp[2*plane],exp[2*plane],int32_t{-63},plane);
        PipeBarrier<PIPE_V>();
        Min(exp,exp,exp[plane],plane);
        PipeBarrier<PIPE_V>();
        Min(exp,exp,exp[2*plane],plane);
        PipeBarrier<PIPE_V>();
        auto result=neg.ReinterpretCast<float>();
        Cast(result,exp,RoundMode::CAST_NONE,plane);
        PipeBarrier<PIPE_V>();
        CompareScalar(masks,result,96.0f,CMPMODE::LT,plane);
        Add(result,result,low,plane);
        PipeBarrier<PIPE_V>();
        Compare(masks[32],result,high,CMPMODE::LT,plane);
        PipeBarrier<PIPE_V>();
        And(masks.ReinterpretCast<uint16_t>(),masks.ReinterpretCast<uint16_t>(),masks[32].ReinterpretCast<uint16_t>(),16);
        for (uint32_t lane=0;lane<used;++lane) {
            DataCopy(values[q[lane].output],domain,cols);
            DataCopy(ids[q[lane].output],result[lane*cols],cols);
        }
        Sync<HardEvent::V_S>();
        for (uint32_t lane=0;lane<used;++lane) {
            const auto query=q[lane];
            uint32_t missing=static_cast<uint16_t>(~masks.ReinterpretCast<uint16_t>().GetValue(lane));
            while (missing) {
                const uint32_t c=static_cast<uint32_t>(GetSFFValue<1>(uint64_t(missing)));
                auto cache=c<8?loCache.ReinterpretCast<uint32_t>():hiCache.ReinterpretCast<uint32_t>();
                uint32_t id=query.end, bound=(query.begin&~31U)+96;
                for (;bound<query.end;bound+=32) {
                    const uint32_t word=cache.GetValue(bound/4+(c&7));
                    if (word) {
                        const uint32_t hit=bound+static_cast<uint32_t>(GetSFFValue<1>(uint64_t(word)));
                        if (hit<query.end) id=hit;
                        break;
                    }
                }
                if (id==query.end) {
                    id=query.begin;
                    uint32_t winner=raw.GetValue(id*cols+c),best=OrderedWord(winner);
                    for (uint32_t r=id+1;r<query.end;++r) {
                        const uint32_t v=raw.GetValue(r*cols+c), order=OrderedWord(v);
                        if (order<best) {best=order;winner=v;id=r;}
                    }
                    values.ReinterpretCast<uint32_t>().SetValue(query.output+c,winner);
                }
                ids.SetValue(query.output+c,static_cast<float>(static_cast<int32_t>(id)));
                missing &= missing-1;
            }
        }
        Sync<HardEvent::S_V>();
    }
    if (rows) {
        for (uint32_t pos=0;pos<rows*cols;pos+=CAP) {
            const uint32_t n=rows*cols-pos<CAP ? rows*cols-pos : CAP;
            RepairZeroChunk<cols>(values[pos],ids[pos],n,raw,
                                     mask0Buf.Get<uint8_t>(), minimaBuf.Get<uint8_t>(), static_cast<uint32_t>(t.edges));
        }
        workspace.StoreCoreResults(start*cols,rows*cols);
    }
    return true;
}

}  // namespace smcsr
