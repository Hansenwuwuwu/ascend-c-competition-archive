#pragma once

// Ordered large-K query and reference blocks for key 17.

// One private page holds the compact coordinate planes, followed by global X IDs.

template <typename T, bool NSplit, uint32_t D, uint32_t PtrWindow>
__aicore__ inline void KernelRadius<T, NSplit, D, PtrWindow>::ScoreWidePage(int length, int rows, int *global) {
    // Compaction and the masked alignment fill can leave a short or counted
    // predicate. Distance issues explicit 64-lane operations for the first wave.
    SetMaskNorm();
    SetVectorMask<float>(64);
    auto candidates = pxBuf.Get<float>();
    auto ids = candidates[Dimensions() * TILE].template ReinterpretCast<int32_t>();
    auto compact = castBuf.Get<int32_t>();
    auto q32 = compact[TILE];
    auto j64 = outJBuf.Get<int64_t>(), q64 = outQBuf.Get<int64_t>();
    // Bind the four-query distance wave to the compact page. Preserve the
    // original tile for any survivors still pending when this page fills.
    auto previous = soaBuf;
    soaBuf = pxBuf;
    const int width = (length + 255) & ~255;
    int active = 0;
    for (int i = 0; i < rows; ++i)
        if (counts[i] < t.max_num_neighbors) indices[active++] = i;
    for (int first = 0; first < active; first += WAVE) {
        const int nr = active - first < WAVE ? active - first : WAVE;
        Distance(first, nr, width, 0);
        WaitFlag<HardEvent::V_S>(M0);
        for (int i = 0; i < nr; ++i) {
            const int row = indices[first + i], q = global[row];
            auto words = maskBuf.Get<uint16_t>()[i * width / 16];
            if (t.ignore_same_index) {
                auto eq = maskBuf.Get<uint8_t>()[MASK_BYTES];
                CompareScalar(eq, ids, q, CMPMODE::EQ, width);
                PipeBarrier<PIPE_V>();
                auto different = eq.template ReinterpretCast<uint16_t>();
                Not(different, different, width / 16);
                PipeBarrier<PIPE_V>();
                And(words, words, different, width / 16);
                PipeBarrier<PIPE_V>();
            }
            uint64_t count;
            GatherMask(compact, ids, words.template ReinterpretCast<uint32_t>(), true, length, {1, 1, 8, 0}, count);
            const int free = t.max_num_neighbors - counts[row];
            const int take = count < free ? static_cast<int>(count) : free;
            if (!take) continue;
            Duplicate(q32, q, take);
            PipeBarrier<PIPE_V>();
            Cast(j64, compact, RoundMode::CAST_NONE, take);
            Cast(q64, q32, RoundMode::CAST_NONE, take);
            SetFlag<HardEvent::V_MTE3>(E0);
            WaitFlag<HardEvent::V_MTE3>(E0);
            const int off = q * t.max_num_neighbors + counts[row];
            Store(off, q64, take);
            Store(total + off, j64, take);
            SetFlag<HardEvent::MTE3_V>(E0);
            WaitFlag<HardEvent::MTE3_V>(E0);
            counts[row] += take;
        }
        SetMaskNorm();
        SetVectorMask<float>(64);
    }
    soaBuf = previous;
}

template <typename T, bool NSplit, uint32_t D, uint32_t PtrWindow>
__aicore__ inline void KernelRadius<T, NSplit, D, PtrWindow>::WideMask(LocalTensor<float> points,
                                                                       const WideBox &box, int width) {
    // Pointer windows occupy the first 256 bytes of pyBuf. The mask and
    // selected offsets have disjoint, page-aligned ranges above them.
    auto mask = pyBuf.Get<uint8_t>()[2048];
    auto bits = mask.template ReinterpretCast<uint16_t>();
    for (int d = 0; d < Dimensions(); ++d) {
        CompareScalar(mask[(2 * d) * 128], points[d * TILE], box.lo[d], CMPMODE::GE, width);
        CompareScalar(mask[(2 * d + 1) * 128], points[d * TILE], box.hi[d], CMPMODE::LE, width);
    }
    PipeBarrier<PIPE_V>();
    for (int d = 0; d < Dimensions(); ++d)
        And(bits[d * 128], bits[d * 128], bits[d * 128 + 64], width / 16);
    PipeBarrier<PIPE_V>();
    And(bits, bits, bits[128], width / 16);
    if (Dimensions() == 3) {
        PipeBarrier<PIPE_V>();
        And(bits, bits, bits[256], width / 16);
    }
    PipeBarrier<PIPE_V>();
}

template <typename T, bool NSplit, uint32_t D, uint32_t PtrWindow>
__attribute__((noinline, section(".text.radius_batch_budget"))) __aicore__ void
KernelRadius<T, NSplit, D, PtrWindow>::ScanWideBox(int xb, int xe, int rows, int *global, WideBox box) {
    for (int d = 0; d < Dimensions(); ++d) {
        const float error = (AbsWide(box.lo[d]) + AbsWide(box.hi[d]) + t.r) * 0.000002f;
        box.lo[d] = (box.lo[d] - t.r) - error;
        box.hi[d] = (box.hi[d] + t.r) + error;
    }
    auto packed = pxBuf.Get<float>();
    auto seq = outQBuf.Get<int32_t>()[2 * TILE];
    CreateVecIndex(seq, 0, TILE);
    int retained = 0;
    for (int i = 0; i < rows; ++i)
        counts[i] = 0;
    auto mask = pyBuf.Get<uint32_t>()[512];
    auto selected = pyBuf.Get<int32_t>()[1024];
    auto points = soaBuf.Get<float>();
    // A final empty iteration drains the packed page through the same scorer.
    for (int base = xb;; base += TILE) {
        int take = 0, length = 0;
        if (base < xe) {
            length = xe - base < TILE ? xe - base : TILE;
            const int width = LoadX(base, length);
            WideMask(points, box, width);
            uint64_t survivors;
            GatherMask(selected, seq, mask, true, length, {1, 1, 8, 0}, survivors);
            take = static_cast<int>(survivors);
        }
        if (base >= xe || retained + take > TILE) {
            if (retained) ScoreWidePage(retained, rows, global);
            if (base >= xe) break;
            retained = 0;
            int live = 0;
            for (int i = 0; i < rows; ++i)
                live += counts[i] < t.max_num_neighbors;
            if (!live) break;
        }
        if (take) {
            auto *dst = reinterpret_cast<__ubuf__ uint32_t *>(packed.GetPhyAddr());
            auto *src = reinterpret_cast<__ubuf__ uint32_t *>(points.GetPhyAddr());
            auto *bits = reinterpret_cast<__ubuf__ uint32_t *>(mask.GetPhyAddr());
            SetMaskCount();
            set_vector_mask(0, length);
            for (int d = 0; d < Dimensions(); ++d)
                vreducev2(dst + d * TILE + retained, src + d * TILE, bits, 1, 1, 0, 8, 0);
            SetMaskNorm();
            Adds(packed[Dimensions() * TILE + retained].template ReinterpretCast<int32_t>(), selected, base, take);
            retained += take;
            const int aligned = (retained + 7) & ~7;
            PipeBarrier<PIPE_V>();
            if (aligned > retained) {
                uint64_t tail[2] = {0xffu & (~0u << (retained & 7)), 0};
                Duplicate(packed[retained & ~7], __builtin_nanf(""), tail, 1, 1, 8);
            }
            retained = aligned;
        }
        SetFlag<HardEvent::V_MTE2>(E0);
        WaitFlag<HardEvent::V_MTE2>(E0);
    }
    const int k = t.max_num_neighbors, pad = k < TILE ? k : TILE;
    Duplicate(outQBuf.Get<int32_t>(), -1, 2 * pad);
    SetFlag<HardEvent::V_MTE3>(E0);
    WaitFlag<HardEvent::V_MTE3>(E0);
    for (int i = 0; i < rows; ++i)
        for (int pos = counts[i]; pos < k; pos += pad) {
            const int off = global[i] * k + pos, size = k - pos < pad ? k - pos : pad;
            Store(off, outQBuf.Get<int64_t>(), size);
            Store(total + off, outQBuf.Get<int64_t>(), size);
        }
    SetFlag<HardEvent::MTE3_V>(E0);
    WaitFlag<HardEvent::MTE3_V>(E0);
}

template <typename T, bool NSplit, uint32_t D, uint32_t PtrWindow>
__aicore__ inline float KernelRadius<T, NSplit, D, PtrWindow>::AbsWide(float v) {
    return v < 0 ? -v : v;
}

// Every owner computes the same cuts. Interior boundaries use LT and
// its complement so every query, including a NaN row, has one owner.

template <typename T, bool NSplit, uint32_t D, uint32_t PtrWindow>
__attribute__((noinline, section(".text.radius_batch_budget"))) __aicore__ bool
KernelRadius<T, NSplit, D, PtrWindow>::SpatialWide(int begin, int stop, int xb, int xe) {
    if (t.used_cores != 40 || stop - begin < 256 || xe - xb < 4096 || t.r2 < 1.17549435e-38f) return false;
    WideBox brick, box;
    int rows = 0, global[BQ];
    queryData = yCastBuf.Get<float>();
    for (int pos = begin; pos < stop;) {
        const int len = stop - pos < TILE ? stop - pos : TILE;
        const int width = (len + 63) & ~63;
        auto raw = rawBuf.Get<T>();
        SetFlag<HardEvent::V_MTE2>(E0);
        WaitFlag<HardEvent::V_MTE2>(E0);
        DataCopyPad(raw, yGM[pos * Dimensions()], {1, static_cast<uint32_t>(len * Dimensions() * sizeof(T)), 0, 0, 0},
                    DataCopyPadExtParams<T>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(E0);
        WaitFlag<HardEvent::MTE2_V>(E0);
        auto input = raw.template ReinterpretCast<float>();
        if constexpr (sizeof(T) == 2) {
            input = castBuf.Get<float>();
            Cast(input, raw, RoundMode::CAST_NONE, Dimensions() * width);
            PipeBarrier<PIPE_V>();
        }
        PrepareX(input, len);
        auto coords = soaBuf.Get<float>();
        // The first query page supplies both the sample and the ownership masks.
        // Sampling the planar view avoids loading the same 32 rows twice.
        if (pos == begin) {
            auto extrema = diffBuf.Get<float>();
            for (int d = 0; d < Dimensions(); ++d) {
                WholeReduceMin(extrema[16 * d], coords[d * TILE], 32, 1, 1, 1, 8);
                WholeReduceMax(extrema[16 * d + 8], coords[d * TILE], 32, 1, 1, 1, 8);
            }
            SetFlag<HardEvent::V_S>(E0);
            WaitFlag<HardEvent::V_S>(E0);
            int owner = core;
            for (int d = 0; d < Dimensions(); ++d) {
                const float lo = extrema.GetValue(16 * d), hi = extrema.GetValue(16 * d + 8);
                const int bins = d == 0 ? (Dimensions() == 2 ? 8 : 4) : (d == 1 ? 5 : 2);
                const int part = owner % bins;
                owner /= bins;
                const float span = hi - lo;
                if (!(span > 2 * t.r && span < 3.4e38f)) return false;
                brick.lo[d] = lo + span * (static_cast<float>(part) / bins);
                brick.hi[d] = lo + span * (static_cast<float>(part + 1) / bins);
            }
        }
        auto mask = maskBuf.Get<uint8_t>();
        auto words = mask.template ReinterpretCast<uint16_t>();
        int digit = core;
        Duplicate(words, static_cast<uint16_t>(65535), width / 16);
        for (int d = 0; d < Dimensions(); ++d) {
            const int bins = d == 0 ? (Dimensions() == 2 ? 8 : 4) : (d == 1 ? 5 : 2);
            const int part = digit % bins;
            digit /= bins;
            if (part) {
                CompareScalar(mask[128], coords[d * TILE], brick.lo[d], CMPMODE::LT, width);
                PipeBarrier<PIPE_V>();
                Not(words[64], words[64], width / 16);
                PipeBarrier<PIPE_V>();
                And(words, words, words[64], width / 16);
                PipeBarrier<PIPE_V>();
            }
            if (part + 1 < bins) {
                CompareScalar(mask[128], coords[d * TILE], brick.hi[d], CMPMODE::LT, width);
                PipeBarrier<PIPE_V>();
                And(words, words, words[64], width / 16);
                PipeBarrier<PIPE_V>();
            }
        }
        auto seq = outQBuf.Get<int32_t>()[2 * TILE], selected = castBuf.Get<int32_t>();
        CreateVecIndex(seq, 0, len);
        PipeBarrier<PIPE_V>();
        uint64_t count;
        GatherMask(selected, seq, mask.template ReinterpretCast<uint32_t>(), true, len, {1, 1, 8, 0}, count);
        SetFlag<HardEvent::V_S>(E0);
        WaitFlag<HardEvent::V_S>(E0);
        int consumed = len;
        for (int i = 0; i < count; ++i) {
            const int j = selected.GetValue(i);
            global[rows] = pos + j;
            for (int d = 0; d < Dimensions(); ++d) {
                const float v = coords.GetValue(d * TILE + j);
                queryData.SetValue(rows * Dimensions() + d, v);
                if (!rows) {
                    box.lo[d] = __builtin_inff();
                    box.hi[d] = -__builtin_inff();
                }
                if (v < box.lo[d]) box.lo[d] = v;
                if (v > box.hi[d]) box.hi[d] = v;
            }
            if (++rows == BQ) {
                if (i + 1 < count) consumed = j + 1;
                break;
            }
        }
        SetFlag<HardEvent::S_V>(E0);
        WaitFlag<HardEvent::S_V>(E0);
        if (rows == BQ || (rows && pos + consumed == stop)) {
            ScanWideBox(xb, xe, rows, global, box);
            rows = 0;
        }
        pos += consumed;
    }
    return true;
}

template <typename T, bool NSplit, uint32_t D, uint32_t PtrWindow>
__attribute__((noinline, section(".text.radius_batch_budget"))) __aicore__ void
KernelRadius<T, NSplit, D, PtrWindow>::WideBatch(GM_ADDR px, GM_ADDR py) {
    const int begin = t.m * core / t.used_cores, stop = t.m * (core + 1) / t.used_cores;
    if (t.rx == 2 && t.ry == 2) {
        if (t.n >= 8192 && SpatialWide(0, t.m, 0, t.n)) return;
        WideRows(begin, stop, 0, t.n);
        return;
    }
    auto cache = pyBuf.Get<int64_t>();
    RadiusOrderedBatchPtr<T> xs(px, cache, t.rx, t.n), ys(py, cache[16], t.ry, t.m);
    // A small number of physical batches can all use spatial ownership.
    // For long pointer arrays probe one effective singleton before the row walk.
    // If no batch can meet the spatial thresholds, each core walks only
    // its query stripe. This avoids visiting every tiny batch on every core.
    if (t.m >= 256 && t.n >= 4096) {
        int64_t first = ys.BatchOf(0);
        if (ys.End(first + 1) == t.m) {
            if (SpatialWide(0, t.m, xs.End(first), xs.End(first + 1))) return;
        } else if (t.ry <= 17) {
            for (int64_t b = 0; b + 1 < t.ry; ++b) {
                const int lo = ys.End(b), hi = ys.End(b + 1);
                if (hi <= lo) continue;
                const int xb = xs.End(b), xe = xs.End(b + 1);
                if (SpatialWide(lo, hi, xb, xe)) continue;
                const int range = hi - lo;
                WideRows(lo + int64_t(range) * core / t.used_cores, lo + int64_t(range) * (core + 1) / t.used_cores, xb,
                         xe);
            }
            return;
        }
    }
    int64_t b = 0;
    for (int q = begin; q < stop;) {
        b = ys.BatchOf(q, b);
        const int end = ys.End(b + 1);
        const int next = end < stop ? end : stop;
        WideRows(q, next, xs.End(b), xs.End(b + 1));
        q = next;
    }
}
