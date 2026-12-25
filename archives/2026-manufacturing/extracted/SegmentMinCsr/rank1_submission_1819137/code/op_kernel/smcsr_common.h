#pragma once

#include <cstdint>

#ifdef SMCSR_NARROW_LAYOUT_ONLY
#define SMCSR_LAYOUT_INLINE inline
#else
#include "kernel_operator.h"
#include "segment_min_csr_tiling.h"
#include <type_traits>
#define SMCSR_LAYOUT_INLINE __aicore__ inline
#endif

namespace smcsr {

struct NarrowLayout {
    static constexpr uint32_t ROW = 64, SHIFT = 4, FAN = 1U << SHIFT;
    static constexpr uint32_t TEMPLATE_CAP = ROW * FAN, CAP = 64 * ROW;
    static constexpr uint32_t coarseShift = 9, coarseRows = 512, fringeRows = 128, localGroup = 8;
    static constexpr uint32_t ubBudget = 188 * 1024;
    static constexpr uint32_t argBytes = 2048, maskBytes = 1024, minimaBytes = 8192, tileValueBytes = 4096;
    static constexpr uint32_t valuesBytes = 2 * CAP * sizeof(float), packedBytes = CAP * sizeof(float);
    static constexpr uint32_t rowBytes = 8 * sizeof(float), groupPacketBytes = 2 * rowBytes;
    static constexpr uint32_t fixedBytes = argBytes + maskBytes + minimaBytes + tileValueBytes;
    static constexpr uint32_t baseBytes = 2 * valuesBytes + packedBytes + fixedBytes;

    SMCSR_LAYOUT_INLINE static uint64_t MaxCoreRows(uint64_t rows, uint32_t cores) {
        const uint32_t rowsPerRound = cores * localGroup;
        return (rows + rowsPerRound - 1) / rowsPerRound * localGroup;
    }

    SMCSR_LAYOUT_INLINE static uint64_t PointerBytes(uint64_t rows) {
        return (rows + 4) / 4 * 32;
    }

    SMCSR_LAYOUT_INLINE static uint64_t ValueRows(uint64_t rows) {
        return rows < 512 ? 512 : rows;
    }

    SMCSR_LAYOUT_INLINE static uint64_t StagingBytes(uint64_t rows) {
        return PointerBytes(rows) + (ValueRows(rows) + rows) * rowBytes;
    }
};

struct Narrow8Layout {
    static constexpr uint32_t ROW = 64, COLS = 8, WORDS = 16;
    static constexpr uint32_t fineShift = 5, fineRows = 32;
    static constexpr uint32_t coarseShift = 8, coarseRows = 256;
    static constexpr uint32_t groupShift = 4, localGroup = 16;
    static constexpr uint32_t ubBudget = 188416;
    static constexpr uint32_t maskBytes = 4096, cmpAddrBytes = 512, scratchBytes = 24 * 1024;
    static constexpr uint32_t phase1WorkBytes = 144 * 1024;
    static constexpr uint32_t rowBytes = COLS * sizeof(float), packetBytes = WORDS * sizeof(float);

    SMCSR_LAYOUT_INLINE static uint64_t Align256(uint64_t bytes) {
        return (bytes + 255ULL) & ~255ULL;
    }

    SMCSR_LAYOUT_INLINE static uint64_t PointerBytes(uint64_t rows) {
        return Align256((rows + 4) / 4 * 32);
    }

    SMCSR_LAYOUT_INLINE static uint64_t SparseCount(uint64_t count) {
        if (count == 0) return 0;
        uint32_t levels = 0;
        for (uint64_t w = 1; w <= count; w <<= 1) ++levels;
        return levels * (count + 1) - ((1ULL << levels) - 1);
    }

    SMCSR_LAYOUT_INLINE static uint64_t SummaryRows(uint64_t edges) {
        const uint64_t coarseM = (edges + coarseRows - 1) / coarseRows;
        const uint64_t fineM = (edges + fineRows - 1) / fineRows;
        return coarseM + fineM;
    }

    SMCSR_LAYOUT_INLINE static uint64_t WorkUbBytes(uint64_t edges, uint64_t localRows) {
        const uint64_t coarseM = (edges + coarseRows - 1) / coarseRows;
        const uint64_t groups = (coarseM + localGroup - 1) / localGroup;
        const uint64_t paddedM = ((groups + 1ULL) & ~1ULL) * localGroup;
        const uint64_t upperEntries = SparseCount(groups) + 1;
        const uint64_t r = localRows < 8 ? 8 : localRows;
        const uint64_t rmqBytes = Align256((paddedM + 1) * packetBytes) * 2 + Align256(upperEntries * packetBytes);
        const uint64_t stagingBytes = Align256(r * rowBytes) * 2 + 2048ULL;
        const uint64_t p23 = maskBytes + rmqBytes + stagingBytes + scratchBytes;
        return p23 > phase1WorkBytes ? p23 : phase1WorkBytes;
    }

    SMCSR_LAYOUT_INLINE static uint64_t TotalUbBytes(uint64_t edges, uint64_t localRows) {
        const uint64_t r = localRows < 8 ? 8 : localRows;
        return PointerBytes(r) + cmpAddrBytes + WorkUbBytes(edges, r);
    }
};

#undef SMCSR_LAYOUT_INLINE

#ifndef SMCSR_NARROW_LAYOUT_ONLY
using namespace AscendC;

template <HardEvent E>
__aicore__ inline void Sync() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

__aicore__ inline uint32_t FloorLog(uint32_t length) {
    return length == 0 ? 0 : 63U - static_cast<uint32_t>(CountLeadingZero(length));
}

__aicore__ inline uint32_t OrderedWord(uint32_t bits) {
    return bits >> 31 ? uint32_t{0} - bits : bits ^ 0x80000000U;
}

struct QueryRange {
    uint32_t begin;
    uint32_t end;
    uint32_t output;
};

struct Fragment {
    uint32_t begin;
    uint32_t count;
    bool source;
};

template <uint32_t Columns>
__aicore__ inline void RepairZeroChunk(LocalTensor<float> vals, LocalTensor<float> ids, uint32_t n,
                                      GlobalTensor<uint32_t>& original, LocalTensor<uint8_t> zeroMask,
                                      LocalTensor<uint8_t> scratchMask, uint32_t edges) {
    constexpr uint32_t ROW = 64;
    const uint32_t rounded = (n + ROW - 1) / ROW * ROW;
    CompareScalar(zeroMask, vals, 0.0f, CMPMODE::EQ, rounded);
    CompareScalar(scratchMask, ids, static_cast<float>(static_cast<int32_t>(edges)), CMPMODE::LT, rounded);
    PipeBarrier<PIPE_V>();
    And(zeroMask.ReinterpretCast<uint16_t>(), zeroMask.ReinterpretCast<uint16_t>(), scratchMask.ReinterpretCast<uint16_t>(),
        (n + 255) / 256 * 16);
    // Reduce the occupied-zero mask in UB before scanning source row IDs.
    // Four scalar words cover the common case of no signed-zero repair.
    if (n >= 512) {
        PipeBarrier<PIPE_V>();
        auto bits = zeroMask.ReinterpretCast<uint16_t>(), folded = scratchMask.ReinterpretCast<uint16_t>();
        const uint32_t words = (n + 255) / 256 * 16;
        uint32_t span = 16;
        while (span * 2 < words) span *= 2;
        Or(folded, bits, bits[span], words - span);
        if (words != 2 * span) DataCopy(folded[words - span], bits[words - span], 2 * span - words);
        PipeBarrier<PIPE_V>();
        while (span > 16) {
            span /= 2;
            Or(folded, folded, folded[span], span);
            PipeBarrier<PIPE_V>();
        }
        Sync<HardEvent::V_S>();
        auto flags = folded.ReinterpretCast<uint64_t>();
        if (!(flags.GetValue(0) | flags.GetValue(1) | flags.GetValue(2) | flags.GetValue(3))) {
            Sync<HardEvent::S_V>();
            return;
        }
    }
    Sync<HardEvent::V_S>();
    auto raw = vals.ReinterpretCast<uint32_t>();
    for (uint32_t i = 0; i < n; i += ROW) {
        uint64_t hits = zeroMask.ReinterpretCast<uint64_t>().GetValue(i / ROW);
        if (n - i < ROW) hits &= (uint64_t{1} << (n - i)) - 1;
        while (hits) {
            const uint32_t at = i + static_cast<uint32_t>(GetSFFValue<1>(hits));
            const uint32_t winner = static_cast<uint32_t>(static_cast<int32_t>(ids.GetValue(at)));
            raw.SetValue(at,original.GetValue(winner * Columns + (at & (Columns-1))));
            hits &= hits-1;
        }
    }
    Sync<HardEvent::S_V>();
    Sync<HardEvent::S_MTE3>();
}

template <bool PreserveSource = false>
__aicore__ inline void ReduceCandidates(LocalTensor<float> values, LocalTensor<float> indices,
    uint32_t power, LocalTensor<float> minima, LocalTensor<uint8_t> matches, uint32_t edges) {
    constexpr uint32_t ROW = 64;
    if (power == 1) return;
    uint32_t span = (power >> 1) * ROW;
    Min(minima, values, values[span], span);
    PipeBarrier<PIPE_V>();
    for (span >>= 1; span >= ROW; span >>= 1) {
        Min(minima, minima, minima[span], span);
        PipeBarrier<PIPE_V>();
    }
    const float sentinel = static_cast<float>(static_cast<int32_t>(edges));
    const uint32_t repeat = power == 256 ? 128 : power;
    const BinaryRepeatParams broadcast{1, 1, 1, 1, 8, 0};
    for (uint32_t start = 0; start < power; start += repeat) {
        const uint32_t base = start * ROW;
        Compare(matches, values[base], minima, CMPMODE::EQ,
                static_cast<uint64_t>(ROW), static_cast<uint8_t>(repeat), broadcast);
        PipeBarrier<PIPE_V>();
        AscendC::Select(indices[base], matches, indices[base], sentinel, SELMODE::VSEL_TENSOR_SCALAR_MODE, repeat * ROW);
        PipeBarrier<PIPE_V>();
    }
    if constexpr (!PreserveSource) DataCopy(values, minima, ROW);
    for (span = (power >> 1) * ROW; span >= ROW; span >>= 1) {
        Min(indices, indices, indices[span], span);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void FoldOrdered16(uint32_t groups, LocalTensor<float> values, LocalTensor<float> indices,
                                    LocalTensor<uint8_t> take, uint32_t bankSize) {
    constexpr uint32_t ROW = 64;
    const BinaryRepeatParams compare{1, 1, 1, 1, 16, 16};
    const BinaryRepeatParams compact{1, 1, 1, 8, 16, 16};
    uint32_t read = 0;
    // Each pair is in increasing source order, so a tied right child never replaces the left.
    for (uint32_t width = 8; width; width >>= 1) {
        const uint32_t write = read ^ bankSize;
        const uint8_t pairs = static_cast<uint8_t>(groups * width);
        Compare(take, values[read + ROW], values[read], CMPMODE::LT,
                static_cast<uint64_t>(ROW), pairs, compare);
        PipeBarrier<PIPE_V>();
        Select(values[write], take, values[read + ROW], values[read], SELMODE::VSEL_TENSOR_TENSOR_MODE,
               static_cast<uint64_t>(ROW), pairs, compact);
        Select(indices[write], take, indices[read + ROW], indices[read], SELMODE::VSEL_TENSOR_TENSOR_MODE,
               static_cast<uint64_t>(ROW), pairs, compact);
        PipeBarrier<PIPE_V>();
        read = write;
    }
}

// The narrow witness and directory queries deliberately reuse the same UB buffers.
class NarrowVectorWorkspace : protected NarrowLayout {
protected:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> valuesBuf, indicesBuf, minimaBuf, mask0Buf, argBuf;
    TBuf<QuePosition::VECCALC> stagedValueBuf, stagedArgBuf, tileValueBuf, tilePtrBuf, packedRowsBuf;
    GlobalTensor<float> x, y, packedSummary;
    GlobalTensor<uint32_t> sourceBits;
    GlobalTensor<int64_t> ptr, arg;
    SegmentMinCsrTilingData t;

    struct GroupLayout {
        uint32_t blocks, groups, values, upper;
    };

    __aicore__ inline bool UseGroupIndex(uint32_t edges, GroupLayout& layout) {
        layout.blocks = (edges + coarseRows - 1) / coarseRows;
        layout.groups = (layout.blocks + localGroup - 1) / localGroup;
        layout.values = valuesBytes;
        layout.upper = packedBytes;
        const uint32_t paddedBlocks = (layout.blocks + 63) / 64 * 64;
        const uint64_t maxRows = MaxCoreRows(t.rows, GetBlockNum());
        if (layout.blocks < 2 * localGroup || layout.groups > 255 || paddedBlocks > 1024 ||
            maxRows > CAP / 8 || t.rows < layout.blocks * 8) return false;

        uint32_t upper = 0;
        for (uint32_t width = 1; width <= layout.groups; width *= 2) upper += layout.groups - width + 1;
        const uint32_t groupValuesBytes = paddedBlocks * groupPacketBytes;
        const uint32_t groupUpperBytes = ((upper + 2) & ~1U) * groupPacketBytes;
        const uint32_t values = groupValuesBytes > valuesBytes ? groupValuesBytes : valuesBytes;
        const uint32_t packed = groupUpperBytes > packedBytes ? groupUpperBytes : packedBytes;
        if (2 * values + packed + fixedBytes + StagingBytes(maxRows) > ubBudget) return false;
        layout.values = values;
        layout.upper = packed;
        return true;
    }

    template <bool PreserveSource = false>
    __aicore__ inline void ReduceCandidates(LocalTensor<float> values, LocalTensor<float> indices, uint32_t power) {
        smcsr::ReduceCandidates<PreserveSource>(values, indices, power, minimaBuf.Get<float>(),
            mask0Buf.Get<uint8_t>(), static_cast<uint32_t>(t.edges));
    }

    template <uint32_t Columns>
    __aicore__ inline void RestoreWinnerZeros(uint32_t elements) {
        auto vals=stagedValueBuf.Get<float>(), ids=stagedArgBuf.Get<float>();
        GlobalTensor<uint32_t> original;
        original.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(const_cast<__gm__ float*>(x.GetPhyAddr())));
        for (uint32_t pos=0;pos<elements;pos+=CAP) {
            const uint32_t n=elements-pos<CAP ? elements-pos : CAP;
            RepairZeroChunk<Columns>(vals[pos],ids[pos],n,original,
                                     mask0Buf.Get<uint8_t>(), minimaBuf.Get<uint8_t>(), static_cast<uint32_t>(t.edges));
        }
    }

    __aicore__ inline void StoreCoreResults(uint32_t offset, uint32_t elements, bool repairZeros = false) {
        if (!elements) return;
        if (repairZeros) RestoreWinnerZeros<8>(elements);
        auto values = stagedValueBuf.Get<float>(), indices = stagedArgBuf.Get<float>();
        Sync<HardEvent::V_MTE3>();
        DataCopy(y[offset], values, elements);
        auto expanded = valuesBuf.Get<int64_t>();
        for (uint32_t pos = 0; pos < elements; pos += CAP) {
            const uint32_t count = elements - pos < CAP ? elements - pos : CAP;
            Cast(expanded, indices[pos], RoundMode::CAST_TRUNC, count);
            Sync<HardEvent::V_MTE3>();
            DataCopy(arg[offset + pos], expanded, count);
            Sync<HardEvent::MTE3_V>();
        }
    }

    __aicore__ inline void MergePacketRows(LocalTensor<float> dest, LocalTensor<float> left,
                                          LocalTensor<float> right, uint64_t lanes, uint8_t repeats) {
        auto mask = mask0Buf.Get<uint8_t>();
        Compare(mask, right, left, CMPMODE::LT, lanes, repeats, BinaryRepeatParams{1, 2, 2, 1, 16, 16});
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams layout{2, 2, 2, 16, 16, 16};
        Select(dest, mask, right, left, SELMODE::VSEL_TENSOR_TENSOR_MODE, lanes, repeats, layout);
        Select(dest[8], mask, right[8], left[8], SELMODE::VSEL_TENSOR_TENSOR_MODE, lanes, repeats, layout);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void MergePackets(LocalTensor<float> dest, LocalTensor<float> left,
                                        LocalTensor<float> right, uint32_t rows) {
        constexpr uint32_t cols = 8, words = 2 * cols, rowsPerRepeat = ROW / cols;
        const uint32_t repeats = rows / rowsPerRepeat, tail = rows % rowsPerRepeat;
        if (repeats) MergePacketRows(dest, left, right, ROW, static_cast<uint8_t>(repeats));
        if (tail) {
            const uint32_t offset = repeats * rowsPerRepeat * words;
            MergePacketRows(dest[offset], left[offset], right[offset], tail * cols, 1);
        }
    }

    __aicore__ inline uint32_t BuildGroupIndex(uint32_t edges, uint32_t blocks, uint32_t groups) {
        constexpr uint32_t words = 16, cols = 8;
        const uint32_t padded = (blocks + 63) / 64 * 64;
        auto pre = valuesBuf.Get<float>(), suf = indicesBuf.Get<float>();
        auto mask = mask0Buf.Get<uint8_t>();
        union { uint32_t bits; float value; } inf;
        inf.bits = 0x7f800000U;
        Sync<HardEvent::V_MTE2>();
        DataCopy(pre, packedSummary, blocks * words);
        if (padded != blocks) {
            Duplicate(pre[blocks * words], inf.value, (padded - blocks) * words);
            PipeBarrier<PIPE_V>();
            Duplicate(pre[blocks * words + cols], static_cast<float>(static_cast<int32_t>(edges)),
                      uint64_t{cols},static_cast<uint8_t>(padded - blocks),1,2);
        }
        Sync<HardEvent::MTE2_V>();
        PipeBarrier<PIPE_V>();
        DataCopy(suf,pre,padded * words);
        PipeBarrier<PIPE_V>();
        for (uint32_t half = 1; half < localGroup; half *= 2) {
            const uint8_t stride = static_cast<uint8_t>(4 * half);
            const uint8_t step = static_cast<uint8_t>(stride * 8);
            const auto repeats = static_cast<uint8_t>(padded / (16 * half));
            const BinaryRepeatParams test{1,stride,stride,1,step,step};
            const BinaryRepeatParams update{stride,stride,stride,step,step,step};
            for (uint32_t j = 0; j < half; ++j) {
                const uint32_t pl=(half-1)*words, pr=(half+j)*words;
                const uint32_t sl=j*words, sr=half*words;
                Compare(mask,pre[pr],pre[pl],CMPMODE::LT,uint64_t{ROW},repeats,test);
                Compare(mask[512],suf[sr],suf[sl],CMPMODE::LT,uint64_t{ROW},repeats,test);
                PipeBarrier<PIPE_V>();
                Select(pre[pr],mask,pre[pr],pre[pl],SELMODE::VSEL_TENSOR_TENSOR_MODE,uint64_t{ROW},repeats,update);
                Select(pre[pr+cols],mask,pre[pr+cols],pre[pl+cols],SELMODE::VSEL_TENSOR_TENSOR_MODE,uint64_t{ROW},repeats,update);
                Select(suf[sl],mask[512],suf[sr],suf[sl],SELMODE::VSEL_TENSOR_TENSOR_MODE,uint64_t{ROW},repeats,update);
                Select(suf[sl+cols],mask[512],suf[sr+cols],suf[sl+cols],SELMODE::VSEL_TENSOR_TENSOR_MODE,uint64_t{ROW},repeats,update);
                PipeBarrier<PIPE_V>();
            }
        }
        auto upper = packedRowsBuf.Get<float>(), tmp = minimaBuf.Get<float>();
        Copy(upper,suf,uint64_t{words},static_cast<uint8_t>(groups),CopyRepeatParams{1,1,2,2*localGroup});
        PipeBarrier<PIPE_V>();
        uint32_t prev=0, next=groups;
        for (uint32_t w=2; w<=groups; w*=2) {
            const uint32_t valid=groups-w+1;
            MergePackets(tmp,upper[prev*words],upper[(prev+w/2)*words],valid);
            DataCopy(upper[next*words],tmp,valid*words);
            PipeBarrier<PIPE_V>();
            prev=next; next+=valid;
        }
        Duplicate(upper[next * words], inf.value, cols);
        Duplicate(upper[next * words + cols], static_cast<float>(static_cast<int32_t>(edges)), cols);
        PipeBarrier<PIPE_V>();
        return next;
    }

    template <bool Inner>
    __aicore__ inline void GroupBatch(const QueryRange* ranges, uint32_t n, uint32_t groups,
            uint32_t edges, LocalTensor<float> out, LocalTensor<float> ids, uint32_t& failed) {
        constexpr uint32_t cols=8, words=16, batch=8, slots=localGroup;
        auto pre=valuesBuf.Get<float>(), suf=indicesBuf.Get<float>(), upper=packedRowsBuf.Get<float>();
        auto a=minimaBuf.Get<float>(), b=a[batch*slots*words];
        auto mask=mask0Buf.Get<uint8_t>();
        union { uint32_t bits; float value; } inf;
        inf.bits=0x7f800000U;
        Duplicate(a,inf.value,batch*slots*words);
        PipeBarrier<PIPE_V>();
        Duplicate(a[cols],static_cast<float>(static_cast<int32_t>(edges)),uint64_t{ROW},uint8_t{8},2,16);
        PipeBarrier<PIPE_V>();
        bool usedMte2 = false;
        for (uint32_t lane=0; lane<n; ++lane) {
            const uint32_t l=Inner ? (ranges[lane].begin+coarseRows-1)/coarseRows : ranges[lane].begin/coarseRows;
            const uint32_t r=Inner ? ranges[lane].end/coarseRows : (ranges[lane].end+coarseRows-1)/coarseRows;
            if (l>=r) continue;
            const uint32_t left=l/localGroup, right=(r-1)/localGroup;
            auto dst=a[lane*slots*words];
            if (left==right) {
                if constexpr (Inner) {
                    if (l == left * localGroup) {
                        DataCopy(dst, pre[(r - 1) * words], words);
                    } else if (r == (left + 1) * localGroup) {
                        DataCopy(dst, suf[l * words], words);
                    } else {
                        if (!usedMte2) Sync<HardEvent::V_MTE2>();
                        usedMte2 = true;
                        DataCopy(dst, packedSummary[l * words], (r - l) * words);
                    }
                } else {
                    DataCopy(dst, suf[left * localGroup * words], words);
                }
            } else {
                DataCopy(dst,suf[l*words],words);
                uint32_t at=1;
                const uint32_t gap=right-left-1;
                if (gap) {
                    const uint32_t level=FloorLog(gap), w=1U<<level;
                    const uint32_t table=level*(groups+1)+1-w;
                    DataCopy(dst[at++*words],upper[(table+left+1)*words],words);
                    if (gap!=w) DataCopy(dst[at++*words],upper[(table+right-w)*words],words);
                }
                DataCopy(dst[at*words],pre[(r-1)*words],words);
            }
        }
        if (usedMte2) Sync<HardEvent::MTE2_V>();
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams test{1,4,4,1,32,32}, pack{2,4,4,16,32,32};
        for (uint32_t span=slots/2; span; span>>=1) {
            const auto reps=static_cast<uint8_t>(span);
            Compare(mask,a[words],a,CMPMODE::LT,uint64_t{ROW},reps,test);
            PipeBarrier<PIPE_V>();
            Select(b,mask,a[words],a,SELMODE::VSEL_TENSOR_TENSOR_MODE,uint64_t{ROW},reps,pack);
            Select(b[cols],mask,a[words+cols],a[cols],SELMODE::VSEL_TENSOR_TENSOR_MODE,uint64_t{ROW},reps,pack);
            PipeBarrier<PIPE_V>();
            auto old=a; a=b; b=old;
        }
        uint64_t valid=~uint64_t{0};
        if constexpr (!Inner) {
            auto chosen=tileValueBuf.Get<float>(), low=chosen[ROW], high=chosen[2*ROW];
            Copy(chosen,a[cols],uint64_t{cols},uint8_t{batch},CopyRepeatParams{1,1,1,2});
            Duplicate(low,0.0f,2*ROW);
            PipeBarrier<PIPE_V>();
            for (uint32_t lane=0;lane<n;++lane) {
                Duplicate(low[lane*cols],static_cast<float>(static_cast<int32_t>(ranges[lane].begin)),cols);
                Duplicate(high[lane*cols],static_cast<float>(static_cast<int32_t>(ranges[lane].end)),cols);
            }
            PipeBarrier<PIPE_V>();
            Compare(mask,chosen,low,CMPMODE::GE,ROW);
            Compare(mask[32],chosen,high,CMPMODE::LT,ROW);
            PipeBarrier<PIPE_V>();
            And(mask.ReinterpretCast<uint16_t>(),mask.ReinterpretCast<uint16_t>(),mask[32].ReinterpretCast<uint16_t>(),16);
            Sync<HardEvent::V_S>();
            valid=mask.ReinterpretCast<uint64_t>().GetValue(0);
        }
        for (uint32_t lane=0;lane<n;++lane) {
            if (((valid>>(lane*cols))&255)==255) {
                DataCopy(out[ranges[lane].output],a[lane*words],cols);
                DataCopy(ids[ranges[lane].output],a[lane*words+cols],cols);
            } else argBuf.Get<uint32_t>().SetValue(failed++,ranges[lane].output/cols);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void MergeEnvelopeCandidate(LocalTensor<float> values, LocalTensor<float> indices,
            LocalTensor<float> candidate, LocalTensor<float> candidateIndices, LocalTensor<uint8_t> mask,
            LocalTensor<uint16_t> packets, LocalTensor<int32_t> offsets, uint8_t repeats) {
        const GatherRepeatParams layout{1, 8};
        auto addresses = offsets.ReinterpretCast<uint32_t>();
        Gatherb(candidate.ReinterpretCast<uint16_t>(), packets, addresses, repeats, layout);
        Gatherb(candidateIndices.ReinterpretCast<uint16_t>(), packets[16], addresses, repeats, layout);
        PipeBarrier<PIPE_V>();
        const uint32_t count = repeats * ROW;
        Compare(mask, candidate, values, CMPMODE::LT, count);
        PipeBarrier<PIPE_V>();
        Select(values, mask, candidate, values, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        Select(indices, mask, candidateIndices, indices, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline uint32_t VectorGroupEnvelopes(LocalTensor<int64_t> ptrs,
            uint32_t rows, uint32_t edges, uint32_t blocks, uint32_t groups, uint32_t sentinelSlot,
            LocalTensor<float> out, LocalTensor<float> ids) {
        constexpr uint32_t batch = 64, cols = 8, plane = batch * cols;
        constexpr uint32_t maskBytesPerBatch = plane / 8, maskWords = maskBytesPerBatch / sizeof(uint16_t);
        auto seq = tileValueBuf.Get<int32_t>(), begin = seq[batch], end = seq[2 * batch];
        auto lower = seq[3 * batch].ReinterpretCast<float>(), upper = seq[4 * batch].ReinterpretCast<float>();
        auto first = seq[5 * batch], last = seq[6 * batch], lo = seq[7 * batch], hi = lo[batch];
        auto groupFirst = seq[9 * batch], groupLast = groupFirst[batch];
        auto length = seq[11 * batch], level = seq[12 * batch], power = seq[13 * batch], table = seq[14 * batch];
        auto work = seq[15 * batch].ReinterpretCast<float>();
        auto pre = valuesBuf.Get<uint16_t>(), suf = indicesBuf.Get<uint16_t>(), top = packedRowsBuf.Get<uint16_t>();
        auto v0 = minimaBuf.Get<float>(), i0 = v0[plane], v1 = i0[plane], i1 = v1[plane];
        auto mask = mask0Buf.Get<uint8_t>(), belowEnd = mask[maskBytesPerBatch], nonempty = mask[2 * maskBytesPerBatch];
        auto batchMisses = mask[4 * maskBytesPerBatch];
        const GatherRepeatParams repeat{1, 8};
        const float sentinel = static_cast<float>(static_cast<int32_t>(edges));
        const int32_t sentBytes = static_cast<int32_t>(sentinelSlot * groupPacketBytes);
        CreateVecIndex(seq, 0, batch);
        PipeBarrier<PIPE_V>();
        ShiftLeft(seq, seq, 3, batch);
        PipeBarrier<PIPE_V>();
        for (uint32_t pos = 0; pos < rows; pos += batch) {
            const uint32_t n = rows - pos < batch ? rows - pos : batch;
            if (n < batch) {
                Duplicate(begin, int32_t{0}, 2 * batch);
                PipeBarrier<PIPE_V>();
            }
            auto ptrWords = ptrs[pos].ReinterpretCast<int32_t>();
            Gather(begin, ptrWords, seq.ReinterpretCast<uint32_t>(), 0, n);
            Gather(end, ptrWords, seq.ReinterpretCast<uint32_t>(), 8, n);
            PipeBarrier<PIPE_V>();
            Cast(lower, begin, RoundMode::CAST_NONE, batch);
            Cast(upper, end, RoundMode::CAST_NONE, batch);
            ShiftRight(first, begin, static_cast<int32_t>(coarseShift), batch);
            Adds(last, end, int32_t{-1}, batch);
            PipeBarrier<PIPE_V>();
            Mins(first, first, static_cast<int32_t>(blocks - 1), batch);
            Maxs(last, last, int32_t{0}, batch);
            PipeBarrier<PIPE_V>();
            ShiftRight(last, last, static_cast<int32_t>(coarseShift), batch);
            ShiftRight(groupFirst, first, 3, batch);
            PipeBarrier<PIPE_V>();
            ShiftRight(groupLast, last, 3, batch);
            Adds(groupFirst, groupFirst, int32_t{1}, batch);
            PipeBarrier<PIPE_V>();
            Min(groupFirst, groupFirst, groupLast, batch);
            PipeBarrier<PIPE_V>();
            Sub(length, groupLast, groupFirst, batch);
            PipeBarrier<PIPE_V>();
            Mins(groupLast, length, int32_t{1}, batch);
            PipeBarrier<PIPE_V>();
            Maxs(length, length, int32_t{1}, batch);
            PipeBarrier<PIPE_V>();
            Cast(work, length, RoundMode::CAST_NONE, batch);
            PipeBarrier<PIPE_V>();
            ShiftRight(level, work.ReinterpretCast<int32_t>(), 23, batch);
            PipeBarrier<PIPE_V>();
            ShiftLeft(work.ReinterpretCast<int32_t>(), level, 23, batch);
            Adds(level, level, int32_t{-127}, batch);
            PipeBarrier<PIPE_V>();
            Cast(power, work, RoundMode::CAST_TRUNC, batch);
            Muls(table, level, static_cast<int32_t>(groups + 1), batch);
            PipeBarrier<PIPE_V>();
            Sub(table, table, power, batch);
            Sub(hi, length, power, batch);
            PipeBarrier<PIPE_V>();
            Adds(table, table, int32_t{1}, batch);
            PipeBarrier<PIPE_V>();
            Add(lo, table, groupFirst, batch);
            PipeBarrier<PIPE_V>();
            Add(hi, lo, hi, batch);
            ShiftLeft(first, first, 6, batch);
            ShiftLeft(last, last, 6, batch);
            PipeBarrier<PIPE_V>();
            ShiftLeft(lo, lo, 6, batch);
            ShiftLeft(hi, hi, 6, batch);
            PipeBarrier<PIPE_V>();
            DataCopy(groupFirst, groupLast, batch);
            PipeBarrier<PIPE_V>();
            Muls(groupFirst, groupFirst, int32_t{-1}, 2 * batch);
            Adds(lo, lo, -sentBytes, 2 * batch);
            PipeBarrier<PIPE_V>();
            And(lo.ReinterpretCast<uint16_t>(), lo.ReinterpretCast<uint16_t>(),
                groupFirst.ReinterpretCast<uint16_t>(), 4 * batch);
            PipeBarrier<PIPE_V>();
            Adds(lo, lo, sentBytes, 2 * batch);
            PipeBarrier<PIPE_V>();
            const auto reps = static_cast<uint8_t>((n + 7) / 8);
            const uint32_t count = reps * ROW;
            Gatherb(v0.ReinterpretCast<uint16_t>(), suf, first.ReinterpretCast<uint32_t>(), reps, repeat);
            Gatherb(i0.ReinterpretCast<uint16_t>(), suf[16], first.ReinterpretCast<uint32_t>(), reps, repeat);
            MergeEnvelopeCandidate(v0, i0, v1, i1, mask, top, lo, reps);
            MergeEnvelopeCandidate(v0, i0, v1, i1, mask, top, hi, reps);
            MergeEnvelopeCandidate(v0, i0, v1, i1, mask, pre, last, reps);
            Brcb(v1, lower, reps, BrcbRepeatParams{1, 8});
            Brcb(i1, upper, reps, BrcbRepeatParams{1, 8});
            PipeBarrier<PIPE_V>();
            Compare(nonempty, v1, i1, CMPMODE::LT, count);
            Compare(mask, i0, v1, CMPMODE::GE, count);
            Compare(belowEnd, i0, i1, CMPMODE::LT, count);
            PipeBarrier<PIPE_V>();
            Select(v1, nonempty, v0, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
            Select(i1, nonempty, i0, sentinel, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
            PipeBarrier<PIPE_V>();
            DataCopy(out[pos * cols], v1, n * cols);
            DataCopy(ids[pos * cols], i1, n * cols);
            auto bits = mask.ReinterpretCast<uint16_t>();
            And(bits, bits, belowEnd.ReinterpretCast<uint16_t>(), maskWords);
            PipeBarrier<PIPE_V>();
            Not(bits, bits, maskWords);
            PipeBarrier<PIPE_V>();
            auto misses = batchMisses[(pos / batch) * maskBytesPerBatch].ReinterpretCast<uint16_t>();
            And(misses, bits, nonempty.ReinterpretCast<uint16_t>(), maskWords);
            PipeBarrier<PIPE_V>();
        }

        Sync<HardEvent::V_S>();
        uint32_t failed = 0;
        auto failedRows = argBuf.Get<uint32_t>();
        for (uint32_t pos = 0; pos < rows; pos += batch) {
            const uint32_t n = rows - pos < batch ? rows - pos : batch;
            auto missesByEight = batchMisses[(pos / batch) * maskBytesPerBatch].ReinterpretCast<uint64_t>();
            for (uint32_t offset = 0; offset < n; offset += 8) {
                uint64_t misses = missesByEight.GetValue(offset / 8);
                if (n - offset < 8) misses &= (uint64_t{1} << ((n - offset) * 8)) - 1;
                while (misses) {
                    const uint32_t lane = static_cast<uint32_t>(GetSFFValue<1>(misses)) / 8;
                    failedRows.SetValue(failed++, pos + offset + lane);
                    misses &= ~(uint64_t{255} << (lane * 8));
                }
            }
        }
        if (failed) Sync<HardEvent::S_V>();
        return failed;
    }
};
#endif

}  // namespace smcsr
