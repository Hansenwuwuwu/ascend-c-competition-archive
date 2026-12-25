#include "kernel_operator.h"
#include "random_walk_tiling.h"
#include "tiling_key_random_walk.h"
namespace MicroUniformShort {
using namespace AscendC;

__aicore__ inline uint32_t SelectUniformIndex(uint32_t bits, uint32_t degree) {
    const uint32_t exponent = (bits >> 23u) & 255u;
    if (exponent < 122u) return 0u;
    if (exponent > 126u) return degree - 1u;
    const uint32_t mantissa = (bits & 0x7fffffu) | 0x800000u;
    return (mantissa * degree) >> (150u - exponent);
}

__aicore__ inline uint32_t Edge(const __ubuf__ int64_t* rows, int64_t node, uint32_t draw) {
    constexpr uint32_t nodes = 16u, edges = 32u;
    if (static_cast<uint64_t>(node) >= nodes) return edges;
    const uint32_t index = static_cast<uint32_t>(node);
    const uint64_t begin = static_cast<uint64_t>(rows[index]);
    const uint64_t end = static_cast<uint64_t>(rows[index + 1u]);
    if (begin >= end || end > edges) return edges;
    const uint32_t degree = static_cast<uint32_t>(end - begin);
    return static_cast<uint32_t>(begin) + (degree == 1u ? 0u : SelectUniformIndex(draw, degree));
}

__aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out) {
    constexpr uint32_t kNodes=16u, kEdges=32u, kWalks=4u, kSteps=8u, kWidth=kSteps+1u;
    constexpr uint32_t kLanes=kWalks/kBlockDim;
    static_assert(kLanes == 1u);
    constexpr uint32_t kDrawBytes=kLanes*kSteps*sizeof(uint32_t);
    constexpr uint32_t kTraceBytes=(kLanes*kWidth*sizeof(int64_t)+31u)&~31u;
    constexpr uint32_t kRawRowBytes=(kNodes+1u)*sizeof(int64_t);
    constexpr uint32_t kRowBytes=(kRawRowBytes+31u)&~31u;
    constexpr uint32_t kRowOffset=kDrawBytes+kTraceBytes;
    constexpr uint32_t kColOffset=kRowOffset+kRowBytes;
    const uint32_t first=GetBlockIdx()*kLanes;

    const LocalTensor<uint32_t> draws(TPosition::VECCALC,0u,kLanes*kSteps);
    const LocalTensor<int64_t> traces(TPosition::VECCALC,kDrawBytes,kTraceBytes/sizeof(int64_t));
    const LocalTensor<int64_t> rows(TPosition::VECCALC,kRowOffset,kRowBytes/sizeof(int64_t));
    const LocalTensor<int64_t> columns(TPosition::VECCALC,kColOffset,kEdges);
    GlobalTensor<int64_t> rowG,colG,seedG,outG;
    GlobalTensor<uint32_t> randG;
    rowG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr),kNodes+1u);
    colG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(col),kEdges);
    seedG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(seed),kWalks);
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out),kWalks*kWidth);
    randG.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(rand),kWalks*kSteps);

    DataCopyPad(rows, rowG, DataCopyExtParams{1, kRawRowBytes, 0, 0, 0},
                DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
    DataCopy(draws, randG[first*kSteps], kSteps);
    SetFlag<HardEvent::MTE2_S>(0);
    DataCopy(columns, colG, kEdges);
    SetFlag<HardEvent::MTE2_S>(1);

    const auto* row = reinterpret_cast<const __ubuf__ int64_t*>(rows.GetPhyAddr());
    const auto* cols = reinterpret_cast<const __ubuf__ int64_t*>(columns.GetPhyAddr());
    const auto* random = reinterpret_cast<const __ubuf__ uint32_t*>(draws.GetPhyAddr());
    auto* output = reinterpret_cast<__ubuf__ int64_t*>(traces.GetPhyAddr());
    int64_t current = seedG.GetValue(first);
    output[0] = current;

    WaitFlag<HardEvent::MTE2_S>(0);
    uint32_t edge = Edge(row, current, random[0]);
    WaitFlag<HardEvent::MTE2_S>(1);
    for (uint32_t step = 0u; step + 1u < kSteps; ++step) {
        if (edge < kEdges) {
            current = cols[edge];
            edge = Edge(row, current, random[step + 1u]);
        }
        output[step + 1u] = current;
    }
    if (edge < kEdges) current = cols[edge];
    output[kSteps] = current;
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopyPad(outG[first*kWidth],traces,DataCopyExtParams{1,kLanes*kWidth*sizeof(int64_t),0,0,0});
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}

}
namespace MicroUniformStep1 {
using namespace AscendC;

__aicore__ inline uint32_t Index(uint32_t bits, uint32_t degree) {
    const uint32_t exponent = (bits >> 23u) & 255u;
    if (exponent < 122u) return 0u;
    if (exponent > 126u) return degree - 1u;
    const uint32_t mantissa = (bits & 0x7fffffu) | 0x800000u;
    return (mantissa * degree) >> (150u - exponent);
}

__aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out) {
    constexpr uint32_t kWalkers = 4u, kNodes = 16u, kEdges = 32u;
    constexpr uint32_t kLanes = kWalkers / kBlockDim;
    constexpr uint32_t kTraceBytes = kLanes * 2u * sizeof(int64_t);
    static_assert(kTraceBytes % 32u == 0u);
    uint32_t first = 0u;
    if constexpr (kBlockDim != 1u) first = GetBlockIdx() * kLanes;

    const LocalTensor<int64_t> trace(TPosition::VECCALC, 0u, kTraceBytes / sizeof(int64_t));
    auto* outLocal = reinterpret_cast<__ubuf__ int64_t*>(trace.GetPhyAddr());
    const auto* seeds = reinterpret_cast<const __gm__ int64_t*>(seed);
    const auto* random = reinterpret_cast<const __gm__ uint32_t*>(rand);
    constexpr uint32_t kRowBytes = (kNodes + 1u) * sizeof(int64_t);
    constexpr uint32_t kAlignedRowBytes = (kRowBytes + 31u) & ~31u;
    const LocalTensor<int64_t> rowLocal(TPosition::VECCALC, kTraceBytes, kAlignedRowBytes / sizeof(int64_t));
    const LocalTensor<int64_t> colLocal(TPosition::VECCALC, kTraceBytes + kAlignedRowBytes, kEdges);
    GlobalTensor<int64_t> rowG, colG;
    rowG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr), kNodes + 1u);
    colG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(col), kEdges);
    DataCopyPad(rowLocal, rowG, DataCopyExtParams{1, kRowBytes, 0, 0, 0},
                DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
    DataCopy(colLocal, colG, kEdges);
    SetFlag<HardEvent::MTE2_S>(0);
    const auto* rows = reinterpret_cast<const __ubuf__ int64_t*>(rowLocal.GetPhyAddr());
    const auto* columns = reinterpret_cast<const __ubuf__ int64_t*>(colLocal.GetPhyAddr());
    int64_t nodes[kLanes];
    uint32_t draws[kLanes];
    #pragma unroll
    for (uint32_t lane = 0u; lane < kLanes; ++lane) {
        nodes[lane] = seeds[first + lane];
        draws[lane] = random[first + lane];
    }
    WaitFlag<HardEvent::MTE2_S>(0);
    #pragma unroll
    for (uint32_t lane = 0u; lane < kLanes; ++lane) {
        const int64_t node = nodes[lane];
        outLocal[2u * lane] = node;
        int64_t next = node;
        if (static_cast<uint64_t>(node) < kNodes) {
            const uint32_t index = static_cast<uint32_t>(node);
            const uint64_t begin = static_cast<uint64_t>(rows[index]);
            const uint64_t end = static_cast<uint64_t>(rows[index + 1u]);
            if (begin < end && end <= kEdges) {
                const uint32_t degree = static_cast<uint32_t>(end - begin);
                const uint32_t edge = static_cast<uint32_t>(begin) + (degree == 1u ? 0u : Index(draws[lane], degree));
                next = columns[edge];
            }
        }
        outLocal[2u * lane + 1u] = next;
    }
    GlobalTensor<int64_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out), kWalkers * 2u);
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopy(output[first * 2u], trace, kLanes * 2u);
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}

}
namespace MediumUniformFloat {
using namespace AscendC;
constexpr uint32_t kNodes=2000u,kEdges=20000u,kWalkers=64u,kSteps=16u,kWidth=17u;

__aicore__ inline uint64_t Index(uint64_t bits,uint64_t degree) {
    const uint64_t exponent=(bits>>23u)&255u;
    const uint64_t shift=150u-exponent;
    const uint64_t safeShift=shift<63u?shift:63u;
    return (((bits&0x7fffffu)|0x800000u)*degree)>>safeShift;
}
__aicore__ inline uint64_t Pick(const __ubuf__ int64_t* rows,uint64_t node,uint64_t bits,
                               const GlobalTensor<uint64_t>& hint) {
    if(node>=kNodes) return kEdges;
    const uint64_t begin=uint64_t(rows[node]),end=uint64_t(rows[node+1u]);
    if(begin>=end || end>kEdges) return kEdges;
    const uint64_t degree=end-begin;
    const uint64_t edge=begin+Index(bits,degree);
    if(edge+16u<=kEdges) DataCachePreload(hint,int64_t(edge)*8u);
    return edge;
}

template<uint32_t lanes>
__aicore__ inline void Walk(uint64_t first,GM_ADDR rowptr,GM_ADDR col,GM_ADDR seed,GM_ADDR random,GM_ADDR out) {

    constexpr uint32_t drawBytes=lanes*kSteps*4u;
    static_assert(lanes<=4u);
    const LocalTensor<uint32_t> drawUb(TPosition::VECCALC,0,lanes*kSteps);
    constexpr uint32_t trace32Bytes=(lanes*kWidth*4u+31u)&~31u;
    constexpr uint32_t trace64Offset=drawBytes+trace32Bytes;
    const LocalTensor<int32_t> trace32(TPosition::VECCALC,drawBytes,lanes*kWidth);
    const LocalTensor<int64_t> traceUb(TPosition::VECCALC,trace64Offset,lanes*kWidth);
    const auto* draws=reinterpret_cast<const __ubuf__ uint32_t*>(drawUb.GetPhyAddr());
    auto* trace=reinterpret_cast<__ubuf__ int32_t*>(trace32.GetPhyAddr());
    constexpr uint32_t rowOffset=(trace64Offset+lanes*kWidth*8u+31u)&~31u;
    const LocalTensor<int64_t> rowUb(TPosition::VECCALC,rowOffset,2004);
    const auto* rows=reinterpret_cast<const __ubuf__ int64_t*>(rowUb.GetPhyAddr());
    GlobalTensor<int64_t> rowG;
    rowG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr),2001);
    const auto* columns=reinterpret_cast<const __gm__ int64_t*>(col);
    const auto* seeds=reinterpret_cast<const __gm__ int64_t*>(seed);
    GlobalTensor<uint32_t> drawG;
    GlobalTensor<int64_t> output;
    GlobalTensor<uint64_t> rh,ch;
    drawG.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(random),kWalkers*kSteps);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out),kWalkers*kWidth);
    rh.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(rowptr),kNodes+1u);
    ch.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(col),kEdges);
    uint64_t node[lanes],edge[lanes];
    DataCopyPad(rowUb,rowG,DataCopyExtParams{1u,16008u,0u,0u,0u},DataCopyPadExtParams<int64_t>{false,0,0,0});
    DataCopy(drawUb,drawG[first*kSteps],lanes*kSteps);
    SetFlag<HardEvent::MTE2_S>(0);
    #pragma unroll
    for(uint32_t lane=0;lane<lanes;++lane) {
        node[lane]=seeds[first+lane];edge[lane]=0u;
        trace[lane*kWidth]=node[lane];

    }
    WaitFlag<HardEvent::MTE2_S>(0);
    #pragma unroll
    for(uint32_t lane=0;lane<lanes;++lane)
        edge[lane]=Pick(rows,node[lane],draws[lane*kSteps],ch);
    uint64_t written=0u;

    for(uint64_t step=1u;step<kSteps;++step) {
        uint64_t frontier=kEdges;
        #pragma unroll
        for(uint32_t lane=0;lane<lanes;++lane) frontier&=edge[lane];
        if(frontier==kEdges) break;
        #pragma unroll
        for(uint32_t lane=0;lane<lanes;++lane) {
            if(edge[lane]<kEdges) {
                node[lane]=columns[edge[lane]];
                edge[lane]=Pick(rows,node[lane],draws[lane*kSteps+step],ch);
            }
            trace[lane*kWidth+step]=node[lane];
        }
        written=step;
    }
    if(written==kSteps-1u) {
        #pragma unroll
        for(uint32_t lane=0;lane<lanes;++lane) {
            if(edge[lane]<kEdges) node[lane]=columns[edge[lane]];
            trace[lane*kWidth+kSteps]=node[lane];
        }
        written=kSteps;
    }

    const uint64_t suffix=written+1u;
    SetFlag<HardEvent::S_V>(0);WaitFlag<HardEvent::S_V>(0);
    if(suffix<=kSteps) {
        #pragma unroll
        for(uint32_t lane=0;lane<lanes;++lane) {
            const uint32_t skew=lane%8u;
            const uint64_t bits=((1ull<<(kWidth+skew))-1ull)&(~0ull<<(suffix+skew));
            uint64_t mask[2]={bits,0u};
            Duplicate(trace32[lane*kWidth-skew],int32_t(node[lane]),mask,1u,1u,8u);
        }
        PipeBarrier<PIPE_V>();
    }
    Cast(traceUb,trace32,RoundMode::CAST_NONE,lanes*kWidth);
    SetFlag<HardEvent::V_MTE3>(0);WaitFlag<HardEvent::V_MTE3>(0);
    if constexpr(lanes*kWidth*8u%32u==0u) DataCopy(output[first*kWidth],traceUb,lanes*kWidth);
    else DataCopyPad(output[first*kWidth],traceUb,DataCopyExtParams{1u,lanes*kWidth*8u,0u,0u,0u});
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}
__aicore__ inline void Run(GM_ADDR rowptr,GM_ADDR col,GM_ADDR seed,GM_ADDR random,GM_ADDR out) {
    constexpr uint32_t each=kWalkers/kBlockDim,extra=kWalkers%kBlockDim;
    const uint64_t core=GetBlockIdx();
    if constexpr(extra!=0u) {
        if(core<extra) { Walk<each+1u>(core*(each+1u),rowptr,col,seed,random,out);return; }
    }
    Walk<each>(core*each+extra,rowptr,col,seed,random,out);
}
}
namespace SmallReturnWide {
using namespace AscendC;

constexpr uint32_t kNodes = 100u;
constexpr uint32_t kEdges = 400u;
constexpr uint32_t kWalkers = 512u;
constexpr uint32_t kSteps = 8u;
constexpr uint32_t kWidth = kSteps + 1u;
constexpr uint32_t kCores = kBlockDim;
constexpr uint32_t kFlagCount = 128u;
constexpr uint32_t kLanes = 512u;
constexpr uint32_t kWords = kLanes / 64u;
constexpr uint32_t kMaskBytes = kWords * sizeof(uint64_t);

constexpr uint32_t kMaskStride = 96u;

__aicore__ inline uint64_t DrawIndex(uint64_t fixed, uint64_t mass) {
    return (fixed * mass) >> 34u;
}

__aicore__ inline uint64_t LowBits(uint64_t count) {
    return ~0ULL >> (64u - count);
}

__aicore__ inline uint64_t Mass(uint64_t near, uint64_t back, uint64_t count) {
    const uint64_t mask = LowBits(count);
    return count + ScalarGetCountOfValue<1>(near & mask) + 2u * ScalarGetCountOfValue<1>(back & mask);
}

template <bool HasReturn>
__aicore__ inline uint64_t PrefixMass(uint64_t near, uint64_t back, uint64_t lane) {
    const uint64_t mask = (1ULL << lane) - 1ULL;
    uint64_t mass = lane + ScalarGetCountOfValue<1>(near & mask);
    if constexpr (HasReturn) mass += 2u * ScalarGetCountOfValue<1>(back & mask);
    return mass;
}

template <bool HasReturn>
__aicore__ inline uint64_t RankNearUniform(uint64_t near, uint64_t back, uint64_t degree,
                                            uint64_t draw, uint64_t target) {

    const uint64_t guess = DrawIndex(draw, degree);
    const uint64_t before = PrefixMass<HasReturn>(near, back, guess);
    uint64_t through = before + 1u + static_cast<uint64_t>((near >> guess) & 1u);
    if constexpr (HasReturn) through += 2u * static_cast<uint64_t>((back >> guess) & 1u);
    uint64_t lower, upper;
    if (target < before) {

        const uint64_t distance = before - target;
        lower = guess > distance ? guess - distance : 0u;
        upper = guess;
    } else if (target < through) {
        return guess;
    } else {
        lower = guess + 1u;
        const uint64_t past = lower + 1u + target - through;
        upper = past < degree ? past : degree;
    }
    while (upper - lower > 1u) {
        const uint64_t middle = (lower + upper) >> 1u;
        if (PrefixMass<HasReturn>(near, back, middle) <= target) {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    return lower;
}

class GraphBitmaps {
public:
    static constexpr uint32_t kValues = kLanes * sizeof(uint32_t);
    static constexpr uint32_t kNear = kValues + kLanes * sizeof(float);
    static constexpr uint32_t kBack = kNear + kFlagCount * kMaskStride;
    static constexpr uint32_t kTiles = kBack + kFlagCount * kMaskStride;
    static constexpr uint32_t kLevels = 9u;
    static constexpr uint32_t kLevelHalves = kEdges * 16u;
    static constexpr uint32_t kRowCodes = kTiles + kLevels * kLevelHalves * sizeof(uint16_t);
    static constexpr uint32_t kEdgeCodes = kRowCodes + kFlagCount * sizeof(uint32_t);
    static constexpr uint32_t kHalfColumns = kEdgeCodes + kLanes * sizeof(uint32_t);
    static constexpr uint32_t kLeftOffsets = kHalfColumns + kLanes * sizeof(half);
    static constexpr uint32_t kRightOffsets = kLeftOffsets + kFlagCount * sizeof(uint32_t);
    static constexpr uint32_t kStaging = kRightOffsets + kFlagCount * sizeof(uint32_t);
    static constexpr uint32_t kBytes = kStaging + 2u * kFlagCount * 32u;

    __aicore__ inline void BindViews(LocalTensor<uint8_t> arena) {
        offset = arena.ReinterpretCast<uint32_t>();
        nearBits = arena[kNear]; backBits = arena[kBack];
        rowCodes = arena[kRowCodes].ReinterpretCast<uint32_t>();
        edgeCodes = arena[kEdgeCodes].ReinterpretCast<uint32_t>();
    }

    __aicore__ inline void Init(LocalTensor<uint8_t> arena, const LocalTensor<int64_t>& columns,
                                const LocalTensor<int64_t>& inputRows) {
        offset = arena.ReinterpretCast<uint32_t>();
        const auto values = arena[kValues].ReinterpretCast<float>();
        nearBits = arena[kNear];
        backBits = arena[kBack];
        const auto table = arena[kTiles].ReinterpretCast<uint16_t>();
        const auto staging = arena[kStaging].ReinterpretCast<uint16_t>();
        const auto leftOffset = arena[kLeftOffsets].ReinterpretCast<uint32_t>();
        const auto rightOffset = arena[kRightOffsets].ReinterpretCast<uint32_t>();
        auto halfColumns = arena[kHalfColumns].ReinterpretCast<half>();
        rowCodes = arena[kRowCodes].ReinterpretCast<uint32_t>();
        edgeCodes = arena[kEdgeCodes].ReinterpretCast<uint32_t>();

        Cast(offset.ReinterpretCast<int32_t>(), columns, RoundMode::CAST_NONE, kEdges);
        Cast(values, columns, RoundMode::CAST_RINT, kEdges);
        Duplicate(halfColumns[kEdges], static_cast<half>(-1), kLanes - kEdges);
        PipeBarrier<PIPE_V>();
        Cast(halfColumns, values, RoundMode::CAST_RINT, kEdges);
        ShiftLeft(offset, offset, 1u, kEdges);

        auto rowScratch = staging.ReinterpretCast<float>();
        auto starts = rowScratch;
        auto ends = rowScratch[128u];
        auto begins = rowScratch[256u];
        auto spans = rowScratch[384u];
        auto indices = rowScratch[640u].ReinterpretCast<int32_t>();
        auto beginBits = rowScratch[800u].ReinterpretCast<uint32_t>();
        auto degreeBits = rowScratch[928u].ReinterpretCast<uint32_t>();
        Duplicate(starts, 0.0f, kFlagCount);
        PipeBarrier<PIPE_V>();
        Cast(starts, inputRows, RoundMode::CAST_RINT, kNodes + 1u);

        auto rowPairs = rowCodes.ReinterpretCast<uint64_t>();
        rowPairs.SetValue(0u, 0x0000000100000000ULL);
        rowPairs.SetValue(1u, 0x0000000300000002ULL);
        rowPairs.SetValue(2u, 0x0000000500000004ULL);
        rowPairs.SetValue(3u, 0x0000000700000006ULL);
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
        auto rowIds = rowCodes.ReinterpretCast<int32_t>();
        Adds(rowIds[8u], rowIds, static_cast<int32_t>(8), 8u);
        PipeBarrier<PIPE_V>();
        Adds(rowIds[16u], rowIds, static_cast<int32_t>(16), 16u);
        PipeBarrier<PIPE_V>();
        Adds(rowIds[32u], rowIds, static_cast<int32_t>(32), 32u);
        PipeBarrier<PIPE_V>();
        Adds(rowIds[64u], rowIds, static_cast<int32_t>(64), 64u);
        PipeBarrier<PIPE_V>();

        const auto nodeIds = table.ReinterpretCast<half>();
        const auto idsByRepeat = table[128u];
        const auto repeatedCols = table[128u + kFlagCount * 64u];
        Cast(indices.ReinterpretCast<float>(), rowIds, RoundMode::CAST_NONE, kFlagCount);
        PipeBarrier<PIPE_V>();
        Cast(nodeIds, indices.ReinterpretCast<float>(), RoundMode::CAST_RINT, kFlagCount);
        PipeBarrier<PIPE_V>();
        for (uint32_t chunk = 0; chunk < 4u; ++chunk) {
            Brcb(idsByRepeat[chunk * 16u], nodeIds.ReinterpretCast<uint16_t>(), kFlagCount / 8u, {4u,32u});
            const auto src = halfColumns[chunk * 128u].ReinterpretCast<uint16_t>();
            Or(repeatedCols[chunk * 128u], src, src, 128u, 32u, {1u,1u,1u,32u,0u,0u});
        }
        PipeBarrier<PIPE_V>();
        Adds(indices, rowIds, static_cast<int32_t>(1), kFlagCount);
        PipeBarrier<PIPE_V>();
        ShiftLeft(indices.ReinterpretCast<uint32_t>(), indices.ReinterpretCast<uint32_t>(), 2u, kNodes);
        PipeBarrier<PIPE_V>();
        Gather(ends, starts, indices.ReinterpretCast<uint32_t>(), 0u, kNodes);

        Mins(begins, starts, 399.0f, kNodes);
        PipeBarrier<PIPE_V>();
        Sub(spans, ends, starts, kNodes);
        PipeBarrier<PIPE_V>();
        Maxs(spans, spans, 0.0f, kNodes);
        PipeBarrier<PIPE_V>();

        auto positive = rowScratch[1088u];
        auto exponent = rowScratch[1216u].ReinterpretCast<uint32_t>();
        auto power = rowScratch[1344u];
        auto level = rowScratch[1472u];
        auto left = rowScratch[1600u];
        auto right = rowScratch[1728u];
        Maxs(positive, spans, 1.0f, kNodes);
        Duplicate(leftOffset, 0u, kFlagCount);
        Duplicate(rightOffset, 0u, kFlagCount);
        PipeBarrier<PIPE_V>();
        ShiftRight(exponent, positive.ReinterpretCast<uint32_t>(), 23u, kNodes);
        PipeBarrier<PIPE_V>();
        ShiftLeft(power.ReinterpretCast<uint32_t>(), exponent, 23u, kNodes);
        Cast(level, exponent.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, kNodes);
        PipeBarrier<PIPE_V>();
        Adds(level, level, -127.0f, kNodes);
        Sub(right, positive, power, kNodes);
        PipeBarrier<PIPE_V>();
        Muls(level, level, 400.0f, kNodes);
        PipeBarrier<PIPE_V>();
        Add(left, level, begins, kNodes);
        PipeBarrier<PIPE_V>();
        Add(right, right, left, kNodes);
        Cast(leftOffset.ReinterpretCast<int32_t>(), left, RoundMode::CAST_TRUNC, kNodes);
        PipeBarrier<PIPE_V>();
        Cast(rightOffset.ReinterpretCast<int32_t>(), right, RoundMode::CAST_TRUNC, kNodes);
        ShiftLeft(leftOffset, leftOffset, 5u, kNodes);
        PipeBarrier<PIPE_V>();
        ShiftLeft(rightOffset, rightOffset, 5u, kNodes);
        Cast(beginBits.ReinterpretCast<int32_t>(), begins, RoundMode::CAST_TRUNC, kNodes);
        PipeBarrier<PIPE_V>();
        Cast(degreeBits.ReinterpretCast<int32_t>(), spans, RoundMode::CAST_TRUNC, kNodes);
        ShiftLeft(beginBits, beginBits, 7u, kNodes);
        PipeBarrier<PIPE_V>();
        ShiftLeft(degreeBits, degreeBits, 16u, kNodes);
        Add(rowCodes.ReinterpretCast<int32_t>(), rowCodes.ReinterpretCast<int32_t>(), beginBits.ReinterpretCast<int32_t>(), kNodes);
        PipeBarrier<PIPE_V>();
        Add(rowCodes.ReinterpretCast<int32_t>(), rowCodes.ReinterpretCast<int32_t>(), degreeBits.ReinterpretCast<int32_t>(), kNodes);
        PipeBarrier<PIPE_V>();
        const auto codeOffsets = values.ReinterpretCast<uint32_t>();
        ShiftLeft(codeOffsets, offset, 1u, kEdges);
        PipeBarrier<PIPE_V>();
        Gather(edgeCodes, rowCodes, codeOffsets, 0u, kEdges);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(1);

        const auto compact = staging.ReinterpretCast<uint8_t>();

        for (uint32_t base = 0u; base < kNodes; base += 32u) {
            const uint32_t count = kNodes - base < 32u ? kNodes - base : 32u;
            Compare(compact[base * kMaskBytes], repeatedCols.ReinterpretCast<half>(),
                    idsByRepeat[base * 64u].ReinterpretCast<half>(), CMPMODE::EQ,
                    128u, static_cast<uint8_t>(count * 4u), {1u,1u,0u,8u,8u,1u});
        }
        Duplicate(compact[kNodes * kMaskBytes].ReinterpretCast<uint16_t>(), uint16_t(0),
                  (kFlagCount - kNodes) * kMaskBytes / 2u);
        Muls(codeOffsets.ReinterpretCast<int32_t>(), offset.ReinterpretCast<int32_t>(),
             static_cast<int32_t>(kMaskStride / 2u), kEdges);
        PipeBarrier<PIPE_V>();
        for (uint32_t slab = 0u; slab < 2u; ++slab) {
            const uint32_t halfOffset = slab * 16u;
            const auto packed = compact.ReinterpretCast<uint16_t>();
            Or(backBits.ReinterpretCast<uint16_t>()[halfOffset], packed[halfOffset], packed[halfOffset],
               128u, kFlagCount / 8u, {3u, 2u, 2u, 24u, 16u, 16u});
        }
        PipeBarrier<PIPE_V>();
        const auto byVertex = backBits.ReinterpretCast<uint16_t>();
        const auto neighbors = nearBits.ReinterpretCast<uint16_t>();
        const auto other = staging[kFlagCount * 16u];
        constexpr uint32_t rowRepeats = (kNodes + 7u) / 8u;

        for (uint32_t slab = 0u; slab < 2u; ++slab) {
            const uint32_t halfOffset = slab * 16u;
            Gatherb(table, byVertex[halfOffset], codeOffsets, kEdges / 8u, {1u, 8u});
            PipeBarrier<PIPE_V>();
            for (uint32_t depth = 1u; depth < kLevels; ++depth) {
                const uint32_t shift = 1u << (depth - 1u);
                const uint32_t count = kEdges + 1u - 2u * shift;
                const auto prev = table[(depth - 1u) * kLevelHalves];
                Or(table[depth * kLevelHalves], prev, prev[shift * 16u], count * 16u);
                PipeBarrier<PIPE_V>();
            }
            Gatherb(staging, table, leftOffset, rowRepeats, {1u, 8u});
            Gatherb(other, table, rightOffset, rowRepeats, {1u, 8u});
            PipeBarrier<PIPE_V>();
            Or(staging, staging, other, rowRepeats * 8u * 16u);
            PipeBarrier<PIPE_V>();

            Or(neighbors[halfOffset], staging, byVertex[halfOffset], 128u, rowRepeats,
               {3u, 1u, 3u, 24u, 8u, 24u});
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_S>(0);
    }

    __aicore__ inline const __ubuf__ uint32_t* RowCodes() const {
        return reinterpret_cast<const __ubuf__ uint32_t*>(rowCodes.GetPhyAddr());
    }

    __aicore__ inline const __ubuf__ uint32_t* EdgeCodes() const {
        return reinterpret_cast<const __ubuf__ uint32_t*>(edgeCodes.GetPhyAddr());
    }

    __aicore__ inline uint64_t Pick(uint64_t begin, uint64_t end, uint64_t previous,
                                    uint64_t draw) {
        auto near = nearBits[previous * kMaskStride];
        auto back = backBits[previous * kMaskStride];
        const auto* nearWords = reinterpret_cast<const __ubuf__ uint64_t*>(near.GetPhyAddr());
        const auto* backWords = reinterpret_cast<const __ubuf__ uint64_t*>(back.GetPhyAddr());
        const uint64_t degree = end - begin;
        const uint64_t word = begin >> 6u;
        const uint64_t bit = begin & 63u;
        uint64_t firstNear = nearWords[word] >> bit;
        uint64_t firstBack = backWords[word] >> bit;
        if (degree <= 64u) {
            if (bit + degree > 64u) {
                firstNear |= nearWords[word + 1u] << (64u - bit);
                firstBack |= backWords[word + 1u] << (64u - bit);
            }
            const uint64_t mask = LowBits(degree);
            firstNear &= mask;
            firstBack &= mask;
            if (firstNear == 0u || (firstNear == mask && firstBack == 0u) || firstBack == mask) {
                return DrawIndex(draw, degree);
            }
            const uint64_t target = DrawIndex(draw, Mass(firstNear, firstBack, degree));
            if (firstBack == 0u) return RankNearUniform<false>(firstNear, firstBack, degree, draw, target);
            return RankNearUniform<true>(firstNear, firstBack, degree, draw, target);
        }

        const uint64_t last = (end - 1u) >> 6u;
        uint16_t prefixes[kWords];
        uint64_t total = Mass(firstNear, firstBack, 64u - bit);
        prefixes[0] = static_cast<uint16_t>(total);
        for (uint64_t w = word + 1u; w <= last; ++w) {
            const uint64_t count = w == last ? end - (w << 6u) : 64u;
            total += Mass(nearWords[w], backWords[w], count);
            prefixes[w - word] = static_cast<uint16_t>(total);
        }
        if (total == degree || total == 4u * degree) return DrawIndex(draw, degree);

        const uint64_t target = DrawIndex(draw, total);
        const uint64_t guess = DrawIndex(draw, degree);
        const uint64_t absolute = begin + guess;
        const uint64_t guessWord = absolute >> 6u;
        const uint64_t wordBase = guessWord == word ? 0u : (guessWord << 6u) - begin;
        const uint64_t prefixBase = guessWord == word ? 0u : prefixes[guessWord-word-1u];
        const uint64_t guessNear = guessWord == word ? firstNear : nearWords[guessWord];
        const uint64_t guessBack = guessWord == word ? firstBack : backWords[guessWord];
        const uint64_t lane = guess-wordBase;
        const uint64_t before = prefixBase + PrefixMass<true>(guessNear, guessBack, lane);
        const uint64_t through = before + 1u + ((guessNear >> lane) & 1u) + 2u*((guessBack >> lane) & 1u);
        uint64_t lower, upper;
        if (target < before) {
            const uint64_t distance = before - target;
            lower = guess > distance ? guess - distance : 0u;
            upper = guess;
        } else if (target < through) {
            return guess;
        } else {
            lower = guess + 1u;
            const uint64_t past = lower + 1u + target - through;
            upper = past < degree ? past : degree;
        }

        if (((begin+lower) >> 6u) == guessWord && ((begin+upper-1u) >> 6u) == guessWord) {
            const uint64_t localTarget = target-prefixBase;
            lower -= wordBase; upper -= wordBase;
            while (upper-lower > 1u) {
                const uint64_t middle = (lower+upper) >> 1u;
                if (PrefixMass<true>(guessNear,guessBack,middle) <= localTarget) lower=middle;
                else upper=middle;
            }
            return wordBase+lower;
        }
        while (upper - lower > 1u) {
            const uint64_t middle = (lower + upper) >> 1u;
            if (WidePrefix(nearWords, backWords, prefixes, begin, middle) <= target) lower = middle;
            else upper = middle;
        }
        return lower;
    }

private:

    static __aicore__ inline uint64_t WidePrefix(const __ubuf__ uint64_t* near,
        const __ubuf__ uint64_t* back, const uint16_t* prefixes,
        uint64_t begin, uint64_t lane) {
        const uint64_t absolute = begin + lane;
        const uint64_t first = begin >> 6u;
        const uint64_t word = absolute >> 6u;
        if (word == first) {
            const uint64_t shift = begin & 63u;
            return PrefixMass<true>(near[word] >> shift, back[word] >> shift, lane);
        }
        return static_cast<uint64_t>(prefixes[word - first - 1u]) +
            PrefixMass<true>(near[word], back[word], absolute & 63u);
    }
    LocalTensor<uint32_t> offset, rowCodes, edgeCodes;
    LocalTensor<uint8_t> nearBits, backBits;
};

static __aicore__ __attribute__((noinline, aligned(64))) void BuildCase4Graph() {
    constexpr uint32_t rowBase = 32u * 8u + 32u * 8u * 4u + 32u * 9u * 8u;
    constexpr uint32_t colBase = rowBase + ((101u * 8u + 31u) & ~31u);
    constexpr uint32_t maskBase = colBase + 400u * 8u;
    auto rows = LocalTensor<int64_t>(TPosition::VECCALC, rowBase, 104u);
    auto cols = LocalTensor<int64_t>(TPosition::VECCALC, colBase, 400u);
    auto graph = LocalTensor<uint8_t>(TPosition::VECCALC, maskBase, GraphBitmaps::kBytes);
    GraphBitmaps builder;
    builder.Init(graph, cols, rows);
}

__aicore__ inline constexpr uint32_t Align32(uint32_t bytes) {
    return (bytes + 31u) & ~31u;
}

__aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out) {

    static_assert(kCores == 20u);
    constexpr uint32_t capacity = 32u;
    const uint32_t core = GetBlockIdx();
    const uint32_t count = (6u + (core < 8u ? 1u : 0u)) * 4u;
    constexpr uint32_t seedBytes = capacity * sizeof(int64_t);
    constexpr uint32_t drawBytes = capacity * kSteps * sizeof(uint32_t);
    constexpr uint32_t traceBytes = capacity * kWidth * sizeof(int64_t);
    constexpr uint32_t rowBytes = Align32((kNodes + 1u) * sizeof(int64_t));
    constexpr uint32_t colBytes = kEdges * sizeof(int64_t);
    constexpr uint32_t maskStart = seedBytes + drawBytes + traceBytes + rowBytes + colBytes;
    constexpr uint32_t fixedStart = maskStart + GraphBitmaps::kBytes;
    constexpr uint32_t stateStart = fixedStart + capacity * kSteps * sizeof(uint64_t);
    constexpr uint32_t totalBytes = stateStart + capacity * sizeof(uint64_t);
    static_assert(totalBytes <= 184u * 1024u);
    const uint32_t first = (core * 6u + (core < 8u ? core : 8u)) * 4u;

    const LocalTensor<uint8_t> arena(TPosition::VECCALC, 0u, totalBytes);
    const auto seeds = arena.ReinterpretCast<int64_t>();
    const auto draws = arena[seedBytes].ReinterpretCast<uint32_t>();
    const auto traces = arena[seedBytes + drawBytes].ReinterpretCast<int64_t>();
    const auto rows = arena[seedBytes + drawBytes + traceBytes].ReinterpretCast<int64_t>();
    const auto columns = arena[seedBytes + drawBytes + traceBytes + rowBytes].ReinterpretCast<int64_t>();

    GlobalTensor<int64_t> rowG, colG, seedG, traceG;
    GlobalTensor<uint32_t> drawG;
    rowG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr), kNodes + 1u);
    colG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(col), kEdges);
    seedG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(seed), kWalkers);
    drawG.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(rand), kWalkers * kSteps);
    traceG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out), kWalkers * kWidth);

    const DataCopyPadExtParams<int64_t> noPad{false, 0, 0, 0};
    DataCopyPad(rows, rowG, DataCopyExtParams{1, (kNodes + 1u) * sizeof(int64_t), 0, 0, 0}, noPad);
    DataCopy(columns, colG, kEdges);

    DataCopy(seeds, seedG[first], count);
    DataCopy(draws, drawG[first * kSteps], count * kSteps);
    SetFlag<HardEvent::MTE2_V>(0);
    SetFlag<HardEvent::MTE2_S>(1);
    WaitFlag<HardEvent::MTE2_V>(0);

    const auto fixed = arena[fixedStart].ReinterpretCast<int64_t>();
    const auto scaled = draws.ReinterpretCast<float>();
    Muls(scaled, scaled, 17179869184.0f, count * kSteps);
    PipeBarrier<PIPE_V>();
    Cast(fixed, scaled, RoundMode::CAST_TRUNC, count * kSteps);
    const auto* drawData = reinterpret_cast<const __ubuf__ uint64_t*>(fixed.GetPhyAddr());
    const auto* seedData = reinterpret_cast<const __ubuf__ int64_t*>(seeds.GetPhyAddr());
    auto* traceData = reinterpret_cast<__ubuf__ int64_t*>(traces.GetPhyAddr());
    auto* live = reinterpret_cast<__ubuf__ uint64_t*>(arena[stateStart].GetPhyAddr());

    GraphBitmaps masks;
    BuildCase4Graph();
    masks.BindViews(arena[maskStart]);
    WaitFlag<HardEvent::MTE2_S>(1);
    WaitFlag<HardEvent::V_S>(1);
    const auto* rowsByNode = masks.RowCodes();
    const auto* edgesByIndex = masks.EdgeCodes();
    uint32_t liveCount = 0;
    for (uint64_t walker = 0; walker < count; ++walker) {
        auto* path = traceData + walker * kWidth;
        const uint64_t seedNode = seedData[walker];
        const uint64_t initial = rowsByNode[seedNode];
        const uint64_t degree = initial >> 16u;
        uint64_t current = initial;
        if (degree) {
            const uint64_t begin = (initial >> 7u) & 511u;
            current = edgesByIndex[begin + DrawIndex(drawData[walker * kSteps], degree)];
        }
        path[0] = seedNode;
        const uint64_t node = current & 127u;
        path[1] = node;
        if (current >> 16u) {
            live[liveCount++] = current | (seedNode << 32u) | (walker << 39u);
        } else {
            for (uint32_t step = 2; step <= kSteps; ++step) path[step] = node;
        }
    }

    WaitFlag<HardEvent::V_S>(0);
    for (uint32_t active = 0; active < liveCount; ++active) {
        const uint64_t entry = live[active];
        const uint64_t walker = entry >> 39u;
        uint64_t previous = (entry >> 32u) & 127u;
        uint64_t code = static_cast<uint32_t>(entry);
        auto* path = traceData + walker * kWidth;
        uint32_t step = 1u;
        for (; step < kSteps && (code >> 16u) != 0u; ++step) {
            const uint64_t degree = code >> 16u;
            const uint64_t begin = (code >> 7u) & 511u;
            const uint64_t pick = degree > 1u ? masks.Pick(begin, begin + degree, previous,
                drawData[walker * kSteps + step]) : 0u;
            previous = code & 127u;
            code = edgesByIndex[begin + pick];
            const uint64_t node = code & 127u;
            path[step + 1u] = node;
        }
        const uint64_t stoppedNode = code & 127u;
        for (; step < kSteps; ++step) path[step + 1u] = stoppedNode;
    }

    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);

    DataCopy(traceG[first * kWidth], traces, count * kWidth);
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}

}
namespace LargeUniformFloat {
using namespace AscendC;
constexpr uint32_t kNodes=50000u,kEdges=250000u,kWalkers=64u,kSteps=32u,kWidth=33u;

__aicore__ inline uint64_t Index(uint64_t bits,uint64_t degree) {
    const uint64_t exponent=(bits>>23u)&255u;
    if(exponent<109u) return 0u;
    if(exponent>=127u) return degree-1u;
    return (((bits&0x7fffffu)|0x800000u)*degree)>>(150u-exponent);
}
__aicore__ inline void HintRow(const GlobalTensor<uint64_t>& tensor,uint64_t node) {
    if(node+16u<=kNodes+1u) DataCachePreload(tensor,int64_t(node)*8u);
}
__aicore__ inline uint64_t Pick(const __gm__ int64_t* rows,uint64_t node,uint64_t bits,
                               const GlobalTensor<uint64_t>& hint) {
    if(node>=kNodes) return kEdges;
    const uint64_t begin=uint64_t(rows[node]),end=uint64_t(rows[node+1u]);
    if(begin>=end || end>kEdges) return kEdges;
    const uint64_t degree=end-begin;
    const uint64_t edge=begin+(degree==1u?0u:Index(bits,degree));
    if(edge+16u<=kEdges) DataCachePreload(hint,int64_t(edge)*8u);
    return edge;
}

template<uint32_t lanes>
__aicore__ inline void Walk(uint64_t first,GM_ADDR rowptr,GM_ADDR col,GM_ADDR seed,GM_ADDR random,GM_ADDR out) {

    constexpr uint32_t drawBytes=lanes*kSteps*4u;
    static_assert(lanes<=4u);
    const LocalTensor<uint32_t> drawUb(TPosition::VECCALC,0,lanes*kSteps);
    const LocalTensor<int64_t> traceUb(TPosition::VECCALC,drawBytes,lanes*kWidth);
    const auto words=traceUb.ReinterpretCast<uint32_t>();
    const auto* draws=reinterpret_cast<const __ubuf__ uint32_t*>(drawUb.GetPhyAddr());
    auto* trace=reinterpret_cast<__ubuf__ int64_t*>(traceUb.GetPhyAddr());
    const auto* rows=reinterpret_cast<const __gm__ int64_t*>(rowptr);
    const auto* columns=reinterpret_cast<const __gm__ int64_t*>(col);
    const auto* seeds=reinterpret_cast<const __gm__ int64_t*>(seed);
    GlobalTensor<uint32_t> drawG;
    GlobalTensor<int64_t> output;
    GlobalTensor<uint64_t> rh,ch;
    drawG.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(random),kWalkers*kSteps);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out),kWalkers*kWidth);
    rh.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(rowptr),kNodes+1u);
    ch.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(col),kEdges);
    uint64_t node[lanes],edge[lanes];
    DataCopy(drawUb,drawG[first*kSteps],lanes*kSteps);
    SetFlag<HardEvent::MTE2_S>(0);
    #pragma unroll
    for(uint32_t lane=0;lane<lanes;++lane) {
        node[lane]=seeds[first+lane];edge[lane]=0u;
        trace[lane*kWidth]=node[lane];
        HintRow(rh,node[lane]);
    }
    WaitFlag<HardEvent::MTE2_S>(0);
    bool live=true;uint64_t written=0u;
    for(uint64_t step=0;step<kSteps && live;++step) {
        #pragma unroll
        for(uint32_t lane=0;lane<lanes;++lane) {
            if(edge[lane]<kEdges) edge[lane]=Pick(rows,node[lane],draws[lane*kSteps+step],ch);
        }
        live=false;
        #pragma unroll
        for(uint32_t lane=0;lane<lanes;++lane) live|=edge[lane]<kEdges;
        if(live) {
            #pragma unroll
            for(uint32_t lane=0;lane<lanes;++lane) {
                if(edge[lane]<kEdges) {
                    node[lane]=columns[edge[lane]];
                    if(step+1u<kSteps) HintRow(rh,node[lane]);
                }
            }
            #pragma unroll
            for(uint32_t lane=0;lane<lanes;++lane) trace[lane*kWidth+step+1u]=node[lane];
            written=step+1u;
        }
    }
    const uint64_t suffix=written+1u;
    if(suffix<=kSteps) {

        #pragma unroll
        for(uint32_t lane=0;lane<lanes;++lane) {
            constexpr uint32_t boundaryCount=4u;
            #pragma unroll
            for(uint32_t j=0;j<boundaryCount;++j) {
                const uint32_t position=kSteps-j;
                if(j<=lane%4u && position>=suffix) trace[lane*kWidth+position]=node[lane];
            }
        }
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
        #pragma unroll
        for(uint32_t lane=0;lane<lanes;++lane) {
            const uint32_t skew=lane%4u;
            if(suffix+skew<32u) {
                const uint64_t low=0x5555555555555555ull<<((suffix+skew)*2u);
                uint64_t lowMask[2]={low,0u},highMask[2]={low<<1u,0u};
                const uint32_t offset=(lane*kWidth-skew)*2u;
                Duplicate(words[offset],uint32_t(node[lane]),lowMask,1u,1u,8u);
                Duplicate(words[offset],uint32_t(node[lane]>>32u),highMask,1u,1u,8u);
            }
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
    }
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    if constexpr(lanes*kWidth*8u%32u==0u) DataCopy(output[first*kWidth],traceUb,lanes*kWidth);
    else DataCopyPad(output[first*kWidth],traceUb,DataCopyExtParams{1u,lanes*kWidth*8u,0u,0u,0u});
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}
__aicore__ inline void Run(GM_ADDR rowptr,GM_ADDR col,GM_ADDR seed,GM_ADDR random,GM_ADDR out) {
    constexpr uint32_t each=kWalkers/kBlockDim,extra=kWalkers%kBlockDim;
    const uint64_t core=GetBlockIdx();
    if constexpr(extra!=0u) {
        if(core<extra) { Walk<each+1u>(core*(each+1u),rowptr,col,seed,random,out);return; }
    }
    Walk<each>(core*each+extra,rowptr,col,seed,random,out);
}
}
namespace MediumOutwardBatch {
using namespace AscendC;

union FloatBits {
    float asFloat;
    uint32_t asBits;
};

__aicore__ inline uint32_t UniformIndex(float value, int64_t degree) {
    FloatBits raw;
    raw.asFloat = value;
    const uint32_t exponent = (raw.asBits >> 23) & 255u;
    if (exponent < 102u) return 0u;
    if (exponent > 126u) return static_cast<uint32_t>(degree - 1);
    const uint64_t significand = (raw.asBits & 0x7fffffu) | 0x800000u;
    return static_cast<uint32_t>((significand * static_cast<uint64_t>(degree)) >> (150u - exponent));
}

constexpr uint32_t kWsTilesOff = 0u;
constexpr uint32_t kWsCols16Off = 40192u;
constexpr uint32_t kWsStep0Off = 80192u;

constexpr uint32_t kNodes = 2000u;
constexpr uint32_t kEdges = 20000u;
constexpr uint32_t kCacheStride = 2048u;
constexpr uint32_t kPaddedEdges = 20224u;
constexpr uint32_t kTileEdges = 128u;
constexpr uint32_t kBitmapWords = 128u;
constexpr uint32_t kBaseBitmapSlots = 160u;
constexpr uint32_t kBitmap4Slots = 20u;
constexpr uint32_t kBitmap16Slots = 5u;
constexpr uint32_t kCdfThreshold = 128u;
constexpr uint32_t kLongPairBytes = 2560u;

constexpr uint32_t kUbRows = 0u;
constexpr uint32_t kUbColumns = 8192u;
constexpr uint32_t kUbEdgeBitmaps = 89088u;
constexpr uint32_t kUbFlags = 136448u;
constexpr uint32_t kUbStamps = 140544u;
constexpr uint32_t kUbPacked = 144640u;
constexpr uint32_t kUbOnes = 144896u;
constexpr uint32_t kUbSeeds = 145152u;
constexpr uint32_t kUbRandoms = 145280u;
constexpr uint32_t kTraceStride = 20u;
constexpr uint32_t kUbTraces = 146304u;
constexpr uint32_t kUbQueue = 148864u;
constexpr uint32_t kUbOwnerW = 148992u;
constexpr uint32_t kUbStep0Io = 149056u;
constexpr uint32_t kUbNearMasks = 149184u;
constexpr uint32_t kUbReturnMasks = 154304u;
constexpr uint32_t kUbBlockSums = 159424u;
constexpr uint32_t kUbHalfSums = 160704u;
constexpr uint32_t kUbFloatSums = 160960u;
constexpr uint32_t kUbScratch = 161792u;
constexpr uint32_t kUbChunkSums = 186368u;
constexpr uint32_t kArenaBytes = 186496u;
static_assert(kArenaBytes <= 184u * 1024u && kSharedWorkspaceBytes == 120192u);

class WeightStage {
public:
    __aicore__ inline explicit WeightStage(uint32_t state)
        : stamp(state & 0x7fffffffu), stampInUse((state >> 31u) != 0u) {
        columns = LocalTensor<uint32_t>(TPosition::VECCALC, kUbColumns, kPaddedEdges);
        edgeBitmaps = LocalTensor<uint16_t>(TPosition::VECCALC, kUbEdgeBitmaps, 23680u);
        flags = LocalTensor<half>(TPosition::VECCALC, kUbFlags, kCacheStride);
        stamps = LocalTensor<half>(TPosition::VECCALC, kUbStamps, kCacheStride);
        packed = LocalTensor<uint16_t>(TPosition::VECCALC, kUbPacked, 128u);
        ones = LocalTensor<half>(TPosition::VECCALC, kUbOnes, 128u);
        nearMasks = LocalTensor<uint8_t>(TPosition::VECCALC, kUbNearMasks, 5120u);
        returnMasks = LocalTensor<uint8_t>(TPosition::VECCALC, kUbReturnMasks, 5120u);
        blockSums = LocalTensor<int32_t>(TPosition::VECCALC, kUbBlockSums, 320u);
        halfSums = LocalTensor<half>(TPosition::VECCALC, kUbHalfSums, 128u);
        floatSums = LocalTensor<float>(TPosition::VECCALC, kUbFloatSums, 128u);
        scratch = LocalTensor<uint8_t>(TPosition::VECCALC, kUbScratch, 24576u);
    }
    uint32_t stamp;

    __aicore__ inline bool Issue(uint64_t key, uint32_t bank, const __ubuf__ uint32_t* row) {
        const uint32_t degree = (key >> 26u) & 32767u, previous = (key >> 41u) & 2047u;
        if (degree <= 1u || previous >= kNodes) return false;
        const uint32_t begin = (key >> 11u) & 32767u, end = begin + degree;
        const uint32_t pb = row[previous], pe = row[previous + 1u];
        const bool contained = pb <= begin && end <= pe;
        if (!contained) {
            BuildMembershipFlags(pb, pe);
            const uint64_t bit = 1ULL << (previous & 63u);
            uint64_t lane[2] = {(previous & 64u) ? 0ULL : bit, (previous & 64u) ? bit : 0ULL};
            Duplicate(flags[previous & ~127u], static_cast<half>(1), lane, 1u, 1u, 8u);
        }
        Project(bank, begin, end, previous, contained ? 0u : pb, contained ? 0xffffffffu : pe);
        SetFlag<HardEvent::V_S>(2u + bank);
        return true;
    }

    __aicore__ inline uint32_t PackState() const {
        return stamp | (stampInUse ? 0x80000000u : 0u);
    }

private:
    __aicore__ inline void Project(uint32_t bank, uint32_t begin, uint32_t end, uint32_t previous, uint32_t pb, uint32_t pe) {
        const uint32_t aligned = begin & ~7u, span = end - aligned;
        const bool longRow = end - begin > kCdfThreshold;
        auto weights = scratch.ReinterpretCast<half>();
        auto near = nearMasks[bank * kLongPairBytes], back = returnMasks[bank * kLongPairBytes];
        for (uint32_t offset = 0u; offset < span; offset += 12288u) {
            const uint32_t valid = span - offset < 12288u ? span - offset : 12288u;
            const uint32_t count = (valid + 127u) & ~127u, blocks = count / 128u, paddedBlocks = (blocks + 15u) & ~15u;
            const uint32_t start = aligned + offset;
            const uint32_t ib = pb > start ? (pb - start + 255u) & ~255u : 0u;
            const uint32_t ie = pe >= start + count ? count : (pe > start ? (pe - start) & ~255u : 0u);
            PipeBarrier<PIPE_V>();
            const bool fullOverlap = (ib == 0u && ie == count);
            if (ib < ie) {
                if (ib) Gather(weights, flags, columns[start], 0u, ib);
                if (ie < count) Gather(weights[ie], flags, columns[start + ie], 0u, count - ie);
                const uint32_t middle = ie - ib;
                CompareScalar(back[(offset + ib) / 8u], columns[start + ib].ReinterpretCast<int32_t>(),
                              static_cast<int32_t>(previous * 2u), CMPMODE::EQ, middle);
                Duplicate(halfSums, static_cast<half>(1), 128u);
                PipeBarrier<PIPE_V>();
                Select(weights[ib], back[(offset + ib) / 8u], halfSums, static_cast<half>(2),
                       SELMODE::VSEL_TENSOR_SCALAR_MODE, 128u, middle / 128u, BinaryRepeatParams{1, 1, 1, 8, 0, 0});
            } else {
                Gather(weights, flags, columns[start], 0u, count);
            }
            PipeBarrier<PIPE_V>();
            if (longRow) Duplicate(halfSums, static_cast<half>(0), 128u);
            if (fullOverlap) {

                Duplicate(near[offset / 8u].ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0xffffu), count / 16u);
            } else {
                CompareScalar(near[offset / 8u], weights, static_cast<half>(4), CMPMODE::NE, count);
                CompareScalar(back[offset / 8u], weights, static_cast<half>(1), CMPMODE::EQ, count);
            }
            if (longRow) {
                auto sums = blockSums[bank * 160u + offset / 128u];
                PipeBarrier<PIPE_V>();
                WholeReduceSum(halfSums, weights, 128u, blocks, 1u, 1u, 8u);
                PipeBarrier<PIPE_V>();
                Cast(floatSums, halfSums, RoundMode::CAST_NONE, paddedBlocks);
                Cast(sums, halfSums, RoundMode::CAST_TRUNC, paddedBlocks);
                PipeBarrier<PIPE_V>();
                auto chunkSums = LocalTensor<float>(TPosition::VECCALC, kUbChunkSums, 32u);
                WholeReduceSum(chunkSums[bank * 16u + offset / 2048u], floatSums,
                               16u, paddedBlocks / 16u, 1u, 1u, 2u);
            }
        }
    }

    static __aicore__ inline uint64_t BoundaryLowBits(uint32_t n) {
        return n >= 64u ? ~0ULL : (1ULL << n) - 1ULL;
    }

    __aicore__ inline void BuildInteriorBitmap(const LocalTensor<uint16_t>& dst,
                                               uint32_t first, uint32_t past) {
        Duplicate(dst, uint16_t(0), kBitmapWords);
        PipeBarrier<PIPE_V>();
        auto group8 = edgeBitmaps[kBaseBitmapSlots * kBitmapWords];
        auto group32 = edgeBitmaps[(kBaseBitmapSlots + kBitmap4Slots) * kBitmapWords];
        for (uint32_t tile = first; tile < past;) {
            if ((tile & 31u) == 0u && tile + 32u <= past) {
                Or(dst, dst, group32[(tile >> 5u) * kBitmapWords], kBitmapWords);
                tile += 32u;
            } else if ((tile & 7u) == 0u && tile + 8u <= past) {
                Or(dst, dst, group8[(tile >> 3u) * kBitmapWords], kBitmapWords);
                tile += 8u;
            } else {
                Or(dst, dst, edgeBitmaps[tile * kBitmapWords], kBitmapWords);
                ++tile;
            }
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ExcludeBoundaryLanes(const LocalTensor<half>& values,
                                                uint32_t first, uint32_t past) {
        const uint32_t lowFirst = first < 64u ? first : 64u;
        const uint32_t lowPast = past < 64u ? past : 64u;
        const uint32_t highFirst = first > 64u ? first - 64u : 0u;
        const uint32_t highPast = past > 64u ? past - 64u : 0u;
        uint64_t invalid[2] = {
            ~(BoundaryLowBits(lowPast) & ~BoundaryLowBits(lowFirst)),
            ~(BoundaryLowBits(highPast) & ~BoundaryLowBits(highFirst))};
        Duplicate(values, static_cast<half>(2), invalid, 1u, 1u, 8u);
    }

    __aicore__ inline void BuildMembershipFlags(uint32_t begin, uint32_t end) {
        auto dst = packed;
        const uint32_t firstFull = (begin + 127u) / 128u;
        const uint32_t pastFull = end / 128u;
        const bool left = (begin & 127u) != 0u;
        const bool right = (end & 127u) != 0u;
        if (begin >= end || pastFull < firstFull + 32u || (!left && !right)) {
            BuildRangeBitmapUnfiltered(dst, begin, end);
            Select(flags, dst.ReinterpretCast<uint8_t>(), ones, static_cast<half>(4),
                   SELMODE::VSEL_TENSOR_SCALAR_MODE, 128u, 16u,
                   BinaryRepeatParams{1, 1, 1, 8, 0, 0});
            PipeBarrier<PIPE_V>();
            return;
        }
        BuildInteriorBitmap(dst, firstFull, pastFull);
        Select(flags, dst.ReinterpretCast<uint8_t>(), ones, static_cast<half>(4),
               SELMODE::VSEL_TENSOR_SCALAR_MODE, 128u, 16u,
               BinaryRepeatParams{1, 1, 1, 8, 0, 0});

        auto boundary = scratch.ReinterpretCast<uint32_t>();
        auto membership = scratch[1024u].ReinterpretCast<half>();
        auto selection = scratch[1536u];
        auto compact = scratch[1792u].ReinterpretCast<uint32_t>();
        uint32_t count = 0u;
        if (left) {
            auto source = columns[(firstFull - 1u) * 128u].ReinterpretCast<uint16_t>();
            Or(boundary.ReinterpretCast<uint16_t>(), source, source, 256u);
            count = 128u;
        }
        if (right) {
            auto source = columns[pastFull * 128u].ReinterpretCast<uint16_t>();
            Or(boundary[count].ReinterpretCast<uint16_t>(), source, source, 256u);
            count += 128u;
        }
        PipeBarrier<PIPE_V>();
        Gather(membership, flags, boundary, 0u, count);
        PipeBarrier<PIPE_V>();
        if (left) ExcludeBoundaryLanes(membership, begin & 127u, 128u);
        if (right) ExcludeBoundaryLanes(membership[left ? 128u : 0u], 0u, end & 127u);
        PipeBarrier<PIPE_V>();
        CompareScalar(selection, membership, static_cast<half>(4), CMPMODE::EQ, count);
        PipeBarrier<PIPE_V>();
        uint64_t selected = 0u;
        GatherMask(compact, boundary, selection.ReinterpretCast<uint32_t>(), true,
                   count, GatherMaskParams{1u, 1u, 8u, 0u}, selected);
        Sync<HardEvent::V_S>();
        if (selected == 0u) return;

        const half mark = static_cast<half>(2);
        const auto* offsets = reinterpret_cast<const __ubuf__ uint32_t*>(compact.GetPhyAddr());
        auto* destination = reinterpret_cast<__ubuf__ uint8_t*>(flags.GetPhyAddr());
        uint32_t i = 0u;
        for (; i + 8u <= selected; i += 8u) {
            const uint32_t a = offsets[i], b = offsets[i+1u], c = offsets[i+2u], d = offsets[i+3u];
            const uint32_t e = offsets[i+4u], f = offsets[i+5u], g = offsets[i+6u], h = offsets[i+7u];
            *reinterpret_cast<__ubuf__ half*>(destination+a) = mark;
            *reinterpret_cast<__ubuf__ half*>(destination+b) = mark;
            *reinterpret_cast<__ubuf__ half*>(destination+c) = mark;
            *reinterpret_cast<__ubuf__ half*>(destination+d) = mark;
            *reinterpret_cast<__ubuf__ half*>(destination+e) = mark;
            *reinterpret_cast<__ubuf__ half*>(destination+f) = mark;
            *reinterpret_cast<__ubuf__ half*>(destination+g) = mark;
            *reinterpret_cast<__ubuf__ half*>(destination+h) = mark;
        }
        for (; i < selected; ++i)
            *reinterpret_cast<__ubuf__ half*>(destination+offsets[i]) = mark;
        Sync<HardEvent::S_V>();
    }

    __aicore__ inline void BuildRangeBitmapUnfiltered(const LocalTensor<uint16_t>& dst, uint32_t begin, uint32_t end) {
        if (begin >= end) { Duplicate(dst, uint16_t(0), 128u); PipeBarrier<PIPE_V>(); return; }
        const uint32_t left = begin / kTileEdges, right = (end - 1u) / kTileEdges;
        const uint32_t firstFull = (begin + kTileEdges - 1u) / kTileEdges;
        const uint32_t pastFull = end / kTileEdges;
        const bool leftPartial = (begin & (kTileEdges - 1u)) != 0u;
        const bool rightPartial = (end & (kTileEdges - 1u)) != 0u;
        if (left == right && (leftPartial || rightPartial)) {
            PackRange(dst, begin, end);
        } else if (leftPartial || rightPartial) {
            if (stampInUse) WaitFlag<HardEvent::V_S>(1u);
            const half mark = static_cast<half>(static_cast<int32_t>(++stamp));
            if (leftPartial) MarkFlags(begin, firstFull * kTileEdges, mark);
            if (rightPartial) MarkFlags(pastFull * kTileEdges, end, mark);
            stamps.SetValue(kNodes, static_cast<half>(0));
            Sync<HardEvent::S_V>();
            CompareScalar(dst.ReinterpretCast<uint8_t>(), stamps, mark, CMPMODE::EQ, kCacheStride);
            SetFlag<HardEvent::V_S>(1u);
            stampInUse = true;
            PipeBarrier<PIPE_V>();
        } else {
            Duplicate(dst, static_cast<uint16_t>(0), kBitmapWords);
            PipeBarrier<PIPE_V>();
        }
        auto edgeBitmaps4 = edgeBitmaps[kBaseBitmapSlots * kBitmapWords];
        auto edgeBitmaps16 = edgeBitmaps[(kBaseBitmapSlots + kBitmap4Slots) * kBitmapWords];
        for (uint32_t tile = firstFull; tile < pastFull;) {
            if ((tile & 31u) == 0u && tile + 32u <= pastFull) {
                Or(dst, dst, edgeBitmaps16[(tile >> 5u) * kBitmapWords], kBitmapWords);
                tile += 32u;
            } else if ((tile & 7u) == 0u && tile + 8u <= pastFull) {
                Or(dst, dst, edgeBitmaps4[(tile >> 3u) * kBitmapWords], kBitmapWords);
                tile += 8u;
            } else {
                Or(dst, dst, edgeBitmaps[tile * kBitmapWords], kBitmapWords);
                ++tile;
            }
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void MarkFlags(uint32_t begin, uint32_t end, half member) {
        const auto* offsets = reinterpret_cast<const __ubuf__ uint32_t*>(columns.GetPhyAddr());
        auto* destination = reinterpret_cast<__ubuf__ uint8_t*>(stamps.GetPhyAddr());
        uint32_t edge = begin;
        for (; edge + 8u <= end; edge += 8u) {
            const uint32_t v0 = static_cast<int32_t>(offsets[edge + 0u]);
            const uint32_t v1 = static_cast<int32_t>(offsets[edge + 1u]);
            const uint32_t v2 = static_cast<int32_t>(offsets[edge + 2u]);
            const uint32_t v3 = static_cast<int32_t>(offsets[edge + 3u]);
            const uint32_t v4 = static_cast<int32_t>(offsets[edge + 4u]);
            const uint32_t v5 = static_cast<int32_t>(offsets[edge + 5u]);
            const uint32_t v6 = static_cast<int32_t>(offsets[edge + 6u]);
            const uint32_t v7 = static_cast<int32_t>(offsets[edge + 7u]);
            *reinterpret_cast<__ubuf__ half*>(destination + v0) = member;
            *reinterpret_cast<__ubuf__ half*>(destination + v1) = member;
            *reinterpret_cast<__ubuf__ half*>(destination + v2) = member;
            *reinterpret_cast<__ubuf__ half*>(destination + v3) = member;
            *reinterpret_cast<__ubuf__ half*>(destination + v4) = member;
            *reinterpret_cast<__ubuf__ half*>(destination + v5) = member;
            *reinterpret_cast<__ubuf__ half*>(destination + v6) = member;
            *reinterpret_cast<__ubuf__ half*>(destination + v7) = member;
        }
        for (; edge < end; ++edge)
            *reinterpret_cast<__ubuf__ half*>(destination + static_cast<int32_t>(offsets[edge])) = member;
    }

    __aicore__ inline void PackRange(const LocalTensor<uint16_t>& bitmap, uint32_t begin, uint32_t end) {
        if (stampInUse) WaitFlag<HardEvent::V_S>(1u);
        const half mark = static_cast<half>(static_cast<int32_t>(++stamp));
        MarkFlags(begin, end, mark);
        stamps.SetValue(kNodes, static_cast<half>(0));
        Sync<HardEvent::S_V>();
        CompareScalar(bitmap.ReinterpretCast<uint8_t>(), stamps, mark, CMPMODE::EQ, kCacheStride);
        SetFlag<HardEvent::V_S>(1u);
        stampInUse = true;
        PipeBarrier<PIPE_V>();
    }

    template <HardEvent event>
    __aicore__ inline void Sync() { SetFlag<event>(0); WaitFlag<event>(0); }

    LocalTensor<uint32_t> columns;
    LocalTensor<uint16_t> edgeBitmaps, packed;
    LocalTensor<half> flags, stamps, ones, halfSums;
    LocalTensor<float> floatSums;
    LocalTensor<int32_t> blockSums;
    LocalTensor<uint8_t> nearMasks, returnMasks, scratch;
    bool stampInUse = false;
};

static __aicore__ __attribute__((noinline, aligned(64))) uint32_t ComputeWeights(
        uint64_t key, uint32_t bank, uint32_t stampState, const __ubuf__ uint32_t* row) {
    WeightStage stage(stampState);
    stage.Issue(key, bank, row);
    return stage.PackState();
}

static __aicore__ __attribute__((noinline, aligned(64))) void InitFastOverlapped(
        GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR random, GM_ADDR workspace) {
    LocalTensor<uint32_t> rows(TPosition::VECCALC, kUbRows, kCacheStride);
    LocalTensor<uint32_t> columns(TPosition::VECCALC, kUbColumns, kPaddedEdges);
    LocalTensor<uint16_t> edgeBitmaps(TPosition::VECCALC, kUbEdgeBitmaps, 23680u);
    LocalTensor<half> stamps(TPosition::VECCALC, kUbStamps, kCacheStride);
    LocalTensor<half> ones(TPosition::VECCALC, kUbOnes, 128u);
    LocalTensor<int64_t> seeds(TPosition::VECCALC, kUbSeeds, 16u);
    LocalTensor<float> randoms(TPosition::VECCALC, kUbRandoms, 256u);
    LocalTensor<uint8_t> nearMasks(TPosition::VECCALC, kUbNearMasks, 5120u);
    LocalTensor<uint8_t> scratch(TPosition::VECCALC, kUbScratch, 24576u);

    GlobalTensor<int64_t> rowG, colG, seedG;
    GlobalTensor<float> randG;
    GlobalTensor<uint16_t> gmTiles, gmCols16;
    rowG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr), 2001u);
    colG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(col), kEdges);
    seedG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(seed), 512u);
    randG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(random), 8192u);
    gmTiles.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(workspace + kWsTilesOff), 157u * 128u);
    gmCols16.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(workspace + kWsCols16Off), kEdges);

    const uint32_t core = GetBlockIdx();
    const uint32_t firstEdge = core * 512u;
    const uint32_t count = kEdges - firstEdge < 512u ? kEdges - firstEdge : 512u;
    auto rowIn = scratch.ReinterpretCast<int64_t>();
    auto colIn = scratch[16384u].ReinterpretCast<int64_t>();
    auto tileOut = nearMasks.ReinterpretCast<uint16_t>();
    auto colOut16 = nearMasks[1280u].ReinterpretCast<uint16_t>();
    auto stamps4 = edgeBitmaps.ReinterpretCast<half>();

    Duplicate(rowIn.ReinterpretCast<uint32_t>(), 0u, 4096u);
    Duplicate(stamps, static_cast<half>(0), kCacheStride);
    Duplicate(stamps4, static_cast<half>(0), 5u * kCacheStride);
    Duplicate(ones, static_cast<half>(2), 128u);
    SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);

    DataCopy(colIn, colG[firstEdge], count); SetFlag<HardEvent::MTE2_V>(2u);
    DataCopyPad(rowIn, rowG, {1, 2001u * 8u, 0, 0, 0}, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(3u);

    WaitFlag<HardEvent::MTE2_V>(2u);
    uint64_t unused = 0u;
    GatherMask(columns[firstEdge], colIn.ReinterpretCast<uint32_t>(), uint8_t(1), true, count * 2u,
               GatherMaskParams{1u, 1u, 8u, 0u}, unused);
    PipeBarrier<PIPE_V>();
    ShiftLeft(columns[firstEdge], columns[firstEdge], uint32_t(1), count);
    PipeBarrier<PIPE_V>();
    GatherMask(colOut16, columns[firstEdge].ReinterpretCast<uint16_t>(), uint8_t(1), true, count * 2u,
               GatherMaskParams{1u, 1u, 8u, 0u}, unused);
    SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);

    const auto* offsets = reinterpret_cast<const __ubuf__ uint32_t*>(columns.GetPhyAddr());
    const half oneH = static_cast<half>(1);
    const uint32_t tiles = (count + 127u) / 128u;
    for (uint32_t t = 0u; t < tiles; ++t) {
        const uint32_t b = firstEdge + t * 128u;
        const uint32_t e = b + 128u < firstEdge + count ? b + 128u : firstEdge + count;
        auto* dest = reinterpret_cast<__ubuf__ uint8_t*>(stamps4[t * kCacheStride].GetPhyAddr());
        uint32_t edge = b;
        for (; edge + 8u <= e; edge += 8u) {
            const uint32_t v0 = static_cast<int32_t>(offsets[edge + 0u]);
            const uint32_t v1 = static_cast<int32_t>(offsets[edge + 1u]);
            const uint32_t v2 = static_cast<int32_t>(offsets[edge + 2u]);
            const uint32_t v3 = static_cast<int32_t>(offsets[edge + 3u]);
            const uint32_t v4 = static_cast<int32_t>(offsets[edge + 4u]);
            const uint32_t v5 = static_cast<int32_t>(offsets[edge + 5u]);
            const uint32_t v6 = static_cast<int32_t>(offsets[edge + 6u]);
            const uint32_t v7 = static_cast<int32_t>(offsets[edge + 7u]);
            *reinterpret_cast<__ubuf__ half*>(dest + v0) = oneH;
            *reinterpret_cast<__ubuf__ half*>(dest + v1) = oneH;
            *reinterpret_cast<__ubuf__ half*>(dest + v2) = oneH;
            *reinterpret_cast<__ubuf__ half*>(dest + v3) = oneH;
            *reinterpret_cast<__ubuf__ half*>(dest + v4) = oneH;
            *reinterpret_cast<__ubuf__ half*>(dest + v5) = oneH;
            *reinterpret_cast<__ubuf__ half*>(dest + v6) = oneH;
            *reinterpret_cast<__ubuf__ half*>(dest + v7) = oneH;
        }
        for (; edge < e; ++edge)
            *reinterpret_cast<__ubuf__ half*>(dest + static_cast<int32_t>(offsets[edge])) = oneH;
        stamps4[t * kCacheStride].SetValue(kNodes, static_cast<half>(0));
    }
    SetFlag<HardEvent::S_V>(0); WaitFlag<HardEvent::S_V>(0);
    for (uint32_t t = 0u; t < tiles; ++t)
        CompareScalar(tileOut[t * 128u].ReinterpretCast<uint8_t>(), stamps4[t * kCacheStride], oneH, CMPMODE::EQ, kCacheStride);
    SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(gmTiles[core * 4u * 128u], tileOut, tiles * 128u);
    DataCopy(gmCols16[firstEdge], colOut16, count);
    CrossCoreSetFlag<0x0, PIPE_MTE3>(8u);

    const uint32_t first = core < 32u ? core * 12u : 384u + (core - 32u) * 16u;
    const uint32_t walkers = core < 32u ? 12u : 16u;
    DataCopy(seeds, seedG[first], walkers);
    DataCopy(randoms, randG[first * 16u], walkers * 16u);
    WaitFlag<HardEvent::MTE2_V>(3u);
    GatherMask(rows, rowIn.ReinterpretCast<uint32_t>(), uint8_t(1), false, 0u, GatherMaskParams{1u, 64u, 8u, 0u}, unused);
    Duplicate(edgeBitmaps[157u * 128u], uint16_t(0), 3u * 128u);
    CrossCoreWaitFlag<0x0, PIPE_S>(8u);

    SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
    DataCopy(edgeBitmaps, gmTiles, 157u * 128u);
    SetFlag<HardEvent::MTE2_V>(4u);
    auto colsIn16 = columns[10112u].ReinterpretCast<uint16_t>();
    DataCopy(colsIn16, gmCols16, kEdges);
    SetFlag<HardEvent::MTE2_V>(5u);

    WaitFlag<HardEvent::MTE2_V>(4u);
    auto g8 = edgeBitmaps[160u * 128u], g32 = edgeBitmaps[180u * 128u];
    auto tmp = scratch.ReinterpretCast<uint16_t>();
    PipeBarrier<PIPE_V>();
    Or(g8, edgeBitmaps, edgeBitmaps[128u], 128u, 20u, BinaryRepeatParams{1, 1, 1, 8, 64, 64});
    Or(tmp, edgeBitmaps[256u], edgeBitmaps[384u], 128u, 20u, BinaryRepeatParams{1, 1, 1, 8, 64, 64});
    PipeBarrier<PIPE_V>(); Or(g8, g8, tmp, 2560u);
    Or(tmp, edgeBitmaps[512u], edgeBitmaps[640u], 128u, 20u, BinaryRepeatParams{1, 1, 1, 8, 64, 64});
    PipeBarrier<PIPE_V>(); Or(g8, g8, tmp, 2560u);
    Or(tmp, edgeBitmaps[768u], edgeBitmaps[896u], 128u, 20u, BinaryRepeatParams{1, 1, 1, 8, 64, 64});
    PipeBarrier<PIPE_V>(); Or(g8, g8, tmp, 2560u); PipeBarrier<PIPE_V>();
    Or(g32, g8, g8[128u], 128u, 5u, BinaryRepeatParams{1, 1, 1, 8, 32, 32});
    Or(tmp, g8[256u], g8[384u], 128u, 5u, BinaryRepeatParams{1, 1, 1, 8, 32, 32});
    PipeBarrier<PIPE_V>(); Or(g32, g32, tmp, 640u);

    WaitFlag<HardEvent::MTE2_V>(5u);
    PipeBarrier<PIPE_V>();
    auto colsIn16S = colsIn16.ReinterpretCast<int16_t>();
    auto tmpF32 = scratch.ReinterpretCast<float>();
    for (uint32_t off = 0u; off < kEdges; off += 4096u) {
        const uint32_t n = kEdges - off < 4096u ? kEdges - off : 4096u;
        Cast(tmpF32, colsIn16S[off], RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Cast(columns[off].ReinterpretCast<int32_t>(), tmpF32, RoundMode::CAST_TRUNC, n);
        PipeBarrier<PIPE_V>();
    }
    Duplicate(columns[kEdges], 0u, kPaddedEdges - kEdges);
    SetFlag<HardEvent::MTE2_S>(0); WaitFlag<HardEvent::MTE2_S>(0);
    SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
}

class WideProjectionWalk {
public:
    __aicore__ inline void Init(GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR random, GM_ADDR out, GM_ADDR workspace) {
        pipe.InitBuffer(storage, kArenaBytes);
        auto a = storage.Get<uint8_t>();
        rows = a[kUbRows].ReinterpretCast<uint32_t>();
        columns = a[kUbColumns].ReinterpretCast<uint32_t>();
        seeds = a[kUbSeeds].ReinterpretCast<int64_t>();
        randoms = a[kUbRandoms].ReinterpretCast<float>();
        traces = a[kUbTraces].ReinterpretCast<int64_t>();
        queue = a[kUbQueue].ReinterpretCast<uint64_t>();
        nearMasks = a[kUbNearMasks];
        returnMasks = a[kUbReturnMasks];
        blockSums = a[kUbBlockSums].ReinterpretCast<int32_t>();
        output.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out), 8704u);
        InitFastOverlapped(rowptr, col, seed, random, workspace);
    }

    __aicore__ inline void Run() {
        const uint64_t core = GetBlockIdx();
        const uint64_t count = core < 32u ? 12u : 16u;
        const uint64_t first = core < 32u ? core * 12u : 384u + (core - 32u) * 16u;
        const auto* seedPtr = reinterpret_cast<const __ubuf__ int64_t*>(seeds.GetPhyAddr());
        const auto* rowPtr = reinterpret_cast<const __ubuf__ uint32_t*>(rows.GetPhyAddr());
        const auto* draws = reinterpret_cast<const __ubuf__ float*>(randoms.GetPhyAddr());
        const auto* cols = reinterpret_cast<const __ubuf__ uint32_t*>(columns.GetPhyAddr());
        auto* path = reinterpret_cast<__ubuf__ int64_t*>(traces.GetPhyAddr());
        auto* ring = reinterpret_cast<__ubuf__ uint64_t*>(queue.GetPhyAddr());
        uint32_t head = 0u, tail = 0u;
        for (uint64_t g = 0u; g < count; ++g) {
            const int64_t node = seedPtr[g];
            path[g * 17u] = node;
            uint64_t key = MakeKey(static_cast<uint64_t>(node), kNodes, g, 0u, rowPtr);
            if (((key >> 26u) & 32767u) != 0u) ring[tail++ & 15u] = key;
            else for (uint64_t s = 1u; s <= 16u; ++s) path[g * 17u + s] = node;
        }
        uint64_t key = head < tail ? ring[head & 15u] : 0u;
        uint32_t bank = 0u;
        bool pending = head < tail && Issue(key, bank, rowPtr);
        while (head < tail) {
            ++head;
            const bool hasNext = head < tail;
            const uint64_t nextKey = hasNext ? ring[head & 15u] : 0u;
            const uint32_t nextBank = bank ^ 1u;
            const bool nextPending = hasNext && Issue(nextKey, nextBank, rowPtr);
            if (pending) WaitFlag<HardEvent::V_S>(2u + bank);
            const uint64_t node = key & 2047u;
            const uint64_t begin = (key >> 11u) & 32767u;
            const uint64_t degree = (key >> 26u) & 32767u;
            const uint64_t previous = (key >> 41u) & 2047u;
            const uint64_t group = (key >> 52u) & 15u;
            const uint64_t step = key >> 56u;
            const float draw = draws[group * 16u + step];
            uint64_t next;
            if (degree == 1u || previous >= kNodes) {
                next = static_cast<int32_t>(cols[begin + UniformIndex(draw, degree)]) >> 1u;
            } else {
                next = Finish(bank, static_cast<uint32_t>(begin), static_cast<uint32_t>(degree), draw);
                SetFlag<HardEvent::S_V>(4u + bank);
                bankUsed[bank] = true;
            }
            uint64_t nextPrevious = node;
            if (next >= kNodes) { next = node; nextPrevious = previous; }
            path[group * 17u + step + 1u] = static_cast<int64_t>(next);
            if (step + 1u < 16u) {
                const uint64_t follow = MakeKey(next, nextPrevious, group, step + 1u, rowPtr);
                if (((follow >> 26u) & 32767u) != 0u) ring[tail++ & 15u] = follow;
                else for (uint64_t s = step + 2u; s <= 16u; ++s)
                    path[group * 17u + s] = static_cast<int64_t>(next);
            }
            if (hasNext) { key = nextKey; bank = nextBank; pending = nextPending; }
            else if (head < tail) {
                key = ring[head & 15u]; bank = nextBank;
                pending = Issue(key, bank, rowPtr);
            }
        }
        if (bankUsed[0]) { WaitFlag<HardEvent::S_V>(4u); bankUsed[0] = false; }
        if (bankUsed[1]) { WaitFlag<HardEvent::S_V>(5u); bankUsed[1] = false; }
        Sync<HardEvent::S_MTE3>();
        DataCopy(output[first * 17u], traces, count * 17u);
        Sync<HardEvent::MTE3_S>();
        if ((stamp >> 31u) != 0u) WaitFlag<HardEvent::V_S>(1u);
    }

private:
    static __aicore__ inline uint64_t MakeKey(uint64_t node, uint64_t previous,
            uint64_t group, uint64_t step, const __ubuf__ uint32_t* row) {
        if (node >= kNodes) return 0u;
        const uint64_t begin = row[node], end = row[node + 1u];
        const uint64_t degree = begin < end && end <= kEdges ? end - begin : 0u;
        return node | (begin << 11u) | (degree << 26u) | (previous << 41u) |
               (group << 52u) | (step << 56u);
    }

    __aicore__ inline bool Issue(uint64_t key, uint32_t bank, const __ubuf__ uint32_t* row) {
        const uint32_t degree = (key >> 26u) & 32767u, previous = (key >> 41u) & 2047u;
        if (degree <= 1u || previous >= kNodes) return false;
        if (bankUsed[bank]) { WaitFlag<HardEvent::S_V>(4u + bank); bankUsed[bank] = false; }
        stamp = ComputeWeights(key, bank, stamp, row);
        return true;
    }

    static __aicore__ inline uint64_t LowBits(uint32_t count) {
        return count >= 64u ? ~0ULL : ((1ULL << count) - 1ULL);
    }

    static __aicore__ inline uint32_t Mass(uint64_t near, uint64_t back, uint64_t mask, uint32_t lanes) {
        const uint64_t nearCount = ScalarGetCountOfValue<1>(near & mask);
        const uint64_t backCount = ScalarGetCountOfValue<1>(back & mask);
        return static_cast<uint32_t>(4u * lanes - 2u * nearCount - backCount);
    }

    static __aicore__ inline uint32_t LongWordMass(const __ubuf__ uint64_t* near, const __ubuf__ uint64_t* back,
                                                   uint32_t word, uint32_t head, uint32_t past) {
        const uint32_t start = word == 0u ? head : 0u;
        const uint32_t end = past - word * 64u;
        const uint32_t stop = end < 64u ? end : 64u;
        return Mass(near[word], back[word], LowBits(stop) & ~LowBits(start), stop - start);
    }

    __aicore__ inline uint32_t Finish(uint32_t bank, uint32_t begin, uint32_t degree, float draw) {
        const auto* near = reinterpret_cast<const __ubuf__ uint64_t*>(nearMasks[bank * kLongPairBytes].GetPhyAddr());
        const auto* back = reinterpret_cast<const __ubuf__ uint64_t*>(returnMasks[bank * kLongPairBytes].GetPhyAddr());
        const uint32_t head = begin & 7u, past = head + degree;
        if (degree <= kCdfThreshold) {
            const uint32_t lastWord = (past - 1u) >> 6u;
            uint32_t total = 0u;
            for (uint32_t w = 0u; w <= lastWord; ++w) total += LongWordMass(near, back, w, head, past);
            uint32_t rank = UniformIndex(draw, total);
            uint32_t word = 0u;
            for (; word < lastWord; ++word) {
                const uint32_t m = LongWordMass(near, back, word, head, past);
                if (rank < m) break;
                rank -= m;
            }
            return ResolveWordDirect(near[word], back[word], word, begin - head, head, past, rank + 1u);
        }
        const auto* masses = reinterpret_cast<const __ubuf__ int32_t*>(blockSums[bank * 160u].GetPhyAddr());
        const auto chunksTensor = LocalTensor<float>(TPosition::VECCALC, kUbChunkSums, 32u);
        const auto* chunks = reinterpret_cast<const __ubuf__ float*>(chunksTensor.GetPhyAddr()) + bank * 16u;
        const uint32_t padded = (past + 127u) & ~127u;
        const uint32_t smallCount = padded / 128u, largeCount = (past + 2047u) / 2048u;
        const uint32_t headMass = Mass(near[0], back[0], LowBits(head), head);
        uint32_t tailMass = 0u;
        for (uint32_t w = past / 64u; w < padded / 64u; ++w) {
            const uint32_t skip = w == past / 64u ? past & 63u : 0u;
            tailMass += Mass(near[w], back[w], ~LowBits(skip), 64u - skip);
        }
        uint32_t total = 0u;
        for (uint32_t ch = 0u; ch < largeCount; ++ch)
            total += static_cast<uint32_t>(static_cast<int32_t>(chunks[ch]));
        total -= headMass + tailMass;
        uint32_t rank = UniformIndex(draw, total);
        uint32_t chunk = 0u;
        for (; chunk + 1u < largeCount; ++chunk) {
            uint32_t mass = static_cast<uint32_t>(static_cast<int32_t>(chunks[chunk]));
            if (chunk == 0u) mass -= headMass;
            if (rank < mass) break;
            rank -= mass;
        }
        uint32_t small = chunk * 16u;
        const uint32_t stop = small + 16u < smallCount ? small + 16u : smallCount;

        for (; small + 1u < stop; ++small) {
            uint32_t mass = static_cast<uint32_t>(masses[small]);
            if (small == 0u) mass -= headMass;
            if (rank < mass) break;
            rank -= mass;
        }
        uint32_t word = small * 2u;
        const uint32_t mass = LongWordMass(near, back, word, head, past);
        if (rank >= mass) { rank -= mass; ++word; }
        return ResolveWordDirect(near[word], back[word], word, begin - head, head, past, rank + 1u);
    }

    __aicore__ inline uint32_t ResolveWordDirect(uint64_t near, uint64_t back, uint32_t index,
                                                 uint32_t alignedBegin, uint32_t head, uint32_t lastLane,
                                                 uint32_t threshold) {
        const auto* colPtr = reinterpret_cast<const __ubuf__ uint32_t*>(columns.GetPhyAddr());
        const uint32_t lo = index * 64u;
        const uint32_t first = lo > head ? lo : head;
        const uint32_t base = first - lo;
        const uint32_t past = lo + 64u < lastLane ? lo + 64u : lastLane;
        const uint64_t valid = LowBits(past - first);
        uint64_t remainingNear = (near >> base) & valid;
        uint64_t remainingBack = (back >> base) & valid;
        const uint32_t rank = threshold - 1u;
        const uint32_t wordEdge = alignedBegin + lo + base;
        if (remainingBack == 0u) {
            if (remainingNear == 0u) return static_cast<int32_t>(colPtr[wordEdge + (rank >> 2u)]) >> 1u;
            if (remainingNear == valid) return static_cast<int32_t>(colPtr[wordEdge + (rank >> 1u)]) >> 1u;
            uint32_t lane = base;
            uint32_t rankHalf = rank >> 1u;
            #pragma unroll
            for (uint32_t width = 32u; width > 1u; width >>= 1u) {
                const uint64_t mask = (1ULL << width) - 1ULL;
                const uint32_t mass = 2u * width - static_cast<uint32_t>(ScalarGetCountOfValue<1>(remainingNear & mask));
                const bool ge = rankHalf >= mass;
                rankHalf -= ge ? mass : 0u;
                remainingNear >>= ge ? width : 0u;
                lane += ge ? width : 0u;
            }
            const uint32_t mass1 = 2u - static_cast<uint32_t>(remainingNear & 1u);
            lane += (rankHalf >= mass1) ? 1u : 0u;
            return static_cast<int32_t>(colPtr[alignedBegin + lo + lane]) >> 1u;
        }
        uint32_t lane = base;
        #pragma unroll
        for (uint32_t width = 32u; width > 1u; width >>= 1u) {
            const uint64_t mask = (1ULL << width) - 1ULL;
            const uint32_t mass = Mass(remainingNear, remainingBack, mask, width);
            const bool gt = threshold > mass;
            threshold -= gt ? mass : 0u;
            remainingNear >>= gt ? width : 0u;
            remainingBack >>= gt ? width : 0u;
            lane += gt ? width : 0u;
        }
        const uint32_t mass1 = 4u - 2u * static_cast<uint32_t>(remainingNear & 1u)
                                  - static_cast<uint32_t>(remainingBack & 1u);
        lane += (threshold > mass1) ? 1u : 0u;
        return static_cast<int32_t>(colPtr[alignedBegin + lo + lane]) >> 1u;
    }

    template <HardEvent event>
    __aicore__ inline void Sync() { SetFlag<event>(0); WaitFlag<event>(0); }

    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    LocalTensor<uint32_t> rows, columns;
    LocalTensor<int64_t> seeds, traces;
    LocalTensor<float> randoms;
    LocalTensor<uint64_t> queue;
    LocalTensor<int32_t> blockSums;
    LocalTensor<uint8_t> nearMasks, returnMasks;
    GlobalTensor<int64_t> output;
    uint32_t stamp = 0u;
    bool bankUsed[2] = {false, false};
};

__aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR random, GM_ADDR out, GM_ADDR workspace) {
    WideProjectionWalk walk;
    walk.Init(rowptr, col, seed, random, out, workspace);
    walk.Run();
}
}
namespace MediumUniformHalf {
using namespace AscendC;

constexpr uint32_t kNodes = 2000u;
constexpr uint32_t kEdges = 20000u;
constexpr uint32_t kCachedColumns = 2048u;
constexpr uint32_t kHotFirst = 6144u;
constexpr uint32_t kHotCount = 2048u;
constexpr uint32_t kWalkers = 64u;
constexpr uint32_t kSteps = 16u;
constexpr uint32_t kWidth = kSteps + 1u;

__aicore__ inline uint32_t FixedIndex(uint32_t draw, uint32_t degree,
                                      const __ubuf__ uint16_t* raw) {

    if (draw == 0u && degree > 16384u) {
        draw = *raw & 1023u;
    }
    return static_cast<uint32_t>((static_cast<uint64_t>(draw) * degree) >> 24u);
}

__aicore__ inline uint32_t Edge(const __ubuf__ int64_t* rows, int64_t node, uint32_t draw,
                                const __ubuf__ uint16_t* raw) {
    if (static_cast<uint64_t>(node) >= kNodes) return kEdges;
    const uint32_t index = static_cast<uint32_t>(node);
    const uint64_t begin = static_cast<uint64_t>(rows[index]);
    const uint64_t end = static_cast<uint64_t>(rows[index + 1u]);
    if (begin >= end || end > kEdges) return kEdges;
    const uint32_t degree = static_cast<uint32_t>(end - begin);
    return static_cast<uint32_t>(begin) + FixedIndex(draw, degree, raw);
}

__aicore__ inline void Prefetch(const GlobalTensor<uint64_t>& columns, uint32_t edge) {

    if (edge >= kCachedColumns && edge - kHotFirst >= kHotCount && edge + 16u <= kEdges) DataCachePreload(columns, static_cast<int64_t>(edge) * 8);
}

__aicore__ inline int64_t ReadColumn(uint32_t edge,const __ubuf__ int64_t* prefix,
                                    const __ubuf__ int64_t* hot,const __gm__ int64_t* gm,
                                    bool& prefixReady,bool& hotReady) {
    if(edge<kCachedColumns) {
        if(!prefixReady) {WaitFlag<HardEvent::MTE2_S>(1);prefixReady=true;}
        return prefix[edge];
    }
    const uint32_t offset=edge-kHotFirst;
    if(offset<kHotCount) {
        if(!hotReady) {WaitFlag<HardEvent::MTE2_S>(2);hotReady=true;}
        return hot[offset];
    }
    return gm[edge];
}

template <uint32_t Lanes>
__aicore__ inline void Walk(uint32_t first, GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed,
                            GM_ADDR rand, GM_ADDR out) {
    constexpr uint32_t seedBytes = (Lanes * sizeof(int64_t) + 31u) & ~31u;
    constexpr uint32_t drawBytes = Lanes * kSteps * sizeof(uint16_t);
    constexpr uint32_t traceBytes = (Lanes * kWidth * sizeof(int64_t) + 31u) & ~31u;
    constexpr uint32_t rowBytes = (kNodes + 1u) * sizeof(int64_t);
    constexpr uint32_t drawOffset = seedBytes;
    constexpr uint32_t traceOffset = drawOffset + drawBytes;
    constexpr uint32_t rowOffset = traceOffset + traceBytes;
    constexpr uint32_t alignedRowBytes = (rowBytes + 31u) & ~31u;
    constexpr uint32_t floatOffset = rowOffset + alignedRowBytes;
    constexpr uint32_t fixedOffset = floatOffset + Lanes * kSteps * sizeof(float);
    constexpr uint32_t columnsOffset = fixedOffset + Lanes * kSteps * sizeof(int32_t);
    static_assert(columnsOffset % 32u == 0u && kCachedColumns <= kEdges);
    static_assert(columnsOffset + (kCachedColumns+kHotCount) * sizeof(int64_t) <= 192u * 1024u);

    const LocalTensor<int64_t> seeds(TPosition::VECCALC, 0u, seedBytes / sizeof(int64_t));
    const LocalTensor<uint16_t> draws(TPosition::VECCALC, drawOffset, Lanes * kSteps);
    const LocalTensor<int64_t> traces(TPosition::VECCALC, traceOffset, traceBytes / sizeof(int64_t));
    const LocalTensor<int64_t> rows(TPosition::VECCALC, rowOffset, alignedRowBytes / sizeof(int64_t));
    const LocalTensor<float> expanded(TPosition::VECCALC, floatOffset, Lanes * kSteps);
    const LocalTensor<int32_t> fixed(TPosition::VECCALC, fixedOffset, Lanes * kSteps);
    const LocalTensor<int64_t> cachedColumns(TPosition::VECCALC, columnsOffset, kCachedColumns);
    const LocalTensor<int64_t> hotColumns(TPosition::VECCALC, columnsOffset+kCachedColumns*8u, kHotCount);

    GlobalTensor<int64_t> rowG, colG, seedG, outG;
    GlobalTensor<uint16_t> randG;
    GlobalTensor<uint64_t> hintG;
    rowG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr), kNodes + 1u);
    colG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(col), kEdges);
    hintG.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(col), kEdges);
    seedG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(seed), kWalkers);
    randG.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(rand), kWalkers * kSteps);
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out), kWalkers * kWidth);

    const DataCopyPadExtParams<int64_t> noPad{false, 0, 0, 0};
    DataCopyPad(seeds, seedG[first], DataCopyExtParams{1, Lanes * sizeof(int64_t), 0, 0, 0}, noPad);
    DataCopy(draws, randG[first * kSteps], Lanes * kSteps);
    SetFlag<HardEvent::MTE2_V>(0);
    DataCopyPad(rows, rowG, DataCopyExtParams{1, rowBytes, 0, 0, 0}, noPad);

    SetFlag<HardEvent::MTE2_S>(0);
    DataCopy(cachedColumns,colG,kCachedColumns);
    SetFlag<HardEvent::MTE2_S>(1);
    DataCopy(hotColumns,colG[kHotFirst],kHotCount);
    SetFlag<HardEvent::MTE2_S>(2);
    WaitFlag<HardEvent::MTE2_V>(0);
    Cast(expanded, draws.ReinterpretCast<half>(), RoundMode::CAST_NONE, Lanes * kSteps);
    PipeBarrier<PIPE_V>();
    Muls(expanded, expanded, 16777216.0f, Lanes * kSteps);
    PipeBarrier<PIPE_V>();
    Mins(expanded, expanded, 16777215.0f, Lanes * kSteps);
    PipeBarrier<PIPE_V>();
    Maxs(expanded, expanded, 0.0f, Lanes * kSteps);
    PipeBarrier<PIPE_V>();
    Cast(fixed, expanded, RoundMode::CAST_TRUNC, Lanes * kSteps);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::V_S>(0);

    const auto* rowBase = reinterpret_cast<const __ubuf__ int64_t*>(rows.GetPhyAddr());
    const auto* raw = reinterpret_cast<const __ubuf__ uint16_t*>(draws.GetPhyAddr());
    const auto* drawsQ24 = reinterpret_cast<const __ubuf__ uint32_t*>(fixed.GetPhyAddr());
    const auto* localColumns = reinterpret_cast<const __ubuf__ int64_t*>(cachedColumns.GetPhyAddr());
    const auto* hot = reinterpret_cast<const __ubuf__ int64_t*>(hotColumns.GetPhyAddr());
    bool prefixReady=false,hotReady=false;

    const auto* seedBase=reinterpret_cast<const __ubuf__ int64_t*>(seeds.GetPhyAddr());
    auto* traceBase=reinterpret_cast<__ubuf__ int64_t*>(traces.GetPhyAddr());
    const auto* colBase=reinterpret_cast<const __gm__ int64_t*>(col);
    int64_t current[Lanes];
    uint32_t edge[Lanes];
    #pragma unroll
    for (uint32_t lane = 0u; lane < Lanes; ++lane) {
        current[lane] = seedBase[lane];
        traceBase[lane * kWidth]=current[lane];
        edge[lane] = Edge(rowBase, current[lane], drawsQ24[lane * kSteps], raw + lane * kSteps);
        Prefetch(hintG, edge[lane]);
    }

    for (uint32_t step = 0u; step + 1u < kSteps; ++step) {
        #pragma unroll
        for (uint32_t lane = 0u; lane < Lanes; ++lane) {
            if (edge[lane] < kEdges) {
                current[lane] = ReadColumn(edge[lane],localColumns,hot,colBase,prefixReady,hotReady);
                const uint32_t offset = lane * kSteps + step + 1u;
                edge[lane] = Edge(rowBase, current[lane], drawsQ24[offset], raw + offset);
                Prefetch(hintG, edge[lane]);
            }
            traceBase[lane * kWidth + step + 1u]=current[lane];
        }
    }
    #pragma unroll
    for (uint32_t lane = 0u; lane < Lanes; ++lane) {
        if (edge[lane] < kEdges) {
            current[lane] = ReadColumn(edge[lane],localColumns,hot,colBase,prefixReady,hotReady);
        }
        traceBase[lane * kWidth + kSteps]=current[lane];
    }

    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopyPad(outG[first * kWidth], traces, DataCopyExtParams{1, Lanes * kWidth * sizeof(int64_t), 0, 0, 0});
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);

    if(!prefixReady) WaitFlag<HardEvent::MTE2_S>(1);
    if(!hotReady) WaitFlag<HardEvent::MTE2_S>(2);
}

__aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out) {
    constexpr uint32_t shortLanes = kWalkers / kBlockDim;
    constexpr uint32_t extraCores = kWalkers % kBlockDim;
    static_assert(shortLanes >= 2u && shortLanes <= 4u);
    static_assert(extraCores == 0u || shortLanes < 4u);
    const uint32_t core = GetBlockIdx();
    if constexpr (extraCores != 0u) {
        if (core < extraCores) {
            Walk<shortLanes + 1u>(core * (shortLanes + 1u), rowptr, col, seed, rand, out);
            return;
        }
    }
    Walk<shortLanes>(core * shortLanes + extraCores, rowptr, col, seed, rand, out);
}

}
namespace SmallUniformWide {
using namespace AscendC;
constexpr uint32_t kLanes=64,kSteps=4,kWords=320;
template<HardEvent Event>
__aicore__ inline void Sync() { SetFlag<Event>(0); WaitFlag<Event>(0); }

__aicore__ inline void Run(GM_ADDR rowptr,GM_ADDR col,GM_ADDR seed,GM_ADDR random,GM_ADDR out) {
    const LocalTensor<int64_t> rows(TPosition::VECCALC,0,104);
    const LocalTensor<int64_t> cols64(TPosition::VECCALC,832,400);
    const LocalTensor<int64_t> seeds(TPosition::VECCALC,4032,64);
    const LocalTensor<float> draws(TPosition::VECCALC,4544,256);
    const LocalTensor<int32_t> cols32(TPosition::VECCALC,5568,528);
    const LocalTensor<int64_t> drawQ64(TPosition::VECCALC,7680,256);
    const LocalTensor<int32_t> randHi(TPosition::VECCALC,9728,256);
    const LocalTensor<int32_t> randLo(TPosition::VECCALC,10752,256);
    const LocalTensor<int32_t> wordMask(TPosition::VECCALC,11776,256);
    const LocalTensor<int32_t> linearOffsets(TPosition::VECCALC,12800,256);
    const LocalTensor<int32_t> graphOffsets(TPosition::VECCALC,13824,128);
    const LocalTensor<int32_t> drawOffsets(TPosition::VECCALC,24864,256);
    const LocalTensor<int32_t> tableBegin(TPosition::VECCALC,14592,128);
    const LocalTensor<int32_t> tableEnd(TPosition::VECCALC,15104,128);
    const LocalTensor<int32_t> tableDegree(TPosition::VECCALC,15616,128);
    const LocalTensor<float> tableFloat(TPosition::VECCALC,16128,128);
    const LocalTensor<uint8_t> activeMask(TPosition::VECCALC,16640,32);
    const LocalTensor<int32_t> history(TPosition::VECCALC,16672,320);
    const LocalTensor<int32_t> outOffsets(TPosition::VECCALC,17952,320);
    const LocalTensor<int32_t> output32(TPosition::VECCALC,19232,320);
    const LocalTensor<int64_t> output64(TPosition::VECCALC,20512,320);
    const LocalTensor<int32_t> gatherOffsets(TPosition::VECCALC,23072,64);
    const LocalTensor<int32_t> begin(TPosition::VECCALC,23328,64);
    const LocalTensor<int32_t> degree(TPosition::VECCALC,23584,64);
    const LocalTensor<int32_t> pickHi(TPosition::VECCALC,24352,64);
    const LocalTensor<int32_t> pickLo(TPosition::VECCALC,24608,64);
    GlobalTensor<int64_t> rowG,colG,seedG,outputG;
    GlobalTensor<float> randomG;
    rowG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr),101);
    colG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(col),400);
    seedG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(seed),256);
    randomG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(random),1024);
    outputG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out),1280);
    const uint32_t core=GetBlockIdx();
    DataCopyPad(rows,rowG,DataCopyExtParams{1,808,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
    DataCopy(cols64,colG,400);
    DataCopy(seeds,seedG[core*kLanes],kLanes);
    DataCopy(draws,randomG[core*kLanes*kSteps],kLanes*kSteps);
    SetFlag<HardEvent::MTE2_V>(0);
    #pragma unroll
    for(int32_t pair=0;pair<20;++pair) {
        const int32_t m0=pair*2,m1=pair*2+1;
        const int32_t lane0=m0/5,lane1=m1/5;
        const int32_t step0=m0-lane0*5,step1=m1-lane1*5;
        const uint64_t low=uint64_t((step0*kLanes+lane0)*4);
        const uint64_t high=uint64_t((step1*kLanes+lane1)*4);
        outOffsets.ReinterpretCast<uint64_t>().SetValue(pair,low|(high<<32));
    }
    #pragma unroll
    for(int32_t lane=0;lane<8;++lane) linearOffsets.SetValue(lane,lane);
    Sync<HardEvent::S_V>();
    Duplicate(wordMask,int32_t(65535),256);
    #pragma unroll
    for(int32_t filled=40;filled<int32_t(kWords);filled*=2) {
        Adds(outOffsets[filled],outOffsets,int32_t(filled/5*4),filled);
        PipeBarrier<PIPE_V>();
    }
    #pragma unroll
    for(int32_t filled=8;filled<256;filled*=2) {
        Adds(linearOffsets[filled],linearOffsets,filled,filled);
        PipeBarrier<PIPE_V>();
    }

    Muls(drawOffsets,linearOffsets,int32_t(32),kLanes);
    PipeBarrier<PIPE_V>();
    Adds(drawOffsets[64],drawOffsets,int32_t(8),64);
    PipeBarrier<PIPE_V>();
    Adds(drawOffsets[128],drawOffsets,int32_t(16),128);
    Muls(linearOffsets,linearOffsets,int32_t(8),256);
    PipeBarrier<PIPE_V>();
    Mins(graphOffsets,linearOffsets,int32_t(99*8),128);
    WaitFlag<HardEvent::MTE2_V>(0);
    PipeBarrier<PIPE_V>();
    Gather(history,seeds.ReinterpretCast<int32_t>(),linearOffsets.ReinterpretCast<uint32_t>(),0,kLanes);
    Cast(cols32,cols64,RoundMode::CAST_NONE,400);
    Gather(tableBegin,rows.ReinterpretCast<int32_t>(),graphOffsets.ReinterpretCast<uint32_t>(),0,128);
    Gather(tableEnd,rows.ReinterpretCast<int32_t>(),graphOffsets.ReinterpretCast<uint32_t>(),8,128);
    ShiftRight(cols32[400].ReinterpretCast<uint32_t>(),graphOffsets.ReinterpretCast<uint32_t>(),uint32_t(3),128);

    Mins(draws,draws,0.999999940395355224609375f,256);
    PipeBarrier<PIPE_V>();
    Sub(tableDegree,tableEnd,tableBegin,128);
    Adds(tableEnd,cols32[400],int32_t(400),128);
    Muls(draws,draws,4294967296.0f,256);
    PipeBarrier<PIPE_V>();
    Cast(tableFloat,tableDegree,RoundMode::CAST_NONE,128);
    Cast(drawQ64,draws,RoundMode::CAST_TRUNC,256);
    PipeBarrier<PIPE_V>();
    CompareScalar(activeMask,tableFloat,0.0f,CMPMODE::GT,128);
    Maxs(tableDegree,tableDegree,int32_t(1),128);
    Gather(randLo,drawQ64.ReinterpretCast<int32_t>(),drawOffsets.ReinterpretCast<uint32_t>(),0,256);
    PipeBarrier<PIPE_V>();
    Select(tableBegin.ReinterpretCast<float>(),activeMask,tableBegin.ReinterpretCast<float>(),
           tableEnd.ReinterpretCast<float>(),SELMODE::VSEL_TENSOR_TENSOR_MODE,128);
    ShiftRight(randHi.ReinterpretCast<uint32_t>(),randLo.ReinterpretCast<uint32_t>(),uint32_t(16),256);

    And(randLo.ReinterpretCast<uint16_t>(),randLo.ReinterpretCast<uint16_t>(),
        wordMask.ReinterpretCast<uint16_t>(),512);
    PipeBarrier<PIPE_V>();

    SetMaskNorm();
    SetVectorMask<int32_t,MaskMode::NORMAL>(0,0xffffffffffffffffULL);
    #pragma nounroll
    for(uint32_t step=0;step<kSteps;++step) {
        Muls<int32_t,false>(gatherOffsets,history[step*kLanes],int32_t(4),uint64_t(64),1,{1,1,8,8});
        PipeBarrier<PIPE_V>();
        Gather(begin,tableBegin,gatherOffsets.ReinterpretCast<uint32_t>(),0,kLanes);
        Gather(degree,tableDegree,gatherOffsets.ReinterpretCast<uint32_t>(),0,kLanes);
        PipeBarrier<PIPE_V>();
        Mul<int32_t,false>(pickHi,randHi[step*kLanes],degree,uint64_t(64),1,{1,1,1,8,8,8});
        Mul<int32_t,false>(pickLo,randLo[step*kLanes],degree,uint64_t(64),1,{1,1,1,8,8,8});
        PipeBarrier<PIPE_V>();
        ShiftRight<uint32_t,false>(pickLo.ReinterpretCast<uint32_t>(),pickLo.ReinterpretCast<uint32_t>(),uint32_t(16),uint64_t(64),1,{1,1,8,8});
        PipeBarrier<PIPE_V>();
        Add<int32_t,false>(pickHi,pickHi,pickLo,uint64_t(64),1,{1,1,1,8,8,8});
        PipeBarrier<PIPE_V>();
        ShiftRight<uint32_t,false>(pickHi.ReinterpretCast<uint32_t>(),pickHi.ReinterpretCast<uint32_t>(),uint32_t(16),uint64_t(64),1,{1,1,8,8});
        PipeBarrier<PIPE_V>();
        Add<int32_t,false>(pickHi,pickHi,begin,uint64_t(64),1,{1,1,1,8,8,8});
        PipeBarrier<PIPE_V>();
        Muls<int32_t,false>(gatherOffsets,pickHi,int32_t(4),uint64_t(64),1,{1,1,8,8});
        PipeBarrier<PIPE_V>();
        Gather(history[(step+1)*kLanes],cols32,gatherOffsets.ReinterpretCast<uint32_t>(),0,kLanes);
        PipeBarrier<PIPE_V>();
    }
    Gather(output32,history,outOffsets.ReinterpretCast<uint32_t>(),0,kWords);
    PipeBarrier<PIPE_V>();
    Cast(output64,output32,RoundMode::CAST_NONE,kWords);
    Sync<HardEvent::V_MTE3>();
    DataCopy(outputG[core*kWords],output64,kWords);
    Sync<HardEvent::MTE3_S>();
}
}

namespace RandomWalkFourLarge {
using namespace AscendC;
using namespace RandomWalkRangeConfig;

constexpr uint32_t kLeafEdges = 1056u;

__aicore__ inline uint32_t UniformIndex(uint32_t draw, uint32_t degree) {
    const uint32_t exp = (draw >> 23u) & 255u;
    if (exp < 102u) return 0u;
    if (exp >= 127u) return degree - 1u;
    const uint64_t sig = (draw & 0x7fffffu) | 0x800000u;
    return static_cast<uint32_t>((sig * degree) >> (150u - exp));
}

__aicore__ inline uint64_t ScaleTarget(uint32_t draw, uint64_t total) {
    const uint32_t exp = (draw >> 23u) & 255u;
    if (exp >= 127u) return total - 1u;
    if (exp < 98u) return 0u;
    return ((((draw & 0x7fffffu) | 0x800000u) * total) >> (150u - exp));
}

struct Row { uint32_t begin, end; };

template <typename Rand, uint32_t Plan, CsrStorage Storage, uint32_t GroupWalkers, bool SingleStep>
class Walker {
public:
    __aicore__ inline void Init(GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand,
                                GM_ADDR out, GM_ADDR workspace, const RandomWalkTilingData &data) {
        data_ = data;
        pipe_.InitBuffer(edgeTileBuf_, 32768u);
        edgeTile_ = edgeTileBuf_.Get<int64_t>();
        pipe_.InitBuffer(vecBuf_, 32768u);
        vec_ = vecBuf_.Get<uint8_t>();
        pipe_.InitBuffer(memberBuf_, data.membershipWords * sizeof(uint32_t));
        local_ = memberBuf_.Get<uint32_t>();
        const uint32_t traceAlignedBytes = ((data.steps + 1u) * sizeof(int64_t) + 31u) & ~31u;
        pipe_.InitBuffer(traceBuf_, traceAlignedBytes + 64u);
        traceAlignedBytes_ = traceAlignedBytes;

        rows_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr), data.rows);
        cols_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(col), data.edges);
        seeds_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(seed), data.walkers);
        draws_.SetGlobalBuffer(reinterpret_cast<__gm__ Rand*>(rand), data.walkers * data.steps);
        out_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out), data.walkers * (data.steps + 1u));

        const uint32_t nodes = data.rows - 1u;
        nodesPadded_ = ((nodes + 127u) / 128u) * 128u;
        bitmapBytes_ = (((nodes + 7u) / 8u) + 31u) & ~31u;
        leaves_ = (data.edges + kLeafEdges - 1u) / kLeafEdges;
        l1Count_ = (leaves_ + 7u) / 8u;
        l2Count_ = (l1Count_ + 3u) / 4u;
        const uint32_t totalSlots = leaves_ + l1Count_ + l2Count_;
        const uint32_t cols32Elems = (data.edges + 15u) & ~15u;
        const uint32_t cols32Bytes = (cols32Elems * 4u + 31u) & ~31u;

        auto* base = reinterpret_cast<__gm__ uint8_t*>(GetUserWorkspace(workspace));
        index_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(base),
                               uint64_t(totalSlots) * bitmapBytes_ / 2u);
        gmCols32_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(base + uint64_t(totalSlots) * bitmapBytes_),
                                  cols32Elems);
        control_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(base + uint64_t(totalSlots) * bitmapBytes_ + cols32Bytes),
                                 64u);
        wsActive_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(base + uint64_t(totalSlots) * bitmapBytes_ + cols32Bytes + 256u),
                                  320u);

        const uint32_t tiles = (data.edges + 4095u) / 4096u;
        pipe_.InitBuffer(blockMassBuf_, tiles * 32u * sizeof(half));
        blockMass_ = blockMassBuf_.Get<half>();
        pipe_.InitBuffer(tileMassBuf_, ((tiles * sizeof(uint32_t)) + 31u) & ~31u);
        tileMass_ = tileMassBuf_.Get<uint32_t>();
    }

    __aicore__ inline void Process() {
        const uint32_t totalActive = CheckRowsAndStep0();
        if (totalActive == 0u) return;

        if (!shortGraph_) {
            PrepareIndex();
        } else if (myCount_ > 0u) {
            SetFlag<HardEvent::S_V>(1); WaitFlag<HardEvent::S_V>(1);
            Duplicate(local_.ReinterpretCast<uint16_t>(), uint16_t(0), nodesPadded_);
            SetFlag<HardEvent::V_S>(1); WaitFlag<HardEvent::V_S>(1);
        }

        const uint32_t width = data_.steps + 1u;
        const auto trace = traceBuf_.Get<int64_t>();
        for (uint32_t j = 0u; j < myCount_; ++j) {
            const uint64_t key = myKeys_[j];
            const uint32_t walker = static_cast<uint32_t>(key & 1023u);
            const int64_t node1 = static_cast<int64_t>((key >> 10u) & 65535u);
            const int64_t prev0 = static_cast<int64_t>((key >> 26u) & 65535u);
            WalkFromStep1(walker, prev0, node1, trace);
            SetFlag<HardEvent::S_MTE3>(0);
            WaitFlag<HardEvent::S_MTE3>(0);
            DataCopyPad(out_[walker * width], trace, DataCopyExtParams{1u, width * 8u, 0u, 0u, 0u});
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);
        }
    }

private:
    __aicore__ inline bool ValidNode(int64_t node) const {
        return static_cast<uint64_t>(node) < data_.rows - 1u;
    }

    __aicore__ inline Row Neighbors(int64_t node) const {
        if (!ValidNode(node)) return {0u, 0u};
        const uint32_t n = static_cast<uint32_t>(node);
        const uint64_t begin = static_cast<uint64_t>(rows_.GetValue(n));
        const uint64_t end = static_cast<uint64_t>(rows_.GetValue(n + 1u));
        if (begin >= end || end > data_.edges) return {0u, 0u};
        return {static_cast<uint32_t>(begin), static_cast<uint32_t>(end)};
    }

    __aicore__ inline uint32_t CheckRowsAndStep0() {
        const uint32_t n = data_.rows - 1u, core = GetBlockIdx(), cores = GetBlockNum();
        const uint32_t first = (n * core) / cores, end = (n * (core + 1u)) / cores, count = end - first;
        SetFlag<HardEvent::S_MTE2>(1); WaitFlag<HardEvent::S_MTE2>(1);
        DataCopyPad(edgeTile_, rows_[first], DataCopyExtParams{1u, (count + 1u) * 8u, 0u, 0u, 0u},
                    DataCopyPadExtParams<int64_t>{false, 0u, 0u, 0});
        SetFlag<HardEvent::MTE2_S>(1); WaitFlag<HardEvent::MTE2_S>(1);
        const auto* rPtr = reinterpret_cast<const __ubuf__ int64_t*>(edgeTile_.GetPhyAddr());
        uint32_t hasLongRow = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            if (rPtr[i + 1u] - rPtr[i] > 64) { hasLongRow = 1u; break; }
        }

        const uint32_t wBase = data_.groupsPerCore, wExtra = data_.extraGroupCores;
        const uint32_t wBegin = core * wBase + (core < wExtra ? core : wExtra);
        const uint32_t wEnd = wBegin + wBase + (core < wExtra);
        const uint32_t steps = data_.steps, width = steps + 1u;
        const auto trace = traceBuf_.Get<int64_t>();
        auto* activeOut = reinterpret_cast<__ubuf__ uint64_t*>(vec_.GetPhyAddr());
        uint32_t localActive = 0u;

        for (uint32_t w = wBegin; w < wEnd; ++w) {
            const int64_t seedNode = seeds_.GetValue(w);
            const Row row0 = Neighbors(seedNode);
            if (row0.begin == row0.end) {
                for (uint32_t s = 0u; s <= steps; ++s) trace.SetValue(s, seedNode);
                SetFlag<HardEvent::S_MTE3>(0); WaitFlag<HardEvent::S_MTE3>(0);
                DataCopyPad(out_[w * width], trace, DataCopyExtParams{1u, width * 8u, 0u, 0u, 0u});
                SetFlag<HardEvent::MTE3_S>(0); WaitFlag<HardEvent::MTE3_S>(0);
                continue;
            }
            uint32_t edge0 = row0.begin;
            if (row0.end - row0.begin > 1u) {
                const float draw = static_cast<float>(draws_.GetValue(w * steps));
                union { float f; uint32_t u; } bits;
                bits.f = draw;
                edge0 = row0.begin + UniformIndex(bits.u, row0.end - row0.begin);
            }
            const int64_t node1 = cols_.GetValue(edge0);
            const Row row1 = (steps > 1u) ? Neighbors(node1) : Row{0u, 0u};
            if (row1.begin == row1.end) {
                trace.SetValue(0, seedNode);
                for (uint32_t s = 1u; s <= steps; ++s) trace.SetValue(s, node1);
                SetFlag<HardEvent::S_MTE3>(0); WaitFlag<HardEvent::S_MTE3>(0);
                DataCopyPad(out_[w * width], trace, DataCopyExtParams{1u, width * 8u, 0u, 0u, 0u});
                SetFlag<HardEvent::MTE3_S>(0); WaitFlag<HardEvent::MTE3_S>(0);
            } else {
                activeOut[localActive++] = static_cast<uint64_t>(w) |
                                           (static_cast<uint64_t>(node1) << 10u) |
                                           (static_cast<uint64_t>(seedNode) << 26u);
            }
        }

        if (localActive > 0u) {
            SetFlag<HardEvent::S_MTE3>(1); WaitFlag<HardEvent::S_MTE3>(1);
            DataCopyPad(wsActive_[core * 8u], vec_.ReinterpretCast<uint64_t>(),
                        DataCopyExtParams{1u, localActive * 8u, 0u, 0u, 0u});
            SetFlag<HardEvent::MTE3_S>(1); WaitFlag<HardEvent::MTE3_S>(1);
        }
        edgeTile_.ReinterpretCast<uint32_t>().SetValue(0, (hasLongRow << 16u) | localActive);
        SetFlag<HardEvent::S_MTE3>(1); WaitFlag<HardEvent::S_MTE3>(1);
        DataCopyPad(control_[core], edgeTile_.ReinterpretCast<uint32_t>(), DataCopyExtParams{1u, 4u, 0u, 0u, 0u});
        SetFlag<HardEvent::MTE3_S>(1); WaitFlag<HardEvent::MTE3_S>(1);
        SyncAll<true>();

        DataCopy(edgeTile_.ReinterpretCast<uint32_t>(), control_, 64u);
        DataCopy(edgeTile_[64u].ReinterpretCast<uint64_t>(), wsActive_, 320u);
        SetFlag<HardEvent::MTE2_S>(1); WaitFlag<HardEvent::MTE2_S>(1);
        shortGraph_ = true;
        uint32_t totalActive = 0u;
        myCount_ = 0u;
        const auto* flags = reinterpret_cast<const __ubuf__ uint32_t*>(edgeTile_.GetPhyAddr());
        const auto* allKeys = reinterpret_cast<const __ubuf__ uint64_t*>(edgeTile_[64u].GetPhyAddr());
        for (uint32_t c = 0u; c < cores; ++c) {
            const uint32_t v = flags[c];
            if (v >> 16u) shortGraph_ = false;
            const uint32_t cnt = v & 0xffffu;
            for (uint32_t j = 0u; j < cnt; ++j, ++totalActive) {
                if ((totalActive % cores) == core) {
                    myKeys_[myCount_++] = allKeys[c * 8u + j];
                }
            }
        }
        return totalActive;
    }

    __aicore__ inline void PrepareIndex() {
        const uint32_t core = GetBlockIdx(), cores = GetBlockNum();
        SetFlag<HardEvent::S_V>(1); WaitFlag<HardEvent::S_V>(1);
        Duplicate(local_.ReinterpretCast<half>(), static_cast<half>(0), nodesPadded_);
        SetFlag<HardEvent::V_S>(1); WaitFlag<HardEvent::V_S>(1);

        auto* tagsBase = reinterpret_cast<__ubuf__ uint8_t*>(local_.GetPhyAddr());
        auto tileIn0 = edgeTile_;
        auto tileIn1 = edgeTile_[2048u];
        auto leafOut0 = vec_.ReinterpretCast<uint16_t>();
        auto leafOut1 = vec_[8192u].ReinterpretCast<uint16_t>();
        auto off0 = vec_[16384u].ReinterpretCast<uint32_t>();
        auto off1 = vec_[24576u].ReinterpretCast<uint32_t>();

        const uint32_t words16 = bitmapBytes_ / 2u;
        if (core < leaves_) {
            const uint32_t first0 = core * kLeafEdges;
            const uint32_t cnt0 = data_.edges - first0 < kLeafEdges ? data_.edges - first0 : kLeafEdges;
            SetFlag<HardEvent::S_MTE2>(0); WaitFlag<HardEvent::S_MTE2>(0);
            DataCopyPad(tileIn0, cols_[first0], DataCopyExtParams{1u, cnt0 * 8u, 0u, 0u, 0u},
                        DataCopyPadExtParams<int64_t>{false, 0u, 0u, 0});
            SetFlag<HardEvent::MTE2_V>(0);

            bool mte3Busy[2] = {false, false};
            bool mte2Busy[2] = {false, false};
            uint32_t idx = 0u;
            for (uint32_t tile = core; tile < leaves_; tile += cores, ++idx) {
                const uint32_t b = idx & 1u, nb = b ^ 1u;
                const uint32_t nextTile = tile + cores;
                if (nextTile < leaves_) {
                    if (mte2Busy[nb]) { WaitFlag<HardEvent::V_MTE2>(nb); mte2Busy[nb] = false; }
                    const uint32_t nf = nextTile * kLeafEdges;
                    const uint32_t nc = data_.edges - nf < kLeafEdges ? data_.edges - nf : kLeafEdges;
                    DataCopyPad(nb ? tileIn1 : tileIn0, cols_[nf], DataCopyExtParams{1u, nc * 8u, 0u, 0u, 0u},
                                DataCopyPadExtParams<int64_t>{false, 0u, 0u, 0});
                    SetFlag<HardEvent::MTE2_V>(nb);
                }

                const uint32_t first = tile * kLeafEdges;
                const uint32_t count = data_.edges - first < kLeafEdges ? data_.edges - first : kLeafEdges;
                const uint32_t padded = (count + 15u) & ~15u;
                auto curIn = b ? tileIn1 : tileIn0;
                auto curOff = b ? off1 : off0;
                auto curLeaf = b ? leafOut1 : leafOut0;
                auto curLeafU8 = b ? vec_[8192u] : vec_;

                if (mte3Busy[b]) {
                    WaitFlag<HardEvent::MTE3_V>(b);
                    mte3Busy[b] = false;
                }
                WaitFlag<HardEvent::MTE2_V>(b);
                uint64_t unused = 0u;
                GatherMask(curOff, curIn.ReinterpretCast<uint32_t>(), uint8_t(1), true, padded * 2u,
                           GatherMaskParams{1u, 1u, 8u, 0u}, unused);
                SetFlag<HardEvent::V_MTE2>(b);
                mte2Busy[b] = true;
                PipeBarrier<PIPE_V>();
                ShiftLeft(curOff, curOff, uint32_t(1u), padded);
                SetFlag<HardEvent::V_MTE3>(b); WaitFlag<HardEvent::V_MTE3>(b);
                DataCopy(gmCols32_[first], curOff, padded);
                SetFlag<HardEvent::V_S>(b); WaitFlag<HardEvent::V_S>(b);

                const auto* offPtr = reinterpret_cast<const __ubuf__ uint32_t*>(curOff.GetPhyAddr());
                const half mark = static_cast<half>(static_cast<int32_t>(tile + 1u));
                uint32_t i = 0u;
                for (; i + 8u <= count; i += 8u) {
                    const uint32_t o0 = offPtr[i], o1 = offPtr[i + 1u], o2 = offPtr[i + 2u], o3 = offPtr[i + 3u];
                    const uint32_t o4 = offPtr[i + 4u], o5 = offPtr[i + 5u], o6 = offPtr[i + 6u], o7 = offPtr[i + 7u];
                    *reinterpret_cast<__ubuf__ half*>(tagsBase + o0) = mark;
                    *reinterpret_cast<__ubuf__ half*>(tagsBase + o1) = mark;
                    *reinterpret_cast<__ubuf__ half*>(tagsBase + o2) = mark;
                    *reinterpret_cast<__ubuf__ half*>(tagsBase + o3) = mark;
                    *reinterpret_cast<__ubuf__ half*>(tagsBase + o4) = mark;
                    *reinterpret_cast<__ubuf__ half*>(tagsBase + o5) = mark;
                    *reinterpret_cast<__ubuf__ half*>(tagsBase + o6) = mark;
                    *reinterpret_cast<__ubuf__ half*>(tagsBase + o7) = mark;
                }
                for (; i < count; ++i) *reinterpret_cast<__ubuf__ half*>(tagsBase + offPtr[i]) = mark;

                SetFlag<HardEvent::S_V>(b); WaitFlag<HardEvent::S_V>(b);
                for (uint32_t node = 0u; node < nodesPadded_; node += 16384u) {
                    const uint32_t size = nodesPadded_ - node < 16384u ? nodesPadded_ - node : 16384u;
                    CompareScalar(curLeafU8[node / 8u], local_.ReinterpretCast<half>()[node], mark, CMPMODE::EQ, size);
                }
                SetFlag<HardEvent::V_MTE3>(2u + b); WaitFlag<HardEvent::V_MTE3>(2u + b);
                DataCopy(index_[uint64_t(tile) * words16], curLeaf, words16);
                SetFlag<HardEvent::MTE3_V>(b);
                mte3Busy[b] = true;
            }
            if (mte2Busy[0]) WaitFlag<HardEvent::V_MTE2>(0);
            if (mte2Busy[1]) WaitFlag<HardEvent::V_MTE2>(1);
            if (mte3Busy[0]) WaitFlag<HardEvent::MTE3_V>(0);
            if (mte3Busy[1]) WaitFlag<HardEvent::MTE3_V>(1);
        }
        SyncAll<true>();

        auto acc = vec_.ReinterpretCast<uint16_t>();
        auto temp0 = vec_[8192u].ReinterpretCast<uint16_t>();
        auto temp1 = vec_[16384u].ReinterpretCast<uint16_t>();
        for (uint32_t group = core; group < l1Count_; group += cores) {
            const uint32_t startLeaf = group * 8u;
            const uint32_t endLeaf = startLeaf + 8u < leaves_ ? startLeaf + 8u : leaves_;
            OrIndexRange(acc, temp0, temp1, startLeaf, endLeaf, words16);
            SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1);
            DataCopy(index_[uint64_t(leaves_ + group) * words16], acc, words16);
            SetFlag<HardEvent::MTE3_V>(1); WaitFlag<HardEvent::MTE3_V>(1);
        }
        SyncAll<true>();

        for (uint32_t g2 = core; g2 < l2Count_; g2 += cores) {
            const uint32_t sL1 = leaves_ + g2 * 4u;
            const uint32_t eL1 = leaves_ + ((g2 + 1u) * 4u < l1Count_ ? (g2 + 1u) * 4u : l1Count_);
            OrIndexRange(acc, temp0, temp1, sL1, eL1, words16);
            SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1);
            DataCopy(index_[uint64_t(leaves_ + l1Count_ + g2) * words16], acc, words16);
            SetFlag<HardEvent::MTE3_V>(1); WaitFlag<HardEvent::MTE3_V>(1);
        }
        SyncAll<true>();
    }

    __aicore__ inline void OrIndexRange(const LocalTensor<uint16_t>& acc,
                                        const LocalTensor<uint16_t>& temp0,
                                        const LocalTensor<uint16_t>& temp1,
                                        uint32_t startSlot, uint32_t endSlot, uint32_t words16) {
        Duplicate(acc, uint16_t(0), words16);
        PipeBarrier<PIPE_V>();
        DataCopy(temp0, index_[uint64_t(startSlot) * words16], words16);
        SetFlag<HardEvent::MTE2_V>(0);
        bool busy[2] = {false, false};
        for (uint32_t k = startSlot, idx = 0u; k < endSlot; ++k, ++idx) {
            const uint32_t b = idx & 1u, nb = b ^ 1u;
            if (k + 1u < endSlot) {
                if (busy[nb]) { WaitFlag<HardEvent::V_MTE2>(nb); busy[nb] = false; }
                DataCopy(nb ? temp1 : temp0, index_[uint64_t(k + 1u) * words16], words16);
                SetFlag<HardEvent::MTE2_V>(nb);
            }
            WaitFlag<HardEvent::MTE2_V>(b);
            Or(acc, acc, b ? temp1 : temp0, words16);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(b);
            busy[b] = true;
        }
        if (busy[0]) WaitFlag<HardEvent::V_MTE2>(0);
        if (busy[1]) WaitFlag<HardEvent::V_MTE2>(1);
    }

    __aicore__ inline void ExpandFlags() {
        SetFlag<HardEvent::S_V>(1); WaitFlag<HardEvent::S_V>(1);
        auto twos = vec_[25600u].ReinterpretCast<half>();
        Duplicate(twos, static_cast<half>(2), 128u);
        PipeBarrier<PIPE_V>();
        for (uint32_t first = 0u; first < nodesPadded_; first += 32512u) {
            const uint32_t count = nodesPadded_ - first < 32512u ? nodesPadded_ - first : 32512u;
            Select(local_.ReinterpretCast<half>()[first], vec_[first / 8u], twos, static_cast<half>(1),
                   SELMODE::VSEL_TENSOR_SCALAR_MODE, uint64_t(128u), uint8_t(count / 128u),
                   BinaryRepeatParams{1u, 1u, 1u, 8u, 0u, 0u});
        }
        SetFlag<HardEvent::V_S>(1); WaitFlag<HardEvent::V_S>(1);
    }

    __aicore__ inline void MarkMissingBoundary(uint32_t begin, uint32_t end) {
        if (begin >= end) return;
        const uint32_t count = end - begin;
        const uint32_t padded = (count + 127u) & ~127u;
        auto offsets = edgeTileBuf_.Get<uint32_t>();
        SetFlag<HardEvent::S_V>(1); WaitFlag<HardEvent::S_V>(1);
        if (padded > count) {
            Duplicate(offsets[count & ~7u], uint32_t(0u), padded - (count & ~7u));
            SetFlag<HardEvent::V_MTE2>(1); WaitFlag<HardEvent::V_MTE2>(1);
        }
        DataCopyPad(offsets, gmCols32_[begin], DataCopyExtParams{1u, count * 4u, 0u, 0u, 0u},
                    DataCopyPadExtParams<uint32_t>{false, 0u, 0u, 0u});
        SetFlag<HardEvent::MTE2_V>(1); WaitFlag<HardEvent::MTE2_V>(1);

        auto flags = vec_.ReinterpretCast<half>();
        auto selection = vec_[4096u];
        auto compact = vec_[4608u].ReinterpretCast<uint32_t>();
        Gather(flags, local_.ReinterpretCast<half>(), offsets, 0u, padded);
        PipeBarrier<PIPE_V>();
        CompareScalar(selection, flags, static_cast<half>(1), CMPMODE::EQ, padded);
        PipeBarrier<PIPE_V>();
        uint64_t selected = 0u;
        GatherMask(compact, offsets, selection.ReinterpretCast<uint32_t>(), true, count,
                   GatherMaskParams{1u, 1u, 8u, 0u}, selected);
        SetFlag<HardEvent::V_S>(1); WaitFlag<HardEvent::V_S>(1);
        if (selected == 0u) return;

        const auto* ids = reinterpret_cast<const __ubuf__ uint32_t*>(compact.GetPhyAddr());
        auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(local_.GetPhyAddr());
        const half mark = static_cast<half>(2);
        uint32_t i = 0u;
        for (; i + 8u <= selected; i += 8u) {
            const uint32_t a = ids[i], b = ids[i + 1u], c = ids[i + 2u], d = ids[i + 3u];
            const uint32_t e = ids[i + 4u], f = ids[i + 5u], g = ids[i + 6u], h = ids[i + 7u];
            *reinterpret_cast<__ubuf__ half*>(dst + a) = mark;
            *reinterpret_cast<__ubuf__ half*>(dst + b) = mark;
            *reinterpret_cast<__ubuf__ half*>(dst + c) = mark;
            *reinterpret_cast<__ubuf__ half*>(dst + d) = mark;
            *reinterpret_cast<__ubuf__ half*>(dst + e) = mark;
            *reinterpret_cast<__ubuf__ half*>(dst + f) = mark;
            *reinterpret_cast<__ubuf__ half*>(dst + g) = mark;
            *reinterpret_cast<__ubuf__ half*>(dst + h) = mark;
        }
        for (; i < selected; ++i) *reinterpret_cast<__ubuf__ half*>(dst + ids[i]) = mark;
    }

    __aicore__ inline void BuildFlags(Row row) {
        const uint32_t firstFull = (row.begin + kLeafEdges - 1u) / kLeafEdges;
        const uint32_t pastFull = row.end / kLeafEdges;
        if (firstFull >= pastFull) {
            SetFlag<HardEvent::S_V>(1); WaitFlag<HardEvent::S_V>(1);
            Duplicate(local_.ReinterpretCast<half>(), static_cast<half>(1), nodesPadded_);
            const uint32_t count = row.end - row.begin;
            if (count > 0u) {
                auto offsets = edgeTileBuf_.Get<uint32_t>();
                SetFlag<HardEvent::S_MTE2>(1); WaitFlag<HardEvent::S_MTE2>(1);
                DataCopyPad(offsets, gmCols32_[row.begin], DataCopyExtParams{1u, count * 4u, 0u, 0u, 0u},
                            DataCopyPadExtParams<uint32_t>{false, 0u, 0u, 0u});
                SetFlag<HardEvent::MTE2_S>(1); WaitFlag<HardEvent::MTE2_S>(1);
                SetFlag<HardEvent::V_S>(1); WaitFlag<HardEvent::V_S>(1);
                const auto* ids = reinterpret_cast<const __ubuf__ uint32_t*>(offsets.GetPhyAddr());
                auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(local_.GetPhyAddr());
                const half mark = static_cast<half>(2);
                uint32_t i = 0u;
                for (; i + 8u <= count; i += 8u) {
                    const uint32_t a = ids[i], b = ids[i + 1u], c = ids[i + 2u], d = ids[i + 3u];
                    const uint32_t e = ids[i + 4u], f = ids[i + 5u], g = ids[i + 6u], h = ids[i + 7u];
                    *reinterpret_cast<__ubuf__ half*>(dst + a) = mark;
                    *reinterpret_cast<__ubuf__ half*>(dst + b) = mark;
                    *reinterpret_cast<__ubuf__ half*>(dst + c) = mark;
                    *reinterpret_cast<__ubuf__ half*>(dst + d) = mark;
                    *reinterpret_cast<__ubuf__ half*>(dst + e) = mark;
                    *reinterpret_cast<__ubuf__ half*>(dst + f) = mark;
                    *reinterpret_cast<__ubuf__ half*>(dst + g) = mark;
                    *reinterpret_cast<__ubuf__ half*>(dst + h) = mark;
                }
                for (; i < count; ++i) *reinterpret_cast<__ubuf__ half*>(dst + ids[i]) = mark;
            } else {
                SetFlag<HardEvent::V_S>(1); WaitFlag<HardEvent::V_S>(1);
            }
            return;
        }

        uint32_t slotList[48];
        uint32_t nSlots = 0u;
        for (uint32_t t = firstFull; t < pastFull;) {
            if ((t & 31u) == 0u && t + 32u <= pastFull) {
                slotList[nSlots++] = leaves_ + l1Count_ + (t >> 5u);
                t += 32u;
            } else if ((t & 7u) == 0u && t + 8u <= pastFull) {
                slotList[nSlots++] = leaves_ + (t >> 3u);
                t += 8u;
            } else {
                slotList[nSlots++] = t++;
            }
        }
        const uint32_t words16 = bitmapBytes_ / 2u;
        auto acc = vec_.ReinterpretCast<uint16_t>();
        auto temp0 = vec_[8192u].ReinterpretCast<uint16_t>();
        auto temp1 = vec_[16384u].ReinterpretCast<uint16_t>();
        SetFlag<HardEvent::S_V>(1); WaitFlag<HardEvent::S_V>(1);
        Duplicate(acc, uint16_t(0), words16);
        PipeBarrier<PIPE_V>();
        DataCopy(temp0, index_[uint64_t(slotList[0]) * words16], words16);
        SetFlag<HardEvent::MTE2_V>(0);
        bool busy[2] = {false, false};
        for (uint32_t idx = 0u; idx < nSlots; ++idx) {
            const uint32_t b = idx & 1u, nb = b ^ 1u;
            if (idx + 1u < nSlots) {
                if (busy[nb]) { WaitFlag<HardEvent::V_MTE2>(nb); busy[nb] = false; }
                DataCopy(nb ? temp1 : temp0, index_[uint64_t(slotList[idx + 1u]) * words16], words16);
                SetFlag<HardEvent::MTE2_V>(nb);
            }
            WaitFlag<HardEvent::MTE2_V>(b);
            Or(acc, acc, b ? temp1 : temp0, words16);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(b);
            busy[b] = true;
        }
        if (busy[0]) WaitFlag<HardEvent::V_MTE2>(0);
        if (busy[1]) WaitFlag<HardEvent::V_MTE2>(1);
        ExpandFlags();
        MarkMissingBoundary(row.begin, firstFull * kLeafEdges);
        MarkMissingBoundary(pastFull * kLeafEdges, row.end);
    }

    __aicore__ inline uint32_t HalfBitsToMass(uint16_t bits) const {
        if (bits == uint16_t(0x4400u)) return 4u;
        if (bits == uint16_t(0x4000u)) return 2u;
        return 1u;
    }

    __aicore__ inline uint32_t ShortBothBiasedEdge(Row row, Row prior, int64_t prev, uint32_t draw) {
        const uint32_t cCount = row.end - row.begin;
        const uint32_t pCount = prior.end - prior.begin;
        SetFlag<HardEvent::S_MTE2>(2); WaitFlag<HardEvent::S_MTE2>(2);
        DataCopyPad(edgeTile_, cols_[row.begin], DataCopyExtParams{1u, cCount * 8u, 0u, 0u, 0u},
                    DataCopyPadExtParams<int64_t>{false, 0u, 0u, 0});
        const bool needPrior = (pCount > 0u) && (!shortGraph_ || marked_ != prev);
        if (needPrior) {
            DataCopyPad(edgeTile_[64u], cols_[prior.begin], DataCopyExtParams{1u, pCount * 8u, 0u, 0u, 0u},
                        DataCopyPadExtParams<int64_t>{false, 0u, 0u, 0});
        }
        SetFlag<HardEvent::MTE2_S>(2); WaitFlag<HardEvent::MTE2_S>(2);
        const auto* curCols = reinterpret_cast<const __ubuf__ int64_t*>(edgeTile_.GetPhyAddr());
        const auto* preCols = curCols + 64u;
        uint8_t masses[64];
        uint64_t total = 0u;
        if (shortGraph_) {
            auto* tags = reinterpret_cast<__ubuf__ uint16_t*>(local_.GetPhyAddr());
            const uint32_t nodes = data_.rows - 1u;
            if (marked_ != prev) {
                ++shortGen_;
                const uint16_t tag = shortGen_;
                for (uint32_t j = 0u; j < pCount; ++j) {
                    const int64_t u = preCols[j];
                    if (static_cast<uint64_t>(u) < nodes) tags[u] = tag;
                }
                marked_ = prev;
            }
            const uint16_t tag = shortGen_;
            for (uint32_t i = 0u; i < cCount; ++i) {
                const int64_t v = curCols[i];
                uint8_t m = 1u;
                if (v == prev) m = 4u;
                else if (static_cast<uint64_t>(v) < nodes && tags[v] == tag) m = 2u;
                masses[i] = m;
                total += m;
            }
        } else {
            for (uint32_t i = 0u; i < cCount; ++i) {
                const int64_t v = curCols[i];
                uint8_t m = 1u;
                if (v == prev) {
                    m = 4u;
                } else {
                    for (uint32_t j = 0u; j < pCount; ++j) {
                        if (preCols[j] == v) { m = 2u; break; }
                    }
                }
                masses[i] = m;
                total += m;
            }
        }
        const uint64_t target = ScaleTarget(draw, total);
        uint64_t prefix = 0u;
        for (uint32_t i = 0u; i < cCount; ++i) {
            prefix += masses[i];
            if (prefix > target) return row.begin + i;
        }
        return row.end - 1u;
    }

    __aicore__ inline uint32_t BiasedEdge(Row row, Row prior, int64_t prev, uint32_t draw) {
        const uint32_t cCount = row.end - row.begin;
        const uint32_t pCount = prior.end - prior.begin;
        const bool contained = prior.begin <= row.begin && row.end <= prior.end;
        if (cCount <= 64u && (shortGraph_ || (!contained && marked_ != prev && pCount <= 64u))) {
            return ShortBothBiasedEdge(row, prior, prev, draw);
        }
        if (!contained && marked_ != prev) {
            BuildFlags(prior);
            marked_ = prev;
        }
        if (!contained) {
            local_.ReinterpretCast<half>().SetValue(static_cast<uint32_t>(prev), static_cast<half>(4));
        }
        if (cCount <= 64u) {
            auto offsets = edgeTileBuf_.Get<uint32_t>();
            SetFlag<HardEvent::S_MTE2>(2); WaitFlag<HardEvent::S_MTE2>(2);
            DataCopyPad(offsets, gmCols32_[row.begin], DataCopyExtParams{1u, cCount * 4u, 0u, 0u, 0u},
                        DataCopyPadExtParams<uint32_t>{false, 0u, 0u, 0u});
            SetFlag<HardEvent::MTE2_S>(2); WaitFlag<HardEvent::MTE2_S>(2);
            const auto* offPtr = reinterpret_cast<const __ubuf__ uint32_t*>(offsets.GetPhyAddr());
            const auto* flagBits = reinterpret_cast<const __ubuf__ uint16_t*>(local_.GetPhyAddr());
            const uint32_t prevOff = static_cast<uint32_t>(prev) * 2u;
            uint64_t total = 0u;
            for (uint32_t i = 0u; i < cCount; ++i) {
                const uint32_t off = offPtr[i];
                total += contained ? (off == prevOff ? 4u : 2u) : HalfBitsToMass(flagBits[off >> 1u]);
            }
            const uint64_t target = ScaleTarget(draw, total);
            uint64_t prefix = 0u;
            for (uint32_t i = 0u; i < cCount; ++i) {
                const uint32_t off = offPtr[i];
                prefix += contained ? (off == prevOff ? 4u : 2u) : HalfBitsToMass(flagBits[off >> 1u]);
                if (prefix > target) return row.begin + i;
            }
            return row.end - 1u;
        }
        return CachedBiasedEdge(row, prior, prev, draw, contained);
    }

    __aicore__ inline uint32_t CachedBiasedEdge(Row row, Row prior, int64_t prev, uint32_t draw, bool contained) {
        const uint32_t totalLen = row.end - row.begin;
        const uint32_t numTiles = (totalLen + 4095u) / 4096u;
        const uint32_t prevOff = static_cast<uint32_t>(prev) * 2u;

        auto tile0 = edgeTileBuf_.Get<uint32_t>();
        auto tile1 = edgeTileBuf_.Get<uint32_t>()[4096u];
        auto weights = vec_.ReinterpretCast<half>();
        auto backMask = vec_[8192u];
        auto fours = vec_[8704u].ReinterpretCast<half>();
        auto f32BlockMass = vec_[9216u].ReinterpretCast<float>();
        auto tileSumVec = vec_[19456u].ReinterpretCast<float>();
        const auto* flagBits = reinterpret_cast<const __ubuf__ uint16_t*>(local_.GetPhyAddr());
        auto* tileMassPtr = reinterpret_cast<__ubuf__ uint32_t*>(tileMass_.GetPhyAddr());

        SetFlag<HardEvent::S_V>(2); WaitFlag<HardEvent::S_V>(2);
        Duplicate(fours, static_cast<half>(4), 128u);
        if ((totalLen & 4095u) != 0u) {
            Duplicate(blockMass_[(numTiles - 1u) * 32u], static_cast<half>(0), 32u);
        }
        SetFlag<HardEvent::S_MTE2>(0); WaitFlag<HardEvent::S_MTE2>(0);
        SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);

        const uint32_t c0 = totalLen < 4096u ? totalLen : 4096u;
        DataCopyPad(tile0, gmCols32_[row.begin], DataCopyExtParams{1u, c0 * 4u, 0u, 0u, 0u},
                    DataCopyPadExtParams<uint32_t>{false, 0u, 0u, 0u});
        SetFlag<HardEvent::MTE2_V>(0);
        if (numTiles == 1u && (c0 & 127u) != 0u) SetFlag<HardEvent::MTE2_S>(0);

        bool busy[2] = {false, false};
        uint32_t tailMass = 0u;

        for (uint32_t t = 0u; t < numTiles; ++t) {
            const uint32_t b = t & 1u, nb = b ^ 1u;
            const uint32_t first = row.begin + t * 4096u;
            const uint32_t count = row.end - first < 4096u ? row.end - first : 4096u;
            if (t + 1u < numTiles) {
                const uint32_t nextFirst = first + 4096u;
                const uint32_t nextCount = row.end - nextFirst < 4096u ? row.end - nextFirst : 4096u;
                if (busy[nb]) {
                    WaitFlag<HardEvent::V_MTE2>(nb);
                    busy[nb] = false;
                }
                DataCopyPad(nb ? tile1 : tile0, gmCols32_[nextFirst],
                            DataCopyExtParams{1u, nextCount * 4u, 0u, 0u, 0u},
                            DataCopyPadExtParams<uint32_t>{false, 0u, 0u, 0u});
                SetFlag<HardEvent::MTE2_V>(nb);
                if (t + 2u == numTiles && (nextCount & 127u) != 0u) SetFlag<HardEvent::MTE2_S>(nb);
            }

            WaitFlag<HardEvent::MTE2_V>(b);
            auto curTile = b ? tile1 : tile0;
            const uint32_t blocks128 = count / 128u;
            const uint32_t vecCount = blocks128 * 128u;
            if (blocks128 > 0u) {
                const bool tileContained = contained || (prior.begin <= first && first + vecCount <= prior.end);
                if (tileContained) {
                    CompareScalar(backMask, curTile.ReinterpretCast<int32_t>(),
                                  static_cast<int32_t>(prevOff), CMPMODE::EQ, vecCount);
                    PipeBarrier<PIPE_V>();
                    Select(weights, backMask, fours, static_cast<half>(2),
                           SELMODE::VSEL_TENSOR_SCALAR_MODE, uint64_t(128u), uint8_t(blocks128),
                           BinaryRepeatParams{1u, 1u, 1u, 8u, 0u, 0u});
                } else {
                    Gather(weights, local_.ReinterpretCast<half>(), curTile, 0u, vecCount);
                }
                PipeBarrier<PIPE_V>();
                WholeReduceSum(blockMass_[t * 32u], weights, 128u, blocks128, 1u, 1u, 8u);
            }
            if (vecCount < count) {
                WaitFlag<HardEvent::MTE2_S>(b);
                const auto* offPtr = reinterpret_cast<const __ubuf__ uint32_t*>(curTile.GetPhyAddr());
                for (uint32_t i = vecCount; i < count; ++i) {
                    const uint32_t off = offPtr[i];
                    tailMass += contained ? (off == prevOff ? 4u : 2u) : HalfBitsToMass(flagBits[off >> 1u]);
                }
            }
            SetFlag<HardEvent::V_MTE2>(b);
            busy[b] = true;
        }

        PipeBarrier<PIPE_V>();
        Cast(f32BlockMass, blockMass_, RoundMode::CAST_NONE, numTiles * 32u);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(tileSumVec, f32BlockMass, 32u, numTiles, 1u, 1u, 4u);
        SetFlag<HardEvent::V_S>(2); WaitFlag<HardEvent::V_S>(2);
        if (busy[0]) WaitFlag<HardEvent::V_MTE2>(0);
        if (busy[1]) WaitFlag<HardEvent::V_MTE2>(1);

        const auto* sumPtr = reinterpret_cast<const __ubuf__ float*>(tileSumVec.GetPhyAddr());
        uint64_t total = 0u;
        for (uint32_t t = 0u; t < numTiles; ++t) {
            uint32_t tm = static_cast<uint32_t>(static_cast<int32_t>(sumPtr[t]));
            if (t + 1u == numTiles) tm += tailMass;
            tileMassPtr[t] = tm;
            total += tm;
        }

        const uint64_t target = ScaleTarget(draw, total);
        uint64_t prefix = 0u;
        uint32_t selTile = 0u;
        while (selTile + 1u < numTiles && prefix + tileMassPtr[selTile] <= target) {
            prefix += tileMassPtr[selTile];
            ++selTile;
        }

        const uint32_t tileFirst = row.begin + selTile * 4096u;
        const uint32_t tileCount = row.end - tileFirst < 4096u ? row.end - tileFirst : 4096u;
        const uint32_t blocks128 = tileCount / 128u;
        const auto* bmPtr = reinterpret_cast<const __ubuf__ half*>(blockMass_.GetPhyAddr()) + selTile * 32u;
        uint32_t selBlock = 0u;
        while (selBlock < blocks128) {
            const uint32_t bm = static_cast<uint32_t>(static_cast<int32_t>(static_cast<float>(bmPtr[selBlock])));
            if (prefix + bm > target) break;
            prefix += bm;
            ++selBlock;
        }

        const uint32_t blkFirst = tileFirst + selBlock * 128u;
        const uint32_t blkCount = row.end - blkFirst < 128u ? row.end - blkFirst : 128u;
        SetFlag<HardEvent::S_MTE2>(2); WaitFlag<HardEvent::S_MTE2>(2);
        DataCopyPad(tile0, gmCols32_[blkFirst], DataCopyExtParams{1u, blkCount * 4u, 0u, 0u, 0u},
                    DataCopyPadExtParams<uint32_t>{false, 0u, 0u, 0u});
        SetFlag<HardEvent::MTE2_S>(2); WaitFlag<HardEvent::MTE2_S>(2);
        const auto* offPtr = reinterpret_cast<const __ubuf__ uint32_t*>(tile0.GetPhyAddr());
        const bool blkContained = contained || (prior.begin <= blkFirst && blkFirst + blkCount <= prior.end);
        for (uint32_t i = 0u; i < blkCount; ++i) {
            const uint32_t off = offPtr[i];
            prefix += blkContained ? (off == prevOff ? 4u : 2u) : HalfBitsToMass(flagBits[off >> 1u]);
            if (prefix > target) return blkFirst + i;
        }
        return row.end - 1u;
    }

    __aicore__ inline void WalkFromStep1(uint32_t walker, int64_t prev0, int64_t node1,
                                         const LocalTensor<int64_t> &trace) {
        const uint32_t steps = data_.steps;
        auto drawsUb = traceBuf_.Get<uint8_t>()[traceAlignedBytes_].ReinterpretCast<Rand>();
        SetFlag<HardEvent::S_MTE2>(3); WaitFlag<HardEvent::S_MTE2>(3);
        DataCopyPad(drawsUb, draws_[walker * steps], DataCopyExtParams{1u, steps * sizeof(Rand), 0u, 0u, 0u},
                    DataCopyPadExtParams<Rand>{false, 0u, 0u, static_cast<Rand>(0)});
        SetFlag<HardEvent::MTE2_S>(3);
        trace.SetValue(0, prev0);
        trace.SetValue(1, node1);
        int64_t prev = prev0;
        int64_t node = node1;
        Row prevRow = {0u, 0u};
        bool hasPrevRow = false;
        WaitFlag<HardEvent::MTE2_S>(3);
        const auto* drawPtr = reinterpret_cast<const __ubuf__ Rand*>(drawsUb.GetPhyAddr());
        for (uint32_t step = 1u; step < steps; ++step) {
            const Row row = Neighbors(node);
            if (row.begin == row.end) {
                for (uint32_t tail = step + 1u; tail <= steps; ++tail) trace.SetValue(tail, node);
                break;
            }
            uint32_t edge = row.begin;
            if (row.end - row.begin > 1u) {
                if (!hasPrevRow) {
                    prevRow = Neighbors(prev);
                    hasPrevRow = true;
                }
                const float draw = static_cast<float>(drawPtr[step]);
                union { float f; uint32_t u; } bits;
                bits.f = draw;
                edge = BiasedEdge(row, prevRow, prev, bits.u);
            }
            prev = node;
            prevRow = row;
            hasPrevRow = true;
            node = cols_.GetValue(edge);
            trace.SetValue(step + 1u, node);
        }
    }

    RandomWalkTilingData data_;
    TPipe pipe_;
    TBuf<TPosition::VECCALC> edgeTileBuf_, vecBuf_, memberBuf_, traceBuf_, blockMassBuf_, tileMassBuf_;
    LocalTensor<int64_t> edgeTile_;
    LocalTensor<uint8_t> vec_;
    LocalTensor<uint32_t> local_, tileMass_;
    LocalTensor<half> blockMass_;
    GlobalTensor<int64_t> rows_, cols_, seeds_, out_;
    GlobalTensor<Rand> draws_;
    GlobalTensor<uint16_t> index_;
    GlobalTensor<uint32_t> gmCols32_, control_;
    GlobalTensor<uint64_t> wsActive_;
    int64_t marked_ = -1;
    uint32_t bitmapBytes_ = 0u, nodesPadded_ = 0u, leaves_ = 0u, l1Count_ = 0u, l2Count_ = 0u;
    uint32_t traceAlignedBytes_ = 0u;
    uint64_t myKeys_[8];
    uint32_t myCount_ = 0u;
    uint16_t shortGen_ = 0u;
    bool shortGraph_ = false;
};
}

namespace RandomWalkTinyMask {
using namespace AscendC;

__aicore__ inline uint32_t Index(uint16_t h, uint32_t mass) {
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 31u;
    if (exp >= 15u) return mass - 1u;
    const uint32_t frac = static_cast<uint32_t>(h) & 1023u;
    return exp == 0u ? (frac * mass) >> 24u : ((frac + 1024u) * mass) >> (25u - exp);
}

__aicore__ inline uint64_t Low(uint32_t n) { return (1ULL << n) - 1ULL; }

__aicore__ inline uint32_t PrefixMass(uint64_t near, uint64_t back, uint32_t n) {
    const uint64_t mask = Low(n);
    return n + static_cast<uint32_t>(ScalarGetCountOfValue<1>(near & mask)) +
           2u * static_cast<uint32_t>(ScalarGetCountOfValue<1>(back & mask));
}

__aicore__ inline uint32_t PickCase4(uint64_t near, uint64_t back, uint32_t degree, uint16_t draw) {
    const uint64_t mask = Low(degree);
    near &= mask;
    back &= mask;
    if (near == 0u || (near == mask && back == 0u) || back == mask) {
        return Index(draw, degree);
    }
    const uint32_t total = degree + static_cast<uint32_t>(ScalarGetCountOfValue<1>(near)) +
                           2u * static_cast<uint32_t>(ScalarGetCountOfValue<1>(back));
    const uint32_t target = Index(draw, total);
    const uint32_t guess = Index(draw, degree);
    const uint32_t before = PrefixMass(near, back, guess);
    const uint32_t through = before + 1u + static_cast<uint32_t>((near >> guess) & 1u) +
                             2u * static_cast<uint32_t>((back >> guess) & 1u);
    uint32_t low, high;
    if (target < before) {
        const uint32_t dist = before - target;
        low = guess > dist ? guess - dist : 0u;
        high = guess;
    } else if (target < through) {
        return guess;
    } else {
        low = guess + 1u;
        const uint32_t past = low + 1u + target - through;
        high = past < degree ? past : degree;
    }
    while (low + 1u < high) {
        const uint32_t mid = (low + high) >> 1u;
        if (PrefixMass(near, back, mid) <= target) low = mid;
        else high = mid;
    }
    return low;
}

template <uint32_t Steps>
__aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR random, GM_ADDR out) {
    const uint32_t w = GetBlockIdx();
    LocalTensor<int64_t> rows(TPosition::VECCALC, 0u, 20u);
    LocalTensor<int64_t> cols(TPosition::VECCALC, 160u, 32u);
    LocalTensor<int64_t> trace(TPosition::VECCALC, 416u, 8u);
    LocalTensor<uint64_t> positions(TPosition::VECCALC, 480u, 16u);
    LocalTensor<uint64_t> nearCache(TPosition::VECCALC, 608u, 16u);

    GlobalTensor<int64_t> rg, cg, og;
    rg.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr), 17u);
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(col), 32u);
    og.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out), 4u * (Steps + 1u));

    DataCopyPad(rows, rg, DataCopyExtParams{1u, 136u, 0u, 0u, 0u},
                DataCopyPadExtParams<int64_t>{false, 0u, 0u, 0});
    DataCopy(cols, cg, 32u);
    SetFlag<HardEvent::MTE2_S>(0);

    const auto* seedGm = reinterpret_cast<const __gm__ int64_t*>(seed);
    const auto* randGm = reinterpret_cast<const __gm__ uint16_t*>(random);
    int64_t curNode = seedGm[w];
    uint16_t draws[Steps];
    #pragma unroll
    for (uint32_t s = 0u; s < Steps; ++s) draws[s] = randGm[w * Steps + s];

    WaitFlag<HardEvent::MTE2_S>(0);
    const auto* r = reinterpret_cast<const __ubuf__ int64_t*>(rows.GetPhyAddr());
    const auto* c = reinterpret_cast<const __ubuf__ int64_t*>(cols.GetPhyAddr());
    auto* t = reinterpret_cast<__ubuf__ int64_t*>(trace.GetPhyAddr());
    auto* pm = reinterpret_cast<__ubuf__ uint64_t*>(positions.GetPhyAddr());
    auto* nc = reinterpret_cast<__ubuf__ uint64_t*>(nearCache.GetPhyAddr());

    t[0] = curNode;
    uint32_t node = static_cast<uint32_t>(curNode);
    bool pmBuilt = false;
    uint32_t ready = 0u;
    int32_t prev = -1;

    for (uint32_t step = 0u; step < Steps; ++step) {
        if (static_cast<uint64_t>(curNode) >= 16u) {
            for (uint32_t s = step + 1u; s <= Steps; ++s) t[s] = curNode;
            break;
        }
        const uint64_t begin = static_cast<uint64_t>(r[node]);
        const uint64_t end = static_cast<uint64_t>(r[node + 1u]);
        if (begin >= end || end > 32u) {
            for (uint32_t s = step + 1u; s <= Steps; ++s) t[s] = curNode;
            break;
        }
        const uint32_t degree = static_cast<uint32_t>(end - begin);
        uint32_t idx = 0u;
        if (degree > 1u) {
            if (prev < 0) {
                idx = Index(draws[step], degree);
            } else {
                if (!pmBuilt) {
                    #pragma unroll
                    for (uint32_t n = 0u; n < 16u; ++n) pm[n] = 0u;
                    for (uint32_t e = 0u; e < 32u; ++e) pm[static_cast<uint32_t>(c[e])] |= 1ULL << e;
                    pmBuilt = true;
                }
                const uint32_t p = static_cast<uint32_t>(prev);
                const uint64_t back = pm[p] >> begin;
                if (!(ready & (1u << p))) {
                    uint64_t mask = pm[p];
                    const uint64_t pb = static_cast<uint64_t>(r[p]);
                    const uint64_t pe = static_cast<uint64_t>(r[p + 1u]);
                    if (pb < pe && pe <= 32u) {
                        for (uint64_t e = pb; e < pe; ++e) mask |= pm[static_cast<uint32_t>(c[e])];
                    }
                    nc[p] = mask;
                    ready |= 1u << p;
                }
                const uint64_t near = nc[p] >> begin;
                idx = PickCase4(near, back, degree, draws[step]);
            }
        }
        prev = static_cast<int32_t>(node);
        curNode = c[begin + idx];
        node = static_cast<uint32_t>(curNode);
        t[step + 1u] = curNode;
    }

    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopyPad(og[w * (Steps + 1u)], trace, DataCopyExtParams{1u, 8u * (Steps + 1u), 0u, 0u, 0u});
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}
}

namespace RandomWalkSmallForward {
using namespace AscendC;

constexpr uint32_t kNodes = 200u, kEdges = 800u, kWalks = 16u, kSteps = 32u, kWidth = kSteps + 1u;
constexpr uint32_t kMaskHalves = 64u, kMaskWords = 16u;
constexpr uint64_t kQ35Scale = 1ULL << 35u;

__aicore__ inline uint64_t LowBits(uint64_t count) {
    return ~0ULL >> (64u - count);
}

__aicore__ inline uint64_t PopCount(uint64_t value) {
    return ScalarGetCountOfValue<1>(value);
}

__aicore__ inline uint64_t DrawIndexQ35(uint64_t drawQ35, uint64_t scale) {
    return (drawQ35 * scale) >> 35u;
}

__aicore__ inline uint64_t Mass(uint64_t near, uint64_t back, uint64_t count) {
    const uint64_t mask = LowBits(count);
    return 4u * count - 2u * PopCount(near & mask) - PopCount(back & mask);
}

template <bool HasBack>
__aicore__ inline uint64_t PrefixMass(uint64_t near, uint64_t back, uint64_t count) {
    const uint64_t mask = (1ULL << count) - 1ULL;
    if constexpr (!HasBack) return 4u * count - 2u * PopCount(near & mask);
    return 4u * count - 2u * PopCount(near & mask) - PopCount(back & mask);
}

template <bool HasBack>
__aicore__ inline uint64_t RankNearUniform(uint64_t near, uint64_t back, uint64_t degree,
                                           uint64_t drawQ35, uint64_t target) {
    const uint64_t guess = DrawIndexQ35(drawQ35, degree);
    const uint64_t before = PrefixMass<HasBack>(near, back, guess);
    const uint64_t through = before + 4u - 2u * ((near >> guess) & 1u) - (HasBack ? ((back >> guess) & 1u) : 0u);
    uint64_t lower, upper;
    if (target < before) {
        const uint64_t distance = before - target;
        lower = guess > distance ? guess - distance : 0u;
        upper = guess;
    } else if (target < through) {
        return guess;
    } else {
        lower = guess + 1u;
        const uint64_t past = lower + 1u + target - through;
        upper = past < degree ? past : degree;
    }
    while (upper - lower > 1u) {
        const uint64_t middle = (lower + upper) >> 1u;
        if (PrefixMass<HasBack>(near, back, middle) <= target) lower = middle;
        else upper = middle;
    }
    return lower;
}

struct Row { uint32_t begin, end; };

class Walker {
public:
    __aicore__ inline void Init(GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out) {
        const uint32_t w = GetBlockIdx();
        w_ = w;
        rowsG_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr), kNodes + 1u);
        colsG_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(col), kEdges);
        seedsG_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(seed), kWalks);
        drawsG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rand), kWalks * kSteps);
        outG_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out), kWalks * kWidth);

        pipe_.InitBuffer(rowsBuf_, ((kNodes + 1u) * 8u + 31u) & ~31u);
        pipe_.InitBuffer(colsBuf_, kEdges * 8u);
        pipe_.InitBuffer(drawsBuf_, kSteps * 4u);
        pipe_.InitBuffer(fixedBuf_, kSteps * 8u);
        pipe_.InitBuffer(traceBuf_, (kWidth * 8u + 31u) & ~31u);
        pipe_.InitBuffer(backBuf_, kNodes * kMaskHalves * 2u);
        pipe_.InitBuffer(nearBuf_, kNodes * kMaskHalves * 2u);
        pipe_.InitBuffer(halfColsBuf_, 1024u * 2u);
        pipe_.InitBuffer(fColsBuf_, 1024u * 4u);
        pipe_.InitBuffer(fClampedBuf_, 1024u * 4u);
        pipe_.InitBuffer(colOffBuf_, 1024u * 4u);
        pipe_.InitBuffer(nodeMarkBuf_, 256u * 2u);
        pipe_.InitBuffer(edgeFlagsBuf_, 1024u * 2u);
        pipe_.InitBuffer(tmpBuf_, 512u);

        rows_ = rowsBuf_.Get<int64_t>();
        cols_ = colsBuf_.Get<int64_t>();
        draws_ = drawsBuf_.Get<float>();
        fixed_ = fixedBuf_.Get<int64_t>();
        trace_ = traceBuf_.Get<int64_t>();
        backBits_ = backBuf_.Get<uint16_t>();
        nearBits_ = nearBuf_.Get<uint16_t>();
        halfCols_ = halfColsBuf_.Get<half>();
        fCols_ = fColsBuf_.Get<float>();
        fClamped_ = fClampedBuf_.Get<float>();
        colOff_ = colOffBuf_.Get<uint32_t>();
        nodeMark_ = nodeMarkBuf_.Get<half>();
        edgeFlags_ = edgeFlagsBuf_.Get<half>();

        const DataCopyPadExtParams<int64_t> noPad{false, 0, 0, 0};
        DataCopyPad(rows_, rowsG_, DataCopyExtParams{1u, (kNodes + 1u) * 8u, 0u, 0u, 0u}, noPad);
        DataCopy(draws_, drawsG_[w * kSteps], kSteps);
        SetFlag<HardEvent::MTE2_V>(0);
        DataCopy(cols_, colsG_, kEdges);
        SetFlag<HardEvent::MTE2_S>(0);

        WaitFlag<HardEvent::MTE2_V>(0);
        Muls(draws_, draws_, 34359738368.0f, kSteps);
        PipeBarrier<PIPE_V>();
        Cast(fixed_, draws_, RoundMode::CAST_TRUNC, kSteps);
        SetFlag<HardEvent::V_S>(0);

        seedNode_ = seedsG_.GetValue(w);
        for (uint32_t i = 0u; i < 7u; ++i) readyBits_[i] = 0u;

        WaitFlag<HardEvent::MTE2_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        row_ = reinterpret_cast<const __ubuf__ int64_t*>(rows_.GetPhyAddr());
        col_ = reinterpret_cast<const __ubuf__ int64_t*>(cols_.GetPhyAddr());
        q35_ = reinterpret_cast<const __ubuf__ uint64_t*>(fixed_.GetPhyAddr());
        backWords_ = reinterpret_cast<const __ubuf__ uint64_t*>(backBits_.GetPhyAddr());
        nearWords_ = reinterpret_cast<const __ubuf__ uint64_t*>(nearBits_.GetPhyAddr());
    }

    __aicore__ inline void Process() {
        auto* out = reinterpret_cast<__ubuf__ int64_t*>(trace_.GetPhyAddr());
        int64_t cur = seedNode_;
        out[0] = cur;

        const Row r0 = Neighbors(cur);
        if (r0.begin == r0.end) {
            for (uint32_t s = 1u; s <= kSteps; ++s) out[s] = cur;
            FlushOut();
            return;
        }
        uint32_t e0 = r0.begin;
        if (r0.end - r0.begin > 1u) e0 += static_cast<uint32_t>(DrawIndexQ35(q35_[0], r0.end - r0.begin));
        int64_t prev = cur;
        cur = col_[e0];
        out[1] = cur;

        for (uint32_t step = 1u; step < kSteps; ++step) {
            const Row row = Neighbors(cur);
            if (row.begin == row.end) {
                for (uint32_t t = step + 1u; t <= kSteps; ++t) out[t] = cur;
                break;
            }
            uint32_t edge = row.begin;
            if (row.end - row.begin > 1u) {
                const uint32_t p = static_cast<uint32_t>(prev);
                EnsureNear(p);
                edge = row.begin + static_cast<uint32_t>(Pick(row.begin, row.end, p, q35_[step]));
            }
            prev = cur;
            cur = col_[edge];
            out[step + 1u] = cur;
        }
        FlushOut();
    }

private:
    __aicore__ inline void FlushOut() {
        SetFlag<HardEvent::S_MTE3>(0);
        WaitFlag<HardEvent::S_MTE3>(0);
        DataCopyPad(outG_[w_ * kWidth], trace_, DataCopyExtParams{1u, kWidth * 8u, 0u, 0u, 0u});
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
    }

    __aicore__ inline Row Neighbors(int64_t node) const {
        if (static_cast<uint64_t>(node) >= kNodes) return {0u, 0u};
        const uint32_t n = static_cast<uint32_t>(node);
        const uint64_t begin = static_cast<uint64_t>(row_[n]);
        const uint64_t end = static_cast<uint64_t>(row_[n + 1u]);
        if (begin >= end || end > kEdges) return {0u, 0u};
        return {static_cast<uint32_t>(begin), static_cast<uint32_t>(end)};
    }

    __aicore__ inline void EnsureColTables() {
        if (tablesReady_) return;
        SetFlag<HardEvent::S_V>(1); WaitFlag<HardEvent::S_V>(1);
        auto m0 = tmpBuf_.Get<uint8_t>();
        auto m1 = tmpBuf_.Get<uint8_t>()[128u];
        auto c200 = tmpBuf_.Get<uint8_t>()[256u].ReinterpretCast<float>();

        Cast(fCols_, cols_, RoundMode::CAST_RINT, kEdges);
        Duplicate(fCols_[kEdges], 200.0f, 1024u - kEdges);
        Duplicate(halfCols_[kEdges], static_cast<half>(-1), 1024u - kEdges);
        Duplicate(c200, 200.0f, 64u);
        PipeBarrier<PIPE_V>();
        Cast(halfCols_, fCols_, RoundMode::CAST_RINT, kEdges);
        CompareScalar(m0, fCols_, 0.0f, CMPMODE::LT, 1024u);
        CompareScalar(m1, fCols_, 199.5f, CMPMODE::GT, 1024u);
        PipeBarrier<PIPE_V>();
        Or(m0.ReinterpretCast<uint16_t>(), m0.ReinterpretCast<uint16_t>(), m1.ReinterpretCast<uint16_t>(), 64u);
        PipeBarrier<PIPE_V>();
        Select(fClamped_, m0, c200, fCols_, SELMODE::VSEL_TENSOR_TENSOR_MODE, 64u, 16u,
               BinaryRepeatParams{1u, 1u, 1u, 8u, 0u, 8u});
        PipeBarrier<PIPE_V>();
        Cast(colOff_.ReinterpretCast<int32_t>(), fClamped_, RoundMode::CAST_RINT, 1024u);
        PipeBarrier<PIPE_V>();
        ShiftLeft(colOff_, colOff_, uint32_t(1u), 1024u);
        SetFlag<HardEvent::V_S>(1); WaitFlag<HardEvent::V_S>(1);
        tablesReady_ = true;
    }

    __aicore__ inline void EnsureNear(uint32_t prev) {
        const uint32_t bit = 1u << (prev & 31u);
        if (readyBits_[prev >> 5u] & bit) return;
        EnsureColTables();
        const Row row = Neighbors(prev);

        SetFlag<HardEvent::S_V>(2); WaitFlag<HardEvent::S_V>(2);
        Duplicate(nodeMark_, static_cast<half>(0), 256u);
        SetFlag<HardEvent::V_S>(2); WaitFlag<HardEvent::V_S>(2);

        auto* nm = reinterpret_cast<__ubuf__ half*>(nodeMark_.GetPhyAddr());
        const half one = static_cast<half>(1);
        nm[prev] = one;
        uint32_t e = row.begin;
        for (; e + 4u <= row.end; e += 4u) {
            const int64_t v0 = col_[e], v1 = col_[e + 1u], v2 = col_[e + 2u], v3 = col_[e + 3u];
            if (static_cast<uint64_t>(v0) < kNodes) nm[v0] = one;
            if (static_cast<uint64_t>(v1) < kNodes) nm[v1] = one;
            if (static_cast<uint64_t>(v2) < kNodes) nm[v2] = one;
            if (static_cast<uint64_t>(v3) < kNodes) nm[v3] = one;
        }
        for (; e < row.end; ++e) {
            const int64_t v = col_[e];
            if (static_cast<uint64_t>(v) < kNodes) nm[v] = one;
        }

        SetFlag<HardEvent::S_V>(2); WaitFlag<HardEvent::S_V>(2);
        Gather(edgeFlags_, nodeMark_, colOff_, 0u, 1024u);
        CompareScalar(backBits_[prev * kMaskHalves].ReinterpretCast<uint8_t>(),
                      halfCols_, static_cast<half>(static_cast<int32_t>(prev)), CMPMODE::EQ, 1024u);
        PipeBarrier<PIPE_V>();
        CompareScalar(nearBits_[prev * kMaskHalves].ReinterpretCast<uint8_t>(),
                      edgeFlags_, one, CMPMODE::EQ, 1024u);
        SetFlag<HardEvent::V_S>(2); WaitFlag<HardEvent::V_S>(2);
        readyBits_[prev >> 5u] |= bit;
    }

    static __aicore__ inline uint64_t WidePrefix(const __ubuf__ uint64_t* near,
                                                 const __ubuf__ uint64_t* back,
                                                 const uint16_t* prefixes,
                                                 uint64_t begin, uint64_t lane) {
        const uint64_t absolute = begin + lane;
        const uint64_t first = begin >> 6u;
        const uint64_t word = absolute >> 6u;
        if (word == first) {
            const uint64_t shift = begin & 63u;
            return PrefixMass<true>(near[word] >> shift, back[word] >> shift, lane);
        }
        return static_cast<uint64_t>(prefixes[word - first - 1u]) +
               PrefixMass<true>(near[word], back[word], absolute & 63u);
    }

    __aicore__ inline uint64_t Pick(uint64_t begin, uint64_t end, uint32_t previous, uint64_t drawQ35) const {
        const auto* near = nearWords_ + previous * kMaskWords;
        const auto* back = backWords_ + previous * kMaskWords;
        const uint64_t degree = end - begin;
        const uint64_t word = begin >> 6u;
        const uint64_t bit = begin & 63u;
        uint64_t firstNear = near[word] >> bit;
        uint64_t firstBack = back[word] >> bit;
        if (degree <= 64u) {
            if (bit + degree > 64u) {
                firstNear |= near[word + 1u] << (64u - bit);
                firstBack |= back[word + 1u] << (64u - bit);
            }
            const uint64_t mask = LowBits(degree);
            firstNear &= mask;
            firstBack &= mask;
            if (firstNear == 0u || (firstNear == mask && firstBack == 0u) || firstBack == mask) {
                return DrawIndexQ35(drawQ35, degree);
            }
            const uint64_t target = DrawIndexQ35(drawQ35, Mass(firstNear, firstBack, degree));
            if (firstBack == 0u) return RankNearUniform<false>(firstNear, firstBack, degree, drawQ35, target);
            return RankNearUniform<true>(firstNear, firstBack, degree, drawQ35, target);
        }

        const uint64_t last = (end - 1u) >> 6u;
        uint16_t prefixes[kMaskWords];
        uint64_t total = Mass(firstNear, firstBack, 64u - bit);
        prefixes[0] = static_cast<uint16_t>(total);
        for (uint64_t w = word + 1u; w <= last; ++w) {
            const uint64_t count = w == last ? end - (w << 6u) : 64u;
            total += Mass(near[w], back[w], count);
            prefixes[w - word] = static_cast<uint16_t>(total);
        }
        if (total == degree || total == 4u * degree) return DrawIndexQ35(drawQ35, degree);

        const uint64_t target = DrawIndexQ35(drawQ35, total);
        const uint64_t guess = DrawIndexQ35(drawQ35, degree);
        const uint64_t absolute = begin + guess;
        const uint64_t guessWord = absolute >> 6u;
        const uint64_t wordBase = guessWord == word ? 0u : (guessWord << 6u) - begin;
        const uint64_t prefixBase = guessWord == word ? 0u : prefixes[guessWord - word - 1u];
        const uint64_t guessNear = guessWord == word ? firstNear : near[guessWord];
        const uint64_t guessBack = guessWord == word ? firstBack : back[guessWord];
        const uint64_t lane = guess - wordBase;
        const uint64_t before = prefixBase + PrefixMass<true>(guessNear, guessBack, lane);
        const uint64_t through = before + 4u - 2u * ((guessNear >> lane) & 1u) - ((guessBack >> lane) & 1u);
        uint64_t lower, upper;
        if (target < before) {
            const uint64_t distance = before - target;
            lower = guess > distance ? guess - distance : 0u;
            upper = guess;
        } else if (target < through) {
            return guess;
        } else {
            lower = guess + 1u;
            const uint64_t past = lower + 1u + target - through;
            upper = past < degree ? past : degree;
        }
        if (((begin + lower) >> 6u) == guessWord && ((begin + upper - 1u) >> 6u) == guessWord) {
            const uint64_t localTarget = target - prefixBase;
            lower -= wordBase;
            upper -= wordBase;
            while (upper - lower > 1u) {
                const uint64_t middle = (lower + upper) >> 1u;
                if (PrefixMass<true>(guessNear, guessBack, middle) <= localTarget) lower = middle;
                else upper = middle;
            }
            return wordBase + lower;
        }
        while (upper - lower > 1u) {
            const uint64_t middle = (lower + upper) >> 1u;
            if (WidePrefix(near, back, prefixes, begin, middle) <= target) lower = middle;
            else upper = middle;
        }
        return lower;
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> rowsBuf_, colsBuf_, drawsBuf_, fixedBuf_, traceBuf_;
    TBuf<TPosition::VECCALC> backBuf_, nearBuf_, halfColsBuf_, fColsBuf_, fClampedBuf_;
    TBuf<TPosition::VECCALC> colOffBuf_, nodeMarkBuf_, edgeFlagsBuf_, tmpBuf_;
    LocalTensor<int64_t> rows_, cols_, fixed_, trace_;
    LocalTensor<float> draws_, fCols_, fClamped_;
    LocalTensor<uint16_t> backBits_, nearBits_;
    LocalTensor<half> halfCols_, nodeMark_, edgeFlags_;
    LocalTensor<uint32_t> colOff_;
    GlobalTensor<int64_t> rowsG_, colsG_, seedsG_, outG_;
    GlobalTensor<float> drawsG_;
    const __ubuf__ int64_t *row_ = nullptr, *col_ = nullptr;
    const __ubuf__ uint64_t *q35_ = nullptr, *backWords_ = nullptr, *nearWords_ = nullptr;
    uint32_t w_ = 0u;
    int64_t seedNode_ = 0;
    uint32_t readyBits_[7];
    bool tablesReady_ = false;
};

__aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out) {
    Walker walker;
    walker.Init(rowptr, col, seed, rand, out);
    walker.Process();
}
}

namespace MediumUniformSingle {
using namespace AscendC;

constexpr uint32_t kNodes = 2000u;
constexpr uint32_t kEdges = 20000u;
constexpr uint32_t kWalkers = 1u;
constexpr uint32_t kSteps = 32u;
constexpr uint32_t kWidth = kSteps + 1u;

__aicore__ inline uint32_t HalfIndex(uint16_t bits, uint32_t degree) {
    if (degree <= 1u) return 0u;
    const uint32_t exponent = (static_cast<uint32_t>(bits) >> 10u) & 31u;
    if (exponent >= 15u) return degree - 1u;
    const uint32_t fraction = static_cast<uint32_t>(bits) & 1023u;
    if (exponent == 0u) return (fraction * degree) >> 24u;
    return ((fraction + 1024u) * degree) >> (25u - exponent);
}

__aicore__ inline void HintRow(const GlobalTensor<uint64_t>& tensor, uint64_t node) {
    if (node + 16u <= kNodes + 1u) DataCachePreload(tensor, static_cast<int64_t>(node) * 8);
}

__aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out) {
    constexpr uint32_t kDrawBytes = kSteps * sizeof(uint16_t);
    constexpr uint32_t kTraceBytes = (kWidth * sizeof(int64_t) + 31u) & ~31u;
    constexpr uint32_t kNumOffset = kDrawBytes + kTraceBytes;
    constexpr uint32_t kShiftOffset = kNumOffset + kSteps * sizeof(uint32_t);
    constexpr uint32_t kRowOffset = kShiftOffset + kSteps * sizeof(uint32_t);
    constexpr uint32_t kRawRowBytes = (kNodes + 1u) * sizeof(int64_t);
    constexpr uint32_t kAlignedRowBytes = (kRawRowBytes + 31u) & ~31u;
    constexpr uint32_t kColOffset = kRowOffset + kAlignedRowBytes;
    static_assert(kColOffset + kEdges * sizeof(int64_t) <= 184u * 1024u);

    const LocalTensor<uint16_t> drawUb(TPosition::VECCALC, 0u, kSteps);
    const LocalTensor<int64_t> traceUb(TPosition::VECCALC, kDrawBytes, kTraceBytes / sizeof(int64_t));
    const LocalTensor<uint32_t> numUb(TPosition::VECCALC, kNumOffset, kSteps);
    const LocalTensor<uint32_t> shiftUb(TPosition::VECCALC, kShiftOffset, kSteps);
    const LocalTensor<int64_t> rowUb(TPosition::VECCALC, kRowOffset, kAlignedRowBytes / sizeof(int64_t));
    const LocalTensor<int64_t> colUb(TPosition::VECCALC, kColOffset, kEdges);

    GlobalTensor<uint16_t> drawG;
    GlobalTensor<int64_t> rowG, colG, outG;
    GlobalTensor<uint64_t> rh;
    rowG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr), kNodes + 1u);
    colG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(col), kEdges);
    drawG.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(rand), kSteps);
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out), kWidth);
    rh.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(rowptr), kNodes + 1u);

    DataCopy(drawUb, drawG, kSteps);
    SetFlag<HardEvent::MTE2_S>(0);

    const auto* rowsGm = reinterpret_cast<const __gm__ int64_t*>(rowptr);
    const auto* colsGm = reinterpret_cast<const __gm__ int64_t*>(col);
    const auto* seeds = reinterpret_cast<const __gm__ int64_t*>(seed);
    const auto* draws = reinterpret_cast<const __ubuf__ uint16_t*>(drawUb.GetPhyAddr());
    auto* trace = reinterpret_cast<__ubuf__ int64_t*>(traceUb.GetPhyAddr());

    int64_t node = seeds[0];
    trace[0] = node;
    if (static_cast<uint64_t>(node) < kNodes) HintRow(rh, static_cast<uint64_t>(node));
    WaitFlag<HardEvent::MTE2_S>(0);

    uint32_t step = 0u;
    for (; step < 2u; ++step) {
        const uint64_t n = static_cast<uint64_t>(node);
        if (n >= kNodes) break;
        const uint64_t begin = static_cast<uint64_t>(rowsGm[n]);
        const uint64_t end = static_cast<uint64_t>(rowsGm[n + 1u]);
        if (begin >= end || end > kEdges) break;
        const uint32_t edge = static_cast<uint32_t>(begin) +
                              HalfIndex(draws[step], static_cast<uint32_t>(end - begin));
        node = colsGm[edge];
        trace[step + 1u] = node;
        if (step + 1u < 2u && static_cast<uint64_t>(node) < kNodes) {
            HintRow(rh, static_cast<uint64_t>(node));
        }
    }

    if (step == 2u) {
        const uint64_t nCheck = static_cast<uint64_t>(node);
        if (nCheck < kNodes) {
            const uint64_t bCheck = static_cast<uint64_t>(rowsGm[nCheck]);
            const uint64_t eCheck = static_cast<uint64_t>(rowsGm[nCheck + 1u]);
            if (bCheck < eCheck && eCheck <= kEdges) {
                DataCopyPad(rowUb, rowG, DataCopyExtParams{1u, kRawRowBytes, 0u, 0u, 0u},
                            DataCopyPadExtParams<int64_t>{false, 0u, 0u, 0});
                DataCopy(colUb, colG, kEdges);
                SetFlag<HardEvent::MTE2_S>(1);
                auto* numP = reinterpret_cast<__ubuf__ uint32_t*>(numUb.GetPhyAddr());
                auto* shP = reinterpret_cast<__ubuf__ uint32_t*>(shiftUb.GetPhyAddr());
                #pragma unroll
                for (uint32_t i = 2u; i < kSteps; ++i) {
                    const uint32_t h = draws[i];
                    const uint32_t exp = (h >> 10u) & 31u;
                    const uint32_t frac = h & 1023u;
                    numP[i] = exp == 0u ? frac : (frac + 1024u);
                    shP[i] = exp == 0u ? 24u : (25u - exp);
                }
                WaitFlag<HardEvent::MTE2_S>(1);
                const auto* rowsUb = reinterpret_cast<const __ubuf__ int64_t*>(rowUb.GetPhyAddr());
                const auto* colsUb = reinterpret_cast<const __ubuf__ int64_t*>(colUb.GetPhyAddr());
                #pragma unroll
                for (; step < kSteps; ++step) {
                    const uint64_t n = static_cast<uint64_t>(node);
                    if (n >= kNodes) break;
                    const uint64_t begin = static_cast<uint64_t>(rowsUb[n]);
                    const uint64_t end = static_cast<uint64_t>(rowsUb[n + 1u]);
                    if (begin >= end || end > kEdges) break;
                    const uint32_t degree = static_cast<uint32_t>(end - begin);
                    const uint32_t edge = static_cast<uint32_t>(begin) +
                                          ((numP[step] * degree) >> shP[step]);
                    node = colsUb[edge];
                    trace[step + 1u] = node;
                }
            }
        }
    }
    for (; step < kSteps; ++step) trace[step + 1u] = node;

    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopyPad(outG, traceUb, DataCopyExtParams{1u, kWidth * sizeof(int64_t), 0u, 0u, 0u});
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}
}

namespace SmallOutwardStep1 {
using namespace AscendC;

__aicore__ inline uint32_t HalfIndex(uint16_t bits, uint32_t degree) {
    const uint32_t exponent = (static_cast<uint32_t>(bits) >> 10u) & 31u;
    if (exponent >= 15u) return degree - 1u;
    const uint32_t fraction = static_cast<uint32_t>(bits) & 1023u;
    if (exponent == 0u) return (fraction * degree) >> 24u;
    return ((fraction + 1024u) * degree) >> (25u - exponent);
}

__aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out) {
    constexpr uint32_t kWalkers = 64u, kNodes = 100u, kEdges = 400u;
    constexpr uint32_t kLanes = kWalkers / kBlockDim;
    constexpr uint32_t kTraceBytes = kLanes * 2u * sizeof(int64_t);
    static_assert(kWalkers % kBlockDim == 0u && kTraceBytes % 32u == 0u);
    const uint32_t first = GetBlockIdx() * kLanes;

    const LocalTensor<int64_t> trace(TPosition::VECCALC, 0u, kTraceBytes / sizeof(int64_t));
    auto* outLocal = reinterpret_cast<__ubuf__ int64_t*>(trace.GetPhyAddr());
    const auto* seeds = reinterpret_cast<const __gm__ int64_t*>(seed);
    const auto* random = reinterpret_cast<const __gm__ uint16_t*>(rand);
    constexpr uint32_t kRowBytes = (kNodes + 1u) * sizeof(int64_t);
    constexpr uint32_t kAlignedRowBytes = (kRowBytes + 31u) & ~31u;
    const LocalTensor<int64_t> rowLocal(TPosition::VECCALC, kTraceBytes, kAlignedRowBytes / sizeof(int64_t));
    const LocalTensor<int64_t> colLocal(TPosition::VECCALC, kTraceBytes + kAlignedRowBytes, kEdges);
    GlobalTensor<int64_t> rowG, colG;
    rowG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr), kNodes + 1u);
    colG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(col), kEdges);
    DataCopyPad(rowLocal, rowG, DataCopyExtParams{1u, kRowBytes, 0u, 0u, 0u},
                DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
    DataCopy(colLocal, colG, kEdges);
    SetFlag<HardEvent::MTE2_S>(0);

    const auto* rows = reinterpret_cast<const __ubuf__ int64_t*>(rowLocal.GetPhyAddr());
    const auto* columns = reinterpret_cast<const __ubuf__ int64_t*>(colLocal.GetPhyAddr());
    int64_t nodes[kLanes];
    uint16_t draws[kLanes];
    #pragma unroll
    for (uint32_t lane = 0u; lane < kLanes; ++lane) {
        nodes[lane] = seeds[first + lane];
        draws[lane] = random[first + lane];
    }
    WaitFlag<HardEvent::MTE2_S>(0);

    #pragma unroll
    for (uint32_t lane = 0u; lane < kLanes; ++lane) {
        const int64_t node = nodes[lane];
        outLocal[2u * lane] = node;
        int64_t next = node;
        if (static_cast<uint64_t>(node) < kNodes) {
            const uint32_t index = static_cast<uint32_t>(node);
            const uint64_t begin = static_cast<uint64_t>(rows[index]);
            const uint64_t end = static_cast<uint64_t>(rows[index + 1u]);
            if (begin < end && end <= kEdges) {
                const uint32_t degree = static_cast<uint32_t>(end - begin);
                const uint32_t edge = static_cast<uint32_t>(begin) +
                                      (degree == 1u ? 0u : HalfIndex(draws[lane], degree));
                next = columns[edge];
            }
        }
        outLocal[2u * lane + 1u] = next;
    }

    GlobalTensor<int64_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out), kWalkers * 2u);
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopy(output[first * 2u], trace, kLanes * 2u);
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}
}

namespace MediumUniformBatch {
using namespace AscendC;

constexpr uint32_t kNodes = 2000u;
constexpr uint32_t kEdges = 20000u;
constexpr uint32_t kWalkers = 256u;
constexpr uint32_t kSteps = 16u;
constexpr uint32_t kWidth = kSteps + 1u;

__aicore__ inline uint32_t FixedIndex(uint32_t draw, uint32_t degree,
                                      const __ubuf__ uint16_t* raw) {
    if (draw == 0u && degree > 16384u) {
        draw = *raw & 1023u;
    }
    return static_cast<uint32_t>((static_cast<uint64_t>(draw) * degree) >> 24u);
}

__aicore__ inline uint32_t Edge(const __ubuf__ int64_t* rows, int64_t node, uint32_t draw,
                                const __ubuf__ uint16_t* raw) {
    if (static_cast<uint64_t>(node) >= kNodes) return kEdges;
    const uint32_t index = static_cast<uint32_t>(node);
    const uint64_t begin = static_cast<uint64_t>(rows[index]);
    const uint64_t end = static_cast<uint64_t>(rows[index + 1u]);
    if (begin >= end || end > kEdges) return kEdges;
    const uint32_t degree = static_cast<uint32_t>(end - begin);
    return static_cast<uint32_t>(begin) + FixedIndex(draw, degree, raw);
}

__aicore__ inline void Prefetch(const GlobalTensor<uint64_t>& columns, uint32_t edge) {
    if (edge + 16u <= kEdges) DataCachePreload(columns, static_cast<int64_t>(edge) * 8);
}

template <uint32_t Lanes>
__aicore__ inline void Walk(uint32_t first, GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed,
                            GM_ADDR rand, GM_ADDR out) {
    constexpr uint32_t seedBytes = (Lanes * sizeof(int64_t) + 31u) & ~31u;
    constexpr uint32_t drawBytes = Lanes * kSteps * sizeof(uint16_t);
    constexpr uint32_t traceBytes = (Lanes * kWidth * sizeof(int64_t) + 31u) & ~31u;
    constexpr uint32_t rowBytes = (kNodes + 1u) * sizeof(int64_t);
    constexpr uint32_t drawOffset = seedBytes;
    constexpr uint32_t traceOffset = drawOffset + drawBytes;
    constexpr uint32_t rowOffset = traceOffset + traceBytes;
    constexpr uint32_t alignedRowBytes = (rowBytes + 31u) & ~31u;
    constexpr uint32_t floatOffset = rowOffset + alignedRowBytes;
    constexpr uint32_t fixedOffset = floatOffset + Lanes * kSteps * sizeof(float);
    constexpr uint32_t colsOffset = fixedOffset + Lanes * kSteps * sizeof(int32_t);
    static_assert(drawBytes % 32u == 0u && colsOffset % 32u == 0u);
    static_assert(colsOffset + kEdges * sizeof(int64_t) <= 184u * 1024u);

    const LocalTensor<int64_t> seeds(TPosition::VECCALC, 0u, seedBytes / sizeof(int64_t));
    const LocalTensor<uint16_t> draws(TPosition::VECCALC, drawOffset, Lanes * kSteps);
    const LocalTensor<int64_t> traces(TPosition::VECCALC, traceOffset, traceBytes / sizeof(int64_t));
    const LocalTensor<int64_t> rows(TPosition::VECCALC, rowOffset, alignedRowBytes / sizeof(int64_t));
    const LocalTensor<float> expanded(TPosition::VECCALC, floatOffset, Lanes * kSteps);
    const LocalTensor<int32_t> fixed(TPosition::VECCALC, fixedOffset, Lanes * kSteps);
    const LocalTensor<int64_t> colsUb(TPosition::VECCALC, colsOffset, kEdges);

    GlobalTensor<int64_t> rowG, colG, seedG, outG;
    GlobalTensor<uint16_t> randG;
    GlobalTensor<uint64_t> hintG;
    rowG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr), kNodes + 1u);
    colG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(col), kEdges);
    hintG.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(col), kEdges);
    seedG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(seed), kWalkers);
    randG.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(rand), kWalkers * kSteps);
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out), kWalkers * kWidth);

    const DataCopyPadExtParams<int64_t> noPad{false, 0, 0, 0};
    DataCopyPad(seeds, seedG[first], DataCopyExtParams{1u, Lanes * sizeof(int64_t), 0u, 0u, 0u}, noPad);
    DataCopy(draws, randG[first * kSteps], Lanes * kSteps);
    SetFlag<HardEvent::MTE2_V>(0);
    DataCopyPad(rows, rowG, DataCopyExtParams{1u, rowBytes, 0u, 0u, 0u}, noPad);
    SetFlag<HardEvent::MTE2_S>(0);

    WaitFlag<HardEvent::MTE2_V>(0);
    Cast(expanded, draws.ReinterpretCast<half>(), RoundMode::CAST_NONE, Lanes * kSteps);
    PipeBarrier<PIPE_V>();
    Muls(expanded, expanded, 16777216.0f, Lanes * kSteps);
    PipeBarrier<PIPE_V>();
    Mins(expanded, expanded, 16777215.0f, Lanes * kSteps);
    PipeBarrier<PIPE_V>();
    Maxs(expanded, expanded, 0.0f, Lanes * kSteps);
    PipeBarrier<PIPE_V>();
    Cast(fixed, expanded, RoundMode::CAST_TRUNC, Lanes * kSteps);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::V_S>(0);

    const auto* rowBase = reinterpret_cast<const __ubuf__ int64_t*>(rows.GetPhyAddr());
    const auto* raw = reinterpret_cast<const __ubuf__ uint16_t*>(draws.GetPhyAddr());
    const auto* drawsQ24 = reinterpret_cast<const __ubuf__ uint32_t*>(fixed.GetPhyAddr());
    const auto* seedBase = reinterpret_cast<const __ubuf__ int64_t*>(seeds.GetPhyAddr());
    auto* traceBase = reinterpret_cast<__ubuf__ int64_t*>(traces.GetPhyAddr());
    const auto* colBase = reinterpret_cast<const __gm__ int64_t*>(col);
    const auto* localCols = reinterpret_cast<const __ubuf__ int64_t*>(colsUb.GetPhyAddr());

    int64_t current[Lanes];
    uint32_t edge[Lanes];
    for (uint32_t lane = 0u; lane < Lanes; ++lane) {
        current[lane] = seedBase[lane];
        traceBase[lane * kWidth] = current[lane];
        const uint32_t drawIdx = lane * kSteps;
        edge[lane] = Edge(rowBase, current[lane], drawsQ24[drawIdx], raw + drawIdx);
        Prefetch(hintG, edge[lane]);
    }

    bool promoted = false;
    uint32_t written = 0u;
    for (uint32_t step = 0u; step + 1u < kSteps; ++step) {
        uint32_t frontier = kEdges;
        for (uint32_t lane = 0u; lane < Lanes; ++lane) frontier &= edge[lane];
        if (frontier == kEdges) break;

        if (step == 2u) {
            uint32_t active = 0u;
            for (uint32_t lane = 0u; lane < Lanes; ++lane) active += (edge[lane] < kEdges);
            if (active >= 6u) {
                DataCopy(colsUb, colG, kEdges);
                SetFlag<HardEvent::MTE2_S>(1);

                for (uint32_t lane = 0u; lane < Lanes; ++lane) {
                    if (edge[lane] >= kEdges) {
                        auto* tr = traceBase + lane * kWidth;
                        const int64_t cur = current[lane];
                        for (uint32_t tail = 3u; tail <= kSteps; ++tail) tr[tail] = cur;
                    }
                }
                WaitFlag<HardEvent::MTE2_S>(1);

                for (uint32_t lane = 0u; lane < Lanes; ++lane) {
                    uint32_t e = edge[lane];
                    if (e >= kEdges) continue;
                    int64_t cur = current[lane];
                    auto* tr = traceBase + lane * kWidth;
                    const __ubuf__ uint32_t* q24 = drawsQ24 + lane * kSteps;
                    const __ubuf__ uint16_t* rawP = raw + lane * kSteps;
                    uint32_t s = 2u;
                    for (; s + 1u < kSteps; ++s) {
                        cur = localCols[e];
                        tr[s + 1u] = cur;
                        e = Edge(rowBase, cur, q24[s + 1u], rawP + s + 1u);
                        if (e >= kEdges) {
                            for (uint32_t tail = s + 2u; tail <= kSteps; ++tail) tr[tail] = cur;
                            break;
                        }
                    }
                    if (s + 1u == kSteps) {
                        if (e < kEdges) cur = localCols[e];
                        tr[kSteps] = cur;
                    }
                }
                promoted = true;
                break;
            }
        }

        for (uint32_t lane = 0u; lane < Lanes; ++lane) {
            if (edge[lane] < kEdges) {
                current[lane] = colBase[edge[lane]];
                const uint32_t drawIdx = lane * kSteps + step + 1u;
                edge[lane] = Edge(rowBase, current[lane], drawsQ24[drawIdx], raw + drawIdx);
                Prefetch(hintG, edge[lane]);
            }
            traceBase[lane * kWidth + step + 1u] = current[lane];
        }
        written = step + 1u;
    }

    if (!promoted) {
        if (written == kSteps - 1u) {
            for (uint32_t lane = 0u; lane < Lanes; ++lane) {
                if (edge[lane] < kEdges) current[lane] = colBase[edge[lane]];
                traceBase[lane * kWidth + kSteps] = current[lane];
            }
        } else {
            for (uint32_t lane = 0u; lane < Lanes; ++lane) {
                for (uint32_t tail = written + 1u; tail <= kSteps; ++tail) {
                    traceBase[lane * kWidth + tail] = current[lane];
                }
            }
        }
    }

    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    if constexpr ((Lanes * kWidth * sizeof(int64_t)) % 32u == 0u) {
        DataCopy(outG[first * kWidth], traces, Lanes * kWidth);
    } else {
        DataCopyPad(outG[first * kWidth], traces,
                    DataCopyExtParams{1u, Lanes * kWidth * sizeof(int64_t), 0u, 0u, 0u});
    }
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}

__aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out) {
    constexpr uint32_t shortLanes = kWalkers / kBlockDim;
    constexpr uint32_t extraCores = kWalkers % kBlockDim;
    const uint32_t core = GetBlockIdx();
    if constexpr (extraCores != 0u) {
        if (core < extraCores) {
            Walk<shortLanes + 1u>(core * (shortLanes + 1u), rowptr, col, seed, rand, out);
            return;
        }
    }
    Walk<shortLanes>(core * shortLanes + extraCores, rowptr, col, seed, rand, out);
}
}

namespace MicroUniformDeep {
using namespace AscendC;

__aicore__ inline uint32_t SelectUniformIndex(uint32_t bits, uint32_t degree) {
    const uint32_t exponent = (bits >> 23u) & 255u;
    if (exponent < 122u) return 0u;
    if (exponent > 126u) return degree - 1u;
    const uint32_t mantissa = (bits & 0x7fffffu) | 0x800000u;
    return (mantissa * degree) >> (150u - exponent);
}

__aicore__ inline uint32_t Edge(const __ubuf__ int64_t* rows, int64_t node, uint32_t draw) {
    constexpr uint32_t nodes = 16u, edges = 32u;
    if (static_cast<uint64_t>(node) >= nodes) return edges;
    const uint32_t index = static_cast<uint32_t>(node);
    const uint64_t begin = static_cast<uint64_t>(rows[index]);
    const uint64_t end = static_cast<uint64_t>(rows[index + 1u]);
    if (begin >= end || end > edges) return edges;
    const uint32_t degree = static_cast<uint32_t>(end - begin);
    return static_cast<uint32_t>(begin) + (degree == 1u ? 0u : SelectUniformIndex(draw, degree));
}

__aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out) {
    constexpr uint32_t kNodes = 16u, kEdges = 32u, kWalks = 8u, kSteps = 16u, kWidth = kSteps + 1u;
    constexpr uint32_t kLanes = kWalks / kBlockDim;
    static_assert(kLanes == 1u);
    constexpr uint32_t kDrawBytes = kLanes * kSteps * sizeof(uint32_t);
    constexpr uint32_t kTraceBytes = (kLanes * kWidth * sizeof(int64_t) + 31u) & ~31u;
    constexpr uint32_t kRawRowBytes = (kNodes + 1u) * sizeof(int64_t);
    constexpr uint32_t kRowBytes = (kRawRowBytes + 31u) & ~31u;
    constexpr uint32_t kRowOffset = kDrawBytes + kTraceBytes;
    constexpr uint32_t kColOffset = kRowOffset + kRowBytes;
    const uint32_t first = GetBlockIdx() * kLanes;

    const LocalTensor<uint32_t> draws(TPosition::VECCALC, 0u, kLanes * kSteps);
    const LocalTensor<int64_t> traces(TPosition::VECCALC, kDrawBytes, kTraceBytes / sizeof(int64_t));
    const LocalTensor<int64_t> rows(TPosition::VECCALC, kRowOffset, kRowBytes / sizeof(int64_t));
    const LocalTensor<int64_t> columns(TPosition::VECCALC, kColOffset, kEdges);
    GlobalTensor<int64_t> rowG, colG, seedG, outG;
    GlobalTensor<uint32_t> randG;
    rowG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr), kNodes + 1u);
    colG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(col), kEdges);
    seedG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(seed), kWalks);
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out), kWalks * kWidth);
    randG.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(rand), kWalks * kSteps);

    DataCopyPad(rows, rowG, DataCopyExtParams{1u, kRawRowBytes, 0u, 0u, 0u},
                DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
    DataCopy(draws, randG[first * kSteps], kSteps);
    SetFlag<HardEvent::MTE2_S>(0);
    DataCopy(columns, colG, kEdges);
    SetFlag<HardEvent::MTE2_S>(1);

    const auto* row = reinterpret_cast<const __ubuf__ int64_t*>(rows.GetPhyAddr());
    const auto* cols = reinterpret_cast<const __ubuf__ int64_t*>(columns.GetPhyAddr());
    const auto* random = reinterpret_cast<const __ubuf__ uint32_t*>(draws.GetPhyAddr());
    auto* output = reinterpret_cast<__ubuf__ int64_t*>(traces.GetPhyAddr());
    int64_t current = seedG.GetValue(first);
    output[0] = current;

    WaitFlag<HardEvent::MTE2_S>(0);
    uint32_t edge = Edge(row, current, random[0]);
    WaitFlag<HardEvent::MTE2_S>(1);
    uint32_t step = 0u;
    for (; step + 1u < kSteps; ++step) {
        if (edge >= kEdges) break;
        current = cols[edge];
        edge = Edge(row, current, random[step + 1u]);
        output[step + 1u] = current;
    }
    if (step + 1u == kSteps) {
        if (edge < kEdges) current = cols[edge];
        output[kSteps] = current;
    } else {
        for (uint32_t t = step + 1u; t <= kSteps; ++t) output[t] = current;
    }

    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopyPad(outG[first * kWidth], traces,
                DataCopyExtParams{1u, kLanes * kWidth * sizeof(int64_t), 0u, 0u, 0u});
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}
}

namespace RandomWalkGenericUnified {
using namespace AscendC;
using namespace RandomWalkRangeConfig;

constexpr uint64_t kImplicitBit = 1ULL << 52u;
constexpr uint64_t kFractionMask = kImplicitBit - 1u;
constexpr uint64_t kOne = 1023ULL << 52u;

__aicore__ inline uint64_t ShiftRightSticky(uint64_t value, uint32_t shift) {
    if (shift == 0u) return value;
    if (shift >= 64u) return value != 0u;
    return (value >> shift) | ((value << (64u - shift)) != 0u);
}

__aicore__ inline uint64_t EncodeRounded(uint64_t sig, uint64_t residue, uint64_t midpoint, int32_t exp) {
    sig += residue > midpoint || (residue == midpoint && (sig & 1u) != 0u);
    if (sig == (kImplicitBit << 1u)) {
        sig >>= 1u;
        ++exp;
    }
    return (static_cast<uint64_t>(exp) << 52u) | (sig & kFractionMask);
}

__aicore__ inline uint64_t AddWeight(uint64_t lhs, uint64_t rhs) {
    if (lhs < rhs) {
        const uint64_t prior = lhs;
        lhs = rhs;
        rhs = prior;
    }
    if (rhs == 0u) return lhs;
    int32_t exp = static_cast<int32_t>(lhs >> 52u);
    const uint32_t shift = exp - static_cast<int32_t>(rhs >> 52u);
    uint64_t extended = ((kImplicitBit | (lhs & kFractionMask)) << 3u) +
        ShiftRightSticky((kImplicitBit | (rhs & kFractionMask)) << 3u, shift);
    if ((extended & (kImplicitBit << 4u)) != 0u) {
        extended = ShiftRightSticky(extended, 1u);
        ++exp;
    }
    return EncodeRounded(extended >> 3u, extended & 7u, 4u, exp);
}

__aicore__ inline uint64_t ScaleTotal(uint64_t total, uint32_t draw) {
    const uint32_t drawExp = (draw >> 23u) & 255u;
    if (drawExp >= 127u) return total;
    uint64_t drawSig = draw & 0x7fffffu;
    int32_t offset = -126;
    if (drawExp != 0u) {
        drawSig |= 1u << 23u;
        offset = static_cast<int32_t>(drawExp) - 127;
    } else {
        if (drawSig == 0u) return 0u;
        do {
            drawSig <<= 1u;
            --offset;
        } while (drawSig < (1u << 23u));
    }
    const uint64_t totalSig = kImplicitBit | (total & kFractionMask);
    const uint64_t lowProduct = (totalSig & 0xffffffffu) * drawSig;
    const uint64_t highProduct = (totalSig >> 32u) * drawSig;
    const uint64_t low = lowProduct + (highProduct << 32u);
    const uint64_t high = (highProduct >> 32u) + (low < lowProduct);
    const uint32_t normalize = high >= (1u << 12u);
    const uint32_t shift = 23u + normalize;
    const uint64_t sig = (high << (64u - shift)) | (low >> shift);
    const uint64_t residue = low & ((1ULL << shift) - 1u);
    return EncodeRounded(sig, residue, 1ULL << (shift - 1u),
                         static_cast<int32_t>(total >> 52u) + offset + normalize);
}

__aicore__ inline uint32_t UniformIndex(uint32_t draw, uint32_t degree) {
    const uint32_t exp = (draw >> 23u) & 255u;
    if (exp < 102u) return 0u;
    if (exp >= 127u) return degree - 1u;
    const uint64_t sig = (draw & 0x7fffffu) | 0x800000u;
    return static_cast<uint32_t>((sig * degree) >> (150u - exp));
}

struct Row { uint32_t begin, end; };

template <typename T>
__aicore__ inline void Zero(T tensor, uint32_t words) {
    Duplicate(tensor, static_cast<uint32_t>(0), words);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
}

template <typename Rand>
class Walker {
public:
    __aicore__ inline void Init(GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand,
                                GM_ADDR out, GM_ADDR workspace, const RandomWalkTilingData &data) {
        data_ = data;
        useGm_ = data.membershipWords > kUbMembershipWords;
        seeds_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(seed), data.walkers);
        out_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(out), data.walkers * (data.steps + 1u));
        pipe_.InitBuffer(traceBuf_, kGenericGroupWalkers * (data.steps + 1u) * sizeof(int64_t));
        if (data.edges != 0u) {
            rows_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(rowptr), data.rows);
            cols_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(col), data.edges);
            draws_.SetGlobalBuffer(reinterpret_cast<__gm__ Rand *>(rand), data.walkers * data.steps);
            if (data.membershipWords != 0u) {
                if (useGm_) {
                    const uint32_t readyWords = ((data.membershipWords + 31u) / 32u + 7u) & ~7u;
                    auto *base = reinterpret_cast<__gm__ uint32_t *>(GetUserWorkspace(workspace));
                    external_.SetGlobalBuffer(base + GetBlockIdx() * data.membershipWords, data.membershipWords);
                    pipe_.InitBuffer(memberBuf_, readyWords * sizeof(uint32_t));
                    ready_ = memberBuf_.Get<uint32_t>();
                    Zero(ready_, readyWords);
                } else {
                    pipe_.InitBuffer(memberBuf_, data.membershipWords * sizeof(uint32_t));
                    local_ = memberBuf_.Get<uint32_t>();
                    Zero(local_, data.membershipWords);
                }
            }
        }
    }

    __aicore__ inline void Process() {
        const uint32_t core = GetBlockIdx();
        const uint32_t base = data_.groupsPerCore;
        const uint32_t extra = data_.extraGroupCores;
        const uint32_t begin = core * base + (core < extra ? core : extra);
        const uint32_t end = begin + base + (core < extra);
        const uint32_t width = data_.steps + 1u;
        const auto trace = traceBuf_.Get<int64_t>();
        for (uint32_t group = begin; group < end; ++group) {
            const uint32_t first = group * kGenericGroupWalkers;
            const uint32_t remaining = data_.walkers - first;
            const uint32_t count = remaining < kGenericGroupWalkers ? remaining : kGenericGroupWalkers;
            for (uint32_t lane = 0u; lane < count; ++lane) {
                Walk(first + lane, trace[lane * width]);
            }
            SetFlag<HardEvent::S_MTE3>(0);
            WaitFlag<HardEvent::S_MTE3>(0);
            DataCopyPad(out_[first * width], trace,
                        DataCopyExtParams{1u, count * width * 8u, 0u, 0u, 0u});
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);
        }
    }

private:
    __aicore__ inline bool ValidNode(int64_t node) const {
        return static_cast<uint64_t>(node) < data_.rows - 1u;
    }

    __aicore__ inline Row Neighbors(int64_t node) const {
        if (!ValidNode(node)) return {0u, 0u};
        const uint32_t n = static_cast<uint32_t>(node);
        const uint64_t begin = static_cast<uint64_t>(rows_.GetValue(n));
        const uint64_t end = static_cast<uint64_t>(rows_.GetValue(n + 1u));
        if (begin >= end || end > data_.edges) return {0u, 0u};
        return {static_cast<uint32_t>(begin), static_cast<uint32_t>(end)};
    }

    __aicore__ inline uint32_t ReadWord(uint32_t word) const {
        if (useGm_) {
            const uint32_t initialized = ready_.GetValue(word >> 5u);
            if ((initialized & (1u << (word & 31u))) == 0u) return 0u;
            return external_.GetValue(word);
        }
        return local_.GetValue(word);
    }

    __aicore__ inline void SetNeighbors(Row row, bool mark) {
        for (uint32_t edge = row.begin; edge < row.end; ++edge) {
            const int64_t node = cols_.GetValue(edge);
            if (!ValidNode(node)) continue;
            const uint32_t word = static_cast<uint32_t>(node) >> 5u;
            const uint32_t mask = 1u << (static_cast<uint32_t>(node) & 31u);
            const uint32_t before = ReadWord(word);
            const uint32_t after = mark ? (before | mask) : (before & ~mask);
            if (after == before) continue;
            if (useGm_) {
                external_.SetValue(word, after);
                const uint32_t group = word >> 5u;
                const uint32_t ready = ready_.GetValue(group);
                ready_.SetValue(group, ready | (1u << (word & 31u)));
            } else {
                local_.SetValue(word, after);
            }
        }
    }

    __aicore__ inline uint64_t Weight(int64_t node, int64_t prev) const {
        if (node == prev) return data_.returnWeightBits;
        if (ValidNode(node)) {
            const uint32_t n = static_cast<uint32_t>(node);
            if ((ReadWord(n >> 5u) & (1u << (n & 31u))) != 0u) return kOne;
        }
        return data_.outwardWeightBits;
    }

    __aicore__ inline uint64_t IntegerMass(int64_t node, int64_t prev) const {
        if (node == prev) return data_.returnMass;
        if (ValidNode(node)) {
            const uint32_t n = static_cast<uint32_t>(node);
            if ((ReadWord(n >> 5u) & (1u << (n & 31u))) != 0u) return data_.nearMass;
        }
        return data_.outwardMass;
    }

    __aicore__ inline uint32_t BiasedEdge(Row row, int64_t prev, uint32_t draw) {
        if (marked_ != prev) {
            if (marked_ >= 0) SetNeighbors(Neighbors(marked_), false);
            SetNeighbors(Neighbors(prev), true);
            marked_ = prev;
        }
        if (data_.nearMass != 0u) {
            uint64_t total = 0u;
            for (uint32_t edge = row.begin; edge < row.end; ++edge)
                total += IntegerMass(cols_.GetValue(edge), prev);
            const uint32_t exponent = (draw >> 23u) & 255u;
            uint64_t target = 0u;
            if (exponent >= 127u) target = total - 1u;
            else if (exponent >= 98u) target = ((((draw & 0x7fffffu) | 0x800000u) * total) >> (150u - exponent));
            uint64_t prefix = 0u;
            for (uint32_t edge = row.begin; edge < row.end; ++edge) {
                prefix += IntegerMass(cols_.GetValue(edge), prev);
                if (prefix > target) return edge;
            }
            return row.end - 1u;
        }
        uint64_t total = 0u;
        for (uint32_t edge = row.begin; edge < row.end; ++edge)
            total = AddWeight(total, Weight(cols_.GetValue(edge), prev));
        const uint64_t threshold = ScaleTotal(total, draw);
        uint64_t prefix = 0u;
        for (uint32_t edge = row.begin; edge < row.end; ++edge) {
            prefix = AddWeight(prefix, Weight(cols_.GetValue(edge), prev));
            if (prefix > threshold) return edge;
        }
        return row.end - 1u;
    }

    __aicore__ inline void Walk(uint32_t walker, const LocalTensor<int64_t> &trace) {
        int64_t node = seeds_.GetValue(walker);
        const uint32_t steps = data_.steps;
        trace.SetValue(0, node);
        if (data_.edges == 0u) {
            for (uint32_t step = 1u; step <= steps; ++step) trace.SetValue(step, node);
            return;
        }
        int64_t prev = -1;
        for (uint32_t step = 0u; step < steps; ++step) {
            const Row row = Neighbors(node);
            if (row.begin == row.end) {
                for (uint32_t tail = step + 1u; tail <= steps; ++tail) trace.SetValue(tail, node);
                break;
            }
            uint32_t edge = row.begin;
            if (row.end - row.begin > 1u) {
                const float draw = static_cast<float>(draws_.GetValue(walker * steps + step));
                union { float f; uint32_t u; } bits;
                bits.f = draw;
                if (data_.membershipWords != 0u && prev >= 0) {
                    edge = BiasedEdge(row, prev, bits.u);
                } else {
                    edge = row.begin + UniformIndex(bits.u, row.end - row.begin);
                }
            }
            prev = node;
            node = cols_.GetValue(edge);
            trace.SetValue(step + 1u, node);
        }
    }

    RandomWalkTilingData data_;
    TPipe pipe_;
    TBuf<TPosition::VECCALC> traceBuf_, memberBuf_;
    LocalTensor<uint32_t> local_, ready_;
    GlobalTensor<uint32_t> external_;
    GlobalTensor<int64_t> rows_, cols_, seeds_, out_;
    GlobalTensor<Rand> draws_;
    int64_t marked_ = -1;
    bool useGm_ = false;
};
}

using namespace AscendC;

template <typename DT_RAND, uint32_t PATH_ID>
__global__ __aicore__ __attribute__((aligned(64))) void random_walk(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand,
    GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(RandomWalkTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if constexpr (PATH_ID == 0u) {
        MicroUniformShort::Run(rowptr, col, seed, rand, out);
    } else if constexpr (PATH_ID == 1u) {
        MicroUniformStep1::Run(rowptr, col, seed, rand, out);
    } else if constexpr (PATH_ID == 2u) {
        MediumUniformFloat::Run(rowptr, col, seed, rand, out);
    } else if constexpr (PATH_ID == 3u) {
        SmallReturnWide::Run(rowptr, col, seed, rand, out);
    } else if constexpr (PATH_ID == 4u) {
        LargeUniformFloat::Run(rowptr, col, seed, rand, out);
    } else if constexpr (PATH_ID == 5u) {
        MediumOutwardBatch::Run(rowptr, col, seed, rand, out, workspace);
    } else if constexpr (PATH_ID == 6u) {
        MediumUniformHalf::Run(rowptr, col, seed, rand, out);
    } else if constexpr (PATH_ID == 7u) {
        SmallUniformWide::Run(rowptr, col, seed, rand, out);
    } else if constexpr (PATH_ID == 8u) {
        GET_TILING_DATA_WITH_STRUCT(RandomWalkTilingData, runtime, tiling);
        RandomWalkFourLarge::Walker<DT_RAND, RandomWalkRangeConfig::kFourLarge,
                                    RandomWalkRangeConfig::kReadGm, 1u, false> walker;
        walker.Init(rowptr, col, seed, rand, out, workspace, runtime);
        walker.Process();
    } else if constexpr (PATH_ID == 9u) {
        MediumUniformSingle::Run(rowptr, col, seed, rand, out);
    } else if constexpr (PATH_ID == 10u) {
        SmallOutwardStep1::Run(rowptr, col, seed, rand, out);
    } else if constexpr (PATH_ID == 11u) {
        RandomWalkTinyMask::Run<4u>(rowptr, col, seed, rand, out);
    } else if constexpr (PATH_ID == 12u) {
        MediumUniformBatch::Run(rowptr, col, seed, rand, out);
    } else if constexpr (PATH_ID == 13u) {
        MicroUniformDeep::Run(rowptr, col, seed, rand, out);
    } else if constexpr (PATH_ID == 14u) {
        RandomWalkSmallForward::Run(rowptr, col, seed, rand, out);
    } else {
        static_assert(PATH_ID == RandomWalkRangeConfig::kGenericPath, "Unsupported PATH_ID");
        GET_TILING_DATA_WITH_STRUCT(RandomWalkTilingData, runtime, tiling);
        RandomWalkGenericUnified::Walker<DT_RAND> walker;
        walker.Init(rowptr, col, seed, rand, out, workspace, runtime);
        walker.Process();
    }
}

#if defined(TILING_KEY_VAR) && (TILING_KEY_VAR == 1280ULL || \
    ((TILING_KEY_VAR >> 8) != 8ULL && (TILING_KEY_VAR >> 8) != 15ULL && \
     !defined(ASCENDC_DUMP) && !defined(ASCENDC_TIME_STAMP_ON) && \
     (!defined(ASCENDC_OOM) || ASCENDC_OOM != 1) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)))
namespace AscendC {
__aicore__ inline void RandomWalkSkipWorkspaceInit(GM_ADDR) {}
__aicore__ inline GM_ADDR RandomWalkPassWorkspace(GM_ADDR workspace) {
    return workspace;
}
}
#define SetSysWorkspaceForce RandomWalkSkipWorkspaceInit
#define GetUserWorkspace RandomWalkPassWorkspace
#endif
