#include "kernel_operator.h"
#include "gather_coo_tiling.h"
#include "tiling_key_gather_coo.h"

using namespace AscendC;

static __aicore__ inline uint32_t AlignBlock(uint32_t bytes) {
    return (bytes + 31) / 32 * 32;
}

static __aicore__ inline void GatherShortResident16(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                                   uint32_t tableBytes, uint32_t begin, uint32_t count) {
    if (count == 0U) return;
    constexpr uint32_t rowBytes = 16;
    constexpr uint32_t rowWords = rowBytes / sizeof(int32_t);
    const uint32_t words = count * rowWords;
    const uint32_t paddedRows = (count + 7U) & ~7U;
    const uint32_t paddedWords = paddedRows * rowWords;
    const uint32_t tileBytes = paddedRows * rowBytes;
    const uint32_t indexBase = AlignBlock(tableBytes);
    const uint32_t scratchBase = indexBase + paddedRows * sizeof(int32_t);
    GlobalTensor<int32_t> source, indices, output;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(src));
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(out));
    SetMaskNorm();
    LocalTensor<int32_t> table(TPosition::VECCALC, 0, indexBase / 4);
    LocalTensor<int32_t> indexTile(TPosition::VECCALC, indexBase, paddedRows);
    LocalTensor<int32_t> offsets(TPosition::VECCALC, scratchBase, tileBytes / 4);
    LocalTensor<int32_t> tmp(TPosition::VECCALC, scratchBase + tileBytes, (2 * tileBytes) / 4);
    LocalTensor<int32_t> features(TPosition::VECCALC, scratchBase + 3 * tileBytes, tileBytes / 4);
    LocalTensor<int32_t> columns(TPosition::VECCALC, scratchBase + 4 * tileBytes, 64);
    LocalTensor<uint32_t> maskBuf(TPosition::VECCALC, scratchBase + 4 * tileBytes + 256, 8);
    const DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    if (((begin | count) & 7U) == 0U) DataCopy(indexTile, indices[begin], count);
    else DataCopyPad(indexTile, indices[begin], {1, count * 4, 0, 0, 0},
                     DataCopyPadExtParams<int32_t>{true, 0, uint8_t(paddedRows - count), 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if ((tableBytes & 31U) == 0U) DataCopy(table, source, tableBytes / 4);
    else DataCopyPad(table, source, {1, tableBytes, 0, 0, 0}, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    auto col64 = columns.ReinterpretCast<uint64_t>();
    constexpr uint64_t c0 = 0ULL | (4ULL << 32), c1 = 8ULL | (12ULL << 32);
    col64.SetValue(0, c0); col64.SetValue(1, c1); col64.SetValue(2, c0); col64.SetValue(3, c1);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Adds(columns, columns, int32_t(0), uint64_t(64), uint8_t(1), UnaryRepeatParams{1, 0, 8, 0});
    Duplicate(maskBuf, uint32_t(0x0F0F0F0FU), 8);
    SetVectorMask<int32_t>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Muls<int32_t, false>(indexTile, indexTile, int32_t(rowBytes), 64, uint8_t((paddedRows + 63U) >> 6), UnaryRepeatParams{1, 1, 8, 8});
    PipeBarrier<PIPE_V>();
    Brcb(tmp, indexTile, uint8_t(paddedRows / 8), BrcbRepeatParams{1, 8});
    PipeBarrier<PIPE_V>();
    uint64_t rsvd = 0;
    GatherMask(offsets.ReinterpretCast<uint32_t>(), tmp.ReinterpretCast<uint32_t>(),
               maskBuf, false, 0, GatherMaskParams{1, uint16_t(paddedRows / 8), 8, 0}, rsvd);
    SetVectorMask<int32_t>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    PipeBarrier<PIPE_V>();
    Add<int32_t, false>(offsets, offsets, columns, 64, uint8_t((paddedWords + 63U) >> 6), BinaryRepeatParams{1, 1, 1, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Gather(features, table, offsets.ReinterpretCast<uint32_t>(), uint32_t(0), words);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (((begin | count) & 1U) == 0U) DataCopy(output[uint64_t(begin) * rowWords], features, words);
    else DataCopyPad(output[uint64_t(begin) * rowWords], features, {1, count * rowBytes, 0, 0, 0});
}

static __aicore__ inline void GatherShortRow32Table(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                                   uint32_t tableBytes,
                                                   uint32_t begin, uint32_t end) {
    const uint32_t count = end - begin;
    const uint32_t indexBytes = AlignBlock(count * sizeof(int32_t));
    const uint32_t paddedRows = indexBytes / sizeof(int32_t);
    GlobalTensor<uint16_t> source, output;
    GlobalTensor<int32_t> indices;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(src));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(out));
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index));
    SetMaskNorm();
    LocalTensor<uint16_t> table(TPosition::VECIN, 0, tableBytes >> 1);
    LocalTensor<int32_t> offsets(TPosition::VECCALC, tableBytes, paddedRows);
    LocalTensor<uint16_t> features(TPosition::VECOUT, tableBytes + indexBytes, paddedRows << 4);
    if (((begin | count) & 7U) == 0U) DataCopy(offsets, indices[begin], count);
    else DataCopyPad(offsets, indices[begin], {1, count << 2, 0, 0, 0},
                DataCopyPadExtParams<int32_t>{true, 0, uint8_t(paddedRows - count), 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DataCopy(table, source, tableBytes >> 1);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Muls<int32_t, false>(offsets, offsets, int32_t(32), 64, uint8_t((paddedRows + 63U) >> 6), UnaryRepeatParams{1, 1, 8, 8});
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Gatherb(features, table, offsets.ReinterpretCast<uint32_t>(), uint8_t((count + 7U) >> 3), {1, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(output[uint64_t(begin) << 4], features, count << 4);
}

static __aicore__ inline void GatherShort128Table(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                                  uint32_t tableBytes, uint32_t begin, uint32_t count) {
    if (count == 0U) return;
    constexpr uint32_t rowWords = 64U;
    const uint32_t cPad = (count + 7U) & ~7U;
    const uint32_t featBytes = cPad << 7;
    const uint32_t indexBase = tableBytes + featBytes;
    const uint32_t mapBase = indexBase + (cPad << 2);
    const uint32_t cBlocks = cPad << 2, mapBytes = cBlocks << 2;
    SetMaskNorm();
    LocalTensor<uint16_t> table(TPosition::VECIN, 0, tableBytes >> 1);
    LocalTensor<int32_t> indexTile(TPosition::VECCALC, indexBase, cPad);
    {
        GlobalTensor<uint16_t> source; GlobalTensor<int32_t> indices;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(src));
        indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index));
        if (((begin | count) & 7U) == 0U) DataCopy(indexTile, indices[begin], count);
        else DataCopyPad(indexTile, indices[begin], {1, count * 4U, 0, 0, 0},
                         DataCopyPadExtParams<int32_t>{true, 0, uint8_t(cPad - count), 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        DataCopy(table, source, tableBytes >> 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }
    LocalTensor<int32_t> blockOffsets(TPosition::VECCALC, mapBase, cBlocks);
    LocalTensor<int32_t> tmp(TPosition::VECCALC, mapBase + mapBytes, cPad << 3);
    LocalTensor<int32_t> columns(TPosition::VECCALC, mapBase + 3U * mapBytes, 64);
    LocalTensor<uint32_t> maskBuf(TPosition::VECCALC, mapBase + 3U * mapBytes + 256U, 8);
    auto c64 = columns.ReinterpretCast<uint64_t>();
    constexpr uint64_t p0 = 0ULL | (32ULL << 32), p1 = 64ULL | (96ULL << 32);
    c64.SetValue(0, p0); c64.SetValue(1, p1); c64.SetValue(2, p0); c64.SetValue(3, p1);
    SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Adds(columns, columns, int32_t(0), uint64_t(64), uint8_t(1), UnaryRepeatParams{1, 0, 8, 0});
    Duplicate(maskBuf, uint32_t(0x0F0F0F0FU), 8);
    SetVectorMask<int32_t>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Muls<int32_t, false>(indexTile, indexTile, int32_t(128), 64, uint8_t((cPad + 63U) >> 6), UnaryRepeatParams{1, 1, 8, 8});
    PipeBarrier<PIPE_V>();
    Brcb(tmp, indexTile, uint8_t(cPad >> 3), BrcbRepeatParams{1, 8});
    PipeBarrier<PIPE_V>();
    uint64_t rsvd = 0;
    GatherMask(blockOffsets.ReinterpretCast<uint32_t>(), tmp.ReinterpretCast<uint32_t>(),
               maskBuf, false, 0, GatherMaskParams{1, uint16_t(cPad >> 3), 8, 0}, rsvd);
    SetVectorMask<int32_t>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    PipeBarrier<PIPE_V>();
    Add<int32_t, false>(blockOffsets, blockOffsets, columns, 64, uint8_t((cBlocks + 63U) >> 6), BinaryRepeatParams{1, 1, 1, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    LocalTensor<uint16_t> features(TPosition::VECOUT, tableBytes, featBytes >> 1);
    GlobalTensor<uint16_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(out));
    const uint32_t h0 = (count >= 64U) ? ((count >= 128U) ? 32U : 16U) : count;
    const uint32_t h0Blocks = (h0 < count ? h0 : cPad) << 2;
    const uint32_t h0Words = h0 << 6;
    Gatherb(features, table, blockOffsets.ReinterpretCast<uint32_t>(), uint8_t(h0Blocks >> 3), {1, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (h0 < count) {
        Gatherb(features[h0Words], table, blockOffsets[h0Blocks].ReinterpretCast<uint32_t>(), uint8_t((cBlocks - h0Blocks) >> 3), {1, 8});
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    }
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(output[uint64_t(begin) * rowWords], features, h0Words);
    if (h0 < count) {
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        DataCopy(output[uint64_t(begin + h0) << 6], features[h0Words], (count - h0) << 6);
    }
}

static __aicore__ inline void GatherShortContigTable(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                                     uint32_t tableBytes, uint32_t begin, uint32_t count) {
    if (count == 0U) return;
    constexpr uint32_t rowBytes = 256U, rowBlocks = 8U, rowWords = 128U;
    const uint32_t cPad = (count + 7U) & ~7U;
    const uint32_t featBytes = cPad << 8;
    const uint32_t indexBase = tableBytes + featBytes;
    const uint32_t mapBase = indexBase + (cPad << 2);
    const uint32_t cBlocks = cPad << 3, mapBytes = cBlocks << 2;
    SetMaskNorm();
    LocalTensor<uint16_t> table(TPosition::VECIN, 0, tableBytes >> 1);
    LocalTensor<int32_t> indexTile(TPosition::VECCALC, indexBase, cPad);
    {
        GlobalTensor<uint16_t> source; GlobalTensor<int32_t> indices;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(src));
        indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index));
        if (((begin | count) & 7U) == 0U) DataCopy(indexTile, indices[begin], count);
        else DataCopyPad(indexTile, indices[begin], {1, count * 4U, 0, 0, 0},
                         DataCopyPadExtParams<int32_t>{true, 0, uint8_t(cPad - count), 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        DataCopy(table, source, tableBytes >> 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }
    LocalTensor<int32_t> blockOffsets(TPosition::VECCALC, mapBase, cBlocks);
    LocalTensor<int32_t> columns(TPosition::VECCALC, mapBase + mapBytes, 64);
    auto c64 = columns.ReinterpretCast<uint64_t>();
    c64.SetValue(0, 0ULL | (32ULL << 32));    c64.SetValue(1, 64ULL | (96ULL << 32));
    c64.SetValue(2, 128ULL | (160ULL << 32)); c64.SetValue(3, 192ULL | (224ULL << 32));
    SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Adds(columns, columns, int32_t(0), uint64_t(64), uint8_t(1), UnaryRepeatParams{1, 0, 8, 0});
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Muls<int32_t, false>(indexTile, indexTile, int32_t(256), 64, uint8_t((cPad + 63U) >> 6), UnaryRepeatParams{1, 1, 8, 8});
    PipeBarrier<PIPE_V>();
    Brcb(blockOffsets, indexTile, uint8_t(cPad >> 3), BrcbRepeatParams{1, 8});
    PipeBarrier<PIPE_V>();
    Add<int32_t, false>(blockOffsets, blockOffsets, columns, 64, uint8_t(cBlocks >> 6), BinaryRepeatParams{1, 1, 1, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    LocalTensor<uint16_t> features(TPosition::VECOUT, tableBytes, featBytes >> 1);
    GlobalTensor<uint16_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(out));
    const uint32_t h0 = (count >= 64U) ? ((count >= 128U) ? 32U : 16U) : count;
    const uint32_t h0Blocks = (h0 < count) ? (h0 << 3) : cBlocks;
    const uint32_t h0Words = h0 << 7;
    Gatherb(features, table, blockOffsets.ReinterpretCast<uint32_t>(), uint8_t(h0Blocks >> 3), {1, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (h0 < count) {
        Gatherb(features[h0Words], table, blockOffsets[h0Blocks].ReinterpretCast<uint32_t>(), uint8_t((cBlocks - h0Blocks) >> 3), {1, 8});
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    }
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(output[uint64_t(begin) << 7], features, h0Words);
    if (h0 < count) {
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        DataCopy(output[uint64_t(begin + h0) << 7], features[h0Words], (count - h0) << 7);
    }
}

// Scalar UB packing preserves raw bits at arbitrary byte alignments.
static __aicore__ inline void CopyUbBytes(LocalTensor<int8_t> dst,LocalTensor<int8_t> src,
    uint32_t d,uint32_t s,uint32_t bytes){
    uint32_t i=0; do{dst.SetValue(d+i,src.GetValue(s+i));}while(++i<bytes);
}

template <int = 0>
__aicore__ __attribute__((noinline, minsize)) void GatherFromLocalTable(GM_ADDR src, GM_ADDR index, GM_ADDR out,
    const GatherCooTilingData &plan,uint32_t begin,uint32_t end) {
    const uint32_t tbRaw = plan.tableBytes & 0x0FFFFFFFU;
    const bool bypassY = (plan.tableBytes & 0x20000000U) != 0U;
    const uint32_t W=plan.rowBytes, tb=AlignBlock(tbRaw);
    const bool odd = (W & 1U) != 0U;
    const bool blk = !odd && ((W & 31U) == 0U), w32 = !blk && (W & 3U) == 0U;
    const uint32_t eW = odd ? (W << 1) : W;
    const uint32_t eb = blk ? 32U : (w32 ? 4U : 2U);
    const uint32_t lanes = odd ? W : (blk ? (W >> 5) : (w32 ? (W >> 2) : (W >> 1)));
    const uint32_t tOff = odd ? tb : 0U, tBase = odd ? (tb + (tb << 1)) : tb;
    uint32_t tile = (W == 1U) ? 4096U : plan.tileRows;
    while (tile > 1U && W > 1U) {
        const uint32_t tp = blk ? ((tile + 7U) & ~7U) : tile;
        const uint32_t obT = lanes > 1U ? AlignBlock(tp * lanes * 4U) : 0U;
        const uint32_t fbT = AlignBlock(tp * eW), f8T = odd ? AlignBlock(tp * W) : 0U;
        if (tBase + 3U * obT + fbT + f8T + AlignBlock(tp * 4U) <= 188320U && (!blk || tp * lanes <= 2040U)) break;
        tile >>= 1;
    }
    const uint32_t tPad = blk ? ((tile + 7U) & ~7U) : tile;
    const bool strided64 = blk && (lanes == 2U);
    const uint32_t ob = (lanes > 1U && !strided64) ? AlignBlock(tPad * lanes * 4U) : 0U;
    const uint32_t fb = AlignBlock(tPad * eW), f8 = odd ? AlignBlock(tPad * W) : 0U;
    const bool dbl = (tBase + 3U * ob + 2U * (fb + f8) + 256U <= 188320U);
    const uint32_t fSlots = dbl ? 2U : 1U;
    const uint32_t idBase = tBase + ob + ob + ob + fSlots * (fb + f8);
    const uint32_t maxIdx = ((188320U - idBase) >> 2) & ~7U;
    GlobalTensor<int8_t> sourceB, outputB;
    GlobalTensor<int32_t> indices;
    sourceB.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(src));
    outputB.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out));
    if (bypassY) outputB.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(index));
    SetMaskNorm();
    LocalTensor<int8_t> table8(TPosition::VECCALC, 0, tb);
    LocalTensor<uint16_t> table(TPosition::VECCALC, tOff, odd ? tb : (tb >> 1));
    LocalTensor<int32_t> offsets(TPosition::VECCALC, tBase, ob >> 2);
    LocalTensor<int32_t> rowMap(TPosition::VECCALC, tBase + ob, ob >> 2);
    LocalTensor<int32_t> columns(TPosition::VECCALC, tBase + ob + ob, ob >> 2);
    LocalTensor<uint16_t> features(TPosition::VECCALC, tBase + ob + ob + ob, (fSlots * fb) >> 1);
    LocalTensor<int8_t> feat8(TPosition::VECCALC, tBase + ob + ob + ob + fSlots * fb, odd ? (fSlots * f8) : 32U);
    LocalTensor<int32_t> ids(TPosition::VECCALC, idBase, maxIdx);
    DataCopyPad(table8, sourceB, {1, tbRaw, 0, 0, 0}, DataCopyPadExtParams<int8_t>{false, 0, 0, 0});
    if (odd) {
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(table.ReinterpretCast<half>(), table8, RoundMode::CAST_NONE, tb); PipeBarrier<PIPE_V>();
    }
    if (lanes > 1U && !strided64) {
        uint32_t seed = 1U;
        while ((seed * lanes) & 7U) seed <<= 1;
        if (seed > tPad) seed = tPad;
        const uint32_t seedElems = seed * lanes;
        for (uint32_t i = 0, rOff = 0, cOff = 0; i < seedElems; ++i) {
            rowMap.SetValue(i, int32_t(rOff)); columns.SetValue(i, int32_t(cOff));
            cOff += eb; if (cOff == eW) { cOff = 0U; rOff += 4U; }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
        for (uint32_t filled = seed; filled < tPad;) {
            const uint32_t nr = tPad - filled < filled ? tPad - filled : filled;
            Adds(rowMap[filled * lanes], rowMap, int32_t(filled << 2), nr * lanes);
            Adds(columns[filled * lanes], columns, int32_t(0), nr * lanes);
            PipeBarrier<PIPE_V>(); filled += nr;
        }
    }
    uint32_t tStep = 0U;
    for (uint32_t chunk = begin; chunk < end; chunk += maxIdx) {
        const uint32_t left = end - chunk, idxCnt = left < maxIdx ? left : maxIdx, idxPad = (idxCnt + 7U) & ~7U;
        if (((chunk | idxCnt) & 7U) == 0U) DataCopy(ids, indices[chunk], idxCnt);
        else DataCopyPad(ids, indices[chunk], {1, idxCnt * 4U, 0, 0, 0}, DataCopyPadExtParams<int32_t>{true, 0, uint8_t(idxPad - idxCnt), 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Muls(ids, ids, int32_t(eW), idxPad); PipeBarrier<PIPE_V>();
        for (uint32_t off = 0U; off < idxCnt; off += tile, ++tStep) {
            const uint32_t row = chunk + off, count = idxCnt - off < tile ? idxCnt - off : tile;
            const uint32_t cUse = blk ? ((count + 7U) & ~7U) : count, n = cUse * lanes;
            const uint32_t r = dbl ? (tStep & 1U) : 0U;
            if (dbl && tStep >= 2U) wait_flag(PIPE_MTE3, PIPE_V, event_t(r));
            auto actF = features[r * (fb >> 1)];
            auto offSrc = ids[off];
            if (lanes > 1U && !strided64) {
                Gather(offsets, ids[off], rowMap.ReinterpretCast<uint32_t>(), uint32_t(0), n); PipeBarrier<PIPE_V>();
                Add(offsets, offsets, columns, n); PipeBarrier<PIPE_V>();
                offSrc = offsets;
            }
            if (strided64) {
                Gatherb(actF, table, offSrc.ReinterpretCast<uint32_t>(), uint8_t(cUse >> 3), {2, 16});
                Gatherb(actF[16], table[16], offSrc.ReinterpretCast<uint32_t>(), uint8_t(cUse >> 3), {2, 16});
            } else if (blk) Gatherb(actF, table, offSrc.ReinterpretCast<uint32_t>(), uint8_t(n >> 3), {1, 8});
            else if (w32) Gather(actF.ReinterpretCast<uint32_t>(), table.ReinterpretCast<uint32_t>(), offSrc.ReinterpretCast<uint32_t>(), uint32_t(0), n);
            else Gather(actF, table, offSrc.ReinterpretCast<uint32_t>(), uint32_t(0), n);
            if (odd) { PipeBarrier<PIPE_V>(); Cast(feat8[r * f8], actF.ReinterpretCast<half>(), RoundMode::CAST_RINT, n); }
            set_flag(PIPE_V, PIPE_MTE3, event_t(r)); wait_flag(PIPE_V, PIPE_MTE3, event_t(r));
            const uint64_t gOutOff = uint64_t(row) * W; const uint32_t oBytes = count * W;
            if (((gOutOff | oBytes) & 31U) == 0U) DataCopy(outputB[gOutOff], odd ? feat8[r * f8] : actF.ReinterpretCast<int8_t>(), oBytes);
            else DataCopyPad(outputB[gOutOff], odd ? feat8[r * f8] : actF.ReinterpretCast<int8_t>(), {1, oBytes, 0, 0, 0});
            if (dbl) set_flag(PIPE_MTE3, PIPE_V, event_t(r));
            else { set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); }
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
    if (dbl) {
        if (tStep >= 1U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        if (tStep >= 2U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
}
template __aicore__ void GatherFromLocalTable<0>(GM_ADDR, GM_ADDR, GM_ADDR, const GatherCooTilingData &, uint32_t, uint32_t);



static __aicore__ inline void GatherPackedOdd(GM_ADDR src,GM_ADDR index,GM_ADDR out,
    uint32_t width,uint32_t begin,uint32_t end,uint32_t tile) {
    const uint32_t stride=AlignBlock(width),pb=AlignBlock(tile*stride),fb=AlignBlock(tile*width);
    GlobalTensor<int8_t> source,output;GlobalTensor<int32_t> indices;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(src));output.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out));
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(index));InitSocState();
    LocalTensor<int8_t> padded(TPosition::VECCALC,0,pb);
    LocalTensor<int8_t> packed(TPosition::VECCALC,pb,fb);
    LocalTensor<int32_t> ids(TPosition::VECCALC,pb+fb,AlignBlock(tile*4)/4);
    for(uint32_t row=begin;row<end;row+=tile){
        const uint32_t remaining=end-row,count=remaining<tile?remaining:tile;
        DataCopyPad(ids,indices[row],{1,count*4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for(uint32_t slot=0;slot<count;++slot)
            DataCopyPad(padded[slot*stride],source[uint64_t(uint32_t(ids.GetValue(slot)))*width],{1,width,0,0,0},DataCopyPadExtParams<int8_t>{false,0,0,0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for(uint32_t slot=0;slot<count;++slot)CopyUbBytes(packed,padded,slot*width,slot*stride,width);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(output[uint64_t(row)*width],packed,{1,count*width,0,0,0});
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
}

static __aicore__ inline void GatherPackedRows(GM_ADDR src, GM_ADDR index, GM_ADDR out,
    uint32_t rowBytes, uint32_t begin, uint32_t end, uint32_t tileRows) {
    if (rowBytes % 2 != 0) { GatherPackedOdd(src,index,out,rowBytes,begin,end,tileRows); return; }
    const uint32_t stride = AlignBlock(rowBytes), strideBlocks = stride / 32;
    const uint16_t repeats = (tileRows * stride + 255) / 256;
    const uint32_t paddedBytes = repeats * 256, packedBytes = AlignBlock(tileRows * rowBytes);
    const uint32_t slotBytes = paddedBytes + packedBytes, maskBytes = repeats * 32;
    GlobalTensor<uint16_t> source, output;
    GlobalTensor<int32_t> indices;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(src));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(out));
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index));
    InitSocState();
    LocalTensor<uint16_t> buffers(TPosition::VECCALC, 0, slotBytes);
    LocalTensor<uint16_t> mask(TPosition::VECCALC, 2 * slotBytes, maskBytes / 2);
    LocalTensor<int32_t> indexTile(TPosition::VECCALC, 2 * slotBytes + maskBytes,
        AlignBlock(tileRows * 4) / 4);
    Duplicate(mask.ReinterpretCast<int16_t>(), int16_t(-1), maskBytes / 2);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const uint16_t lastBlockMask = (1U << ((rowBytes % 32) / 2)) - 1;
    for (uint32_t slot = 0; slot < tileRows; ++slot) {
        const uint32_t lastBlock = (slot + 1) * strideBlocks - 1;
        mask.SetValue(lastBlock / 8 * 16 + lastBlock % 8, lastBlockMask);
    }
    for (uint32_t block = tileRows * strideBlocks; block < uint32_t(repeats) * 8; ++block)
        mask.SetValue(block / 8 * 16 + block % 8, uint16_t(0));
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    const DataCopyPadExtParams<uint16_t> pad{false, 0, 0, 0};
    uint32_t step = 0;
    for (uint32_t row = begin; row < end; row += tileRows, ++step) {
        const uint32_t remaining = end - row, count = remaining < tileRows ? remaining : tileRows;
        auto padded = buffers[(step & 1) * (slotBytes / 2)];
        auto packed = padded[paddedBytes / 2];
        if (step >= 2) {
            if (step & 1) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            else WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        DataCopyPad(indexTile, indices[row], {1, count * 4, 0, 0, 0},
            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const bool tileHit=false;
        if(!tileHit){
        uint32_t slot = 0;
        for (; slot + 3 < count; slot += 4) {
            const uint64_t a=uint64_t(uint32_t(indexTile.GetValue(slot)))*(rowBytes/2), b=uint64_t(uint32_t(indexTile.GetValue(slot+1)))*(rowBytes/2);
            const uint64_t c=uint64_t(uint32_t(indexTile.GetValue(slot+2)))*(rowBytes/2), d=uint64_t(uint32_t(indexTile.GetValue(slot+3)))*(rowBytes/2);
            DataCopyPad(padded[slot*(stride/2)],source[a],{1,rowBytes,0,0,0},pad);
            DataCopyPad(padded[(slot+1)*(stride/2)],source[b],{1,rowBytes,0,0,0},pad);
            DataCopyPad(padded[(slot+2)*(stride/2)],source[c],{1,rowBytes,0,0,0},pad);
            DataCopyPad(padded[(slot+3)*(stride/2)],source[d],{1,rowBytes,0,0,0},pad);
        }
        for (; slot < count; ++slot) {
            const uint64_t offset = uint64_t(uint32_t(indexTile.GetValue(slot))) * (rowBytes / 2);
            DataCopyPad(padded[slot * (stride / 2)], source[offset], {1, rowBytes, 0, 0, 0}, pad);
        }
        if (count != tileRows) {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t block = count * strideBlocks; block < uint32_t(repeats) * 8; ++block)
                mask.SetValue(block / 8 * 16 + block % 8, uint16_t(0));
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        uint64_t retained = 0;
        GatherMask(packed, padded, mask, false, 0, {1, repeats, 8, 1}, retained);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        }
        DataCopyPad(output[uint64_t(row) * (rowBytes / 2)], packed, {1, count * rowBytes, 0, 0, 0});
        if (remaining > 2 * tileRows) {
            if (step & 1) SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            else SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

static __aicore__ __attribute__((noinline, minsize)) bool GatherFromIndexWindow(GM_ADDR src, GM_ADDR out,
                                                    LocalTensor<int32_t> &indices,
                                                    uint32_t begin, uint32_t end,
                                                    uint32_t featureBytes, uint32_t rowBytes) {
    const uint32_t coreRows = end - begin, sh = (rowBytes == 256U) ? 9U : 8U;
    const uint32_t maxRows = featureBytes >> sh;
    const uint32_t lim = maxRows < (coreRows << 1) ? maxRows : (coreRows << 1);
    int32_t low = indices.GetValue(0), high = low;
    if (coreRows >= 8U) {
        const int32_t a = indices.GetValue(coreRows >> 2), b = indices.GetValue(coreRows >> 1), c = indices.GetValue(coreRows - 1U);
        int32_t sLo = low < a ? low : a, sHi = low > a ? low : a;
        if (b < sLo) sLo = b; else if (b > sHi) sHi = b;
        if (c < sLo) sLo = c; else if (c > sHi) sHi = c;
        if (uint32_t(sHi - sLo) >= lim) return false;
    }
    for(uint32_t i=1U;i<coreRows;++i){
        const int32_t v=indices.GetValue(i);
        if(v<low) low=v; else if(v>high) high=v;
    }
    if (uint32_t(high - low) >= lim) return false;
    const uint32_t tableBytes = uint32_t(high - low + 1) * rowBytes;
    const uint32_t rowBlocks = rowBytes >> 5, rowWords = rowBytes >> 1;
    const uint32_t tileRows = ((featureBytes - tableBytes) >> (sh - 1U)) & ~7U;
    if (tileRows < 8U) return false;
    const uint32_t cAll = (coreRows + 7U) & ~7U;
    for(uint32_t slot=coreRows;slot<cAll;++slot) indices.SetValue(slot,low);
    GlobalTensor<uint16_t> source,output;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(src));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(out));
    LocalTensor<uint16_t> table(TPosition::VECIN,0,tableBytes>>1), features(TPosition::VECOUT,tableBytes,tileRows*rowWords);
    DataCopy(table,source[uint64_t(low)*rowWords],tableBytes>>1);
    SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Adds(indices,indices,-low,cAll); PipeBarrier<PIPE_V>();
    Muls(indices,indices,int32_t(rowBytes),cAll); PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const GatherRepeatParams gp{uint8_t(rowBlocks),uint8_t(8U*rowBlocks)};
    for(uint32_t row=begin;row<end;row+=tileRows){
        const uint32_t remaining=end-row,count=remaining<tileRows?remaining:tileRows,cPad=(count+7U)&~7U;
        uint32_t b = 0U;
        do { Gatherb(features[b*16U],table[b*16U],indices[row-begin].ReinterpretCast<uint32_t>(),uint8_t(cPad>>3),gp); } while (++b < rowBlocks);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(output[uint64_t(row)*rowWords],features,count*rowWords);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    return true;
}

// Host proves aligned rows, complete indices, and signed32 word offsets.
// STATIC128 removes all runtime row/tile multiplications for the hot 128B path.
template <bool STATIC128, bool WINDOW256 = false, bool BULK_INDEX = false>
static __aicore__ inline void GatherAlignedStreamFast(GM_ADDR src, GM_ADDR index, GM_ADDR out,
        const GatherCooTilingData &plan, uint32_t begin, uint32_t end) {
    const uint32_t rowWords = STATIC128 ? 32U : plan.rowBytes / 4;
    const uint32_t tileRows = STATIC128 ? 128U : plan.tileRows;
    const uint32_t slotWords = tileRows * rowWords;
    const uint32_t slotBytes = slotWords * 4;
    const uint32_t coreRows = end - begin;
    const uint32_t indexBytes = AlignBlock(coreRows * 4);
    GlobalTensor<uint32_t> source, output;
    GlobalTensor<int32_t> indices;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(src));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(out));
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index));
    const uint32_t slots = plan.tableBytes == 3 ? 3U : 2U;
    InitSocState();
    LocalTensor<uint32_t> features(TPosition::VECCALC, 0, slots * slotWords);
    LocalTensor<int32_t> indexTile(TPosition::VECCALC, slots * slotBytes, indexBytes / 4);
    DataCopyPad(indexTile, indices[begin], {1, coreRows * 4, 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    if constexpr (WINDOW256) {
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if (GatherFromIndexWindow(src, out, indexTile, begin, end, 2 * slotBytes, 256U)) return;
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint32_t alignedChunk = (tileRows + 7U) & ~7U;
    const uint32_t firstChunk = coreRows <= alignedChunk ? coreRows : alignedChunk;
    if constexpr (BULK_INDEX) {
        Muls(indexTile, indexTile, int32_t(rowWords), coreRows);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    } else {
        Muls(indexTile, indexTile, int32_t(rowWords), firstChunk);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        if (coreRows > firstChunk) {
            Muls(indexTile[firstChunk], indexTile[firstChunk], int32_t(rowWords), coreRows - firstChunk);
            SetFlag<HardEvent::V_S>(EVENT_ID1);
        }
    }
    const auto indexPairs = indexTile.ReinterpretCast<uint64_t>();
    uint32_t step = 0, ring = 0;
    for (uint32_t row = begin; row < end; row += tileRows, ++step) {
        if constexpr (!BULK_INDEX) {
            if (step == 0) WaitFlag<HardEvent::V_S>(EVENT_ID0);
            if (step == 1 && coreRows > firstChunk) WaitFlag<HardEvent::V_S>(EVENT_ID1);
        }
        const uint32_t remaining = end - row;
        const uint32_t count = remaining < tileRows ? remaining : tileRows;
        auto active = features[ring * slotWords];
        if (step >= slots) {
            if (ring == 2) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
            else if (ring == 1) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            else WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        const uint32_t indexStart = row - begin;
        uint32_t slot = 0;
        if ((indexStart & 1) == 0) {
            for (; slot + 7 < count; slot += 8) {
                const uint32_t pairStart = (indexStart + slot) / 2;
                const uint64_t p0 = indexPairs.GetValue(pairStart);
                const uint64_t p1 = indexPairs.GetValue(pairStart + 1);
                const uint64_t p2 = indexPairs.GetValue(pairStart + 2);
                const uint64_t p3 = indexPairs.GetValue(pairStart + 3);
                auto dst = active[slot * rowWords];
                DataCopy(dst, source[uint32_t(p0)], rowWords);
                DataCopy(dst[rowWords], source[uint32_t(p0 >> 32)], rowWords);
                DataCopy(dst[2 * rowWords], source[uint32_t(p1)], rowWords);
                DataCopy(dst[3 * rowWords], source[uint32_t(p1 >> 32)], rowWords);
                DataCopy(dst[4 * rowWords], source[uint32_t(p2)], rowWords);
                DataCopy(dst[5 * rowWords], source[uint32_t(p2 >> 32)], rowWords);
                DataCopy(dst[6 * rowWords], source[uint32_t(p3)], rowWords);
                DataCopy(dst[7 * rowWords], source[uint32_t(p3 >> 32)], rowWords);
            }
        }
        for (; slot < count; ++slot)
            DataCopy(active[slot * rowWords], source[uint32_t(indexTile.GetValue(indexStart + slot))], rowWords);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(output[uint64_t(row) * rowWords], active, count * rowWords);
        if (remaining > slots * tileRows) {
            if (ring == 2) SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
            else if (ring == 1) SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            else SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        if (++ring == slots) ring = 0;
    }
}

static __aicore__ inline void GatherDirectTile(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                              uint32_t rowBytes, uint32_t begin, uint32_t count, bool safeOffsets) {
    if (count == 0U) return;
    const uint32_t rowStride = AlignBlock(rowBytes);
    GlobalTensor<int8_t> source, output;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(src));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(out));
    LocalTensor<int8_t> features(TPosition::VECCALC, 0, count * rowStride);
    if (rowBytes == 128U && safeOffsets && count >= 16U) {
        const __gm__ int32_t *gmIdx = reinterpret_cast<const __gm__ int32_t *>(index);
        const __gm__ uint64_t *gmIdx64 = reinterpret_cast<const __gm__ uint64_t *>(index);
        for (uint32_t p = 0U; p < count && p < 128U; p += 16U)
            dc_preload(const_cast<__gm__ uint64_t *>(gmIdx64 + ((begin + p) >> 1)), 0);
        const DataCopyParams oneRow{1, 4, 0, 0};
        const uint32_t kStep = (count >= 64U) ? (((count + 3U) >> 2) & ~7U) : count;
        uint32_t base = 0U, baseBytes = 0U, seg = 0U;
        do {
            const uint32_t rem = count - base;
            const uint32_t chunk = (seg < 3U && rem > kStep) ? kStep : rem;
            const uint32_t endSlot = base + chunk;
            uint32_t slot = base, byteCursor = baseBytes;
            if (((begin + slot) & 1U) != 0U && slot < endSlot) {
                DataCopy(features[byteCursor], source[uint32_t(gmIdx[begin + slot]) << 7], oneRow);
                ++slot; byteCursor += 128U;
            }
            for (; slot + 7U < endSlot; slot += 8U, byteCursor += 1024U) {
                const uint32_t r = begin + slot;
                if ((slot & 8U) == 0U && slot + 128U < count)
                    dc_preload(const_cast<__gm__ uint64_t *>(gmIdx64 + ((r + 128U) >> 1)), 0);
                const uint32_t ps = r >> 1;
                const uint64_t p0 = gmIdx64[ps], p1 = gmIdx64[ps + 1U];
                const uint64_t p2 = gmIdx64[ps + 2U], p3 = gmIdx64[ps + 3U];
                auto d0 = features[byteCursor];
                DataCopy(d0, source[uint32_t(p0) << 7], oneRow);
                DataCopy(d0[128], source[uint32_t(p0 >> 32) << 7], oneRow);
                DataCopy(d0[256], source[uint32_t(p1) << 7], oneRow);
                DataCopy(d0[384], source[uint32_t(p1 >> 32) << 7], oneRow);
                DataCopy(d0[512], source[uint32_t(p2) << 7], oneRow);
                DataCopy(d0[640], source[uint32_t(p2 >> 32) << 7], oneRow);
                DataCopy(d0[768], source[uint32_t(p3) << 7], oneRow);
                DataCopy(d0[896], source[uint32_t(p3 >> 32) << 7], oneRow);
            }
            for (; slot < endSlot; ++slot, byteCursor += 128U)
                DataCopy(features[byteCursor], source[uint32_t(gmIdx[begin + slot]) << 7], oneRow);
            const event_t ev = event_t(seg);
            SetFlag<HardEvent::MTE2_MTE3>(ev);
            WaitFlag<HardEvent::MTE2_MTE3>(ev);
            const uint32_t chunkBytes = chunk << 7;
            DataCopy(output[uint64_t(begin + base) << 7], features[baseBytes], chunkBytes);
            base = endSlot;
            baseBytes += chunkBytes;
            ++seg;
        } while (base < count);
        return;
    }
    GlobalTensor<int32_t> indices;
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index));
    LocalTensor<int32_t> localIndex(TPosition::VECCALC, count * rowStride, AlignBlock(count * 4) / 4);
    const bool fastPair = (rowBytes == rowStride) && (count > 8U) && safeOffsets;
    if (((begin | count) & 7U) == 0U) DataCopy(localIndex, indices[begin], count);
    else DataCopyPad(localIndex, indices[begin], {1, count * 4U, 0, 0, 0},
                     DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    if (fastPair) {
        const DataCopyParams oneRow{1, static_cast<uint16_t>(rowBytes >> 5), 0, 0};
        for (uint32_t slot = 0U, byteCursor = 0U; slot < count; ++slot, byteCursor += rowBytes)
            DataCopy(features[byteCursor], source[uint32_t(localIndex.GetValue(slot)) * rowBytes], oneRow);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(output[uint64_t(begin) * rowBytes], features, count * rowBytes);
        return;
    }
    const DataCopyPadExtParams<int8_t> pad{false, 0, 0, 0};
    const DataCopyExtParams loadRow{1, rowBytes, 0, 0, 0};
    for (uint32_t slot = 0; slot < count; ++slot)
        DataCopyPad(features[slot * rowStride], source[uint64_t(uint32_t(localIndex.GetValue(slot))) * rowBytes], loadRow, pad);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    const uint64_t outputOffset = uint64_t(begin) * rowBytes;
    DataCopyPad(output[outputOffset], features, {static_cast<uint16_t>(count), rowBytes, 0, 0, 0});
}

static __aicore__ inline void CopyByteOffsetPair(GlobalTensor<int8_t> source,
        LocalTensor<int8_t> destination, uint32_t first, uint32_t next, uint32_t rowBytes,
        const DataCopyPadExtParams<int8_t> &pad) {
    if (next > first) {
        DataCopyPad(destination, source[first], {2, rowBytes, next - first - rowBytes, 0, 0}, pad);
    } else {
        DataCopyPad(destination, source[first], {1, rowBytes, 0, 0, 0}, pad);
        DataCopyPad(destination[rowBytes], source[next], {1, rowBytes, 0, 0, 0}, pad);
    }
}

// Exact byte-offset tile window. No index sorting and no speculative source reads.
static __aicore__ inline void InitTileWindowMaps(uint32_t width, uint32_t mapPad, uint32_t base, uint32_t cap) {
    const uint32_t blocks = width / 32, mapBytes = AlignBlock(mapPad * 4);
    LocalTensor<int32_t> rowMap(TPosition::VECCALC, base + cap + mapBytes, mapPad);
    LocalTensor<int32_t> columns(TPosition::VECCALC, base + cap + 2 * mapBytes, mapPad);
    uint32_t seed = blocks;
    if (blocks & 1U) seed *= 8;
    else if (blocks & 2U) seed *= 4;
    else if (blocks & 4U) seed *= 2;
    for (uint32_t i = 0; i < seed; ++i) {
        rowMap.SetValue(i, int32_t((i / blocks) * 4));
        columns.SetValue(i, int32_t((i % blocks) * 32));
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
    for (uint32_t filled = seed; filled < mapPad;) {
        const uint32_t n = mapPad - filled < filled ? mapPad - filled : filled;
        Adds(rowMap[filled], rowMap, int32_t((filled / blocks) * 4), n);
        Adds(columns[filled], columns, int32_t(0), n);
        PipeBarrier<PIPE_V>(); filled += n;
    }
}
static __aicore__ inline bool TileWindowPrecheck(LocalTensor<int32_t> ids,
    uint32_t indexStart, uint32_t count, uint32_t rowBytes, uint32_t cap) {
    if (!cap || count < 16) return false;
    const uint32_t f0 = uint32_t(ids.GetValue(indexStart));
    const uint32_t f1 = uint32_t(ids.GetValue(indexStart + (count >> 1)));
    const uint32_t f2 = uint32_t(ids.GetValue(indexStart + count - 1));
    const uint32_t half = (count >> 1) * rowBytes;
    const uint32_t limit = half < cap - rowBytes ? half : cap - rowBytes;
    return (f2 > f0 ? f2 - f0 : f0 - f2) < limit &&
           (f1 > f0 ? f1 - f0 : f0 - f1) < limit;
}

static __aicore__ inline bool TileWindowGatherb(GM_ADDR src,
    LocalTensor<int8_t> active, LocalTensor<int32_t> ids, uint32_t start,
    uint32_t count, uint32_t width, uint32_t base, uint32_t cap, uint32_t mapPad, bool cache,
    bool &mapsReady, bool &valid, uint32_t &winLo, uint32_t &winHi) {
    if (count < 16 || !cap) return false;
    const uint32_t first = uint32_t(ids.GetValue(start));
    const uint32_t last = uint32_t(ids.GetValue(start + count - 1));
    const uint32_t span = first < last ? last - first : first - last;
    const uint32_t reuseLimit = (count >> 1) * width;
    const uint32_t limit = reuseLimit < cap - width ? reuseLimit : cap - width;
    if (span >= limit) return false;
    uint32_t lo = first, hi = first;
    for (uint32_t i = 1; i < count; ++i) {
        const uint32_t off = uint32_t(ids.GetValue(start + i));
        if (off < lo) lo = off;
        if (off > hi) hi = off;
    }
    if (hi - lo >= limit) return false;
    if (!mapsReady) {
        InitTileWindowMaps(width, mapPad, base, cap);
        mapsReady = true;
    }
    const uint32_t blocks = width / 32;
    const uint32_t padded = (count * blocks + 7) & ~7U;
    if (padded > 2040) return false;
    LocalTensor<uint16_t> window(TPosition::VECCALC, base, cap / 2);
    const uint32_t mapBytes = AlignBlock(mapPad * 4);
    LocalTensor<int32_t> offsets(TPosition::VECCALC, base + cap, padded);
    LocalTensor<int32_t> rowMap(TPosition::VECCALC, base + cap + mapBytes, padded);
    LocalTensor<int32_t> columns(TPosition::VECCALC, base + cap + 2 * mapBytes, padded);
    // The previous tile may still read window or write the selected output slot.
    PipeBarrier<PIPE_ALL>();
    if (!cache || !valid || lo < winLo || hi > winHi) {
        GlobalTensor<uint16_t> words; words.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(src));
        DataCopy(window, words[uint64_t(lo) / 2], (hi - lo + width) / 2);
        winLo = lo; winHi = hi; valid = true;
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    for (uint32_t i = count; i < ((count + 7) & ~7U); ++i) ids.SetValue(start + i, int32_t(winLo));
    SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Gather(offsets, ids[start], rowMap.ReinterpretCast<uint32_t>(), 0, padded);
    PipeBarrier<PIPE_V>();
    Adds(offsets, offsets, -int32_t(winLo), padded);
    PipeBarrier<PIPE_V>();
    Add(offsets, offsets, columns, padded);
    PipeBarrier<PIPE_V>();
    Gatherb(active.ReinterpretCast<uint16_t>(), window, offsets.ReinterpretCast<uint32_t>(), uint8_t(padded / 8), {1, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    // Serialize scratch reuse; the caller performs one contiguous output copy.
    PipeBarrier<PIPE_ALL>();
    return true;
}

template <int = 0>
__aicore__ __attribute__((noinline, minsize)) void GatherOddUnalignedPack(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                                                          uint32_t W, uint32_t begin, uint32_t end, bool bypassY = false);

static __aicore__ inline void RawCopyPairB8(__ubuf__ int8_t *dst, __gm__ int8_t *gmSrc,
                                            uint32_t a, uint32_t b, uint32_t rowBytes) {
    if (b > a) {
        copy_gm_to_ubuf_align_b8(dst, gmSrc + a, 0, 2, rowBytes, 0, 0, b - a - rowBytes, 0);
    } else {
        copy_gm_to_ubuf_align_b8(dst, gmSrc + a, 0, 1, rowBytes, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b8(dst + rowBytes, gmSrc + b, 0, 1, rowBytes, 0, 0, 0, 0);
    }
}

static __aicore__ inline void GatherWidePairedAivOnly(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                                      uint32_t rowBytes, uint32_t tileRows, bool bypassY,
                                                      uint32_t begin, uint32_t end) {
    if (begin >= end) return;
    const uint32_t coreRows = end - begin;
    const uint32_t indexBytes = AlignBlock(coreRows * 4U);
    uint32_t slots = 2U;
    uint32_t useTile = tileRows;
    if (tileRows >= 48U && (3U * ((tileRows * 2U / 3U) & ~7U) * rowBytes + indexBytes + 8192U < 196608U)) {
        const uint32_t t3 = (tileRows * 2U / 3U) & ~7U;
        if (t3 * rowBytes >= 49152U) { slots = 3U; useTile = t3; }
    }
    const uint32_t slotBytes = useTile * rowBytes;
    GlobalTensor<int8_t> output;
    GlobalTensor<int32_t> indices;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(out));
    if (bypassY) output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index));
    SetMaskNorm();
    LocalTensor<int8_t> features(TPosition::VECCALC, 0, slots * slotBytes);
    LocalTensor<int32_t> indexTile(TPosition::VECCALC, slots * slotBytes, indexBytes >> 2);
    const DataCopyPadExtParams<int32_t> indexPad{false, 0, 0, 0};
    __gm__ int8_t *gmSrc = reinterpret_cast<__gm__ int8_t *>(src);
    __ubuf__ int8_t *ubFeat = reinterpret_cast<__ubuf__ int8_t *>(0);
    __ubuf__ int32_t *ubIdx32 = reinterpret_cast<__ubuf__ int32_t *>(slots * slotBytes);
    const __ubuf__ uint64_t *ubIdx64 = reinterpret_cast<const __ubuf__ uint64_t *>(slots * slotBytes);
    DataCopyPad(indexTile, indices[begin], {1, coreRows * 4U, 0, 0, 0}, indexPad);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    const uint32_t alignedChunk = (useTile + 7U) & ~7U;
    const uint32_t firstChunk = coreRows < alignedChunk ? coreRows : alignedChunk;
    Muls(indexTile, indexTile, int32_t(rowBytes), firstChunk);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (coreRows > firstChunk) {
        Muls(indexTile[firstChunk], indexTile[firstChunk], int32_t(rowBytes), coreRows - firstChunk);
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    }
    const uint32_t aheadRows = slots * useTile;
    const uint32_t rb2 = rowBytes << 1, rb4 = rowBytes << 2, rb6 = rb4 + rb2, rb8 = rowBytes << 3;
    uint32_t step = 0U, ring = 0U;
    for (uint32_t row = begin; row < end; row += useTile, ++step) {
        if (step == 0U) wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        if (step == 1U && coreRows > firstChunk) wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        const uint32_t remaining = end - row;
        const uint32_t count = remaining < useTile ? remaining : useTile;
        const event_t ev = event_t(2U + ring);
        __ubuf__ int8_t *act = ubFeat + ring * slotBytes;
        if (step >= slots) wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        const uint32_t indexStart = row - begin;
        uint32_t slot = 0U, byteCursor = 0U;
        for (; slot + 7U < count; slot += 8U, byteCursor += rb8) {
            const uint32_t ps = (indexStart + slot) >> 1;
            const uint64_t p0 = ubIdx64[ps], p1 = ubIdx64[ps + 1U];
            const uint64_t p2 = ubIdx64[ps + 2U], p3 = ubIdx64[ps + 3U];
            __ubuf__ int8_t *d = act + byteCursor;
            RawCopyPairB8(d, gmSrc, uint32_t(p0), uint32_t(p0 >> 32), rowBytes);
            RawCopyPairB8(d + rb2, gmSrc, uint32_t(p1), uint32_t(p1 >> 32), rowBytes);
            RawCopyPairB8(d + rb4, gmSrc, uint32_t(p2), uint32_t(p2 >> 32), rowBytes);
            RawCopyPairB8(d + rb6, gmSrc, uint32_t(p3), uint32_t(p3 >> 32), rowBytes);
        }
        for (; slot < count; ++slot, byteCursor += rowBytes)
            copy_gm_to_ubuf_align_b8(act + byteCursor, gmSrc + uint32_t(ubIdx32[indexStart + slot]), 0, 1, rowBytes, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
        DataCopy(output[uint64_t(row) * rowBytes], features[ring * slotBytes], count * rowBytes);
        if (remaining > aheadRows) set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        if (++ring == slots) ring = 0U;
    }
}

static __aicore__ inline void GatherFullIndexByteOffsets(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                                       uint32_t rowBytes, uint32_t tileRows, uint32_t modeTag,
                                                       bool bypassY, uint32_t begin, uint32_t end) {
    const uint32_t slotBytes = tileRows * rowBytes;
    const uint32_t indexBytes = AlignBlock((end - begin) * 4);
    const bool window = (modeTag == 3U && rowBytes == 256) || (modeTag == 2U && rowBytes == 128);
    const uint32_t slots = (window || modeTag == 1U) && 4ULL * slotBytes + indexBytes + 8192 + 96 < 196608 ? 4U : 2U;
    GlobalTensor<int8_t> source, output;
    GlobalTensor<int32_t> indices;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(src));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(out));
    if (bypassY) output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index));
    SetMaskNorm();
    LocalTensor<int8_t> features(TPosition::VECCALC, 0, slots * slotBytes);
    LocalTensor<int32_t> indexTile(TPosition::VECCALC, slots * slotBytes, indexBytes / 4);
    const DataCopyPadExtParams<int32_t> indexPad{false, 0, 0, 0};
    const DataCopyPadExtParams<int8_t> rowPad{false, 0, 0, 0};
    const uint32_t coreRows = end - begin;
    DataCopyPad(indexTile, indices[begin], {1, coreRows * 4U, 0, 0, 0}, indexPad);
    if (window) {
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if (GatherFromIndexWindow(src, out, indexTile, begin, end, 2 * slotBytes, rowBytes)) return;
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const auto indexPairs = indexTile.ReinterpretCast<uint64_t>();
    const uint32_t alignedChunk = (tileRows + 7U) & ~7U;
    const uint32_t firstChunk = coreRows < alignedChunk ? coreRows : alignedChunk;
    Muls(indexTile, indexTile, int32_t(rowBytes), firstChunk);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    if (coreRows > firstChunk) {
        Muls(indexTile[firstChunk], indexTile[firstChunk], int32_t(rowBytes), coreRows - firstChunk);
        SetFlag<HardEvent::V_S>(EVENT_ID1);
    }
    const uint32_t ringMask = slots - 1U;
    const uint32_t aheadRows = slots * tileRows;
    uint32_t step = 0;
    for (uint32_t row = begin; row < end; row += tileRows, ++step) {
        if (step == 0) WaitFlag<HardEvent::V_S>(EVENT_ID0);
        if (step == 1 && coreRows > firstChunk) WaitFlag<HardEvent::V_S>(EVENT_ID1);
        const uint32_t remaining = end - row;
        const uint32_t count = remaining < tileRows ? remaining : tileRows;
        const uint32_t ring = step & ringMask;
        auto active = features[ring * slotBytes];
        if (step >= slots) WaitFlag<HardEvent::MTE3_MTE2>(event_t(ring));
        const uint32_t indexStart = row - begin;
        uint32_t slot = 0, byteCursor = 0;
        for (; slot + 7 < count; slot += 8, byteCursor += 8 * rowBytes) {
            const uint32_t pairStart = (indexStart + slot) / 2;
            const uint64_t pair0 = indexPairs.GetValue(pairStart);
            const uint64_t pair1 = indexPairs.GetValue(pairStart + 1);
            const uint64_t pair2 = indexPairs.GetValue(pairStart + 2);
            const uint64_t pair3 = indexPairs.GetValue(pairStart + 3);
            auto destination = active[byteCursor];
            CopyByteOffsetPair(source, destination, uint32_t(pair0), uint32_t(pair0 >> 32), rowBytes, rowPad);
            CopyByteOffsetPair(source, destination[2 * rowBytes], uint32_t(pair1), uint32_t(pair1 >> 32), rowBytes, rowPad);
            CopyByteOffsetPair(source, destination[4 * rowBytes], uint32_t(pair2), uint32_t(pair2 >> 32), rowBytes, rowPad);
            CopyByteOffsetPair(source, destination[6 * rowBytes], uint32_t(pair3), uint32_t(pair3 >> 32), rowBytes, rowPad);
        }
        for (; slot < count; ++slot, byteCursor += rowBytes)
            DataCopyPad(active[byteCursor], source[uint32_t(indexTile.GetValue(indexStart + slot))], {1, rowBytes, 0, 0, 0}, rowPad);
        SetFlag<HardEvent::MTE2_MTE3>(event_t(ring));
        WaitFlag<HardEvent::MTE2_MTE3>(event_t(ring));
        DataCopy(output[uint64_t(row) * rowBytes], active, count * rowBytes);
        if (remaining > aheadRows) SetFlag<HardEvent::MTE3_MTE2>(event_t(ring));
    }
}



static __aicore__ inline void GatherByteStatic128(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                                  uint32_t begin, uint32_t end) {
    if (begin >= end) return;
    constexpr uint32_t rowBytes = 128U;
    constexpr uint32_t tileRows = 128U;
    constexpr uint32_t slotBytes = tileRows * rowBytes;
    const uint32_t coreRows = end - begin;
    const uint32_t indexBytes = AlignBlock(coreRows * 4U);
    const uint32_t slots = (indexBytes <= 120000U) ? 4U : 2U;
    GlobalTensor<int32_t> indices;
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index));
    SetMaskNorm();
    LocalTensor<int32_t> indexTile(TPosition::VECCALC, slots * slotBytes, indexBytes >> 2);
    const DataCopyPadExtParams<int32_t> indexPad{false, 0, 0, 0};
    if (((begin | coreRows) & 7U) == 0U) DataCopy(indexTile, indices[begin], coreRows);
    else DataCopyPad(indexTile, indices[begin], {1, coreRows * 4U, 0, 0, 0}, indexPad);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    const uint32_t firstChunk = coreRows < tileRows ? coreRows : tileRows;
    Muls(indexTile, indexTile, int32_t(rowBytes), firstChunk);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (coreRows > firstChunk) {
        Muls(indexTile[firstChunk], indexTile[firstChunk], int32_t(rowBytes), coreRows - firstChunk);
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    }
    __gm__ int8_t *gmSrc = reinterpret_cast<__gm__ int8_t *>(src);
    __gm__ int8_t *gmOut = reinterpret_cast<__gm__ int8_t *>(out);
    __ubuf__ int8_t *ubFeat = reinterpret_cast<__ubuf__ int8_t *>(0);
    const __ubuf__ uint32_t *ubIdx32 = reinterpret_cast<const __ubuf__ uint32_t *>(slots * slotBytes);
    const __ubuf__ uint64_t *ubIdx64 = reinterpret_cast<const __ubuf__ uint64_t *>(slots * slotBytes);
    const uint32_t mask = slots - 1U, ahead = slots * tileRows;
    uint32_t step = 0U;
    for (uint32_t row = begin; row < end; row += tileRows, ++step) {
        if (step == 0U) wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        if (step == 1U && coreRows > firstChunk) wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        const uint32_t remaining = end - row;
        const uint32_t count = remaining < tileRows ? remaining : tileRows;
        const uint32_t ring = step & mask;
        const event_t ev = event_t(2U + ring);
        __ubuf__ int8_t *act = ubFeat + ring * slotBytes;
        if (step >= slots) wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        const uint32_t indexStart = row - begin;
        uint32_t slot = 0U, byteCursor = 0U;
        for (; slot + 7U < count; slot += 8U, byteCursor += 1024U) {
            const uint32_t ps = (indexStart + slot) >> 1;
            const uint64_t p0 = ubIdx64[ps], p1 = ubIdx64[ps + 1U];
            const uint64_t p2 = ubIdx64[ps + 2U], p3 = ubIdx64[ps + 3U];
            __ubuf__ int8_t *d = act + byteCursor;
            copy_gm_to_ubuf(d,        gmSrc + uint32_t(p0),        0, 1, 4, 0, 0);
            copy_gm_to_ubuf(d + 128,  gmSrc + uint32_t(p0 >> 32),  0, 1, 4, 0, 0);
            copy_gm_to_ubuf(d + 256,  gmSrc + uint32_t(p1),        0, 1, 4, 0, 0);
            copy_gm_to_ubuf(d + 384,  gmSrc + uint32_t(p1 >> 32),  0, 1, 4, 0, 0);
            copy_gm_to_ubuf(d + 512,  gmSrc + uint32_t(p2),        0, 1, 4, 0, 0);
            copy_gm_to_ubuf(d + 640,  gmSrc + uint32_t(p2 >> 32),  0, 1, 4, 0, 0);
            copy_gm_to_ubuf(d + 768,  gmSrc + uint32_t(p3),        0, 1, 4, 0, 0);
            copy_gm_to_ubuf(d + 896,  gmSrc + uint32_t(p3 >> 32),  0, 1, 4, 0, 0);
        }
        for (; slot < count; ++slot, byteCursor += 128U)
            copy_gm_to_ubuf(act + byteCursor, gmSrc + ubIdx32[indexStart + slot], 0, 1, 4, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
        copy_ubuf_to_gm(gmOut + uint64_t(row) * rowBytes, act, 0, 1, count << 2, 0, 0);
        if (remaining > ahead) set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
}

static __aicore__ __attribute__((noinline, minsize)) void GatherResidentAlignedBlocks(GM_ADDR src, GM_ADDR index, GM_ADDR out,
    const GatherCooTilingData &plan, uint32_t begin, uint32_t end) {
    if (end <= begin || plan.rowBytes == 0U) return;
    const uint32_t rowBytes = plan.rowBytes, rowBlocks = rowBytes >> 5, rowWords = rowBytes >> 1;
    const uint32_t tileRows = plan.tileRows, paddedRows = (tileRows + 7U) & ~7U;
    const uint32_t featureBytes = paddedRows * rowBytes, halfFeat = featureBytes >> 1;
    const uint32_t tWords = plan.tableBytes >> 1;
    const uint32_t mapBase = plan.tableBytes + ((end - begin <= tileRows) ? featureBytes : (featureBytes << 1));
    const uint32_t paddedBlocks = paddedRows * rowBlocks, mapBytes = (rowBlocks >= 3U) ? (paddedBlocks << 2) : 0U;
    const uint32_t indexBase = mapBase + 3U * mapBytes;
    const uint32_t maxIdx = ((188032U - indexBase) >> 2) & ~7U;
    GlobalTensor<uint16_t> source, output; GlobalTensor<int32_t> indices;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(src));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(out));
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(index));
    SetMaskNorm();
    LocalTensor<uint16_t> table(TPosition::VECIN, 0, tWords);
    LocalTensor<uint16_t> features(TPosition::VECOUT, plan.tableBytes, featureBytes);
    LocalTensor<int32_t> blockOffsets(TPosition::VECCALC, mapBase, paddedBlocks);
    LocalTensor<int32_t> rowMap(TPosition::VECCALC, mapBase + mapBytes, paddedBlocks);
    LocalTensor<int32_t> columns(TPosition::VECCALC, mapBase + (mapBytes << 1), paddedBlocks);
    LocalTensor<int32_t> indexTile(TPosition::VECCALC, indexBase, maxIdx);
    const GatherRepeatParams gp{static_cast<uint8_t>(rowBlocks), static_cast<uint8_t>(rowBlocks << 3)};
    DataCopy(table, source, tWords);
    if (rowBlocks >= 3U) {
        uint32_t seed = rowBlocks, rowStep = 4U;
        while (seed & 7U) { seed += rowBlocks; rowStep += 4U; }
        const uint32_t firstFill = paddedBlocks < seed ? paddedBlocks : seed;
        for (uint32_t lane = 0U, rOff = 0U, cOff = 0U; lane < firstFill; ++lane) {
            rowMap.SetValue(lane, int32_t(rOff)); columns.SetValue(lane, int32_t(cOff));
            cOff += 32U; if (cOff == rowBytes) { cOff = 0U; rOff += 4U; }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
        for (uint32_t filled = seed; filled < paddedBlocks; filled <<= 1, rowStep <<= 1) {
            const uint32_t n = paddedBlocks - filled < filled ? paddedBlocks - filled : filled;
            Adds(rowMap[filled], rowMap, int32_t(rowStep), n);
            Adds(columns[filled], columns, int32_t(0), n);
            PipeBarrier<PIPE_V>();
        }
    }
    uint32_t step = 0U, off = 0U, idxCnt = 0U;
    for (uint32_t row = begin; row < end; ++step) {
        if (off == idxCnt) {
            if (step) { SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); }
            const uint32_t left = end - row;
            idxCnt = left < maxIdx ? left : maxIdx;
            const uint32_t idxPad = (idxCnt + 7U) & ~7U;
            DataCopyPad(indexTile, indices[row], {1, idxCnt << 2, 0, 0, 0}, DataCopyPadExtParams<int32_t>{true, 0, uint8_t(idxPad - idxCnt), 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Muls(indexTile, indexTile, int32_t(rowBytes), idxPad); PipeBarrier<PIPE_V>();
            off = 0U;
        }
        const uint32_t rem = idxCnt - off, count = rem < tileRows ? rem : tileRows, cPad = (count + 7U) & ~7U;
        const uint32_t ring = step & 1U;
        auto active = features[ring * halfFeat];
        if (step >= 2U) WaitFlag<HardEvent::MTE3_V>(event_t(ring));
        if (rowBlocks >= 3U) {
            const uint32_t cBlocks = cPad * rowBlocks;
            Gather(blockOffsets, indexTile[off], rowMap.ReinterpretCast<uint32_t>(), 0, cBlocks); PipeBarrier<PIPE_V>();
            Add(blockOffsets, blockOffsets, columns, cBlocks); PipeBarrier<PIPE_V>();
            Gatherb(active, table, blockOffsets.ReinterpretCast<uint32_t>(), uint8_t(cBlocks >> 3), {1, 8});
        } else {
            uint32_t b = 0U;
            do { Gatherb(active[b << 4], table[b << 4], indexTile[off].ReinterpretCast<uint32_t>(), uint8_t(cPad >> 3), gp); } while (++b < rowBlocks);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(output[uint64_t(row) * rowWords], active, count * rowWords);
        row += count; off += count;
        if (row + tileRows < end) SetFlag<HardEvent::MTE3_V>(event_t(ring));
    }
}
static __aicore__ inline void GatherChunkedAligned(GM_ADDR src, GM_ADDR index, GM_ADDR out,
    GatherCooTilingData plan, uint32_t begin, uint32_t end) {
    if (end <= begin || plan.rowBytes == 0U) return;
    const uint32_t rowBytes = plan.rowBytes, rowWords = rowBytes >> 2, tileRows = plan.tileRows, slotBytes = tileRows * rowBytes;
    const uint32_t maxIndexChunk = ((196608U - 8288U - 2U * slotBytes) >> 2) & ~7U;
    const uint32_t indexBytes = AlignBlock(maxIndexChunk * 4);
    const bool wordOffsets = plan.tableBytes == 6U || plan.tableBytes == 7U;
    GlobalTensor<uint32_t> sourceW, outputW;
    GlobalTensor<int32_t> indices;
    sourceW.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(src));
    outputW.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(out));
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index));
    InitSocState();
    LocalTensor<uint32_t> features(TPosition::VECCALC, 0, (2U * slotBytes) >> 2);
    LocalTensor<int32_t> indexTile(TPosition::VECCALC, 2U * slotBytes, indexBytes / 4);
    const uint32_t slotWords = slotBytes >> 2;
    uint32_t step = 0;
    for (uint32_t chunk = begin; chunk < end; chunk += maxIndexChunk) {
        const uint32_t left = end - chunk, indexChunk = left < maxIndexChunk ? left : maxIndexChunk;
        if (((chunk | indexChunk) & 7U) == 0U) DataCopy(indexTile, indices[chunk], indexChunk);
        else DataCopyPad(indexTile, indices[chunk], {1, indexChunk * 4, 0, 0, 0}, DataCopyPadExtParams<int32_t>{false,0,0,0});
        if (wordOffsets) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Muls(indexTile, indexTile, int32_t(rowWords), indexChunk);
            SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0);
        } else { SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0); }
        for (uint32_t offset = 0; offset < indexChunk; offset += tileRows, ++step) {
            const uint32_t rest = indexChunk - offset, count = rest < tileRows ? rest : tileRows;
            const uint32_t ring = step & 1U;
            auto active = features[ring * slotWords];
            if (step >= 2U) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + ring);
            uint32_t slot = 0;
            if (wordOffsets) {
                const auto indexPairs = indexTile.ReinterpretCast<uint64_t>();
                for (; slot + 7U < count; slot += 8U) {
                    const uint32_t ps = (offset + slot) >> 1;
                    const uint64_t p0 = indexPairs.GetValue(ps), p1 = indexPairs.GetValue(ps + 1U);
                    const uint64_t p2 = indexPairs.GetValue(ps + 2U), p3 = indexPairs.GetValue(ps + 3U);
                    auto dst = active[slot * rowWords];
                    DataCopy(dst, sourceW[uint32_t(p0)], rowWords);
                    DataCopy(dst[rowWords], sourceW[uint32_t(p0 >> 32)], rowWords);
                    DataCopy(dst[2U * rowWords], sourceW[uint32_t(p1)], rowWords);
                    DataCopy(dst[3U * rowWords], sourceW[uint32_t(p1 >> 32)], rowWords);
                    DataCopy(dst[4U * rowWords], sourceW[uint32_t(p2)], rowWords);
                    DataCopy(dst[5U * rowWords], sourceW[uint32_t(p2 >> 32)], rowWords);
                    DataCopy(dst[6U * rowWords], sourceW[uint32_t(p3)], rowWords);
                    DataCopy(dst[7U * rowWords], sourceW[uint32_t(p3 >> 32)], rowWords);
                }
            }
            for (; slot < count; ++slot) {
                const uint64_t off = wordOffsets
                    ? uint64_t(uint32_t(indexTile.GetValue(offset + slot)))
                    : uint64_t(uint32_t(indexTile.GetValue(offset + slot))) * rowWords;
                DataCopy(active[slot * rowWords], sourceW[off], rowWords);
            }
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopy(outputW[uint64_t(chunk + offset) * rowWords], active, count * rowWords);
            if (chunk + offset + 2U * tileRows < end) SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + ring);
        }
    }
}

template <int = 0>
__aicore__ __attribute__((noinline)) void GatherChunkedAlignedCore(GM_ADDR src, GM_ADDR index, GM_ADDR out,
    GatherCooTilingData plan, uint32_t begin, uint32_t end) {
    const uint32_t rowBytes = plan.rowBytes, tileRows = plan.tileRows, slotBytes = tileRows * rowBytes;
    GlobalTensor<int32_t> indices;
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index));
    const DataCopyPadExtParams<int32_t> indexPad{false, 0, 0, 0};
    SetMaskNorm();
    const uint32_t tbMode = plan.tableBytes & 0x0FFFFFFFU;
    const bool bypassY = (plan.tableBytes & 0x20000000U) != 0U;
    const bool byteOff = (tbMode == 7U), wordOff = (tbMode == 6U);
    {
        const uint32_t slots = (slotBytes < 46056U) ? 4U : 2U;
        const uint32_t idxBase = slots * slotBytes;
        const uint32_t maxChunk = ((188320U - idxBase) >> 2) & ~7U;
        const uint32_t rw = rowBytes >> 2, slotWords = slotBytes >> 2;
        const uint32_t rw2 = rw << 1, rw3 = rw2 + rw, rw4 = rw << 2;
        const uint32_t rw5 = rw4 + rw, rw6 = rw4 + rw2, rw7 = rw4 + rw3, rw8 = rw << 3;
        GlobalTensor<uint32_t> sourceW, outputW;
        sourceW.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(src));
        outputW.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(out));
        if (bypassY) outputW.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        LocalTensor<uint32_t> featuresW(TPosition::VECCALC, 0, idxBase >> 2);
        LocalTensor<int32_t> indexTile(TPosition::VECCALC, idxBase, maxChunk);
        const DataCopyParams oneRow{1, static_cast<uint16_t>(rowBytes >> 5), 0, 0};
        const bool fastWord = byteOff || wordOff;
        uint32_t step = 0U;
        for (uint32_t chunk = begin; chunk < end; chunk += maxChunk) {
            if (chunk > begin) { SetFlag<HardEvent::S_MTE2>(EVENT_ID0); WaitFlag<HardEvent::S_MTE2>(EVENT_ID0); }
            const uint32_t left = end - chunk, idxCnt = left < maxChunk ? left : maxChunk;
            if (((chunk | idxCnt) & 7U) == 0U) DataCopy(indexTile, indices[chunk], idxCnt);
            else DataCopyPad(indexTile, indices[chunk], {1, idxCnt * 4U, 0, 0, 0}, indexPad);
            const uint32_t firstChunk = idxCnt < ((tileRows + 7U) & ~7U) ? idxCnt : ((tileRows + 7U) & ~7U);
            if (fastWord) {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Muls(indexTile, indexTile, int32_t(rw), firstChunk);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                if (idxCnt > firstChunk) {
                    Muls(indexTile[firstChunk], indexTile[firstChunk], int32_t(rw), idxCnt - firstChunk);
                    SetFlag<HardEvent::V_S>(EVENT_ID1);
                }
            } else {
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            }
            const auto indexPairs = indexTile.ReinterpretCast<uint64_t>();
            for (uint32_t off = 0U; off < idxCnt; off += tileRows, ++step) {
                if (fastWord) {
                    if (off == 0U) WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    else if (off == tileRows && idxCnt > firstChunk) WaitFlag<HardEvent::V_S>(EVENT_ID1);
                }
                const uint32_t row = chunk + off, rem = end - row, rest = idxCnt - off, count = rest < tileRows ? rest : tileRows;
                const uint32_t ring = step & (slots - 1U);
                auto activeW = featuresW[ring * slotWords];
                if (step >= slots) WaitFlag<HardEvent::MTE3_MTE2>(event_t(ring));
                uint32_t slot = 0U, wordCursor = 0U;
                if (fastWord) {
                    for (; slot + 7U < count; slot += 8U, wordCursor += rw8) {
                        const uint32_t ps = (off + slot) >> 1;
                        const uint64_t p0 = indexPairs.GetValue(ps), p1 = indexPairs.GetValue(ps + 1U);
                        const uint64_t p2 = indexPairs.GetValue(ps + 2U), p3 = indexPairs.GetValue(ps + 3U);
                        auto d0 = activeW[wordCursor];
                        DataCopy(d0, sourceW[uint32_t(p0)], oneRow);
                        DataCopy(d0[rw], sourceW[uint32_t(p0 >> 32)], oneRow);
                        DataCopy(d0[rw2], sourceW[uint32_t(p1)], oneRow);
                        DataCopy(d0[rw3], sourceW[uint32_t(p1 >> 32)], oneRow);
                        DataCopy(d0[rw4], sourceW[uint32_t(p2)], oneRow);
                        DataCopy(d0[rw5], sourceW[uint32_t(p2 >> 32)], oneRow);
                        DataCopy(d0[rw6], sourceW[uint32_t(p3)], oneRow);
                        DataCopy(d0[rw7], sourceW[uint32_t(p3 >> 32)], oneRow);
                    }
                }
                for (; slot < count; ++slot, wordCursor += rw) {
                    const uint64_t so = fastWord ? uint64_t(uint32_t(indexTile.GetValue(off + slot)))
                        : uint64_t(uint32_t(indexTile.GetValue(off + slot))) * rw;
                    DataCopy(activeW[wordCursor], sourceW[so], oneRow);
                }
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                DataCopy(outputW[uint64_t(row) * rw], activeW, count * rw);
                if (rem > slots * tileRows) SetFlag<HardEvent::MTE3_MTE2>(event_t(ring));
            }
        }
        return;
    }
}
template __aicore__ void GatherChunkedAlignedCore<0>(GM_ADDR, GM_ADDR, GM_ADDR, GatherCooTilingData, uint32_t, uint32_t);

template <int = 0>
__aicore__ __attribute__((noinline, minsize)) void GatherChunkedUnalEven(GM_ADDR src, GM_ADDR index, GM_ADDR out,
    GatherCooTilingData plan, uint32_t begin, uint32_t end) {
    const uint32_t rowBytes = plan.rowBytes, rowStride = (rowBytes + 31U) & ~31U, tileRows = plan.tileRows;
    GlobalTensor<int8_t> source, output; GlobalTensor<int32_t> indices;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(src));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(out));
    const bool bypassY = (plan.tableBytes & 0x20000000U) != 0U;
    if (bypassY) output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index));
    const DataCopyPadExtParams<int32_t> indexPad{false, 0, 0, 0};
    const DataCopyPadExtParams<int8_t> rowPad{false, 0, 0, 0};
    const DataCopyExtParams loadRow{1, rowBytes, 0, 0, 0};
    SetMaskNorm();
    const bool byteOff = ((plan.tableBytes & 0x0FFFFFFFU) == 7U);
    const bool w32 = (rowBytes & 3U) == 0U;
    const uint32_t eb = w32 ? 4U : 2U, rElems = w32 ? (rowBytes >> 2) : (rowBytes >> 1);
    uint32_t pTile = (rowBytes <= 16U) ? 256U : 128U;
    while (pTile >= 8U && 2U * pTile * rowStride + 2U * AlignBlock(pTile * rowBytes) + AlignBlock(pTile * rElems * 4U) + 8192U > 188320U) pTile >>= 1;
    const uint32_t sBytes = pTile * rowStride, pBytes = AlignBlock(pTile * rowBytes), mBytes = AlignBlock(pTile * rElems * 4U);
    const uint32_t idxBaseP = 2U * sBytes + 2U * pBytes + mBytes;
    const bool usePack = (rowBytes != rowStride) && ((rowBytes & 1U) == 0U) && (rowBytes <= 512U) && (pTile >= 8U) && (idxBaseP + 4096U <= 188320U);
    const uint32_t stepRows = usePack ? pTile : tileRows;
    const uint32_t slotBytes = stepRows * rowStride;
    const uint32_t slots = usePack ? 2U : ((slotBytes < 46056U) ? 4U : 2U);
    const uint32_t idxBase = usePack ? idxBaseP : (slots * slotBytes);
    uint32_t maxChunk = ((188320U - idxBase) >> 2) & ~(usePack ? (pTile - 1U) : 7U);
    LocalTensor<int8_t> features(TPosition::VECCALC, 0, slots * slotBytes);
    LocalTensor<int8_t> pakB(TPosition::VECCALC, 2U * sBytes, usePack ? (2U * pBytes) : 32U);
    LocalTensor<int32_t> packMap(TPosition::VECCALC, 2U * sBytes + 2U * pBytes, usePack ? (mBytes >> 2) : 8U);
    LocalTensor<int32_t> indexTile(TPosition::VECCALC, idxBase, maxChunk);
    if (usePack) {
        uint32_t seed = 1U;
        while ((seed * rElems) & 7U) seed <<= 1;
        if (seed > pTile) seed = pTile;
        for (uint32_t r = 0U; r < seed; ++r)
            for (uint32_t c = 0U; c < rElems; ++c) packMap.SetValue(r * rElems + c, int32_t(r * rowStride + c * eb));
        SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
        for (uint32_t filled = seed; filled < pTile;) {
            const uint32_t nr = (pTile - filled < filled) ? (pTile - filled) : filled;
            Adds(packMap[filled * rElems], packMap, int32_t(filled * rowStride), nr * rElems);
            PipeBarrier<PIPE_V>(); filled += nr;
        }
    }
    uint32_t step = 0U;
    for (uint32_t chunk = begin; chunk < end; chunk += maxChunk) {
        if (chunk > begin) { SetFlag<HardEvent::S_MTE2>(EVENT_ID0); WaitFlag<HardEvent::S_MTE2>(EVENT_ID0); }
        const uint32_t left = end - chunk, idxCnt = left < maxChunk ? left : maxChunk;
        DataCopyPad(indexTile, indices[chunk], {1, idxCnt * 4U, 0, 0, 0}, indexPad);
        if (byteOff) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Muls(indexTile, indexTile, int32_t(rowBytes), idxCnt);
            SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0);
        } else {
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        __gm__ int8_t *gmSrc = reinterpret_cast<__gm__ int8_t *>(src);
        __ubuf__ int8_t *ubFeat = reinterpret_cast<__ubuf__ int8_t *>(0);
        const __ubuf__ uint64_t *ubIdx64 = reinterpret_cast<const __ubuf__ uint64_t *>(idxBase);
        const __ubuf__ int32_t *ubIdx32 = reinterpret_cast<const __ubuf__ int32_t *>(idxBase);
        const uint32_t rs2 = rowStride << 1, rs3 = rs2 + rowStride, rs4 = rowStride << 2;
        const uint32_t rs5 = rs4 + rowStride, rs6 = rs4 + rs2, rs7 = rs4 + rs3, rs8 = rowStride << 3;
        for (uint32_t off = 0U; off < idxCnt; off += stepRows, ++step) {
            const uint32_t row = chunk + off, rem = end - row, rest = idxCnt - off, count = rest < stepRows ? rest : stepRows;
            const uint32_t ring = step & (slots - 1U);
            auto active = features[ring * slotBytes];
            __ubuf__ int8_t *actB = ubFeat + ring * slotBytes;
            if (step >= slots) {
                if (usePack) WaitFlag<HardEvent::V_MTE2>(event_t(ring));
                else WaitFlag<HardEvent::MTE3_MTE2>(event_t(ring));
            }
            uint32_t slot = 0U, bc = 0U;
            if (byteOff && (rowBytes & 1U) == 0U) {
                if (w32) {
                    for (; slot + 7U < count; slot += 8U, bc += rs8) {
                        const uint32_t ps = (off + slot) >> 1;
                        const uint64_t p0 = ubIdx64[ps], p1 = ubIdx64[ps + 1U], p2 = ubIdx64[ps + 2U], p3 = ubIdx64[ps + 3U];
                        __ubuf__ int8_t *d = actB + bc;
                        copy_gm_to_ubuf_align_b32(d,           gmSrc + uint32_t(p0),       0, 1, rowBytes, 0, 0, 0, 0);
                        copy_gm_to_ubuf_align_b32(d + rowStride, gmSrc + uint32_t(p0 >> 32), 0, 1, rowBytes, 0, 0, 0, 0);
                        copy_gm_to_ubuf_align_b32(d + rs2,     gmSrc + uint32_t(p1),       0, 1, rowBytes, 0, 0, 0, 0);
                        copy_gm_to_ubuf_align_b32(d + rs3,     gmSrc + uint32_t(p1 >> 32), 0, 1, rowBytes, 0, 0, 0, 0);
                        copy_gm_to_ubuf_align_b32(d + rs4,     gmSrc + uint32_t(p2),       0, 1, rowBytes, 0, 0, 0, 0);
                        copy_gm_to_ubuf_align_b32(d + rs5,     gmSrc + uint32_t(p2 >> 32), 0, 1, rowBytes, 0, 0, 0, 0);
                        copy_gm_to_ubuf_align_b32(d + rs6,     gmSrc + uint32_t(p3),       0, 1, rowBytes, 0, 0, 0, 0);
                        copy_gm_to_ubuf_align_b32(d + rs7,     gmSrc + uint32_t(p3 >> 32), 0, 1, rowBytes, 0, 0, 0, 0);
                    }
                } else {
                    for (; slot + 7U < count; slot += 8U, bc += rs8) {
                        const uint32_t ps = (off + slot) >> 1;
                        const uint64_t p0 = ubIdx64[ps], p1 = ubIdx64[ps + 1U], p2 = ubIdx64[ps + 2U], p3 = ubIdx64[ps + 3U];
                        __ubuf__ int8_t *d = actB + bc;
                        copy_gm_to_ubuf_align_b16(d,           gmSrc + uint32_t(p0),       0, 1, rowBytes, 0, 0, 0, 0);
                        copy_gm_to_ubuf_align_b16(d + rowStride, gmSrc + uint32_t(p0 >> 32), 0, 1, rowBytes, 0, 0, 0, 0);
                        copy_gm_to_ubuf_align_b16(d + rs2,     gmSrc + uint32_t(p1),       0, 1, rowBytes, 0, 0, 0, 0);
                        copy_gm_to_ubuf_align_b16(d + rs3,     gmSrc + uint32_t(p1 >> 32), 0, 1, rowBytes, 0, 0, 0, 0);
                        copy_gm_to_ubuf_align_b16(d + rs4,     gmSrc + uint32_t(p2),       0, 1, rowBytes, 0, 0, 0, 0);
                        copy_gm_to_ubuf_align_b16(d + rs5,     gmSrc + uint32_t(p2 >> 32), 0, 1, rowBytes, 0, 0, 0, 0);
                        copy_gm_to_ubuf_align_b16(d + rs6,     gmSrc + uint32_t(p3),       0, 1, rowBytes, 0, 0, 0, 0);
                        copy_gm_to_ubuf_align_b16(d + rs7,     gmSrc + uint32_t(p3 >> 32), 0, 1, rowBytes, 0, 0, 0, 0);
                    }
                }
            }
            for (; slot < count; ++slot, bc += rowStride) {
                const uint64_t so = byteOff ? uint64_t(uint32_t(ubIdx32[off + slot]))
                    : uint64_t(uint32_t(ubIdx32[off + slot])) * rowBytes;
                copy_gm_to_ubuf_align_b8(actB + bc, gmSrc + so, 0, 1, rowBytes, 0, 0, 0, 0);
            }
            if (usePack) {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if (step >= 2U) WaitFlag<HardEvent::MTE3_V>(event_t(ring));
                if (w32) Gather(pakB.ReinterpretCast<uint32_t>()[ring * (pBytes >> 2)], features.ReinterpretCast<uint32_t>()[ring * (sBytes >> 2)], packMap.ReinterpretCast<uint32_t>(), 0U, count * rElems);
                else Gather(pakB.ReinterpretCast<uint16_t>()[ring * (pBytes >> 1)], features.ReinterpretCast<uint16_t>()[ring * (sBytes >> 1)], packMap.ReinterpretCast<uint32_t>(), 0U, count * rElems);
                if (rem > 2U * stepRows) SetFlag<HardEvent::V_MTE2>(event_t(ring));
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::MTE2_MTE3>(event_t(ring)); WaitFlag<HardEvent::MTE2_MTE3>(event_t(ring));
            }
            DataCopyPad(output[uint64_t(row) * rowBytes], usePack ? pakB[ring * pBytes] : active,
                {static_cast<uint16_t>(usePack ? 1U : count), usePack ? (count * rowBytes) : rowBytes, 0, 0, 0});
            if (rem > slots * stepRows) {
                if (usePack) SetFlag<HardEvent::MTE3_V>(event_t(ring));
                else SetFlag<HardEvent::MTE3_MTE2>(event_t(ring));
            }
        }
    }
}

template <int = 0>
__aicore__ __attribute__((noinline, minsize)) void GatherMultiPassNarrow(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                                                         uint32_t W, uint32_t M, uint32_t begin, uint32_t end);

template <int = 0>
__aicore__ __attribute__((noinline, minsize)) void GatherChunkedUnaligned(GM_ADDR src, GM_ADDR index, GM_ADDR out,
    GatherCooTilingData plan, uint32_t begin, uint32_t end) {
    const uint32_t W = plan.rowBytes;
    const bool aligned = (W & 31U) == 0U;
    const bool bypassY = (plan.tableBytes & 0x20000000U) != 0U;
    if (aligned) { GatherChunkedAlignedCore(src, index, out, plan, begin, end); return; }
    if ((plan.tableBytes & 0x80000000U) != 0U) {
        GatherMultiPassNarrow(src, index, out, W, plan.tableBytes & 0x7FFFFFFFU, begin, end);
        return;
    }
    if ((W & 1U) != 0U && W <= 191U) { GatherOddUnalignedPack(src, index, out, W, begin, end, bypassY); return; }
    GatherChunkedUnalEven(src, index, out, plan, begin, end);
}


template <int>
__aicore__ __attribute__((noinline, minsize)) void GatherOddUnalignedPack(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                                                          uint32_t W, uint32_t begin, uint32_t end, bool bypassY) {
    const uint32_t rowStride = AlignBlock(W);
    uint32_t pTile = 256U;
    while (pTile > 4U && 2U * AlignBlock(pTile * rowStride) + AlignBlock(2U * pTile * rowStride) +
           AlignBlock(2U * pTile * W) + 2U * AlignBlock(pTile * W) + AlignBlock(4U * pTile * W) + 8192U > 188320U) pTile >>= 1;
    const uint32_t s8B = AlignBlock(pTile * rowStride);
    const uint32_t hInB = AlignBlock(2U * pTile * rowStride);
    const uint32_t hPakB = AlignBlock(2U * pTile * W);
    const uint32_t p8B = AlignBlock(pTile * W);
    const uint32_t mB = AlignBlock(4U * pTile * W);
    const uint32_t idxBase = 2U * s8B + hInB + hPakB + 2U * p8B + mB;
    const uint32_t maxChunk = ((188320U - idxBase) >> 2) & ~(pTile - 1U);
    GlobalTensor<int8_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(out));
    if (bypassY) output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    SetMaskNorm();
    LocalTensor<int8_t> feat8(TPosition::VECCALC, 0, 2U * s8B);
    LocalTensor<half> hIn(TPosition::VECCALC, 2U * s8B, hInB >> 1);
    LocalTensor<half> hPak(TPosition::VECCALC, 2U * s8B + hInB, hPakB >> 1);
    LocalTensor<int8_t> pak8(TPosition::VECCALC, 2U * s8B + hInB + hPakB, 2U * p8B);
    LocalTensor<int32_t> packMap(TPosition::VECCALC, 2U * s8B + hInB + hPakB + 2U * p8B, mB >> 2);
    uint32_t seed = 1U;
    while ((seed * W) & 7U) seed <<= 1;
    if (seed > pTile) seed = pTile;
    for (uint32_t r = 0U; r < seed; ++r)
        for (uint32_t c = 0U; c < W; ++c) packMap.SetValue(r * W + c, int32_t((r * rowStride + c) << 1));
    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    for (uint32_t filled = seed; filled < pTile;) {
        const uint32_t nr = (pTile - filled < filled) ? (pTile - filled) : filled;
        Adds(packMap[filled * W], packMap, int32_t(filled * (rowStride << 1)), nr * W);
        PipeBarrier<PIPE_V>(); filled += nr;
    }
    __gm__ int8_t *gmSrc = reinterpret_cast<__gm__ int8_t *>(src);
    __gm__ int32_t *gmIdx32 = reinterpret_cast<__gm__ int32_t *>(index);
    __ubuf__ int8_t *ubFeat8 = reinterpret_cast<__ubuf__ int8_t *>(0);
    __ubuf__ int32_t *ubIdx32 = reinterpret_cast<__ubuf__ int32_t *>(idxBase);
    const __ubuf__ uint64_t *ubIdx64 = reinterpret_cast<const __ubuf__ uint64_t *>(idxBase);
    LocalTensor<int32_t> idxT(TPosition::VECCALC, idxBase, maxChunk);
    const uint32_t rs2 = rowStride << 1, rs3 = rs2 + rowStride, rs4 = rowStride << 2;
    const uint32_t rs5 = rs4 + rowStride, rs6 = rs4 + rs2, rs7 = rs4 + rs3, rs8 = rowStride << 3;
    uint32_t step = 0U;
    for (uint32_t chunk = begin; chunk < end; chunk += maxChunk) {
        if (chunk > begin) { set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); }
        const uint32_t left = end - chunk, idxCnt = left < maxChunk ? left : maxChunk;
        if (((chunk | idxCnt) & 7U) == 0U)
            copy_gm_to_ubuf(ubIdx32, gmIdx32 + chunk, 0, 1, static_cast<uint16_t>(idxCnt >> 3), 0, 0);
        else
            copy_gm_to_ubuf_align_b32(ubIdx32, gmIdx32 + chunk, 0, 1, idxCnt << 2, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        Muls(idxT, idxT, int32_t(W), idxCnt);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        for (uint32_t off = 0U; off < idxCnt; off += pTile, ++step) {
            const uint32_t row = chunk + off, rem = end - row, rest = idxCnt - off, count = rest < pTile ? rest : pTile;
            const uint32_t ring = step & 1U;
            if (step >= 2U) wait_flag(PIPE_V, PIPE_MTE2, event_t(ring));
            __ubuf__ int8_t *act = ubFeat8 + ring * s8B;
            uint32_t s = 0U, bc = 0U;
            for (; s + 7U < count; s += 8U, bc += rs8) {
                const uint32_t ps = (off + s) >> 1;
                const uint64_t p0 = ubIdx64[ps], p1 = ubIdx64[ps + 1U], p2 = ubIdx64[ps + 2U], p3 = ubIdx64[ps + 3U];
                __ubuf__ int8_t *d = act + bc;
                copy_gm_to_ubuf_align_b8(d,             gmSrc + uint32_t(p0),       0, 1, W, 0, 0, 0, 0);
                copy_gm_to_ubuf_align_b8(d + rowStride, gmSrc + uint32_t(p0 >> 32), 0, 1, W, 0, 0, 0, 0);
                copy_gm_to_ubuf_align_b8(d + rs2,       gmSrc + uint32_t(p1),       0, 1, W, 0, 0, 0, 0);
                copy_gm_to_ubuf_align_b8(d + rs3,       gmSrc + uint32_t(p1 >> 32), 0, 1, W, 0, 0, 0, 0);
                copy_gm_to_ubuf_align_b8(d + rs4,       gmSrc + uint32_t(p2),       0, 1, W, 0, 0, 0, 0);
                copy_gm_to_ubuf_align_b8(d + rs5,       gmSrc + uint32_t(p2 >> 32), 0, 1, W, 0, 0, 0, 0);
                copy_gm_to_ubuf_align_b8(d + rs6,       gmSrc + uint32_t(p3),       0, 1, W, 0, 0, 0, 0);
                copy_gm_to_ubuf_align_b8(d + rs7,       gmSrc + uint32_t(p3 >> 32), 0, 1, W, 0, 0, 0, 0);
            }
            for (; s < count; ++s, bc += rowStride)
                copy_gm_to_ubuf_align_b8(act + bc, gmSrc + uint32_t(ubIdx32[off + s]), 0, 1, W, 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, event_t(ring)); wait_flag(PIPE_MTE2, PIPE_V, event_t(ring));
            if (step >= 2U) wait_flag(PIPE_MTE3, PIPE_V, event_t(ring));
            Cast(hIn, feat8[ring * s8B], RoundMode::CAST_NONE, count * rowStride);
            PipeBarrier<PIPE_V>();
            if (rem > 2U * pTile) set_flag(PIPE_V, PIPE_MTE2, event_t(ring));
            Gather(hPak.ReinterpretCast<uint16_t>(), hIn.ReinterpretCast<uint16_t>(), packMap.ReinterpretCast<uint32_t>(), 0U, count * W);
            PipeBarrier<PIPE_V>();
            Cast(pak8[ring * p8B], hPak, RoundMode::CAST_RINT, count * W);
            set_flag(PIPE_V, PIPE_MTE3, event_t(ring)); wait_flag(PIPE_V, PIPE_MTE3, event_t(ring));
            DataCopyPad(output[uint64_t(row) * W], pak8[ring * p8B], {1, count * W, 0, 0, 0});
            if (rem > 2U * pTile) set_flag(PIPE_MTE3, PIPE_V, event_t(ring));
        }
    }
}


template <int>
__aicore__ __attribute__((noinline, minsize)) void GatherMultiPassNarrow(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                                                         uint32_t W, uint32_t M, uint32_t begin, uint32_t end) {
    const bool is32 = (W == 4U || W == 8U || W == 16U);
    const bool is2 = (W == 2U);
    const bool is8 = !is32 && !is2;
    const uint32_t nCols = is32 ? (W >> 2) : (is2 ? 1U : W);
    const bool use112k = is32 && (nCols >= 2U);
    const uint32_t sliceRows = is32 ? ((use112k ? 28672U : 24576U) / nCols) : (is2 ? 49152U : (32768U / W));
    const uint32_t CHUNK = is32 ? (4096U / nCols) : (is2 ? 4096U : ((4096U / W) & ~127U));
    const uint32_t tblOff = is8 ? 32768U : 0U;
    const uint32_t outOff = use112k ? 114688U : 98304U;
    const uint32_t tmpOff = outOff + (is32 ? 16384U : 8192U);
    const uint32_t out8Off = tmpOff + (is32 ? 16384U : 8192U);
    const uint32_t idxOff = is8 ? (out8Off + 4096U) : out8Off;
    const uint32_t idxBytes = (CHUNK * 4U + 31U) & ~31U;
    const uint32_t relOff = idxOff + idxBytes;
    const uint32_t relFOff = is32 ? tmpOff : (relOff + idxBytes);
    const uint32_t m0Off = (is32 ? (relOff + idxBytes) : (relFOff + idxBytes)), m1Off = m0Off + 1024U;
    const uint32_t imapOff = m1Off + 1024U;
    GlobalTensor<int32_t> gIdx;
    GlobalTensor<int8_t> gSrc8, gOut8;
    GlobalTensor<uint16_t> gSrc16, gOut16;
    GlobalTensor<uint32_t> gSrc32, gOut32;
    gIdx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index));
    gSrc8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(src));
    gOut8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(out));
    gSrc16.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(src));
    gOut16.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(out));
    gSrc32.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(src));
    gOut32.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(out));
    SetMaskNorm();
    LocalTensor<int8_t>   tbl8(TPosition::VECCALC, 0U, 32768U);
    LocalTensor<uint16_t> tbl16(TPosition::VECCALC, tblOff, is2 ? 49152U : 32768U);
    LocalTensor<uint32_t> tbl32(TPosition::VECCALC, 0U, use112k ? 28672U : 24576U);
    LocalTensor<uint16_t> out16(TPosition::VECCALC, outOff, 4096U);
    LocalTensor<uint32_t> out32(TPosition::VECCALC, outOff, 4096U);
    LocalTensor<uint16_t> tmp16(TPosition::VECCALC, tmpOff, 4096U);
    LocalTensor<uint32_t> tmp32(TPosition::VECCALC, tmpOff, 4096U);
    LocalTensor<int8_t>   out8(TPosition::VECCALC, out8Off, 4096U);
    LocalTensor<int32_t>  idxT(TPosition::VECCALC, idxOff, CHUNK);
    LocalTensor<int32_t>  relI(TPosition::VECCALC, relOff, CHUNK);
    LocalTensor<float>    relF(TPosition::VECCALC, relFOff, CHUNK);
    LocalTensor<uint8_t>  m0(TPosition::VECCALC, m0Off, 512U);
    LocalTensor<uint8_t>  m1(TPosition::VECCALC, m1Off, 512U);
    LocalTensor<int32_t>  imap(TPosition::VECCALC, imapOff, 4096U);
    if (nCols > 1U) {
        const uint32_t eSz = is32 ? 4U : 2U;
        uint32_t seed = 1U;
        while ((seed * nCols) & 7U) seed <<= 1;
        if (seed > CHUNK) seed = CHUNK;
        for (uint32_t r = 0U; r < seed; ++r)
            for (uint32_t c = 0U; c < nCols; ++c)
                imap.SetValue(r * nCols + c, int32_t((c * CHUNK + r) * eSz));
        SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
        for (uint32_t filled = seed; filled < CHUNK;) {
            const uint32_t nr = (CHUNK - filled < filled) ? (CHUNK - filled) : filled;
            Adds(imap[filled * nCols], imap, int32_t(filled * eSz), nr * nCols);
            PipeBarrier<PIPE_V>(); filled += nr;
        }
    }
    const int32_t rowScale = is32 ? int32_t(W) : (is2 ? 2 : int32_t(W << 1));
    for (uint32_t row = begin; row < end; row += CHUNK) {
        const uint32_t rem = end - row, cnt = rem < CHUNK ? rem : CHUNK;
        const uint32_t cPad = is32 ? ((cnt + 63U) & ~63U) : ((cnt + 127U) & ~127U);
        if (((row | cnt) & 7U) == 0U) DataCopy(idxT, gIdx[row], cnt);
        else DataCopyPad(idxT, gIdx[row], {1, cnt << 2, 0, 0, 0},
                         DataCopyPadExtParams<int32_t>{true, 0, uint8_t(((cnt + 7U) & ~7U) - cnt), 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t lo = 0U; lo < M; lo += sliceRows) {
            const uint32_t sRows = (M - lo < sliceRows) ? (M - lo) : sliceRows;
            if (lo > 0U) { SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); }
            if (is8) {
                const uint32_t sBytes = sRows * W;
                const uint64_t gOff = uint64_t(lo) * W;
                if (((gOff | sBytes) & 31U) == 0U) DataCopy(tbl8, gSrc8[gOff], sBytes);
                else DataCopyPad(tbl8, gSrc8[gOff], {1, sBytes, 0, 0, 0}, DataCopyPadExtParams<int8_t>{false, 0, 0, 0});
            } else if (is2) {
                if (((lo | sRows) & 15U) == 0U) DataCopy(tbl16, gSrc16[lo], sRows);
                else DataCopyPad(tbl16, gSrc16[lo], {1, sRows << 1, 0, 0, 0}, DataCopyPadExtParams<uint16_t>{false, 0, 0, 0});
            } else {
                const uint32_t sWords = sRows * nCols;
                const uint64_t gOff = uint64_t(lo) * nCols;
                if (((gOff | sWords) & 7U) == 0U) DataCopy(tbl32, gSrc32[gOff], sWords);
                else DataCopyPad(tbl32, gSrc32[gOff], {1, sWords << 2, 0, 0, 0}, DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Adds(relI, idxT, -int32_t(lo), cPad); PipeBarrier<PIPE_V>();
            Cast(relF, relI, RoundMode::CAST_NONE, cPad); PipeBarrier<PIPE_V>();
            CompareScalar(m0, relF, 0.0f, CMPMODE::GE, cPad);
            CompareScalar(m1, relF, float(int32_t(sRows)), CMPMODE::LT, cPad);
            PipeBarrier<PIPE_V>();
            And(m0.ReinterpretCast<uint16_t>(), m0.ReinterpretCast<uint16_t>(), m1.ReinterpretCast<uint16_t>(), cPad >> 4);
            Maxs(relI, relI, int32_t(0), cPad); PipeBarrier<PIPE_V>();
            Mins(relI, relI, int32_t(sRows - 1U), cPad); PipeBarrier<PIPE_V>();
            Muls(relI, relI, rowScale, cPad); PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            if (is8) {
                Cast(tbl16.ReinterpretCast<half>(), tbl8, RoundMode::CAST_NONE, (sRows * W + 31U) & ~31U);
                PipeBarrier<PIPE_V>();
            }
            if (!is32) {
                for (uint32_t c = 0U; c < nCols; ++c) {
                    if (lo == 0U) Gather(out16[c * CHUNK], tbl16, relI.ReinterpretCast<uint32_t>(), 0U, cPad);
                    else {
                        Gather(tmp16, tbl16, relI.ReinterpretCast<uint32_t>(), 0U, cPad); PipeBarrier<PIPE_V>();
                        Select(out16[c * CHUNK].ReinterpretCast<half>(), m0, tmp16.ReinterpretCast<half>(),
                               out16[c * CHUNK].ReinterpretCast<half>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, cPad);
                    }
                    if (c + 1U < nCols) { PipeBarrier<PIPE_V>(); Adds(relI, relI, int32_t(2), cPad); PipeBarrier<PIPE_V>(); }
                }
            } else {
                for (uint32_t c = 0U; c < nCols; ++c) {
                    if (lo == 0U) Gather(out32[c * CHUNK], tbl32, relI.ReinterpretCast<uint32_t>(), 0U, cPad);
                    else {
                        Gather(tmp32, tbl32, relI.ReinterpretCast<uint32_t>(), 0U, cPad); PipeBarrier<PIPE_V>();
                        Select(out32[c * CHUNK].ReinterpretCast<float>(), m0, tmp32.ReinterpretCast<float>(),
                               out32[c * CHUNK].ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, cPad);
                    }
                    if (c + 1U < nCols) { PipeBarrier<PIPE_V>(); Adds(relI, relI, int32_t(4), cPad); PipeBarrier<PIPE_V>(); }
                }
            }
            PipeBarrier<PIPE_V>();
        }
        if (is8) {
            const uint32_t outElems = cnt * nCols;
            if (nCols > 1U) {
                Gather(tmp16, out16, imap.ReinterpretCast<uint32_t>(), 0U, (outElems + 15U) & ~15U);
                PipeBarrier<PIPE_V>();
                Cast(out8, tmp16.ReinterpretCast<half>(), RoundMode::CAST_RINT, (outElems + 31U) & ~31U);
            } else {
                Cast(out8, out16.ReinterpretCast<half>(), RoundMode::CAST_RINT, cPad);
            }
        } else if (is32 && nCols > 1U) {
            Gather(tmp32, out32, imap.ReinterpretCast<uint32_t>(), 0U, cnt * nCols);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (is8) {
            const uint32_t outBytes = cnt * W;
            const uint64_t gOff = uint64_t(row) * W;
            if (((gOff | outBytes) & 31U) == 0U) DataCopy(gOut8[gOff], out8, outBytes);
            else DataCopyPad(gOut8[gOff], out8, {1, outBytes, 0, 0, 0});
        } else if (is2) {
            if (((row | cnt) & 15U) == 0U) DataCopy(gOut16[row], out16, cnt);
            else DataCopyPad(gOut16[row], out16, {1, cnt << 1, 0, 0, 0});
        } else {
            const uint32_t outWords = cnt * nCols;
            const uint64_t gOff = uint64_t(row) * nCols;
            auto &srcW = (nCols > 1U) ? tmp32 : out32;
            if (((gOff | outWords) & 7U) == 0U) DataCopy(gOut32[gOff], srcW, outWords);
            else DataCopyPad(gOut32[gOff], srcW, {1, outWords << 2, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
}

template <typename DT_SRC, bool OVERLAP_DMA, bool USE_LOCAL_TABLE, bool DIRECT_INDEX,
          bool PACK_ROWS, bool FULL_INDEX, bool PAIRED_READ, bool WINDOW_TABLE, bool BYTE_OFFSETS>
__global__ __aicore__ void gather_coo(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                    GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(GatherCooTilingData);
    if constexpr (USE_LOCAL_TABLE && (DIRECT_INDEX || WINDOW_TABLE)) {
        const uint64_t pk = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
        const uint32_t rows = uint32_t(pk & 0xFFFFFU);
        const uint32_t rowsPerCore = uint32_t((pk >> 20) & 0xFFFFU);
        const uint32_t tableBytes = uint32_t(((pk >> 36) & 0xFFFFU) << 4);
        const uint32_t rowBytes = uint32_t(pk >> 52);
        const uint32_t begin = GetBlockIdx() * rowsPerCore;
        const uint32_t limit = begin + rowsPerCore;
        const uint32_t end = limit < rows ? limit : rows;
        if constexpr (OVERLAP_DMA && DIRECT_INDEX) GatherShortContigTable(src, index, out, tableBytes, begin, end - begin);
        else if constexpr (OVERLAP_DMA && WINDOW_TABLE) GatherShort128Table(src, index, out, tableBytes, begin, end - begin);
        else if constexpr (DIRECT_INDEX) GatherShortResident16(src, index, out, tableBytes, begin, end - begin);
        else GatherShortRow32Table(src, index, out, tableBytes, begin, end);
        return;
    }
    if constexpr (!USE_LOCAL_TABLE && DIRECT_INDEX && !PACK_ROWS && !OVERLAP_DMA) {
        const uint64_t pk = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
        const uint32_t rows = uint32_t(pk & 0x3FFFFFU);
        const uint32_t rowsPerCore = uint32_t((pk >> 22) & 0xFFFFU);
        const uint32_t rowBytes = uint32_t((pk >> 38) & 0x3FFFFU);
        const bool safeOffsets = ((pk >> 56) & 1ULL) != 0ULL;
        const uint32_t begin = GetBlockIdx() * rowsPerCore;
        const uint32_t limit = begin + rowsPerCore;
        const uint32_t end = limit < rows ? limit : rows;
        GatherDirectTile(src, index, out, rowBytes, begin, end - begin, safeOffsets);
        return;
    }
    if constexpr (BYTE_OFFSETS && PACK_ROWS) {
        const uint64_t pk = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
        const uint32_t rows = uint32_t(pk);
        const uint32_t rowsPerCore = uint32_t(pk >> 32);
        const uint32_t begin = GetBlockIdx() * rowsPerCore;
        const uint32_t limit = begin + rowsPerCore;
        const uint32_t end = limit < rows ? limit : rows;
        GatherByteStatic128(src, index, out, begin, end);
        return;
    }
    if constexpr (OVERLAP_DMA && !USE_LOCAL_TABLE && DIRECT_INDEX && !PACK_ROWS && FULL_INDEX && PAIRED_READ && !BYTE_OFFSETS) {
        const uint64_t pk = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
        const uint32_t rows = uint32_t(pk & 0x3FFFFFU);
        const uint32_t rowsPerCore = uint32_t((pk >> 22) & 0xFFFFU);
        const uint32_t rowBytes = uint32_t(((pk >> 38) & 0xFFFU) << 5);
        const uint32_t tileRows = uint32_t((pk >> 50) & 0x3FFU);
        const bool bypassY = ((pk >> 63) & 1ULL) != 0ULL;
        const uint32_t begin = GetBlockIdx() * rowsPerCore;
        const uint32_t limit = begin + rowsPerCore;
        const uint32_t end = limit < rows ? limit : rows;
        GatherWidePairedAivOnly(src, index, out, rowBytes, tileRows, bypassY, begin, end);
        return;
    }
    if constexpr (OVERLAP_DMA && !USE_LOCAL_TABLE && FULL_INDEX && PAIRED_READ && !BYTE_OFFSETS) {
        const uint64_t pk = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
        const uint32_t rows = uint32_t(pk & 0x3FFFFFU);
        const uint32_t rowsPerCore = uint32_t((pk >> 22) & 0xFFFFU);
        const uint32_t rowBytes = uint32_t(((pk >> 38) & 0xFFFU) << 5);
        const uint32_t tileRows = uint32_t((pk >> 50) & 0x3FFU);
        const uint32_t modeTag = uint32_t((pk >> 60) & 3U);
        const bool bypassY = ((pk >> 63) & 1ULL) != 0ULL;
        const uint32_t begin = GetBlockIdx() * rowsPerCore;
        const uint32_t limit = begin + rowsPerCore;
        const uint32_t end = limit < rows ? limit : rows;
        GatherFullIndexByteOffsets(src, index, out, rowBytes, tileRows, modeTag, bypassY, begin, end);
        return;
    }
    GET_TILING_DATA_WITH_STRUCT(GatherCooTilingData, plan, tiling);
    const uint32_t begin = GetBlockIdx() * plan.rowsPerCore;
    const uint32_t limit = begin + plan.rowsPerCore;
    const uint32_t end = limit < plan.rows ? limit : plan.rows;
    if constexpr (PACK_ROWS) {
        GatherPackedRows(src, index, out, plan.rowBytes, begin, end, plan.tileRows);
        return;
    }
    if constexpr (USE_LOCAL_TABLE) {
        GatherFromLocalTable(src, index, out, plan, begin, end);
        return;
    }
    if constexpr (OVERLAP_DMA && !FULL_INDEX && !USE_LOCAL_TABLE && !DIRECT_INDEX && !PACK_ROWS) {
        GatherChunkedUnaligned(src, index, out, plan, begin, end);
        return;
    }
}
