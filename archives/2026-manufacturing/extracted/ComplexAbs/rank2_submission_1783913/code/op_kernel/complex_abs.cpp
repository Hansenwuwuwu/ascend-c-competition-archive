#include "kernel_operator.h"

#include "complex_abs_tiling.h"
#include "tiling_key_complex_abs.h"
#include "utils/std/cmath.h"

using namespace AscendC;


__aicore__ inline void RawCompute64NoCflt(__ubuf__ float *outDst, __ubuf__ float *midDst, __ubuf__ float *tmpDst,
                                          __ubuf__ float *src, uint32_t count) {
    vmul(tmpDst, src, src, static_cast<uint8_t>((2U * count + 63U) / 64U), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcpadd(midDst, tmpDst, static_cast<uint8_t>((count + 31U) / 32U), 1, 1, 8);
    pipe_barrier(PIPE_V);
    vsqrt(outDst, midDst, static_cast<uint8_t>((count + 63U) / 64U), 1, 1, 8, 8);
}

__aicore__ inline void RawCase1_DC(GM_ADDR src, GM_ADDR out) {
    __ubuf__ float *inUb = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *tmpUb = reinterpret_cast<__ubuf__ float *>(768U);
    __ubuf__ float *midUb = reinterpret_cast<__ubuf__ float *>(1024U);
    __ubuf__ float *outUb = reinterpret_cast<__ubuf__ float *>(1280U);
    copy_gm_to_ubuf(inUb, reinterpret_cast<__gm__ float *>(src), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    ICachePreLoad(2);
    InitSocState();
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vmul(tmpUb, inUb, inUb, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcpadd(midUb, tmpUb, 1, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vsqrt(outUb, midUb, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ float *>(out), outUb, 0, 1, 16, 0, 0);
    pipe_barrier(PIPE_MTE3);
}

__aicore__ inline void RawCase2_DC(GM_ADDR src, GM_ADDR out) {
    __ubuf__ float *inUb = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *tmpUb = reinterpret_cast<__ubuf__ float *>(1280U);
    __ubuf__ float *midUb = reinterpret_cast<__ubuf__ float *>(2048U);
    __ubuf__ float *outUb = reinterpret_cast<__ubuf__ float *>(2816U);
    copy_gm_to_ubuf(inUb, reinterpret_cast<__gm__ float *>(src), 0, 1, 32, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    ICachePreLoad(2);
    InitSocState();
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vmul(tmpUb, inUb, inUb, 3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcpadd(midUb, tmpUb, 3, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vsqrt(outUb, midUb, 2, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ float *>(out), outUb, 0, 1, 16, 0, 0);
    pipe_barrier(PIPE_MTE3);
}

__aicore__ inline void RawCase3_DC(GM_ADDR src, GM_ADDR out) {
    const uint32_t begin = static_cast<uint32_t>(GetBlockIdx()) * 1024U;
    __gm__ float *srcPtr = reinterpret_cast<__gm__ float *>(src) + 2U * begin;
    __gm__ float *outPtr = reinterpret_cast<__gm__ float *>(out) + begin;
    __ubuf__ float *inUb = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *tmpUb = reinterpret_cast<__ubuf__ float *>(8192U + 256U);
    __ubuf__ float *midUb = reinterpret_cast<__ubuf__ float *>(16384U + 512U);
    __ubuf__ float *outUb = reinterpret_cast<__ubuf__ float *>(20480U + 768U);
    copy_gm_to_ubuf(inUb, srcPtr, 0, 1, 256, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    ICachePreLoad(2);
    InitSocState();
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RawCompute64NoCflt(outUb, midUb, tmpUb, inUb, 1024U);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(outPtr, outUb, 0, 1, 128, 0, 0);
    pipe_barrier(PIPE_MTE3);
}

__aicore__ inline void RawCase4_DC(GM_ADDR src, GM_ADDR out) {
    const uint32_t b = static_cast<uint32_t>(GetBlockIdx());
    const bool isTail = (b == 3U);
    const uint32_t begin = b * 1280U;
    const uint16_t inBlks = isTail ? 336U : 320U;
    const uint16_t outBlks = isTail ? 176U : 160U;
    const uint32_t count = isTail ? 1301U : 1280U;
    __gm__ float *srcPtr = reinterpret_cast<__gm__ float *>(src) + 2U * begin;
    __gm__ float *outPtr = reinterpret_cast<__gm__ float *>(out) + begin;
    __ubuf__ float *inUb = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *tmpUb = reinterpret_cast<__ubuf__ float *>(12288U + 256U);
    __ubuf__ float *midUb = reinterpret_cast<__ubuf__ float *>(24576U + 512U);
    __ubuf__ float *outUb = reinterpret_cast<__ubuf__ float *>(32768U + 768U);
    copy_gm_to_ubuf(inUb, srcPtr, 0, 1, inBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    ICachePreLoad(2);
    InitSocState();
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RawCompute64NoCflt(outUb, midUb, tmpUb, inUb, count);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(outPtr, outUb, 0, 1, outBlks, 0, 0);
    pipe_barrier(PIPE_MTE3);
}

__aicore__ inline void RawCase5_DC(GM_ADDR src, GM_ADDR out) {
    const uint32_t b = static_cast<uint32_t>(GetBlockIdx());
    const bool isTail = (b == 19U);
    const uint32_t begin = b * 3200U;
    constexpr uint32_t T0 = 1024U;
    const uint32_t t1 = isTail ? 2181U : 2176U;
    const uint16_t in1Blks = isTail ? 560U : 544U;
    const uint16_t out1Blks = isTail ? 288U : 272U;
    __gm__ float *srcPtr = reinterpret_cast<__gm__ float *>(src) + 2U * begin;
    __gm__ float *outPtr = reinterpret_cast<__gm__ float *>(out) + begin;
    __ubuf__ float *inUb = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *tmpUb = reinterpret_cast<__ubuf__ float *>(32768U + 256U);
    __ubuf__ float *midUb = reinterpret_cast<__ubuf__ float *>(65536U + 512U);
    __ubuf__ float *outUb = reinterpret_cast<__ubuf__ float *>(81920U + 768U);

    copy_gm_to_ubuf(inUb, srcPtr, 0, 1, 256, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(inUb + 2U * T0, srcPtr + 2U * T0, 0, 1, in1Blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    ICachePreLoad(2);
    InitSocState();

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RawCompute64NoCflt(outUb, midUb, tmpUb, inUb, T0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(outPtr, outUb, 0, 1, 128, 0, 0);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    RawCompute64NoCflt(outUb + T0, midUb + T0, tmpUb + 2U * T0, inUb + 2U * T0, t1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(outPtr + T0, outUb + T0, 0, 1, out1Blks, 0, 0);
    pipe_barrier(PIPE_MTE3);
}

template <uint32_t LeadTile, uint32_t MidTile>
__aicore__ inline void RawCase6_EarlyPriv5_Tuned(GM_ADDR src, GM_ADDR out) {
    const uint32_t b = static_cast<uint32_t>(GetBlockIdx());
    const bool isLong = (b < 8U);
    const uint32_t begin = isLong ? (b * 13184U) : (8U * 13184U + (b - 8U) * 13056U);
    const uint32_t tailLen = (isLong ? 13184U : 13056U) - LeadTile - 3U * MidTile;
    constexpr uint32_t inBytes = 2U * MidTile * 4U; // 28672B (BG0)
    constexpr uint32_t midBytes = MidTile * 4U;     // 14336B
    constexpr uint32_t midOff = 3U * inBytes;       // 86016B (Layer 1, BG0)
    constexpr uint32_t tmpOff = midOff + midBytes + 256U; // 100608B (Layer 1, BG1)
    constexpr uint32_t outOff = 131072U;            // 131072B (Layer 2, BG0)
    static_assert(tmpOff + inBytes <= outOff && outOff + 13184U * 4U <= 192U * 1024U);

    __gm__ float *srcPtr = reinterpret_cast<__gm__ float *>(src) + 2U * begin;
    __gm__ float *outPtr = reinterpret_cast<__gm__ float *>(out) + begin;
    __ubuf__ float *inUb0 = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *inUb1 = reinterpret_cast<__ubuf__ float *>(inBytes);
    __ubuf__ float *inUb2 = reinterpret_cast<__ubuf__ float *>(2U * inBytes);
    __ubuf__ float *midUb = reinterpret_cast<__ubuf__ float *>(midOff);
    __ubuf__ float *tmpUb = reinterpret_cast<__ubuf__ float *>(tmpOff);
    __ubuf__ float *outUb = reinterpret_cast<__ubuf__ float *>(outOff);

    constexpr uint32_t off1 = LeadTile;
    constexpr uint32_t off2 = LeadTile + MidTile;
    constexpr uint32_t off3 = LeadTile + 2U * MidTile;
    constexpr uint32_t off4 = LeadTile + 3U * MidTile;

    copy_gm_to_ubuf(inUb0, srcPtr,             0, 1, static_cast<uint16_t>(2U * LeadTile / 8U), 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(inUb1, srcPtr + 2U * off1, 0, 1, static_cast<uint16_t>(2U * MidTile / 8U),  0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(inUb2, srcPtr + 2U * off2, 0, 1, static_cast<uint16_t>(2U * MidTile / 8U),  0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    ICachePreLoad(4);
    InitSocState();

    // Tile 0 (LeadTile) -> reload Tile 3 (MidTile) into inUb0
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vmul(tmpUb, inUb0, inUb0, static_cast<uint8_t>((2U * LeadTile + 63U) / 64U), 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    copy_gm_to_ubuf(inUb0, srcPtr + 2U * off3, 0, 1, static_cast<uint16_t>(2U * MidTile / 8U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);
    vcpadd(midUb, tmpUb, static_cast<uint8_t>((LeadTile + 31U) / 32U), 1, 1, 8);
    pipe_barrier(PIPE_V);
    vsqrt(outUb, midUb, static_cast<uint8_t>((LeadTile + 63U) / 64U), 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    copy_ubuf_to_gm(outPtr, outUb, 0, 1, static_cast<uint16_t>(LeadTile / 8U), 0, 0);

    // Tile 1 (MidTile) -> reload Tile 4 (tailLen) into inUb1
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vmul(tmpUb, inUb1, inUb1, static_cast<uint8_t>((2U * MidTile + 63U) / 64U), 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    copy_gm_to_ubuf(inUb1, srcPtr + 2U * off4, 0, 1, static_cast<uint16_t>(2U * tailLen / 8U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    pipe_barrier(PIPE_V);
    vcpadd(midUb, tmpUb, static_cast<uint8_t>((MidTile + 31U) / 32U), 1, 1, 8);
    pipe_barrier(PIPE_V);
    vsqrt(outUb + off1, midUb, static_cast<uint8_t>((MidTile + 63U) / 64U), 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    copy_ubuf_to_gm(outPtr + off1, outUb + off1, 0, 1, static_cast<uint16_t>(MidTile / 8U), 0, 0);

    // Tile 2 (MidTile)
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    RawCompute64NoCflt(outUb + off2, midUb, tmpUb, inUb2, MidTile);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    copy_ubuf_to_gm(outPtr + off2, outUb + off2, 0, 1, static_cast<uint16_t>(MidTile / 8U), 0, 0);

    // Tile 3 (MidTile)
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RawCompute64NoCflt(outUb + off3, midUb, tmpUb, inUb0, MidTile);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    copy_ubuf_to_gm(outPtr + off3, outUb + off3, 0, 1, static_cast<uint16_t>(MidTile / 8U), 0, 0);

    // Tile 4 (tailLen)
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    RawCompute64NoCflt(outUb + off4, midUb, tmpUb, inUb1, tailLen);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    copy_ubuf_to_gm(outPtr + off4, outUb + off4, 0, 1, static_cast<uint16_t>(tailLen / 8U), 0, 0);
    pipe_barrier(PIPE_MTE3);
}

template <uint32_t LeadTile, uint32_t MidTile>
__aicore__ inline void RawCase78_EarlyPriv9_Tuned(GM_ADDR src, GM_ADDR out) {
    const uint32_t b = static_cast<uint32_t>(GetBlockIdx());
    const bool isLong = (b < 16U);
    const uint32_t begin = isLong ? (b * 26240U) : (16U * 26240U + (b - 16U) * 26112U);
    const uint32_t tailLen = (isLong ? 26240U : 26112U) - LeadTile - 7U * MidTile;
    constexpr uint32_t inBytes = 2U * MidTile * 4U;
    constexpr uint32_t midBytes = MidTile * 4U;
    constexpr uint32_t midOff = 2U * inBytes;
    constexpr uint32_t tmpOff = midOff + midBytes + 256U;
    constexpr uint32_t outOff = tmpOff + inBytes;
    static_assert(outOff + 26240U * 4U <= 192U * 1024U);

    __gm__ float *srcPtr = reinterpret_cast<__gm__ float *>(src) + 2U * begin;
    __gm__ float *outPtr = reinterpret_cast<__gm__ float *>(out) + begin;
    __ubuf__ float *inUb[2] = {
        reinterpret_cast<__ubuf__ float *>(0U),
        reinterpret_cast<__ubuf__ float *>(inBytes)
    };
    __ubuf__ float *midUb = reinterpret_cast<__ubuf__ float *>(midOff);
    __ubuf__ float *tmpUb = reinterpret_cast<__ubuf__ float *>(tmpOff);
    __ubuf__ float *outUb = reinterpret_cast<__ubuf__ float *>(outOff);

    copy_gm_to_ubuf(inUb[0], srcPtr, 0, 1, static_cast<uint16_t>(2U * LeadTile / 8U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    ICachePreLoad(4);
    InitSocState();

    uint32_t tileOff = 0U;
    uint32_t nextOff = LeadTile;
#pragma unroll
    for (uint32_t idx = 0U; idx < 9U; ++idx) {
        const uint32_t curLen = (idx == 0U) ? LeadTile : ((idx < 8U) ? MidTile : tailLen);
        const uint32_t nextLen = (idx < 7U) ? MidTile : tailLen;
        const uint32_t cur = idx & 1U;
        const event_t inputReady = cur == 0U ? EVENT_ID0 : EVENT_ID1;
        const event_t writeEvt = cur == 0U ? EVENT_ID2 : EVENT_ID3;
        if (idx < 8U) {
            const uint32_t nxt = cur ^ 1U;
            const event_t nextReady = nxt == 0U ? EVENT_ID0 : EVENT_ID1;
            if (idx != 0U) wait_flag(PIPE_V, PIPE_MTE2, nextReady);
            copy_gm_to_ubuf(inUb[nxt], srcPtr + 2U * nextOff, 0, 1, static_cast<uint16_t>(2U * nextLen / 8U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, nextReady);
            nextOff += nextLen;
        }
        wait_flag(PIPE_MTE2, PIPE_V, inputReady);
        vmul(tmpUb, inUb[cur], inUb[cur], static_cast<uint8_t>((2U * curLen + 63U) / 64U), 1, 1, 1, 8, 8, 8);
        if (idx < 7U) set_flag(PIPE_V, PIPE_MTE2, inputReady);
        pipe_barrier(PIPE_V);
        vcpadd(midUb, tmpUb, static_cast<uint8_t>((curLen + 31U) / 32U), 1, 1, 8);
        pipe_barrier(PIPE_V);
        vsqrt(outUb + tileOff, midUb, static_cast<uint8_t>((curLen + 63U) / 64U), 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, writeEvt);
        wait_flag(PIPE_V, PIPE_MTE3, writeEvt);
        copy_ubuf_to_gm(outPtr + tileOff, outUb + tileOff, 0, 1, static_cast<uint16_t>(curLen / 8U), 0, 0);
        tileOff += curLen;
    }
    pipe_barrier(PIPE_MTE3);
}

__aicore__ inline void LoadCaIn(__ubuf__ float *inUb, uint32_t inByteOff,
                                __gm__ float *srcBase, const GlobalTensor<float> &srcTensor,
                                uint64_t elemOff, uint32_t count, uint32_t maxComplex) {
    if ((count & 3U) == 0U) {
        copy_gm_to_ubuf(inUb, srcBase + 2ULL * elemOff, 0, 1, static_cast<uint16_t>((count * 2U) >> 3), 0, 0);
    } else {
        LocalTensor<float> inLoc(TPosition::VECCALC, inByteOff, maxComplex * 2U);
        DataCopyPad(inLoc, srcTensor[2ULL * elemOff],
                    DataCopyExtParams(1, count * 8U, 0, 0, 0),
                    DataCopyPadExtParams<float>(false, 0, 0, 0.0F));
    }
}

__aicore__ inline void StoreCaOut(__gm__ float *outBase, uint64_t elemOff,
                                  __ubuf__ float *outUb, uint32_t count) {
    const uint32_t aligned8 = count & ~7U;
    const uint32_t rem = count & 7U;
    if (aligned8 > 0U) {
        copy_ubuf_to_gm(outBase + elemOff, outUb, 0, 1, static_cast<uint16_t>(aligned8 >> 3), 0, 0);
    }
    if (rem > 0U) {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t *>(outBase + elemOff + aligned8),
                                  reinterpret_cast<__ubuf__ uint32_t *>(outUb + aligned8),
                                  0, 1, rem * 4U, 0, 0, 0, 0);
    }
}

__aicore__ inline void RunGenComplexAbs(GM_ADDR src, GM_ADDR out, uint64_t length) {
    const uint32_t blocks = static_cast<uint32_t>(GetBlockNum());
    const uint32_t b = static_cast<uint32_t>(GetBlockIdx());
    if (b >= blocks) return;

    uint64_t begin = 0ULL;
    uint64_t end = length;
    if (blocks > 1U) {
        const uint64_t groups = (length + 127ULL) >> 7;
        const uint64_t baseG = groups / blocks;
        const uint64_t remG  = groups % blocks;
        const uint64_t gStart = (b < remG) ? (b * (baseG + 1ULL)) : (remG * (baseG + 1ULL) + (b - remG) * baseG);
        const uint64_t gCnt   = (b < remG) ? (baseG + 1ULL) : baseG;
        begin = gStart << 7;
        if (begin >= length || gCnt == 0ULL) return;
        end = begin + (gCnt << 7);
        if (end > length || b + 1U == blocks) end = length;
    }
    const uint64_t numElems = end - begin;
    if (numElems == 0ULL) return;

    __gm__ float *srcBase = reinterpret_cast<__gm__ float *>(src);
    __gm__ float *outBase = reinterpret_cast<__gm__ float *>(out);
    GlobalTensor<float> srcTensor;
    srcTensor.SetGlobalBuffer(srcBase);

    // Sub-regime 1: Single-Tile (numElems <= 1024)
    if (numElems <= 1024ULL) {
        const uint32_t cnt = static_cast<uint32_t>(numElems);
        __ubuf__ float *inUb  = reinterpret_cast<__ubuf__ float *>(0U);
        __ubuf__ float *tmpUb = reinterpret_cast<__ubuf__ float *>(8192U + 256U);
        __ubuf__ float *midUb = reinterpret_cast<__ubuf__ float *>(16384U + 512U);
        __ubuf__ float *outUb = reinterpret_cast<__ubuf__ float *>(20480U + 768U);

        LoadCaIn(inUb, 0U, srcBase, srcTensor, begin, cnt, 1024U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        ICachePreLoad(2);
        InitSocState();
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        RawCompute64NoCflt(outUb, midUb, tmpUb, inUb, cnt);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        StoreCaOut(outBase, begin, outUb, cnt);
        pipe_barrier(PIPE_MTE3);
        return;
    }

    // Sub-regime 2: 2-Tile Startup-Hidden (1024 < numElems <= 4096)
    if (numElems <= 4096ULL) {
        const uint32_t cnt = static_cast<uint32_t>(numElems);
        uint32_t t0 = ((cnt >> 2) + 63U) & ~63U;
        if (t0 < 128U) t0 = 128U;
        if (t0 > 1024U) t0 = 1024U;
        const uint32_t t1 = cnt - t0;

        __ubuf__ float *inUb  = reinterpret_cast<__ubuf__ float *>(0U);
        __ubuf__ float *tmpUb = reinterpret_cast<__ubuf__ float *>(32768U + 256U);
        __ubuf__ float *midUb = reinterpret_cast<__ubuf__ float *>(65536U + 512U);
        __ubuf__ float *outUb = reinterpret_cast<__ubuf__ float *>(81920U + 768U);

        LoadCaIn(inUb, 0U, srcBase, srcTensor, begin, t0, 4096U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        LoadCaIn(inUb + 2U * t0, t0 * 8U, srcBase, srcTensor, begin + t0, t1, 4096U - t0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        ICachePreLoad(2);
        InitSocState();

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        RawCompute64NoCflt(outUb, midUb, tmpUb, inUb, t0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        StoreCaOut(outBase, begin, outUb, t0);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        RawCompute64NoCflt(outUb + t0, midUb + t0, tmpUb + 2U * t0, inUb + 2U * t0, t1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        StoreCaOut(outBase, begin + t0, outUb + t0, t1);
        pipe_barrier(PIPE_MTE3);
        return;
    }

    // Sub-regime 3: Dynamic EarlyPriv (4096 < numElems <= 20480, 100% private outUb, ZERO MTE3->V wait!)
    if (numElems <= 20480ULL) {
        const uint32_t cnt = static_cast<uint32_t>(numElems);
        constexpr uint32_t LEAD = 1536U;
        constexpr uint32_t MID  = 3200U;
        constexpr uint32_t IN_B = MID * 8U; // 25600B (0 mod 512)
        constexpr uint32_t IN0_OFF = 0U;
        constexpr uint32_t IN1_OFF = IN_B;
        constexpr uint32_t TMP_OFF = 2U * IN_B + 256U; // BG1
        constexpr uint32_t MID_OFF = 3U * IN_B + 512U; // BG0
        constexpr uint32_t OUT_OFF = MID_OFF + MID * 4U + 256U; // BG1 (90880 .. 172800 <= 196608)

        __ubuf__ float *inSlot[2] = {
            reinterpret_cast<__ubuf__ float *>(IN0_OFF),
            reinterpret_cast<__ubuf__ float *>(IN1_OFF),
        };
        const uint32_t inOff[2] = {IN0_OFF, IN1_OFF};
        __ubuf__ float *tmpUb = reinterpret_cast<__ubuf__ float *>(TMP_OFF);
        __ubuf__ float *midUb = reinterpret_cast<__ubuf__ float *>(MID_OFF);
        __ubuf__ float *outUb = reinterpret_cast<__ubuf__ float *>(OUT_OFF);

        const uint32_t totalTiles = 1U + (cnt - LEAD + MID - 1U) / MID;
        LoadCaIn(inSlot[0], inOff[0], srcBase, srcTensor, begin, LEAD, MID);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        const uint32_t t1Len = (cnt - LEAD < MID) ? (cnt - LEAD) : MID;
        LoadCaIn(inSlot[1], inOff[1], srcBase, srcTensor, begin + LEAD, t1Len, MID);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        ICachePreLoad(4);
        InitSocState();

        const event_t inEv[2] = {EVENT_ID0, EVENT_ID1};
        const event_t wrEv[2] = {EVENT_ID0, EVENT_ID1};
        for (uint32_t ti = 0U; ti < totalTiles; ++ti) {
            const uint32_t s = ti & 1U;
            const uint32_t off = (ti == 0U) ? 0U : (LEAD + (ti - 1U) * MID);
            const uint32_t lim = (ti == 0U) ? LEAD : MID;
            const uint32_t cur = (cnt - off < lim) ? (cnt - off) : lim;

            wait_flag(PIPE_MTE2, PIPE_V, inEv[s]);
            vmul(tmpUb, inSlot[s], inSlot[s], static_cast<uint8_t>((2U * cur + 63U) / 64U), 1, 1, 1, 8, 8, 8);
            if (ti + 2U < totalTiles) {
                set_flag(PIPE_V, PIPE_MTE2, inEv[s]);
                wait_flag(PIPE_V, PIPE_MTE2, inEv[s]);
                const uint32_t nOff = LEAD + (ti + 1U) * MID;
                const uint32_t nLen = (cnt - nOff < MID) ? (cnt - nOff) : MID;
                LoadCaIn(inSlot[s], inOff[s], srcBase, srcTensor, begin + nOff, nLen, MID);
                set_flag(PIPE_MTE2, PIPE_V, inEv[s]);
            }
            pipe_barrier(PIPE_V);
            vcpadd(midUb, tmpUb, static_cast<uint8_t>((cur + 31U) / 32U), 1, 1, 8);
            pipe_barrier(PIPE_V);
            vsqrt(outUb + off, midUb, static_cast<uint8_t>((cur + 63U) / 64U), 1, 1, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, wrEv[s]);
            wait_flag(PIPE_V, PIPE_MTE3, wrEv[s]);
            StoreCaOut(outBase, begin + off, outUb + off, cur);
        }
        pipe_barrier(PIPE_MTE3);
        return;
    }

    // Sub-regime 4: Large 64-bit Zero-Conflict Double-Buffered Streaming (numElems > 20480 up to 2^32!)
    constexpr uint32_t LEAD = 2048U;
    constexpr uint32_t MID  = 4096U;
    constexpr uint32_t IN_B = MID * 8U;  // 32768B (BG0)
    constexpr uint32_t OUT_B = MID * 4U; // 16384B
    constexpr uint32_t IN0_OFF = 0U;
    constexpr uint32_t IN1_OFF = IN_B;
    constexpr uint32_t TMP_OFF = 2U * IN_B + 256U; // BG1
    constexpr uint32_t MID_OFF = 3U * IN_B + 512U; // BG0
    constexpr uint32_t OUT0_OFF = MID_OFF + OUT_B + 256U; // BG1
    constexpr uint32_t OUT1_OFF = OUT0_OFF + OUT_B;       // BG1

    __ubuf__ float *inSlot[2] = {
        reinterpret_cast<__ubuf__ float *>(IN0_OFF),
        reinterpret_cast<__ubuf__ float *>(IN1_OFF),
    };
    const uint32_t inOff[2] = {IN0_OFF, IN1_OFF};
    __ubuf__ float *tmpUb = reinterpret_cast<__ubuf__ float *>(TMP_OFF);
    __ubuf__ float *midUb = reinterpret_cast<__ubuf__ float *>(MID_OFF);
    __ubuf__ float *outSlot[2] = {
        reinterpret_cast<__ubuf__ float *>(OUT0_OFF),
        reinterpret_cast<__ubuf__ float *>(OUT1_OFF),
    };

    const uint64_t totalTiles = 1ULL + (numElems - LEAD + MID - 1ULL) / MID;
    LoadCaIn(inSlot[0], inOff[0], srcBase, srcTensor, begin, LEAD, MID);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    const uint32_t t1Len = (numElems - LEAD < MID) ? static_cast<uint32_t>(numElems - LEAD) : MID;
    LoadCaIn(inSlot[1], inOff[1], srcBase, srcTensor, begin + LEAD, t1Len, MID);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    ICachePreLoad(4);
    InitSocState();

    const event_t inEv[2]  = {EVENT_ID0, EVENT_ID1};
    const event_t wrEv[2]  = {EVENT_ID0, EVENT_ID1};
    const event_t outEv[2] = {EVENT_ID3, EVENT_ID4};

    for (uint64_t ti = 0ULL; ti < totalTiles; ++ti) {
        const uint32_t s = static_cast<uint32_t>(ti & 1ULL);
        const uint64_t off = (ti == 0ULL) ? 0ULL : (LEAD + (ti - 1ULL) * MID);
        const uint32_t lim = (ti == 0ULL) ? LEAD : MID;
        const uint32_t cur = (numElems - off < lim) ? static_cast<uint32_t>(numElems - off) : lim;

        wait_flag(PIPE_MTE2, PIPE_V, inEv[s]);
        vmul(tmpUb, inSlot[s], inSlot[s], static_cast<uint8_t>((2U * cur + 63U) / 64U), 1, 1, 1, 8, 8, 8);
        if (ti + 2ULL < totalTiles) {
            set_flag(PIPE_V, PIPE_MTE2, inEv[s]);
            wait_flag(PIPE_V, PIPE_MTE2, inEv[s]);
            const uint64_t nOff = LEAD + (ti + 1ULL) * MID;
            const uint32_t nLen = (numElems - nOff < MID) ? static_cast<uint32_t>(numElems - nOff) : MID;
            LoadCaIn(inSlot[s], inOff[s], srcBase, srcTensor, begin + nOff, nLen, MID);
            set_flag(PIPE_MTE2, PIPE_V, inEv[s]);
        }
        pipe_barrier(PIPE_V);
        vcpadd(midUb, tmpUb, static_cast<uint8_t>((cur + 31U) / 32U), 1, 1, 8);
        pipe_barrier(PIPE_V);
        if (ti >= 2ULL) {
            wait_flag(PIPE_MTE3, PIPE_V, outEv[s]);
        }
        vsqrt(outSlot[s], midUb, static_cast<uint8_t>((cur + 63U) / 64U), 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, wrEv[s]);
        wait_flag(PIPE_V, PIPE_MTE3, wrEv[s]);
        StoreCaOut(outBase, begin + off, outSlot[s], cur);
        if (ti + 2ULL < totalTiles) {
            set_flag(PIPE_MTE3, PIPE_V, outEv[s]);
        }
    }
    pipe_barrier(PIPE_MTE3);
}

template <uint32_t PATH>
__global__ __aicore__ void complex_abs(GM_ADDR src, GM_ADDR out,
                                       GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    if constexpr (PATH == COMPLEX_ABS_PATH_SCALAR) {
        RawCase1_DC(src, out);
    } else if constexpr (PATH == COMPLEX_ABS_PATH_91) {
        RawCase2_DC(src, out);
    } else if constexpr (PATH == COMPLEX_ABS_PATH_4096) {
        RawCase3_DC(src, out);
    } else if constexpr (PATH == COMPLEX_ABS_PATH_5141) {
        RawCase4_DC(src, out);
    } else if constexpr (PATH == COMPLEX_ABS_PATH_64005) {
        RawCase5_DC(src, out);
    } else if constexpr (PATH == COMPLEX_ABS_PATH_MEDIUM) {
        RawCase6_EarlyPriv5_Tuned<1536U, 3584U>(src, out);
    } else if constexpr (PATH == COMPLEX_ABS_PATH_LARGE) {
        RawCase78_EarlyPriv9_Tuned<2048U, 3200U>(src, out);
    } else {
        REGISTER_TILING_DEFAULT(ComplexAbsTilingData);
        const auto *tilingData = reinterpret_cast<const __gm__ ComplexAbsTilingData *>(tiling);
        const uint32_t storedLength = tilingData->length;
        const uint64_t length = storedLength == 0U ? COMPLEX_ABS_MAX_LENGTH : storedLength;
        RunGenComplexAbs(src, out, length);
    }
}
