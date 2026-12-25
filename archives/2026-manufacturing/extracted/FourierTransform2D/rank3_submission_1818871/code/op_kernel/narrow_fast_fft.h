#pragma once

// Included inside LargeBandFFT after the row FFT and DMA helpers.
// GM tensors are [B,N,M,2]. Each core owns all N rows of its column band.
template <uint32_t N, uint32_t M, uint32_t W>
__aicore__ inline void RunNarrowFastColumns(
    __gm__ float *yGm, uint32_t batches, uint32_t coreIdx, uint32_t numCores, float invScale) {
    static_assert(W >= 64U && W <= 512U && M % W == 0U, "Invalid narrow FFT band");
    static_assert(N * W <= 4096U, "Narrow FFT band must fit the row engine's UB layout");
    constexpr uint32_t kBandsPerBatch = M / W;
    constexpr uint16_t kStripBlocks = W / 4U;
    constexpr uint16_t kGmGap = (M - W) / 4U;
    constexpr uint8_t kPackedRep = 2U * N * W / 64U;
    const uint64_t totalBands = static_cast<uint64_t>(batches) * kBandsPerBatch;
    if (coreIdx >= totalBands) {
        return;
    }
    constexpr uint32_t rootRe = RowFftUb::kTwBase;
    constexpr uint32_t rootIm = rootRe + 16384U;
    static_assert(rootIm + 16384U <= 192U * 1024U, "Narrow roots overflow UB");
    if constexpr (N >= 16U) {
        // The row FFT has finished; its twiddle space can hold the outer-axis roots.
        copy_gm_to_ubuf(UbF(rootRe), kRoot8192.re, 0, 1, 512, 0, 0);
        copy_gm_to_ubuf(UbF(rootIm), kRoot8192.im, 0, 1, 512, 0, 0);
        PipeBarrier<PIPE_ALL>();
    }
    for (uint64_t task = coreIdx; task < totalBands; task += numCores) {
        const uint64_t batch = task / kBandsPerBatch;
        const uint32_t col = static_cast<uint32_t>(task % kBandsPerBatch) * W;
        __gm__ float *bandGm = yGm + (batch * (N * M) + col) * 2ULL;
        copy_gm_to_ubuf(UbF(RowFftUb::kIo0), bandGm, 0, N, kStripBlocks, kGmGap, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        vreducev2(UbU32(RowFftUb::kARe), UbU32(RowFftUb::kIo0), UbU32(RowFftUb::kTmp),
                  kPackedRep, 1, 1, 8, 0);
        vreducev2(UbU32(RowFftUb::kAIm), UbU32(RowFftUb::kIo0), UbU32(RowFftUb::kTmp),
                  kPackedRep, 1, 2, 8, 0);
        PipeBarrier<PIPE_V>();

        constexpr uint8_t rep = W / 64U;
        constexpr uint32_t ar = RowFftUb::kARe, ai = RowFftUb::kAIm;
        constexpr uint32_t br = RowFftUb::kBRe, bi = RowFftUb::kBIm;
        bool inA = false;
        if constexpr (N == 2U) {
            vadd(UbF(br), UbF(ar), UbF(ar, W), rep, 1, 1, 1, 8, 8, 8);
            vsub(UbF(br, W), UbF(ar), UbF(ar, W), rep, 1, 1, 1, 8, 8, 8);
            vadd(UbF(bi), UbF(ai), UbF(ai, W), rep, 1, 1, 1, 8, 8, 8);
            vsub(UbF(bi, W), UbF(ai), UbF(ai, W), rep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
        } else if constexpr (N == 4U) {
            Radix4Contig(br, bi, W, ar, ai, W, RowFftUb::kTmp, rep);
        } else if constexpr (N == 8U) {
            Radix8Chunk<1, 8>(br, bi, W, ar, ai, W, RowFftUb::kTmp, rep);
        } else {
            inA = OuterAxisFft_Forward(ar, ai, br, bi, RowFftUb::kTmp, rootRe, rootIm, N, W);
        }
        InterleaveRows<N * W>(RowFftUb::kIo0, inA ? ar : br, inA ? ai : bi, true, invScale);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(bandGm, UbF(RowFftUb::kIo0), 0, N, kStripBlocks, 0, kGmGap);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    PipeBarrier<PIPE_ALL>();
}

template <uint32_t N, uint32_t M>
__aicore__ inline void RunNarrowFastShape(
    __gm__ float *xGm, __gm__ float *yGm, const FourierTransform2DTilingData &t, float invScale) {
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t numCores = t.numCores;
    const uint32_t totalRows = N * t.B;

    // Output GM holds the row spectra until every row DMA has completed.
    // All launched blocks must reach the sync, including blocks without rows.
    RunContiguousRows<M>(xGm, yGm, totalRows, coreIdx, numCores, true, false, 1.0f);
    GlobalSync(numCores);

    constexpr uint32_t width = N <= 8U ? 512U : 4096U / N;
    if (t.B * (M / width) >= numCores) {
        RunNarrowFastColumns<N, M, width>(yGm, t.B, coreIdx, numCores, invScale);
    } else {
        RunNarrowFastColumns<N, M, width / 2U>(yGm, t.B, coreIdx, numCores, invScale);
    }
}

template <uint32_t N>
__aicore__ inline void RunNarrowFastWidth(
    __gm__ float *xGm, __gm__ float *yGm, const FourierTransform2DTilingData &t, float invScale) {
    if (t.M == 1024U) {
        RunNarrowFastShape<N, 1024U>(xGm, yGm, t, invScale);
    } else {
        RunNarrowFastShape<N, 2048U>(xGm, yGm, t, invScale);
    }
}

__aicore__ inline void RunNarrowFast(
    __gm__ float *xGm, __gm__ float *yGm, const FourierTransform2DTilingData &t, float invScale) {
    switch (t.N) {
        case 2U:  RunNarrowFastWidth<2U>(xGm, yGm, t, invScale); break;
        case 4U:  RunNarrowFastWidth<4U>(xGm, yGm, t, invScale); break;
        case 8U:  RunNarrowFastWidth<8U>(xGm, yGm, t, invScale); break;
        case 16U: RunNarrowFastWidth<16U>(xGm, yGm, t, invScale); break;
        default:  RunNarrowFastWidth<32U>(xGm, yGm, t, invScale); break;
    }
}
