#include "kernel_operator.h"

#include "segment_min_csr_tiling.h"
#include "tiling_key_segment_min_csr.h"
#include "segment_ranges.h"
#include "segment_top_block.h"

namespace {
using namespace AscendC;
using namespace segment_min_csr_tiling;

template <typename T>
__aicore__ inline void RunFallback(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR argOut,
                                   const SegmentMinCsrTilingData &tiling) {
    const uint32_t cols = tiling.cols;
    const uint32_t alignedCols = tiling.alignedCols;
    const uint32_t tileRows = tiling.tileRows;
    const uint32_t srcRows = tiling.srcRows;
    const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint64_t first64 = static_cast<uint64_t>(blkIdx) * tiling.segmentsPerCore;
    if (first64 >= tiling.segments) return;
    const uint32_t firstSegment = static_cast<uint32_t>(first64);
    const uint32_t remainingSeg = tiling.segments - firstSegment;
    const uint32_t endSegment = firstSegment + (remainingSeg < tiling.segmentsPerCore ? remainingSeg : tiling.segmentsPerCore);

    const uint32_t floatBytes = alignedCols * 4U;
    const uint32_t bestOff = 0U;
    const uint32_t indexOff = floatBytes;
    const uint32_t castOff = 2U * floatBytes;
    const uint32_t argOff = (sizeof(T) == 4U) ? (2U * floatBytes) : (3U * floatBytes);
    const uint32_t rowIdxOff = argOff + alignedCols * 8U;
    const uint32_t maskOff = rowIdxOff + 2048U;
    const uint32_t mAddrOff = maskOff + 512U;
    const uint32_t srcOff = mAddrOff + 256U;

    auto *__restrict__ mAddrP  = reinterpret_cast<__ubuf__ uint32_t *>(LocalTensor<uint32_t>(TPosition::VECCALC, mAddrOff, 64U).GetPhyAddr());
    auto *__restrict__ maskP   = reinterpret_cast<__ubuf__ uint8_t *>(LocalTensor<uint8_t>(TPosition::VECCALC, maskOff, 512U).GetPhyAddr());
    auto *__restrict__ bestP   = reinterpret_cast<__ubuf__ float *>(LocalTensor<float>(TPosition::VECCALC, bestOff, alignedCols).GetPhyAddr());
    auto *__restrict__ idxP    = reinterpret_cast<__ubuf__ float *>(LocalTensor<float>(TPosition::VECCALC, indexOff, alignedCols).GetPhyAddr());
    auto *__restrict__ rowIdxP = reinterpret_cast<__ubuf__ float *>(LocalTensor<float>(TPosition::VECCALC, rowIdxOff, 512U).GetPhyAddr());
    auto *__restrict__ argP    = reinterpret_cast<__ubuf__ int64_t *>(LocalTensor<int64_t>(TPosition::VECCALC, argOff, alignedCols).GetPhyAddr());
    auto srcUb   = LocalTensor<T>(TPosition::VECCALC, srcOff, tileRows * alignedCols);
    auto castUb  = LocalTensor<float>(TPosition::VECCALC, castOff, alignedCols);
    auto castOut = LocalTensor<T>(TPosition::VECCALC, castOff, alignedCols);

    const uint32_t mPhy = static_cast<uint32_t>(reinterpret_cast<uint64_t>(maskP));
    for (uint32_t i = 0U; i < 8U; ++i) mAddrP[i] = mPhy;
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    GlobalTensor<int64_t> ptrGm;
    ptrGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(indptr));
    DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE>(ptrGm);
    PipeBarrier<PIPE_ALL>();

    volatile const __gm__ int64_t *rawPtr = reinterpret_cast<volatile const __gm__ int64_t *>(indptr);
    const uint8_t rep64 = static_cast<uint8_t>(alignedCols >> 6);
    const uint32_t rowBytes = cols * static_cast<uint32_t>(sizeof(T));
    const uint32_t paddedBlocks = (rowBytes + kBlockBytes - 1U) / kBlockBytes;
    const uint32_t stride = alignedCols * static_cast<uint32_t>(sizeof(T)) / kBlockBytes - paddedBlocks;

    #pragma unroll 1
    for (uint32_t seg = firstSegment; seg < endSegment; ++seg) {
        int64_t b64 = rawPtr[seg];
        int64_t e64 = rawPtr[seg + 1U];
        if (b64 < 0LL) b64 = 0LL;
        if (b64 > static_cast<int64_t>(srcRows)) b64 = static_cast<int64_t>(srcRows);
        if (e64 < b64) e64 = b64;
        if (e64 > static_cast<int64_t>(srcRows)) e64 = static_cast<int64_t>(srcRows);
        const uint32_t begin = static_cast<uint32_t>(b64);
        const uint32_t end   = static_cast<uint32_t>(e64);

        set_vector_mask(~0ULL, ~0ULL);
        if (begin == end) {
            float z = 0.0f;
            float r = static_cast<float>(static_cast<int32_t>(srcRows));
            vector_dup(bestP, z, rep64, 1, 1, 8, 8);
            vector_dup(idxP, r, rep64, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
        } else {
            #pragma unroll 1
            for (uint32_t start = begin; start < end;) {
                const uint32_t remaining = end - start;
                const uint32_t count = remaining < tileRows ? remaining : tileRows;
                if constexpr (sizeof(T) == 2U) {
                    copy_gm_to_ubuf_align_b16((__ubuf__ void *)srcUb.GetPhyAddr(),
                                              (__gm__ void *)(reinterpret_cast<__gm__ T *>(src) + static_cast<uint64_t>(start) * cols),
                                              0, static_cast<uint16_t>(count), rowBytes, 0, 0, 0, stride);
                } else {
                    copy_gm_to_ubuf_align_b32((__ubuf__ void *)srcUb.GetPhyAddr(),
                                              (__gm__ void *)(reinterpret_cast<__gm__ T *>(src) + static_cast<uint64_t>(start) * cols),
                                              0, static_cast<uint16_t>(count), rowBytes, 0, 0, 0, stride);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                #pragma unroll 1
                for (uint32_t i = 0U; i < count; ++i) {
                    auto input = srcUb[i * alignedCols];
                    __ubuf__ float *rowP;
                    if constexpr (std::is_same<T, float>::value) {
                        rowP = reinterpret_cast<__ubuf__ float *>(input.GetPhyAddr());
                    } else if constexpr (std::is_same<T, half>::value) {
                        rowP = reinterpret_cast<__ubuf__ float *>(castUb.GetPhyAddr());
                        set_vector_mask(~0ULL, ~0ULL);
                        vconv_f162f32(rowP, reinterpret_cast<__ubuf__ half *>(input.GetPhyAddr()), rep64, 1, 1, 8, 4);
                        PipeBarrier<PIPE_V>();
                    } else {
                        Cast(castUb, input, RoundMode::CAST_NONE, alignedCols);
                        PipeBarrier<PIPE_V>();
                        rowP = reinterpret_cast<__ubuf__ float *>(castUb.GetPhyAddr());
                    }

                    float globalRow = static_cast<float>(static_cast<int32_t>(start + i));
                    set_vector_mask(~0ULL, ~0ULL);
                    if (start + i == begin) {
                        vadds(bestP, rowP, 0.0f, rep64, 1, 1, 8, 8);
                        vector_dup(idxP, globalRow, rep64, 1, 1, 8, 8);
                    } else {
                        vector_dup(rowIdxP, globalRow, 1, 1, 1, 8, 8);
                        vcmpv_lt(maskP, rowP, bestP, rep64, 1, 1, 1, 8, 8, 8);
                        vmin(bestP, bestP, rowP, rep64, 1, 1, 1, 8, 8, 8);
                        set_cmpmask(mAddrP);
                        PipeBarrier<PIPE_V>();
                        vsel(idxP, rowIdxP, idxP, rep64, 1, 1, 1, 8, 0, 8, 2);
                    }
                    PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                start += count;
            }
        }

        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_f322s64r(argP, idxP, static_cast<uint8_t>(alignedCols >> 5), 1, 1, 8, 4);
        set_vector_mask(~0ULL, ~0ULL);
        __ubuf__ void *outUbPtr;
        if constexpr (std::is_same<T, float>::value) {
            outUbPtr = (__ubuf__ void *)bestP;
        } else if constexpr (std::is_same<T, half>::value) {
            vconv_f322f16(reinterpret_cast<__ubuf__ half *>(castOut.GetPhyAddr()), bestP, rep64, 1, 1, 4, 8);
            outUbPtr = (__ubuf__ void *)castOut.GetPhyAddr();
        } else {
            Cast(castOut, LocalTensor<float>(TPosition::VECCALC, bestOff, alignedCols), RoundMode::CAST_RINT, alignedCols);
            outUbPtr = (__ubuf__ void *)castOut.GetPhyAddr();
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
        const uint64_t offset = static_cast<uint64_t>(seg) * cols;
        if constexpr (sizeof(T) == 2U) {
            copy_ubuf_to_gm_align_b16((__gm__ void *)(reinterpret_cast<__gm__ T *>(out) + offset), outUbPtr,
                                      0, 1, cols * 2U, 0, 0, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32((__gm__ void *)(reinterpret_cast<__gm__ T *>(out) + offset), outUbPtr,
                                      0, 1, cols * 4U, 0, 0, 0, 0);
        }
        copy_ubuf_to_gm_align_b32((__gm__ void *)(reinterpret_cast<__gm__ int64_t *>(argOut) + offset), (__ubuf__ void *)argP,
                                  0, 1, cols * 8U, 0, 0, 0, 0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
    }
}
}  // namespace

template <uint32_t KERNEL_MODE>
__global__ __aicore__ void segment_min_csr(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR arg_out,
                                          GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(SegmentMinCsrTilingData);
    constexpr bool kIsF32 = std::is_same<DTYPE_SRC, float>::value;
    constexpr bool kIsF16 = std::is_same<DTYPE_SRC, half>::value;
    if constexpr (KERNEL_MODE == 0) {
        if constexpr (kIsF32) {
            segment_ranges::SingleSegmentVec(src, indptr, out, arg_out);
        } else if constexpr (kIsF16) {
            GET_TILING_DATA_WITH_STRUCT(SegmentMinCsrTilingData, tiling_data, tiling);
            segment_ranges::NarrowK1Half(src, indptr, out, arg_out, tiling_data);
        }
        return;
    }
    if constexpr (KERNEL_MODE == 6) {
        if constexpr (kIsF16) {
            GET_TILING_DATA_WITH_STRUCT(SegmentMinCsrTilingData, tiling_data, tiling);
            segment_ranges::TinyRow1Half(src, indptr, out, arg_out, tiling_data);
        } else {
            segment_ranges::SingleRowTile<DTYPE_SRC>(src, indptr, out, arg_out);
        }
        return;
    }
    GET_TILING_DATA_WITH_STRUCT(SegmentMinCsrTilingData, tiling_data, tiling);
    if constexpr (KERNEL_MODE == 1) {
        if constexpr (kIsF16) segment_ranges::Small<half>(src, indptr, out, arg_out, tiling_data);
        return;
    }
    AscendC::SetMaskNorm();
    if constexpr (KERNEL_MODE == 7) {
        if ASCEND_IS_AIC { return; }
        if constexpr (kIsF32) {
            segment_top_block::DispatchTopBlock(src, indptr, out, arg_out, tiling_data);
        } else if constexpr (kIsF16) {
            if (tiling_data.segments <= 16U) {
                segment_ranges::FewN64Half(src, indptr, out, arg_out, tiling_data);
            } else {
                segment_top_block::DispatchTopBlockHalf(src, indptr, out, arg_out, tiling_data);
            }
        }
    } else {
        RunFallback<DTYPE_SRC>(src, indptr, out, arg_out, tiling_data);
    }
}

#if (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0)) && \
    !defined(ASCENDC_DUMP) && !defined(ASCENDC_TIME_STAMP_ON) && !defined(__CCE_KT_TEST__)
namespace AscendC {
__aicore__ inline void IgnoreSysWorkspace(GM_ADDR) {}
__aicore__ inline GM_ADDR RawUserWorkspace(GM_ADDR ws) { return ws; }
}  // namespace AscendC
namespace matmul {
__aicore__ inline void clearWorkspace(GM_ADDR) {}
}  // namespace matmul
#undef SetSysWorkspaceForce
#define SetSysWorkspaceForce IgnoreSysWorkspace
#undef GetUserWorkspace
#define GetUserWorkspace RawUserWorkspace
#endif
