#include "segment_min_csr_tiling.h"
#include "tiling_key_segment_min_csr.h"
#include "smcsr_small.h"
#include "smcsr_fp16.h"
#include "smcsr_fp16_large.h"
#include "smcsr_fallback.h"
#include "smcsr_narrow8.h"
#include "smcsr_mid16_32.h"
#include "smcsr_wide64.h"

using namespace smcsr;

template <typename T, int PATH>
__global__ __aicore__ void segment_min_csr(GM_ADDR src, GM_ADDR indptr, GM_ADDR out,
    GM_ADDR argOut, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SegmentMinCsrTilingData);
    if constexpr (PATH == 21) {
        RegisterRangeMin<T> op;
        op.Run(src, indptr, out, argOut, tiling);
    } else if constexpr (PATH == 20) {
        InlineRowDictionary<T> op;
        op.Run(src, indptr, out, argOut);
    } else {
        GET_TILING_DATA_WITH_STRUCT(SegmentMinCsrTilingData, t, tiling);
        if constexpr (PATH == 0) {
            DirectBlockedMin<T> op;
            op.Init(src, indptr, out, argOut, t);
            op.Process();
        } else if constexpr (PATH == 1) {
            TreeFallbackFp32 op;
            op.Run(src, indptr, out, argOut, t);
        } else if constexpr (PATH == 2) {
            TinyDirectMin<T> op;
            op.Run(src, indptr, out, argOut, t);
        } else if constexpr (PATH == 4 || PATH == 17) {
            PackedHalfMin<PATH == 17> op;
            op.Run(src, indptr, out, argOut, t);
        } else if constexpr (PATH == 5) {
            Fp16GroupCompactKernel<16U, 4U> op;
            op.Run(src, indptr, out, argOut, t);
        } else if constexpr (PATH == 6) {
            Fp16Narrow8L2StKernel op;
            op.Run(src, indptr, out, argOut, t);
        } else if constexpr (PATH == 7) {
            Fp16NarrowCol1Kernel op;
            op.Run(src, indptr, out, argOut, t);
        } else if constexpr (PATH == 8) {
            Fp16FewRowsWideKernel op;
            op.Run(src, indptr, out, argOut, t);
        } else if constexpr (PATH == 9) {
            Fp16GroupCompactKernel<64U, 4U> op;
            op.Run(src, indptr, out, argOut, t);
        } else if constexpr (PATH == 10) {
            Fp16GroupCompactKernel<32U, 2U> op;
            op.Run(src, indptr, out, argOut, t);
        } else if constexpr (PATH == 15) {
            Mid32FusedEdgesKernel op;
            op.Run(src, indptr, out, argOut, t);
        } else if constexpr (PATH == 16) {
            Mid16Or32MacroKernel op;
            op.Run(src, indptr, out, argOut, t);
        } else if constexpr (PATH == 19) {
            Wide64CompactKernel op;
            op.Run(src, indptr, out, argOut, t);
        } else if constexpr (PATH == 24) {
            Narrow8Kernel op;
            op.Run(src, indptr, out, argOut, t);
        } else if constexpr (PATH == 23) {
            Mid16Kernel op;
            op.Run(src, indptr, out, argOut, t);
        }
    }
}
