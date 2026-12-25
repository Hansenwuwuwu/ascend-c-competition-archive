#include "kernel_operator.h"
#include "spmm_sum_tiling.h"
#include "tiling_key_spmm_sum.h"
#include "spmm_small_fast.h"
#include "spmm_wide_prefix.h"
#include "spmm_c5_refine.h"
#include "spmm_c3u1.h"
#include "spmm_mid_prefix.h"

using namespace AscendC;

// General exact fallback: each core owns complete rows, float32 accumulation in CSR order.
template <class T>
class KernelSpmmSum {
public:
    __aicore__ inline void Init(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
                               GM_ADDR mat, GM_ADDR out, uint32_t rows, uint32_t features) {
        rows_ = rows;
        k_ = features;
        padded_ = (k_ + 31) / 32 * 32;
        rowptr_.SetGlobalBuffer((__gm__ int64_t *)rowptr);
        col_.SetGlobalBuffer((__gm__ int32_t *)col);
        value_.SetGlobalBuffer((__gm__ T *)value);
        mat_.SetGlobalBuffer((__gm__ T *)mat);
        out_.SetGlobalBuffer((__gm__ T *)out);
        pipe_.InitBuffer(input_, 1, padded_ * sizeof(T));
        pipe_.InitBuffer(output_, 1, padded_ * sizeof(T));
        pipe_.InitBuffer(acc_, padded_ * sizeof(float));
        pipe_.InitBuffer(product_, padded_ * sizeof(float));
    }

    __aicore__ inline void Process() {
        LocalTensor<float> acc = acc_.Get<float>();
        LocalTensor<float> product = product_.Get<float>();
        for (uint32_t row = GetBlockIdx(); row < rows_; row += GetBlockNum()) {
            Duplicate(acc, 0.0f, padded_);
            PipeBarrier<PIPE_V>();
            int64_t begin = rowptr_.GetValue(row);
            int64_t end = rowptr_.GetValue(row + 1);
            for (int64_t edge = begin; edge < end; ++edge) {
                int32_t column = col_.GetValue(edge);
                float weight = static_cast<float>(value_.GetValue(edge));
                LocalTensor<T> input = input_.AllocTensor<T>();
                DataCopyExtParams cp{1, static_cast<uint32_t>(k_ * sizeof(T)), 0, 0, 0};
                DataCopyPadExtParams<T> padding{false, 0, 0, 0};
                DataCopyPad(input, mat_[static_cast<uint64_t>(column) * k_], cp, padding);
                input_.EnQue(input);
                input = input_.DeQue<T>();
                if constexpr (sizeof(T) == sizeof(float)) {
                    Muls(product, input, weight, k_);
                } else {
                    Cast(product, input, RoundMode::CAST_NONE, k_);
                    PipeBarrier<PIPE_V>();
                    Muls(product, product, weight, k_);
                }
                PipeBarrier<PIPE_V>();
                Add(acc, acc, product, k_);
                PipeBarrier<PIPE_V>();
                input_.FreeTensor(input);
            }
            LocalTensor<T> output = output_.AllocTensor<T>();
            if constexpr (sizeof(T) == sizeof(float)) {
                Adds(output, acc, 0.0f, k_);
            } else {
                Cast(output, acc, RoundMode::CAST_RINT, k_);
            }
            output_.EnQue(output);
            output = output_.DeQue<T>();
            DataCopyExtParams cp{1, static_cast<uint32_t>(k_ * sizeof(T)), 0, 0, 0};
            DataCopyPad(out_[static_cast<uint64_t>(row) * k_], output, cp);
            output_.FreeTensor(output);
        }
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> input_;
    TQue<QuePosition::VECOUT, 1> output_;
    TBuf<QuePosition::VECCALC> acc_, product_;
    GlobalTensor<int64_t> rowptr_;
    GlobalTensor<int32_t> col_;
    GlobalTensor<T> value_, mat_, out_;
    uint32_t rows_, k_, padded_;
};

template <typename DT_VALUE, int PATH>
__global__ __aicore__ void spmm_sum(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SpmmSumTilingData);
    if constexpr (PATH == 28 || PATH == 29) {
        const __gm__ uint32_t* tp = reinterpret_cast<const __gm__ uint32_t*>(tiling);
        if constexpr (PATH == 28) {
            spmm_small_fast::SpmmSmallK1<DT_VALUE> op;
            op.Run(rowptr, col, value, mat, out, tp);
        } else {
            spmm_small_fast::SpmmSmallK16<DT_VALUE> op;
            op.Run(rowptr, col, value, mat, out, tp);
        }
        return;
    }
    GET_TILING_DATA_WITH_STRUCT(SpmmSumTilingData, tiling_data, tiling);
    if constexpr (PATH == 27 && sizeof(DT_VALUE) == sizeof(float)) {
        GlobalTensor<int64_t> ptr;
        ptr.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr));
        LocalTensor<int64_t> ends(TPosition::VECCALC, 0, 8);
        const DataCopyExtParams one{1, sizeof(int64_t), 0, 0, 0};
        const DataCopyPadExtParams<int64_t> pad{false, 0, 0, 0};
        DataCopyPad(ends, ptr, one, pad);
        DataCopyPad(ends[4], ptr[tiling_data.rows], one, pad);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if (ends.GetValue(0) == 0 && ends.GetValue(4) == tiling_data.edges) {
            KernelSpmmSum<DT_VALUE> fb;
            fb.Init(rowptr, col, value, mat, out, tiling_data.rows, tiling_data.features);
            fb.Process();
            return;
        }
        SpmmC5Refine op;
        op.Run(rowptr, col, value, mat, out, tiling_data);
    } else if constexpr (PATH == 33) {
        WidePrefix::WidePrefixSpmm<DT_VALUE, 256> op;
        op.RunAtomic(rowptr, col, value, mat, out, tiling_data);
    } else if constexpr (PATH == 25) {
        WidePrefix::WidePrefixSpmm<DT_VALUE, 512> op;
        op.RunStreaming(rowptr, col, value, mat, out, tiling_data);
    } else if constexpr (PATH == 30) {
        C3U1Fast::SpmmC3U1<DT_VALUE> op;
        op.Run(rowptr, col, value, mat, out, tiling_data);
    } else if constexpr (PATH == 26 && sizeof(DT_VALUE) == sizeof(half)) {
        MidPrefixDetail::RunU3Epoch3(rowptr, col, value, mat, out, tiling_data);
    } else if constexpr (PATH == 31 && sizeof(DT_VALUE) == sizeof(half)) {
        MidPrefixDetail::RunZeroSyncMidPath(rowptr, col, value, mat, out, tiling_data);
    } else if constexpr (PATH == 34 && sizeof(DT_VALUE) == sizeof(half)) {
        MidPrefixDetail::RunSingleRowK8(rowptr, col, value, mat, out, tiling_data);
    } else {
        KernelSpmmSum<DT_VALUE> op;
        op.Init(rowptr, col, value, mat, out, tiling_data.rows, tiling_data.features);
        op.Process();
    }
}
