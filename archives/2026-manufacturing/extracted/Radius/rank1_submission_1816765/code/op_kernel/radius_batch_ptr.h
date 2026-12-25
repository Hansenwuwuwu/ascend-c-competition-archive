#pragma once
#include "kernel_operator.h"
#include <type_traits>

// Each pointer array borrows 16 aligned int64 slots from its caller's UB.
// Logical endpoints also cover query batches beyond the end of ptr_x.
class RadiusBatchPtr {
    static constexpr int WINDOW = 16;
    AscendC::GlobalTensor<int64_t> gm;
    AscendC::LocalTensor<int64_t> cache;
    int64_t length, page = -1;
    int limit;

public:
    __aicore__ inline RadiusBatchPtr(GM_ADDR addr, AscendC::LocalTensor<int64_t> buf, int64_t len, int n)
        : cache(buf), length(len), limit(n) {
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(addr));
    }

    __aicore__ inline int End(int64_t i) {
        if (i <= 0) return 0;
        if (i >= length - 1) return limit;
        const int64_t base = i & ~int64_t(WINDOW - 1);
        if (base != page) {
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            page = base;
            const int count = length - base < WINDOW ? length - base : WINDOW;
            AscendC::DataCopyPad(cache, gm[base], {1, static_cast<uint32_t>(count * sizeof(int64_t)), 0, 0, 0},
                                 AscendC::DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        }
        const int64_t value = cache.GetValue(i - base);
        return value < 0 ? 0 : value > limit ? limit : static_cast<int>(value);
    }

    __aicore__ inline int64_t BatchOf(int q, int64_t lo = 0) {
        if (End(lo + 1) > q) return lo;
        ++lo;
        if (End(lo + 1) > q) return lo;
        int64_t hi = length - 1;
        while (lo + 1 < hi) {
            const int64_t mid = lo + (hi - lo) / 2;
            // For an interior cut and 0 <= q < limit, clamping preserves this comparison.
            if (gm.GetValue(mid) <= q) lo = mid;
            else hi = mid;
        }
        return lo;
    }
};

// FP32 key 17 has two dimension-specific callers. Keep a single copy of the
// window lookup for them, including the endpoint clamps and DMA fences.
class RadiusSharedBatchPtr : public RadiusBatchPtr {
public:
    using RadiusBatchPtr::RadiusBatchPtr;
    __attribute__((noinline, section(".text.radius_batch_budget"))) __aicore__ int End(int64_t i) {
        return RadiusBatchPtr::End(i);
    }
    __attribute__((noinline, section(".text.radius_batch_budget"))) __aicore__ int64_t BatchOf(int q, int64_t lo = 0) {
        return RadiusBatchPtr::BatchOf(q, lo);
    }
};

template <typename T>
using RadiusOrderedBatchPtr = typename std::conditional<sizeof(T) == 4, RadiusSharedBatchPtr, RadiusBatchPtr>::type;
