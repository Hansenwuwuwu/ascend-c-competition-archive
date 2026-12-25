#pragma once

#include "radius_brick.h"
#include "radius_early.h"
#include "radius_general.h"
#include "radius_small.h"
#include "radius_staged.h"

// This probe runs before the selected implementation takes ownership of UB.
__aicore__ inline int64_t RadiusBatchOf(GM_ADDR ptr, int64_t size, int q) {
    auto *p = reinterpret_cast<const __gm__ int64_t *>(ptr);
    if (size == 2 || p[1] > q) return 0;
    int64_t lo = 1, hi = size - 1;
    while (lo + 1 < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (p[mid] <= q) lo = mid;
        else hi = mid;
    }
    return lo;
}

__aicore__ inline int RadiusBatchEnd(GM_ADDR ptr, int64_t size, int64_t index, int limit) {
    if (index <= 0) return 0;
    if (index >= size - 1) return limit;
    const int64_t v = reinterpret_cast<const __gm__ int64_t *>(ptr)[index];
    return v < 0 ? 0 : v > limit ? limit : static_cast<int>(v);
}

template<typename T, int D = 0>
__attribute__((noinline, section(".text.radius_batch_budget"))) __aicore__ void RunOrderedRows(
        GM_ADDR x, GM_ADDR y, GM_ADDR px, GM_ADDR py, GM_ADDR out, const RadiusTilingData &t) {
    KernelRadius<T, false, D> op;
    op.Init(x, y, px, py, out, t);
    // FP32 fixes D for wide rows. FP16 shares its runtime-D instance with micrographs.
    if constexpr (D != 0) {
        op.WideBatch(px, py);
    } else if constexpr (sizeof(T) == 2) {
        if (t.max_num_neighbors > 64) op.WideBatch(px, py);
        else op.MicroGraphs();
    } else {
        op.MicroGraphs();
    }
}

template<typename T, int D>
__attribute__((noinline, section(".text.radius_batch_budget"))) __aicore__ void RunBatchTiles(GM_ADDR x, GM_ADDR y, GM_ADDR px, GM_ADDR py, GM_ADDR out,
                                     GM_ADDR tiling, const RadiusTilingData &t) {
    if (t.max_num_neighbors > 64) {
        RunOrderedRows<T, sizeof(T) == 4 ? D : 0>(x, y, px, py, out, t);
        return;
    }
    // Coalesce micrographs sharing a query tile. Probe an actual span to
    // distinguish distributed rows from one large batch padded with empty ones.
    const bool small = t.n <= 1024 && t.m <= 2048 && t.m <= int64_t(t.used_cores) * RADIUS_SMALL_QUERIES;
    if (!(small && t.rx <= RADIUS_SMALL_PTR_CACHE && t.ry <= RADIUS_SMALL_PTR_CACHE) &&
        t.rx - 1 >= (t.n + 15) / 16 && t.ry - 1 >= (t.m + 15) / 16) {
        const int64_t b = RadiusBatchOf(py, t.ry, t.m / 2);
        if (RadiusBatchEnd(py, t.ry, b + 1, t.m) - RadiusBatchEnd(py, t.ry, b, t.m) <= 32) {
            RunOrderedRows<T>(x, y, px, py, out, t);
            return;
        }
    }
    if (small) {
        KernelSmall<T, D, false> op;
        op.template Run<true>(x, y, px, py, out, tiling);
        return;
    }
    // The D2 singleton certificate is FP32-only. Keep its unreachable
    // implementation out of the half-precision instruction image.
    if ((D == 3 || sizeof(T) == 4) && t.singleton_mode != MODE_BATCH_BRICK) {
        const int64_t b = RadiusBatchOf(py, t.ry, 0);
        if (RadiusBatchEnd(py, t.ry, b + 1, t.m) == t.m && RadiusBatchEnd(px, t.rx, b, t.n) == 0 &&
            RadiusBatchEnd(px, t.rx, b + 1, t.n) == t.n) {
            auto single = t;
            single.rx = single.ry = 2;
            if constexpr (D == 3) {
                if (t.singleton_mode == MODE_EARLY_D3) {
                    EarlyBrickRadius<T> op;
                    op.Run(x, y, px, py, out, single, tiling);
                } else if (t.singleton_mode == MODE_WIDE_D3) {
                    BrickRadius<T, 3, true> op;
                    op.RunShortRows(x, y, px, py, out, single);
                } else {
                    BrickRadius<T, 3, false, true> op;
                    op.RunShortRows(x, y, px, py, out, single);
                }
            } else {
                if constexpr (sizeof(T) == 4) {
                    if (StagedRadius<T, 4, true>::TryCertificate(x, y, out, single, tiling)) return;
                }
                StagedRadius<T, 4> resident;
                resident.Run(x, y, px, py, out, single);
            }
            return;
        }
    }
    BrickRadius<T, D, false, false, D == 2> op;
    op.template Run<true>(x, y, px, py, out, t);
}
