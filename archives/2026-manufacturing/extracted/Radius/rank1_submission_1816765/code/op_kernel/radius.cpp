// Kernel侧核函数入口：按 Tiling Key 分派至各模块化实现头文件
#include "kernel_operator.h"

#include "radius_tiling.h"
#include "tiling_key_radius.h"

#include "radius_general.h"
#include "radius_small.h"
#include "radius_resident.h"
#include "radius_staged.h"
#include "radius_brick.h"
#include "radius_early.h"
#include "radius_batch.h"
#include "radius_mb3d.h"
#include "radius_pull_fp16.h"
#include "radius_prodhalo_wide.h"
#include "radius_pull_wide.h"

using namespace AscendC;

template <uint32_t MODE>
__global__ __aicore__ void radius(GM_ADDR x, GM_ADDR y, GM_ADDR ptr_x, GM_ADDR ptr_y, GM_ADDR out,
                                  GM_ADDR workspace, GM_ADDR tiling) {
    using DT_X = DTYPE_X;
    if constexpr (MODE == MODE_SMALL_D2 || MODE == MODE_SMALL_D3) ICachePreLoad(2);
    REGISTER_TILING_DEFAULT(RadiusEarlyTilingData);
    if constexpr (MODE == MODE_EMPTY_FILL) {
        FillEmpty(out, tiling);
    } else if constexpr (MODE == MODE_SMALL_D3_LOCAL) {
        RunLocalSmall3<DT_X>(x, y, ptr_x, ptr_y, out, tiling);
    } else if constexpr (MODE >= MODE_SMALL_D2 && MODE <= MODE_SMALL_GENERIC_D3) {
        constexpr bool twoD = MODE == MODE_SMALL_D2 || MODE == MODE_SMALL_GENERIC_D2;
        KernelSmall<DT_X, twoD ? 2 : 3, MODE == MODE_SMALL_D2 || MODE == MODE_SMALL_D3> op;
        op.Run(x, y, ptr_x, ptr_y, out, tiling);
    } else {
        GET_TILING_DATA_WITH_STRUCT(RadiusTilingData, tiling_data, tiling);
        if constexpr (MODE == MODE_GENERAL) {
            if (tiling_data.d == 2) {
                RunStreaming<DT_X, false, 2>(x, y, ptr_x, ptr_y, out, tiling_data);
            } else {
                RunStreaming<DT_X, false, 3>(x, y, ptr_x, ptr_y, out, tiling_data);
            }
        } else if constexpr (MODE == MODE_NSPLIT_D2 || MODE == MODE_NSPLIT_D3) {
            RunStreaming<DT_X, true, MODE == MODE_NSPLIT_D2 ? 2 : 3>(x, y, ptr_x, ptr_y, out, tiling_data);
        } else if constexpr (MODE == MODE_EARLY_D3) {
            EarlyBrickRadius<DT_X> op;
            op.Run(x, y, ptr_x, ptr_y, out, tiling_data, tiling);
        } else if constexpr (MODE == MODE_CERT_D2) {
            if (StagedRadius<DT_X, 4, true>::TryCertificate(x, y, out, tiling_data, tiling)) return;
            StagedRadius<DT_X, 4> resident;
            resident.Run(x, y, ptr_x, ptr_y, out, tiling_data);
        } else if constexpr (MODE == MODE_RESIDENT_D2) {
            if (tiling_data.staged_grid) {
                if (tiling_data.max_num_neighbors == 4) {
                    StagedRadius<DT_X, 4> op;
                    op.Run(x, y, ptr_x, ptr_y, out, tiling_data);
                } else {
                    StagedRadius<DT_X, 0> op;
                    op.Run(x, y, ptr_x, ptr_y, out, tiling_data);
                }
            } else {
                ResidentRadius<DT_X, 2> op;
                op.Run(x, y, ptr_x, ptr_y, out, tiling_data);
            }
        } else if constexpr (MODE == MODE_BATCH_BRICK) {
            if (tiling_data.d == 2)
                RunBatchTiles<DT_X, 2>(x, y, ptr_x, ptr_y, out, tiling, tiling_data);
            else
                RunBatchTiles<DT_X, 3>(x, y, ptr_x, ptr_y, out, tiling, tiling_data);
        } else if constexpr (MODE == MODE_MB3D_B24) {
            RunMultiBatch3D<DT_X>(x, y, ptr_x, ptr_y, out, tiling_data, tiling);
        } else if constexpr (MODE == MODE_PULL_FP16_D3) {
            RunPullFP16Brick3D<DT_X>(x, y, ptr_x, ptr_y, out, tiling_data, tiling);
        } else if constexpr (MODE == MODE_PRODHALO_WIDE_D3) {
            RunProdHaloWide3D<DT_X>(x, y, ptr_x, ptr_y, out, tiling_data, tiling);
        } else if constexpr (MODE == MODE_PULL_WIDE_D3) {
            RunPullWide3D<DT_X>(x, y, ptr_x, ptr_y, out, tiling_data, tiling);
        } else if constexpr (MODE == MODE_BRICK_D3_SELF8) {
            BrickRadius<DT_X, 3, false, true> shortRows;
            shortRows.RunShortRows(x, y, ptr_x, ptr_y, out, tiling_data);
        } else {
            static_assert(MODE == MODE_BRICK_D2 || MODE == MODE_BRICK_D3 || MODE == MODE_WIDE_D3);
            BrickRadius<DT_X, MODE == MODE_BRICK_D2 ? 2 : 3, MODE == MODE_WIDE_D3> op;
            if constexpr (MODE == MODE_WIDE_D3) {
                op.RunShortRows(x, y, ptr_x, ptr_y, out, tiling_data);
            } else {
                op.Run(x, y, ptr_x, ptr_y, out, tiling_data);
            }
        }
    }
}

// CANN emits the actual entry wrapper after including this file. Put the new
// entry after the original linked text so existing I-cache phases stay stable.
#if defined(TILING_KEY_VAR) && TILING_KEY_VAR == 17
// The 9.0.0 linker emits the small-query routines after key 17. Spend the
// former batch text budget on the cold implementations and reserve its
// remainder so every public routine retains its linked instruction address.
__attribute__((used, section(".text.radius_batch_reserve"), aligned(4)))
static const unsigned char radiusBatchTextReserve[sizeof(DTYPE_X) == 4 ? 5656 : 1572] = {};
#pragma clang section text=".text.radius_batch"
#elif defined(TILING_KEY_VAR) && TILING_KEY_VAR == 21
#pragma clang section text=".text.radius_mb3d"
#elif defined(TILING_KEY_VAR) && TILING_KEY_VAR == 24
#pragma clang section text=".text.radius_pull_fp16"
#elif defined(TILING_KEY_VAR) && TILING_KEY_VAR == 25
#pragma clang section text=".text.radius_prodhalo"
#elif defined(TILING_KEY_VAR) && TILING_KEY_VAR == 28
#pragma clang section text=".text.radius_pull_wide"
#endif
